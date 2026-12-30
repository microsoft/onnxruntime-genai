# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Weight quantization helpers shared by the Muse Glimmer package builders, GPTQ and the PyTorch references."""

from __future__ import annotations

import torch


def _work_device(w: torch.Tensor) -> torch.device:
    """Where to quantize w: its own GPU, else the current CUDA device if any, else the CPU."""
    if w.is_cuda:
        return w.device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def short_scales(scales: torch.Tensor) -> torch.Tensor:
    """BF16 / FP16 scales rounded to six (BF16) or nine (FP16) significant bits (the two lowest bits zero).

    ONNX Runtime's INT4 tensor-core GEMV dequantizes (code - 8) * scale with one FMA instead of two operations when
    24 * scale is exact, which such scales guarantee. The largest relative change is 0.8% (BF16).
    """
    if scales.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"expected BF16 or FP16 scales, got {scales.dtype}")
    bits = scales.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    low = bits & 3
    up = (low > 2) | ((low == 2) & ((bits & 4) != 0))  # half to even
    rounded = ((bits >> 2) + up.to(torch.int32)) << 2
    # A nonzero (subnormal) scale stays nonzero.
    bits = torch.where(((rounded & 0x7FFF) == 0) & ((bits & 0x7FFF) != 0), rounded | 4, rounded)
    return (((bits + 0x8000) & 0xFFFF) - 0x8000).to(torch.int16).view(scales.dtype)


def quantize_blockwise(w: torch.Tensor, bits: int, block: int, scale_dtype=torch.bfloat16):
    """Symmetric MatMulNBits blockwise quantization with signed scales (MLAS default convention).

    w: [N, K] float tensor. Returns (B [N, K/block, block*bits/8] uint8, scales [N, K/block] scale_dtype).
    The scale is rounded to its storage type (short_scales for 4 bits) before the codes are chosen, so codes match the
    stored scale.
    """
    n, k = w.shape
    nb = k // block
    assert nb * block == k, (n, k, block)
    dev = _work_device(w)
    wf = w.to(dev, torch.float32).view(n, nb, block)
    qmin, qmax = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    idx = wf.abs().argmax(dim=-1, keepdim=True)
    signed_max = wf.gather(-1, idx)
    scale = signed_max / qmin
    eps = torch.finfo(torch.float32).eps
    scale = torch.where(scale.abs() < eps, torch.full_like(scale, eps), scale)
    scale = scale.to(scale_dtype)
    scale = (short_scales(scale) if bits == 4 else scale).float()
    q = torch.clamp(torch.round(wf / scale), qmin, qmax).to(torch.int32) + (1 << (bits - 1))
    if bits == 4:
        packed = (q[..., 0::2] | (q[..., 1::2] << 4)).to(torch.uint8)
    elif bits == 8:
        packed = q.to(torch.uint8)
    else:
        raise ValueError(bits)
    return packed.cpu(), scale.squeeze(-1).to(scale_dtype).cpu()


def quantize_int4_mse(w: torch.Tensor, block: int = 32, scale_dtype=torch.bfloat16):
    """quantize_blockwise for 4 bits with the scale of each block chosen to minimize its squared error.

    Candidates are the signed max / -8 scale of quantize_blockwise and 20 positive scales from 0.68 to 1.12 times
    max|w| / 7.5, each rounded to scale_dtype (short_scales) before its codes are chosen. Same return format as
    quantize_blockwise.
    """
    n, k = w.shape
    nb = k // block
    assert nb * block == k, (n, k, block)
    dev = _work_device(w)
    wf = w.to(dev, torch.float32).view(n, nb, block)
    eps = torch.finfo(torch.float32).eps

    def codes(scale):
        return torch.clamp(torch.round(wf / scale), -8, 7)

    def stored(scale):
        return short_scales(scale.to(scale_dtype)).float()

    idx = wf.abs().argmax(dim=-1, keepdim=True)
    best = wf.gather(-1, idx) / -8.0
    best = stored(torch.where(best.abs() < eps, torch.full_like(best, eps), best))
    best_err = ((codes(best) * best - wf) ** 2).sum(-1, keepdim=True)
    base = torch.clamp(wf.abs().amax(dim=-1, keepdim=True) / 7.5, min=eps)
    for ratio in torch.linspace(0.68, 1.12, 20).tolist():
        cand = torch.clamp(stored(base * ratio), min=eps)
        err = ((codes(cand) * cand - wf) ** 2).sum(-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best = torch.where(better, cand, best)
    q = (codes(best) + 8).to(torch.int32)
    packed = (q[..., 0::2] | (q[..., 1::2] << 4)).to(torch.uint8)
    return packed.cpu(), best.squeeze(-1).to(scale_dtype).cpu()


def sm80_prepack_supported(n: int, k: int, bits: int, block: int) -> bool:
    """Whether the CUDA fpA_intB kernels accept a BF16/FP16 MatMulNBits with weight_prepacked=1.

    Block 32 is the only 4/8-bit group size in the default (compact) fpA_intB kernel set.
    """
    return bits in (4, 8) and block == 32 and k % block == 0 and n % (32 if bits == 8 else 64) == 0


def swiglu_block4_order(n: int) -> torch.Tensor:
    """Row order of a [gate; up] projection ([n, K], gate rows first) for MatMulNBits activation="swiglu".

    The fused rows alternate blocks of 4 gate and 4 up rows, [g0..g3, u0..u3, g4..g7, u4..u7, ...], so each 16-row
    tensor-core tile of the CUDA GEMV holds both operands of its activations.
    """
    if n % 8:
        raise ValueError(f"a fused SwiGLU projection needs a multiple of 8 rows, got {n}")
    return torch.arange(n).view(2, n // 8, 4).transpose(0, 1).reshape(-1)


def prepack_sm80(packed: torch.Tensor, n: int, k: int, bits: int) -> torch.Tensor:
    """ORT MatMulNBits B [N, K/block, block*bits/8] (offset codes) -> the SM80 fpA_intB layout, same shape.

    Byte-identical to CudaQuantizer.matmulnbits_prepacked_blockwise_quantize, whose symmetric signed-scale codes
    quantize_blockwise reproduces on the GPU.
    """
    from quantization.cuda_quantizer import CudaQuantizer  # noqa: PLC0415

    return torch.from_numpy(CudaQuantizer.prepack_matmulnbits_weight(packed.numpy(), n, k, bits, 80).copy())


def unpack_sm80(packed: torch.Tensor, n: int, k: int, bits: int) -> torch.Tensor:
    """The inverse of prepack_sm80, for 4 and 8 bits: the SM80 fpA_intB layout -> offset codes [N, K/32, 4*bits]."""
    codes = packed.reshape(-1)
    if bits == 4:
        codes = torch.stack((codes & 15, codes >> 4), dim=-1)
    # A 32-bit word holds its even codes before its odd ones.
    codes = codes.reshape(-1, 2, 16 // bits).transpose(1, 2)
    # 16 / bits neighbouring rows alternate in tiles of 64 codes.
    codes = codes.reshape(-1, k // 64, 16 // bits, 64).transpose(1, 2)
    # Each run of 128 / bits codes takes its pairs from every eighth position.
    codes = codes.reshape(n, -1, 4, 16 // bits, 2).transpose(2, 3).reshape(n, k)
    if bits == 4:
        codes = codes[:, 0::2] | (codes[:, 1::2] << 4)
    return codes.reshape(n, k // 32, 4 * bits)


def fp4_prepack_supported(n: int, k: int) -> bool:
    """Whether a MatMulBlockQuantizedFp4Weight with BF16 activations may have weight_prepacked=1."""
    return n % 16 == 0 and k % 128 == 0


def prepack_fp4(codes: torch.Tensor) -> torch.Tensor:
    """E2M1 codes [N, K / 2] (low nibble first) -> the order of weight_prepacked=1, same shape: [N / 4, K / 128, 4, 64] bytes,
    and in every 32-bit word the 2-bit fields of the lower and the upper half alternate."""
    n, row_bytes = codes.shape
    words = codes.contiguous().numpy().view("<u4").reshape(n // 4, 4, row_bytes // 64, 16).transpose(0, 2, 1, 3)

    def spread(half):  # eight 2-bit fields to every other field of a word
        half = (half | half << 8) & 0x00FF00FF
        half = (half | half << 4) & 0x0F0F0F0F
        return (half | half << 2) & 0x33333333

    words = spread(words & 0xFFFF) | spread(words >> 16) << 2
    return torch.from_numpy(words.reshape(n, row_bytes // 4).view("u1").copy())


def dequantize_blockwise(packed: torch.Tensor, scales: torch.Tensor, bits: int) -> torch.Tensor:
    if bits == 4:
        q = torch.stack(((packed & 15), (packed >> 4)), dim=-1).flatten(-2).int() - 8
    else:
        q = packed.int() - 128
    return (q.float() * scales.float().unsqueeze(-1)).flatten(-2)


def fake_quant(w: torch.Tensor, bits: int, block: int = 32, scale_dtype=torch.bfloat16) -> torch.Tensor:
    """Quantize-dequantize [N, K] with the exact MatMulNBits encoding used by the builder; returns w.dtype."""
    if bits >= 16:
        return w
    packed, scales = quantize_blockwise(w, bits, block, scale_dtype)
    return dequantize_blockwise(packed, scales, bits).to(w.device, w.dtype)
