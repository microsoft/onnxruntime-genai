# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Weight quantization helpers shared by the NemoChonk package builder and the PyTorch reference sweep."""

from __future__ import annotations

import torch


def quantize_blockwise(w: torch.Tensor, bits: int, block: int, scale_dtype=torch.bfloat16):
    """Symmetric MatMulNBits blockwise quantization with signed scales (MLAS default convention).

    w: [N, K] float tensor. Returns (B [N, K/block, block*bits/8] uint8, scales [N, K/block] scale_dtype).
    The scale is rounded to its storage type before the codes are chosen, so codes match the stored scale.
    """
    n, k = w.shape
    nb = k // block
    assert nb * block == k, (n, k, block)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    wf = w.to(dev, torch.float32).view(n, nb, block)
    qmin, qmax = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    idx = wf.abs().argmax(dim=-1, keepdim=True)
    signed_max = wf.gather(-1, idx)
    scale = signed_max / qmin
    eps = torch.finfo(torch.float32).eps
    scale = torch.where(scale.abs() < eps, torch.full_like(scale, eps), scale)
    scale = scale.to(scale_dtype).float()
    q = torch.clamp(torch.round(wf / scale), qmin, qmax).to(torch.int32) + (1 << (bits - 1))
    if bits == 4:
        packed = (q[..., 0::2] | (q[..., 1::2] << 4)).to(torch.uint8)
    elif bits == 8:
        packed = q.to(torch.uint8)
    else:
        raise ValueError(bits)
    return packed.cpu(), scale.squeeze(-1).to(scale_dtype).cpu()


def sm80_prepack_supported(n: int, k: int, bits: int, block: int) -> bool:
    """Whether the CUDA fpA_intB kernels accept a BF16/FP16 MatMulNBits with weight_prepacked=1.

    Block 32 is the only 4/8-bit group size in the default (compact) fpA_intB kernel set.
    """
    return bits in (4, 8) and block == 32 and k % block == 0 and n % (32 if bits == 8 else 64) == 0


def prepack_sm80(packed: torch.Tensor, n: int, k: int, bits: int) -> torch.Tensor:
    """ORT MatMulNBits B [N, K/block, block*bits/8] (offset codes) -> the SM80 fpA_intB layout, same shape.

    Byte-identical to CudaQuantizer.matmulnbits_prepacked_blockwise_quantize, whose symmetric signed-scale codes
    quantize_blockwise reproduces on the GPU.
    """
    from quantization.cuda_quantizer import CudaQuantizer  # noqa: PLC0415

    return torch.from_numpy(CudaQuantizer.prepack_matmulnbits_weight(packed.numpy(), n, k, bits, 80).copy())


def dequantize_blockwise(packed: torch.Tensor, scales: torch.Tensor, bits: int) -> torch.Tensor:
    if bits == 4:
        q = torch.stack(((packed & 15), (packed >> 4)), dim=-1).flatten(-2).int() - 8
    else:
        q = packed.int() - 128
    return (q.float() * scales.float().unsqueeze(-1)).flatten(-2)


def repack_mxfp4_for_qmoe(packed: torch.Tensor) -> torch.Tensor:
    """Checkpoint K-packed E2M1 [E, N, K/2] (low nibble = even k) -> QMoE N-packed [E, K, N/2] (low nibble = even n).

    Scales keep their [E, N, K/32] layout. This matches the GPT-OSS QMoE MXFP4 export.
    """
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    p = packed.to(dev)
    e, n, kh = p.shape
    codes = torch.stack((p & 15, p >> 4), dim=-1).reshape(e, n, kh * 2)  # [E, N, K]
    codes = codes.transpose(1, 2).contiguous()  # [E, K, N]
    return (codes[..., 0::2] | (codes[..., 1::2] << 4)).to(torch.uint8).cpu()


def fake_quant(w: torch.Tensor, bits: int, block: int = 32) -> torch.Tensor:
    """Quantize-dequantize [N, K] with the exact MatMulNBits encoding used by the builder; returns w.dtype."""
    if bits >= 16:
        return w
    packed, scales = quantize_blockwise(w, bits, block)
    return dequantize_blockwise(packed, scales, bits).to(w.device, w.dtype)
