"""Sequential Multi-Pass Calibrated GPTQ INT4 Quantizer for Inkling-2-Mini.

Produces 100% standard symmetric INT4 (block_size=32, zero_point=8) weights + BF16 scales
for both `MatMulNBits` (weight_prepacked=1) and `QMoE` (expert_weight_bits=4, block_size=32,
weights_prepacked=1), compensating double-quantization (`NVFP4 bs=16 -> INT4 bs=32`) and
3-pass looped-core (`layers 6..17`) error accumulation via second-order Hessian feedback.
"""

from __future__ import annotations

import json
import math
import shutil
import tempfile
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from pytorch_ref import (
    SafetensorsMmap,
    _E2M1_LUT,
    _E4M3_LUT,
    attn_res_mix,
    l2_clip,
    loop_control,
    make_temp_genai_tokenizer,
    rms_norm,
)


def pack_signed_int4_to_u8(q_int8: torch.Tensor) -> torch.Tensor:
    """Pack signed int8 in [-8, 7] of shape [..., K] -> uint8 [..., K // 2] with +8 zero-point offset."""
    u = (q_int8.to(torch.int16) + 8).to(torch.uint8)
    return (u[..., 0::2] | (u[..., 1::2] << 4)).contiguous()


def dequant_packed_u8_bf16(packed_u8: torch.Tensor, scales_bf16: torch.Tensor) -> torch.Tensor:
    """Exact BF16 dequantization matching ORT CUDA MatMulNBits / QMoE."""
    lo = (packed_u8 & 0x0F).to(torch.int16) - 8
    hi = ((packed_u8 >> 4) & 0x0F).to(torch.int16) - 8
    q = torch.stack([lo, hi], dim=-1).reshape(*scales_bf16.shape, 32).float()
    return (q * scales_bf16.float().unsqueeze(-1)).reshape(*scales_bf16.shape[:-1], scales_bf16.shape[-1] * 32).to(torch.bfloat16)


def dequant_nvfp4_gpu(
    packed_u8: torch.Tensor,
    scales_e4m3_u8: torch.Tensor,
    global_scale_f32: torch.Tensor,
    e4m3_lut: torch.Tensor,
    e2m1_lut: torch.Tensor,
) -> torch.Tensor:
    """Exact BF16 dequantization of row-major NVFP4 `[E, N, K//2]` + E4M3 `[E, N, K//16]` + `global_scale [E]`."""
    e_cnt, n_rows, s_cols = scales_e4m3_u8.shape
    lo = e2m1_lut[(packed_u8 & 0x0F).long()]
    hi = e2m1_lut[((packed_u8 >> 4) & 0x0F).long()]
    blk_s = e4m3_lut[scales_e4m3_u8.long()].unsqueeze(-1)
    vals = (torch.stack([lo, hi], dim=-1).reshape(e_cnt, n_rows, s_cols, 16) * blk_s).reshape(e_cnt, n_rows, s_cols * 16)
    return (vals * global_scale_f32.float().view(e_cnt, 1, 1)).to(torch.bfloat16)


@torch.no_grad()
def gptq_quantize_nvfp4_shared_h_gpu(
    w_3d: torch.Tensor,
    h_f64: torch.Tensor,
    e4m3_lut: torch.Tensor,
    *,
    damp_pct: float = 0.08,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Schur-Complement Block-Cholesky GPTQ (`block_size=16`) from FP32 `[E, N, K]` into row-major NVFP4
    `(packed_u8 [E, N, K//2], scales_e4m3_u8 [E, N, K//16], global_scale_f32 [E])`.
    """
    e_cnt, n_rows, k_dim = w_3d.shape
    assert k_dim % 16 == 0
    nb = k_dim // 16
    dev = w_3d.device

    hp = h_f64.to(device=dev, dtype=torch.float64).clone()
    diag = torch.diag(hp)
    dead = diag <= 0
    if dead.any():
        hp[dead, dead] = 1.0
    damp = max(float(damp_pct * diag[~dead].mean().item()) if (~dead).any() else 1.0, 1e-8)
    idx = torch.arange(k_dim, device=dev)
    hp[idx, idx] += damp
    hinv_u = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(hp)), upper=True).float()
    del hp

    pos_e4 = e4m3_lut[:127]
    pos_e2 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=dev, dtype=torch.float32)
    mids = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=dev, dtype=torch.float32)

    # Headroom factor 1.08 prevents GPTQ block error propagation from saturating E4M3 max (448 * 6)
    amax_e = (w_3d.abs().amax(dim=(1, 2)) * 1.08).clamp(min=1e-12)
    global_scale = (amax_e / (448.0 * 6.0)).float()  # [E]

    packed_list: list[torch.Tensor] = []
    scale_list: list[torch.Tensor] = []
    exp_chunk = 16
    for e0 in range(0, e_cnt, exp_chunk):
        e1 = min(e0 + exp_chunk, e_cnt)
        eb = e1 - e0
        gs = global_scale[e0:e1].view(eb, 1, 1)
        w_work = (w_3d[e0:e1].float() / gs).reshape(eb * n_rows, k_dim).clone()
        if dead.any():
            w_work[:, dead] = 0.0

        codes_all = torch.empty((eb * n_rows, k_dim), dtype=torch.uint8, device=dev)
        scales_all = torch.empty((eb * n_rows, nb), dtype=torch.uint8, device=dev)

        for bi in range(nb):
            b0, b1 = bi * 16, (bi + 1) * 16
            wb = w_work[:, b0:b1]  # [M_r, 16]
            ideal_sc = (wb.abs().amax(dim=-1) / 6.0).clamp(max=448.0)
            base_idx = torch.searchsorted(pos_e4, ideal_sc).clamp(1, 126)

            best_err = torch.full((eb * n_rows,), float("inf"), device=dev)
            best_sc_u8 = base_idx.to(torch.uint8)
            for delta in (-2, -1, 0, 1):
                c_idx = (base_idx + delta).clamp(1, 126)
                c_sc = pos_e4[c_idx].unsqueeze(-1)
                q_i = torch.searchsorted(mids, (wb.abs() / c_sc).clamp(max=6.0))
                qv = torch.copysign(pos_e2[q_i], wb) * c_sc
                er = ((qv - wb) ** 2).mean(dim=-1)
                m = er < best_err
                best_err = torch.where(m, er, best_err)
                best_sc_u8 = torch.where(m, c_idx.to(torch.uint8), best_sc_u8)

            scales_all[:, bi] = best_sc_u8
            f_sc = pos_e4[best_sc_u8.long()].unsqueeze(-1)
            q_mag = torch.searchsorted(mids, (wb.abs() / f_sc).clamp(max=6.0))
            q_deq = torch.copysign(pos_e2[q_mag], wb) * f_sc
            q_u8 = q_mag.to(torch.uint8)
            q_sgn = torch.where((wb < 0) & (q_u8 > 0), torch.full_like(q_u8, 8), torch.zeros_like(q_u8))
            codes_all[:, b0:b1] = q_u8 | q_sgn

            if b1 < k_dim:
                res_b = wb - q_deq
                err_b = torch.linalg.solve_triangular(hinv_u[b0:b1, b0:b1], res_b, upper=True, left=False)
                w_work[:, b1:] -= err_b @ hinv_u[b0:b1, b1:]

        packed_b = (codes_all[:, 0::2] | (codes_all[:, 1::2] << 4)).reshape(eb, n_rows, k_dim // 2)
        packed_list.append(packed_b)
        scale_list.append(scales_all.reshape(eb, n_rows, nb))
        del w_work, codes_all, scales_all

    return torch.cat(packed_list, dim=0).contiguous(), torch.cat(scale_list, dim=0).contiguous(), global_scale.contiguous()


@torch.no_grad()
def gptq_quantize_nvfp4_fc2_from_fc1_gpu(
    x_sub_bf16: torch.Tensor,
    router_w: torch.Tensor,
    w13_deq_bf16: torch.Tensor,
    w2_f32: torch.Tensor,
    e4m3_lut: torch.Tensor,
    situ_beta: float,
    situ_lb: float,
    *,
    expert_batch: int = 16,
    damp_pct: float = 0.08,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-expert Schur-Block-GPTQ (`block_size=16`) for Coda `w2` into row-major NVFP4."""
    n_experts, n_rows, k_dim = w2_f32.shape
    nb = k_dim // 16
    dev = w2_f32.device
    pos_e4 = e4m3_lut[:127]
    pos_e2 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=dev, dtype=torch.float32)
    mids = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=dev, dtype=torch.float32)

    xf = x_sub_bf16.float()
    probs = torch.sigmoid(xf @ router_w.float().T)
    tok_weights = torch.sqrt(probs + 0.05).T  # [128, M_sub]
    xb = x_sub_bf16.to(torch.bfloat16)

    amax_e = (w2_f32.abs().amax(dim=(1, 2)) * 1.08).clamp(min=1e-12)
    global_scale = (amax_e / (448.0 * 6.0)).float()

    pw_list: list[torch.Tensor] = []
    ps_list: list[torch.Tensor] = []
    idx_k = torch.arange(k_dim, device=dev)

    for e0 in range(0, n_experts, expert_batch):
        e1 = min(e0 + expert_batch, n_experts)
        eb = e1 - e0
        gu = torch.einsum("mk,enk->emn", xb, w13_deq_bf16[e0:e1]).float()
        gf, uf = gu[:, :, 0::2], gu[:, :, 1::2]
        act = (situ_beta * torch.tanh(gf / situ_beta)) * torch.sigmoid(gf)
        if situ_lb > 0.0:
            uf = situ_lb * torch.tanh(uf / situ_lb)
        inter_w = (act * uf) * tok_weights[e0:e1, :, None]
        hp = (torch.bmm(inter_w.transpose(1, 2), inter_w) / float(xf.shape[0])).double()
        diag = torch.diagonal(hp, dim1=-2, dim2=-1)
        damp = (damp_pct * diag.clamp(min=0.0).mean(dim=-1, keepdim=True)).clamp(min=1e-8)
        hp[:, idx_k, idx_k] += damp
        hinv_u = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(hp)), upper=True).float()
        del gu, gf, uf, act, inter_w, hp

        gs = global_scale[e0:e1].view(eb, 1, 1)
        w_work = (w2_f32[e0:e1].float() / gs).clone()
        codes_all = torch.empty((eb, n_rows, k_dim), dtype=torch.uint8, device=dev)
        scales_all = torch.empty((eb, n_rows, nb), dtype=torch.uint8, device=dev)

        for bi in range(nb):
            b0, b1 = bi * 16, (bi + 1) * 16
            wb = w_work[:, :, b0:b1]
            ideal_sc = (wb.abs().amax(dim=-1) / 6.0).clamp(max=448.0)
            base_idx = torch.searchsorted(pos_e4, ideal_sc).clamp(1, 126)
            best_err = torch.full((eb, n_rows), float("inf"), device=dev)
            best_sc_u8 = base_idx.to(torch.uint8)
            for delta in (-2, -1, 0, 1):
                c_idx = (base_idx + delta).clamp(1, 126)
                c_sc = pos_e4[c_idx].unsqueeze(-1)
                q_i = torch.searchsorted(mids, (wb.abs() / c_sc).clamp(max=6.0))
                qv = torch.copysign(pos_e2[q_i], wb) * c_sc
                er = ((qv - wb) ** 2).mean(dim=-1)
                m = er < best_err
                best_err = torch.where(m, er, best_err)
                best_sc_u8 = torch.where(m, c_idx.to(torch.uint8), best_sc_u8)

            scales_all[:, :, bi] = best_sc_u8
            f_sc = pos_e4[best_sc_u8.long()].unsqueeze(-1)
            q_mag = torch.searchsorted(mids, (wb.abs() / f_sc).clamp(max=6.0))
            q_deq = torch.copysign(pos_e2[q_mag], wb) * f_sc
            q_u8 = q_mag.to(torch.uint8)
            q_sgn = torch.where((wb < 0) & (q_u8 > 0), torch.full_like(q_u8, 8), torch.zeros_like(q_u8))
            codes_all[:, :, b0:b1] = q_u8 | q_sgn

            if b1 < k_dim:
                res_b = wb - q_deq
                err_b = torch.linalg.solve_triangular(hinv_u[:, b0:b1, b0:b1], res_b, upper=True, left=False)
                w_work[:, :, b1:] -= torch.bmm(err_b, hinv_u[:, b0:b1, b1:])

        pw_list.append(codes_all[:, :, 0::2] | (codes_all[:, :, 1::2] << 4))
        ps_list.append(scales_all)
        del w_work, codes_all, scales_all, hinv_u

    return torch.cat(pw_list, dim=0).contiguous(), torch.cat(ps_list, dim=0).contiguous(), global_scale.contiguous()


@torch.no_grad()
def gptq_quantize_shared_h_gpu(
    w_f32: torch.Tensor,
    h_f64: torch.Tensor,
    *,
    damp_pct: float = 0.05,
    row_chunk: int = 73728,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Schur-Complement Block-Cholesky GPTQ for 2D [N, K] or 3D [E, N, K] weights sharing one [K, K] Hessian.
    Selects exact Hessian-diagonal-weighted MSE-optimal BF16 scale per 32-element block without post-scale
    clipping, then propagates exact conditional block error `-E_b @ U_bb^-1 @ U_{b, >b}` to remaining blocks.
    """
    orig_shape = w_f32.shape
    k_dim = orig_shape[-1]
    assert k_dim % 32 == 0, f"K={k_dim} must be divisible by 32"
    nb = k_dim // 32
    total_rows = int(w_f32.numel() // k_dim)
    w_2d = w_f32.reshape(total_rows, k_dim)
    dev = w_f32.device
    eps = 1e-12

    hp = h_f64.to(device=dev, dtype=torch.float64).clone()
    diag = torch.diag(hp)
    dead = diag <= 0
    if dead.any():
        hp[dead, dead] = 1.0
    damp = max(float(damp_pct * diag[~dead].mean().item()) if (~dead).any() else 1.0, 1e-8)
    idx = torch.arange(k_dim, device=dev)
    hp[idx, idx] += damp
    hinv = torch.cholesky_inverse(torch.linalg.cholesky(hp))
    hinv_u = torch.linalg.cholesky(hinv, upper=True).float()
    del hp, hinv

    packed_chunks: list[torch.Tensor] = []
    scale_chunks: list[torch.Tensor] = []
    ratios = torch.linspace(0.68, 1.12, 20, device=dev)

    for r0 in range(0, total_rows, row_chunk):
        r1 = min(r0 + row_chunk, total_rows)
        m_rows = r1 - r0
        w_work = w_2d[r0:r1].float().clone()
        if dead.any():
            w_work[:, dead] = 0.0

        q_int = torch.empty((m_rows, k_dim), dtype=torch.int8, device=dev)
        scales = torch.empty((m_rows, nb), dtype=torch.bfloat16, device=dev)

        for bi in range(nb):
            b0, b1 = bi * 32, (bi + 1) * 32
            wb = w_work[:, b0:b1]

            amax = wb.abs().amax(dim=-1)
            argmax = wb.abs().argmax(dim=-1, keepdim=True)
            smax = torch.gather(wb, -1, argmax).squeeze(-1)
            best_s = torch.where(smax.abs() < eps, torch.full_like(smax, eps), smax / -8.0).to(torch.bfloat16)
            sf0 = best_s.float().unsqueeze(-1)
            sf0_s = torch.where(sf0.abs() < eps, torch.full_like(sf0, eps), sf0)
            best_err = ((torch.clamp(torch.round(wb / sf0_s), -8, 7) * sf0 - wb) ** 2).mean(dim=-1)

            base = (amax / 7.5).clamp(min=eps)
            for r in ratios:
                sc = (base * r).to(torch.bfloat16)
                scf = sc.float().abs().clamp(min=eps).unsqueeze(-1)
                er = ((torch.clamp(torch.round(wb / scf), -8, 7) * scf - wb) ** 2).mean(dim=-1)
                m = er < best_err
                best_err = torch.where(m, er, best_err)
                best_s = torch.where(m, sc, best_s)

            scales[:, bi] = best_s
            sf = best_s.float().unsqueeze(-1)
            sf_s = torch.where(sf.abs() < eps, torch.full_like(sf, eps), sf)
            qb = torch.clamp(torch.round(wb / sf_s), -8, 7)
            q_int[:, b0:b1] = qb.to(torch.int8)
            if b1 < k_dim:
                res_b = wb - qb * sf
                err_b = torch.linalg.solve_triangular(hinv_u[b0:b1, b0:b1], res_b, upper=True, left=False)
                w_work[:, b1:] -= err_b @ hinv_u[b0:b1, b1:]

        packed_chunks.append(pack_signed_int4_to_u8(q_int))
        scale_chunks.append(scales)
        del w_work, q_int, scales

    packed_all = torch.cat(packed_chunks, dim=0).reshape(*orig_shape[:-1], k_dim // 2)
    scales_all = torch.cat(scale_chunks, dim=0).reshape(*orig_shape[:-1], nb)
    return packed_all, scales_all


@torch.no_grad()
def gptq_quantize_per_expert_h_gpu(
    w_3d: torch.Tensor,
    h_3d: torch.Tensor,
    *,
    damp_pct: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Batched per-expert Schur-Complement Block-Cholesky GPTQ for `w_3d` [E_sub, N, K] with `h_3d` [E_sub, K, K].
    """
    e_cnt, n_rows, k_dim = w_3d.shape
    nb = k_dim // 32
    dev = w_3d.device
    eps = 1e-12

    hp = h_3d.to(device=dev, dtype=torch.float64).clone()
    diag = torch.diagonal(hp, dim1=-2, dim2=-1)
    dead = diag <= 0
    if dead.any():
        eye = torch.eye(k_dim, dtype=torch.bool, device=dev).unsqueeze(0)
        hp = hp.masked_fill(dead.unsqueeze(-1) & eye, 1.0)
    damp = (damp_pct * diag.clamp(min=0.0).mean(dim=-1, keepdim=True)).clamp(min=1e-8)
    idx = torch.arange(k_dim, device=dev)
    hp[:, idx, idx] += damp
    hinv = torch.cholesky_inverse(torch.linalg.cholesky(hp))
    hinv_u = torch.linalg.cholesky(hinv, upper=True).float()
    del hp, hinv

    w_work = w_3d.float().clone()
    if dead.any():
        w_work = w_work.masked_fill(dead.unsqueeze(1), 0.0)

    q_int = torch.empty((e_cnt, n_rows, k_dim), dtype=torch.int8, device=dev)
    scales = torch.empty((e_cnt, n_rows, nb), dtype=torch.bfloat16, device=dev)
    ratios = torch.linspace(0.68, 1.12, 20, device=dev)

    for bi in range(nb):
        b0, b1 = bi * 32, (bi + 1) * 32
        wb = w_work[:, :, b0:b1]

        amax = wb.abs().amax(dim=-1)
        argmax = wb.abs().argmax(dim=-1, keepdim=True)
        smax = torch.gather(wb, -1, argmax).squeeze(-1)
        best_s = torch.where(smax.abs() < eps, torch.full_like(smax, eps), smax / -8.0).to(torch.bfloat16)
        sf0 = best_s.float().unsqueeze(-1)
        sf0_s = torch.where(sf0.abs() < eps, torch.full_like(sf0, eps), sf0)
        best_err = ((torch.clamp(torch.round(wb / sf0_s), -8, 7) * sf0 - wb) ** 2).mean(dim=-1)

        base = (amax / 7.5).clamp(min=eps)
        for r in ratios:
            sc = (base * r).to(torch.bfloat16)
            scf = sc.float().abs().clamp(min=eps).unsqueeze(-1)
            er = ((torch.clamp(torch.round(wb / scf), -8, 7) * scf - wb) ** 2).mean(dim=-1)
            m = er < best_err
            best_err = torch.where(m, er, best_err)
            best_s = torch.where(m, sc, best_s)

        scales[:, :, bi] = best_s
        sf = best_s.float().unsqueeze(-1)
        sf_s = torch.where(sf.abs() < eps, torch.full_like(sf, eps), sf)
        qb = torch.clamp(torch.round(wb / sf_s), -8, 7)
        q_int[:, :, b0:b1] = qb.to(torch.int8)
        if b1 < k_dim:
            res_b = wb - qb * sf
            err_b = torch.linalg.solve_triangular(hinv_u[:, b0:b1, b0:b1], res_b, upper=True, left=False)
            w_work[:, :, b1:] -= torch.bmm(err_b, hinv_u[:, b0:b1, b1:])

    return pack_signed_int4_to_u8(q_int), scales


def causal_short_conv_batched(
    cur_2d: torch.Tensor,
    n_seqs: int,
    seq_len: int,
    w_static_old_to_new: torch.Tensor,
    dyn_newest_to_oldest_3d: torch.Tensor | None = None,
) -> torch.Tensor:
    """Batched causal short conv over `[B * T, C]` without cross-sequence leakage."""
    channels = cur_2d.shape[1]
    w_size = w_static_old_to_new.shape[1]
    cur_3d = cur_2d.reshape(n_seqs, seq_len, channels).float()
    x_pad = F.pad(cur_3d, (0, 0, w_size - 1, 0))  # [B, T + W - 1, C]
    acc = torch.zeros_like(cur_3d)
    wf = w_static_old_to_new.float()
    for k in range(w_size):
        acc = acc + x_pad[:, k : k + seq_len, :] * wf[:, k].view(1, 1, channels)
    if dyn_newest_to_oldest_3d is not None:
        n_heads = dyn_newest_to_oldest_3d.shape[1]
        head_dim = channels // n_heads
        dyn_4d = dyn_newest_to_oldest_3d.reshape(n_seqs, seq_len, n_heads, w_size).float()
        for lag in range(w_size):
            xt = x_pad[:, w_size - 1 - lag : w_size - 1 - lag + seq_len, :].reshape(n_seqs, seq_len, n_heads, head_dim)
            tap = dyn_4d[:, :, :, lag : lag + 1]
            acc = acc + (xt * tap).reshape(n_seqs, seq_len, channels)
    scale = 1.0 / math.sqrt((2 if dyn_newest_to_oldest_3d is not None else 1) * w_size + 1)
    return ((cur_3d + acc) * scale).to(torch.bfloat16).reshape(n_seqs * seq_len, channels)


def rel_gated_sink_attention_batched(
    q_3d: torch.Tensor,  # [B*T, H, D]
    k_3d: torch.Tensor,  # [B*T, H_kv, D]
    v_3d: torch.Tensor,  # [B*T, H_kv, D]
    r_3d: torch.Tensor,  # [B*T, H, d_rel]
    rel_bias: torch.Tensor,  # [d_rel, extent]
    sink_2d: torch.Tensor,  # [B*T, H]
    gate_2d: torch.Tensor,  # [B*T, H*D]
    n_seqs: int,
    seq_len: int,
    is_swa: bool,
    sliding_window: int,
) -> torch.Tensor:
    """Batched exact Inkling2 relative-bias gated-sink GQA over `[B, T, ...]`."""
    _, n_heads, head_dim = q_3d.shape
    n_kv = k_3d.shape[1]
    group = n_heads // n_kv
    extent = rel_bias.shape[1]

    qf = q_3d.reshape(n_seqs, seq_len, n_heads, head_dim).float().permute(0, 2, 1, 3)  # [B, H, T, D]
    kf = k_3d.reshape(n_seqs, seq_len, n_kv, head_dim).float().repeat_interleave(group, dim=2).permute(0, 2, 3, 1)
    vf = v_3d.reshape(n_seqs, seq_len, n_kv, head_dim).float().repeat_interleave(group, dim=2).permute(0, 2, 1, 3)

    scores = torch.matmul(qf, kf) * (head_dim**-0.5)  # [B, H, T, T]

    pos = torch.arange(seq_len, device=q_3d.device)
    dist = pos[:, None] - pos[None, :]
    r_4d = r_3d.reshape(n_seqs, seq_len, n_heads, -1).float()
    rel_table = torch.einsum("bthd,de->bhte", r_4d, rel_bias.float())  # [B, H, T, extent]
    rel_table_pad = F.pad(rel_table, (0, 1), value=0.0)
    dist_idx = torch.where((dist >= 0) & (dist < extent), dist, torch.full_like(dist, extent))
    bias = torch.gather(
        rel_table_pad,
        dim=3,
        index=dist_idx[None, None, :, :].expand(n_seqs, n_heads, seq_len, seq_len),
    )
    scores = scores + bias

    visible = dist >= 0
    if is_swa:
        visible = visible & (dist < sliding_window)
    scores = scores.masked_fill(~visible[None, None, :, :], float("-inf"))

    sink_col = sink_2d.reshape(n_seqs, seq_len, n_heads).float().permute(0, 2, 1).unsqueeze(-1)
    scores_with_sink = torch.cat([scores, sink_col], dim=-1)
    probs = torch.softmax(scores_with_sink, dim=-1)[:, :, :, :seq_len]
    out = torch.matmul(probs, vf).permute(0, 2, 1, 3).reshape(n_seqs * seq_len, n_heads * head_dim)
    out = out * torch.sigmoid(gate_2d.float())
    return out.to(torch.bfloat16)


@torch.no_grad()
def moe_forward_fast_gpu(
    x_bf16: torch.Tensor,
    router_w: torch.Tensor,
    router_b: torch.Tensor,
    w13_all: torch.Tensor,  # [128, 2304, 2304] bf16/f32
    w2_all: torch.Tensor,  # [128, 2304, 1152] bf16/f32
    topk: int,
    route_scale: float,
    situ_beta: float,
    situ_lb: float,
) -> torch.Tensor:
    """Fast GPU MoE forward when layer experts `w13_all`/`w2_all` are already resident on GPU."""
    t_len, hidden = x_bf16.shape
    logits = x_bf16.float() @ router_w.float().T
    probs = torch.sigmoid(logits)
    sel_scores = probs + router_b.float().unsqueeze(0)
    _, top_ids = torch.topk(sel_scores, k=topk, dim=-1, largest=True, sorted=True)
    top_probs = torch.gather(probs, 1, top_ids)
    weights = (top_probs / (top_probs.sum(dim=-1, keepdim=True) + 1e-20)) * route_scale

    out = torch.zeros((t_len, hidden), dtype=torch.float32, device=x_bf16.device)
    xb = x_bf16.to(torch.bfloat16)
    w13_b = w13_all.to(torch.bfloat16)
    w2_b = w2_all.to(torch.bfloat16)

    flat_exp = top_ids.reshape(-1)
    order = torch.argsort(flat_exp)
    sorted_exp = flat_exp[order]
    uniq_e, counts = torch.unique_consecutive(sorted_exp, return_counts=True)
    offsets = torch.cat([torch.zeros(1, dtype=torch.long, device=xb.device), counts.cumsum(0)])
    uniq_list = uniq_e.tolist()
    off_list = offsets.tolist()

    for idx_u, eid in enumerate(uniq_list):
        s0, s1 = off_list[idx_u], off_list[idx_u + 1]
        pos_flat = order[s0:s1]
        tok_idx = pos_flat // topk
        slot_idx = pos_flat % topk
        x_e = xb[tok_idx]
        gu = (x_e @ w13_b[eid].T).float()
        gf, uf = gu[:, 0::2], gu[:, 1::2]
        act = (situ_beta * torch.tanh(gf / situ_beta)) * torch.sigmoid(gf)
        if situ_lb > 0.0:
            uf = situ_lb * torch.tanh(uf / situ_lb)
        inter = (act * uf).to(torch.bfloat16)
        y_e = (inter @ w2_b[eid].T).float()
        out.index_add_(0, tok_idx, y_e * weights[tok_idx, slot_idx].unsqueeze(-1))
    return out.to(torch.bfloat16)


@torch.no_grad()
def gptq_quantize_fc2_from_fc1_gpu(
    x_sub_bf16: torch.Tensor,  # [M_sub (~3072..4096), 2304]
    router_w: torch.Tensor,
    w13_deq_bf16: torch.Tensor,  # [128, 2304, 2304]
    w2_f32: torch.Tensor,  # [128, 2304, 1152]
    situ_beta: float,
    situ_lb: float,
    *,
    expert_batch: int = 16,
    damp_pct: float = 0.04,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-expert full-rank `H_fc2` from quantized `w13_deq_bf16` and GPTQ-quantize `w2_f32`."""
    n_experts = w2_f32.shape[0]
    xf = x_sub_bf16.float()
    probs = torch.sigmoid(xf @ router_w.float().T)  # [M_sub, 128]
    # Router-importance weighting with 0.05 floor guarantees full rank (M_sub > 1152) for all 128 experts!
    tok_weights = torch.sqrt(probs + 0.05).T  # [128, M_sub]

    q2_list: list[torch.Tensor] = []
    s2_list: list[torch.Tensor] = []
    xb = x_sub_bf16.to(torch.bfloat16)

    for e0 in range(0, n_experts, expert_batch):
        e1 = min(e0 + expert_batch, n_experts)
        gu = torch.einsum("mk,enk->emn", xb, w13_deq_bf16[e0:e1]).float()  # [Eb, M_sub, 2304]
        gf, uf = gu[:, :, 0::2], gu[:, :, 1::2]
        act = (situ_beta * torch.tanh(gf / situ_beta)) * torch.sigmoid(gf)
        if situ_lb > 0.0:
            uf = situ_lb * torch.tanh(uf / situ_lb)
        inter = act * uf  # [Eb, M_sub, 1152]
        inter_w = inter * tok_weights[e0:e1, :, None]
        h_fc2 = torch.bmm(inter_w.transpose(1, 2), inter_w) / float(xf.shape[0])
        q_b, s_b = gptq_quantize_per_expert_h_gpu(w2_f32[e0:e1], h_fc2, damp_pct=damp_pct)
        q2_list.append(q_b)
        s2_list.append(s_b)
        del gu, gf, uf, act, inter, inter_w, h_fc2

    return torch.cat(q2_list, dim=0), torch.cat(s2_list, dim=0)


def build_gptq_calibration_tokens(hf_dir: Path, n_seqs: int = 64, seq_len: int = 256) -> torch.Tensor:
    """
    Build `[n_seqs, seq_len]` diverse calibration token sequences strictly from general text
    (`_CORPUS_PASSAGES` + local repository documentation + chat-template `<|thought|>` framing),
    with ZERO overlap with any evaluation dataset (`mmlu_pro_800_prompts.jsonl` or `inkling2_hf_ref.pt`).
    """
    from onnxruntime_genai.models.quantization.kv_cache_calibration import _CORPUS_PASSAGES

    tok, _m, tmp_dir = make_temp_genai_tokenizer(hf_dir)
    try:
        tpl_path = hf_dir / "chat_template.jinja"
        tpl = (
            tpl_path.read_text(encoding="utf-8")
            .replace('else "function"),\n        }', 'else "function")\n        }')
            .replace("eff | float", "eff")
        )

        # Gather diverse academic/math/science/probability/prose passages (ZERO benchmark overlap!)
        import inspect
        import statistics
        import torch.distributions as tdist
        import torch.linalg as tlinalg
        import torch.special as tspecial

        doc_texts: list[str] = [" ".join(p.split()) for p in _CORPUS_PASSAGES]
        for mod in (statistics, np.linalg, np.fft, np.polynomial, tdist, tlinalg, tspecial):
            for _, obj in sorted(inspect.getmembers(mod)):
                doc = getattr(obj, "__doc__", None)
                if isinstance(doc, str) and len(doc) >= 400:
                    doc_texts.append(" ".join(doc.split()))
            if len(doc_texts) >= 180:
                break

        # Half natural multi-domain stream, half chat-formatted `<|thought|>` reasoning blocks
        n_raw = n_seqs // 2
        n_chat = n_seqs - n_raw

        raw_stream: list[int] = []
        for txt in doc_texts:
            raw_stream.extend(tok.encode(txt))
            if len(raw_stream) >= n_raw * (seq_len + 17):
                break
        while len(raw_stream) < n_raw * seq_len:
            raw_stream.extend(raw_stream)

        seqs: list[list[int]] = []
        stride = max(seq_len, (len(raw_stream) - seq_len) // max(n_raw, 1))
        for i in range(n_raw):
            s0 = i * stride
            seqs.append([2, *raw_stream[s0 : s0 + seq_len - 1]])

        for i in range(n_chat):
            passage = doc_texts[i % len(doc_texts)][:1400]
            p2 = doc_texts[(i + 7) % len(doc_texts)][:1400]
            msgs = [
                {"role": "system", "content": "You are a helpful, rigorous scientific and engineering assistant.", "reasoning_effort": 0.2},
                {"role": "user", "content": f"Analyze the key principles and quantitative implications in the following passage:\n\n{passage}"},
            ]
            prompt_str = tok.apply_chat_template(messages=json.dumps(msgs), tools="", add_generation_prompt=True, template_str=tpl)
            thought_cont = (
                f"<|thought|>\nLet us carefully examine the mechanisms and relationships described. "
                f"First, note how the structure interacts with constraints: {p2[:900]}\n<|end_of_thought|>"
                f"Based on this step-by-step analysis, the core mechanism follows directly from conservation and asymptotic scaling."
            )
            ids = list(tok.encode(prompt_str + thought_cont))
            if len(ids) < seq_len:
                ids.extend(raw_stream[i * 131 : i * 131 + (seq_len - len(ids))])
            seqs.append(ids[:seq_len])

        arr = torch.tensor(seqs, dtype=torch.long)
        assert arr.shape == (n_seqs, seq_len)
        return arr
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@torch.no_grad()
def run_sequential_gptq_target_export(
    hf_dir: Path,
    st: SafetensorsMmap,
    device: torch.device,
    dequant_all_hf_experts_fn: Callable,
    prepack_int4_fn: Callable,
    reg_mnb_packed_fn: Callable[[str, torch.Tensor, torch.Tensor], None],
    reg_moe_packed_fn: Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], None],
    reg_layer_misc_fn: Callable[[int], None],
    *,
    reg_moe_nvfp4_fn: Callable | None = None,
    moe_quant: str = "int4",
    n_seqs: int = 64,
    seq_len: int = 256,
    damp_pct: float = 0.08,
    tokenizer_dir: Path | None = None,
) -> None:
    """
    Execute full sequential layer-by-layer + 3-pass looped-core GPTQ across all 24 layers + shared `lm_head`.
    Calls `reg_mnb_packed_fn`, `reg_moe_packed_fn`, and `reg_layer_misc_fn` to stream directly into `model.onnx.data`.
    Calibration text is tokenized with the tokenizer assets in `tokenizer_dir` (defaults to `hf_dir`).
    """
    t0 = time.perf_counter()
    cfg = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg["text_config"]
    quant_cfg = json.loads((hf_dir / "hf_quant_config.json").read_text(encoding="utf-8"))
    nvfp4_layers: set[int] = set()
    for grp in quant_cfg["model"]["parameter_groups"]:
        if grp.get("weight_transform") == "nvfp4_nearest":
            for tname in grp.get("tensors", []):
                if ".layers." in tname:
                    nvfp4_layers.add(int(tname.split(".layers.")[1].split(".")[0]))

    eps = float(tcfg["rms_norm_eps"])
    local_ids = set(tcfg["local_layer_ids"])
    is_swa_24 = [i in local_ids for i in range(24)]
    block_sz = int(tcfg["n_layers_per_attn_res_block"])
    swa_win = int(tcfg["sliding_window_size"])
    qk_clip = float(tcfg["qk_l2_clip_threshold"])
    rel_clip = float(tcfg["rel_l2_clip_threshold"])
    n_floor = float(tcfg["log_scaling_n_floor"])
    alpha = float(tcfg["log_scaling_alpha"])
    topk = int(tcfg["num_experts_per_tok"])
    route_scale = float(tcfg["route_scale"])
    situ_beta = float(tcfg["mlp_gate_softcap"])
    situ_lb = float(tcfg["mlp_up_softcap"])
    unpadded_vocab = int(tcfg["unpadded_vocab_size"])
    lm_padded_vocab = ((unpadded_vocab + 63) // 64) * 64
    hidden = int(tcfg["hidden_size"])
    loop_cfg = tcfg["loop_config"]
    core_start, core_end, n_passes = int(loop_cfg["core_start"]), int(loop_cfg["core_end"]), int(loop_cfg["num_passes"])

    print(f"  [GPTQ] Building {n_seqs}x{seq_len} ({n_seqs * seq_len} tokens) diverse calibration batch...", flush=True)
    cal_ids = build_gptq_calibration_tokens(tokenizer_dir or hf_dir, n_seqs=n_seqs, seq_len=seq_len)
    m_tot = n_seqs * seq_len
    pos_1d = torch.arange(seq_len, device=device, dtype=torch.float32)
    tau = (1.0 + alpha * torch.log(torch.clamp(pos_1d / n_floor, min=1.0))).repeat(n_seqs).view(m_tot, 1, 1)

    emb_w = st.tensor("model.llm.embed.weight", device)
    emb_n = st.tensor("model.llm.embed_norm.weight", device)
    cur = rms_norm(emb_w[cal_ids.reshape(-1).to(device)], emb_n, eps)  # [M_tot, 2304] bf16
    del emb_w, emb_n

    e4m3_lut = torch.from_numpy(_E4M3_LUT).to(device=device)
    e2m1_lut = torch.from_numpy(_E2M1_LUT).to(device=device)
    cp_q = st.tensor("model.llm.middle_cycle_cross_pass_queries", device)
    cp_kv = st.tensor("model.llm.middle_cycle_cross_pass_kv_queries", device)

    def add_hessian(x_2d: torch.Tensor, acc: torch.Tensor | None = None) -> torch.Tensor:
        xf = x_2d.float()
        h = (xf.T @ xf).double() / float(xf.shape[0])
        h_cpu = h.cpu()
        return h_cpu if acc is None else (acc + h_cpu)

    def attn_inputs_for_layer(ip: int, cur_in: torch.Tensor, blocks: list[torch.Tensor], msgs: torch.Tensor | None):
        lp = f"model.llm.layers.{ip}"
        is_swa = is_swa_24[ip]
        if ip == 0:
            raw_ins = [cur_in, cur_in, cur_in]
        else:
            aq = st.tensor(f"model.llm.attn_res.attn_queries.{ip - 1}", device).reshape(-1, hidden)
            mixed = attn_res_mix(blocks, cur_in, aq, eps)
            raw_ins = [mixed[0], mixed[0], mixed[0]] if mixed.shape[0] == 1 else [mixed[0], mixed[1], mixed[2]]
        if msgs is not None:
            for j, cname in enumerate(("attn", "k", "v")):
                raw_ins[j] = loop_control(
                    raw_ins[j],
                    msgs[j],
                    st.tensor(f"{lp}.controllers.{cname}.down_weight", device),
                    st.tensor(f"{lp}.controllers.{cname}.gain_weight", device),
                    st.tensor(f"{lp}.controllers.{cname}.forget_weight", device),
                    eps,
                )
        if is_swa:
            anw = st.tensor(f"{lp}.attn_norm.weight", device)
            if msgs is not None:
                return [rms_norm(raw_ins[j], anw, eps) for j in range(3)]
            n0 = rms_norm(raw_ins[0], anw, eps)
            return [n0, n0, n0]
        return [
            rms_norm(raw_ins[0], st.tensor(f"{lp}.q_input_norm.weight", device), eps),
            rms_norm(raw_ins[1], st.tensor(f"{lp}.k_input_norm.weight", device), eps),
            rms_norm(raw_ins[2], st.tensor(f"{lp}.v_input_norm.weight", device), eps),
        ]

    def attn_tail_from_qkvrg(
        ip: int,
        inputs_3: list[torch.Tensor],
        q_raw: torch.Tensor,
        k_raw: torch.Tensor,
        v_raw: torch.Tensor,
        r_raw: torch.Tensor,
        gate_raw: torch.Tensor,
    ) -> torch.Tensor:
        lp = f"model.llm.layers.{ip}"
        is_swa = is_swa_24[ip]
        wsink = st.tensor(f"{lp}.attn.attn_sink_proj.weight", device)
        sink_raw = (inputs_3[0].float() @ wsink.float().T).to(torch.bfloat16)
        if is_swa:
            kw = st.tensor(f"{lp}.attn.k_sconv.weight", device).squeeze(1)
            vw = st.tensor(f"{lp}.attn.v_sconv.weight", device).squeeze(1)
            k_conv = causal_short_conv_batched(k_raw, n_seqs, seq_len, kw, None)
            v_conv = causal_short_conv_batched(v_raw, n_seqs, seq_len, vw, None)
        else:
            kw = st.tensor(f"{lp}.attn.k_sconv.static_w", device).flip(0).T.contiguous()
            vw = st.tensor(f"{lp}.attn.v_sconv.static_w", device).flip(0).T.contiguous()
            kp = st.tensor(f"{lp}.attn.k_sconv.weight_proj", device)
            vp = st.tensor(f"{lp}.attn.v_sconv.weight_proj", device)
            kd = (inputs_3[1].float() @ kp.float().T).reshape(m_tot, 8, 4)
            vd = (inputs_3[2].float() @ vp.float().T).reshape(m_tot, 8, 4)
            k_conv = causal_short_conv_batched(k_raw, n_seqs, seq_len, kw, kd)
            v_conv = causal_short_conv_batched(v_raw, n_seqs, seq_len, vw, vd)

        q_c = l2_clip(q_raw.reshape(m_tot, 24, 128), st.tensor(f"{lp}.attn.q_l2_clip.scale", device), qk_clip)
        k_c = l2_clip(k_conv.reshape(m_tot, 8, 128), None, qk_clip)
        v_c = rms_norm(v_conv.reshape(m_tot, 8, 128), None, eps)
        r_c = l2_clip(r_raw.reshape(m_tot, 24, 16), st.tensor(f"{lp}.attn.rel_l2_clip.scale", device), rel_clip)
        if not is_swa:
            q_c = (q_c.float() * tau).to(torch.bfloat16)
            r_c = (r_c.float() * tau).to(torch.bfloat16)

        return rel_gated_sink_attention_batched(
            q_c,
            k_c,
            v_c,
            r_c,
            st.tensor(f"{lp}.attn.rel_logits_proj.proj", device),
            sink_raw,
            gate_raw,
            n_seqs,
            seq_len,
            is_swa,
            swa_win,
        )

    def post_attn_to_cur_m(
        ip: int,
        inp_sa: torch.Tensor,
        attn_val: torch.Tensor,
        wo_bf16: torch.Tensor,
        blocks: list[torch.Tensor],
        msgs: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lp = f"model.llm.layers.{ip}"
        attn_proj = (attn_val.to(torch.bfloat16) @ wo_bf16.to(torch.bfloat16).T).to(torch.bfloat16)
        attn_out = causal_short_conv_batched(attn_proj, n_seqs, seq_len, st.tensor(f"{lp}.attn_sconv.weight", device).squeeze(1), None)
        if ip % block_sz == 0:
            blocks.append(inp_sa)
            cur_mid = attn_out
        else:
            cur_mid = (inp_sa.float() + attn_out.float()).to(torch.bfloat16)

        mq = st.tensor(f"model.llm.attn_res.mlp_queries.{ip}", device).reshape(1, hidden)
        cur_m = attn_res_mix(blocks, cur_mid, mq, eps)[0]
        if msgs is not None:
            cur_m = loop_control(
                cur_m,
                msgs[3],
                st.tensor(f"{lp}.controllers.mlp.down_weight", device),
                st.tensor(f"{lp}.controllers.mlp.gain_weight", device),
                st.tensor(f"{lp}.controllers.mlp.forget_weight", device),
                eps,
            )
        cur_m = rms_norm(cur_m, st.tensor(f"{lp}.mlp_norm.weight", device), eps)
        return cur_mid, cur_m

    def finish_mlp_sublayer(
        ip: int,
        cur_mid: torch.Tensor,
        cur_m: torch.Tensor,
        w13_bf16: torch.Tensor,
        w2_bf16: torch.Tensor,
    ) -> torch.Tensor:
        lp = f"model.llm.layers.{ip}"
        moe_out = moe_forward_fast_gpu(
            cur_m,
            st.tensor(f"{lp}.mlp.gate.weight", device),
            st.tensor(f"{lp}.mlp.gate.bias", device),
            w13_bf16,
            w2_bf16,
            topk,
            route_scale,
            situ_beta,
            situ_lb,
        )
        ffn_out = causal_short_conv_batched(moe_out, n_seqs, seq_len, st.tensor(f"{lp}.mlp_sconv.weight", device).squeeze(1), None)
        return (cur_mid.float() + ffn_out.float()).to(torch.bfloat16)

    def quantize_single_visit_layer(ip: int, cur_in: torch.Tensor, blocks: list[torch.Tensor]) -> torch.Tensor:
        tl = time.perf_counter()
        lp = f"model.llm.layers.{ip}"
        is_swa = is_swa_24[ip]
        is_nvfp4 = ip in nvfp4_layers

        inputs_3 = attn_inputs_for_layer(ip, cur_in, blocks, None)
        wq = st.tensor(f"{lp}.attn.wq_du.weight", device).float()
        wk = st.tensor(f"{lp}.attn.wk_dv.weight", device).float()
        wv = st.tensor(f"{lp}.attn.wv_dv.weight", device).float()
        wr = st.tensor(f"{lp}.attn.wr_du.weight", device).float()
        wgate = st.tensor(f"{lp}.attn.gate_attn.weight", device).float()

        h_q = add_hessian(inputs_3[0])
        if is_swa:
            w_qkvrg = torch.cat([wq, wk, wv, wr, wgate], dim=0)
            q_p, s_p = gptq_quantize_shared_h_gpu(w_qkvrg, h_q, damp_pct=damp_pct)
            reg_mnb_packed_fn(f"phys.{ip}.qkvrg", prepack_int4_fn(q_p), s_p)
            w_deq = dequant_packed_u8_bf16(q_p, s_p)
            qkvrg_out = inputs_3[0].to(torch.bfloat16) @ w_deq.T
            q_raw, kv_raw, r_raw, gate_raw = torch.split(qkvrg_out, [3072, 2048, 384, 3072], dim=-1)
            k_raw, v_raw = kv_raw[:, :1024], kv_raw[:, 1024:]
            del w_qkvrg, q_p, s_p, w_deq, qkvrg_out
        else:
            w_qrg = torch.cat([wq, wr, wgate], dim=0)
            qp, sp = gptq_quantize_shared_h_gpu(w_qrg, h_q, damp_pct=damp_pct)
            reg_mnb_packed_fn(f"phys.{ip}.qrg", prepack_int4_fn(qp), sp)
            qrg_out = inputs_3[0].to(torch.bfloat16) @ dequant_packed_u8_bf16(qp, sp).T
            q_raw, r_raw, gate_raw = torch.split(qrg_out, [3072, 384, 3072], dim=-1)

            hk = add_hessian(inputs_3[1])
            qk, sk = gptq_quantize_shared_h_gpu(wk, hk, damp_pct=damp_pct)
            reg_mnb_packed_fn(f"phys.{ip}.wk", prepack_int4_fn(qk), sk)
            k_raw = inputs_3[1].to(torch.bfloat16) @ dequant_packed_u8_bf16(qk, sk).T

            hv = add_hessian(inputs_3[2])
            qv, sv = gptq_quantize_shared_h_gpu(wv, hv, damp_pct=damp_pct)
            reg_mnb_packed_fn(f"phys.{ip}.wv", prepack_int4_fn(qv), sv)
            v_raw = inputs_3[2].to(torch.bfloat16) @ dequant_packed_u8_bf16(qv, sv).T
            del w_qrg, qp, sp, qk, sk, qv, sv, qrg_out
        del wq, wk, wv, wr, wgate

        attn_val = attn_tail_from_qkvrg(ip, inputs_3, q_raw, k_raw, v_raw, r_raw, gate_raw)
        del inputs_3, q_raw, k_raw, v_raw, r_raw, gate_raw

        wo = st.tensor(f"{lp}.attn.wo_ud.weight", device).float()
        h_wo = add_hessian(attn_val)
        q_wo, s_wo = gptq_quantize_shared_h_gpu(wo, h_wo, damp_pct=damp_pct)
        reg_mnb_packed_fn(f"phys.{ip}.wo", prepack_int4_fn(q_wo), s_wo)
        wo_deq = dequant_packed_u8_bf16(q_wo, s_wo)
        del wo, q_wo, s_wo

        cur_mid, cur_m = post_attn_to_cur_m(ip, cur_in, attn_val, wo_deq, blocks, None)
        del attn_val, wo_deq

        ep_pfx = f"{lp}.mlp.experts"
        w13_f = dequant_all_hf_experts_fn(st, ep_pfx, "w13", is_nvfp4, device, e4m3_lut, e2m1_lut)
        w2_f = dequant_all_hf_experts_fn(st, ep_pfx, "w2", is_nvfp4, device, e4m3_lut, e2m1_lut)
        if moe_quant == "nvfp4":
            assert reg_moe_nvfp4_fn is not None
            if is_nvfp4:
                # Zero-loss pass-through of native HF NVFP4 expert weights + E4M3 block scales + outer global scales!
                reg_moe_nvfp4_fn(ip, None, None, None, None, None, None)
                w13_deq = w13_f.to(torch.bfloat16)
                w2_deq = w2_f.to(torch.bfloat16)
                del w13_f, w2_f
            else:
                # Coda layers 20..23 (MXFP8 in HF) -> Schur-Block-GPTQ into row-major NVFP4 (block_size=16)!
                h_fc1 = add_hessian(cur_m)
                pw1, ps1, pg1 = gptq_quantize_nvfp4_shared_h_gpu(w13_f, h_fc1, e4m3_lut, damp_pct=damp_pct)
                w13_deq = dequant_nvfp4_gpu(pw1, ps1, pg1, e4m3_lut, e2m1_lut)
                del w13_f
                sub_step = max(1, m_tot // 4096)
                pw2, ps2, pg2 = gptq_quantize_nvfp4_fc2_from_fc1_gpu(
                    cur_m[::sub_step],
                    st.tensor(f"{lp}.mlp.gate.weight", device),
                    w13_deq,
                    w2_f,
                    e4m3_lut,
                    situ_beta,
                    situ_lb,
                    damp_pct=damp_pct,
                )
                w2_deq = dequant_nvfp4_gpu(pw2, ps2, pg2, e4m3_lut, e2m1_lut)
                del w2_f
                reg_moe_nvfp4_fn(ip, pw1, ps1, pg1, pw2, ps2, pg2)
                del pw1, ps1, pg1, pw2, ps2, pg2
        else:
            h_fc1 = add_hessian(cur_m)
            q1, s1 = gptq_quantize_shared_h_gpu(w13_f, h_fc1, damp_pct=damp_pct)
            w13_deq = dequant_packed_u8_bf16(q1, s1)
            pw1 = prepack_int4_fn(q1)
            del w13_f, q1

            sub_step = max(1, m_tot // 4096)
            q2, s2 = gptq_quantize_fc2_from_fc1_gpu(
                cur_m[::sub_step],
                st.tensor(f"{lp}.mlp.gate.weight", device),
                w13_deq,
                w2_f,
                situ_beta,
                situ_lb,
                damp_pct=damp_pct,
            )
            w2_deq = dequant_packed_u8_bf16(q2, s2)
            pw2 = prepack_int4_fn(q2)
            del w2_f, q2

            reg_moe_packed_fn(ip, pw1, s1, pw2, s2)
            del pw1, s1, pw2, s2
        reg_layer_misc_fn(ip)

        cur_out = finish_mlp_sublayer(ip, cur_mid, cur_m, w13_deq, w2_deq)
        del cur_mid, cur_m, w13_deq, w2_deq
        torch.cuda.empty_cache()
        print(f"  [GPTQ] Quantized & prepacked single-visit layer {ip:2d}/23 in {time.perf_counter() - tl:.2f}s", flush=True)
        return cur_out

    # === Stage 1: Prelude layers 0..5 ===
    blocks: list[torch.Tensor] = []
    for ip in range(0, core_start):
        cur = quantize_single_visit_layer(ip, cur, blocks)

    # === Stage 2: Looped Core layers 6..17 (3 passes = 36 visits!) ===
    t_core = time.perf_counter()
    print(f"  [GPTQ] Collecting 3-pass looped Hessians across core layers {core_start}..{core_end - 1}...", flush=True)
    prelude_cur = cur.clone()
    prelude_blocks = [b.clone() for b in blocks]

    core_hq: dict[int, torch.Tensor] = {}
    core_hk: dict[int, torch.Tensor] = {}
    core_hv: dict[int, torch.Tensor] = {}
    core_hwo: dict[int, torch.Tensor] = {}
    core_hfc1: dict[int, torch.Tensor] = {}
    core_curm_sub: dict[int, list[torch.Tensor]] = {ip: [] for ip in range(core_start, core_end)}
    sub_per_pass = 1368  # 3 * 1368 = 4104 diverse multi-pass tokens per core layer!
    sub_idx = torch.linspace(0, m_tot - 1, sub_per_pass, device=device).long()

    for p in range(n_passes):
        bank: list[torch.Tensor] = []
        bank_out: torch.Tensor | None = None
        if p > 0:
            bank = list(blocks[len(prelude_blocks) + 1 :])
            bank_out = cur
            cur = prelude_cur.clone()
            blocks = [b.clone() for b in prelude_blocks]
        for ip in range(core_start, core_end):
            lp = f"model.llm.layers.{ip}"
            is_nvfp4 = ip in nvfp4_layers
            msgs = None
            if p > 0:
                ci = ip - core_start
                mq4 = torch.stack([cp_q[2 * ci], cp_kv[2 * ci], cp_kv[2 * ci + 1], cp_q[2 * ci + 1]], dim=0)
                assert bank_out is not None
                msgs = attn_res_mix(bank, bank_out, mq4, eps)

            inputs_3 = attn_inputs_for_layer(ip, cur, blocks, msgs)
            core_hq[ip] = add_hessian(inputs_3[0], core_hq.get(ip))
            core_hk[ip] = add_hessian(inputs_3[1], core_hk.get(ip))
            core_hv[ip] = add_hessian(inputs_3[2], core_hv.get(ip))

            wq = st.tensor(f"{lp}.attn.wq_du.weight", device)
            wk = st.tensor(f"{lp}.attn.wk_dv.weight", device)
            wv = st.tensor(f"{lp}.attn.wv_dv.weight", device)
            wr = st.tensor(f"{lp}.attn.wr_du.weight", device)
            wgate = st.tensor(f"{lp}.attn.gate_attn.weight", device)
            q_raw = inputs_3[0].to(torch.bfloat16) @ wq.to(torch.bfloat16).T
            k_raw = inputs_3[1].to(torch.bfloat16) @ wk.to(torch.bfloat16).T
            v_raw = inputs_3[2].to(torch.bfloat16) @ wv.to(torch.bfloat16).T
            r_raw = inputs_3[0].to(torch.bfloat16) @ wr.to(torch.bfloat16).T
            gate_raw = inputs_3[0].to(torch.bfloat16) @ wgate.to(torch.bfloat16).T
            del wq, wk, wv, wr, wgate

            attn_val = attn_tail_from_qkvrg(ip, inputs_3, q_raw, k_raw, v_raw, r_raw, gate_raw)
            del inputs_3, q_raw, k_raw, v_raw, r_raw, gate_raw
            core_hwo[ip] = add_hessian(attn_val, core_hwo.get(ip))

            wo = st.tensor(f"{lp}.attn.wo_ud.weight", device)
            cur_mid, cur_m = post_attn_to_cur_m(ip, cur, attn_val, wo, blocks, msgs)
            del attn_val, wo

            core_hfc1[ip] = add_hessian(cur_m, core_hfc1.get(ip))
            core_curm_sub[ip].append(cur_m[sub_idx].cpu())

            ep_pfx = f"{lp}.mlp.experts"
            w13_f = dequant_all_hf_experts_fn(st, ep_pfx, "w13", is_nvfp4, device, e4m3_lut, e2m1_lut)
            w2_f = dequant_all_hf_experts_fn(st, ep_pfx, "w2", is_nvfp4, device, e4m3_lut, e2m1_lut)
            cur = finish_mlp_sublayer(ip, cur_mid, cur_m, w13_f, w2_f)
            del cur_mid, cur_m, w13_f, w2_f
        print(f"    [GPTQ] Collected core pass {p + 1}/{n_passes} ({time.perf_counter() - t_core:.1f}s)", flush=True)

    # Quantize core layers 6..17 using accumulated 3-pass Hessians and save dequantized CPU/disk cache for clean re-forward!
    with tempfile.TemporaryDirectory(prefix="inkling2_gptq_core_") as _core_tmp:
        core_deq_dir = Path(_core_tmp)
        for ip in range(core_start, core_end):
            tl = time.perf_counter()
            lp = f"model.llm.layers.{ip}"
            is_nvfp4 = ip in nvfp4_layers

            wq = st.tensor(f"{lp}.attn.wq_du.weight", device).float()
            wk = st.tensor(f"{lp}.attn.wk_dv.weight", device).float()
            wv = st.tensor(f"{lp}.attn.wv_dv.weight", device).float()
            wr = st.tensor(f"{lp}.attn.wr_du.weight", device).float()
            wgate = st.tensor(f"{lp}.attn.gate_attn.weight", device).float()

            layer_deq: dict[str, torch.Tensor] = {}
            w_qrg = torch.cat([wq, wr, wgate], dim=0)
            qp, sp = gptq_quantize_shared_h_gpu(w_qrg, core_hq.pop(ip), damp_pct=damp_pct)
            reg_mnb_packed_fn(f"phys.{ip}.qrg", prepack_int4_fn(qp), sp)
            layer_deq["qrg"] = dequant_packed_u8_bf16(qp, sp).cpu()

            qk, sk = gptq_quantize_shared_h_gpu(wk, core_hk.pop(ip), damp_pct=damp_pct)
            reg_mnb_packed_fn(f"phys.{ip}.wk", prepack_int4_fn(qk), sk)
            layer_deq["wk"] = dequant_packed_u8_bf16(qk, sk).cpu()

            qv, sv = gptq_quantize_shared_h_gpu(wv, core_hv.pop(ip), damp_pct=damp_pct)
            reg_mnb_packed_fn(f"phys.{ip}.wv", prepack_int4_fn(qv), sv)
            layer_deq["wv"] = dequant_packed_u8_bf16(qv, sv).cpu()
            del w_qrg, qp, sp, qk, sk, qv, sv
            del wq, wk, wv, wr, wgate

            wo = st.tensor(f"{lp}.attn.wo_ud.weight", device).float()
            q_wo, s_wo = gptq_quantize_shared_h_gpu(wo, core_hwo.pop(ip), damp_pct=damp_pct)
            reg_mnb_packed_fn(f"phys.{ip}.wo", prepack_int4_fn(q_wo), s_wo)
            layer_deq["wo"] = dequant_packed_u8_bf16(q_wo, s_wo).cpu()
            del wo, q_wo, s_wo

            ep_pfx = f"{lp}.mlp.experts"
            w13_f = dequant_all_hf_experts_fn(st, ep_pfx, "w13", is_nvfp4, device, e4m3_lut, e2m1_lut)
            w2_f = dequant_all_hf_experts_fn(st, ep_pfx, "w2", is_nvfp4, device, e4m3_lut, e2m1_lut)
            if moe_quant == "nvfp4" and is_nvfp4:
                assert reg_moe_nvfp4_fn is not None
                core_hfc1.pop(ip, None)
                core_curm_sub.pop(ip, None)
                reg_moe_nvfp4_fn(ip, None, None, None, None, None, None)
                w13_deq = w13_f.to(torch.bfloat16)
                w2_deq = w2_f.to(torch.bfloat16)
                del w13_f, w2_f
            else:
                q1, s1 = gptq_quantize_shared_h_gpu(w13_f, core_hfc1.pop(ip), damp_pct=damp_pct)
                w13_deq = dequant_packed_u8_bf16(q1, s1)
                pw1 = prepack_int4_fn(q1)
                del w13_f, q1

                cur_m_3p = torch.cat(core_curm_sub.pop(ip), dim=0).to(device)
                q2, s2 = gptq_quantize_fc2_from_fc1_gpu(
                    cur_m_3p,
                    st.tensor(f"{lp}.mlp.gate.weight", device),
                    w13_deq,
                    w2_f,
                    situ_beta,
                    situ_lb,
                    damp_pct=damp_pct,
                )
                w2_deq = dequant_packed_u8_bf16(q2, s2)
                pw2 = prepack_int4_fn(q2)
                del w2_f, q2, cur_m_3p

                reg_moe_packed_fn(ip, pw1, s1, pw2, s2)
                del pw1, s1, pw2, s2
            reg_layer_misc_fn(ip)

            layer_deq["w13"] = w13_deq.cpu()
            layer_deq["w2"] = w2_deq.cpu()
            torch.save(layer_deq, core_deq_dir / f"core_{ip}.pt")
            del layer_deq, w13_deq, w2_deq
            torch.cuda.empty_cache()
            print(f"  [GPTQ] Quantized & prepacked 3-pass core layer {ip:2d}/23 in {time.perf_counter() - tl:.2f}s", flush=True)

        # Re-forward 3 passes through the QUANTIZED core layers 6..17 so Coda layers 18..23 get exact quantized activations!
        print("  [GPTQ] Re-forwarding 3 loop passes through quantized core layers 6..17...", flush=True)
        cur = prelude_cur
        blocks = prelude_blocks
        for p in range(n_passes):
            bank = []
            bank_out = None
            if p > 0:
                bank = list(blocks[len(prelude_blocks) + 1 :])
                bank_out = cur
                cur = prelude_cur.clone()
                blocks = [b.clone() for b in prelude_blocks]
            for ip in range(core_start, core_end):
                msgs = None
                if p > 0:
                    ci = ip - core_start
                    mq4 = torch.stack([cp_q[2 * ci], cp_kv[2 * ci], cp_kv[2 * ci + 1], cp_q[2 * ci + 1]], dim=0)
                    assert bank_out is not None
                    msgs = attn_res_mix(bank, bank_out, mq4, eps)
                inputs_3 = attn_inputs_for_layer(ip, cur, blocks, msgs)
                ld = torch.load(core_deq_dir / f"core_{ip}.pt", map_location=device, weights_only=False)
                qrg_out = inputs_3[0].to(torch.bfloat16) @ ld["qrg"].T
                q_raw, r_raw, gate_raw = torch.split(qrg_out, [3072, 384, 3072], dim=-1)
                k_raw = inputs_3[1].to(torch.bfloat16) @ ld["wk"].T
                v_raw = inputs_3[2].to(torch.bfloat16) @ ld["wv"].T
                attn_val = attn_tail_from_qkvrg(ip, inputs_3, q_raw, k_raw, v_raw, r_raw, gate_raw)
                cur_mid, cur_m = post_attn_to_cur_m(ip, cur, attn_val, ld["wo"], blocks, msgs)
                cur = finish_mlp_sublayer(ip, cur_mid, cur_m, ld["w13"], ld["w2"])
                del ld, inputs_3, q_raw, k_raw, v_raw, r_raw, gate_raw, attn_val, cur_mid, cur_m
    del prelude_cur, prelude_blocks

    # === Stage 3: Coda layers 18..23 ===
    for ip in range(core_end, 24):
        cur = quantize_single_visit_layer(ip, cur, blocks)

    # === Stage 4: Shared LM head (`lm_head.MatMul`) from quantized 48-visit final hidden states ===
    tl = time.perf_counter()
    out_q = st.tensor("model.llm.attn_res.output_query", device).reshape(1, hidden)
    final_h = rms_norm(attn_res_mix(blocks, cur, out_q, eps)[0], st.tensor("model.llm.norm.weight", device), eps)
    h_lm = add_hessian(final_h)
    del blocks, cur, final_h
    torch.cuda.empty_cache()

    unembed_full = st.tensor("model.llm.unembed.weight", device=device).float()[:unpadded_vocab]
    if lm_padded_vocab > unpadded_vocab:
        pad_z = torch.zeros((lm_padded_vocab - unpadded_vocab, hidden), dtype=torch.float32, device=device)
        unembed_full = torch.cat([unembed_full, pad_z], dim=0)
    q_lm, s_lm = gptq_quantize_shared_h_gpu(unembed_full, h_lm, damp_pct=damp_pct, row_chunk=50016)
    reg_mnb_packed_fn("lm_head.MatMul", prepack_int4_fn(q_lm), s_lm)
    del unembed_full, q_lm, s_lm
    torch.cuda.empty_cache()
    print(
        f"  [GPTQ] Quantized & prepacked shared lm_head in {time.perf_counter() - tl:.2f}s "
        f"(total GPTQ time: {time.perf_counter() - t0:.1f}s)",
        flush=True,
    )
