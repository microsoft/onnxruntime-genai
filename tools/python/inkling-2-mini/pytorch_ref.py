#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""
Low-RAM PyTorch CUDA reference forward pass and KLD validator for Inkling-2-Mini
(target looped MoE model + DSpark recurrent Markov block drafter).

Streams layers via mmap onto CUDA so peak host RAM stays < 2 GB and peak GPU VRAM < 4 GB.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import mmap
import os
import shutil
import struct
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ModuleNotFoundError as exc:  # allows non-PyTorch package/config helpers on ARM64
    if exc.name != "torch":
        raise
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from gguf_utils import MmapGgufReader  # noqa: E402
from inkling2_runtime import setup_windows_dlls  # noqa: E402

_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _e4m3_fn_lut() -> np.ndarray:
    codes = np.arange(256, dtype=np.uint8)
    exp = ((codes & 0x7F) >> 3).astype(np.int32)
    man = (codes & 7).astype(np.float32)
    vals = np.where(exp == 0, np.ldexp(man, -9), np.ldexp(1.0 + man / 8.0, exp - 7))
    vals = np.where((codes & 0x80) != 0, -vals, vals)
    vals[(codes & 0x7F) == 0x7F] = np.nan
    return vals.astype(np.float32)


_E4M3_LUT = _e4m3_fn_lut()


class SafetensorsMmap:
    """Memory-mapped safetensors reader that never loads the whole file into RAM."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._fh = open(self.path, "rb")  # noqa: SIM115
        try:
            header_len = struct.unpack("<Q", self._fh.read(8))[0]
            self.header = json.loads(self._fh.read(header_len))
            self.header.pop("__metadata__", None)
            self.data_start = 8 + header_len
            self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        except Exception:
            self._fh.close()
            raise

    def __enter__(self) -> SafetensorsMmap:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        gc.collect()
        self._mm.close()
        self._fh.close()

    def tensor(self, name: str, device: torch.device | str = "cuda") -> torch.Tensor:
        if torch is None:
            raise RuntimeError("PyTorch is required to read safetensors as tensors")
        info = self.header[name]
        off0, off1 = info["data_offsets"]
        raw = self._mm[self.data_start + off0 : self.data_start + off1]
        arr_u8 = np.frombuffer(raw, dtype=np.uint8)
        t_u8 = torch.from_numpy(arr_u8.copy()).to(device=device)
        dt = info["dtype"]
        shape = tuple(info["shape"])
        dtype_map = {
            "F32": torch.float32,
            "F16": torch.float16,
            "BF16": torch.bfloat16,
            "U8": torch.uint8,
            "I32": torch.int32,
            "I64": torch.int64,
        }
        if dt == "F8_E4M3":
            return t_u8.reshape(shape)  # returned as uint8 raw E4M3FN codes
        return t_u8.view(dtype_map[dt]).reshape(shape)


def rms_norm(x: torch.Tensor, weight: torch.Tensor | None = None, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * inv
    if weight is not None:
        y = y * weight.float()
    return y.to(torch.bfloat16)


def l2_clip(x: torch.Tensor, scale: torch.Tensor | None, threshold: float, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    if scale is not None:
        xf = xf * scale.float()
    norm = torch.sqrt(xf.pow(2).sum(dim=-1, keepdim=True))
    factor = torch.clamp(threshold / (norm + eps), min=0.0, max=1.0)
    return (xf * factor).to(torch.bfloat16)


def attn_res_mix(blocks: list[torch.Tensor], cur: torch.Tensor, query: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Inkling2 AttnRes mix:
      blocks: list of [T, D] bf16
      cur: [T, D] bf16
      query: [Q, D] fp32
    Returns [Q, T, D] bf16 (or [T, D] if Q==1 and squeezed by caller).
    """
    states = torch.stack([*blocks, cur], dim=1).float()  # [T, N_src, D]
    states_norm = states * torch.rsqrt(states.pow(2).mean(dim=-1, keepdim=True) + eps)
    q = query.float()  # [Q, D]
    scores = torch.einsum("tnd,qd->tqn", states_norm, q) * (states.shape[-1] ** -0.5)
    probs = torch.softmax(scores, dim=-1)  # [T, Q, N_src]
    mixed = torch.einsum("tqn,tnd->qtd", probs, states_norm)  # [Q, T, D]
    return mixed.to(torch.bfloat16)


def loop_control(
    cur: torch.Tensor,
    msg: torch.Tensor,
    w_down: torch.Tensor,
    w_gain: torch.Tensor,
    w_forget: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Cross-pass gated controller:
      w_down: [rank, 2*D], w_gain: [D, rank], w_forget: [D, rank] (torch [out, in] layout)
    """
    c_n = rms_norm(cur, None, eps).float()
    m_n = rms_norm(msg, None, eps).float()
    gate_in = torch.cat([c_n, m_n], dim=-1)  # [T, 2D]
    gate = gate_in @ w_down.float().T  # [T, rank]
    gain = torch.tanh(gate @ w_gain.float().T)
    forget = torch.tanh(gate @ w_forget.float().T)
    out = (1.0 - forget) * cur.float() + gain * msg.float()
    return out.to(torch.bfloat16)


def causal_short_conv(
    cur: torch.Tensor,
    w_static_lag_old_to_new: torch.Tensor,
    dyn_newest_to_oldest: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Single-sequence causal short conv (prefill/full-sequence reference, zero history before pos 0):
      cur: [T, C] bf16
      w_static_lag_old_to_new: [C, W] where k=0 is oldest (t-(W-1)) and k=W-1 is newest (t)
      dyn_newest_to_oldest: optional [T, H_kv, W] where l=0 is newest (t) and l=W-1 is oldest
    """
    t_len, channels = cur.shape
    w_size = w_static_lag_old_to_new.shape[1]
    x_pad = F.pad(cur.float(), (0, 0, w_size - 1, 0))  # [T + W - 1, C]
    acc = torch.zeros((t_len, channels), dtype=torch.float32, device=cur.device)
    wf = w_static_lag_old_to_new.float()  # [C, W]
    for k in range(w_size):
        # k=0 -> lag W-1 (x_pad[0:T]), k=W-1 -> lag 0 (x_pad[W-1:T+W-1])
        xt = x_pad[k : k + t_len]
        acc = acc + xt * wf[:, k][None, :]
    if dyn_newest_to_oldest is not None:
        dynf = dyn_newest_to_oldest.float()  # [T, H, W]
        n_heads = dynf.shape[1]
        head_dim = channels // n_heads
        for lag in range(w_size):
            xt = x_pad[w_size - 1 - lag : w_size - 1 - lag + t_len].reshape(t_len, n_heads, head_dim)
            tap = dynf[:, :, lag : lag + 1]
            acc = acc + (xt * tap).reshape(t_len, channels)
    scale = 1.0 / math.sqrt((2 if dyn_newest_to_oldest is not None else 1) * w_size + 1)
    return ((cur.float() + acc) * scale).to(torch.bfloat16)


def rel_gated_sink_attention(
    q: torch.Tensor,  # [T, H, D] bf16 (already L2-clipped and *tau if full)
    k: torch.Tensor,  # [T, H_kv, D] bf16 (already L2-clipped)
    v: torch.Tensor,  # [T, H_kv, D] bf16 (already RMS-normed)
    r: torch.Tensor,  # [T, H, d_rel] bf16 (already L2-clipped and *tau if full)
    rel_bias: torch.Tensor,  # [d_rel, extent] fp32/bf16, col d = distance d
    sink: torch.Tensor,  # [T, H] bf16/fp32
    gate: torch.Tensor,  # [T, H*D] bf16
    is_swa: bool,
    sliding_window: int,
) -> torch.Tensor:
    """Exact single-sequence Inkling2 relative-bias gated-sink GQA."""
    t_len, n_heads, head_dim = q.shape
    n_kv = k.shape[1]
    group = n_heads // n_kv
    extent = rel_bias.shape[1]

    qf = q.float().permute(1, 0, 2)  # [H, T, D]
    kf = k.float().repeat_interleave(group, dim=1).permute(1, 2, 0)  # [H, D, T]
    vf = v.float().repeat_interleave(group, dim=1).permute(1, 0, 2)  # [H, T, D]

    scores = torch.bmm(qf, kf) * (head_dim**-0.5)  # [H, T, T]

    pos = torch.arange(t_len, device=q.device)
    dist = pos[:, None] - pos[None, :]  # [T_q, T_k]
    rel_table = torch.einsum("thd,de->hte", r.float(), rel_bias.float())  # [H, T, extent]
    rel_table_pad = F.pad(rel_table, (0, 1), value=0.0)  # [H, T, extent + 1]
    dist_idx = torch.where((dist >= 0) & (dist < extent), dist, torch.full_like(dist, extent))
    bias = torch.gather(
        rel_table_pad,
        dim=2,
        index=dist_idx[None, :, :].expand(n_heads, t_len, t_len),
    )
    scores = scores + bias

    visible = dist >= 0
    if is_swa:
        visible = visible & (dist < sliding_window)
    scores = scores.masked_fill(~visible[None, :, :], float("-inf"))

    # Per-token attention sink: denom includes exp(sink[t, h])
    sink_col = sink.float().permute(1, 0).unsqueeze(-1)  # [H, T, 1]
    scores_with_sink = torch.cat([scores, sink_col], dim=-1)  # [H, T, T + 1]
    probs = torch.softmax(scores_with_sink, dim=-1)[:, :, :t_len]
    out = torch.bmm(probs, vf).permute(1, 0, 2).reshape(t_len, n_heads * head_dim)  # [T, H*D]
    out = out * torch.sigmoid(gate.float())
    return out.to(torch.bfloat16)


def moe_situ_forward(
    x: torch.Tensor,  # [T, D] bf16
    router_w: torch.Tensor,  # [E, D] f32/bf16
    router_b: torch.Tensor,  # [E] f32
    topk: int,
    route_scale: float,
    situ_beta: float,
    situ_lb: float,
    eval_expert_fn,
) -> torch.Tensor:
    """Exact Inkling2 MoE forward given a callback `eval_expert_fn(e, x_e) -> (gate_e, up_e, down_w_e)`."""
    t_len, hidden = x.shape
    logits = x.float() @ router_w.float().T  # [T, E]
    probs = torch.sigmoid(logits)
    sel_scores = probs + router_b.float()[None, :]
    _, top_ids = torch.topk(sel_scores, k=topk, dim=-1, largest=True, sorted=True)  # [T, K]
    top_probs = torch.gather(probs, 1, top_ids)
    weights = (top_probs / (top_probs.sum(dim=-1, keepdim=True) + 1e-20)) * route_scale  # [T, K]

    out = torch.zeros((t_len, hidden), dtype=torch.float32, device=x.device)
    unique_experts = torch.unique(top_ids).tolist()
    xb = x.to(torch.bfloat16)
    for e in unique_experts:
        mask = top_ids == e  # [T, K]
        tok_idx, slot_idx = torch.where(mask)
        x_e = xb[tok_idx]  # [R, D]
        gate_e, up_e, down_fn = eval_expert_fn(int(e), x_e)
        gf = gate_e.to(torch.bfloat16).float()
        uf = up_e.to(torch.bfloat16).float()
        act = (situ_beta * torch.tanh(gf / situ_beta)) * torch.sigmoid(gf)
        if situ_lb > 0.0:
            uf = situ_lb * torch.tanh(uf / situ_lb)
        inter = (act * uf).to(torch.bfloat16)
        y_e = down_fn(inter).to(torch.bfloat16).float()  # [R, D]
        w_e = weights[tok_idx, slot_idx].unsqueeze(-1)
        out.index_add_(0, tok_idx, y_e * w_e)
    return out.to(torch.bfloat16)


def _dequant_hf_expert(
    st: SafetensorsMmap,
    prefix: str,
    proj: str,
    expert_id: int,
    is_nvfp4: bool,
    device: torch.device,
    e4m3_lut: torch.Tensor,
    e2m1_lut: torch.Tensor,
) -> torch.Tensor:
    """Dequantize a single routed expert weight [out_rows, cols] from HF safetensors to BF16 on GPU."""
    info_w = st.header[f"{prefix}.{proj}_weight"]
    info_s = st.header[f"{prefix}.{proj}_weight_scale"]
    n_exp, rows, packed_cols = info_w["shape"]
    _, s_rows, s_cols = info_s["shape"]
    assert s_rows == rows

    def slice_exp(info, eid, elem_bytes=1):
        off0, _ = info["data_offsets"]
        row_bytes = rows * (info["shape"][2] * elem_bytes)
        start = st.data_start + off0 + eid * row_bytes
        raw = st._mm[start : start + row_bytes]
        return torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy()).to(device=device)

    w_u8 = slice_exp(info_w, expert_id, 1).reshape(rows, packed_cols)
    s_u8 = slice_exp(info_s, expert_id, 1).reshape(rows, s_cols)
    if is_nvfp4:
        blk_scale = e4m3_lut[s_u8.long()]  # [rows, cols // 16]
        lo = e2m1_lut[(w_u8 & 0xF).long()]
        hi = e2m1_lut[(w_u8 >> 4).long()]
        vals = torch.stack([lo, hi], dim=-1).reshape(rows, s_cols, 16) * blk_scale[:, :, None]
        amax = st.tensor(f"{prefix}.{proj}_weight_amax", device=device)[expert_id].float()
        denom = st.tensor(f"{prefix}.{proj}_weight_outer_scale_denominator", device=device)[0].float()
        vals = vals.reshape(rows, -1) * (amax / denom)
        return vals.to(torch.bfloat16)
    else:
        vals = e4m3_lut[w_u8.long()].reshape(rows, s_cols, 32)
        blk_scale = torch.ldexp(torch.ones_like(s_u8, dtype=torch.float32), s_u8.to(torch.int32) - 127)
        vals = (vals * blk_scale[:, :, None]).reshape(rows, -1)
        return vals.to(torch.bfloat16)


def forward_hf_pytorch(
    hf_dir: Path,
    input_ids: torch.Tensor,  # [T] long on cuda
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run exact HF Inkling-2-Mini text forward pass, returning (logits [T, 200058] fp32, aux [T, 9216] bf16)."""
    cfg = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg["text_config"]
    mtp_cfg = cfg["mtp_config"]
    quant_cfg = json.loads((hf_dir / "hf_quant_config.json").read_text(encoding="utf-8"))

    nvfp4_layers: set[int] = set()
    for grp in quant_cfg["model"]["parameter_groups"]:
        if grp.get("weight_transform") == "nvfp4_nearest":
            for tname in grp.get("tensors", []):
                if ".layers." in tname:
                    lid = int(tname.split(".layers.")[1].split(".")[0])
                    nvfp4_layers.add(lid)

    st = SafetensorsMmap(hf_dir / "model-00001-of-00001.safetensors")
    with st:
        e4m3_lut = torch.from_numpy(_E4M3_LUT).to(device=device)
        e2m1_lut = torch.from_numpy(_E2M1_LUT).to(device=device)
        eps = float(tcfg["rms_norm_eps"])
        local_ids = set(tcfg["local_layer_ids"])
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
        softcap = float(tcfg["final_logit_softcapping"])
        unpadded_vocab = int(tcfg["unpadded_vocab_size"])
        loop_cfg = tcfg["loop_config"]
        core_start, core_end, n_passes = loop_cfg["core_start"], loop_cfg["core_end"], loop_cfg["num_passes"]
        target_taps = set(mtp_cfg["target_layer_ids"])

        t_len = input_ids.shape[0]
        pos = torch.arange(t_len, device=device, dtype=torch.float32)
        tau = (1.0 + alpha * torch.log(torch.clamp((pos + 1.0) / n_floor, min=1.0))).reshape(t_len, 1, 1)

        # Gather only input_ids rows from embed.weight to save VRAM
        emb_info = st.header["model.llm.embed.weight"]
        hidden = int(tcfg["hidden_size"])
        emb_rows = []
        off0 = st.data_start + emb_info["data_offsets"][0]
        for tid in input_ids.cpu().tolist():
            r_off = off0 + tid * hidden * 2
            emb_rows.append(np.frombuffer(st._mm[r_off : r_off + hidden * 2], dtype=np.uint16).copy())
        emb_u16 = torch.from_numpy(np.stack(emb_rows, axis=0)).to(device=device)
        cur = rms_norm(emb_u16.view(torch.bfloat16), st.tensor("model.llm.embed_norm.weight", device), eps)

        cp_q = st.tensor("model.llm.middle_cycle_cross_pass_queries", device)  # [24, D]
        cp_kv = st.tensor("model.llm.middle_cycle_cross_pass_kv_queries", device)  # [24, D]

        aux_list: list[torch.Tensor] = []

        def run_phys_layer(
            ip: int,
            visit_idx: int,
            cur_in: torch.Tensor,
            blocks: list[torch.Tensor],
            messages: torch.Tensor | None,
        ) -> torch.Tensor:
            if visit_idx in target_taps:
                aux_list.append(cur_in.clone())

            lp = f"model.llm.layers.{ip}"
            is_swa = ip in local_ids
            inp_sa = cur_in

            if ip == 0:
                inputs = [cur_in, cur_in, cur_in]
            else:
                aq = st.tensor(f"model.llm.attn_res.attn_queries.{ip - 1}", device).reshape(-1, hidden)
                mixed = attn_res_mix(blocks, cur_in, aq, eps)  # [1 or 3, T, D]
                inputs = [mixed[0 if is_swa else j] for j in range(3)]

            if messages is not None:
                # messages: [4, T, D] -> 0=attn(q), 1=k, 2=v, 3=mlp
                for j, cname in enumerate(("attn", "k", "v")):
                    inputs[j] = loop_control(
                        inputs[j],
                        messages[j],
                        st.tensor(f"{lp}.controllers.{cname}.down_weight", device),
                        st.tensor(f"{lp}.controllers.{cname}.gain_weight", device),
                        st.tensor(f"{lp}.controllers.{cname}.forget_weight", device),
                        eps,
                    )

            if is_swa:
                anorm_w = st.tensor(f"{lp}.attn_norm.weight", device)
                if messages is not None:
                    inputs = [rms_norm(inputs[j], anorm_w, eps) for j in range(3)]
                else:
                    n0 = rms_norm(inputs[0], anorm_w, eps)
                    inputs = [n0, n0, n0]
            else:
                inputs = [
                    rms_norm(inputs[0], st.tensor(f"{lp}.q_input_norm.weight", device), eps),
                    rms_norm(inputs[1], st.tensor(f"{lp}.k_input_norm.weight", device), eps),
                    rms_norm(inputs[2], st.tensor(f"{lp}.v_input_norm.weight", device), eps),
                ]

            wq = st.tensor(f"{lp}.attn.wq_du.weight", device)
            wk = st.tensor(f"{lp}.attn.wk_dv.weight", device)
            wv = st.tensor(f"{lp}.attn.wv_dv.weight", device)
            wr = st.tensor(f"{lp}.attn.wr_du.weight", device)
            wgate = st.tensor(f"{lp}.attn.gate_attn.weight", device)
            wsink = st.tensor(f"{lp}.attn.attn_sink_proj.weight", device)
            wo = st.tensor(f"{lp}.attn.wo_ud.weight", device)

            q_raw = (inputs[0].float() @ wq.float().T).to(torch.bfloat16)
            k_raw = (inputs[1].float() @ wk.float().T).to(torch.bfloat16)
            v_raw = (inputs[2].float() @ wv.float().T).to(torch.bfloat16)
            r_raw = (inputs[0].float() @ wr.float().T).to(torch.bfloat16)
            gate_raw = (inputs[0].float() @ wgate.float().T).to(torch.bfloat16)
            sink_raw = (inputs[0].float() @ wsink.float().T).to(torch.bfloat16)

            if is_swa:
                kw = st.tensor(f"{lp}.attn.k_sconv.weight", device).squeeze(1)
                vw = st.tensor(f"{lp}.attn.v_sconv.weight", device).squeeze(1)
                k_conv = causal_short_conv(k_raw, kw, None)
                v_conv = causal_short_conv(v_raw, vw, None)
            else:
                # static_w in HF is [4, 1024] newest-to-oldest -> flip(0).T = [1024, 4] oldest-to-newest
                kw = st.tensor(f"{lp}.attn.k_sconv.static_w", device).flip(0).T.contiguous()
                vw = st.tensor(f"{lp}.attn.v_sconv.static_w", device).flip(0).T.contiguous()
                kp = st.tensor(f"{lp}.attn.k_sconv.weight_proj", device)  # [32, 2304] = [8, 4, 2304]
                vp = st.tensor(f"{lp}.attn.v_sconv.weight_proj", device)
                kd = (inputs[1].float() @ kp.float().T).reshape(t_len, 8, 4)
                vd = (inputs[2].float() @ vp.float().T).reshape(t_len, 8, 4)
                k_conv = causal_short_conv(k_raw, kw, kd)
                v_conv = causal_short_conv(v_raw, vw, vd)

            q_c = l2_clip(q_raw.reshape(t_len, 24, 128), st.tensor(f"{lp}.attn.q_l2_clip.scale", device), qk_clip)
            k_c = l2_clip(k_conv.reshape(t_len, 8, 128), None, qk_clip)
            v_c = rms_norm(v_conv.reshape(t_len, 8, 128), None, eps)
            r_c = l2_clip(r_raw.reshape(t_len, 24, 16), st.tensor(f"{lp}.attn.rel_l2_clip.scale", device), rel_clip)
            if not is_swa:
                q_c = (q_c.float() * tau).to(torch.bfloat16)
                r_c = (r_c.float() * tau).to(torch.bfloat16)

            attn_val = rel_gated_sink_attention(
                q_c,
                k_c,
                v_c,
                r_c,
                st.tensor(f"{lp}.attn.rel_logits_proj.proj", device),  # [16, 1024]
                sink_raw,
                gate_raw,
                is_swa,
                swa_win,
            )
            attn_proj = (attn_val.float() @ wo.float().T).to(torch.bfloat16)
            attn_out = causal_short_conv(attn_proj, st.tensor(f"{lp}.attn_sconv.weight", device).squeeze(1), None)

            if ip % block_sz == 0:
                blocks.append(inp_sa)
                cur_mid = attn_out
            else:
                cur_mid = (inp_sa.float() + attn_out.float()).to(torch.bfloat16)

            ffn_inp = cur_mid
            mq = st.tensor(f"model.llm.attn_res.mlp_queries.{ip}", device).reshape(1, hidden)
            cur_m = attn_res_mix(blocks, cur_mid, mq, eps)[0]
            if messages is not None:
                cur_m = loop_control(
                    cur_m,
                    messages[3],
                    st.tensor(f"{lp}.controllers.mlp.down_weight", device),
                    st.tensor(f"{lp}.controllers.mlp.gain_weight", device),
                    st.tensor(f"{lp}.controllers.mlp.forget_weight", device),
                    eps,
                )
            cur_m = rms_norm(cur_m, st.tensor(f"{lp}.mlp_norm.weight", device), eps)

            is_nvfp4 = ip in nvfp4_layers
            ep_prefix = f"{lp}.mlp.experts"

            def eval_hf_expert(eid: int, x_e: torch.Tensor):
                w13 = _dequant_hf_expert(st, ep_prefix, "w13", eid, is_nvfp4, device, e4m3_lut, e2m1_lut)
                # HF w13 rows are interleaved [gate_0, up_0, gate_1, up_1, ...]
                gu = x_e.float() @ w13.float().T  # [R, 2*inter]
                g_e = gu[:, 0::2]
                u_e = gu[:, 1::2]

                def down_fn(inter_bf16: torch.Tensor) -> torch.Tensor:
                    w2 = _dequant_hf_expert(st, ep_prefix, "w2", eid, is_nvfp4, device, e4m3_lut, e2m1_lut)
                    return (inter_bf16.float() @ w2.float().T).to(torch.bfloat16)

                return g_e, u_e, down_fn

            moe_out = moe_situ_forward(
                cur_m,
                st.tensor(f"{lp}.mlp.gate.weight", device),
                st.tensor(f"{lp}.mlp.gate.bias", device),
                topk,
                route_scale,
                situ_beta,
                situ_lb,
                eval_hf_expert,
            )
            ffn_out = causal_short_conv(moe_out, st.tensor(f"{lp}.mlp_sconv.weight", device).squeeze(1), None)
            return (ffn_inp.float() + ffn_out.float()).to(torch.bfloat16)

        blocks: list[torch.Tensor] = []
        visit = 0
        for ip in range(0, core_start):
            cur = run_phys_layer(ip, visit, cur, blocks, None)
            visit += 1

        prelude = cur
        prelude_blocks = list(blocks)
        for p in range(n_passes):
            bank: list[torch.Tensor] = []
            bank_out: torch.Tensor | None = None
            if p > 0:
                bank = list(blocks[len(prelude_blocks) + 1 :])
                bank_out = cur
                cur = prelude
                blocks = list(prelude_blocks)
            for ip in range(core_start, core_end):
                msgs = None
                if p > 0:
                    ci = ip - core_start
                    mq4 = torch.stack([cp_q[2 * ci], cp_kv[2 * ci], cp_kv[2 * ci + 1], cp_q[2 * ci + 1]], dim=0)
                    assert bank_out is not None
                    msgs = attn_res_mix(bank, bank_out, mq4, eps)  # [4, T, D]
                cur = run_phys_layer(ip, visit, cur, blocks, msgs)
                visit += 1

        for ip in range(core_end, int(tcfg["num_hidden_layers"])):
            cur = run_phys_layer(ip, visit, cur, blocks, None)
            visit += 1

        assert visit == 48
        out_q = st.tensor("model.llm.attn_res.output_query", device).reshape(1, hidden)
        final_h = rms_norm(attn_res_mix(blocks, cur, out_q, eps)[0], st.tensor("model.llm.norm.weight", device), eps)
        if 48 in target_taps:
            aux_list.append(final_h.clone())

        # Stream unembed in chunks to keep peak VRAM tiny
        unembed_info = st.header["model.llm.unembed.weight"]
        u_off0 = st.data_start + unembed_info["data_offsets"][0]
        logit_chunks = []
        chunk_v = 16384
        for v0 in range(0, unpadded_vocab, chunk_v):
            v1 = min(v0 + chunk_v, unpadded_vocab)
            n_bytes = (v1 - v0) * hidden * 2
            raw_u = st._mm[u_off0 + v0 * hidden * 2 : u_off0 + v0 * hidden * 2 + n_bytes]
            w_chunk = (
                torch.from_numpy(np.frombuffer(raw_u, dtype=np.uint16).copy())
                .to(device=device)
                .view(torch.bfloat16)
                .reshape(v1 - v0, hidden)
            )
            lc = final_h.float() @ w_chunk.float().T
            lc = softcap * torch.tanh(lc / softcap)
            logit_chunks.append(lc)
        logits = torch.cat(logit_chunks, dim=-1)  # [T, 200058] fp32
        aux = torch.cat(aux_list, dim=-1)  # [T, 9216] bf16
        return logits, aux

def forward_gguf_pytorch(
    gguf_path: Path,
    input_ids: torch.Tensor,  # [T] long on cuda
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run exact Inkling-2-Mini forward pass from a quantized GGUF file (IQ4_XS or Q4_K_M)."""
    with MmapGgufReader(gguf_path) as gr:
        meta = gr.metadata
        arch = meta["general.architecture"]
        is_mainline = arch == "inkling2_loop"
        pfx = arch

        eps = float(meta[f"{pfx}.attention.layer_norm_rms_epsilon"])
        swa_pat = meta[f"{pfx}.attention.sliding_window_pattern"]
        is_swa_24 = list(swa_pat[:24])
        block_sz = int(meta[f"{pfx}.attn_res.block_size"])
        swa_win = int(meta[f"{pfx}.attention.sliding_window"])
        qk_clip = float(meta[f"{pfx}.attention.qk_clip"])
        rel_clip = float(meta[f"{pfx}.attention.relative_clip"])
        n_floor = float(meta[f"{pfx}.attention.log_scale_floor"])
        alpha = float(meta[f"{pfx}.attention.log_scale_alpha"])
        topk = int(meta[f"{pfx}.expert_used_count"])
        route_scale = float(meta[f"{pfx}.expert_weights_scale"])
        situ_beta = float(meta[f"{pfx}.activation.situ_beta"])
        situ_lb = float(meta[f"{pfx}.activation.situ_linear_beta"])
        softcap = float(meta[f"{pfx}.final_logit_softcapping"])
        unpadded_vocab = int(meta[f"{pfx}.vocab_size_unpadded"])
        hidden = int(meta[f"{pfx}.embedding_length"])
        inter = int(meta[f"{pfx}.expert_feed_forward_length"])
        core_start = int(meta[f"{pfx}.loop.start" if is_mainline else f"{pfx}.loop.core_start"])
        core_end = int(meta[f"{pfx}.loop.end" if is_mainline else f"{pfx}.loop.core_end"])
        n_passes = int(meta[f"{pfx}.loop.count" if is_mainline else f"{pfx}.num_loops"])

        t_len = input_ids.shape[0]
        pos = torch.arange(t_len, device=device, dtype=torch.float32)
        tau = (1.0 + alpha * torch.log(torch.clamp((pos + 1.0) / n_floor, min=1.0))).reshape(t_len, 1, 1)

        # Gather token embeddings directly by row from GGUF token_embd.weight
        emb_ti = gr.tensors["token_embd.weight"]
        emb_rb = emb_ti["row_bytes"]
        emb_off0 = emb_ti["data_offset"]
        emb_raw = b"".join(
            gr._mm[emb_off0 + tid * emb_rb : emb_off0 + (tid + 1) * emb_rb]
            for tid in input_ids.cpu().tolist()
        )
        from gguf_utils import dequant_gguf_bytes_torch

        emb_rows = dequant_gguf_bytes_torch(emb_raw, emb_ti["ggml_type"], (t_len, hidden), device, torch.bfloat16)
        cur = rms_norm(emb_rows, gr.dequant("token_embd_norm.weight", device, torch.float32), eps)

        cp_q: torch.Tensor | None = None
        cp_kv: torch.Tensor | None = None
        if not is_mainline:
            cp_q = gr.dequant("loop_res_query.weight", device, torch.float32)  # [24, 2304]
            cp_kv = gr.dequant("loop_kv_res_query.weight", device, torch.float32)  # [24, 2304]

        aux_list: list[torch.Tensor] = []
        target_taps = {5, 23, 41, 48}

        def run_phys_layer(
            ip: int,
            visit_idx: int,
            cur_in: torch.Tensor,
            blocks: list[torch.Tensor],
            messages: torch.Tensor | None,
        ) -> torch.Tensor:
            if visit_idx in target_taps:
                aux_list.append(cur_in.clone())

            bp = f"blk.{ip}"
            is_swa = bool(is_swa_24[ip])
            inp_sa = cur_in

            if ip == 0:
                inputs = [cur_in, cur_in, cur_in]
            else:
                aq = gr.dequant(f"{bp}.attn_res_query.weight", device, torch.float32).reshape(-1, hidden)
                mixed = attn_res_mix(blocks, cur_in, aq, eps)
                inputs = [mixed[0 if is_swa else j] for j in range(3)]

            if messages is not None:
                ctrl_names = ("q_ctrl", "k_ctrl", "v_ctrl") if is_mainline else ("attn", "k", "v")
                for j, cn in enumerate(ctrl_names):
                    inputs[j] = loop_control(
                        inputs[j],
                        messages[j],
                        gr.dequant(f"{bp}.loop_{cn}_down.weight", device, torch.float32),
                        gr.dequant(f"{bp}.loop_{cn}_gain.weight", device, torch.float32),
                        gr.dequant(f"{bp}.loop_{cn}_forget.weight", device, torch.float32),
                        eps,
                    )

            if is_swa:
                anorm_w = gr.dequant(f"{bp}.attn_norm.weight", device, torch.float32)
                if messages is not None:
                    inputs = [rms_norm(inputs[j], anorm_w, eps) for j in range(3)]
                else:
                    n0 = rms_norm(inputs[0], anorm_w, eps)
                    inputs = [n0, n0, n0]
            else:
                inputs = [
                    rms_norm(inputs[0], gr.dequant(f"{bp}.attn_q_inp_norm.weight", device, torch.float32), eps),
                    rms_norm(inputs[1], gr.dequant(f"{bp}.attn_k_inp_norm.weight", device, torch.float32), eps),
                    rms_norm(inputs[2], gr.dequant(f"{bp}.attn_v_inp_norm.weight", device, torch.float32), eps),
                ]

            wq = gr.dequant(f"{bp}.attn_q.weight", device, torch.bfloat16)
            wk = gr.dequant(f"{bp}.attn_k.weight", device, torch.bfloat16)
            wv = gr.dequant(f"{bp}.attn_v.weight", device, torch.bfloat16)
            wr = gr.dequant(f"{bp}.attn_rel.weight", device, torch.bfloat16)
            wgate = gr.dequant(f"{bp}.attn_gate.weight", device, torch.bfloat16)
            wsink = gr.dequant(f"{bp}.attn_sink_proj.weight", device, torch.bfloat16)
            wo = gr.dequant(f"{bp}.attn_output.weight", device, torch.bfloat16)

            q_raw = (inputs[0].float() @ wq.float().T).to(torch.bfloat16)
            k_raw = (inputs[1].float() @ wk.float().T).to(torch.bfloat16)
            v_raw = (inputs[2].float() @ wv.float().T).to(torch.bfloat16)
            r_raw = (inputs[0].float() @ wr.float().T).to(torch.bfloat16)
            gate_raw = (inputs[0].float() @ wgate.float().T).to(torch.bfloat16)
            sink_raw = (inputs[0].float() @ wsink.float().T).to(torch.bfloat16)

            kw = gr.dequant(f"{bp}.attn_k_conv.weight", device, torch.float32)  # [1024, 4] already oldest-to-newest
            vw = gr.dequant(f"{bp}.attn_v_conv.weight", device, torch.float32)
            if is_swa:
                k_conv = causal_short_conv(k_raw, kw, None)
                v_conv = causal_short_conv(v_raw, vw, None)
            else:
                kp = gr.dequant(f"{bp}.attn_k_conv_proj.weight", device, torch.bfloat16)  # [32, 2304]
                vp = gr.dequant(f"{bp}.attn_v_conv_proj.weight", device, torch.bfloat16)
                kd = (inputs[1].float() @ kp.float().T).reshape(t_len, 8, 4)
                vd = (inputs[2].float() @ vp.float().T).reshape(t_len, 8, 4)
                k_conv = causal_short_conv(k_raw, kw, kd)
                v_conv = causal_short_conv(v_raw, vw, vd)

            q_c = l2_clip(q_raw.reshape(t_len, 24, 128), gr.dequant(f"{bp}.attn_q_clip.weight", device), qk_clip)
            k_c = l2_clip(k_conv.reshape(t_len, 8, 128), None, qk_clip)
            v_c = rms_norm(v_conv.reshape(t_len, 8, 128), None, eps)
            r_c = l2_clip(r_raw.reshape(t_len, 24, 16), gr.dequant(f"{bp}.attn_rel_clip.weight", device), rel_clip)
            if not is_swa:
                q_c = (q_c.float() * tau).to(torch.bfloat16)
                r_c = (r_c.float() * tau).to(torch.bfloat16)

            # In GGUF, attn_rel_bias.weight has c_shape [1024, 16] -> transpose to [16, 1024]
            rel_bias = gr.dequant(f"{bp}.attn_rel_bias.weight", device, torch.float32).T.contiguous()
            attn_val = rel_gated_sink_attention(q_c, k_c, v_c, r_c, rel_bias, sink_raw, gate_raw, is_swa, swa_win)
            attn_proj = (attn_val.float() @ wo.float().T).to(torch.bfloat16)
            attn_out = causal_short_conv(
                attn_proj, gr.dequant(f"{bp}.attn_post_conv.weight", device, torch.float32), None
            )

            if ip % block_sz == 0:
                blocks.append(inp_sa)
                cur_mid = attn_out
            else:
                cur_mid = (inp_sa.float() + attn_out.float()).to(torch.bfloat16)

            ffn_inp = cur_mid
            mq = gr.dequant(f"{bp}.ffn_res_query.weight", device, torch.float32).reshape(1, hidden)
            cur_m = attn_res_mix(blocks, cur_mid, mq, eps)[0]
            if messages is not None:
                mcn = "ffn_ctrl" if is_mainline else "mlp"
                cur_m = loop_control(
                    cur_m,
                    messages[3],
                    gr.dequant(f"{bp}.loop_{mcn}_down.weight", device, torch.float32),
                    gr.dequant(f"{bp}.loop_{mcn}_gain.weight", device, torch.float32),
                    gr.dequant(f"{bp}.loop_{mcn}_forget.weight", device, torch.float32),
                    eps,
                )
            cur_m = rms_norm(cur_m, gr.dequant(f"{bp}.ffn_norm.weight", device, torch.float32), eps)

            gu_ti = gr.tensors[f"{bp}.ffn_gate_up_exps.weight"]
            dn_ti = gr.tensors[f"{bp}.ffn_down_exps.weight"]
            gu_s = (
                gr.dequant(f"{bp}.ffn_gate_up_exps.scale", device, torch.float32)
                if f"{bp}.ffn_gate_up_exps.scale" in gr.tensors
                else None
            )
            dn_s = (
                gr.dequant(f"{bp}.ffn_down_exps.scale", device, torch.float32)
                if f"{bp}.ffn_down_exps.scale" in gr.tensors
                else None
            )

            def eval_gguf_expert(eid: int, x_e: torch.Tensor):
                gu_exp_bytes = 2 * inter * gu_ti["row_bytes"]
                gu_off = gu_ti["data_offset"] + eid * gu_exp_bytes
                gu_w = dequant_gguf_bytes_torch(
                    gr._mm[gu_off : gu_off + gu_exp_bytes],
                    gu_ti["ggml_type"],
                    (2 * inter, hidden),
                    device,
                    torch.float32,
                )
                if gu_s is not None:
                    gu_w = gu_w * gu_s[eid]
                # GGUF stores [0:inter] = gate, [inter:2*inter] = up
                proj_gu = x_e.float() @ gu_w.to(torch.bfloat16).float().T
                g_e = proj_gu[:, :inter]
                u_e = proj_gu[:, inter:]

                def down_fn(inter_bf16: torch.Tensor) -> torch.Tensor:
                    dn_exp_bytes = hidden * dn_ti["row_bytes"]
                    dn_off = dn_ti["data_offset"] + eid * dn_exp_bytes
                    dn_w = dequant_gguf_bytes_torch(
                        gr._mm[dn_off : dn_off + dn_exp_bytes],
                        dn_ti["ggml_type"],
                        (hidden, inter),
                        device,
                        torch.float32,
                    )
                    if dn_s is not None:
                        dn_w = dn_w * dn_s[eid]
                    return (inter_bf16.float() @ dn_w.to(torch.bfloat16).float().T).to(torch.bfloat16)

                return g_e, u_e, down_fn

            moe_out = moe_situ_forward(
                cur_m,
                gr.dequant(f"{bp}.ffn_gate_inp.weight", device, torch.float32),
                gr.dequant(f"{bp}.exp_probs_b.bias", device, torch.float32),
                topk,
                route_scale,
                situ_beta,
                situ_lb,
                eval_gguf_expert,
            )
            ffn_out = causal_short_conv(
                moe_out, gr.dequant(f"{bp}.ffn_post_conv.weight", device, torch.float32), None
            )
            return (ffn_inp.float() + ffn_out.float()).to(torch.bfloat16)

        blocks: list[torch.Tensor] = []
        visit = 0
        for ip in range(0, core_start):
            cur = run_phys_layer(ip, visit, cur, blocks, None)
            visit += 1

        prelude = cur
        prelude_blocks = list(blocks)
        for p in range(n_passes):
            bank: list[torch.Tensor] = []
            bank_out: torch.Tensor | None = None
            if p > 0:
                bank = list(blocks[len(prelude_blocks) + 1 :])
                bank_out = cur
                cur = prelude
                blocks = list(prelude_blocks)
            for ip in range(core_start, core_end):
                msgs = None
                if p > 0:
                    if is_mainline:
                        mq4 = gr.dequant(f"blk.{ip}.loop_msg_query.weight", device, torch.float32)  # [4, 2304]
                    else:
                        if cp_q is None or cp_kv is None:
                            raise RuntimeError("Cross-pass query weights are unavailable for this GGUF model.")
                        ci = ip - core_start
                        mq4 = torch.stack([cp_q[2 * ci], cp_kv[2 * ci], cp_kv[2 * ci + 1], cp_q[2 * ci + 1]], dim=0)
                    assert bank_out is not None
                    msgs = attn_res_mix(bank, bank_out, mq4, eps)
                cur = run_phys_layer(ip, visit, cur, blocks, msgs)
                visit += 1

        for ip in range(core_end, 24):
            cur = run_phys_layer(ip, visit, cur, blocks, None)
            visit += 1

        out_q = gr.dequant("output_res_query.weight", device, torch.float32).reshape(1, hidden)
        final_h = rms_norm(
            attn_res_mix(blocks, cur, out_q, eps)[0],
            gr.dequant("output_norm.weight", device, torch.float32),
            eps,
        )
        aux_list.append(final_h.clone())

        # Stream output.weight in chunks
        out_ti = gr.tensors["output.weight"]
        out_rb = out_ti["row_bytes"]
        out_off0 = out_ti["data_offset"]
        logit_chunks = []
        chunk_v = 16384
        for v0 in range(0, unpadded_vocab, chunk_v):
            v1 = min(v0 + chunk_v, unpadded_vocab)
            raw_o = gr._mm[out_off0 + v0 * out_rb : out_off0 + v1 * out_rb]
            w_chunk = dequant_gguf_bytes_torch(raw_o, out_ti["ggml_type"], (v1 - v0, hidden), device, torch.bfloat16)
            lc = final_h.float() @ w_chunk.float().T
            lc = softcap * torch.tanh(lc / softcap)
            logit_chunks.append(lc)
        logits = torch.cat(logit_chunks, dim=-1)
        aux = torch.cat(aux_list, dim=-1)
        return logits, aux

def _apply_neox_rope(x: torch.Tensor, positions: torch.Tensor, rope_theta: float) -> torch.Tensor:
    """Neox-style RoPE on x [T, H, D] with positions [T]."""
    d = x.shape[-1]
    half = d // 2
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float64) / d))
    freqs = positions.to(torch.float64)[:, None] * inv_freq[None, :]  # [T, D/2]
    cos = torch.cos(freqs).float()[:, None, :]
    sin = torch.sin(freqs).float()[:, None, :]
    xf = x.float()
    x1, x2 = xf[:, :, :half], xf[:, :, half:]
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    return torch.cat([o1, o2], dim=-1).to(torch.bfloat16)


def test_dspark_draft_hf(
    hf_dir: Path,
    aux: torch.Tensor,  # [T_ctx, 9216] bf16 for positions 0..T_ctx-1
    anchor_token: int,
    device: torch.device,
) -> list[int]:
    """Run 1 block (7 draft tokens) of HF mtp.safetensors DSpark given target aux [0..T_ctx-1] and anchor_token."""
    cfg = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg["text_config"]
    mcfg = cfg["mtp_config"]
    hidden = int(mcfg["hidden_size"])
    rank = int(mcfg["markov_rank"])
    eps = float(mcfg["rms_norm_eps"])
    theta = float(mcfg["rope_theta"])
    block_sz = int(mcfg["block_size"])  # 8
    swa_win = int(mcfg["sliding_window_size"])  # 1024
    local_ids = set(mcfg["local_layer_ids"])  # {0, 2}
    softcap = float(tcfg["final_logit_softcapping"])
    unpadded_vocab = int(tcfg["unpadded_vocab_size"])

    with SafetensorsMmap(hf_dir / "model-00001-of-00001.safetensors") as st_main, SafetensorsMmap(
        hf_dir / "mtp.safetensors"
    ) as st_mtp:
        fuse_alpha = torch.softmax(st_mtp.tensor("fuse_weight", device).float(), dim=-1)  # [4, 4]
        targets = aux.reshape(aux.shape[0], 4, hidden).float()  # [T_ctx, 4, D]

        def dflare_mix(row: int, norm_w: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
            mixed = torch.einsum("tfd,f->td", src, fuse_alpha[row])
            return rms_norm(mixed, norm_w, eps)

        # Anchor embedding: embed_norm(embed[anchor_token]) in slot 0, mask_embed in slots 1..7
        emb_off = st_main.data_start + st_main.header["model.llm.embed.weight"]["data_offsets"][0] + anchor_token * hidden * 2
        anchor_emb = (
            torch.from_numpy(np.frombuffer(st_main._mm[emb_off : emb_off + hidden * 2], dtype=np.uint16).copy())
            .to(device=device)
            .view(torch.bfloat16)
            .reshape(1, hidden)
        )
        anchor_emb = rms_norm(anchor_emb, st_main.tensor("model.llm.embed_norm.weight", device), eps)
        mask_emb = st_mtp.tensor("mask_embed", device).reshape(1, hidden).expand(block_sz - 1, hidden)
        x = torch.cat([anchor_emb, mask_emb], dim=0).to(torch.bfloat16)  # [8, D]

        t_ctx = aux.shape[0]
        pos_ctx = torch.arange(t_ctx, device=device, dtype=torch.int64)
        # In Dflash2Drafter, prompt tokens occupy positions 0..t_ctx-1 and block slot 0 (anchor_token) starts at t_ctx.
        pos_blk = torch.arange(t_ctx, t_ctx + block_sz, device=device, dtype=torch.int64)

        residual = None
        for i in range(int(mcfg["num_hidden_layers"])):
            lp = f"layers.{i}"
            ctx_i = dflare_mix(i, st_mtp.tensor(f"{lp}.dflare_norm.weight", device), targets)  # [T_ctx, D]
            k_ctx = (ctx_i.float() @ st_mtp.tensor(f"{lp}.self_attn.k_proj_ctx.weight", device).float().T).reshape(t_ctx, 8, 128)
            v_ctx = (ctx_i.float() @ st_mtp.tensor(f"{lp}.self_attn.v_proj_ctx.weight", device).float().T).reshape(t_ctx, 8, 128).to(torch.bfloat16)
            k_ctx = rms_norm(k_ctx, st_mtp.tensor(f"{lp}.self_attn.k_norm_ctx.weight", device), eps)
            k_ctx = _apply_neox_rope(k_ctx, pos_ctx, theta)

            if residual is None:
                residual = x
                h = rms_norm(x, st_mtp.tensor(f"{lp}.input_layernorm.weight", device), eps)
            else:
                residual = (residual.float() + x.float()).to(torch.bfloat16)
                h = rms_norm(residual, st_mtp.tensor(f"{lp}.input_layernorm.weight", device), eps)

            q = (h.float() @ st_mtp.tensor(f"{lp}.self_attn.q_proj.weight", device).float().T).reshape(block_sz, 24, 128)
            k_b = (h.float() @ st_mtp.tensor(f"{lp}.self_attn.k_proj.weight", device).float().T).reshape(block_sz, 8, 128)
            v_b = (h.float() @ st_mtp.tensor(f"{lp}.self_attn.v_proj.weight", device).float().T).reshape(block_sz, 8, 128).to(torch.bfloat16)
            q = _apply_neox_rope(rms_norm(q, st_mtp.tensor(f"{lp}.self_attn.q_norm.weight", device), eps), pos_blk, theta)
            k_b = _apply_neox_rope(rms_norm(k_b, st_mtp.tensor(f"{lp}.self_attn.k_norm.weight", device), eps), pos_blk, theta)

            k_all = torch.cat([k_ctx, k_b], dim=0)  # [T_ctx + 8, 8, 128]
            v_all = torch.cat([v_ctx, v_b], dim=0)
            if i in local_ids and t_ctx > swa_win:
                k_all = k_all[t_ctx - swa_win :]
                v_all = v_all[t_ctx - swa_win :]

            qf = q.float().permute(1, 0, 2)  # [24, 8, 128]
            kf = k_all.float().repeat_interleave(3, dim=1).permute(1, 2, 0)  # [24, 128, L]
            vf = v_all.float().repeat_interleave(3, dim=1).permute(1, 0, 2)  # [24, L, 128]
            scores = torch.bmm(qf, kf) * (128**-0.5)
            attn = torch.bmm(torch.softmax(scores, dim=-1), vf).permute(1, 0, 2).reshape(block_sz, 3072).to(torch.bfloat16)
            attn_o = (attn.float() @ st_mtp.tensor(f"{lp}.self_attn.o_proj.weight", device).float().T).to(torch.bfloat16)

            residual = (residual.float() + attn_o.float()).to(torch.bfloat16)
            h_mlp = rms_norm(residual, st_mtp.tensor(f"{lp}.post_attention_layernorm.weight", device), eps)
            gate = h_mlp.float() @ st_mtp.tensor(f"{lp}.mlp.gate_proj.weight", device).float().T
            up = h_mlp.float() @ st_mtp.tensor(f"{lp}.mlp.up_proj.weight", device).float().T
            silu = (F.silu(gate) * up).to(torch.bfloat16)
            x = (silu.float() @ st_mtp.tensor(f"{lp}.mlp.down_proj.weight", device).float().T).to(torch.bfloat16)

        assert residual is not None
        residual = (residual.float() + x.float()).to(torch.bfloat16)
        head_hidden = rms_norm(residual, st_mtp.tensor("norm.weight", device), eps)[1:]  # slots 1..7 -> [7, D]

        f_rnn = dflare_mix(3, st_mtp.tensor("markov_head.dflare_norm.weight", device), targets[-1:])  # [1, D]
        rnn_w = st_mtp.tensor("markov_head.rnn_proj.weight", device).float()  # [768, 5120]
        rnn_b = st_mtp.tensor("markov_head.rnn_proj.bias", device).float()  # [768]
        hout_w = st_mtp.tensor("markov_head.hidden_out.weight", device).float()  # [2304, 256]
        hout_b = st_mtp.tensor("markov_head.hidden_out.bias", device).float()  # [2304]
        w1 = st_mtp.tensor("markov_head.markov_w1.weight", device)  # [201024, 256]

        ctx_in = torch.cat([head_hidden.float(), f_rnn.float().expand(7, -1)], dim=-1)  # [7, 4608]
        ctx_proj = ctx_in @ rnn_w[:, 2 * rank :].T + rnn_b[None, :]  # [7, 768]

        # Project hidden_s + (latent @ hout_w.T + hout_b) through unembed chunk-by-chunk
        state = torch.zeros((1, rank), dtype=torch.float32, device=device)
        prev = anchor_token
        drafts: list[int] = []
        u_off0 = st_main.data_start + st_main.header["model.llm.unembed.weight"]["data_offsets"][0]
        for s in range(7):
            prev_w1 = w1[prev : prev + 1].float()  # [1, 256]
            raw = ctx_proj[s : s + 1] + torch.cat([state, prev_w1], dim=-1) @ rnn_w[:, : 2 * rank].T
            g_raw = raw[:, :rank].to(torch.bfloat16).float()
            c_raw = raw[:, rank : 2 * rank].to(torch.bfloat16).float()
            o_raw = raw[:, 2 * rank :].to(torch.bfloat16).float()
            gate = torch.sigmoid(g_raw).to(torch.bfloat16).float()
            cand = torch.tanh(c_raw).to(torch.bfloat16).float()
            state = ((gate * state).to(torch.bfloat16) + ((1.0 - gate).to(torch.bfloat16) * cand).to(torch.bfloat16)).float()
            latent = torch.tanh(o_raw).to(torch.bfloat16).float()  # [1, 256]
            corr_h = (latent @ hout_w.T + hout_b[None, :]).to(torch.bfloat16)  # [1, 2304]

            best_val = -1e30
            best_tok = 0
            chunk_v = 32768
            for v0 in range(0, unpadded_vocab, chunk_v):
                v1 = min(v0 + chunk_v, unpadded_vocab)
                raw_u = st_main._mm[u_off0 + v0 * hidden * 2 : u_off0 + v1 * hidden * 2]
                wc = (
                    torch.from_numpy(np.frombuffer(raw_u, dtype=np.uint16).copy())
                    .to(device=device)
                    .view(torch.bfloat16)
                    .reshape(v1 - v0, hidden)
                )
                base_l = (head_hidden[s : s + 1].float() @ wc.float().T).to(torch.bfloat16).float()
                bias_l = (corr_h.float() @ wc.float().T).to(torch.bfloat16).float()
                tot = (base_l + bias_l).to(torch.bfloat16).float()
                tot = softcap * torch.tanh(tot / softcap)
                mv, mi = torch.max(tot[0], dim=0)
                if float(mv.item()) > best_val:
                    best_val = float(mv.item())
                    best_tok = v0 + int(mi.item())
            drafts.append(best_tok)
            prev = best_tok
        return drafts

def compute_kld(logits_ref: torch.Tensor, logits_quant: torch.Tensor) -> dict[str, float]:
    """Compute forward KLD KL(P_ref || P_quant) and top-1 agreement across all token rows."""
    p_log = F.log_softmax(logits_ref.float(), dim=-1)
    q_log = F.log_softmax(logits_quant.float(), dim=-1)
    p = torch.exp(p_log)
    kld_per_tok = (p * (p_log - q_log)).sum(dim=-1)
    same_top1 = (logits_ref.argmax(dim=-1) == logits_quant.argmax(dim=-1)).float()
    return {
        "mean_kld": float(kld_per_tok.mean().item()),
        "median_kld": float(kld_per_tok.median().item()),
        "max_kld": float(kld_per_tok.max().item()),
        "top1_match": float(same_top1.mean().item()),
        "num_tokens": int(logits_ref.shape[0]),
    }


def make_temp_genai_tokenizer(hf_dir: Path):
    """Instantiate onnxruntime_genai.Tokenizer on hf_dir's tokenizer.json using a temporary config directory."""
    setup_windows_dlls(os.environ.get("ORT_LIB_DIR", ""), os.environ.get("ORT_CUDA_PLUGIN_PATH", ""))
    import onnxruntime_genai as og  # noqa: PLC0415

    tmp = Path(tempfile.mkdtemp(prefix="inkling_tok_"))
    try:
        for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"):
            src = hf_dir / fn
            if src.is_file():
                (tmp / fn).write_bytes(src.read_bytes())

        (tmp / "genai_config.json").write_text(
            json.dumps(
                {
                    "model": {
                        "type": "llama",
                        "vocab_size": 200058,
                        "eos_token_id": 200006,
                        "pad_token_id": 199999,
                        "context_length": 4096,
                    },
                    "search": {"max_length": 4096},
                }
            ),
            encoding="utf-8",
        )
        return og.Tokenizer(str(tmp)), None, tmp
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def main() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for the PyTorch reference")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-dir", type=Path, required=True, help="Path to Inkling-2-Mini HF model directory")
    parser.add_argument("--gguf-dir", type=Path, required=True, help="Path to Inkling-2-Mini GGUF directory")
    parser.add_argument("--save-ref", type=Path, help="Optional .pt file to cache HF reference logits & input_ids")
    args = parser.parse_args()

    device = torch.device("cuda:0")
    tok, _keep_model, tmp_dir = make_temp_genai_tokenizer(args.hf_dir)
    try:
        prompt_text = (
            "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>"
            "<|message_user|><|content_text|>Explain Newton's three laws of motion concisely and compute "
            "the force needed to accelerate a 12.5 kg object at 3.2 m/s^2.<|end_message|>"
        )
        ids_list = [int(t) for t in tok.encode(prompt_text)]
        print(f"Prompt tokens ({len(ids_list)}): {ids_list[:16]} ... {ids_list[-6:]}")
        input_ids = torch.tensor(ids_list, dtype=torch.int64, device=device)

        t0 = time.perf_counter()
        ref_logits, ref_aux = forward_hf_pytorch(args.hf_dir, input_ids, device)
        torch.cuda.synchronize()
        print(f"[HF PyTorch] forward in {time.perf_counter() - t0:.2f}s, logits={tuple(ref_logits.shape)}, aux={tuple(ref_aux.shape)}")

        anchor_tok = int(ref_logits[-1].argmax().item())
        drafts = test_dspark_draft_hf(args.hf_dir, ref_aux, anchor_tok, device)
        print(f"[HF DSpark] anchor={anchor_tok} ({tok.decode([anchor_tok])!r}), 7 drafts={drafts} -> {tok.decode([anchor_tok, *drafts])!r}")

        verify_ids = torch.tensor([*ids_list, anchor_tok, *drafts], dtype=torch.int64, device=device)
        ver_logits, _ = forward_hf_pytorch(args.hf_dir, verify_ids, device)
        target_picks = ver_logits[len(ids_list) : len(ids_list) + 7].argmax(dim=-1).tolist()
        accepted = 0
        for d_tok, t_tok in zip(drafts, target_picks):
            if d_tok == t_tok:
                accepted += 1
            else:
                break
        print(f"[HF Verify] target_picks={target_picks}, accepted={accepted}/7 -> {tok.decode([anchor_tok, *drafts[:accepted]])!r}")

        if args.save_ref:
            torch.save({"input_ids": input_ids.cpu(), "logits": ref_logits.cpu(), "aux": ref_aux.cpu()}, args.save_ref)
            print(f"Saved reference logits to {args.save_ref}")

        for qname, gfile in (
            ("UD-IQ4_XS", args.gguf_dir / "Inkling-2-Mini-UD-IQ4_XS.gguf"),
            ("UD-Q4_K_M", args.gguf_dir / "Inkling-2-Mini-UD-Q4_K_M.gguf"),
        ):
            if not gfile.is_file():
                continue
            gc.collect()
            torch.cuda.empty_cache()
            t1 = time.perf_counter()
            q_logits, _ = forward_gguf_pytorch(gfile, input_ids, device)
            torch.cuda.synchronize()
            metrics = compute_kld(ref_logits, q_logits)
            print(f"[GGUF {qname}] ({time.perf_counter() - t1:.2f}s) KLD vs HF PyTorch: {json.dumps(metrics)}")
            del q_logits
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
