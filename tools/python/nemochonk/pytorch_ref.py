# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# ruff: noqa: N806, PLC0415
"""PyTorch reference for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview), text only.

Reads the Mistral-format release (``params.json`` + ``consolidated-*.safetensors``) directly and
mirrors the rounding boundaries of the reference CUDA implementation in ninfer-all
(``src/models/mistral5``), which serves this exact checkpoint:

* three FP32 residual streams; every branch reads ``sum_s sigmoid(read_s) * stream_s`` and
  RMS-normalizes it to BF16, and writes ``stream_s = gamma_s * stream_s + 2 sigmoid(write_s) * update``
  with ``gamma_s = 1 - 0.1 * sigmoid(-retention_s)``;
* BF16 projections with FP32 accumulation (the router and the LM head keep FP32 outputs);
* gated DeltaProduct mixers: separate depthwise causal convolutions (k=4) with SiLU over Q, the
  three keys and the three values; one decay ``exp(-exp(A_log) softplus(a + dt_bias))`` per token
  applied before three delta-rule (Householder) updates in head-major ``[head][step]`` order;
  L2-normalized keys and queries (eps 1e-6), output ``q_hat . S / sqrt(128)``; the output is
  gated as ``rms_64(o * silu(z)) * w``;
* NoPE MQA attention (16 query heads, one 256-wide K/V head, scale 1/16) whose keys and values are
  rounded to E4M3 with one power-of-two scale per 128 values; beyond 2048 keys each query reads
  the top 2048 positions of a four-head indexer, ``sum_h w_h relu(q_h . k)`` (earliest wins ties);
* latent MoE: sigmoid router with a score-space selection bias, top-10, weights renormalized to
  3.16; experts (MXFP4, decoded exactly) run 768 -> 4096 -> 768 with ``relu(16 tanh(x / 16))^2``;
  the weighted latent sum is RMS-normalized and projected back to 3072. The routed branch reads the
  streams before the block's mixer; the shared expert reads them after it.

``mxfp8=True`` additionally emulates the official serving path's MXFP8 (E4M3, power-of-two scale
per 32 inputs) weights and dynamic activations for the projections that carry ``qscale_weight``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - the torch recurrence below is the fallback
    triton = None

HIDDEN = 3072
GDP_HEADS, GDP_KEY, GDP_VALUE, GDP_STEPS = 24, 128, 64, 3
ATTN_HEADS, ATTN_DIM = 16, 256
INDEX_HEADS, INDEX_DIM, INDEX_TOP = 4, 128, 2048
LATENT, EXPERT_WIDTH, NUM_EXPERTS, TOP_K, ROUTED_SCALE = 768, 4096, 512, 10, 3.16
RELU2_CLAMP = 16.0
RMS_EPS, INDEX_LN_EPS = 1e-5, 1e-6
MAX_FORGET = 0.1

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


# ---------------------------------------------------------------------------------------------
# Numerics helpers
# ---------------------------------------------------------------------------------------------


def dequant_mxfp4(packed: torch.Tensor, scales: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    """Decode [..., N, K/2] E2M1 bytes (low nibble = even column) with [..., N, K/32] E8M0 scales."""
    table = torch.tensor(E2M1, dtype=torch.float32, device=packed.device)
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2).long()
    values = table[codes]
    k = values.shape[-1]
    scale = torch.exp2(scales.float() - 127.0)
    values = values.unflatten(-1, (k // 32, 32)) * scale.unsqueeze(-1)
    return values.flatten(-2).to(dtype)


def pow2_block_scale(amax: torch.Tensor) -> torch.Tensor:
    """Smallest power of two s with amax / s <= 448 (exact bit arithmetic, as the CUDA kernels)."""
    bits = (amax / 448.0).float().contiguous().view(torch.int32)
    return ((bits + 0x7FFFFF) & 0x7F800000).view(torch.float32)


def round_fp8_blocks(x: torch.Tensor, block: int) -> torch.Tensor:
    """Round to E4M3 with one shared power-of-two scale per `block` trailing values; keep x.dtype."""
    shape = x.shape
    xf = x.float().reshape(*shape[:-1], shape[-1] // block, block)
    scale = pow2_block_scale(xf.abs().amax(dim=-1, keepdim=True))
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = (xf / safe).to(torch.float8_e4m3fn).float() * safe
    q = torch.where(scale > 0, q, torch.zeros_like(q))
    return q.reshape(shape).to(x.dtype)


def relu2_clamped(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    return torch.square(F.relu(RELU2_CLAMP * torch.tanh(xf / RELU2_CLAMP))).to(x.dtype)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * weight.float()).to(torch.bfloat16)


def layer_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float = INDEX_LN_EPS) -> torch.Tensor:
    return F.layer_norm(x.float(), (x.shape[-1],), weight.float(), bias.float(), eps).to(torch.bfloat16)


# ---------------------------------------------------------------------------------------------
# Gated DeltaProduct recurrence
# ---------------------------------------------------------------------------------------------

if triton is not None:

    @triton.jit
    def _gdp_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        beta_ptr,
        decay_ptr,
        a_log_ptr,
        dt_ptr,
        state_ptr,
        out_ptr,
        T,
        H: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        NH: tl.constexpr,
        BV: tl.constexpr,
    ):
        h = tl.program_id(0)
        rv = tl.program_id(1) * BV + tl.arange(0, BV)
        rk = tl.arange(0, DK)
        s_off = h * DV * DK + rv[:, None] * DK + rk[None, :]
        S = tl.load(state_ptr + s_off)
        neg = -tl.exp(tl.load(a_log_ptr + h))
        bias = tl.load(dt_ptr + h)
        for t in range(T):
            th = t * H + h
            a = tl.load(decay_ptr + th).to(tl.float32) + bias
            sp = tl.where(a > 20.0, a, tl.log(1.0 + tl.exp(a)))
            S = S * tl.exp(neg * sp)
            for u in tl.static_range(NH):
                sub = th * NH + u
                k = tl.load(k_ptr + sub * DK + rk).to(tl.float32)
                inv = 1.0 / tl.sqrt(tl.sum(k * k, axis=0) + 1e-6)
                dot = tl.sum(S * k[None, :], axis=1) * inv
                v = tl.load(v_ptr + sub * DV + rv).to(tl.float32)
                b = tl.load(beta_ptr + sub).to(tl.float32)
                b = 1.0 / (1.0 + tl.exp(-b))
                S = S + (b * (v - dot) * inv)[:, None] * k[None, :]
            q = tl.load(q_ptr + th * DK + rk).to(tl.float32)
            qn = 1.0 / tl.sqrt(DK * (tl.sum(q * q, axis=0) + 1e-6))
            o = tl.sum(S * q[None, :], axis=1) * qn
            tl.store(out_ptr + th * DV + rv, o.to(tl.bfloat16))
        tl.store(state_ptr + s_off, S)


def gdp_recurrence(q, k, v, beta, decay, a_log, dt_bias, state):
    """q [T,H,DK], k [T,H,NH,DK], v [T,H,NH,DV], beta [T,H,NH], decay [T,H] (raw projection), state [H,DV,DK] fp32.

    Returns o [T,H,DV] bf16 and updates `state` in place.
    """
    T = q.shape[0]
    out = torch.empty(T, GDP_HEADS, GDP_VALUE, dtype=torch.bfloat16, device=q.device)
    if triton is not None and q.is_cuda:
        bv = 16
        _gdp_kernel[(GDP_HEADS, GDP_VALUE // bv)](
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            beta.contiguous(),
            decay.contiguous(),
            a_log.float().contiguous(),
            dt_bias.float().contiguous(),
            state,
            out,
            T,
            H=GDP_HEADS,
            DK=GDP_KEY,
            DV=GDP_VALUE,
            NH=GDP_STEPS,
            BV=bv,
            num_warps=4,
        )
        return out
    neg = -torch.exp(a_log.float())
    for t in range(T):
        a = decay[t].float() + dt_bias.float()
        state.mul_(torch.exp(neg * F.softplus(a))[:, None, None])
        for u in range(GDP_STEPS):
            kk = k[t, :, u].float()
            inv = torch.rsqrt(kk.square().sum(-1) + 1e-6)
            dot = torch.einsum("hvk,hk->hv", state, kk) * inv[:, None]
            err = v[t, :, u].float() - dot
            scale = torch.sigmoid(beta[t, :, u].float())[:, None] * err * inv[:, None]
            state.add_(scale[:, :, None] * kk[:, None, :])
        qq = q[t].float()
        qn = torch.rsqrt(GDP_KEY * (qq.square().sum(-1) + 1e-6))
        out[t] = (torch.einsum("hvk,hk->hv", state, qq) * qn[:, None]).to(torch.bfloat16)
    return out


# ---------------------------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------------------------


class Checkpoint:
    def __init__(self, model_dir: Path):
        self.dir = Path(model_dir)
        self.params = json.loads((self.dir / "params.json").read_text())
        self.weight_map = json.loads((self.dir / "consolidated.safetensors.index.json").read_text())["weight_map"]
        self._files = {}

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def get(self, name: str, device="cpu") -> torch.Tensor:
        shard = self.weight_map[name]
        handle = self._files.get(shard)
        if handle is None:
            handle = self._files[shard] = safe_open(str(self.dir / shard), "pt")
        return handle.get_tensor(name).to(device)


def mxfp8_weight(weight: torch.Tensor, qscale: torch.Tensor) -> torch.Tensor:
    """BF16 master weight -> MXFP8 (E4M3 with the checkpoint's power-of-two scale per 32 inputs)."""
    n, k = weight.shape
    w = weight.float().view(n, k // 32, 32) / qscale.view(n, k // 32, 1).float()
    return (w.to(torch.float8_e4m3fn).float() * qscale.view(n, k // 32, 1).float()).view(n, k).to(torch.bfloat16)


class Linear:
    """BF16 weight [N, K]; optional MXFP8 emulation of weight + dynamic activation."""

    def __init__(self, weight: torch.Tensor, act_fp8: bool = False):
        self.weight = weight
        self.act_fp8 = act_fp8

    def __call__(self, x: torch.Tensor, fp32_out: bool = False) -> torch.Tensor:
        if self.act_fp8:
            x = round_fp8_blocks(x, 32)
        if fp32_out:
            return torch.matmul(x.float(), self.weight.float().t())
        return torch.matmul(x, self.weight.t())


# ---------------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------------


class NemoChonkRef:
    def __init__(
        self,
        model_dir,
        device="cuda:0",
        mxfp8=False,
        fp8_kv=True,
        use_indexer=True,
        experts_on_device=True,
        verbose=True,
        max_blocks=None,
        quant=None,
    ):
        # quant: {group: bits} fake quantization with the package's MatMulNBits encoding (block 32). Groups:
        # gdp_proj, gdp_out, gdp_gate, attn_proj, indexer, dense_ffn, shared, latent, lm_head; "experts": 4
        # re-quantizes the decoded MXFP4 experts to INT4.
        self.quant = dict(quant or {})
        self.ckpt = Checkpoint(model_dir)
        p = self.ckpt.params
        self.device = torch.device(device)
        self.mxfp8 = mxfp8
        self.fp8_kv = fp8_kv
        self.use_indexer = use_indexer
        self.pattern = p["hybrid_layer_pattern"]
        assert len(self.pattern) == p["n_layers"] == 72
        assert p["moe"]["renorm_strategy"] == "NORMALIZED_SIGMOID" and p["moe"]["router_bias_space"] == "score"
        assert abs(p["moe"]["routed_scale"] - ROUTED_SCALE) < 1e-6
        assert p["residual"]["wide_residual"]["num_residuals"] == 3
        assert abs(p["residual"]["wide_residual"]["retention"]["max_forget"] - MAX_FORGET) < 1e-9
        assert p["squared_relu_tanh_clamp_scale"] == RELU2_CLAMP
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_tf32 = False
        t0 = time.time()
        self.blocks = self._make_blocks()
        if max_blocks is not None:
            self.blocks = self.blocks[:max_blocks]
        dev = self.device
        g = lambda n: self.ckpt.get(n, dev)  # noqa: E731
        self.embedding = g("tok_embeddings.weight")
        self.head = g("output.weight")
        if self.quant.get("lm_head", 16) < 16:
            from quant_utils import dequantize_blockwise, quantize_blockwise

            rows = []
            for v0 in range(0, self.head.shape[0], 32768):
                packed, scales = quantize_blockwise(
                    self.head[v0 : v0 + 32768], self.quant["lm_head"], 32, torch.float32
                )
                rows.append(dequantize_blockwise(packed, scales, self.quant["lm_head"]).to(dev, torch.bfloat16))
            self.head = torch.cat(rows)
        self.norm = g("norm.weight")
        self.readout = g("wide_residual_readout.read_logit")
        self.layers = {}
        for idx, kind, has_moe in self.blocks:
            self.layers[idx] = self._load_block(idx, kind, has_moe, experts_on_device)
            if verbose:
                print(
                    f"\rloaded block {idx:2d} ({kind}{'E' if has_moe else ''})  {time.time() - t0:6.1f}s",
                    end="",
                    flush=True,
                )
        if verbose:
            print(
                f"\nloaded in {time.time() - t0:.1f}s, device memory {torch.cuda.memory_allocated(dev) / 2**30:.1f} GiB"
            )

    def _make_blocks(self):
        """[(checkpoint index, kind in 'M*-', has_moe)] in execution order."""
        blocks, i = [], 0
        while i < len(self.pattern):
            c = self.pattern[i]
            assert c in "M*-", (i, c)
            has_moe = i + 1 < len(self.pattern) and self.pattern[i + 1] == "E"
            blocks.append((i, c, has_moe))
            i += 2 if has_moe else 1
        return blocks

    def _linear(self, prefix: str, group: str | None = None) -> Linear:
        w = self.ckpt.get(prefix + ".weight", self.device)
        bits = self.quant.get(group, 16) if group else 16
        if bits < 16:
            from quant_utils import fake_quant

            return Linear(fake_quant(w, bits))
        if self.mxfp8 and self.ckpt.has(prefix + ".qscale_weight"):
            w = mxfp8_weight(w, self.ckpt.get(prefix + ".qscale_weight", self.device))
            return Linear(w, act_fp8=True)
        return Linear(w)

    def _connection(self, prefix: str):
        g = lambda n: self.ckpt.get(f"{prefix}.{n}", self.device).float()  # noqa: E731
        read = torch.sigmoid(g("reader.read_logit"))
        retain = 1.0 - MAX_FORGET * torch.sigmoid(-g("writer.discount.retention_logit"))
        write = 2.0 * torch.sigmoid(g("writer.write_logit"))
        return read, retain, write

    def _load_block(self, idx, kind, has_moe, experts_on_device):
        pre = f"layers.{idx}"
        g = lambda n: self.ckpt.get(f"{pre}.{n}", self.device)  # noqa: E731
        L = {"kind": kind, "has_moe": has_moe}
        if kind in "M*":
            L["mixer_conn"] = self._connection(f"{pre}.attention_connection")
            L["mixer_norm"] = g("attention_norm.weight")
        if kind == "M":
            a = f"{pre}.attention"
            for n in ("wq", "wk", "wv", "w_beta", "w_decay", "wo_gate", "wo"):
                group = "gdp_gate" if n in ("w_beta", "w_decay") else ("gdp_out" if n == "wo" else "gdp_proj")
                L[n] = self._linear(f"{a}.{n}", group)
            L["conv"] = torch.cat([g(f"attention.{n}_conv1d.weight") for n in ("q", "k", "v")]).float()
            L["a_log"] = g("attention.decay.A_log").float()
            L["dt_bias"] = g("attention.decay.dt_bias").float()
            L["o_norm"] = g("attention.o_norm.weight")
        elif kind == "*":
            self._load_attention(f"{pre}.attention", L)
        if kind == "-" or has_moe:
            L["ffn_conn"] = self._connection(f"{pre}.ffn_connection")
            L["ffn_norm"] = g("ffn_norm.weight")
        if kind == "-":
            L["w1"] = self._linear(f"{pre}.ffn.ffn.w1", "dense_ffn")
            L["w2"] = self._linear(f"{pre}.ffn.ffn.w2", "dense_ffn")
        if has_moe:
            L["shortcut_read"] = torch.sigmoid(g("shortcut_moe_reader.read_logit").float())
            self._load_moe(pre, L, experts_on_device)
        return L

    def _load_attention(self, a: str, L: dict, group: str = "attn_proj"):
        g = lambda n: self.ckpt.get(f"{a}.{n}", self.device)  # noqa: E731
        for n in ("wq", "wk", "wv", "wo"):
            L[n] = self._linear(f"{a}.{n}", group)
        L["idx_wq"] = self._linear(f"{a}.indexer.wq_b", "indexer")
        L["idx_wk"] = self._linear(f"{a}.indexer.wk", "indexer")
        L["idx_w"] = self._linear(f"{a}.indexer.weights_proj", "indexer")
        L["idx_q_ln"] = (g("indexer.q_input_norm.weight"), g("indexer.q_input_norm.bias"))
        L["idx_k_ln"] = (g("indexer.k_norm.weight"), g("indexer.k_norm.bias"))

    def _load_moe(self, pre: str, L: dict, experts_on_device: bool = True):
        g = lambda n: self.ckpt.get(f"{pre}.{n}", self.device)  # noqa: E731
        L["shortcut_norm"] = g("shortcut_moe_pre_norm.weight")
        L["gate"] = g("gate.weight")
        L["router_bias"] = g("router_biases").float()
        L["compress"] = self._linear(f"{pre}.routed_expert_down_proj", "latent")
        L["latent_norm"] = g("routed_expert_norm.weight")
        L["expand"] = self._linear(f"{pre}.routed_expert_up_proj", "latent")
        L["sw1"] = self._linear(f"{pre}.shared_experts.w1", "shared")
        L["sw2"] = self._linear(f"{pre}.shared_experts.w2", "shared")
        edev = self.device if experts_on_device else "cpu"
        for n in ("w1", "w2"):
            L[f"e_{n}"] = torch.stack(
                [self.ckpt.get(f"{pre}.experts.{e}.{n}.weight", edev) for e in range(NUM_EXPERTS)]
            )
            L[f"e_{n}_scale"] = torch.stack(
                [self.ckpt.get(f"{pre}.experts.{e}.{n}.weight_scale", edev) for e in range(NUM_EXPERTS)]
            )

    # ---- MTP head -----------------------------------------------------------------------------

    def load_mtp(self):
        """The MTP draft head (params.json mtp: one block, depth 3, megatron norms, shortcut MoE, NoPE + DSA).

        A plain single-stream pre-norm block: its attention keeps BF16 keys/values (no FP8 KV round trip) while the
        indexer keys/queries are FP8-rounded like the target's."""
        L = {"kind": "*", "has_moe": True}
        pre = "mtp_layers.0"
        self._load_attention(f"{pre}.attention", L, "mtp")
        L["mixer_norm"] = self.ckpt.get(f"{pre}.attention_norm.weight", self.device)
        L["ffn_norm"] = self.ckpt.get(f"{pre}.ffn_norm.weight", self.device)
        self._load_moe(pre, L)
        g = lambda n: self.ckpt.get(n, self.device)  # noqa: E731
        self.mtp = {
            "layer": L,
            "norm_e": g("mtp_norm_e.weight"),
            "norm_h": g("mtp_norm_h.weight"),
            "linear": self._linear("mtp_linear", "mtp"),
            "norm": g("mtp_norm.weight"),
        }

    @torch.no_grad()
    def mtp_block(self, ids, h_prev):
        """MTP cells for tokens `ids` [T] paired with the previous position's hidden state `h_prev` [T, D] (the
        target's final normalized hidden state, or the head's own output for a chained draft). The cells form one
        causal sequence. Returns the head's normalized output state [T, D] BF16 (logits = head(state))."""
        M, L = self.mtp, self.mtp["layer"]
        e = self.embedding[ids.to(self.device)]
        pair = torch.cat([rms_norm(e, M["norm_e"]), rms_norm(h_prev, M["norm_h"])], dim=-1)
        s = M["linear"](pair)
        routed, _ = self.routed_experts(L, rms_norm(s, L["shortcut_norm"]))
        fp8_kv, self.fp8_kv = self.fp8_kv, False
        try:
            y = self.attention(L, rms_norm(s, L["mixer_norm"]))
        finally:
            self.fp8_kv = fp8_kv
        z = s.float() + y.float()
        shared = self.mlp(L["sw1"], L["sw2"], rms_norm(z, L["ffn_norm"]))
        return rms_norm(z.to(torch.bfloat16).float() + (shared.float() + routed.float()), M["norm"])

    # ---- residual streams -------------------------------------------------------------------

    @staticmethod
    def read(streams, factors, norm):
        z = torch.einsum("s,tsd->td", factors, streams)
        return rms_norm(z, norm)

    @staticmethod
    def write(streams, conn, update):
        _, retain, write = conn
        streams.mul_(retain.view(1, 3, 1)).add_(write.view(1, 3, 1) * update.float().unsqueeze(1))

    # ---- branches -----------------------------------------------------------------------------

    def gdp(self, L, x):
        T = x.shape[0]
        q, k, v = L["wq"](x), L["wk"](x), L["wv"](x)
        beta, decay, gate = L["w_beta"](x), L["w_decay"](x), L["wo_gate"](x)
        qkv = torch.cat([q, k, v], dim=-1).float()  # [T, C]
        conv = F.conv1d(F.pad(qkv.t().unsqueeze(0), (3, 0)), L["conv"].unsqueeze(1), groups=qkv.shape[1])[0].t()
        conv = F.silu(conv).to(torch.bfloat16)
        q, k, v = conv.split(
            [GDP_HEADS * GDP_KEY, GDP_STEPS * GDP_HEADS * GDP_KEY, GDP_STEPS * GDP_HEADS * GDP_VALUE], dim=-1
        )
        state = torch.zeros(GDP_HEADS, GDP_VALUE, GDP_KEY, dtype=torch.float32, device=x.device)
        o = gdp_recurrence(
            q.view(T, GDP_HEADS, GDP_KEY),
            k.view(T, GDP_HEADS, GDP_STEPS, GDP_KEY),
            v.view(T, GDP_HEADS, GDP_STEPS, GDP_VALUE),
            beta.view(T, GDP_HEADS, GDP_STEPS),
            decay.view(T, GDP_HEADS),
            L["a_log"],
            L["dt_bias"],
            state,
        )
        g = gate.float().view(T, GDP_HEADS, GDP_VALUE)
        y = o.float() * F.silu(g)
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + RMS_EPS)
        y = (y.view(T, -1) * L["o_norm"].float()).to(torch.bfloat16)
        return L["wo"](y)

    def selection_mask(self, L, x, T):
        """[T, T] bool mask of keys each query reads (causal; top-2048 by the indexer beyond 2048)."""
        causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        if T <= INDEX_TOP or not self.use_indexer:
            return causal
        idx_k = layer_norm(L["idx_wk"](x), *L["idx_k_ln"])
        idx_k = round_fp8_blocks(idx_k, 128)
        idx_q = L["idx_wq"](layer_norm(x, *L["idx_q_ln"]))
        idx_q = round_fp8_blocks(idx_q.view(T, INDEX_HEADS, INDEX_DIM), 128)
        w = L["idx_w"](x).float()  # [T, 4]
        mask = causal.clone()
        for start in range(INDEX_TOP, T, 1024):  # rows t >= 2048 select; earlier rows read everything
            end = min(T, start + 1024)
            dots = torch.einsum("thd,pd->thp", idx_q[start:end].float(), idx_k.float())
            scores = (dots.clamp_min(0) * w[start:end, :, None]).sum(1)
            rows = torch.arange(start, end, device=x.device)
            scores = scores.masked_fill(torch.arange(T, device=x.device)[None, :] > rows[:, None], float("-inf"))
            order = torch.sort(scores, dim=-1, descending=True, stable=True).indices[:, :INDEX_TOP]
            sel = torch.zeros(end - start, T, dtype=torch.bool, device=x.device)
            sel.scatter_(1, order, True)
            mask[start:end] = sel
        return mask

    def attention(self, L, x):
        T = x.shape[0]
        q = L["wq"](x).view(T, ATTN_HEADS, ATTN_DIM)
        k, v = L["wk"](x), L["wv"](x)
        if self.fp8_kv:
            k, v = round_fp8_blocks(k, 128), round_fp8_blocks(v, 128)
        mask = self.selection_mask(L, x, T)
        out = torch.empty(T, ATTN_HEADS, ATTN_DIM, dtype=torch.bfloat16, device=x.device)
        kf, vf = k.float(), v.float()
        for start in range(0, T, 1024):
            end = min(T, start + 1024)
            s = torch.einsum("thd,pd->htp", q[start:end].float(), kf) * (1.0 / 16.0)
            s = s.masked_fill(~mask[start:end].unsqueeze(0), float("-inf"))
            p = torch.softmax(s, dim=-1)
            out[start:end] = torch.einsum("htp,pd->thd", p, vf).to(torch.bfloat16)
        return L["wo"](out.view(T, -1))

    def mlp(self, w1, w2, x):
        return w2(relu2_clamped(w1(x)))

    def routed_experts(self, L, routed_in):
        T = routed_in.shape[0]
        logits = torch.matmul(routed_in.float(), L["gate"].float().t())  # FP32 router
        p = torch.sigmoid(logits)
        rank = p + L["router_bias"]
        # Top-10 by rank; ties broken by the smaller expert id (stable descending sort).
        ids = torch.sort(rank, dim=-1, descending=True, stable=True).indices[:, :TOP_K]
        sel_p = p.gather(1, ids)
        weights = sel_p * (ROUTED_SCALE / sel_p.sum(-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny))
        latent = L["compress"](routed_in)  # [T, 768] bf16
        products = torch.empty(T, TOP_K, LATENT, dtype=torch.bfloat16, device=routed_in.device)
        flat = ids.flatten()
        order = torch.argsort(flat, stable=True)
        experts, counts = torch.unique_consecutive(flat[order], return_counts=True)
        offset = 0
        for e, c in zip(experts.tolist(), counts.tolist(), strict=False):
            pairs = order[offset : offset + c]
            offset += c
            tok = pairs // TOP_K
            w1 = dequant_mxfp4(L["e_w1"][e].to(self.device), L["e_w1_scale"][e].to(self.device))
            w2 = dequant_mxfp4(L["e_w2"][e].to(self.device), L["e_w2_scale"][e].to(self.device))
            if self.quant.get("experts", 16) < 16:
                from quant_utils import fake_quant

                w1 = fake_quant(w1.float(), self.quant["experts"]).bfloat16()
                w2 = fake_quant(w2.float(), self.quant["experts"]).bfloat16()
            h = relu2_clamped(torch.matmul(latent[tok], w1.t()))
            products.view(-1, LATENT)[pairs] = torch.matmul(h, w2.t())
        z = (weights.unsqueeze(-1) * products.float()).sum(1)
        z = rms_norm(z, L["latent_norm"])
        return L["expand"](z), ids

    # ---- forward ------------------------------------------------------------------------------

    @torch.no_grad()
    def forward(self, tokens, logits_from: int = 0, return_hidden=False, record_routes=None):
        """tokens: 1-D LongTensor (one sequence from position 0). Returns FP32 logits [T - logits_from, V]."""
        tokens = tokens.to(self.device)
        emb = self.embedding[tokens].float()
        streams = emb.unsqueeze(1).repeat(1, 3, 1).contiguous()  # [T, 3, D] fp32
        for idx, kind, has_moe in self.blocks:
            L = self.layers[idx]
            routed = None
            if has_moe:
                routed_in = self.read(streams, L["shortcut_read"], L["shortcut_norm"])
                routed, ids = self.routed_experts(L, routed_in)
                if record_routes is not None:
                    record_routes[idx] = ids.cpu()
            if kind in "M*":
                x = self.read(streams, L["mixer_conn"][0], L["mixer_norm"])
                y = self.gdp(L, x) if kind == "M" else self.attention(L, x)
                self.write(streams, L["mixer_conn"], y)
                if not has_moe:
                    continue
            x = self.read(streams, L["ffn_conn"][0], L["ffn_norm"])
            if kind == "-":
                y = self.mlp(L["w1"], L["w2"], x)
            else:
                y = self.mlp(L["sw1"], L["sw2"], x)
            update = y.float() + routed.float() if routed is not None else y
            self.write(streams, L["ffn_conn"], update)
        hidden = self.read(streams[logits_from:], torch.sigmoid(self.readout.float()), self.norm)
        if return_hidden:
            return hidden
        return torch.cat([self._head_fp32(hidden[s : s + 512]) for s in range(0, hidden.shape[0], 512)])

    def _head_fp32(self, h):
        # FP32 unembedding of BF16 activations and weights, in vocabulary tiles to bound memory.
        rows = []
        hf = h.float()
        for v0 in range(0, self.head.shape[0], 65536):
            rows.append(torch.matmul(hf, self.head[v0 : v0 + 65536].float().t()))
        return torch.cat(rows, dim=-1)

    @torch.no_grad()
    def generate(self, tokens, max_new_tokens=32, eos=(2,)):
        seq = tokens.clone()
        for _ in range(max_new_tokens):
            logits = self.forward(seq, logits_from=seq.shape[0] - 1)
            nxt = int(logits[-1].argmax())
            seq = torch.cat([seq, torch.tensor([nxt])])
            if nxt in eos:
                break
        return seq[tokens.shape[0] :]


def compute_kld(logits_ref: torch.Tensor, logits_quant: torch.Tensor, chunk_rows: int = 256) -> dict:
    """Forward KLD KL(P_ref || P_quant) and top-1 agreement across all token rows.

    Rows are processed in chunks so only per-row metrics are kept: a full [4096, 262144] FP32 temporary is 4 GiB."""
    klds, sames = [], []
    for s in range(0, logits_ref.shape[0], chunk_rows):
        ref, quant = logits_ref[s : s + chunk_rows], logits_quant[s : s + chunk_rows]
        p_log = F.log_softmax(ref.float(), dim=-1)
        q_log = F.log_softmax(quant.float(), dim=-1)
        klds.append((p_log.exp() * (p_log - q_log)).sum(-1))
        sames.append((ref.argmax(-1) == quant.argmax(-1)).float())
        del p_log, q_log
    kld, same = torch.cat(klds), torch.cat(sames)
    return {
        "mean_kld": float(kld.mean()),
        "median_kld": float(kld.median()),
        "max_kld": float(kld.max()),
        "top1_match": float(same.mean()),
        "num_tokens": int(logits_ref.shape[0]),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default=os.environ.get("NEMOCHONK_MODEL", "NemoChonk-Nano-95B-A7B-Preview"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--prompt", default="What is the capital of France? Answer in one word.")
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--mxfp8", action="store_true")
    args = ap.parse_args()

    from mistral_common.protocol.instruct.messages import UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    tok = MistralTokenizer.from_file(str(Path(args.model) / "tekken.json"))
    req = ChatCompletionRequest(messages=[UserMessage(content=args.prompt)], reasoning_effort=args.reasoning_effort)
    ids = tok.encode_chat_completion(req).tokens
    model = NemoChonkRef(args.model, device=args.device, mxfp8=args.mxfp8)
    t0 = time.time()
    out = model.generate(torch.tensor(ids), max_new_tokens=args.max_new_tokens)
    print(f"generated {len(out)} tokens in {time.time() - t0:.1f}s")
    print(repr(tok.instruct_tokenizer.tokenizer.decode(out.tolist(), special_token_policy=SpecialTokenPolicy.KEEP)))


if __name__ == "__main__":
    main()
