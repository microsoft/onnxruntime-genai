# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""PyTorch reference of the Muse Glimmer 1.5 DFlash-2 drafter and its offline acceptance.

The drafter (meta-models/Muse-Glimmer-1.5-30B-assistant, `DFlash2DraftModel`) denoises a block of 16 positions: the
anchor token (the target's latest token) and 15 mask tokens. Its context is the target's residual stream after the
`target_layer_ids` layers, concatenated per token and projected by `fc`; every drafter layer attends to the projected
context (within its 2048-token window) and bidirectionally to the block. Each layer wraps attention and the MLP in
input-dependent depthwise convolutions of width 2 over the block. The 15 mask positions are unembedded with the target's
LM head (raw logits: no output multiplier or soft cap) into top-16 candidates, and a low-rank candidate selector scores
transitions between the candidates of consecutive positions; the draft is a walk through that lattice.

It follows the DFlash 2 drafter of vLLM (qwen3_dflash2) with the Muse Glimmer specifics: raw (not RMS-normalized)
target token embeddings, as transformers' DFlash candidate generator passes them, and a BF16 LM head.

  acceptance: python dflash2_ref.py --taps out|in --positions 64   (greedy reasoning traces of the KLD corpus)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from pytorch_ref import GlimmerRef
from quant_utils import dequantize_blockwise, quantize_blockwise, quantize_int4_mse
from safetensors import safe_open

DRAFTER = Path("/data/models/Muse-Glimmer-1.5-30B-assistant")
# Linears the ONNX export stores as MatMulNBits (the convolution kernel projections and the selector stay BF16).
QUANTIZED = (
    "fc.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
)
CORPUS = Path("/data/models/Muse-Glimmer-1.5-30B-ONNX-work/kld_ref")


def rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    x32 = x.float()
    out = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    return out if weight is None else out * weight.float()


def rope_tables(dim: int, theta: float, max_pos: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float64, device=device) / dim))
    freqs = torch.arange(max_pos, dtype=torch.float64, device=device)[:, None] * inv[None, :]
    return freqs.cos().float(), freqs.sin().float()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate-half RoPE of [rows, heads, dim] with per-row cos / sin [rows, dim / 2]."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half].float(), x[..., half:].float()
    c, s = cos[:, None, :], sin[:, None, :]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


class GlimmerDFlash2:
    def __init__(
        self,
        embed: torch.Tensor,
        lm_head: torch.Tensor,
        draft_dir: Path = DRAFTER,
        device="cuda:0",
        dtype=torch.bfloat16,
        head_dtype: torch.dtype | None = None,
    ):
        """head_dtype: compute the candidate logits in this type (the package head's MatMulNBits activation type, e.g.
        FP16 with its dequantized INT8 codes as lm_head) instead of FP32 over the BF16 head."""
        self.device, self.dtype, self.head_dtype = torch.device(device), dtype, head_dtype
        self.cfg = json.loads((draft_dir / "config.json").read_text())
        d = self.cfg["dflash_config"]
        self.block_size = int(d["block_size"])
        self.num_spec = self.block_size - 1
        self.taps = int(d["conv_kernel_size"])
        self.group_size = int(d["conv_group_size"])
        self.top_k = int(d["selector_top_k"])
        self.mask_token_id = int(d["mask_token_id"])
        self.target_layer_ids = [int(x) for x in d["target_layer_ids"]]
        self.hidden = int(self.cfg["hidden_size"])
        self.num_groups = self.hidden // self.group_size
        self.n_layers = int(self.cfg["num_hidden_layers"])
        self.n_heads = int(self.cfg["num_attention_heads"])
        self.n_kv = int(self.cfg["num_key_value_heads"])
        self.head_dim = int(self.cfg["head_dim"])
        self.eps = float(self.cfg["rms_norm_eps"])
        self.window = int(self.cfg["sliding_window"])
        self.w = {}
        with safe_open(str(draft_dir / "model.safetensors"), framework="pt", device=str(self.device)) as f:
            for k in f.keys():  # noqa: SIM118
                self.w[k] = f.get_tensor(k).to(dtype)
        self.embed = embed.to(self.device, dtype)
        self.lm_head = lm_head.to(self.device, head_dtype or dtype)
        self.cos, self.sin = rope_tables(
            self.head_dim, float(self.cfg["rope_parameters"]["rope_theta"]), 1 << 18, self.device
        )

    def lin(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return (x.to(self.dtype) @ self.w[name].t()).to(self.dtype)

    def context_kv(self, aux: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """aux [n_ctx, 5 * hidden] (positions 0..n_ctx-1) -> per layer (k with k_norm + RoPE, v)."""
        n = rms_norm(self.lin(aux, "fc.weight"), self.w["hidden_norm.weight"], self.eps).to(self.dtype)
        pos = torch.arange(aux.shape[0], device=self.device)
        out = []
        for i in range(self.n_layers):
            k = self.lin(n, f"layers.{i}.self_attn.k_proj.weight").view(-1, self.n_kv, self.head_dim)
            v = self.lin(n, f"layers.{i}.self_attn.v_proj.weight").view(-1, self.n_kv, self.head_dim)
            k = rms_norm(k, self.w[f"layers.{i}.self_attn.k_norm.weight"], self.eps).to(self.dtype)
            out.append((apply_rope(k, self.cos[pos], self.sin[pos]).to(self.dtype), v))
        return out

    def conv(self, h: torch.Tensor, delta: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        """Input-dependent grouped causal conv of width `taps` inside the block."""
        blocks = h.float().unflatten(-1, (self.num_groups, self.group_size))
        coeff = base.float().view(1, self.taps, self.num_groups, self.group_size) + delta.float().unsqueeze(-1)
        out = coeff[:, 0] * blocks
        position = torch.arange(h.shape[0], device=h.device) % self.block_size
        for tap in range(1, self.taps):
            shifted = torch.nn.functional.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
            out = out + coeff[:, tap] * shifted * (position >= tap).view(-1, 1, 1)
        return out.flatten(-2).to(self.dtype)

    def coeffs(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return self.lin(x, name).float().reshape(x.shape[0], 2, self.taps, self.num_groups)

    def attention(
        self, i: int, x: torch.Tensor, pos: torch.Tensor, ctx: tuple[torch.Tensor, torch.Tensor], ctx_pos: torch.Tensor
    ) -> torch.Tensor:
        q = self.lin(x, f"layers.{i}.self_attn.q_proj.weight").view(-1, self.n_heads, self.head_dim)
        k = self.lin(x, f"layers.{i}.self_attn.k_proj.weight").view(-1, self.n_kv, self.head_dim)
        v = self.lin(x, f"layers.{i}.self_attn.v_proj.weight").view(-1, self.n_kv, self.head_dim)
        q = rms_norm(q, self.w[f"layers.{i}.self_attn.q_norm.weight"], self.eps).to(self.dtype)
        k = rms_norm(k, self.w[f"layers.{i}.self_attn.k_norm.weight"], self.eps).to(self.dtype)
        q = apply_rope(q, self.cos[pos], self.sin[pos])
        k = apply_rope(k, self.cos[pos], self.sin[pos]).to(self.dtype)
        all_k = torch.cat([ctx[0], k]).repeat_interleave(self.n_heads // self.n_kv, dim=1).float()
        all_v = torch.cat([ctx[1], v]).repeat_interleave(self.n_heads // self.n_kv, dim=1).float()
        scores = torch.einsum("qhd,khd->hqk", q, all_k) / (self.head_dim**0.5)
        kv_pos = torch.cat([ctx_pos, pos])
        allowed = (pos[:, None] - kv_pos[None, :]) < self.window
        scores = scores.masked_fill(~allowed[None], float("-inf"))
        out = torch.einsum("hqk,khd->qhd", scores.softmax(-1), all_v).to(self.dtype)
        return self.lin(out.reshape(self.block_size, -1), f"layers.{i}.self_attn.o_proj.weight")

    @torch.no_grad()
    def draft(self, ctx_kv, n_ctx: int, anchor: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Candidates [15, 16], lattice scores [15, 16 prev, 16 cand] and the final hidden rows [15, hidden] of the
        block that starts at position n_ctx (context rows 0..n_ctx-1, window-limited)."""
        lo = max(0, n_ctx - self.window)
        ctx_pos = torch.arange(lo, n_ctx, device=self.device)
        ctx = [(k[lo:n_ctx], v[lo:n_ctx]) for k, v in ctx_kv]
        ids = torch.tensor([anchor] + [self.mask_token_id] * self.num_spec, device=self.device)
        pos = torch.arange(n_ctx, n_ctx + self.block_size, device=self.device)
        h, residual = self.embed[ids], None
        for i in range(self.n_layers):
            residual = h if residual is None else (residual.float() + h.float()).to(self.dtype)
            x = rms_norm(residual, self.w[f"layers.{i}.input_layernorm.weight"], self.eps).to(self.dtype)
            a = self.coeffs(x, f"layers.{i}.attention_conv.kernel_projection.weight")
            x = self.conv(x, a[:, 0], self.w[f"layers.{i}.attention_conv.base_kernel"][0])
            attn = self.conv(
                self.attention(i, x, pos, ctx[i], ctx_pos), a[:, 1], self.w[f"layers.{i}.attention_conv.base_kernel"][1]
            )
            residual = (residual.float() + attn.float()).to(self.dtype)
            y = rms_norm(residual, self.w[f"layers.{i}.post_attention_layernorm.weight"], self.eps).to(self.dtype)
            m = self.coeffs(y, f"layers.{i}.mlp_conv.kernel_projection.weight")
            y = self.conv(y, m[:, 0], self.w[f"layers.{i}.mlp_conv.base_kernel"][0])
            gate = self.lin(y, f"layers.{i}.mlp.gate_proj.weight").float()
            up = self.lin(y, f"layers.{i}.mlp.up_proj.weight").float()
            prod = (gate * torch.sigmoid(gate) * up).to(self.dtype)
            h = self.conv(
                self.lin(prod, f"layers.{i}.mlp.down_proj.weight"),
                m[:, 1],
                self.w[f"layers.{i}.mlp_conv.base_kernel"][1],
            )
        final = rms_norm(residual.float() + h.float(), self.w["norm.weight"], self.eps).to(self.dtype)[1:]
        cand, scores = self.select(final, anchor)
        return cand, scores, final

    def select(self, hidden: torch.Tensor, anchor: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.head_dtype is None:
            logits = hidden.float() @ self.lm_head.float().t()
        else:
            logits = (hidden.to(self.head_dtype) @ self.lm_head.t()).float()
        unary, cand = torch.topk(logits, self.top_k, dim=-1)
        hp = self.lin(hidden, "candidate_selector.hidden_projection.weight")
        prev = torch.cat([torch.full((1, self.top_k), anchor, dtype=torch.long, device=self.device), cand[:-1]])
        pred = self.w["candidate_selector.predecessor_codebook"][prev]
        succ = self.w["candidate_selector.successor_codebook"][cand]
        pair = torch.einsum("lpr,lcr->lpc", (pred * hp[:, None]).float(), succ.float())
        return cand, unary[:, None, :] + pair


def lattice_walk(cand: torch.Tensor, scores: torch.Tensor) -> list[int]:
    """Greedy path: position 0 transitions from the anchor (row 0 of its score matrix)."""
    tokens, prev = [], 0
    for step in range(cand.shape[0]):
        idx = int(torch.argmax(scores[step, prev]))
        tokens.append(int(cand[step, idx]))
        prev = idx
    return tokens


def accepted(draft: list[int], truth: list[int]) -> int:
    n = 0
    for d, t in zip(draft, truth, strict=False):
        if d != t:
            break
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--taps",
        choices=("out", "in"),
        default="out",
        help="out: residual stream after layer i (hidden_states[i + 1]); in: entering layer i",
    )
    ap.add_argument("--positions", type=int, default=64, help="anchor positions sampled per reasoning trace")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument(
        "--bits",
        default="16",
        choices=("16", "8", "4", "4mse"),
        help="fake-quantize the drafter's quantizable linears (block 32) as the ONNX export does",
    )
    args = ap.parse_args()

    ref = GlimmerRef(device=args.device)
    corpus = json.loads((CORPUS / "corpus.json").read_text())
    score_from = json.loads((CORPUS / "score_from.json").read_text())
    drafter = GlimmerDFlash2(ref.text.embed_tokens.weight.detach(), ref.lm_head.detach(), device=args.device)
    if args.bits != "16":
        for name in list(drafter.w):
            if name in QUANTIZED or name.split(".", 2)[-1] in QUANTIZED:
                w = drafter.w[name]
                packed, scales = (
                    quantize_int4_mse(w) if args.bits == "4mse" else quantize_blockwise(w, int(args.bits), 32)
                )
                drafter.w[name] = (
                    dequantize_blockwise(packed, scales, 4 if args.bits == "4mse" else int(args.bits))
                    .reshape(w.shape)
                    .to(w.device, w.dtype)
                )
    offset = 1 if args.taps == "out" else 0
    totals = {"walk": 0, "unary": 0, "n": 0}
    for name in ("reasoning_mmlu", "reasoning_code", "reasoning_math"):
        ids = corpus[name]
        with torch.no_grad():
            x = torch.as_tensor(ids, device=ref.device).reshape(1, -1)
            hs = ref.text(input_ids=x, use_cache=False, output_hidden_states=True).hidden_states
            aux = torch.cat([hs[i + offset][0] for i in drafter.target_layer_ids], dim=-1)
            del hs
            ctx_kv = drafter.context_kv(aux)
        start, end = score_from[name], len(ids) - drafter.block_size
        step = max(1, (end - start) // args.positions)
        walk = unary = n = 0
        for p in range(start, end, step):
            cand, scores, _ = drafter.draft(ctx_kv, p, ids[p])
            truth = ids[p + 1 : p + drafter.block_size]
            walk += accepted(lattice_walk(cand, scores), truth)
            unary += accepted(cand[:, 0].tolist(), truth)
            n += 1
        print(f"{name}: {n} anchors, mean accepted drafts lattice {walk / n:.2f} / top-1 {unary / n:.2f}", flush=True)
        totals["walk"] += walk
        totals["unary"] += unary
        totals["n"] += n
    print(
        json.dumps(
            {
                "taps": args.taps,
                "bits": args.bits,
                "anchors": totals["n"],
                "lattice": round(totals["walk"] / totals["n"], 3),
                "top1": round(totals["unary"] / totals["n"], 3),
            }
        )
    )


if __name__ == "__main__":
    main()
