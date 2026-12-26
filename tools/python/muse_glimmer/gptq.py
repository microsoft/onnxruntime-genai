# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Sequential GPTQ for Muse Glimmer 1.5: symmetric block-32 INT4 codes + BF16 scales for MatMulNBits.

Layer by layer, each projection group is quantized from the Hessian of the inputs it sees in the partially quantized
model (inputs to later sub-layers come from already-quantized earlier projections):
  attention input -> qkv, gate;  gated attention output -> o_proj;  MLP input -> gate/up;  SwiGLU output -> down.
Groups the recipe keeps at 8 bits are RTN-quantized (they are near-lossless); 16-bit groups stay BF16.

  python gptq.py --out <dir> [--recipe '{"attn_qkv": 8, ...}'] [--seqs 128 --seq-len 2048] [--traces <jsonl>]

The output directory holds layer_<i>.safetensors with "<group>.qweight" ([N, K/2] uint8, low nibble = even column,
codes offset by 8) and "<group>.scales" ([N, K/32] BF16) for every INT4 group, and the calibration metadata.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from pytorch_ref import MODEL
from quant_utils import fake_quant, short_scales
from safetensors.torch import save_file
from transformers import AutoTokenizer

GROUP_MODULES = {
    "attn_qkv": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "attn_gate": ("self_attn.gate_proj",),
    "attn_o": ("self_attn.o_proj",),
    "mlp_up": ("mlp.gate_proj", "mlp.up_proj"),
    "mlp_down": ("mlp.down_proj",),
}
# Stage = (module whose input is captured, groups quantized from that Hessian)
STAGES = (
    ("self_attn.q_proj", ("attn_qkv", "attn_gate")),
    ("self_attn.o_proj", ("attn_o",)),
    ("mlp.gate_proj", ("mlp_up",)),
    ("mlp.down_proj", ("mlp_down",)),
)


# ---------------------------------------------------------------------------------------------
# GPTQ core (block-32 symmetric INT4, BF16 scales), from tools/python/inkling-2-mini/gptq_quantizer.py
# ---------------------------------------------------------------------------------------------


def pack_signed_int4_to_u8(q_int8: torch.Tensor) -> torch.Tensor:
    u = (q_int8.to(torch.int16) + 8).to(torch.uint8)
    return (u[..., 0::2] | (u[..., 1::2] << 4)).contiguous()


def dequant_packed(packed_u8: torch.Tensor, scales_bf16: torch.Tensor) -> torch.Tensor:
    lo = (packed_u8 & 0x0F).to(torch.int16) - 8
    hi = ((packed_u8 >> 4) & 0x0F).to(torch.int16) - 8
    q = torch.stack([lo, hi], dim=-1).reshape(*scales_bf16.shape, 32).float()
    return (q * scales_bf16.float().unsqueeze(-1)).reshape(scales_bf16.shape[0], -1).to(torch.bfloat16)


@torch.no_grad()
def gptq_int4(w_f32: torch.Tensor, h: torch.Tensor, damp_pct: float = 0.01, row_chunk: int = 16384):
    """Block-Cholesky GPTQ of [N, K] with Hessian [K, K]; per-32 BF16 scale from an MSE search; returns codes/scales."""
    n_rows, k_dim = w_f32.shape
    nb = k_dim // 32
    dev = w_f32.device
    eps = 1e-12
    hp = h.to(device=dev, dtype=torch.float64).clone()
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
    ratios = torch.linspace(0.68, 1.12, 20, device=dev)
    packed_chunks, scale_chunks = [], []
    for r0 in range(0, n_rows, row_chunk):
        r1 = min(r0 + row_chunk, n_rows)
        w_work = w_f32[r0:r1].float().clone()
        if dead.any():
            w_work[:, dead] = 0.0
        q_int = torch.empty((r1 - r0, k_dim), dtype=torch.int8, device=dev)
        scales = torch.empty((r1 - r0, nb), dtype=torch.bfloat16, device=dev)
        for bi in range(nb):
            b0, b1 = bi * 32, (bi + 1) * 32
            wb = w_work[:, b0:b1]
            amax = wb.abs().amax(dim=-1)
            argmax = wb.abs().argmax(dim=-1, keepdim=True)
            smax = torch.gather(wb, -1, argmax).squeeze(-1)
            signed = torch.where(smax.abs() < eps, torch.full_like(smax, eps), smax / -8.0)
            best_s = short_scales(signed.to(torch.bfloat16))
            sf0 = best_s.float().unsqueeze(-1)
            sf0_s = torch.where(sf0.abs() < eps, torch.full_like(sf0, eps), sf0)
            best_err = ((torch.clamp(torch.round(wb / sf0_s), -8, 7) * sf0 - wb) ** 2).mean(dim=-1)
            base = (amax / 7.5).clamp(min=eps)
            for r in ratios:
                sc = short_scales((base * r).to(torch.bfloat16))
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
        del w_work, q_int
    return torch.cat(packed_chunks), torch.cat(scale_chunks)


# ---------------------------------------------------------------------------------------------
# Calibration data
# ---------------------------------------------------------------------------------------------


def hessian_error(w: torch.Tensor, q: torch.Tensor, h: torch.Tensor) -> float:
    """Hessian-weighted output error trace((W - Q) H (W - Q)^T) / N."""
    d = w - q.float()
    return float(((d @ h) * d).sum() / d.shape[0])


def calibration_ids(tok, n_seqs: int, seq_len: int, traces: Path | None, trace_frac: float = 1 / 3) -> torch.Tensor:
    """Mixed calibration sequences that do not overlap the KLD corpus (wikitext-2 test, the GenAI builder sources and
    the three KLD reasoning prompts): wikitext-2 train prose, Python sources and optional model-written replies."""
    from datasets import load_dataset  # noqa: PLC0415 (optional dependency)

    def chunks(ids, n):
        out = []
        if n <= 0:
            return out
        step = max(seq_len - 1, (len(ids) - seq_len) // max(n, 1))
        for s in range(0, len(ids) - seq_len + 1, step):
            out.append([tok.bos_token_id, *ids[s : s + seq_len - 1]])
            if len(out) == n:
                break
        return out

    n_trace = int(n_seqs * trace_frac) if traces else 0
    n_code = (n_seqs - n_trace) // 2
    n_prose = n_seqs - n_trace - n_code
    wiki = "".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"])
    prose = chunks(tok(wiki[:20_000_000], add_special_tokens=False)["input_ids"], n_prose)
    import transformers  # noqa: PLC0415

    files = sorted((Path(transformers.__file__).parent / "models").glob("*/modeling_*.py"))
    code_text = "\n\n".join(p.read_text() for p in files[::7][:200])
    code = chunks(tok(code_text, add_special_tokens=False)["input_ids"], n_code)
    seqs = prose + code
    n_traced = 0
    if n_trace > 0:
        stream = []
        for line in traces.read_text().splitlines():
            if line.strip():
                stream.extend(json.loads(line)["ids"])
        traced = [stream[s : s + seq_len] for s in range(0, len(stream) - seq_len + 1, seq_len)][:n_trace]
        n_traced = len(traced)
        seqs += traced
    if (len(prose), len(code), n_traced) != (n_prose, n_code, n_trace) or any(len(s) != seq_len for s in seqs):
        raise ValueError(
            f"calibration sources are too short: {len(prose)} prose / {len(code)} code / {n_traced} trace sequences "
            f"of {seq_len} tokens, {n_prose} / {n_code} / {n_trace} requested"
        )
    return torch.tensor(seqs, dtype=torch.long)


# ---------------------------------------------------------------------------------------------
# Sequential quantization
# ---------------------------------------------------------------------------------------------


class _CaptureDoneError(Exception):
    pass


def load_text_model(device: str):
    # Needs a transformers build with Muse Glimmer; importing the auto class registers its configuration.
    from transformers import AutoModelForImageTextToText  # noqa: F401, PLC0415
    from transformers.models.muse_glimmer import modeling_muse_glimmer  # noqa: PLC0415

    full = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, device_map=device, attn_implementation="sdpa"
    )
    full.eval()
    return full.model.language_model


@torch.no_grad()
def run(args):
    torch.backends.cuda.matmul.allow_tf32 = True
    recipe = {"attn_qkv": 4, "attn_gate": 4, "attn_o": 4, "mlp_up": 4, "mlp_down": 4, "overrides": {}}
    recipe.update(json.loads(args.recipe) if args.recipe else {})

    def bits(i, group):
        return int(recipe["overrides"].get(f"{i}.{group}", recipe[group]))

    args.out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(MODEL))
    ids = calibration_ids(tok, args.seqs, args.seq_len, args.traces, args.trace_frac)
    dev = torch.device("cuda:0")
    model = load_text_model("cuda:0")
    cfg = model.config
    t0 = time.time()
    hidden = torch.empty(ids.shape[0], ids.shape[1], cfg.hidden_size, dtype=torch.bfloat16, device=dev)
    for s in range(0, ids.shape[0], args.batch):
        hidden[s : s + args.batch] = model.embed_tokens(ids[s : s + args.batch].to(dev))
    pos = torch.arange(ids.shape[1], device=dev)[None]
    rope = model.rotary_emb(hidden[:1], pos)
    num_layers = args.layers or cfg.num_hidden_layers
    report = {}
    for i in range(num_layers):
        layer = model.layers[i]
        pe = rope if cfg.layer_rope_theta[i] else None

        def forward_all(capture: str | None, layer=layer, pe=pe):
            """Run the layer over every calibration batch; with capture, accumulate the module input's X^T X."""
            h_acc = [None, 0]
            handle = None
            if capture is not None:
                mod = layer.get_submodule(capture)

                def hook(_m, inp):
                    x = inp[0].reshape(-1, inp[0].shape[-1]).float()
                    if h_acc[0] is None:
                        h_acc[0] = torch.zeros(x.shape[1], x.shape[1], dtype=torch.float32, device=dev)
                    h_acc[0].addmm_(x.t(), x)
                    h_acc[1] += x.shape[0]
                    raise _CaptureDoneError

                handle = mod.register_forward_pre_hook(hook)
            try:
                for s in range(0, hidden.shape[0], args.batch):
                    try:
                        out = layer(hidden[s : s + args.batch], position_embeddings=pe, position_ids=pos)
                    except _CaptureDoneError:
                        continue
                    if capture is None:
                        hidden[s : s + args.batch] = out[0] if isinstance(out, tuple) else out
            finally:
                if handle is not None:
                    handle.remove()
            return None if h_acc[0] is None else h_acc[0] / h_acc[1]

        saved = {}
        layer_report = {}
        for capture, groups in STAGES:
            todo = [g for g in groups if bits(i, g) < 16]
            if not todo:
                continue
            need_h = any(bits(i, g) == 4 for g in todo)
            h = forward_all(capture) if need_h else None
            for g in todo:
                mods = [layer.get_submodule(m) for m in GROUP_MODULES[g]]
                w = torch.cat([m.weight.data for m in mods]).float()
                if bits(i, g) == 4:
                    packed, scales = gptq_int4(w, h, damp_pct=args.damp)
                    deq = dequant_packed(packed, scales)
                    saved[f"{g}.qweight"] = packed.cpu()
                    saved[f"{g}.scales"] = scales.cpu()
                    rtn = fake_quant(w.to(torch.bfloat16), 4, 32).float()
                    layer_report[g] = {"gptq": hessian_error(w, deq, h), "rtn": hessian_error(w, rtn, h)}
                else:
                    deq = fake_quant(w.to(torch.bfloat16), bits(i, g), 32)
                off = 0
                for m in mods:
                    n = m.weight.shape[0]
                    m.weight.data.copy_(deq[off : off + n].to(m.weight.dtype))
                    off += n
            del h
        forward_all(None)
        save_file(saved, str(args.out / f"layer_{i}.safetensors"))
        report[i] = layer_report
        print(
            f"layer {i:2d} {time.time() - t0:7.1f}s  "
            + "  ".join(f"{g}: {v['gptq'] / max(v['rtn'], 1e-30):.3f}" for g, v in layer_report.items()),
            flush=True,
        )
    meta = {
        "recipe": recipe,
        "seqs": args.seqs,
        "seq_len": args.seq_len,
        "damp": args.damp,
        "traces": str(args.traces) if args.traces else None,
        "trace_frac": args.trace_frac,
        "layers": num_layers,
        "error_ratio_gptq_over_rtn": report,
    }
    (args.out / "gptq_meta.json").write_text(json.dumps(meta, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--recipe", default="")
    ap.add_argument("--seqs", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--traces", type=Path, default=None)
    ap.add_argument("--trace-frac", type=float, default=1 / 3, help="Fraction of sequences from --traces")
    ap.add_argument("--layers", type=int, default=None, help="Debug: only the first N layers")
    args = ap.parse_args()
    # Layers run without an attention mask, so the 39 sliding-window layers would attend past their 2048-token
    # window in longer sequences.
    if args.seq_len > 2048:
        ap.error("--seq-len must not exceed the 2048-token sliding window")
    run(args)


if __name__ == "__main__":
    main()
