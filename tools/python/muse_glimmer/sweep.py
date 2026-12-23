# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Precision sweeps on the PyTorch reference: fake-quantize linear weights per plan and measure KLD vs BF16.

  python sweep.py --ref <kld_ref> --preset groups --out sweep.jsonl [--shard 0 --shards 4]

Each plan maps linear names (layers.<i>.<suffix>, lm_head) to 4 / 8 / 16 bits or "qad" (official QAD INT4 codes), or
"qad_rtn" (QAD weights re-quantized to symmetric block-32 INT4). Weights are quantized with the exact MatMulNBits
encoding the builder writes (quant_utils.quantize_blockwise), so the KLD predicts the ONNX package's.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from gptq import GROUP_MODULES, dequant_packed
from kld import OVERALL, load_ref, scored_rows, summarize
from pytorch_ref import LAYER_LINEARS, MODEL, GlimmerRef, QadCodes, compute_kld
from quant_utils import fake_quant, short_scales
from safetensors.torch import load_file

NUM_LAYERS = 52
GROUPS = sorted(set(LAYER_LINEARS.values()))


ALL_LAYERS = tuple(range(NUM_LAYERS))


def names_in_group(group: str, layers=ALL_LAYERS) -> list[str]:
    return [f"layers.{i}.{s}" for i in layers for s, g in LAYER_LINEARS.items() if g == group]


def all_layer_linears(layers=ALL_LAYERS) -> list[str]:
    return [f"layers.{i}.{s}" for i in layers for s in LAYER_LINEARS]


def plan(default=16, lm_head=16, **group_bits) -> dict:
    p = dict.fromkeys(all_layer_linears(), default)
    for g, b in group_bits.items():
        for n in names_in_group(g):
            p[n] = b
    p["lm_head"] = lm_head
    return p


def presets(name: str) -> list[tuple[str, dict]]:
    if name == "basic":
        return [
            ("bf16", plan()),
            ("int8_all", plan(8)),
            ("int4_all", plan(4)),
            ("qad_all", plan("qad")),
            ("qad_rtn_all", plan("qad_rtn")),
            ("lm_head_int8", plan(lm_head=8)),
            ("lm_head_int4", plan(lm_head=4)),
            ("lm_head_qad", plan(lm_head="qad")),
        ]
    if name == "groups":
        out = []
        for g in GROUPS:
            out.append((f"int4_{g}", plan(**{g: 4})))
            out.append((f"int8_{g}", plan(**{g: 8})))
            out.append((f"qad_{g}", plan(**{g: "qad"})))
        return out
    if name in ("layers_int4", "layers_qad"):
        mode = 4 if name == "layers_int4" else "qad"
        out = []
        for i in range(NUM_LAYERS):
            for part, groups in (("attn", ("attn_qkv", "attn_gate", "attn_o")), ("mlp", ("mlp_up", "mlp_down"))):
                p = plan()
                for g in groups:
                    for n in names_in_group(g, [i]):
                        p[n] = mode
                out.append((f"{name}_{i}_{part}", p))
        return out
    if name.startswith("gptq:"):
        # gptq:<dir>[:<recipe json>] - INT4 groups from the GPTQ dir, the recipe's 8-bit groups RTN INT8
        parts = name.split(":", 2)
        d = parts[1]
        rec = json.loads(parts[2]) if len(parts) > 2 else {}
        groups = {g: b for g, b in rec.items() if g != "lm_head"}
        p = plan(f"gptq:{d}", lm_head=rec.get("lm_head", 16), **groups)
        # The result name keeps every recipe entry, lm_head included: --out resumes by name.
        return [(f"gptq_{Path(d).name}" + ("_" + "_".join(f"{g}{b}" for g, b in rec.items()) if rec else ""), p)]
    if name.startswith("rtn:"):
        rec = json.loads(name[4:])
        groups = {g: b for g, b in rec.items() if g != "lm_head"}
        p = plan(4, lm_head=rec.get("lm_head", 16), **groups)
        return [("rtn_" + "_".join(f"{g}{b}" for g, b in rec.items()), p)]
    raise ValueError(name)


class Corpus:
    def __init__(self, ref_dir: Path, names=OVERALL):
        self.corpus = json.loads((ref_dir / "corpus.json").read_text())
        self.score_from = json.loads((ref_dir / "score_from.json").read_text())
        self.names = [n for n in names if n in self.corpus]
        self.start = {n: scored_rows(self.corpus, self.score_from, n) for n in self.names}
        t0 = time.time()
        self.ref = {n: load_ref(ref_dir, n, self.start[n]).pin_memory() for n in self.names}
        print(f"reference logits loaded in {time.time() - t0:.0f}s", flush=True)

    def evaluate(self, model: GlimmerRef) -> dict:
        report = {}
        for n in self.names:
            ids = self.corpus[n]
            logits = model.logits(ids, rows=slice(self.start[n], None))
            report[n] = compute_kld(self.ref[n], logits)
            del logits
        report["overall"] = summarize(report, self.names)
        return report


class QadRtn:
    """QAD weights re-quantized to the builder's symmetric block-32 INT4 grid."""

    def __init__(self, qad: QadCodes):
        self.qad = qad

    def dequant(self, name: str) -> torch.Tensor:
        return fake_quant(self.qad.dequant(name), 4, 32)


class GptqCodes:
    """Dequantized GPTQ INT4 weights (gptq.py output) for single linears of the HF model.

    The scales are rounded as the builder exports them; `short=False` is for a package from before short scales
    (onnx_graph.has_short_scales)."""

    def __init__(self, path: Path, short: bool = True):
        self.path = path
        self.short = short
        self._layers = {}

    def dequant(self, name: str) -> torch.Tensor:
        _, i, suffix = name.split(".", 2)
        i = int(i)
        if i not in self._layers:
            self._layers[i] = load_file(str(self.path / f"layer_{i}.safetensors"))
        group = next(g for g, mods in GROUP_MODULES.items() if suffix in mods)
        scales = self._layers[i][f"{group}.scales"]
        w = dequant_packed(self._layers[i][f"{group}.qweight"], short_scales(scales) if self.short else scales)
        mods = GROUP_MODULES[group]
        sizes = {
            "self_attn.q_proj": 4096,
            "self_attn.k_proj": 256,
            "self_attn.v_proj": 256,
            "mlp.gate_proj": 19968,
            "mlp.up_proj": 19968,
        }
        off = sum(sizes.get(m, w.shape[0]) for m in mods[: mods.index(suffix)])
        return w[off : off + sizes.get(suffix, w.shape[0])]


def apply_plan(model: GlimmerRef, p: dict, qad: QadCodes | None):
    model.restore()
    mods = dict(model.linears())
    gptq = {}
    for name, mode in p.items():
        if mode == 16:
            continue
        mod = mods[name]
        model._saved[name] = mod.weight.data.clone()
        if mode == "qad":
            w = qad.dequant(name)
        elif mode == "qad_rtn":
            w = fake_quant(qad.dequant(name), 4, 32)
        elif isinstance(mode, str) and mode.startswith("gptq:"):
            d = mode[5:]
            gptq.setdefault(d, GptqCodes(Path(d)))
            w = gptq[d].dequant(name)
        else:
            # The builder stores LM head scales in the head's FP16 activation type (Recipe.lm_head_dtype default) and
            # rounds them before choosing codes, so the head is fake-quantized with FP16 scales.
            scale_dtype = torch.float16 if name == "lm_head" else torch.bfloat16
            w = fake_quant(mod.weight.data, int(mode), 32, scale_dtype)
        mod.weight.data.copy_(w.to(mod.weight.device, mod.weight.dtype))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--preset", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--only", nargs="*", default=[])
    args = ap.parse_args()
    plans = presets(args.preset)[args.shard :: args.shards]
    if args.only:
        plans = [(n, p) for n, p in plans if n in args.only]
    done = set()
    if args.out.exists():
        done = {json.loads(line)["name"] for line in args.out.read_text().splitlines() if line.strip()}
    plans = [(n, p) for n, p in plans if n not in done]
    if not plans:
        return
    corpus = Corpus(args.ref)
    model = GlimmerRef(MODEL, device="cuda:0")
    qad = QadCodes() if any(m in ("qad", "qad_rtn") for _, p in plans for m in p.values()) else None
    for name, p in plans:
        t0 = time.time()
        apply_plan(model, p, qad)
        report = corpus.evaluate(model)
        rec = {"name": name, "seconds": round(time.time() - t0, 1), **report}
        with args.out.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        o = report["overall"]
        per = " ".join(f"{k}={report[k]['mean_kld']:.5f}" for k in corpus.names)
        print(f"{name:28s} kld={o['mean_kld']:.5f} top1={o['top1_match']:.4f}  {per}  ({rec['seconds']}s)", flush=True)
    model.restore()


if __name__ == "__main__":
    main()
