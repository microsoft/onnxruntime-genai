# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Parity of a (possibly truncated, --max-layers) ONNX package against the HF reference with the same layers.

The reference applies the package's recipe (build_recipe.json): the GPTQ codes of its `int4_weights` directory for INT4
groups, round-to-nearest fake quantization otherwise, and FP16 scales for an FP16 LM head, so a package is compared
with the same quantized weights. Reports KLD / top-1 / max |dlogit| for chunked prefill positions before and
after the 2048-token sliding window, and for token-by-token decode steps.

  python parity.py --onnx <pkg> [--tokens 5000] [--decode 64]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from onnx_graph import has_short_scales
from ort_runner import OrtGlimmer
from pytorch_ref import LAYER_LINEARS, MODEL, compute_kld
from quant_utils import fake_quant
from safetensors import safe_open
from sweep import GptqCodes


class TruncatedRef:
    def __init__(self, num_layers: int, recipe: dict | None, short: bool = True, device="cuda:0"):
        # `short`: whether the compared package has short INT4 scales (onnx_graph.has_short_scales).
        # Needs a transformers build with Muse Glimmer.
        from transformers import AutoConfig  # noqa: PLC0415
        from transformers.models.muse_glimmer import modeling_muse_glimmer  # noqa: PLC0415

        cfg = AutoConfig.from_pretrained(str(MODEL)).text_config
        cfg.num_hidden_layers = num_layers
        cfg.layer_types = cfg.layer_types[:num_layers]
        cfg.layer_rope_theta = cfg.layer_rope_theta[:num_layers]
        cfg._attn_implementation = "sdpa"
        torch.set_default_dtype(torch.bfloat16)
        with torch.device(device):
            self.model = modeling_muse_glimmer.MuseGlimmerTextModel(cfg)
        torch.set_default_dtype(torch.float32)
        self.model.eval()
        index = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
        files = {}

        def get(key):
            f = index[key]
            if f not in files:
                files[f] = safe_open(str(MODEL / f), framework="pt")
            return files[f].get_tensor(key)

        sd = {}
        for k in self.model.state_dict():
            sd[k] = get(f"model.language_model.{k}")
        self.model.load_state_dict(sd)
        self.lm_head = get("lm_head.weight").to(device)
        self.cfg = cfg
        if recipe:
            groups = {"attn_qkv", "attn_gate", "attn_o", "mlp_up", "mlp_down"}
            gptq = GptqCodes(Path(recipe["int4_weights"]), short) if recipe.get("int4_weights") else None
            for i, layer in enumerate(self.model.layers):
                for suffix, group in LAYER_LINEARS.items():
                    bits = (
                        int(recipe.get("overrides", {}).get(f"{i}.{group}", recipe[group])) if group in groups else 16
                    )
                    if bits < 16:
                        mod = layer.get_submodule(suffix)
                        if bits == 4 and gptq is not None:  # the builder exports these GPTQ codes
                            w = gptq.dequant(f"layers.{i}.{suffix}")
                        else:
                            w = fake_quant(mod.weight.data, bits, recipe["block_size"])
                        mod.weight.data.copy_(w.to(mod.weight.device, mod.weight.dtype))
            if recipe["lm_head"] < 16:
                scale_dtype = torch.float16 if recipe.get("lm_head_dtype", "fp16") == "fp16" else torch.bfloat16
                self.lm_head = fake_quant(self.lm_head, recipe["lm_head"], recipe["block_size"], scale_dtype)

    @torch.no_grad()
    def logits(self, ids):
        x = torch.tensor([ids], device=self.lm_head.device)
        h = self.model(input_ids=x, use_cache=False).last_hidden_state[0]
        cap = float(self.cfg.final_logit_softcapping)
        out = (h.float() @ self.lm_head.float().t()) * float(self.cfg.output_multiplier)
        return cap * torch.tanh(out / cap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--ref-corpus", type=Path, default=Path("/data/models/Muse-Glimmer-1.5-30B-ONNX-work/kld_ref"))
    ap.add_argument("--tokens", type=int, default=5000)
    ap.add_argument("--decode", type=int, default=48)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--exact", action="store_true", help="Compare with the BF16 reference (no fake quantization)")
    args = ap.parse_args()
    meta = json.loads((args.onnx / "build_recipe.json").read_text())
    num_layers = meta.get("max_layers") or 52
    ids = json.loads((args.ref_corpus / "corpus.json").read_text())["prose"][: args.tokens + args.decode]
    prompt, tail = ids[: args.tokens], ids[args.tokens :]
    ref = TruncatedRef(num_layers, None if args.exact else meta["recipe"], has_short_scales(args.onnx / "model.onnx"))
    ref_logits = ref.logits(ids)
    del ref
    torch.cuda.empty_cache()
    model = OrtGlimmer(args.onnx, max_tokens=len(ids) + 256, chunk=args.chunk)
    pre = model.prefill(prompt, chunk=args.chunk)
    dec = torch.cat([model.forward([t]) for t in tail]) if tail else None
    rows = {"prefill<=2048": (0, min(2048, args.tokens)), "prefill>2048": (2048, args.tokens)}
    report = {}
    for k, (a, b) in rows.items():
        if b > a:
            r, q = ref_logits[a:b], pre[a:b]
            report[k] = {**compute_kld(r, q), "max_abs": float((r - q).abs().max())}
    if dec is not None:
        r = ref_logits[args.tokens : args.tokens + len(tail)]
        report["decode"] = {**compute_kld(r, dec), "max_abs": float((r - dec).abs().max())}
    for k, v in report.items():
        print(
            f"{k:14s} kld={v['mean_kld']:.6f} max_kld={v['max_kld']:.5f} top1={v['top1_match']:.4f} "
            f"max|d|={v['max_abs']:.4f} n={v['num_tokens']}"
        )


if __name__ == "__main__":
    main()
