# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Parity of a (possibly truncated, --max-layers) ONNX package with the HF model on the package's own weights.

The reference runs what the package ships (package_weights.py): the dequantized codes and scales of every projection, the
LM head in the type of its activations, and the rounding of the KV cache. The differences left are the runtime's
arithmetic. Reports KLD / top-1 / max |dlogit| for chunked prefill positions before and after the 2048-token sliding
window, and for token-by-token decode steps.

Parity does not say whether the package's weights are any good: `--checkpoint` compares with the BF16 checkpoint instead,
which measures the quantization (kld.py eval does so for a complete package on its reference corpus).

  python parity.py --onnx <pkg> [--tokens 5000] [--decode 64] [--checkpoint]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from ort_runner import OrtGlimmer
from package_weights import DECODER_PROJECTIONS, GraphWeights, kv_cache_scales, module_weights, round_to_cache
from pytorch_ref import LAYER_LINEARS, MODEL, compute_kld
from safetensors import safe_open


class TruncatedRef:
    """The first `num_layers` layers of the HF text model and its LM head, with the weights of `package` or, without one,
    of the checkpoint."""

    def __init__(self, num_layers: int, package: Path | None, device="cuda:0"):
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

        self.model.load_state_dict({k: get(f"model.language_model.{k}") for k in self.model.state_dict()})
        self.cfg = cfg
        self.cache_scales = {}
        if package is None:
            self.lm_head, self.head_dtype = get("lm_head.weight").to(device), torch.float32
            return
        graph = GraphWeights(package / "model.onnx")
        for i, layer in enumerate(self.model.layers):
            rows = {module: layer.get_submodule(module).out_features for module in LAYER_LINEARS}
            for module, weight in module_weights(graph, f"/model/layers.{i}/", DECODER_PROJECTIONS, rows, device):
                layer.get_submodule(module).weight.data.copy_(weight)
            self.cache_scales[i] = kv_cache_scales(graph, i, device)
        self.lm_head = graph.weight("lm_head", device)
        self.head_dtype = self.lm_head.dtype

    def cache(self):
        """A KV cache that stores K and V as the package's does."""
        from transformers import DynamicCache  # noqa: PLC0415

        cache_scales = self.cache_scales

        class RoundedCache(DynamicCache):
            def update(self, key_states, value_states, layer_idx, *args, **kwargs):
                if cache_scales[layer_idx] is not None:
                    k_scale, v_scale, bits = cache_scales[layer_idx]
                    key_states = round_to_cache(key_states, k_scale, bits)
                    value_states = round_to_cache(value_states, v_scale, bits)
                return super().update(key_states, value_states, layer_idx, *args, **kwargs)

        return RoundedCache(config=self.cfg)

    @torch.no_grad()
    def logits(self, ids):
        x = torch.tensor([ids], device=self.lm_head.device)
        cache = {"use_cache": True, "cache": self.cache()} if self.cache_scales else {"use_cache": False}
        h = self.model(input_ids=x, **cache).last_hidden_state[0]
        # MatMulNBits reads and writes the head's type and sums its products in FP32.
        raw = (h.to(self.head_dtype).float() @ self.lm_head.float().t()).to(self.head_dtype).float()
        cap = float(self.cfg.final_logit_softcapping)
        return cap * torch.tanh(raw * float(self.cfg.output_multiplier) / cap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--ref-corpus", type=Path, default=Path("/data/models/Muse-Glimmer-1.5-30B-ONNX-work/kld_ref"))
    ap.add_argument("--tokens", type=int, default=5000)
    ap.add_argument("--decode", type=int, default=48)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument(
        "--checkpoint",
        action="store_true",
        help="compare with the BF16 checkpoint: the quality of the quantization instead of the parity of the runtime",
    )
    args = ap.parse_args()
    meta = json.loads((args.onnx / "build_recipe.json").read_text())
    num_layers = meta.get("max_layers") or 52
    ids = json.loads((args.ref_corpus / "corpus.json").read_text())["prose"][: args.tokens + args.decode]
    prompt, tail = ids[: args.tokens], ids[args.tokens :]
    ref = TruncatedRef(num_layers, None if args.checkpoint else args.onnx)
    ref_logits = ref.logits(ids)
    del ref
    torch.cuda.empty_cache()
    model = OrtGlimmer(args.onnx, max_tokens=len(ids) + 256, chunk=args.chunk)
    print(json.dumps({"reference": "BF16 checkpoint" if args.checkpoint else "package weights", **model.settings}))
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
