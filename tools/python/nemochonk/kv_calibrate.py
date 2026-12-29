# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Per-channel INT8 KV-cache scales for an exported NemoChonk package (SparsePagedAttention PER_CHANNEL).

Runs a BF16-KV package with ort_runner over calibration sequences (prompts with model-written replies), reads the K/V
rows every attention layer wrote to its paged cache (the values an int8 cache quantizes: post projection and, with
fp8_kv, after the FP8 block round trip) and computes per-channel symmetric thresholds with the methods of GenAI's
kv_cache_calibration.py: `percentile` (default 99.99) or `mse`, scale = threshold / 128 (the int8 cache clamps to
[-128, 127]). The attention is NoPE, so no rotary envelope is needed. The output JSON matches kv_cache_calibration.py:

  {"scales": {"k_scales": [[256] per layer], "v_scales": [...]}, "qmax": 128, "layer_ids": [...]}

  python kv_calibrate.py --onnx <bf16-kv package> --traces <cptc_work>/nariq/traces [...] --out kv_scales.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src" / "python" / "py" / "models"))

from ort_runner import OrtNemoChonk  # noqa: E402
from quantization.kv_cache_calibration import _get_quant_type_max, _mse_threshold, _subsample  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True, help="Package with a BF16 KV cache")
    ap.add_argument("--traces", type=Path, nargs="+", required=True, help="cptc_nemochonk.py trace directories")
    ap.add_argument("--sequences", type=int, default=48)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--method", choices=["percentile", "mse", "minmax"], default="percentile")
    ap.add_argument("--percentile", type=float, default=99.99)
    ap.add_argument("--rows-per-seq", type=int, default=2048, help="Sampled cache rows per sequence and layer")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    traces = [p for d in args.traces for p in sorted(d.glob("*.json"))]
    random.Random(0).shuffle(traces)
    seqs = []
    for p in traces[: args.sequences]:
        t = json.loads(p.read_text())
        seqs.append((t["prompt"] + t["gen"])[: args.max_tokens])
    runner = OrtNemoChonk(args.onnx, max_tokens=args.max_tokens)
    layers = runner.attn_layers
    qmax = _get_quant_type_max("int8")
    amax = {kind: np.zeros((len(layers), 256), np.float32) for kind in ("key", "value")}
    samples = {kind: [[] for _ in layers] for kind in ("key", "value")}
    for n, toks in enumerate(seqs):
        runner.reset()
        runner.prefill(toks, chunk=4096, logits_from=len(toks) - 1)
        for i, layer in enumerate(layers):
            for kind in ("key", "value"):
                # block_table is the identity, so the request's rows are the first len(toks) cache slots.
                rows = runner.state[f"past_key_values.{layer}.{kind}"].reshape(-1, 256)[: len(toks)].float()
                if not torch.isfinite(rows).all():
                    raise ValueError(f"non-finite {kind} cache rows in layer {layer}")
                x = rows.cpu().numpy()
                amax[kind][i] = np.maximum(amax[kind][i], np.abs(x).max(0))
                samples[kind][i].append(_subsample(x, args.rows_per_seq))
        print(
            f"[{n + 1}/{len(seqs)}] {len(toks)} tokens; k amax L{layers[0]} {amax['key'][0].max():.3f} "
            f"v amax {amax['value'][0].max():.3f}",
            flush=True,
        )
    scales = {}
    for kind in ("key", "value"):
        thr = amax[kind].copy()
        for i in range(len(layers)):
            s = np.concatenate(samples[kind][i])
            if args.method == "percentile":
                thr[i] = np.percentile(np.abs(s), args.percentile, axis=0)
            elif args.method == "mse":
                thr[i] = _mse_threshold(s, amax[kind][i], qmax, -qmax, qmax - 1)
        clipped = float(np.mean(amax[kind] > thr * 1.0001))
        scales[kind] = np.maximum(thr, 1e-6) / qmax
        print(
            f"{kind}: scale range [{scales[kind].min():.3e}, {scales[kind].max():.3e}], clipped channels "
            f"{clipped:.3f}, amax/threshold max {float((amax[kind] / np.maximum(thr, 1e-6)).max()):.2f}"
        )
    args.out.write_text(
        json.dumps(
            {
                "scales": {"k_scales": scales["key"].tolist(), "v_scales": scales["value"].tolist()},
                "qmax": qmax,
                "layer_ids": layers,
                "method": args.method,
                "percentile": args.percentile,
                "sequences": len(seqs),
            }
        )
    )


if __name__ == "__main__":
    main()
