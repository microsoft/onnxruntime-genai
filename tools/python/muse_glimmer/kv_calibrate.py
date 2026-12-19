# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Calibrate symmetric per-channel INT8 KV-cache scales for a Muse Glimmer package (BF16 KV baseline).

Runs calibration sequences through the package with the direct ORT runner and reads what PagedAttention stored in
the caches: K after the weightless Q/K RMSNorm (and RoPE on sliding-window layers), V as projected. Per channel,
the threshold is a high percentile of |x| (99.99 by default); scale = threshold / 128. On RoPE layers K is replaced
by its rotation-invariant pair envelope (the norm of channels d and d + 64), as GenAI's kv_cache_calibration does,
so the scales hold at positions far beyond the calibration lengths; the NoPE global layers need no envelope.

  python kv_calibrate.py --onnx <bf16-kv pkg> --traces <traces.jsonl> --out kv_scales_int8.json
Output format matches GenAI kv_cache_calibration: {"scales": {"k_scales", "v_scales"}, "qmax", "layer_ids"}.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from ort_runner import OrtGlimmer

QMAX = 128.0


def envelope(k: torch.Tensor) -> torch.Tensor:
    """[n, heads, 128] -> per-pair norm broadcast to both channels of each (d, d + 64) RoPE pair."""
    half = k.shape[-1] // 2
    norm = torch.sqrt(k[..., :half] ** 2 + k[..., half:] ** 2)
    return torch.cat([norm, norm], dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--traces", type=Path, nargs="+", required=True, help="JSONL files with an 'ids' list per line")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-seqs", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--percentile", type=float, default=99.99)
    ap.add_argument("--chunk", type=int, default=2048)
    args = ap.parse_args()

    seqs = []
    for path in args.traces:
        for line in path.read_text().splitlines():
            if line.strip():
                seqs.append(json.loads(line)["ids"][: args.max_len])
    seqs = seqs[: args.max_seqs]
    runner = OrtGlimmer(args.onnx, max_tokens=max(len(s) for s in seqs) + 256, chunk=args.chunk)
    layers = sorted({int(n.split(".")[1]) for n in runner.state})
    samples = {(lid, kind): [] for lid in layers for kind in ("key", "value")}
    amax = {(lid, kind): None for lid in layers for kind in ("key", "value")}
    bs = runner.block_size
    for si, ids in enumerate(seqs):
        runner.reset()
        for s in range(0, len(ids), args.chunk):
            piece = ids[s : s + args.chunk]
            runner.forward(piece, [len(piece) - 1])
            pos = torch.arange(s, s + len(piece), device=runner.device)
            for lid in layers:
                windowed = lid in runner.windowed
                blocks = (pos // bs) % runner.ring_blocks if windowed else pos // bs
                for kind in ("key", "value"):
                    cache = runner.state[f"past_key_values.{lid}.{kind}"]
                    x = cache[blocks, pos % bs].float()  # [n, heads, 128]
                    if kind == "key" and windowed:
                        x = envelope(x)
                    x = x.abs().reshape(len(piece), -1)
                    m = x.amax(0)
                    key = (lid, kind)
                    amax[key] = m if amax[key] is None else torch.maximum(amax[key], m)
                    keep = x[torch.randperm(x.shape[0], device=x.device)[:512]]
                    samples[key].append(keep.half().cpu())
        print(f"[{si + 1}/{len(seqs)}] {len(ids)} tokens", flush=True)
    k_scales, v_scales = [], []
    for lid in layers:
        out = []
        for kind in ("key", "value"):
            x = torch.cat(samples[(lid, kind)]).float().numpy()
            thr = np.percentile(x, args.percentile, axis=0)
            thr = np.maximum(thr, 1e-6)
            out.append((thr / QMAX).tolist())
        k_scales.append(out[0])
        v_scales.append(out[1])
        print(
            f"layer {lid:2d} {'swa' if lid in runner.windowed else 'glb'} "
            f"k amax {float(amax[(lid, 'key')].max()):7.3f} thr {max(out[0]) * QMAX:7.3f}  "
            f"v amax {float(amax[(lid, 'value')].max()):8.3f} thr {max(out[1]) * QMAX:8.3f}"
        )
    args.out.write_text(
        json.dumps(
            {
                "scales": {"k_scales": k_scales, "v_scales": v_scales},
                "qmax": QMAX,
                "layer_ids": layers,
                "percentile": args.percentile,
                "num_seqs": len(seqs),
                "tokens": int(sum(len(s) for s in seqs)),
            }
        )
    )


if __name__ == "__main__":
    main()
