# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Calibrate symmetric per-channel INT8 or INT4 KV-cache scales for a Muse Glimmer package (BF16 KV baseline).

Runs calibration sequences through the package with the direct ORT runner and reads what PagedAttention stored in
the caches: K after the weightless Q/K RMSNorm (and RoPE on sliding-window layers), V as projected. Per channel,
the threshold is a percentile of |x|, the maximum by default, times a margin; scale = threshold / qmax (128 for INT8).
INT8 has the resolution to spare, and clipping costs more: on the NVFP4 model the KLD is 0.0549 at the 99.99th
percentile, 0.0495 at the maximum and 0.0486 with a margin of 1.35, against 0.0479 for a BF16 cache. On RoPE
layers K is replaced by its rotation-invariant pair envelope (the norm of channels d and d + 64), as GenAI's
kv_cache_calibration does, so the scales hold at positions far beyond the calibration lengths; the NoPE global
layers need no envelope.

INT4 (--qmax 7, codes -8..7) has 16x coarser steps, where clipping the rare large values costs less than rounding
everything else: --method mse picks, per channel, the clipping threshold that minimizes the squared quantization
error of the sampled values (searched from 30% to 100% of their maximum).

  python kv_calibrate.py --onnx <bf16-kv pkg> --traces <traces.jsonl> --out kv_scales_int8.json
  python kv_calibrate.py --onnx <bf16-kv pkg> --traces <traces.jsonl> --out kv_scales_int4.json \
      --qmax 7 --method mse --layers global
Output format matches GenAI kv_cache_calibration: {"scales": {"k_scales", "v_scales"}, "qmax", "layer_ids"}.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from ort_runner import OrtGlimmer


def mse_threshold(x: torch.Tensor, qmax: float, steps: int = 71) -> torch.Tensor:
    """Per-channel clipping threshold of |x| [n, channels] minimizing the symmetric qmax-level rounding error."""
    amax = x.amax(0).clamp_min(1e-6)
    best_err = torch.full_like(amax, float("inf"))
    best = amax.clone()
    for r in torch.linspace(0.3, 1.0, steps, device=x.device):
        s = amax * r / qmax
        err = ((torch.clamp(torch.round(x / s), max=qmax) * s - x) ** 2).mean(0)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best = torch.where(better, amax * r, best)
    return best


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
    ap.add_argument("--percentile", type=float, default=100.0)
    ap.add_argument("--margin", type=float, default=1.35, help="headroom of the percentile method")
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--qmax", type=float, default=128.0, help="128 for INT8, 7 for INT4 (codes -8..7)")
    ap.add_argument("--method", choices=("percentile", "mse"), default="percentile")
    ap.add_argument("--layers", choices=("all", "global"), default="all", help="global: only the NoPE layers")
    args = ap.parse_args()

    seqs = []
    for path in args.traces:
        for line in path.read_text().splitlines():
            if line.strip():
                seqs.append(json.loads(line)["ids"][: args.max_len])
    seqs = seqs[: args.max_seqs]
    runner = OrtGlimmer(args.onnx, max_tokens=max(len(s) for s in seqs) + 256, chunk=args.chunk)
    layers = sorted({int(n.split(".")[1]) for n in runner.state})
    if args.layers == "global":
        layers = [lid for lid in layers if lid not in runner.windowed]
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
            x = torch.cat(samples[(lid, kind)]).float()
            if args.method == "mse":
                thr = mse_threshold(x.to(runner.device), args.qmax).cpu().numpy()
            elif args.percentile >= 100:  # of every token, not only of the samples
                thr = amax[(lid, kind)].cpu().numpy() * args.margin
            else:
                thr = np.percentile(x.numpy(), args.percentile, axis=0) * args.margin
            thr = np.maximum(thr, 1e-6)
            out.append((thr / args.qmax).tolist())
        k_scales.append(out[0])
        v_scales.append(out[1])
        print(
            f"layer {lid:2d} {'swa' if lid in runner.windowed else 'glb'} "
            f"k amax {float(amax[(lid, 'key')].max()):7.3f} thr {max(out[0]) * args.qmax:7.3f}  "
            f"v amax {float(amax[(lid, 'value')].max()):8.3f} thr {max(out[1]) * args.qmax:8.3f}"
        )
    args.out.write_text(
        json.dumps(
            {
                "scales": {"k_scales": k_scales, "v_scales": v_scales},
                "qmax": args.qmax,
                "layer_ids": layers,
                "method": args.method,
                "percentile": args.percentile,
                "margin": args.margin,
                "num_seqs": len(seqs),
                "tokens": int(sum(len(s) for s in seqs)),
            }
        )
    )


if __name__ == "__main__":
    main()
