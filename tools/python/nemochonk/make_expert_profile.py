# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Build an expert popularity profile (expert-profile.bin) for MoE offload from decode routing histograms.

  python make_expert_profile.py --counts counts.txt [more.txt ...] --out <pkg>/expert-profile.bin

Collect the histograms by running a decode workload (for example genai_bench.py over a set of chat, coding, math and
reasoning prompts) through an offload profile with hybrid CPU decode (session.moe.offload.cpu_execution auto) and
ORT_MOE_PACKED_EXPERT_COUNTS=<counts.txt>: MoEPacked offload then writes "layer expert count" lines with the decode
routes of every (layer, expert). ONNX Runtime loads expert-profile.bin from the package directory (or from
session.moe.offload.popularity_file) to choose the experts that start in VRAM.

Each counts file is normalized per layer and the files are averaged, so every file contributes equally. Pairs are
ranked by their share of the routes of their layer, so pairs from different layers compare by how much decode work
they serve. Layer ids are the model layer indices of the MoE layers, as the offload planner expects.

Format (STRP v1): <6I> magic 'STRP' (0x50525453), version 1, num_layers, num_experts, n_ranked, n_ranked; then
n_ranked (uint16 layer, uint16 expert) pairs, most popular first. Experts that were never routed are listed last.
"""

from __future__ import annotations

import argparse
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np

STRP_MAGIC = 0x50525453


def load_counts(path: Path) -> dict[tuple[int, int], float]:
    raw: dict[tuple[int, int], int] = {}
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) == 3:
            raw[(int(parts[0]), int(parts[1]))] = int(parts[2])
    per_layer: dict[int, int] = defaultdict(int)
    for (layer, _), count in raw.items():
        per_layer[layer] += count
    return {key: count / per_layer[key[0]] for key, count in raw.items() if per_layer[key[0]] > 0}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--counts", type=Path, nargs="+", required=True, help="ORT_MOE_PACKED_EXPERT_COUNTS files")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--num-layers", type=int, default=72, help="decoder layers (MoE layer ids are below this)")
    ap.add_argument("--num-experts", type=int, default=512)
    args = ap.parse_args()

    total: dict[tuple[int, int], float] = defaultdict(float)
    for path in args.counts:
        for key, share in load_counts(path).items():
            total[key] += share / len(args.counts)
    layers = sorted({layer for layer, _ in total})
    if not layers:
        raise SystemExit("no 'layer expert count' lines found")
    pairs = [(total.get((layer, e), 0.0), layer, e) for layer in layers for e in range(args.num_experts)]
    pairs.sort(key=lambda t: (-t[0], t[1], t[2]))
    n = len(pairs)
    entries = np.array([(layer, e) for _, layer, e in pairs], dtype=np.uint16)
    args.out.write_bytes(struct.pack("<6I", STRP_MAGIC, 1, args.num_layers, args.num_experts, n, n) + entries.tobytes())

    shares = np.array(sorted(total.values(), reverse=True))
    print(f"MoE layers={len(layers)} pairs={n} routed pairs={int((shares > 0).sum())} -> {args.out}")
    for frac in (0.25, 0.5, 0.75):
        print(f"  top {frac:.0%} of pairs cover {shares[: int(frac * n)].sum() / shares.sum():.1%} of decode routes")


if __name__ == "__main__":
    main()
