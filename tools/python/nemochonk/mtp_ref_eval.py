# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# ruff: noqa: N806
"""Offline MTP draft quality on the PyTorch reference: how many of the head's chained greedy drafts the target accepts.

For each sequence (prompt + greedy response from the KLD corpus) the target's final normalized hidden states H and greedy
predictions are computed once. Then:
  * depth 1, teacher forced over every response position c: head(x_{c+1}, H_c) vs the target's prediction of x_{c+2};
  * chained depth 3 at sampled anchors p: d1 = head(x_{p+1}, H_p), d2 = head(d1, s1), d3 = head(d2, s2) over the full
    causal head context, accepted while d_k equals the target's greedy token.
Also saves the head's teacher-forced logits (for ONNX head parity) with --save-dir.

  python mtp_ref_eval.py --ref <kld_ref_dir> [--names reasoning_code ...] [--anchor-stride 25]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from pytorch_ref import NemoChonkRef
from safetensors.torch import save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("NEMOCHONK_MODEL", "NemoChonk-Nano-95B-A7B-Preview"))
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--names", nargs="*", default=["reasoning_mmlu", "reasoning_code", "reasoning_math"])
    ap.add_argument("--anchor-stride", type=int, default=25)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--save-dir", type=Path, default=None)
    ap.add_argument(
        "--context",
        choices=["full", "suffix"],
        default="full",
        help="suffix: the head's causal context starts at the first response cell (GenAI's shadow request "
        "mirrors only the generated suffix); full: it also covers the prompt",
    )
    args = ap.parse_args()

    corpus = json.loads((args.ref / "corpus.json").read_text())
    score_from = json.loads((args.ref / "score_from.json").read_text())
    model = NemoChonkRef(args.model, device="cuda:0")
    model.load_mtp()
    head = lambda h: torch.cat([model._head_fp32(h[s : s + 512]) for s in range(0, h.shape[0], 512)])  # noqa: E731
    totals = {"positions": 0, "depth1_match": 0, "anchors": 0, "accepted": 0, "hist": [0] * (args.depth + 1)}
    report = {}
    for name in args.names:
        toks = torch.tensor(corpus[name])
        T, start = len(toks), score_from.get(name, 1)
        hidden = model.forward(toks, return_hidden=True)  # [T, D]: H_i predicts x_{i+1}
        target_next = head(hidden).argmax(-1).cpu()  # target_next[i] = greedy x_{i+1}
        # cell c pairs (x_{c+1}, H_c) and predicts x_{c+2}; c0 is the first cell inside the head's context
        c0 = 0 if args.context == "full" else max(start - 1, 0)
        states = torch.cat([torch.zeros_like(hidden[:c0]), model.mtp_block(toks[c0 + 1 :], hidden[c0:-1])])
        mtp_logits = head(states)
        mtp_next = mtp_logits.argmax(-1).cpu()
        if args.save_dir is not None:
            args.save_dir.mkdir(parents=True, exist_ok=True)
            save_file(
                {"logits": mtp_logits[start - 1 :].contiguous().cpu(), "hidden": hidden.cpu(), "states": states.cpu()},
                str(args.save_dir / f"{name}.safetensors"),
            )
        cells = torch.arange(max(start - 1, 0), T - 2)
        d1 = (mtp_next[cells] == target_next[cells + 1]).float()
        hist = [0] * (args.depth + 1)
        anchors = list(range(max(start - 1, 0), T - args.depth - 1, args.anchor_stride))
        for p in anchors:
            ids, hs = toks[c0 + 1 : p + 2].clone(), hidden[c0 : p + 1].clone()
            accepted = 0
            for k in range(args.depth):
                s = model.mtp_block(ids, hs)[-1:]
                d = int(head(s).argmax(-1))
                if d != int(target_next[p + 1 + k]):
                    break
                accepted += 1
                ids = torch.cat([ids, torch.tensor([d])])
                hs = torch.cat([hs, s])
            hist[accepted] += 1
        mean_acc = sum(i * c for i, c in enumerate(hist)) / max(len(anchors), 1)
        report[name] = {
            "tokens": T,
            "depth1_match": round(float(d1.mean()), 4),
            "anchors": len(anchors),
            "accept_hist": hist,
            "mean_accepted": round(mean_acc, 3),
            "tokens_per_step": round(1 + mean_acc, 3),
        }
        print(name, json.dumps(report[name]), flush=True)
        totals["positions"] += len(cells)
        totals["depth1_match"] += float(d1.sum())
        totals["anchors"] += len(anchors)
        totals["accepted"] += sum(i * c for i, c in enumerate(hist))
        totals["hist"] = [a + b for a, b in zip(totals["hist"], hist, strict=False)]
    summary = {
        "depth1_match": round(totals["depth1_match"] / max(totals["positions"], 1), 4),
        "mean_accepted": round(totals["accepted"] / max(totals["anchors"], 1), 3),
        "accept_hist": totals["hist"],
    }
    summary["tokens_per_step"] = round(1 + summary["mean_accepted"], 3)
    print("overall", json.dumps(summary))


if __name__ == "__main__":
    main()
