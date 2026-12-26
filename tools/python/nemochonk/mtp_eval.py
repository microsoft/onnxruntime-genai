# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Draft quality of an exported MTP head (mtp.onnx) against the PyTorch reference head.

Teacher forced over every cell c of the reasoning sequences: head(x_{c+1}, H_c) predicts x_{c+2}. H is the reference
target's final normalized state (--hidden ref, isolates the head's precision) or the exported target's own
hidden_states output (--hidden onnx, the deployed pair). Reports, over the scored response cells:
  * kld / top1: KLD(reference head || ONNX head) and argmax agreement with the reference head
    (mtp_ref_eval.py --save-dir, which also holds the reference hidden states);
  * accept1: the ONNX head's argmax equals the target's greedy x_{c+2} (the reference target with --hidden ref, the
    exported target with --hidden onnx), i.e. the depth-1 draft acceptance rate.

  python mtp_eval.py --onnx <pkg> --ref <kld_ref_dir> --mtp-ref <mtp_ref_dir> [--hidden ref|onnx] [--save out.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from ort_runner import OrtNemoChonk
from safetensors import safe_open

HIDDEN = 3072


def kld_rows(ref: torch.Tensor, test: torch.Tensor, chunk: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row KLD(softmax(ref) || softmax(test)) and argmax agreement."""
    kl, top1 = [], []
    for s in range(0, ref.shape[0], chunk):
        r, t = ref[s : s + chunk].float().cuda(), test[s : s + chunk].float().cuda()
        lp, lq = torch.log_softmax(r, -1), torch.log_softmax(t, -1)
        kl.append((lp.exp() * (lp - lq)).sum(-1).cpu())
        top1.append((r.argmax(-1) == t.argmax(-1)).cpu())
    return torch.cat(kl), torch.cat(top1)


def run_chunks(
    runner: OrtNemoChonk,
    ids: list[int],
    logits_from: int,
    chunk: int,
    hidden: torch.Tensor | None = None,
    fetch_hidden: bool = False,
):
    """Prefill `ids` in chunks; logits for rows >= logits_from and (optionally) every row's hidden_states output."""
    logits, states = [], []
    for s in range(0, len(ids), chunk):
        piece = ids[s : s + chunk]
        rows = [i for i in range(len(piece)) if s + i >= logits_from] or [len(piece) - 1]
        extra = {"hidden_states": hidden[s : s + len(piece)]} if hidden is not None else None
        fetch = None
        if fetch_hidden:
            fetch = {"hidden_states": torch.empty(len(piece), HIDDEN, dtype=torch.bfloat16, device=runner.device)}
        out = runner.forward(piece, rows, extra=extra, fetch=fetch)
        if s + rows[0] >= logits_from:
            logits.append(out.cpu())
        if fetch_hidden:
            states.append(fetch["hidden_states"])
    return torch.cat(logits), (torch.cat(states) if fetch_hidden else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--ref", type=Path, required=True, help="KLD reference dir (corpus.json, target logits)")
    ap.add_argument("--mtp-ref", type=Path, required=True, help="mtp_ref_eval.py --save-dir output")
    ap.add_argument("--names", nargs="*", default=["reasoning_mmlu", "reasoning_code", "reasoning_math"])
    ap.add_argument("--hidden", choices=["ref", "onnx"], default="ref")
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--save", type=Path, default=None)
    args = ap.parse_args()

    corpus = json.loads((args.ref / "corpus.json").read_text())
    score_from = json.loads((args.ref / "score_from.json").read_text())
    head = OrtNemoChonk(args.onnx, filename="mtp.onnx")
    target = OrtNemoChonk(args.onnx) if args.hidden == "onnx" else None
    report, all_kl, all_top1, all_acc = {}, [], [], []
    for name in args.names:
        toks = corpus[name]
        seq_len, start = len(toks), score_from[name]
        with safe_open(str(args.mtp_ref / f"{name}.safetensors"), "pt") as f:
            ref_logits = f.get_tensor("logits")  # head logits of cells start-1 .. seq_len-2
            ref_hidden = f.get_tensor("hidden")
        if target is not None:
            target.reset()
            tgt_logits, hidden = run_chunks(target, toks, start, args.chunk, fetch_hidden=True)
            greedy = tgt_logits.argmax(-1)  # greedy x_{i+1} for i = start .. T-1
            greedy_from = start
        else:
            hidden = ref_hidden.cuda()
            with safe_open(str(args.ref / f"{name}.safetensors"), "pt") as f:
                greedy = f.get_tensor("logits").argmax(-1)  # greedy x_{i+1} for i = 0 .. T-1
            greedy_from = 0
        head.reset()
        # Cell c pairs (x_{c+1}, H_c); cells 0 .. T-2 form the head's causal context, cells >= start-1 are scored.
        logits, _ = run_chunks(head, toks[1:], start - 1, args.chunk, hidden=hidden[:-1])
        assert logits.shape[0] == ref_logits.shape[0], (logits.shape, ref_logits.shape)
        kl, top1 = kld_rows(ref_logits, logits)
        # Cell c predicts x_{c+2} = greedy at position c+1; the last cell has no target token.
        cells = torch.arange(start - 1, seq_len - 2)
        acc = logits[: len(cells)].argmax(-1) == greedy[cells + 1 - greedy_from]
        report[name] = {
            "cells": int(kl.numel()),
            "kld": round(kl.mean().item(), 5),
            "top1": round(top1.float().mean().item(), 4),
            "accept1": round(acc.float().mean().item(), 4),
        }
        print(name, report[name], flush=True)
        all_kl.append(kl)
        all_top1.append(top1)
        all_acc.append(acc)
    kl, top1, acc = torch.cat(all_kl), torch.cat(all_top1), torch.cat(all_acc)
    report["all"] = {
        "cells": int(kl.numel()),
        "kld": round(kl.mean().item(), 5),
        "top1": round(top1.float().mean().item(), 4),
        "accept1": round(acc.float().mean().item(), 4),
        "hidden": args.hidden,
    }
    print("all", report["all"])
    if args.save:
        args.save.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
