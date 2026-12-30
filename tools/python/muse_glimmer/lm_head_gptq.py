# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""GPTQ INT4 codes for the Muse Glimmer 1.5 LM head (recipe lm_head 4 with lm_head_codes).

The Hessian is that of the head's FP16 input (the BF16 final-norm hidden state of the reference model) over gptq.py's
calibration mix, which does not overlap the KLD corpus. The head reads FP16 activations, so the BF16 GPTQ scales are
stored as FP16 (exactly; the script fails otherwise). With --eval, prints the head-only KLD against the BF16 head on
the KLD corpus for RTN and GPTQ INT4 (H200: RTN 0.00123, GPTQ 0.00076; INT8 RTN 0.000005).

  python lm_head_gptq.py --out lm_head_gptq.safetensors [--seqs 64 --seq-len 2048 --traces <jsonl>] [--eval]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from gptq import calibration_ids, dequant_packed, gptq_int4
from kld import scored_rows
from pytorch_ref import MODEL, GlimmerRef
from quant_utils import dequantize_blockwise, quantize_blockwise
from safetensors.torch import save_file

KLD_REF = Path("/data/models/Muse-Glimmer-1.5-30B-ONNX-work/kld_ref")


@torch.no_grad()
def head_kld(ref: GlimmerRef, hidden: torch.Tensor, weights: dict[str, torch.Tensor]) -> dict:
    tot = {name: [0.0, 0.0, 0] for name in weights}
    for r0 in range(0, hidden.shape[0], 1024):
        h = hidden[r0 : r0 + 1024]
        lp = F.log_softmax(ref.head(h), -1)
        for name, w in weights.items():
            lq = F.log_softmax(ref.head(h, w), -1)
            kl = (lp.exp() * (lp - lq)).sum(-1)
            t = tot[name]
            tot[name] = [t[0] + kl.sum().item(), t[1] + (lp.argmax(-1) == lq.argmax(-1)).sum().item(), t[2] + len(kl)]
    return {name: {"head_kld": t[0] / t[2], "top1": t[1] / t[2]} for name, t in tot.items()}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seqs", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--traces", type=Path, default=None)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--eval", action="store_true")
    args = ap.parse_args()
    from transformers import AutoTokenizer  # noqa: PLC0415 (load after the model package imports)

    ref = GlimmerRef()
    tok = AutoTokenizer.from_pretrained(str(MODEL))
    w = ref.lm_head.detach()
    t0 = time.time()
    acc = torch.zeros(w.shape[1], w.shape[1], dtype=torch.float64, device=ref.device)
    n = 0
    for row in calibration_ids(tok, args.seqs, args.seq_len, args.traces):
        h = ref.hidden(row.tolist()).to(torch.float16).float()
        acc += (h.t() @ h).double()
        n += h.shape[0]
    packed, scales = gptq_int4(w.float(), (acc / n).float(), args.damp)
    scales16 = scales.to(torch.float16)
    if not torch.equal(scales16.float(), scales.float()):
        raise ValueError("GPTQ head scales are not exactly representable in FP16")
    save_file({"qweight": packed.cpu().contiguous(), "scales": scales16.cpu().contiguous()}, str(args.out))
    print(f"GPTQ head from {n} tokens in {time.time() - t0:.0f}s -> {args.out}", flush=True)

    if args.eval:
        corpus = json.loads((KLD_REF / "corpus.json").read_text())
        score_from = json.loads((KLD_REF / "score_from.json").read_text())
        hidden = torch.cat(
            [ref.hidden(ids)[scored_rows(corpus, score_from, name) :] for name, ids in corpus.items()]
        ).to(torch.float16)
        p4, s4 = quantize_blockwise(w, 4, 32, torch.float16)
        weights = {
            "int4_rtn": dequantize_blockwise(p4, s4, 4).to(ref.device, torch.float16),
            "int4_gptq": dequant_packed(packed, scales).to(ref.device, torch.float16),
        }
        print(json.dumps(head_kld(ref, hidden.float(), weights)))


if __name__ == "__main__":
    main()
