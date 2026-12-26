# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# ruff: noqa: N806, PLC0415
"""Compare an exported NemoChonk package with pytorch_ref on the same tokens (logits, KLD, top-1).

Example (truncated debug export of the first 6 checkpoint blocks):
  CUDA_VISIBLE_DEVICES=4 python parity.py --onnx <pkg> --max-blocks 6 --tokens 3000 --chunk 1024 --decode 8
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from ort_runner import OrtNemoChonk
from pytorch_ref import NemoChonkRef, compute_kld


def load_tokens(model_dir: Path, count: int) -> list[int]:
    from mistral_common.protocol.instruct.messages import UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    tok = MistralTokenizer.from_file(str(model_dir / "tekken.json"))
    text = (model_dir / "README.md").read_text() + "\n\n" + (model_dir / "LICENSE.md").read_text()
    req = ChatCompletionRequest(
        messages=[UserMessage(content="Summarize this document:\n\n" + text * 4)], reasoning_effort="high"
    )
    ids = tok.encode_chat_completion(req).tokens
    return ids[:count]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model", type=Path, default=Path(os.environ.get("NEMOCHONK_MODEL", "NemoChonk-Nano-95B-A7B-Preview"))
    )
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--max-blocks", type=int, default=None)
    ap.add_argument("--tokens", type=int, default=3000)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--decode", type=int, default=8, help="last N tokens are fed one at a time")
    ap.add_argument("--no-fp8-kv", action="store_true")
    ap.add_argument("--session-config", type=str, default="{}")
    ap.add_argument("--save", type=Path, default=None)
    args = ap.parse_args()

    ids = load_tokens(args.model, args.tokens)
    T = len(ids)
    print(f"{T} tokens")
    t0 = time.time()
    ort_model = OrtNemoChonk(args.onnx, max_tokens=T + 256, session_config=json.loads(args.session_config))
    print(f"ORT session {time.time() - t0:.1f}s")
    head = ids[: T - args.decode]
    t0 = time.time()
    ort_logits = [ort_model.prefill(head, chunk=args.chunk)]
    torch.cuda.synchronize()
    print(f"ORT prefill {len(head)} tokens {time.time() - t0:.2f}s")
    for tok in ids[T - args.decode :]:
        ort_logits.append(ort_model.forward([tok]))
    ort_logits = torch.cat(ort_logits)

    ref = NemoChonkRef(args.model, device="cuda:0", max_blocks=args.max_blocks, fp8_kv=not args.no_fp8_kv)
    t0 = time.time()
    ref_logits = ref.forward(torch.tensor(ids))
    print(f"reference forward {time.time() - t0:.1f}s")
    diff = (ort_logits - ref_logits).abs()
    report = {"all": compute_kld(ref_logits, ort_logits)}
    for name, sl in (
        ("<=2048", slice(0, min(T, 2048))),
        (">2048", slice(2048, T)),
        ("decode", slice(T - args.decode, T)),
    ):
        if sl.stop > sl.start:
            report[name] = compute_kld(ref_logits[sl], ort_logits[sl])
    report["max_abs_logit_diff"] = float(diff.max())
    report["mean_abs_logit_diff"] = float(diff.mean())
    print(json.dumps(report, indent=2))
    if args.save:
        args.save.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
