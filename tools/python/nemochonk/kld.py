# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# ruff: noqa: PLC0415
"""KLD of an exported NemoChonk package against the PyTorch BF16 reference.

  make-ref:  tokenize the evaluation corpus and save reference logits (one safetensors file per sequence)
  eval:      run an ONNX package over the same sequences and report KLD / top-1 agreement

The corpus has three 4096-token sequences (positions beyond 2048 exercise the sparse-attention indexer):
wikitext-2 test prose, a chat-formatted long-document request, and Python source.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from pytorch_ref import compute_kld
from safetensors.torch import load_file, save_file

MODEL = Path(os.environ.get("NEMOCHONK_MODEL", "NemoChonk-Nano-95B-A7B-Preview"))


def build_corpus(seq_len: int) -> dict[str, list[int]]:
    from datasets import load_dataset
    from mistral_common.protocol.instruct.messages import UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    mt = MistralTokenizer.from_file(str(MODEL / "tekken.json"))
    tok = mt.instruct_tokenizer.tokenizer
    wiki = "".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    prose = [1, *tok.encode(wiki[:200000], bos=False, eos=False)[: seq_len - 1]]
    article = wiki[200000:260000]
    req = ChatCompletionRequest(
        messages=[
            UserMessage(
                content="Read the following article and then write a detailed outline of its main topics.\n\n" + article
            )
        ],
        reasoning_effort="high",
    )
    chat = mt.encode_chat_completion(req).tokens[:seq_len]
    code_dir = Path(__file__).resolve().parents[3] / "src/python/py/models/builders"
    code_files = sorted(code_dir.glob("*.py"))
    code_text = "\n\n".join(p.read_text() for p in code_files[:6])
    code = [1, *tok.encode(code_text, bos=False, eos=False)[: seq_len - 1]]
    return {"prose": prose, "chat": chat, "code": code}


def make_ref(args):
    from pytorch_ref import NemoChonkRef

    args.out.mkdir(parents=True, exist_ok=True)
    corpus_path = args.out / "corpus.json"
    if corpus_path.exists():
        corpus = json.loads(corpus_path.read_text())
    else:
        corpus = build_corpus(args.seq_len)
        corpus_path.write_text(json.dumps(corpus))
    ref = NemoChonkRef(MODEL, device="cuda:0", mxfp8=args.mxfp8)
    for name, ids in corpus.items():
        if args.only and not any(name.startswith(prefix) for prefix in args.only):
            continue
        t0 = time.time()
        logits = ref.forward(torch.tensor(ids))
        save_file({"logits": logits.cpu()}, str(args.out / f"{name}.safetensors"))
        print(f"{name}: {len(ids)} tokens, {time.time() - t0:.1f}s", flush=True)


def evaluate(args):
    from ort_runner import OrtNemoChonk

    corpus = json.loads((args.ref / "corpus.json").read_text())
    score_path = args.ref / "score_from.json"
    score_from = json.loads(score_path.read_text()) if score_path.exists() else {}
    if args.only:
        corpus = {k: v for k, v in corpus.items() if any(k.startswith(p) for p in args.only)}
    model = OrtNemoChonk(
        args.onnx, max_tokens=max(len(v) for v in corpus.values()) + 16, session_config=json.loads(args.session_config)
    )
    report, all_ref, all_q = {}, [], []
    for name, ids in corpus.items():
        model.reset()
        t0 = time.time()
        logits = model.prefill(ids, chunk=args.chunk)
        dt = time.time() - t0
        ref = load_file(str(args.ref / f"{name}.safetensors"))["logits"].to(logits.device)
        start = score_from.get(name, 0)
        if start:
            ref, logits = ref[start - 1 :], logits[start - 1 :]
        report[name] = compute_kld(ref, logits)
        report[name]["prefill_s"] = round(dt, 2)
        split = max(0, min(2048, len(ids)) - (start - 1 if start else 0))
        if split:
            report[f"{name}<=2048"] = compute_kld(ref[:split], logits[:split])
        if ref.shape[0] > split:
            report[f"{name}>2048"] = compute_kld(ref[split:], logits[split:])
        if name != "chat":  # user-turn article text: hypersensitive, reported but not in the overall score
            all_ref.append(ref.cpu())
            all_q.append(logits.cpu())
        print(name, json.dumps(report[name]), flush=True)
        del ref, logits
    kl = [compute_kld(r.cuda(), q.cuda()) for r, q in zip(all_ref, all_q, strict=True)]
    n = sum(k["num_tokens"] for k in kl)
    if n:  # --only chat selects no sequence for the overall score
        report["overall"] = {
            "mean_kld": sum(k["mean_kld"] * k["num_tokens"] for k in kl) / n,
            "top1_match": sum(k["top1_match"] * k["num_tokens"] for k in kl) / n,
            "max_kld": max(k["max_kld"] for k in kl),
            "num_tokens": n,
        }
        print(json.dumps(report["overall"], indent=2))
    if args.save:
        args.save.write_text(json.dumps(report, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("make-ref")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--seq-len", type=int, default=4096)
    a.add_argument("--mxfp8", action="store_true")
    a.add_argument("--only", nargs="*", default=[])
    b = sub.add_parser("eval")
    b.add_argument("--onnx", type=Path, required=True)
    b.add_argument("--ref", type=Path, required=True)
    b.add_argument("--chunk", type=int, default=2048)
    b.add_argument("--session-config", type=str, default="{}")
    b.add_argument("--save", type=Path, default=None)
    b.add_argument("--only", nargs="*", default=[])
    args = ap.parse_args()
    make_ref(args) if args.cmd == "make-ref" else evaluate(args)


if __name__ == "__main__":
    main()
