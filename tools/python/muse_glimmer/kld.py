# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""KLD of an exported Muse Glimmer package against the PyTorch BF16 reference.

  trace:      greedy model-written reply (HF reference) to one reasoning prompt, saved as a JSON trace
  make-ref:   assemble corpus.json (prose, code, reasoning traces) and save FP32 reference logits per sequence
  eval:       run an ONNX package over the corpus (ORT, chunked prefill) and report KLD / top-1 agreement, together with
              the runtime profile, the FP8 prefill option and the chunk of the run

Sequences: 8192-token wikitext-2 prose and Python source (positions beyond 2048 exercise the sliding window and the
global NoPE layers) plus model-written reasoning replies, scored over the reply tokens only ("score_from").

For long prompts, `make-ref --seq-len 65536 --score-last 4096 --only prose code` writes a reference of the last rows, and
`eval --decode-rows 1024` feeds the last tokens of every sequence in decode-sized steps after the prompt. Those rows read
the KV cache that the prompt's kernels wrote, as generated tokens do.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from genai_tools import add_prompt_arguments, check_fp8_rows, switch
from ort_runner import OrtGlimmer
from pytorch_ref import MODEL, GlimmerRef, chat_ids, compute_kld
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer

PROMPTS = {
    "reasoning_mmlu": (
        "Answer the following multiple choice question. Think step by step, then give the final answer as a letter.\n\n"
        "A uniform rod of mass M and length L is pivoted at one end and released from rest in the horizontal "
        "position. What is the angular speed of the rod when it reaches the vertical position?\n"
        "A. sqrt(g/L)\nB. sqrt(2g/L)\nC. sqrt(3g/L)\nD. sqrt(6g/L)\nE. 2 sqrt(g/L)\nF. sqrt(g/(2L))"
    ),
    "reasoning_code": (
        "Write a Python function `longest_balanced(s: str) -> int` that returns the length of the longest "
        "contiguous substring of s containing equal numbers of 'a' and 'b' characters (other characters may appear "
        "and are ignored for balance but still count toward length). Explain the algorithm and its complexity."
    ),
    "reasoning_math": (
        "Let a_1 = 1 and a_{n+1} = a_n + 1/a_n for n >= 1. Prove that 14 < a_100 < 18, and explain the key "
        "inequality you use."
    ),
}
# Rows of a decode step: the widest that runs on the INT4 tensor-core GEMV, as a speculative round of the Engine does.
DECODE_STEP = 16
# Sequences scored in the overall number (all of them; kept explicit for later additions).
OVERALL = ("prose", "code", "reasoning_mmlu", "reasoning_code", "reasoning_math")


def tokenizer():
    return AutoTokenizer.from_pretrained(str(MODEL))


def trace(args):
    tok = tokenizer()
    ids = chat_ids(tok, PROMPTS[args.name], args.effort)
    ref = GlimmerRef(MODEL, device="cuda:0")
    t0 = time.time()
    out = ref.generate(ids, args.max_new)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"trace_{args.name}.json").write_text(json.dumps({"prompt": ids, "reply": out}))
    print(args.name, len(ids), "+", len(out), f"{time.time() - t0:.0f}s")
    print(repr(tok.decode(out)[-800:]))


def build_corpus(out: Path, seq_len: int, names) -> tuple[dict, dict]:
    from datasets import load_dataset  # noqa: PLC0415 (optional dependency)

    tok = tokenizer()
    wiki = "".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    # The model builders of this repository (tools/python/muse_glimmer -> repository root).
    code_files = sorted((Path(__file__).resolve().parents[3] / "src/python/py/models/builders").glob("*.py"))
    code = "\n\n".join(p.read_text() for p in code_files[: max(6, seq_len // 4096)])
    corpus, score_from = {}, {}
    for name, text in (("prose", wiki[: max(200000, 8 * seq_len)]), ("code", code)):
        corpus[name] = tok(text, add_special_tokens=True)["input_ids"][:seq_len]
        if len(corpus[name]) < seq_len:
            raise RuntimeError(f"the {name} corpus ({len(corpus[name])} tokens) is shorter than {seq_len}")
    for name in PROMPTS:
        if name not in names:
            continue
        t = json.loads((out / f"trace_{name}.json").read_text())
        corpus[name] = t["prompt"] + t["reply"]
        score_from[name] = len(t["prompt"])
    return {name: ids for name, ids in corpus.items() if name in names}, score_from


def make_ref(args):
    args.out.mkdir(parents=True, exist_ok=True)
    corpus_path = args.out / "corpus.json"
    if corpus_path.exists():
        corpus = json.loads(corpus_path.read_text())
        score_from = json.loads((args.out / "score_from.json").read_text())
    else:
        corpus, score_from = build_corpus(args.out, args.seq_len, args.only or OVERALL)
        if args.score_last:
            score_from |= {
                name: len(corpus[name]) - args.score_last + 1 for name in ("prose", "code") if name in corpus
            }
        corpus_path.write_text(json.dumps(corpus))
        (args.out / "score_from.json").write_text(json.dumps(score_from, indent=1))
    ref = GlimmerRef(MODEL, device="cuda:0")
    for name, ids in corpus.items():
        if args.only and name not in args.only:
            continue
        t0 = time.time()
        # The rows before the scored ones are not saved: 65536 rows of FP32 logits are 49 GiB.
        first = scored_rows(corpus, score_from, name)
        logits = ref.logits(ids, rows=slice(first, None))
        path = args.out / f"{name}.safetensors"
        save_file({"logits": logits.cpu()}, str(path), metadata={"first_row": str(first)})
        print(f"{name}: {len(ids)} tokens, rows from {first}, {time.time() - t0:.1f}s", flush=True)
        del logits


def load_ref(ref_dir: Path, name: str, start: int = 0) -> torch.Tensor:
    """Reference logits of the rows from `start` on."""
    with safe_open(str(ref_dir / f"{name}.safetensors"), framework="pt", device="cpu") as f:
        first = int((f.metadata() or {}).get("first_row", 0))
        if start < first:
            raise ValueError(f"the reference of {name} starts at row {first}, not at {start}")
        return f.get_slice("logits")[start - first :]


def scored_rows(corpus: dict, score_from: dict, name: str) -> int:
    """First logit row that is scored: the row predicting the first reply token (0 for plain text)."""
    s = score_from.get(name, 0)
    return s - 1 if s else 0


def summarize(report: dict, names) -> dict:
    kl = [report[n] for n in names if n in report]
    n = sum(k["num_tokens"] for k in kl)
    return {
        "mean_kld": sum(k["mean_kld"] * k["num_tokens"] for k in kl) / n,
        "top1_match": sum(k["top1_match"] * k["num_tokens"] for k in kl) / n,
        "max_kld": max(k["max_kld"] for k in kl),
        "num_tokens": n,
    }


def evaluate(args):
    corpus = json.loads((args.ref / "corpus.json").read_text())
    score_from = json.loads((args.ref / "score_from.json").read_text())
    if args.only:
        corpus = {k: v for k, v in corpus.items() if k in args.only}
    model = OrtGlimmer(
        args.onnx,
        max_tokens=max(len(v) for v in corpus.values()) + 16,
        chunk=args.chunk,
        session_config=json.loads(args.session_config),
        profile=args.profile,
        fp8_prefill=switch(args.fp8_prefill),
    )
    print(json.dumps(model.settings), flush=True)
    if args.fp8_prefill == "on":
        check_fp8_rows(model.settings, max(len(ids) for ids in corpus.values()))
    report = {"settings": model.settings}
    for name, ids in corpus.items():
        model.reset()
        start = scored_rows(corpus, score_from, name)
        decoded = args.decode_rows
        if not 0 <= decoded <= len(ids) - 1 - start:
            raise ValueError(f"{name}: --decode-rows must be in [0, {len(ids) - 1 - start}], the scored rows")
        prompt = len(ids) - decoded
        t0 = time.time()
        logits = model.prefill(ids[:prompt], chunk=args.chunk, logits_from=start)
        dt = time.time() - t0
        ref = load_ref(args.ref, name, start).to(logits.device)
        if decoded:
            steps = [model.forward(ids[s : s + DECODE_STEP]) for s in range(prompt, len(ids), DECODE_STEP)]
            rows = prompt - start
            report[f"{name}:prompt"] = compute_kld(ref[:rows], logits)
            report[f"{name}:decode"] = compute_kld(ref[rows:], torch.cat(steps))
            logits = torch.cat([logits, *steps])
        report[name] = compute_kld(ref, logits)
        report[name]["prefill_s"] = round(dt, 2)
        if name in ("prose", "code") and start == 0:
            report[f"{name}<=2048"] = compute_kld(ref[:2048], logits[:2048])
            if ref.shape[0] > 2048:  # a reference made with --seq-len 2048 or less has no rows past the window
                report[f"{name}>2048"] = compute_kld(ref[2048:], logits[2048:])
        for key in (name, f"{name}:prompt", f"{name}:decode"):
            if key in report:
                print(key, json.dumps(report[key]), flush=True)
        del ref, logits
    report["overall"] = summarize(report, OVERALL)
    if args.decode_rows:
        for part in ("prompt", "decode"):
            report[f"overall:{part}"] = summarize(report, [f"{name}:{part}" for name in OVERALL])
    print(json.dumps({key: value for key, value in report.items() if key.startswith("overall")}, indent=2))
    if args.save:
        args.save.write_text(json.dumps(report, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("trace")
    t.add_argument("--name", required=True, choices=list(PROMPTS))
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--max-new", type=int, default=2500)
    t.add_argument("--effort", default="high")
    a = sub.add_parser("make-ref")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--seq-len", type=int, default=8192)
    a.add_argument(
        "--score-last", type=int, default=0, help="score and save only the last rows of prose and code (default: all)"
    )
    a.add_argument("--only", nargs="*", default=[])
    b = sub.add_parser("eval")
    b.add_argument("--onnx", type=Path, required=True)
    b.add_argument("--ref", type=Path, required=True)
    b.add_argument("--chunk", type=int, default=2048)
    b.add_argument(
        "--decode-rows",
        type=int,
        default=0,
        help=f"feed the last rows of every sequence in steps of {DECODE_STEP} and report them apart from the prompt's",
    )
    b.add_argument("--session-config", type=str, default="{}")
    add_prompt_arguments(b)
    b.add_argument("--save", type=Path, default=None)
    b.add_argument("--only", nargs="*", default=[])
    args = ap.parse_args()
    {"trace": trace, "make-ref": make_ref, "eval": evaluate}[args.cmd](args)


if __name__ == "__main__":
    main()
