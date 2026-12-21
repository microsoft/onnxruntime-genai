# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Generate assistant-turn sequences for KLD: chat prompts plus greedy reasoning responses from an ONNX package
(GenAI Engine). The prompt+response token lists are appended to a KLD reference directory's corpus.json with
"score_from" set to the first response position, so KLD can be reported over assistant tokens only.

  python make_reasoning_corpus.py --model <bf16 pkg> --ref <kld_ref_dir> --max-new 1400
Then run `kld.py make-ref --out <kld_ref_dir> --only reasoning_` (a name prefix) to add their reference logits.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from genai_smoke import GenAIEngine, decode, encode_chat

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--max-new", type=int, default=1400)
    ap.add_argument("--effort", default="high")
    args = ap.parse_args()
    corpus_path = args.ref / "corpus.json"
    corpus = json.loads(corpus_path.read_text())
    meta_path = args.ref / "score_from.json"
    score_from = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    eng = GenAIEngine(args.model, {"engine": {"dynamic_batching": {"max_batch_size": 1}}})
    for name, prompt in PROMPTS.items():
        ids = encode_chat(prompt, args.effort)
        out, stats = eng.generate(ids, args.max_new)
        corpus[name] = ids + out
        score_from[name] = len(ids)
        print(name, len(ids), "+", len(out), json.dumps({k: round(v, 2) for k, v in stats.items()}))
        print(repr(decode(out)[:600]), flush=True)
    corpus_path.write_text(json.dumps(corpus))
    meta_path.write_text(json.dumps(score_from, indent=2))


if __name__ == "__main__":
    main()
