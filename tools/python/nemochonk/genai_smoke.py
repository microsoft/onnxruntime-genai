# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Greedy generation through the GenAI Engine; optionally cross-check the tokens with the direct ORT runner.

  python genai_smoke.py --model <pkg> --prompt "..." --max-new 64 [--compare-ort]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

GENAI_WHEEL = "/home/tlwu/git/genai_nemochonk/build/cuda13.5/Release/wheel"
PLUGIN = os.environ.get(
    "NEMOCHONK_EP_LIB", "/home/tlwu/git/ort_nemochonk/build/cuda13.5/Release/libonnxruntime_providers_cuda.so")
TEKKEN = Path("/data/models/NemoChonk-Nano-95B-A7B-Preview/tekken.json")


def encode_chat(prompt: str, effort: str) -> list[int]:
    from mistral_common.protocol.instruct.messages import UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    mt = MistralTokenizer.from_file(str(TEKKEN))
    return mt.encode_chat_completion(ChatCompletionRequest(messages=[UserMessage(content=prompt)],
                                                           reasoning_effort=effort)).tokens


def decode(ids: list[int]) -> str:
    from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    mt = MistralTokenizer.from_file(str(TEKKEN))
    return mt.instruct_tokenizer.tokenizer.decode(ids, special_token_policy=SpecialTokenPolicy.KEEP)


class GenAIEngine:
    def __init__(self, model_dir, overlay: dict | None = None):
        sys.path.insert(0, GENAI_WHEEL)
        import onnxruntime  # noqa: F401  (load this build's ORT before GenAI)
        import onnxruntime_genai as og

        self.og = og
        try:
            og.register_execution_provider_library("CUDAExecutionProvider", PLUGIN)
        except Exception as exc:  # noqa: BLE001
            if "already" not in str(exc).lower():
                raise
        t0 = time.time()
        cfg = og.Config(str(model_dir))
        if overlay:
            cfg.overlay(json.dumps(overlay))
        self.model = og.Model(cfg)
        # og.Tokenizer cannot compile tekken's digit-grouping lookahead regex yet; callers tokenize with
        # mistral_common and pass token ids.
        self.engine = og.Engine(self.model)
        self.load_s = time.time() - t0

    def generate(self, prompt_ids: list[int], max_new: int, do_sample=False, temperature=1.0, top_p=1.0,
                 seed=None) -> tuple[list[int], dict]:
        og = self.og
        req = self.engine.create_request()
        turn = og.TurnOptions(req)
        turn.set_do_sample(do_sample)
        if do_sample:
            turn.set_temperature(temperature)
            turn.set_top_p(top_p)
        turn.set_max_generated_tokens(max_new)
        buf = self.engine.create_event_buffer(16)
        out, t_first = [], None
        t0 = time.time()
        req.begin_turn(np.asarray(prompt_ids, dtype=np.int32), turn)
        while self.engine.has_pending_requests():
            for ev in self.engine.run(buf):
                if ev.flags & og.EngineEventFlags.TOKEN:
                    if t_first is None:
                        t_first = time.time()
                    out.append(int(ev.token))
        t1 = time.time()
        req.close()
        stats = {"ttft_s": (t_first or t1) - t0, "total_s": t1 - t0, "new_tokens": len(out),
                 "decode_tps": (len(out) - 1) / max(t1 - (t_first or t1), 1e-9) if len(out) > 1 else 0.0}
        return out, stats


def ort_greedy(model_dir, prompt_ids, max_new) -> list[int]:
    from ort_runner import OrtNemoChonk

    m = OrtNemoChonk(model_dir, max_tokens=len(prompt_ids) + max_new + 8)
    logits = m.prefill(prompt_ids, chunk=4096, logits_from=len(prompt_ids) - 1)
    out = []
    for _ in range(max_new):
        nxt = int(logits[-1].argmax())
        out.append(nxt)
        if nxt == 2:
            break
        logits = m.forward([nxt])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--prompt", default="What is the capital of France? Answer in one word.")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--compare-ort", action="store_true")
    ap.add_argument("--overlay", default="")
    args = ap.parse_args()
    ids = encode_chat(args.prompt, args.effort)
    eng = GenAIEngine(args.model, json.loads(args.overlay) if args.overlay else None)
    print(f"GenAI load {eng.load_s:.1f}s; prompt {len(ids)} tokens")
    toks, stats = eng.generate(ids, args.max_new)
    print("GenAI:", json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in stats.items()}))
    print(repr(decode(toks)))
    if args.compare_ort:
        del eng
        ref = ort_greedy(args.model, ids, args.max_new)
        n = min(len(ref), len(toks))
        same = next((i for i in range(n) if ref[i] != toks[i]), n)
        print(f"ORT runner greedy matches GenAI for the first {same} of {n} tokens")
        print(repr(decode(ref)))


if __name__ == "__main__":
    os.environ.setdefault("ORT_DISABLE_COLORED_LOGS", "1")
    main()
