# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Single-request GenAI Engine latency benchmark with token capture for eager/graph parity checks.

  python genai_bench.py --model <pkg> --max-new 2600 [--overlay '{...}'] [--cuda-graph] --save out.json

The prompt is a fixed chat request; generation is greedy and forced to --max-new tokens (EOS suppressed) so that
long runs cross the 2048-key DSA selection threshold. Reports TTFT and decode tokens/s per window.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import time
from pathlib import Path

import numpy as np
from genai_smoke import EngineRunner, GenAIEngine, check_request_event, decode, encode_chat

PROMPT = (
    "Write a detailed technical essay about the history of numerical linear algebra, covering Gaussian "
    "elimination, LU and QR factorizations, iterative Krylov methods, and modern GPU implementations."
)
# Filler text for --prompt-tokens: the KLD reference corpus (NEMOCHONK_KLD_CORPUS, os.pathsep-separated candidates).
CORPUS_CANDIDATES = [
    Path(p) for p in os.environ.get("NEMOCHONK_KLD_CORPUS", "kld_ref_bf16/corpus.json").split(os.pathsep) if p
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--prompt-tokens", type=int, default=0, help="Pad the prompt with corpus text to this length")
    ap.add_argument(
        "--corpus",
        type=Path,
        default=None,
        help="corpus.json of a KLD reference for --prompt-tokens (default: the first that exists of "
        + ", ".join(map(str, CORPUS_CANDIDATES))
        + ")",
    )
    ap.add_argument("--prompt", default=PROMPT, help="User message (default: the essay request)")
    ap.add_argument("--overlay", default="")
    ap.add_argument("--cuda-graph", action="store_true")
    ap.add_argument("--save", type=Path, default=None)
    args = ap.parse_args()

    overlay = json.loads(args.overlay) if args.overlay else {}
    if args.cuda_graph:
        cfg = json.loads((args.model / "genai_config.json").read_text())
        so = cfg["model"]["decoder"]["session_options"]
        po = [dict(p) for p in so.get("provider_options", [{"cuda": {}}])]
        po[0]["cuda"] = {**po[0].get("cuda", {}), "enable_cuda_graph": "1"}
        overlay.setdefault("model", {}).setdefault("decoder", {}).setdefault("session_options", {})[
            "provider_options"
        ] = po
    overlay.setdefault("engine", {}).setdefault("dynamic_batching", {}).setdefault("max_batch_size", 1)
    eng = GenAIEngine(args.model, overlay)
    og = eng.og

    ids = encode_chat(args.prompt, "high")
    if args.prompt_tokens > len(ids):
        ref = args.corpus or next((c for c in CORPUS_CANDIDATES if c.exists()), CORPUS_CANDIDATES[0])
        filler = [t for name in ("prose", "code", "chat") for t in json.loads(ref.read_text())[name][1:]]
        need = args.prompt_tokens - len(ids)
        filler = (filler * (need // len(filler) + 1))[:need]
        ids = ids[:1] + filler + ids[1:]

    # Warm up (graph capture happens on the second sighting of a decode shape).
    req = eng.engine.create_request()
    turn = og.TurnOptions(req)
    turn.set_do_sample(False)
    turn.set_max_generated_tokens(16)
    buf = eng.engine.create_event_buffer(16)
    runner = EngineRunner(og, eng.engine, buf)
    req.begin_turn(np.asarray(ids[:64], dtype=np.int32), turn)
    while eng.engine.has_pending_requests():
        for ev in runner.run():
            check_request_event(og, ev, req)
    req.close()

    req = eng.engine.create_request()
    turn = og.TurnOptions(req)
    turn.set_do_sample(False)
    turn.set_max_generated_tokens(args.max_new)
    turn.set_min_generated_tokens(args.max_new)
    out, times = [], []
    t0 = time.perf_counter()
    req.begin_turn(np.asarray(ids, dtype=np.int32), turn)
    while eng.engine.has_pending_requests():
        for ev in runner.run():
            check_request_event(og, ev, req)
            if ev.flags & og.EngineEventFlags.TOKEN:
                out.append(int(ev.token))
                times.append(time.perf_counter())
    req.close()
    ttft = times[0] - t0
    windows = {}
    for lo in range(0, len(out), 512):
        hi = min(lo + 512, len(out) - 1)
        if hi - lo >= 16:
            windows[f"{lo}-{hi}"] = round((hi - lo) / (times[hi] - times[lo]), 1)
    spec = {}
    with contextlib.suppress(Exception):
        spec = {k: v for k, v in eng.engine.get_speculative_stats().items() if not isinstance(v, (list, dict))}
    res = {
        "prompt_tokens": len(ids),
        "new_tokens": len(out),
        "load_s": round(eng.load_s, 1),
        "speculative": spec,
        "ttft_s": round(ttft, 3),
        "prefill_tps": round(len(ids) / ttft, 1),
        "decode_tps": round((len(out) - 1) / (times[-1] - times[0]), 1),
        "decode_tps_windows": windows,
    }
    print(json.dumps(res))
    print(repr(decode(out[:200])))
    if args.save:
        args.save.write_text(json.dumps({**res, "tokens": out}))


if __name__ == "__main__":
    main()
