"""Replays eval prompts through a Qwen4 ONNX package (GenAI Engine API, batch 1) and records tokens, rounds and timing.

  python replay_package.py <package> --rollouts rollouts_greedy.jsonl --per-suite 2 --max-new 512 --out out.jsonl \
      [--temperature 0] [--suites ...]

Each output row: id, suite, prompt_tokens, output_ids, rounds (speculative rounds), decode_seconds, first_token_seconds.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime_genai as og

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "qwen4"))
from qwen4_engine_util import load_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("package")
    parser.add_argument("--rollouts", required=True)
    parser.add_argument("--suites", nargs="*", default=None)
    parser.add_argument("--skip-suites", nargs="*", default=["speed_throughput_100k"])
    parser.add_argument("--per-suite", type=int, default=2)
    parser.add_argument("--max-new", type=int, default=512, help="cap on generated tokens (0 = the rollout's length)")
    parser.add_argument(
        "--max-total",
        type=int,
        default=0,
        help="cap prompt + generated tokens instead (e.g. 262144); overrides --max-new",
    )
    parser.add_argument("--shard", type=int, default=0, help="run every --shards-th selected request from this one")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--out", required=True)
    parser.add_argument("--log", action="store_true", help="enable GenAI logging (warnings, engine summaries)")
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="untimed requests (the first rows' prompts, 128 new tokens) that run first-use tuning",
    )
    args = parser.parse_args()

    rows, seen = [], defaultdict(int)
    with open(args.rollouts, encoding="utf-8") as rollouts:
        for line in rollouts:
            row = json.loads(line)
            suite = row.get("suite")
            if suite in args.skip_suites or (args.suites and suite not in args.suites) or seen[suite] >= args.per_suite:
                continue
            seen[suite] += 1
            rows.append(row)
    rows = rows[args.shard :: args.shards]
    done = set()
    if Path(args.out).exists():  # resume: keep finished requests
        with open(args.out, encoding="utf-8") as finished:
            done = {json.loads(line)["id"] for line in finished if line.strip()}

    if args.log:
        og.set_log_options(enabled=True, warning=True)
    model = load_model(args.package)
    engine = og.Engine(model)
    buffer = engine.create_event_buffer(64)

    def run_until_done() -> tuple[list[int], float | None]:
        """Runs the engine until no request is pending; the tokens and the time of the first one."""
        tokens = []
        first = None
        while engine.has_pending_requests():
            for event in engine.run(buffer):
                if event.flags & (og.EngineEventFlags.FAILED | og.EngineEventFlags.CAPACITY_BLOCKED):
                    raise RuntimeError(f"engine failure: flags={event.flags} error={event.error_code}")
                if event.flags & og.EngineEventFlags.TOKEN:
                    if first is None:
                        first = time.perf_counter()
                    tokens.append(int(event.token))
        return tokens, first

    for row in rows[: args.warmup]:
        request = engine.create_request()
        turn = og.TurnOptions(request)
        turn.set_do_sample(False)
        turn.set_max_generated_tokens(128)
        request.begin_turn(np.asarray(row["prompt_ids"], dtype=np.int32), turn)
        run_until_done()
        request.close()
    totals = defaultdict(float)
    with open(args.out, "a", encoding="utf-8") as out:
        for row in rows:
            if row["id"] in done:
                continue
            max_new = args.max_new or len(row["output_ids"])
            if args.max_total:
                max_new = args.max_total - len(row["prompt_ids"])
            if max_new <= 0:  # set_max_generated_tokens(0) would lift the cap instead of generating nothing
                print(f"skip {row['id']}: no token budget left (max_new {max_new})")
                continue
            stats_before = engine.get_speculative_stats()
            request = engine.create_request()
            turn = og.TurnOptions(request)
            if args.temperature > 0:
                turn.set_do_sample(True)
                turn.set_temperature(args.temperature)
                turn.set_top_k(args.top_k)
                turn.set_top_p(args.top_p)
            else:
                turn.set_do_sample(False)
            turn.set_max_generated_tokens(max_new)
            start = time.perf_counter()
            request.begin_turn(np.asarray(row["prompt_ids"], dtype=np.int32), turn)
            tokens, first = run_until_done()
            end = time.perf_counter()
            request.close()
            stats = engine.get_speculative_stats()
            rounds = stats["rounds"] - stats_before["rounds"]
            decode = end - (first or end)
            record = {
                "id": row["id"],
                "suite": row.get("suite"),
                "prompt_tokens": len(row["prompt_ids"]),
                "output_ids": tokens,
                "rounds": rounds,
                "decode_seconds": decode,
                "first_token_seconds": (first or end) - start,
            }
            out.write(json.dumps(record) + "\n")
            out.flush()
            totals["tokens"] += max(len(tokens) - 1, 0)
            totals["decode"] += decode
            totals["rounds"] += rounds
            totals["emitted"] += len(tokens)
            print(
                f"{row['id']:40s} {len(tokens):5d} tok  AL {len(tokens) / max(rounds, 1):.2f}  "
                f"{(len(tokens) - 1) / max(decode, 1e-9):7.1f} tok/s",
                flush=True,
            )
    print(
        json.dumps(
            {
                "requests": len(rows),
                "al": totals["emitted"] / max(totals["rounds"], 1),
                "decode_tps": totals["tokens"] / max(totals["decode"], 1e-9),
            }
        )
    )


if __name__ == "__main__":
    main()
