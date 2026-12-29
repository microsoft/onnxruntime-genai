"""Replays eval prompts through a Qwen4 ONNX package (GenAI Engine API, batch 1) and records tokens, rounds and timing.

  python replay_package.py <package> --rollouts rollouts_greedy.jsonl --per-suite 2 --max-new 512 --out out.jsonl \
      [--temperature 0] [--suites ...]

Each output row: id, suite, prompt_tokens, output_ids, rounds (speculative rounds), decode_seconds, first_token_seconds.

A run with an existing ``--out`` resumes it: finished requests are kept, and the summary covers them and the new ones. The
seed, the package, the libraries and the settings that decide a row are recorded in ``<out>.protocol.json``; a resume under
any other is refused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from importlib import metadata
from pathlib import Path

import numpy as np
import onnxruntime_genai as og

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "qwen4"))
from qwen4_engine_util import execution_protocol, load_model


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def library_hashes(folder: Path) -> dict[str, str]:
    libraries = [path for path in folder.iterdir() if {".so", ".dll", ".pyd", ".dylib"} & set(path.suffixes)]
    return {path.name: file_sha256(path) for path in sorted(libraries)}


def installed_versions(*names: str) -> dict[str, str]:
    versions = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


def run_protocol(args: argparse.Namespace, engine: og.Engine) -> dict:
    """Everything that decides the row of a request: the package, the libraries, the environment and the settings. The
    selection of the requests is not part of it, so a resume can extend it."""
    package = Path(args.package).resolve()
    provider = args.provider or os.environ.get("QWEN_PROVIDER")
    capabilities = engine.get_capabilities()
    graphs = [package / "genai_config.json", *sorted(package.glob("*.onnx"))]
    return {
        **execution_protocol(),
        "environment": {
            name: value
            for name, value in sorted(os.environ.items())
            if name.startswith(("ORT_QWEN4_", "ORT_QWEN38_", "ORT_DSA_", "ORTGENAI_", "ORT_CUDA_"))
        },
        "package": str(package),
        "package_sha256": {path.name: file_sha256(path) for path in graphs},
        "genai": {"version": og.__version__, "sha256": library_hashes(Path(og.__file__).parent)},
        "onnxruntime": installed_versions("onnxruntime", "onnxruntime-gpu"),
        "provider_sha256": file_sha256(Path(provider)) if provider else None,
        # What the selected runtime profile and the overlays resolved to.
        "capabilities": {
            name: getattr(capabilities, name)
            for name in ("configured_max_batch_size", "max_scheduled_tokens", "max_request_length")
        },
        "rollouts_sha256": file_sha256(Path(args.rollouts)),
        **{
            name: getattr(args, name)
            for name in ("seed", "temperature", "top_k", "top_p", "max_new", "max_total", "warmup")
        },
    }


def saved_records(out: Path, protocol: dict) -> list[dict]:
    """The finished requests of ``out``, after recording ``protocol`` next to it or comparing it with the recorded one."""
    records = []
    if out.exists():
        with open(out, encoding="utf-8") as finished:
            records = [json.loads(line) for line in finished if line.strip()]
    path = out.with_suffix(".protocol.json")
    recorded = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if records and recorded != protocol:
        changed = sorted(name for name in protocol if (recorded or {}).get(name) != protocol[name])
        raise SystemExit(f"{out} was written by another run ({', '.join(changed)} differ); use a fresh --out")
    out.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(protocol, indent=1) + "\n", encoding="utf-8")
    return records


def summarize(records: list[dict], resumed: int) -> dict:
    """Acceptance length and decode throughput of ``records``, of which ``resumed`` come from earlier invocations."""
    emitted = sum(len(record["output_ids"]) for record in records)
    decoded = sum(max(len(record["output_ids"]) - 1, 0) for record in records)
    return {
        "requests": len(records),
        "resumed": resumed,
        "al": emitted / max(sum(record["rounds"] for record in records), 1),
        "decode_tps": decoded / max(sum(record["decode_seconds"] for record in records), 1e-9),
    }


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
    parser.add_argument("--seed", type=int, default=0, help="search.random_seed: every sampled request starts from it")
    parser.add_argument("--provider", default=None, help="CUDA plugin EP library (default: $QWEN_PROVIDER)")
    parser.add_argument("--out", type=Path, required=True)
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

    if args.log:
        og.set_log_options(enabled=True, warning=True)
    model = load_model(args.package, args.provider, {"search": {"random_seed": args.seed}})
    engine = og.Engine(model)
    buffer = engine.create_event_buffer(64)
    selected = {row["id"] for row in rows}
    records = [record for record in saved_records(args.out, run_protocol(args, engine)) if record["id"] in selected]
    done = {record["id"] for record in records}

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
            records.append(record)
            print(
                f"{row['id']:40s} {len(tokens):5d} tok  AL {len(tokens) / max(rounds, 1):.2f}  "
                f"{(len(tokens) - 1) / max(decode, 1e-9):7.1f} tok/s",
                flush=True,
            )
    print(json.dumps(summarize(records, len(done))))


if __name__ == "__main__":
    main()
