# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Explicit CPU prefix persistence: fresh-process baseline, disk hits, and same-process RAM hits.

Build persistent_prefix_cache_benchmark with ENABLE_TESTS=ON. Supply a flat CPU model,
the exact ORT runtime used by that executable, and text encoding to at least 10,064 tokens.
The output directory must be new and have a private parent ACL on Windows. The driver
hashes model/runtime/build contents once before measuring; OS file caches are not flushed.
"""

import argparse
import array
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefix", type=int, default=10000)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--generate", type=int, default=8)
    parser.add_argument("--budget", type=int, default=2 * 1024**3)
    parser.add_argument("--note", default="", help="Additional measurement conditions recorded with the results.")
    args = parser.parse_args()
    if min(args.prefix, args.reps, args.threads, args.generate, args.budget) <= 0 or args.chunk < 0:
        parser.error("Counts and budget must be positive; chunk must be nonnegative.")
    args.output = args.output.resolve()
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    common = [
        str(args.executable.resolve()),
        "--model",
        str(args.model.resolve()),
        "--prefix",
        str(args.prefix),
        "--threads",
        str(args.threads),
        "--chunk",
        str(args.chunk),
        "--generate",
        str(args.generate),
        "--budget",
        str(args.budget),
    ]
    prepared = args.output / "prepared.json"
    subprocess.run(
        [*common, "--mode", "prepare", "--text", str(args.text.resolve()), "--output", str(prepared)],
        check=True,
    )
    tokens = json.loads(prepared.read_text())
    prefix = tokens[: args.prefix]
    a = args.output / "prompt-a.json"
    b = args.output / "prompt-b.json"
    a.write_text(json.dumps(prefix + tokens[args.prefix : args.prefix + 32]))
    b.write_text(json.dumps(prefix + tokens[args.prefix + 32 : args.prefix + 64]))

    identity_start = time.perf_counter()
    digest = hashlib.sha256()
    paths = sorted(path for path in args.model.rglob("*") if path.is_file() and path.suffix != ".dlverified")
    paths.extend([args.executable.resolve(), args.runtime.resolve()])
    for path in paths:
        digest.update(f"{path.name}\0{path.stat().st_size}\0".encode())
        with path.open("rb") as source:
            while block := source.read(1024**2):
                digest.update(block)
    digest.update(
        json.dumps(
            {"threads": args.threads, "chunk": args.chunk, "prefix": args.prefix, "generate": args.generate},
            sort_keys=True,
        ).encode()
    )
    identity = digest.hexdigest()
    metadata = {
        "event": "metadata",
        "identity": identity,
        "identity_preparation_s": time.perf_counter() - identity_start,
        "conditions": (
            f"Pretokenized text; fresh child processes; OS file cache not flushed, hashes warm model files. {args.note}"
        ).strip(),
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "logical_cpu_count": os.cpu_count(),
        "arguments": {
            name: str(value.resolve()) if isinstance(value, Path) else value for name, value in vars(args).items()
        },
    }
    results = []
    cache = args.output / f"prefix-{args.prefix}"
    with (args.output / "results.jsonl").open("w") as log:
        log.write(json.dumps(metadata) + "\n")
        log.flush()

        def run(mode, rep=0):
            logits = args.output / f"{mode}-{rep}.f32"
            command = [
                *common,
                "--mode",
                mode,
                "--tokens",
                str(a if mode == "publish" else b),
                "--cache",
                str(cache),
                "--identity",
                identity,
                "--logits",
                str(logits),
            ]
            if mode == "publish":
                command.extend(["--warm-tokens", str(b), "--warm-logits", str(args.output / "warm.f32")])
            started = time.perf_counter()
            first_tokens = {}
            records = []
            with (
                (args.output / f"{mode}-{rep}.stderr").open("w") as errors,
                subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors, text=True, bufsize=1) as child,
            ):
                for line in child.stdout:
                    event = json.loads(line)
                    if event["event"] == "first_token":
                        first_tokens[event["mode"]] = time.perf_counter() - started
                    else:
                        event["rep"] = event.get("rep", rep)
                        if event["mode"] != "warm":
                            event["launch_to_first_token_s"] = first_tokens[event["mode"]]
                        records.append(event)
                if child.wait() != 0:
                    raise RuntimeError(f"{mode} failed; see {errors.name}")
            elapsed = time.perf_counter() - started
            for record in records:
                if record["mode"] != "warm":
                    record["launch_to_exit_s"] = elapsed
                results.append(record)
                log.write(json.dumps(record) + "\n")
                log.flush()
                print(json.dumps(record), flush=True)

        run("publish")
        run("cold")
        for rep in range(args.reps):
            for mode in ("baseline", "restore") if rep % 2 == 0 else ("restore", "baseline"):
                run(mode, rep)

    reference = next(record for record in results if record["mode"] == "cold")

    def logits(path):
        values = array.array("f")
        with Path(path).open("rb") as source:
            values.frombytes(source.read())
        return values

    expected = logits(reference["logits_file"])
    parity = []
    for record in results:
        if record["mode"] == "publish":
            continue
        actual = logits(record["logits_file"])
        if len(actual) != len(expected):
            raise RuntimeError("Logits shape changed.")
        differences = [abs(left - right) for left, right in zip(expected, actual, strict=True)]
        close = all(
            math.isclose(left, right, rel_tol=1e-5, abs_tol=1e-5) for left, right in zip(expected, actual, strict=True)
        )
        item = {
            "mode": record["mode"],
            "rep": record["rep"],
            "tokens_equal": record["tokens"] == reference["tokens"],
            "logits_exact": actual == expected,
            "logits_close": close,
            "max_abs_logit_difference": max(differences),
        }
        parity.append(item)
        if record["mode"] in ("restore", "warm"):
            if record["cached_tokens"] != args.prefix or not item["tokens_equal"] or not close:
                raise RuntimeError(f"Persistent-cache correctness check failed: {item}")
        elif record["cached_tokens"] != 0:
            raise RuntimeError("Reference unexpectedly reused a cache.")
    summary = {"metadata": metadata, "parity": parity, "measurements": {}}
    for mode in ("baseline", "cold", "restore", "warm", "publish"):
        rows = [record for record in results if record["mode"] == mode]
        summary["measurements"][mode] = {
            metric: statistics.median(row[metric] for row in rows)
            for metric in ("ttft_s", "model_init_s", "import_s", "launch_to_first_token_s", "save_s", "file_bytes")
            if all(metric in row for row in rows)
        }
    summary["ttft_speedup"] = (
        summary["measurements"]["baseline"]["ttft_s"] / summary["measurements"]["restore"]["ttft_s"]
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
