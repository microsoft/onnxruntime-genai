# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Run serialized, reproducible MMLU-Pro and context benchmarks for KV packages."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_logged(command: list[str], log: Path, env: dict[str, str]) -> dict:
    peak_mib = 0
    start = time.perf_counter()
    with log.open("w", encoding="utf-8") as output:
        process = subprocess.Popen(command, env=env, stdout=output, stderr=subprocess.STDOUT)
        try:
            while process.poll() is None:
                memory = subprocess.run(
                    ["nvidia-smi", "--id=0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                peak_mib = max(peak_mib, int(memory.stdout.strip()))
                time.sleep(1)
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, command)
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()
    # A speculative failure may be caught inside the runtime while generation returns success.
    contents = log.read_text(encoding="utf-8")
    if "Non-zero status code returned" in contents or "Traceback (most recent call last)" in contents:
        raise RuntimeError(f"Runtime errors in otherwise successful evaluation: {log}")
    return {"process_wall_seconds": time.perf_counter() - start, "peak_system_vram_mib_sampled_1s": peak_mib}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packages", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--validator", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variants", nargs="+")
    parser.add_argument("--phase", choices=("smoke", "mmlu", "bench"), required=True)
    parser.add_argument("--contexts", default="512,2048,8192,2048")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    packages = json.loads(args.packages.read_text(encoding="utf-8"))
    variants = args.variants or list(packages)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(args.runtime.resolve())
    env["PYTHONUNBUFFERED"] = "1"
    env["ORTGENAI_ENABLE_RUNTIME_PROFILE"] = "0"
    ort_dir = args.runtime / "onnxruntime" / "capi"
    binary_paths = (
        list(ort_dir.glob("*.dll"))
        + list(ort_dir.glob("*.pyd"))
        + list((args.runtime / "onnxruntime_genai").glob("*.dll"))
        + list((args.runtime / "onnxruntime_genai").glob("*.pyd"))
    )
    protocol = {
        "prompts_sha256": sha256(args.prompts),
        "validator_sha256": sha256(args.validator),
        "binaries_sha256": {str(p): sha256(p) for p in binary_paths},
        "package_configs_sha256": {
            variant: sha256(Path(package) / "genai_config.json") for variant, package in packages.items()
        },
        "samples": 200,
        "sample_selection": "source[(i * 800) // 200] for i in range(200)",
        "max_new_tokens": 4096,
        "reasoning_effort": 0.2,
        "speculative": "greedy O1 DFlash2 width 7; unchanged native draft KV",
        "contexts": args.contexts,
    }
    protocol_path = args.out / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
        raise ValueError(f"Protocol/runtime mismatch with existing results: {protocol_path}")
    protocol_path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    for variant in variants:
        print(f"Starting {args.phase}: {variant}", flush=True)
        result = args.out / f"{args.phase}_{variant}.jsonl"
        command = [
            sys.executable,
            "-u",
            str(args.validator),
            "--ort-lib-dir",
            str(ort_dir),
            "--plugin=",
            "bench" if args.phase == "bench" else "mmlu",
            "--model",
            packages[variant],
            "--prompts-source",
            str(args.prompts),
        ]
        if args.phase == "bench":
            result = result.with_suffix(".json")
            command += ["--contexts", args.contexts, "--generate", "128", "--spec-only"]
        else:
            command += [
                "--num-samples",
                "1" if args.phase == "smoke" else "200",
                "--max-new-tokens",
                "64" if args.phase == "smoke" else "4096",
                "--spec",
                "7",
            ]
        command += ["--out", str(result)]
        telemetry = run_logged(command, args.out / f"{args.phase}_{variant}.log", env)
        (args.out / f"{args.phase}_{variant}.telemetry.json").write_text(
            json.dumps(telemetry, indent=2) + "\n", encoding="utf-8"
        )
        if args.phase != "bench":
            summary = json.loads(result.with_suffix(".summary.json").read_text(encoding="utf-8"))
            if summary["samples"] != (1 if args.phase == "smoke" else 200):
                raise RuntimeError(f"Incomplete evaluation: {result}")
            if summary["drafter_failures_or_fallbacks"]:
                raise RuntimeError(f"Speculative failures/fallbacks: {result}")
            print(json.dumps(summary), flush=True)
        print(f"Completed {args.phase}: {variant}", flush=True)


if __name__ == "__main__":
    main()
