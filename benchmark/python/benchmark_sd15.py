# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Measure SD 1.5 load, first-image, and warm latency on a registered CUDA plugin."""

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Event


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def digest(path):
    sha256 = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha256.update(block)
    return sha256.hexdigest()


def measure(call, *args, **kwargs):
    start = time.perf_counter()
    value = call(*args, **kwargs)
    return value, 1000 * (time.perf_counter() - start)


def loaded_cuda_libraries():
    maps = Path("/proc/self/maps")
    if not maps.exists():
        return []
    prefixes = ("libcuda.so", "libcudart.so", "libcublas", "libcudnn")
    entries = (line.split(maxsplit=5) for line in maps.read_text().splitlines())
    return sorted({entry[5] for entry in entries if len(entry) == 6 and Path(entry[5]).name.startswith(prefixes)})


@contextmanager
def sample_memory(enabled):
    samples = []
    if not enabled:
        yield samples
        return
    stopped = Event()
    pid = str(os.getpid())

    def collect():
        while True:
            lines = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
            ).splitlines()
            rows = (line.partition(",") for line in lines)
            samples.append(sum(int(memory) for owner, separator, memory in rows if separator and owner.strip() == pid))
            if stopped.wait(0.05):
                return

    with ThreadPoolExecutor(max_workers=1) as pool:
        monitor = pool.submit(collect)
        try:
            yield samples
        finally:
            stopped.set()
            monitor.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("plugin", type=Path)
    parser.add_argument("--ort-source", type=Path, required=True)
    parser.add_argument("--cuda-home", type=Path, required=True)
    parser.add_argument("--cudnn-home", type=Path, help="cuDNN installation root; defaults to --cuda-home")
    parser.add_argument("--prompt", default="A stone bridge at dawn")
    parser.add_argument("--device", type=int, default=0, help="CUDA device ordinal")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--checker", action="store_true")
    parser.add_argument("--preview-interval", type=int, default=0, help="Also measure a warm request with previews")
    parser.add_argument("--profile-prefix", type=Path, help="Enable ORT profiling; run separately from latency tests")
    parser.add_argument("--sample-vram", action="store_true", help="Sample process GPU memory; use a separate run")
    args = parser.parse_args()
    if args.samples < 2:
        parser.error("--samples must be at least 2")
    if args.preview_interval < 0:
        parser.error("--preview-interval must be nonnegative")
    ort_path = os.environ.get("ORT_LIB_PATH")
    if not ort_path or not Path(ort_path).is_file():
        parser.error("Set ORT_LIB_PATH to the exact ORT core library being qualified.")
    ort_library = Path(ort_path).resolve()
    os.environ["ORT_LIB_PATH"] = str(ort_library)
    cudnn_header = (args.cudnn_home or args.cuda_home) / "include" / "cudnn_version.h"
    if not cudnn_header.is_file():
        parser.error(f"Cannot find {cudnn_header}; set --cudnn-home to the cuDNN installation root.")
    cudnn_version = dict(
        re.findall(r"^#define CUDNN_(MAJOR|MINOR|PATCHLEVEL)\s+(\d+)", cudnn_header.read_text(), re.MULTILINE)
    )

    import onnxruntime_genai as og  # noqa: PLC0415

    og.register_execution_provider_library("CUDA.Diffusion.Benchmark", str(args.plugin.resolve(strict=True)))
    config = og.Config(str(args.package))
    config.set_provider_option("cuda", "device_id", str(args.device))
    if args.profile_prefix:
        config.overlay(json.dumps({"diffusion": {"session_options": {"enable_profiling": str(args.profile_prefix)}}}))
    request = dict(prompt=args.prompt, width=args.width, height=args.height, steps=args.steps, seed=args.seed)
    with sample_memory(args.sample_vram) as load_memory:
        model, load_ms = measure(og.Model, config)
    diffuser = og.Diffuser(model)
    with sample_memory(args.sample_vram) as generate_memory:
        image, first_ms = measure(diffuser.generate, **request)
        warm = [measure(diffuser.generate, **request)[1] for _ in range(args.samples)]
    optional = {}
    if args.checker:
        with sample_memory(args.sample_vram) as checker_memory:
            optional["flagged"], optional["checker_first_ms"] = measure(diffuser.check, image)
            optional["checker_warm_ms"] = measure(diffuser.check, image)[1]
        if args.sample_vram:
            optional["checker_sampled_peak_mib"] = max(checker_memory)
    if args.preview_interval:
        preview_count = 0
        callback_seconds = 0.0

        def on_progress(_completed, _total, preview):
            nonlocal preview_count, callback_seconds
            start = time.perf_counter()
            preview_count += preview is not None
            callback_seconds += time.perf_counter() - start

        _, optional["warm_with_previews_ms"] = measure(
            diffuser.generate, **request, on_progress=on_progress, preview_interval=args.preview_interval
        )
        optional["preview_interval"] = args.preview_interval
        optional["preview_count"] = preview_count
        optional["preview_callback_ms"] = callback_seconds * 1000
    if args.sample_vram:
        optional["load_sampled_peak_mib"] = max(load_memory)
        optional["generate_sampled_peak_mib"] = max(generate_memory)
    result = {
        "request": request,
        "cuda_device": args.device,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_inventory": command("nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv"),
        "ort_commit": command("git", "-C", str(args.ort_source), "rev-parse", "HEAD"),
        "ort_tracked_changes": command("git", "-C", str(args.ort_source), "status", "--short", "--untracked-files=no"),
        "ort_library": str(ort_library),
        "ort_sha256": digest(ort_library),
        "cuda_plugin_sha256": digest(args.plugin),
        "package_sha256": {
            path.relative_to(args.package).as_posix(): digest(path)
            for path in sorted(args.package.rglob("*"))
            if path.is_file()
        },
        "cuda_toolkit": command(str(args.cuda_home / "bin" / "nvcc"), "--version"),
        "loaded_cuda_libraries": loaded_cuda_libraries(),
        "build_cudnn": cudnn_version,
        "load_ms": load_ms,
        "first_image_ms": first_ms,
        "warm_p50_ms": statistics.median(warm),
        "warm_p95_ms": statistics.quantiles(warm, n=100, method="inclusive")[94],
        "warm_ms": warm,
        **optional,
    }
    del diffuser, model
    og.unregister_execution_provider_library("CUDA.Diffusion.Benchmark")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
