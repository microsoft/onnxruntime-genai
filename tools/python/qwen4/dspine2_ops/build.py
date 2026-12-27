#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Builds libdspine2_ops.so (dspine2_ops.dll on Windows), the fused DSpine2 drafter ops (ORT custom ops of domain com.dspine2,
CUDA EP).

    python build.py                      # build/libdspine2_ops.so, every ops/*.cu
    python build.py --out /tmp/x/lib.so  # private build directory (parallel agents must not share one)
    python build.py ops/my_op.cu         # only library.cu + the listed ops (faster iteration)
    python build.py --arch 89,120        # for the RTX 4090 and GeForce RTX 50; on Windows run it in a Visual Studio x64 prompt

Objects are rebuilt when the source or any header is newer. Needs nvcc (CUDA 13.x) and the ORT headers (the directory
holding onnxruntime_cxx_api.h and onnxruntime_lite_custom_op.h)."""

import argparse
import concurrent.futures
import glob
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WINDOWS = sys.platform == "win32"
PLANE = os.path.join(HERE, "..", "..", "..", "..", "src", "qwen4_plane")  # qwen4_sample_noise.h
LIBRARY = "dspine2_ops.dll" if WINDOWS else "libdspine2_ops.so"
DEFAULT_ORT_INCLUDE = os.path.expanduser("~/git/ort_dspine2/include/onnxruntime/core/session")


def newest(paths: list[str]) -> float:
    return max(os.path.getmtime(p) for p in paths)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=os.path.join(HERE, "build", LIBRARY))
    parser.add_argument("--ort-include", default=os.environ.get("ORT_INCLUDE", DEFAULT_ORT_INCLUDE))
    parser.add_argument("--arch", default=os.environ.get("DSPINE2_CUDA_ARCH", "90"), help="compute capabilities, e.g. 80,90")
    parser.add_argument("--nvcc", default=os.environ.get("NVCC") or shutil.which("nvcc") or os.path.expanduser("~/cuda13.5/bin/nvcc"))
    parser.add_argument("--debug", action="store_true", help="-G -O0 instead of -O3 -lineinfo")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("sources", nargs="*", help="ops/*.cu files (default: all)")
    args = parser.parse_args()

    ops = [os.path.abspath(s) for s in args.sources] or sorted(glob.glob(os.path.join(HERE, "ops", "*.cu")))
    sources = [os.path.join(HERE, "library.cu")] + ops
    headers = glob.glob(os.path.join(HERE, "*.h")) + glob.glob(os.path.join(HERE, "ops", "*.h"))
    out = os.path.abspath(args.out)
    obj_dir = os.path.splitext(out)[0] + "_obj"
    os.makedirs(obj_dir, exist_ok=True)

    arch = [f"-gencode=arch=compute_{a},code=sm_{a}" for a in args.arch.split(",")]
    host = ["-allow-unsupported-compiler", "--use-local-env", "-Xcompiler", "/Zc:preprocessor,/EHsc"] if WINDOWS else ["-Xcompiler", "-fPIC"]
    flags = ["-std=c++17", "--expt-relaxed-constexpr", *host, "-I", HERE, "-I", PLANE, "-I", args.ort_include, *arch]
    flags += ["-G", "-O0"] if args.debug else ["-O3", "-lineinfo"]
    header_time = newest(headers) if headers else 0.0

    def compile_one(src: str) -> str:
        obj = os.path.join(obj_dir, os.path.basename(src) + (".obj" if WINDOWS else ".o"))
        if os.path.exists(obj) and os.path.getmtime(obj) > max(os.path.getmtime(src), header_time):
            return obj
        result = subprocess.run([args.nvcc, *flags, "-c", src, "-o", obj], capture_output=True, text=True)
        if result.returncode != 0:
            sys.stderr.write(f"nvcc failed for {src}\n{result.stdout}{result.stderr}")
            raise SystemExit(1)
        print("compiled", os.path.relpath(src, HERE))
        return obj

    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        objects = list(pool.map(compile_one, sources))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    link = ["-allow-unsupported-compiler", "--use-local-env", "-Xlinker", "/EXPORT:RegisterCustomOps"] if WINDOWS else []
    result = subprocess.run([args.nvcc, "-shared", *link, *arch, *objects, "-o", out], capture_output=True, text=True)
    if result.returncode != 0:
        sys.stderr.write(result.stdout + result.stderr)
        return 1
    print("built", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
