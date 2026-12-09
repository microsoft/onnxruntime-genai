#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

# Checks C/C++ formatting with a pinned LLVM release.
# Ported from microsoft/onnxruntime-github-actions format-lint-check v0.0.14.

import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tool_cache import add_path, cache_tool, run

C_EXTENSIONS = {".c", ".cpp", ".cc", ".h", ".hpp"}


def find_c_files(root):
    """Return C/C++ files under root, skipping hidden files and directories and not following symlinked dirs."""
    files = []
    for directory, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        files.extend(
            Path(directory) / name
            for name in sorted(filenames)
            if not name.startswith(".") and Path(name).suffix in C_EXTENSIONS
        )
    return files


def main():
    if sys.platform != "linux" or platform.machine().lower() not in ("x86_64", "amd64"):
        raise SystemExit("format-lint-check only supports Linux x64.")
    version = os.environ["LLVM_VERSION"]
    name = f"LLVM-{version}-Linux-X64"
    url = f"https://github.com/llvm/llvm-project/releases/download/llvmorg-{version}/{name}.tar.xz"

    print(f"::group::Setup LLVM/Clang ({version})", flush=True)
    llvm_dir = cache_tool("llvm", version, "x64", url, "sha256", os.environ["LLVM_SHA256"], name)
    add_path(llvm_dir / "bin")
    run("clang-format", "--version")
    print("::endgroup::", flush=True)

    workspace = Path(os.environ.get("GITHUB_WORKSPACE") or Path.cwd())
    files = find_c_files(workspace)
    if not files:
        print("No C/C++ files found to format.")
        return 0
    print(f"Checking formatting for {len(files)} C/C++ file(s)...", flush=True)
    temp_dir = os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()
    with tempfile.NamedTemporaryFile("w", suffix=".txt", dir=temp_dir, delete=False, encoding="utf-8") as f:
        f.write("\n".join(str(p) for p in files))
        file_list = f.name
    try:
        result = subprocess.run(["clang-format", "--dry-run", "-Werror", f"--files={file_list}"], check=False)
    finally:
        os.unlink(file_list)
    if result.returncode != 0:
        print(f"::error::clang-format check failed. Run clang-format {version} locally on the files reported above.")
        return 1
    print("clang-format check passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
