#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

# Installs CMake and vcpkg for ONNX Runtime GenAI GitHub Actions builds.
# Ported from microsoft/onnxruntime's vendored setup-build-tools (itself from onnxruntime-github-actions v0.0.15).

import os
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tool_cache import add_path, append_env_file, cache_tool, run

sys.stdout.reconfigure(line_buffering=True)

PLATFORM = {"Linux": "linux", "Windows": "windows", "macOS": "macos"}[os.environ["RUNNER_OS"]]
HOST_ARCH = platform.machine().lower()
if PLATFORM == "macos":
    ARCH = "universal"
elif HOST_ARCH in ("amd64", "x86_64", "x64"):
    ARCH = "x86_64"
elif HOST_ARCH in ("arm64", "aarch64"):
    ARCH = "arm64" if PLATFORM == "windows" else "aarch64"
else:
    raise SystemExit(f"Unsupported architecture: {HOST_ARCH} on platform: {PLATFORM}")
ARCH_KEY = f"{PLATFORM}-{ARCH}"


def setup_cmake(version, sha512):
    name = f"cmake-{version}-{PLATFORM}-{ARCH}"
    url = (
        f"https://github.com/Kitware/CMake/releases/download/v{version}/"
        f"{name}.{'zip' if PLATFORM == 'windows' else 'tar.gz'}"
    )
    cmake_dir = cache_tool("cmake", version, ARCH_KEY, url, "sha512", sha512, name)
    bin_dir = cmake_dir / "CMake.app" / "Contents" / "bin" if PLATFORM == "macos" else cmake_dir / "bin"
    if not bin_dir.exists():
        raise SystemExit(f"CMake 'bin' directory not found: {bin_dir}")
    add_path(bin_dir)
    run("cmake", "--version")


def setup_vcpkg(version, sha512):
    parts = version.split(".")
    # @actions/tool-cache stored vcpkg under a semver-normalized version, e.g. 2025.3.19.
    cache_version = f"{parts[0]}.{int(parts[1])}.{int(parts[2])}" if len(parts) == 3 else version

    def bootstrap(root):
        print(f"Bootstrapping vcpkg in {root}...")
        if PLATFORM == "windows":
            # A relative script path avoids cmd.exe misparsing cache paths containing characters such as '&'.
            run("cmd", "/d", "/c", r".\bootstrap-vcpkg.bat", "-disableMetrics", cwd=root)
        else:
            script = root / "bootstrap-vcpkg.sh"
            script.chmod(script.stat().st_mode | 0o111)
            run(script, "-disableMetrics", cwd=root)

    url = f"https://github.com/microsoft/vcpkg/archive/refs/tags/{version}.zip"
    vcpkg_dir = cache_tool("vcpkg", cache_version, ARCH_KEY, url, "sha512", sha512, f"vcpkg-{version}", bootstrap)
    append_env_file("GITHUB_ENV", f"VCPKG_INSTALLATION_ROOT={vcpkg_dir}")
    print(f"VCPKG_INSTALLATION_ROOT={vcpkg_dir}")


print("::group::Setup cmake", flush=True)
setup_cmake(os.environ["CMAKE_VERSION"], os.environ["CMAKE_HASH"])
print("::endgroup::", flush=True)
print("::group::Setup vcpkg", flush=True)
setup_vcpkg(os.environ["VCPKG_VERSION"], os.environ["VCPKG_HASH"])
print("::endgroup::", flush=True)
