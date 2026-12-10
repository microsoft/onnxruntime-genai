#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Shared runtime helpers for Inkling-2-Mini validation tools."""

from __future__ import annotations

import ctypes
import glob
import os
import platform
from pathlib import Path
from typing import Any

_DLL_HANDLES: list[Any] = []


def setup_windows_dlls(ort_lib_dir: str, plugin_dll: str) -> None:
    if os.name != "nt":
        return
    dirs: list[str] = []
    if ort_lib_dir:
        dirs.append(ort_lib_dir)
    if plugin_dll:
        dirs.append(str(Path(plugin_dll).resolve().parent))
    arch_sub = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"
    cuda_path = os.environ.get("CUDA_PATH", "")
    if cuda_path:
        dirs.extend([os.path.join(cuda_path, "bin", arch_sub), os.path.join(cuda_path, "bin"), os.path.join(cuda_path, "bin", "x64")])
    for path in sorted(glob.glob(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*\bin"), reverse=True):
        dirs.extend([os.path.join(path, arch_sub), path, os.path.join(path, "x64")])
    for env_key in ("CUDNN_PATH", "CUDNN_HOME"):
        cudnn_path = os.environ.get(env_key, "")
        if cudnn_path:
            dirs.extend([os.path.join(cudnn_path, "bin", arch_sub), os.path.join(cudnn_path, "bin"), os.path.join(cudnn_path, "bin", "x64")])
    for extra in os.environ.get("ORT_GENAI_DLL_DIRS", "").split(os.pathsep):
        if extra:
            dirs.append(extra)
    seen: set[str] = set()
    valid_dirs: list[str] = []
    for directory in dirs:
        if directory and os.path.isdir(directory):
            norm = os.path.normcase(os.path.abspath(directory))
            if norm not in seen:
                seen.add(norm)
                valid_dirs.append(directory)
                _DLL_HANDLES.append(os.add_dll_directory(directory))
    if valid_dirs:
        os.environ["PATH"] = os.pathsep.join(valid_dirs) + os.pathsep + os.environ.get("PATH", "")
    if ort_lib_dir:
        ort_dll = os.path.join(ort_lib_dir, "onnxruntime.dll")
        if os.path.isfile(ort_dll):
            _DLL_HANDLES.append(ctypes.CDLL(ort_dll))
