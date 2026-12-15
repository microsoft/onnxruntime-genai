#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Deprecated location of tools/python/qwen4/build_package_gguf.py: runs that script with the same arguments.

The qwen38_flash_next tools moved to tools/python/qwen4 (see the migration notes in tools/python/qwen4/README.md).
"""

import runpy
import sys
from pathlib import Path

TARGET = Path(__file__).resolve().parents[1] / "qwen4" / "build_package_gguf.py"

if __name__ == "__main__":
    print(f"note: tools/python/qwen38_flash_next/build_package_gguf.py is deprecated; use {TARGET}", file=sys.stderr)
    sys.path.insert(0, str(TARGET.parent))
    sys.argv[0] = str(TARGET)
    runpy.run_path(str(TARGET), run_name="__main__")
