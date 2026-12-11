# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Deprecated import path of the :mod:`..qwen4` builder package.

`builders.qwen3_8` and its submodules (`builders.qwen3_8.model`, `.text`, ...) are the `builders.qwen4` modules themselves, so
existing imports keep working. Migrate them to `builders.qwen4`.
"""

import importlib
import sys

from ..qwen4 import *  # noqa: F403
from ..qwen4 import __all__  # noqa: F401

for _submodule in ("embedding", "engram", "graph", "model", "mtp", "text", "vision"):
    _module = importlib.import_module(f"..qwen4.{_submodule}", __package__)
    sys.modules[f"{__name__}.{_submodule}"] = _module
    globals()[_submodule] = _module
del _module, _submodule
