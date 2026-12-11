# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Deprecated import path of :mod:`.qwen4`, kept so existing imports of the Qwen3.8 loader keep working.

Migrate `loaders.qwen3_8.Qwen38ModeloptModel` to `loaders.qwen4.Qwen4ModeloptModel` (and the `Qwen38*Loader` mixins to the
`Qwen4*Loader` names of `loaders.engram`, `loaders.mtp` and `loaders.vision`).
"""

from .engram import Qwen4EngramLoader
from .mtp import Qwen4MTPLoader
from .qwen4 import Qwen4ModeloptModel
from .vision import Qwen4VisionLoader

Qwen38ModeloptModel = Qwen4ModeloptModel
Qwen38EngramLoader = Qwen4EngramLoader
Qwen38MTPLoader = Qwen4MTPLoader
Qwen38VisionLoader = Qwen4VisionLoader

__all__ = [
    "Qwen4EngramLoader",
    "Qwen4MTPLoader",
    "Qwen4ModeloptModel",
    "Qwen4VisionLoader",
    "Qwen38EngramLoader",
    "Qwen38MTPLoader",
    "Qwen38ModeloptModel",
    "Qwen38VisionLoader",
]
