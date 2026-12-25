# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Fused CUDA ops of the DSpine2 drafter (ORT custom ops of domain ``com.dspine2``); see ``README.md``.

``regions/<region>.py`` holds the torch side of each fused region of :class:`dspine2_onnx.Dspine2Onnx` (custom-op
registrations with the reference math as the eager implementation, and the ONNX translations); ``ops/*.cu`` holds the
kernels and ``build.py`` builds them into ``libdspine2_ops.so``."""
