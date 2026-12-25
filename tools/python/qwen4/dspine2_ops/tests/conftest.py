# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
import os
import sys

# tools/python/qwen4 holds the flat modules (dspine2_reference, dspine2_onnx) and the dspine2_ops package
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
