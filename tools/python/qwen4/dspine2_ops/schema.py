# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""onnxscript handles of the ``com.dspine2`` custom ops, for the translation tables of the regions."""

from collections.abc import Mapping, Sequence

import onnx
import onnxscript

DOMAIN = "com.dspine2"
VERSION = 1
TENSOR_TYPES = [
    "tensor(float)",
    "tensor(float16)",
    "tensor(bfloat16)",
    "tensor(int8)",
    "tensor(uint8)",
    "tensor(int32)",
    "tensor(int64)",
    "tensor(bool)",
]
ATTR = onnx.defs.OpSchema.AttrType

_opset = onnxscript.values.Opset(DOMAIN, VERSION)


def custom_op(name: str, inputs: Sequence[str], outputs: Sequence[str], attrs: Mapping[str, object] | None = None):
    """The op ``com.dspine2::<name>`` (the name registered in ``ops/*.cu``) as an onnxscript op.

    ``inputs`` / ``outputs`` are the formal parameter names in node order (their number is what matters), ``attrs`` maps
    attribute names to :data:`ATTR` kinds. A translation calls it like ``op(x, y, epsilon=eps, _outputs=2)`` and gets
    one value, or a tuple of ``_outputs`` values; the element types come from the fake implementation of the torch op."""

    param = onnx.defs.OpSchema.FormalParameter
    schema = onnx.defs.OpSchema(
        name,
        DOMAIN,
        VERSION,
        inputs=[param(n, f"I{i}") for i, n in enumerate(inputs)],
        outputs=[param(n, f"O{i}") for i, n in enumerate(outputs)],
        type_constraints=[(f"I{i}", TENSOR_TYPES, "") for i in range(len(inputs))]
        + [(f"O{i}", TENSOR_TYPES, "") for i in range(len(outputs))],
        attributes=[onnx.defs.OpSchema.Attribute(a, kind, "", required=False) for a, kind in (attrs or {}).items()],
    )
    return onnxscript.values.Op(_opset, name, schema)
