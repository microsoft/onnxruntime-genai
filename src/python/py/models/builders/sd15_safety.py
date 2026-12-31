# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Build the flag-only head for the Stable Diffusion 1.5 safety component."""

import numpy as np
import onnx_ir as ir

from .onnx_source import OnnxSourceModel


class Sd15SafetyCheckerModel(OnnxSourceModel):
    def __init__(self, source, head):
        super().__init__(
            source,
            extra_options={"filename": "safety_checker.onnx"},
            value_shapes={"pixel_values": [1, 3, 224, 224], "pooler_output": [1, 1024]},
        )
        self.graph.outputs.clear()
        fp32 = ir.DataType.FLOAT
        embedding = [1, 768]
        self.make_initializer(head.projection, "checker/projection")
        self.make_node(
            "MatMul",
            inputs=["pooler_output", "checker/projection"],
            outputs=["checker/image_embedding"],
            name="checker/visual_projection",
        )
        self.make_value("checker/image_embedding", fp32, embedding)
        self.make_initializer(np.array([-1], dtype=np.int64), "checker/last_axis")
        self.make_initializer(np.array(1e-12, dtype=np.float32), "checker/min_norm")
        self.make_reduce_l2(
            "checker/norm", ["checker/image_embedding", "checker/last_axis"], fp32, [1, 1], keepdims=True
        )
        self.make_clip("checker/clamp_norm", ["checker/norm/output_0", "checker/min_norm"], fp32, [1, 1])
        self.make_div("checker/normalize", ["checker/image_embedding", "checker/clamp_norm/output_0"], fp32, embedding)
        for value, name in ((1000, "millis"), (0.01, "adjustment"), (0, "zero")):
            self.make_initializer(np.array(value, dtype=np.float32), f"checker/{name}")

        special = self.make_margin("special", head.special_care, head.special_thresholds)
        self.make_flag("checker/special_flag", special, "checker/special_care")
        self.make_cast("checker/special_scale", "checker/special_care", fp32, [1])
        self.make_mul("checker/special_adjustment", ["checker/special_scale/output_0", "checker/adjustment"], fp32, [1])
        concepts = self.make_margin("concept", head.concepts, head.concept_thresholds)
        self.make_add("checker/adjusted_margin", [concepts, "checker/special_adjustment/output_0"], fp32, [1])
        self.make_flag("checker/concept_flag", "checker/adjusted_margin/output_0", "has_nsfw_concepts")
        self.graph.outputs.append(self.values["has_nsfw_concepts"])

    def make_margin(self, group, weights, thresholds):
        fp32 = ir.DataType.FLOAT
        name = f"checker/{group}"
        self.make_initializer(weights, f"{name}/weights")
        self.make_initializer(thresholds, f"{name}/thresholds")
        self.make_node(
            "MatMul",
            inputs=["checker/normalize/output_0", f"{name}/weights"],
            outputs=[f"{name}/similarity"],
            name=f"{name}/cosine",
        )
        self.make_value(f"{name}/similarity", fp32, [1, thresholds.size])
        self.make_sub(f"{name}/margins", [f"{name}/similarity", f"{name}/thresholds"], fp32, [1, thresholds.size])
        output = f"{name}/max_margin"
        self.make_node(
            "ReduceMax",
            inputs=[f"{name}/margins/output_0", "checker/last_axis"],
            outputs=[output],
            name=f"{name}/reduce",
            keepdims=0,
        )
        self.make_value(output, fp32, [1])
        return output

    def make_flag(self, name, margin, output):
        # The reference's Python forward rounds to three decimals before its strict positive comparison.
        self.make_mul(f"{name}/scale", [margin, "checker/millis"], ir.DataType.FLOAT, [1])
        self.make_node("Round", inputs=[f"{name}/scale/output_0"], outputs=[f"{name}/rounded"], name=f"{name}/round")
        self.make_value(f"{name}/rounded", ir.DataType.FLOAT, [1])
        self.make_node("Greater", inputs=[f"{name}/rounded", "checker/zero"], outputs=[output], name=name)
        self.make_value(output, ir.DataType.BOOL, [1])
