# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Load the Stable Diffusion 1.5 safety checker from its reference checkpoint."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from transformers import CLIPImageProcessor


@dataclass(frozen=True)
class Sd15SafetyHead:
    projection: np.ndarray
    special_care: np.ndarray
    special_thresholds: np.ndarray
    concepts: np.ndarray
    concept_thresholds: np.ndarray


def export_sd15_safety_encoder(checkpoint: Path, output: Path, processor_output: Path) -> Sd15SafetyHead:
    # Diffusers and Optimum are only needed by this packager, not the decoder builder.
    from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker  # noqa: PLC0415
    from optimum.exporters.onnx import export  # noqa: PLC0415
    from optimum.exporters.onnx.model_configs import CLIPVisionModelOnnxConfig  # noqa: PLC0415

    checker = (
        StableDiffusionSafetyChecker.from_pretrained(
            checkpoint / "safety_checker", use_safetensors=True, local_files_only=True
        )
        .float()
        .eval()
    )
    vision = checker.vision_model
    expected = (224, 14, 3, 1024, 24, 16, 768)
    if (
        vision.config.image_size,
        vision.config.patch_size,
        vision.config.num_channels,
        vision.config.hidden_size,
        vision.config.num_hidden_layers,
        vision.config.num_attention_heads,
        checker.config.projection_dim,
    ) != expected:
        raise ValueError("The checkpoint does not contain the supported Stable Diffusion 1.5 CLIP safety encoder.")
    processor = CLIPImageProcessor.from_pretrained(checkpoint / "feature_extractor", local_files_only=True)
    if not (
        processor.do_resize
        and processor.size == {"shortest_edge": 224}
        and processor.do_center_crop
        and processor.crop_size == {"height": 224, "width": 224}
        and processor.resample == 3
        and processor.do_rescale
        and processor.rescale_factor == 1 / 255
        and processor.do_normalize
        and processor.image_mean == [0.48145466, 0.4578275, 0.40821073]
        and processor.image_std == [0.26862954, 0.26130258, 0.27577711]
        and processor.do_convert_rgb
    ):
        raise ValueError("The safety checker requires the reference 224-pixel CLIP image preprocessing.")

    config = CLIPVisionModelOnnxConfig(vision.config, task="feature-extraction")
    export(vision, config, output, opset=18)
    processor.to_json_file(processor_output)

    def normalized_columns(weights):
        array = weights.detach().numpy()
        return (array / np.maximum(np.linalg.norm(array, axis=1, keepdims=True), 1e-12)).T.copy()

    return Sd15SafetyHead(
        checker.visual_projection.weight.detach().numpy().T.copy(),
        normalized_columns(checker.special_care_embeds),
        checker.special_care_embeds_weights.detach().numpy().copy(),
        normalized_columns(checker.concept_embeds),
        checker.concept_embeds_weights.detach().numpy().copy(),
    )
