# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Generate fixed-latent FLUX.2 image fixtures with Diffusers."""

import argparse
from pathlib import Path

import numpy as np
import torch
from diffusers import Flux2KleinPipeline, Flux2Pipeline
from models.flux2_klein import validate_pinned_checkpoint
from PIL import Image, ImageDraw
from torch.nn.attention import SDPBackend, sdpa_kernel


@torch.inference_mode()
def write_references(snapshot: Path, destination: Path, device: str, *, image_editing=False) -> None:
    variant = validate_pinned_checkpoint(snapshot)
    if image_editing and variant.architecture != "flux2-klein-4b":
        raise ValueError("Image editing references require distilled FLUX.2 Klein 4B.")
    dev = variant.architecture == "flux2-dev"
    if dev and (
        torch.device(device).type != "cuda" or not torch.cuda.is_available() or torch.backends.cudnn.version() is None
    ):
        raise ValueError("FLUX.2 dev reference generation requires CUDA with cuDNN SDPA.")
    pipeline = Flux2Pipeline if dev else Flux2KleinPipeline
    pipe = pipeline.from_pretrained(snapshot, torch_dtype=torch.bfloat16, local_files_only=True, use_safetensors=True)
    if (
        (not dev and not pipe.config.is_distilled)
        or pipe.transformer.config.in_channels != 128
        or pipe.transformer.config.joint_attention_dim != variant.conditioning_width
    ):
        raise ValueError(f"Unexpected pipeline configuration for {variant.architecture}.")
    if dev:
        pipe.text_encoder.set_attn_implementation("sdpa")
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    cases = (
        (256, "Sunlight on a stone bridge, soft morning fog."),
        (
            320,
            (
                "A small red rowboat moored beside a weathered wooden pier at dawn. The lake is still, with fog resting "
                "close to the water. Three pine trees frame the left edge, and low mountains on the far shore catch the "
                "first amber sunlight. Use a horizontal composition with the boat in the lower right and restrained colors."
            ),
        ),
    )
    if dev:
        cases += ((1024, "A stone bridge at dawn"),)
    reference = None
    if image_editing:
        reference = Image.new("RGB", (320, 256), (225, 217, 197))
        draw = ImageDraw.Draw(reference)
        draw.rectangle((0, 170, 319, 255), fill=(96, 77, 58))
        draw.ellipse((96, 80, 224, 195), fill=(184, 48, 38))
        cases = ((256, "Make the red ball blue. Keep the background and composition unchanged."),)
    scale = 2 * pipe.vae_scale_factor
    for width, prompt in cases:
        height = 320 if image_editing else (1024 if width == 1024 else 256)
        explicit_dev = dev and width == 320
        generator = torch.Generator(device="cpu").manual_seed(42)
        shape = (1, 128, height // scale, width // scale)
        initial = torch.randn(shape, generator=generator, dtype=torch.float32)
        conditioning = {"prompt": prompt}
        if dev:
            # Only text attention needs the pinned finite-mask semantics.
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                prompt_embeds, _ = pipe.encode_prompt(prompt)
            conditioning = {"prompt_embeds": prompt_embeds}
        if reference is not None:
            conditioning["image"] = reference
        pixels = pipe(
            **conditioning,
            width=width,
            height=height,
            latents=initial,
            guidance_scale=(3.0 if explicit_dev else 4.0) if dev else 1.0,
            num_inference_steps=(28 if explicit_dev else 50) if dev else 4,
            output_type="np",
        ).images
        destination.mkdir(parents=True, exist_ok=True)
        name = "klein-edit" if image_editing else ("dev" if dev else "klein")
        prefix = destination / f"{name}-{width}x{height}"
        initial.numpy().astype("<f4", copy=False).tofile(prefix.with_suffix(".latents"))
        np.rint(pixels * 255).astype(np.uint8).tofile(prefix.with_suffix(".rgb"))
        if reference is not None:
            np.asarray(reference).tofile(prefix.with_suffix(".reference"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--image-editing", action="store_true", help="Generate the fixed-latent Klein 4B edit fixture.")
    args = parser.parse_args()
    write_references(args.snapshot, args.output, args.device, image_editing=args.image_editing)


if __name__ == "__main__":
    main()
