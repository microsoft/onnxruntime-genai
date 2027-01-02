# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Generate fixed-latent FLUX.3 Image Klein CUDA fixtures with pinned Diffusers."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler
from diffusers.modular_pipelines.flux3.before_denoise import Flux3TextRoPEInputsStep, _prepare_image_ids
from diffusers.modular_pipelines.flux3.decoders import Flux3DecodeStep
from diffusers.modular_pipelines.flux3.encoders import Flux3TextEncoderStep
from export_flux3_image_klein import load_qwen, load_transformer
from models.flux3_image_klein import prompt_tokenizer, validate_checkpoint


def cases():
    short = "Sunlight on a stone bridge, with soft morning fog above the river and willows on both banks."
    long = (
        "A small red rowboat moored beside a weathered wooden pier at dawn. The lake is still, with fog resting "
        "close to the water. Three pine trees frame the left edge, and low mountains on the far shore catch the "
        "first amber sunlight. Use a horizontal composition with the boat in the lower right and restrained colors. "
        "Include ripples under the pier, a pale blue sky, and a loose coil of wet rope on the dock in the foreground."
    )
    return ((256, 256, 16, short), (320, 256, 8, long), (1024, 1024, 16, short))


@torch.inference_mode()
def write_references(checkpoint, destination, device):
    validate_checkpoint(checkpoint)
    tokenizer = prompt_tokenizer(checkpoint)
    processor = SimpleNamespace(tokenizer=tokenizer, apply_chat_template=tokenizer.apply_chat_template)
    text = load_qwen(checkpoint).eval().to(device)
    denoiser = load_transformer(checkpoint).eval().to(device)
    vae = (
        AutoencoderKLFlux2.from_pretrained(
            checkpoint / "vae", torch_dtype=torch.bfloat16, local_files_only=True, use_safetensors=True
        )
        .eval()
        .to(device)
    )
    scheduler = FlowMatchEulerDiscreteScheduler(shift=6.93)
    destination.mkdir(parents=True, exist_ok=True)
    for width, height, steps, caption in cases():
        shape = (1, 128, height // 16, width // 16)
        initial = torch.randn(shape, generator=torch.Generator().manual_seed(42), dtype=torch.float32)
        hidden = initial.to(device=device, dtype=torch.bfloat16).flatten(2).transpose(1, 2)
        embeds = Flux3TextEncoderStep._get_qwen3_vl_prompt_embeds(text, processor, caption, device)
        txt_ids = Flux3TextRoPEInputsStep._prepare_text_ids(embeds).to(device)
        img_ids = _prepare_image_ids(height // 16, width // 16, 0.5).to(device)
        scheduler.set_timesteps(sigmas=np.linspace(1.0, 1.0 / steps, steps), device=device)
        for i, t in enumerate(scheduler.timesteps):
            next_t = scheduler.timesteps[i + 1] if i + 1 < steps else torch.zeros_like(t)
            output = denoiser(
                hidden_states=hidden,
                encoder_hidden_states=embeds,
                timestep=(t / 1000).reshape(1).to(hidden.dtype),
                target_timestep=(next_t / 1000).reshape(1).to(hidden.dtype),
                txt_ids=txt_ids,
                img_ids=img_ids,
                return_dict=False,
            )[0]
            hidden = scheduler.step(output, t, hidden, return_dict=False)[0]
        latents = hidden.transpose(1, 2).reshape(shape)
        mean = vae.bn.running_mean.view(1, -1, 1, 1)
        std = (vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).sqrt()
        latents = Flux3DecodeStep._unpatchify_latents(latents * std + mean)
        decoded = vae.decode(latents, return_dict=False)[0].float()
        pixels = (decoded.permute(0, 2, 3, 1) / 2 + 0.5).clamp(0, 1)
        prefix = destination / f"flux3-{width}x{height}"
        initial.numpy().astype("<f4", copy=False).tofile(prefix.with_suffix(".latents"))
        np.rint(pixels.cpu().numpy() * 255).astype(np.uint8).tofile(prefix.with_suffix(".rgb"))
        print(f"{prefix.name}: {embeds.shape[1]} text tokens, {steps} steps", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    write_references(args.checkpoint, args.output, args.device)


if __name__ == "__main__":
    main()
