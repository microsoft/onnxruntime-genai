# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Generate fixed-latent SD 1.5 RGB images and optional component parity fixtures."""

import argparse
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL, PNDMScheduler, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer


def pndm_update_inputs(scheduler, timestep, latents, predictions, guidance):
    i = scheduler.counter
    correction = i == 1
    stride = scheduler.config.num_train_timesteps // scheduler.num_inference_steps
    current = int(timestep) + (stride if correction else 0)
    previous = current - stride
    alpha = scheduler.alphas_cumprod[current]
    alpha_prev = scheduler.alphas_cumprod[previous] if previous >= 0 else scheduler.final_alpha_cumprod
    sample_scale = (alpha_prev / alpha).sqrt()
    denominator = alpha * (1 - alpha_prev).sqrt() + (alpha * (1 - alpha) * alpha_prev).sqrt()
    prediction_scale = (alpha - alpha_prev) / denominator
    weights = (
        (1, 0, 0, 0),
        (0.5, 0.5, 0, 0),
        (1.5, -0.5, 0, 0),
        (23 / 12, -16 / 12, 5 / 12, 0),
        (55 / 24, -59 / 24, 37 / 24, -9 / 24),
    )[min(i, 4)]
    history = list(reversed(scheduler.ets[-3:]))
    history.extend([torch.zeros_like(latents)] * (3 - len(history)))
    return {
        "sample": (scheduler.cur_sample if correction else latents).numpy(),
        "predictions": predictions.numpy(),
        **{f"history_{j}": tensor.numpy() for j, tensor in enumerate(history)},
        "parameters": np.array([sample_scale, *(prediction_scale * w for w in weights), guidance], dtype=np.float32),
    }


@torch.inference_mode()
def write_references(snapshot: Path, output: Path, component_fixtures: bool):
    tokenizer = CLIPTokenizer.from_pretrained(snapshot / "tokenizer", local_files_only=True)
    encoder = CLIPTextModel.from_pretrained(snapshot / "text_encoder", local_files_only=True).eval()
    unet = UNet2DConditionModel.from_pretrained(snapshot / "unet", local_files_only=True).eval()
    vae = AutoencoderKL.from_pretrained(snapshot / "vae", local_files_only=True).eval()
    scheduler = PNDMScheduler.from_pretrained(snapshot / "scheduler", local_files_only=True)
    output.mkdir(parents=True, exist_ok=True)
    for width, height in ((320, 256), (512, 512)):
        fixture_dir = output / f"sd15-{width}x{height}"
        if component_fixtures:
            fixture_dir.mkdir(exist_ok=True)
        ids = tokenizer(
            ["watermark" if width == 320 else "", "sunlight on a stone bridge, soft morning fog"],
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="pt",
        ).input_ids
        encoded = encoder(ids)
        conditioning = encoded.last_hidden_state
        if component_fixtures:
            np.savez(fixture_dir / "text_encoder.inputs.npz", input_ids=ids.numpy())
            np.savez(
                fixture_dir / "text_encoder.reference.npz",
                last_hidden_state=conditioning.numpy(),
                pooler_output=encoded.pooler_output.numpy(),
            )
        shape = (1, 4, height // 8, width // 8)
        values = (np.arange(np.prod(shape), dtype=np.int32) * 17 + 31) % 251 - 125
        latents = torch.from_numpy(values.astype(np.float32).reshape(shape) / 32.0)
        scheduler.set_timesteps(5)
        guidance = 7.5
        for i, timestep in enumerate(scheduler.timesteps):
            batch = torch.cat((latents, latents))
            prediction_batch = unet(batch, timestep, encoder_hidden_states=conditioning).sample
            if component_fixtures and i == 0:
                np.savez(
                    fixture_dir / "unet.inputs.npz",
                    sample=batch.numpy(),
                    timestep=timestep.numpy().astype(np.float32),
                    encoder_hidden_states=conditioning.numpy(),
                )
                np.savez(fixture_dir / "unet.reference.npz", out_sample=prediction_batch.numpy())
            if component_fixtures:
                np.savez(
                    fixture_dir / f"scheduler_step_{i}.inputs.npz",
                    **pndm_update_inputs(scheduler, timestep, latents, prediction_batch, guidance),
                )
            unconditional, conditional = prediction_batch.chunk(2)
            prediction = unconditional + guidance * (conditional - unconditional)
            latents = scheduler.step(prediction, timestep, latents).prev_sample
            if component_fixtures:
                np.savez(
                    fixture_dir / f"scheduler_step_{i}.reference.npz",
                    next_sample=latents.numpy(),
                    guided_prediction=prediction.numpy(),
                    unet_input=torch.cat((latents, latents)).numpy(),
                    vae_input=(latents / vae.config.scaling_factor).numpy(),
                )
        scaled_latents = latents / vae.config.scaling_factor
        image = vae.decode(scaled_latents).sample
        if component_fixtures:
            np.savez(fixture_dir / "vae_decoder.inputs.npz", latent_sample=scaled_latents.numpy())
            np.savez(fixture_dir / "vae_decoder.reference.npz", sample=image.numpy())
        rgb = image.permute(0, 2, 3, 1).mul(0.5).add(0.5).clamp(0, 1).mul(255).add(0.5).floor()
        rgb.to(torch.uint8).numpy().tofile(output / f"sd15-{width}x{height}.rgb")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="Local pinned Stable Diffusion 1.5 checkpoint.")
    parser.add_argument("output", type=Path, help="Directory for packed RGB8 test fixtures.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--component-fixtures", action="store_true", help="Also write FP32 component I/O fixtures.")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive.")
    torch.set_num_threads(args.threads)
    write_references(args.snapshot, args.output, args.component_fixtures)


if __name__ == "__main__":
    main()
