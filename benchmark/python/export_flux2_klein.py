# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Export the pinned FLUX.2 Klein components with PyTorch's ONNX exporter."""

import argparse
import os
import tempfile
from pathlib import Path

import torch
from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline, Flux2Transformer2DModel
from diffusers.models.upsampling import Upsample2D
from models.flux2_klein import validate_pinned_checkpoint, write_export_manifest
from transformers import Qwen3ForCausalLM


class Conditioning(torch.nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        self.encoder = Qwen3ForCausalLM.from_pretrained(
            checkpoint / "text_encoder",
            dtype=torch.bfloat16,
            local_files_only=True,
            use_safetensors=True,
            attn_implementation="sdpa",
        ).model

    def forward(self, input_ids, attention_mask):
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        allowed = (positions[:, None] >= positions[None, :])[None, None] & attention_mask[:, None, None].bool()
        # Preserve causal attention for padded query positions, which also feed the denoiser.
        output = self.encoder(
            input_ids, attention_mask={"full_attention": allowed}, output_hidden_states=True, use_cache=False
        )
        return torch.cat([output.hidden_states[layer] for layer in (9, 18, 27)], dim=-1)


class Denoising(torch.nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        self.transformer = Flux2Transformer2DModel.from_pretrained(
            checkpoint / "transformer", torch_dtype=torch.bfloat16, local_files_only=True, use_safetensors=True
        )

    def forward(self, hidden_states, timestep, encoder_hidden_states, txt_ids, img_ids):
        return self.transformer(
            hidden_states=hidden_states,
            timestep=timestep,
            encoder_hidden_states=encoder_hidden_states,
            txt_ids=txt_ids,
            img_ids=img_ids,
            return_dict=False,
        )[0]


class Fp32ResizeUpsample(torch.nn.Module):
    def __init__(self, source: Upsample2D):
        super().__init__()
        if (
            not isinstance(source, Upsample2D)
            or not source.interpolate
            or source.norm is not None
            or source.use_conv_transpose
            or not source.use_conv
            or source.name != "conv"
        ):
            raise ValueError("Expected the pinned Klein VAE's nearest-neighbor upsampler followed by convolution.")
        self.conv = source.conv

    def forward(self, hidden_states):
        # The standalone CUDA plugin does not support BF16 Resize.
        resized = torch.nn.functional.interpolate(hidden_states.float(), scale_factor=2.0, mode="nearest")
        return self.conv(resized.to(hidden_states.dtype))


class Decoding(torch.nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        vae = AutoencoderKLFlux2.from_pretrained(
            checkpoint / "vae", torch_dtype=torch.bfloat16, local_files_only=True, use_safetensors=True
        )
        self.register_buffer("mean", vae.bn.running_mean.view(1, -1, 1, 1).clone())
        self.register_buffer("std", (vae.bn.running_var + vae.config.batch_norm_eps).sqrt().view(1, -1, 1, 1))
        upsamplers = [block.upsamplers for block in vae.decoder.up_blocks if block.upsamplers is not None]
        if len(upsamplers) != 3 or any(len(layers) != 1 for layers in upsamplers):
            raise ValueError("Expected three nearest-neighbor upsamplers in the pinned Klein VAE decoder.")
        for layers in upsamplers:
            layers[0] = Fp32ResizeUpsample(layers[0])
        self.vae = vae

    def forward(self, latent_sample):
        normalized = latent_sample.permute(0, 3, 1, 2) * self.std + self.mean
        return self.vae.decode(Flux2KleinPipeline._unpatchify_latents(normalized), return_dict=False)[0].float()


def export_component(model, args, names, output, directory, dynamic_shapes=None, *, optimize=True):
    role, output_name = output
    torch.onnx.export(
        model.eval(),
        args,
        directory / f"{role}.onnx",
        input_names=names,
        output_names=[output_name],
        dynamo=True,
        opset_version=23,
        external_data=True,
        dynamic_shapes=dynamic_shapes,
        optimize=optimize,
    )


@torch.no_grad()
def export_components(checkpoint, destination):
    variant = validate_pinned_checkpoint(checkpoint)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / "components"
        staged.mkdir()
        export_component(
            Conditioning(checkpoint),
            (torch.zeros((1, 512), dtype=torch.long), torch.ones((1, 512), dtype=torch.long)),
            ["input_ids", "attention_mask"],
            ("text_encoder", "encoder_hidden_states"),
            staged,
            optimize=False,
        )
        tokens = torch.export.Dim("image_tokens", min=256, max=4096)
        export_component(
            Denoising(checkpoint),
            (
                torch.zeros((1, 256, 128), dtype=torch.bfloat16),
                torch.ones(1, dtype=torch.bfloat16),
                torch.zeros((1, 512, variant.conditioning_width), dtype=torch.bfloat16),
                torch.zeros((1, 512, 4), dtype=torch.long),
                torch.zeros((1, 256, 4), dtype=torch.long),
            ),
            ["hidden_states", "timestep", "encoder_hidden_states", "txt_ids", "img_ids"],
            ("denoiser", "noise_prediction"),
            staged,
            ({1: tokens}, None, None, None, {1: tokens}),
        )
        height = torch.export.Dim("tile_height", min=16, max=64)
        width = torch.export.Dim("tile_width", min=16, max=64)
        export_component(
            Decoding(checkpoint),
            (torch.zeros((1, 16, 20, 128), dtype=torch.bfloat16),),
            ["latent_sample"],
            ("vae_decoder", "decoded"),
            staged,
            ({1: height, 2: width},),
        )
        write_export_manifest(staged, variant.revision)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        staged.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("components", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    export_components(args.checkpoint, args.components)


if __name__ == "__main__":
    main()
