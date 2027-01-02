# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Export pinned FLUX.2 components with PyTorch's ONNX exporter."""

import argparse
import math
import os
import tempfile
from pathlib import Path

import torch
from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline, Flux2Transformer2DModel
from diffusers.models.upsampling import Upsample2D
from diffusers.pipelines.flux2.pipeline_flux2 import format_input
from models.flux2_klein import dev_prompt_template_filename, validate_pinned_checkpoint, write_export_manifest
from onnxscript import FLOAT
from onnxscript import opset23 as op
from transformers import AutoProcessor, Mistral3ForConditionalGeneration, Qwen3ForCausalLM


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

    def forward(self, hidden_states, timestep, encoder_hidden_states, txt_ids, img_ids, guidance=None):
        return self.transformer(
            hidden_states=hidden_states,
            timestep=timestep,
            encoder_hidden_states=encoder_hidden_states,
            txt_ids=txt_ids,
            img_ids=img_ids,
            guidance=guidance,
            return_dict=False,
        )[0]


def dev_text_attention_bias(attention_mask):
    positions = torch.arange(attention_mask.shape[1], device=attention_mask.device)
    allowed = (positions[:, None] >= positions[None, :])[None, None] & attention_mask[:, None, None].bool()
    # Stock PyTorch's cuDNN SDPA uses a finite bias instead of -inf for boolean masks.
    # The denoiser consumes the resulting embeddings even for fully masked padding queries.
    return torch.where(allowed, 0.0, -65504.0).to(torch.bfloat16)


def dev_text_fp32_attention(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
):
    if attn_mask is None or dropout_p or is_causal or enable_gqa or query.shape[1] != key.shape[1]:
        raise ValueError("Expected additive inference mask and expanded key/value heads.")
    q, k, v = (op.Cast(tensor, to=FLOAT.dtype) for tensor in (query, key, value))
    scale = scale if scale is not None else 1.0 / math.sqrt(query.shape[-1])
    # Keep the scores and finite bias in FP32 until after softmax and value aggregation.
    scores = op.Mul(op.MatMul(q, op.Transpose(k, perm=[0, 1, 3, 2])), scale)
    logits = op.Add(scores, op.Cast(attn_mask, to=FLOAT.dtype))
    return op.CastLike(op.MatMul(op.Softmax(logits, axis=-1), v), query)


class Fp32Silu(torch.nn.Module):
    def forward(self, value):
        # PyTorch SiLU rounds once; exporting BF16 Sigmoid followed by Mul rounds twice.
        return torch.nn.functional.silu(value.float()).to(value.dtype)


class FlatLinear(torch.nn.Linear):
    def __init__(self, source):
        super().__init__(source.in_features, source.out_features, bias=source.bias is not None, device="meta")
        self.weight = source.weight
        self.bias = source.bias

    def forward(self, value):
        # A rank-two input exports as Gemm with transB, avoiding load-time transposes of the weights.
        projected = super().forward(value.reshape(-1, self.in_features))
        return projected.reshape(*value.shape[:-1], self.out_features)


class DevConditioning(torch.nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        self.encoder = Mistral3ForConditionalGeneration.from_pretrained(
            checkpoint / "text_encoder",
            dtype=torch.bfloat16,
            local_files_only=True,
            use_safetensors=True,
            attn_implementation="sdpa",
        ).model.language_model
        # Hidden state 30 is the input to layer 30, so subsequent layers are not part of this graph.
        self.encoder.layers = self.encoder.layers[:31]
        for layer in self.encoder.layers:
            layer.mlp.act_fn = Fp32Silu()
            for block in (layer.self_attn, layer.mlp):
                for name, child in tuple(block.named_children()):
                    if isinstance(child, torch.nn.Linear):
                        setattr(block, name, FlatLinear(child))

    def forward(self, input_ids, attention_mask):
        bias = dev_text_attention_bias(attention_mask)
        output = self.encoder(input_ids, attention_mask=bias, output_hidden_states=True, use_cache=False)
        return torch.cat([output.hidden_states[layer] for layer in (10, 20, 30)], dim=-1)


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


class Encoding(torch.nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        vae = AutoencoderKLFlux2.from_pretrained(
            checkpoint / "vae", torch_dtype=torch.bfloat16, local_files_only=True, use_safetensors=True
        )
        self.encoder = vae.encoder
        self.quant_conv = vae.quant_conv
        self.latent_channels = vae.config.latent_channels
        self.register_buffer("mean", vae.bn.running_mean.view(1, -1, 1, 1).clone())
        self.register_buffer("std", (vae.bn.running_var + vae.config.batch_norm_eps).sqrt().view(1, -1, 1, 1))

    def forward(self, pixels):
        moments = self.encoder(pixels)
        if self.quant_conv is not None:
            moments = self.quant_conv(moments)
        # The mode of the VAE posterior is the first half of its moments.
        packed = Flux2KleinPipeline._patchify_latents(moments[:, : self.latent_channels])
        return Flux2KleinPipeline._pack_latents((packed - self.mean) / self.std)


def export_component(
    model, args, names, output, directory, dynamic_shapes=None, *, optimize=True, custom_translation_table=None
):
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
        custom_translation_table=custom_translation_table,
    )


@torch.no_grad()
def export_components(checkpoint, destination, *, image_editing=False):
    variant = validate_pinned_checkpoint(checkpoint)
    if image_editing and variant.architecture != "flux2-klein-4b":
        raise ValueError("Image editing export requires distilled FLUX.2 Klein 4B.")
    dev = variant.architecture == "flux2-dev"
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / "components"
        staged.mkdir()
        export_component(
            DevConditioning(checkpoint) if dev else Conditioning(checkpoint),
            (torch.zeros((1, 512), dtype=torch.long), torch.ones((1, 512), dtype=torch.long)),
            ["input_ids", "attention_mask"],
            ("text_encoder", "encoder_hidden_states"),
            staged,
            optimize=False,
            custom_translation_table=(
                {torch.ops.aten.scaled_dot_product_attention.default: dev_text_fp32_attention} if dev else None
            ),
        )
        tokens = torch.export.Dim("image_tokens", min=256, max=8192 if image_editing else 4096)
        args = (
            torch.zeros((1, 256, 128), dtype=torch.bfloat16),
            torch.ones(1, dtype=torch.bfloat16),
            torch.zeros((1, 512, variant.conditioning_width), dtype=torch.bfloat16),
            torch.zeros((1, 512, 4), dtype=torch.long),
            torch.zeros((1, 256, 4), dtype=torch.long),
        )
        names = ["hidden_states", "timestep", "encoder_hidden_states", "txt_ids", "img_ids"]
        shapes = ({1: tokens}, None, None, None, {1: tokens})
        if dev:
            args += (torch.full((1,), 4.0, dtype=torch.float32),)
            names.append("guidance")
            shapes += (None,)
            processor = AutoProcessor.from_pretrained(checkpoint / "tokenizer", local_files_only=True)
            template = processor.apply_chat_template(format_input(["{prompt}"]), tokenize=False)
            (staged / dev_prompt_template_filename()).write_text(template[0], encoding="utf-8", newline="\n")
        export_component(
            Denoising(checkpoint),
            args,
            names,
            ("denoiser", "noise_prediction"),
            staged,
            shapes,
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
        if image_editing:
            export_component(
                Encoding(checkpoint),
                (torch.zeros((1, 3, 256, 320), dtype=torch.bfloat16),),
                ["pixels"],
                ("vae_encoder", "reference_latents"),
                staged,
                ({2: 16 * height, 3: 16 * width},),
            )
        write_export_manifest(staged, variant.revision)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        staged.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("components", type=Path)
    parser.add_argument("--image-editing", action="store_true", help="Include the reference encoder for Klein 4B.")
    args = parser.parse_args()
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    export_components(args.checkpoint, args.components, image_editing=args.image_editing)


if __name__ == "__main__":
    main()
