# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Export the pinned FLUX.3 Image Klein text-to-image components."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import onnx
import torch
from diffusers import Flux3Transformer2DModel
from export_flux2_klein import Decoding, FlatLinear, Fp32Silu, export_component
from models.flux2_klein import export_manifest
from models.flux3_image_klein import checkpoint_revision, validate_checkpoint
from onnxscript import FLOAT
from onnxscript import opset23 as op
from transformers import Qwen3VLForConditionalGeneration


def load_qwen(checkpoint):
    return Qwen3VLForConditionalGeneration.from_pretrained(
        checkpoint / "text_encoder",
        dtype=torch.bfloat16,
        local_files_only=True,
        use_safetensors=True,
        attn_implementation="sdpa",
    )


def load_transformer(checkpoint):
    return Flux3Transformer2DModel.from_pretrained(
        checkpoint / "transformer", torch_dtype=torch.bfloat16, local_files_only=True, use_safetensors=True
    )


def flatten_linears(module):
    for name, child in tuple(module.named_children()):
        if isinstance(child, torch.nn.Linear):
            setattr(module, name, FlatLinear(child))
        else:
            flatten_linears(child)


class QwenRmsNorm(torch.nn.Module):
    def __init__(self, source):
        super().__init__()
        self.weight = source.weight
        self.eps = source.variance_epsilon

    def forward(self, value):
        normalized = torch.nn.functional.rms_norm(value.float(), self.weight.shape, eps=self.eps)
        # Qwen rounds the normalized value to BF16 before applying the learned weight.
        return self.weight * normalized.to(value.dtype)


class Conditioning(torch.nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        self.encoder = load_qwen(checkpoint).model.language_model
        self.encoder.layers = self.encoder.layers[:32]
        flatten_linears(self.encoder)
        rotary = self.encoder.rotary_emb
        if rotary.rope_type != "default" or rotary.attention_scaling != 1.0:
            raise ValueError("Expected the pinned Qwen3-VL rotary embedding.")
        for layer in self.encoder.layers:
            layer.mlp.act_fn = Fp32Silu()
            layer.input_layernorm = QwenRmsNorm(layer.input_layernorm)
            layer.post_attention_layernorm = QwenRmsNorm(layer.post_attention_layernorm)
            layer.self_attn.q_norm = QwenRmsNorm(layer.self_attn.q_norm)
            layer.self_attn.k_norm = QwenRmsNorm(layer.self_attn.k_norm)

    def forward(self, input_ids, attention_mask):
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        allowed = (positions[:, None] >= positions[None, :])[None, None] & attention_mask[:, None, None].bool()
        rope_positions = positions[None].masked_fill(attention_mask == 0, 1)
        hidden = self.encoder.embed_tokens(input_ids)
        # All three Qwen3-VL RoPE axes share one position in the text-only path.
        phases = rope_positions.unsqueeze(-1).float() * self.encoder.rotary_emb.inv_freq.float()
        phases = torch.cat((phases, phases), dim=-1)
        rope = phases.cos().to(hidden.dtype), phases.sin().to(hidden.dtype)
        taps = []
        for index, layer in enumerate(self.encoder.layers, 1):
            hidden = layer(hidden, attention_mask=allowed, position_embeddings=rope)
            if index % 4 == 0:
                taps.append(hidden)
        return torch.cat(taps, dim=-1)


class Denoising(torch.nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        self.transformer = load_transformer(checkpoint)
        flatten_linears(self.transformer)

    def forward(self, hidden_states, timestep, target_timestep, encoder_hidden_states, txt_ids, img_ids):
        return self.transformer(
            hidden_states=hidden_states,
            timestep=timestep,
            target_timestep=target_timestep,
            encoder_hidden_states=encoder_hidden_states,
            txt_ids=txt_ids,
            img_ids=img_ids,
            return_dict=False,
        )[0]


def attention(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
):
    if dropout_p or (attn_mask is not None and is_causal):
        raise ValueError("Expected inference-only scaled dot-product attention.")
    result, _, _, _ = op.Attention(
        query, key, value, attn_mask, is_causal=int(is_causal), scale=scale, softmax_precision=FLOAT.dtype
    )
    return result


def silu(value):
    fp32 = op.Cast(value, to=FLOAT.dtype)
    return op.CastLike(op.Mul(fp32, op.Sigmoid(fp32)), value)


def split_equal(self, split_size: int, dim: int = 0):
    # The default SplitToSequence lowering does not support BF16.
    extent = self.shape[dim]
    if not isinstance(extent, int) or extent % split_size:
        raise ValueError("Expected an evenly divisible static FLUX.3 split axis.")
    return op.Split(self, num_outputs=extent // split_size, axis=dim)


def split_streams(self, split_sizes, dim: int = 0):
    if len(split_sizes) != 2:
        raise ValueError("Expected the FLUX.3 text and image stream sizes.")
    boundary = op.Reshape(split_sizes[0], [1])
    end = op.Reshape(op.Add(*split_sizes), [1])
    return op.Slice(self, [0], boundary, [dim]), op.Slice(self, boundary, end, [dim])


@torch.no_grad()
def export_components(checkpoint, destination):
    validate_checkpoint(checkpoint)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / "components"
        staged.mkdir()
        text = torch.export.Dim("text_tokens", min=80, max=8192)
        image = torch.export.Dim("image_tokens", min=256, max=4096)
        sdpa = {torch.ops.aten.scaled_dot_product_attention.default: attention}
        export_component(
            Conditioning(checkpoint),
            (torch.zeros((1, 80), dtype=torch.long), torch.ones((1, 80), dtype=torch.long)),
            ["input_ids", "attention_mask"],
            ("text_encoder", "encoder_hidden_states"),
            staged,
            ({1: text}, {1: text}),
            optimize=False,
            custom_translation_table=sdpa,
        )
        export_component(
            Denoising(checkpoint),
            (
                torch.zeros((1, 320, 128), dtype=torch.bfloat16),
                torch.ones(1, dtype=torch.bfloat16),
                torch.zeros(1, dtype=torch.bfloat16),
                torch.zeros((1, 80, 20480), dtype=torch.bfloat16),
                torch.zeros((80, 4), dtype=torch.float32),
                torch.zeros((320, 4), dtype=torch.float32),
            ),
            ["hidden_states", "timestep", "target_timestep", "encoder_hidden_states", "txt_ids", "img_ids"],
            ("denoiser", "noise_prediction"),
            staged,
            ({1: image}, None, None, {1: text}, {0: text}, {0: image}),
            optimize=False,
            custom_translation_table={
                **sdpa,
                torch.ops.aten.silu.default: silu,
                torch.ops.aten.split.Tensor: split_equal,
                torch.ops.aten.split_with_sizes.default: split_streams,
            },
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
        for role in ("text_encoder", "denoiser", "vae_decoder"):
            onnx.checker.check_model(str(staged / f"{role}.onnx"), full_check=True)
        manifest = export_manifest(staged, checkpoint_revision())
        (staged / "flux3_export.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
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
