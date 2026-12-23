# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import json
from pathlib import Path
from types import SimpleNamespace

from safetensors.torch import load_file
from transformers.utils.hub import cached_file

from .base import TensorModule


def load_florence2_image_config(source, **kwargs):
    path = cached_file(source, "preprocessor_config.json", **kwargs)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_florence2_weights(source, text, vision, **kwargs):
    """Load the original Microsoft Florence-2 checkpoint without executing Hub model code."""
    path = cached_file(source, "model.safetensors", **kwargs)
    weights = load_file(path)
    if "language_model.model.shared.weight" not in weights or "vision_tower.convs.0.proj.weight" not in weights:
        raise ValueError("Expected a Microsoft Florence-2 checkpoint with DaViT and BART weights.")

    def module(name):
        return TensorModule(weights[f"{name}.weight"], weights.get(f"{name}.bias"))

    def attention(name):
        return SimpleNamespace(
            q_proj=module(f"{name}.q_proj"),
            k_proj=module(f"{name}.k_proj"),
            v_proj=module(f"{name}.v_proj"),
            o_proj=module(f"{name}.out_proj"),
        )

    def text_layer(name, decoder):
        return SimpleNamespace(
            self_attn=attention(f"{name}.self_attn"),
            self_attn_norm=module(f"{name}.self_attn_layer_norm"),
            cross_attn=attention(f"{name}.encoder_attn") if decoder else None,
            cross_attn_norm=module(f"{name}.encoder_attn_layer_norm") if decoder else None,
            mlp=SimpleNamespace(fc1=module(f"{name}.fc1"), fc2=module(f"{name}.fc2")),
            mlp_norm=module(f"{name}.final_layer_norm"),
        )

    def text_stack(kind, count):
        name = f"language_model.model.{kind}"
        return SimpleNamespace(
            positions=module(f"{name}.embed_positions"),
            embedding_norm=module(f"{name}.layernorm_embedding"),
            layers=[text_layer(f"{name}.layers.{i}", kind == "decoder") for i in range(count)],
        )

    def vision_block(name, kind):
        attn = f"{name}.{kind}"
        return SimpleNamespace(
            conv1=module(f"{name}.conv1.fn.dw"),
            conv2=module(f"{name}.conv2.fn.dw"),
            attn_norm=module(f"{attn}.norm"),
            attn=SimpleNamespace(qkv=module(f"{attn}.fn.qkv"), o_proj=module(f"{attn}.fn.proj")),
            mlp_norm=module(f"{name}.ffn.norm"),
            mlp=SimpleNamespace(fc1=module(f"{name}.ffn.fn.net.fc1"), fc2=module(f"{name}.ffn.fn.net.fc2")),
        )

    def vision_stage(index, depth):
        patch = f"vision_tower.convs.{index}"
        blocks = []
        for i in range(depth):
            name = f"vision_tower.blocks.{index}.{i}"
            blocks.append(
                (
                    vision_block(f"{name}.spatial_block", "window_attn"),
                    vision_block(f"{name}.channel_block", "channel_attn"),
                )
            )
        return SimpleNamespace(patch_conv=module(f"{patch}.proj"), patch_norm=module(f"{patch}.norm"), blocks=blocks)

    return SimpleNamespace(
        token_embeddings=module("language_model.model.shared"),
        logits_bias=weights["language_model.final_logits_bias"],
        encoder=text_stack("encoder", text.encoder_layers),
        decoder=text_stack("decoder", text.decoder_layers),
        vision=SimpleNamespace(
            stages=[vision_stage(i, depth) for i, depth in enumerate(vision.depths)],
            columns=weights["image_pos_embed.column_embeddings.weight"],
            rows=weights["image_pos_embed.row_embeddings.weight"],
            frame_positions=weights["visual_temporal_embed.pos_idx_to_embed"],
            projection=weights["image_projection"],
            projection_norm=module("image_proj_norm"),
        ),
    )
