# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.  See License.txt in the project root for
# license information.
# --------------------------------------------------------------------------
import torch

from .base import Model


class OLMoModel(Model):
    def __init__(self, config, io_dtype, onnx_dtype, ep, cache_dir, extra_options):
        self.clip_qkv = getattr(config, "clip_qkv", None)
        super().__init__(config, io_dtype, onnx_dtype, ep, cache_dir, extra_options)

    def make_layernorm(self, layer_id, layernorm, skip, simple, location):
        layernorm.weight = torch.ones(self.hidden_size)
        layernorm.bias = torch.zeros(self.hidden_size)
        super().make_layernorm(layer_id, layernorm, skip, simple, location)

    def is_packed_attn_supported(self):
        # A fused Attention op does not expose Q/K/V between projection and attention.
        return self.clip_qkv is None and super().is_packed_attn_supported()

    def make_attention_input_proj(self, layer_id, attention, root_input, **kwargs):
        if self.clip_qkv is None:
            return super().make_attention_input_proj(layer_id, attention, root_input, **kwargs)

        # A packed projection only writes q_path. Packing can differ between layers.
        self.attention_attrs["k_path"] = self.attention_attrs["v_path"] = ""
        super().make_attention_input_proj(layer_id, attention, root_input, **kwargs)

        # OLMo clips the projected values before applying rotary embeddings.
        constants = f"/model/constants/{self.to_str_dtype(self.io_dtype)}"
        for key in ("q_path", "k_path", "v_path"):
            projection = self.attention_attrs[key]
            if not projection:
                continue
            name = f"/model/layers.{layer_id}/attn/{key}/Clip"
            self.make_clip(
                name,
                [projection, f"{constants}/{-self.clip_qkv}", f"{constants}/{self.clip_qkv}"],
                dtype=self.io_dtype,
                shape=self.values[projection].shape,
            )
            self.attention_attrs[key] = f"{name}/output_0"
