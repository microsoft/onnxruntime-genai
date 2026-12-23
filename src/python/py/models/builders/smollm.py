# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.  See License.txt in the project root for
# license information.
# --------------------------------------------------------------------------
from .llama import LlamaModel


class SmolLM3Model(LlamaModel):
    def __init__(self, config, io_dtype, onnx_dtype, ep, cache_dir, extra_options):
        super().__init__(config, io_dtype, onnx_dtype, ep, cache_dir, extra_options)
        self.layer_types = config.layer_types
        self.no_rope_layers = config.no_rope_layers

    def make_attention(self, layer_id, attention, root_input, **kwargs):
        # SmolLM3 uses per-layer conditional RoPE and Sliding Window Attention.
        # So, we temporarily modify the model's attributes before calling the
        # base `make_attention` method, then restore them immediately after.
        original_rope = self.attention_attrs["rope"]
        original_use_rope = self.attention_attrs["use_rope_in_attn"]
        original_window_size = self.window_size

        # NoPE layers (no_rope_layers[layer_id] == 0) must skip RoPE entirely. Turning off only
        # `use_rope_in_attn` would make the base builder emit standalone RotaryEmbedding ops instead.
        if not self.no_rope_layers[layer_id]:
            self.attention_attrs["rope"] = False
            self.attention_attrs["use_rope_in_attn"] = False

        # Set the sliding window size for the current layer.
        assert self.layer_types[layer_id] in {"sliding_attention", "full_attention"}
        if self.layer_types[layer_id] == "full_attention":
            self.window_size = -1

        # Call the original `make_attention` with the temporarily-modified settings.
        super().make_attention(layer_id, attention, root_input, **kwargs)

        # Restore original values
        self.attention_attrs["rope"] = original_rope
        self.attention_attrs["use_rope_in_attn"] = original_use_rope
        self.window_size = original_window_size
