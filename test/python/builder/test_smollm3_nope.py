# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License

"""SmolLM3 NoPE layers must skip RoPE entirely instead of getting standalone RotaryEmbedding ops."""

from types import SimpleNamespace

import pytest
from _builder_test_utils import load_builder_module

llama = load_builder_module("llama")
smollm = load_builder_module("smollm")

# SmolLM3 skips RoPE on every 4th layer (``no_rope_layer_interval=4``).
NO_ROPE_LAYERS = [1, 1, 1, 0, 1, 1, 1, 0]


def make_model(use_rope_in_attn):
    model = smollm.SmolLM3Model.__new__(smollm.SmolLM3Model)
    model.no_rope_layers = NO_ROPE_LAYERS
    model.layer_types = ["full_attention"] * len(NO_ROPE_LAYERS)
    model.window_size = -1
    model.attention_attrs = {"rope": True, "use_rope_in_attn": use_rope_in_attn}
    return model


@pytest.fixture
def seen_attrs(monkeypatch):
    """Record the RoPE flags the base builder sees for each layer."""
    seen = {}

    def fake_make_attention(self, layer_id, attention, root_input, **kwargs):
        seen[layer_id] = dict(self.attention_attrs)

    monkeypatch.setattr(llama.LlamaModel, "make_attention", fake_make_attention)
    return seen


@pytest.mark.parametrize("use_rope_in_attn", [True, False])
def test_nope_layers_skip_rope(seen_attrs, use_rope_in_attn):
    model = make_model(use_rope_in_attn)
    for layer_id in range(len(NO_ROPE_LAYERS)):
        model.make_attention(layer_id, SimpleNamespace(), "root")

    for layer_id, has_rope in enumerate(NO_ROPE_LAYERS):
        if has_rope:
            # RoPE layers keep whatever the execution provider chose (fused or standalone).
            assert seen_attrs[layer_id] == {"rope": True, "use_rope_in_attn": use_rope_in_attn}
        else:
            # Neither fused nor standalone rotary may be emitted: ``rope`` gates both paths.
            assert seen_attrs[layer_id] == {"rope": False, "use_rope_in_attn": False}


def test_attributes_are_restored_after_each_layer(seen_attrs):
    model = make_model(True)
    for layer_id in range(len(NO_ROPE_LAYERS)):
        model.make_attention(layer_id, SimpleNamespace(), "root")
        assert model.attention_attrs == {"rope": True, "use_rope_in_attn": True}
