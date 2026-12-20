# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.  See License.txt in the project root for
# license information.
# --------------------------------------------------------------------------
from __future__ import annotations

import types

import pytest
from _builder_test_utils import load_builder_module

base_module = load_builder_module("base")
nanbeige_module = load_builder_module("nanbeige")
Model = base_module.Model
NanbeigeModel = nanbeige_module.NanbeigeModel


def test_nanbeige_init_expands_layers_and_restores_config(monkeypatch):
    seen_layers = []

    def fake_super_init(self, config, io_dtype, onnx_dtype, ep, cache_dir, extra_options):
        seen_layers.append(config.num_hidden_layers)
        self.num_layers = config.num_hidden_layers
        self.model_type = "llama"

    monkeypatch.setattr(Model, "__init__", fake_super_init)

    config = types.SimpleNamespace(num_hidden_layers=22, num_loops=2, skip_loop_final_norm=False)
    model = NanbeigeModel(config, "fp16", "int4", "webgpu", "/tmp", {})

    assert seen_layers == [44]
    assert config.num_hidden_layers == 22
    assert model.num_physical_layers == 22
    assert model.num_loops == 2
    assert model.skip_loop_final_norm is False
    assert model.model_type == "nanbeige"


def test_nanbeige_single_loop_delegates_to_base_make_model(monkeypatch):
    delegated = []

    def fake_base_make_model(self, input_path):
        delegated.append(input_path)

    monkeypatch.setattr(Model, "make_model", fake_base_make_model)

    model = NanbeigeModel.__new__(NanbeigeModel)
    model.num_loops = 1
    model.make_model("/fake/path")

    assert delegated == ["/fake/path"]


@pytest.mark.parametrize("skip_loop_final_norm", [False, True])
def test_nanbeige_make_model_unrolls_loops_and_shares_weights(monkeypatch, skip_loop_final_norm):
    embed = types.SimpleNamespace(weight=types.SimpleNamespace(shape=(32, 8)))
    phys_layers = [types.SimpleNamespace(tag="layer0"), types.SimpleNamespace(tag="layer1")]
    final_norm = types.SimpleNamespace(weight="norm_w")
    lm_head = types.SimpleNamespace(weight="head_w")

    class FakeWeights:
        def __init__(self):
            self.embedding = embed

        def modules(self):
            return [embed, *phys_layers, final_norm, lm_head]

    model = NanbeigeModel.__new__(NanbeigeModel)
    model.num_physical_layers = 2
    model.num_loops = 2
    model.skip_loop_final_norm = skip_loop_final_norm
    model._loop_state = None
    model.vocab_size = 32
    model.exclude_embeds = False
    model.exclude_lm_head = False
    model.layernorm_attrs = {"simple": True, "root_input": None, "skip_input": None, "first_layernorm": True}
    model.values = {}
    initializers = {}
    model.model = types.SimpleNamespace(graph=types.SimpleNamespace(initializers=initializers))

    calls = {"layers": [], "layernorms": [], "lm_head": 0}

    def fake_base_make_initializer(self, tensor, /, name, *, to=None, raw=False):
        val = types.SimpleNamespace(name=name, tensor=tensor)
        self.values[name] = val
        initializers[name] = val

    monkeypatch.setattr(Model, "make_initializer", fake_base_make_initializer)

    def make_layer(layer_id, layer):
        calls["layers"].append((layer_id, layer.tag, model.layernorm_attrs["first_layernorm"]))
        # Simulate an unfused weight replaced by a fused weight (like make_mlp_proj_fused).
        pre_fused = f"model.layers.{layer_id}.mlp.gate_proj.MatMul.weight"
        fused = f"model.layers.{layer_id}.mlp.gate_up_proj.MatMul.weight"
        model.make_initializer("raw", pre_fused)
        model.values.pop(pre_fused, None)
        initializers.pop(pre_fused, None)
        model.make_initializer("fused", fused)
        model.layernorm_attrs["first_layernorm"] = False

    def make_layernorm(layer_id, layernorm, skip, simple, location):
        calls["layernorms"].append((layer_id, location, model.layernorm_attrs["last_layernorm"]))
        model.make_initializer(layernorm.weight, f"model.layers.{layer_id}.{location}_layernorm.weight")
        model.layernorm_attrs["output_0"] = f"/norm/{layer_id}/{location}"

    def noop(*_args, **_kwargs):
        return None

    def load_weights(_path):
        return FakeWeights()

    def is_layer(module):
        return module in phys_layers

    def has_final_norm(module, _weights):
        return module is final_norm

    def has_lm_head(module):
        return module is lm_head

    def make_lm_head(_module):
        calls["lm_head"] += 1

    model.make_inputs_and_outputs = noop
    model.load_weights = load_weights
    model.make_preprocessing_nodes = noop
    model.make_embedding = noop
    model.is_layer = is_layer
    model.has_final_norm = has_final_norm
    model.has_lm_head = has_lm_head
    model.make_layer = make_layer
    model.make_layernorm = make_layernorm
    model.make_lm_head = make_lm_head
    model.make_aux_hidden_states = noop
    model.make_postprocessing_nodes = noop

    model.make_model("/fake/path")

    assert model._loop_state is None
    assert [c[:2] for c in calls["layers"]] == [(0, "layer0"), (1, "layer1"), (2, "layer0"), (3, "layer1")]
    assert calls["lm_head"] == 1

    # Loop 1 fused weights reuse loop 0 initializers without registering duplicates.
    assert model.values["model.layers.2.mlp.gate_up_proj.MatMul.weight"] is model.values[
        "model.layers.0.mlp.gate_up_proj.MatMul.weight"
    ]
    assert model.values["model.layers.3.mlp.gate_up_proj.MatMul.weight"] is model.values[
        "model.layers.1.mlp.gate_up_proj.MatMul.weight"
    ]
    assert "model.layers.2.mlp.gate_up_proj.MatMul.weight" not in initializers
    assert "model.layers.3.mlp.gate_up_proj.MatMul.weight" not in initializers

    if skip_loop_final_norm:
        assert calls["layernorms"] == [(4, "final_norm", True)]
        assert calls["layers"][2][2] is False
    else:
        assert calls["layernorms"] == [(2, "loop_0_final_norm", False), (4, "final_norm", True)]
        assert calls["layers"][2][2] is True
        assert model.values["model.layers.4.final_norm_layernorm.weight"] is model.values[
            "model.layers.2.loop_0_final_norm_layernorm.weight"
        ]
        assert "model.layers.4.final_norm_layernorm.weight" not in initializers
