# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License

from types import SimpleNamespace

import numpy as np
import onnx_ir as ir
import onnxruntime as ort
import pytest
import torch
from _builder_test_utils import load_builder_module

olmo = load_builder_module("olmo")


@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize("limit", [None, 8.0])
def test_olmo_clip_qkv(tmp_path, packed, limit):
    config = SimpleNamespace(
        architectures=["OlmoForCausalLM"],
        _name_or_path="",
        hidden_act="silu",
        hidden_size=64,
        intermediate_size=128,
        max_position_embeddings=64,
        num_attention_heads=4,
        num_hidden_layers=1,
        num_key_value_heads=2,
        vocab_size=256,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        clip_qkv=limit,
    )
    model = olmo.OLMoModel(config, ir.DataType.FLOAT, ir.DataType.FLOAT, "cpu", str(tmp_path), {})
    model.attention_attrs["use_packed_matmul"] = packed
    # Select a prefix of the input for each projection, including values outside both limits.
    hidden = torch.linspace(-16, 16, 32).repeat(2).reshape(1, 1, -1)
    attention = SimpleNamespace()
    for name, width in (("q_proj", 64), ("k_proj", 32), ("v_proj", 32)):
        projection = torch.nn.Linear(64, width, bias=False)
        torch.nn.init.eye_(projection.weight)
        setattr(attention, name, projection)
    model.graph.inputs.append(model.make_value("hidden", ir.DataType.FLOAT, hidden.shape))
    model.make_attention_input_proj(0, attention, "hidden")
    paths = ("q_path",) if packed else ("q_path", "k_path", "v_path")
    for path in paths:
        model.graph.outputs.append(model.values[model.attention_attrs[path]])

    path = tmp_path / "qkv.onnx"
    ir.save(model.model, path)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    actual = np.concatenate(session.run(None, {"hidden": hidden.numpy()}), axis=-1)
    expected = torch.cat([hidden, hidden[..., :32], hidden[..., :32]], dim=-1)
    if limit is not None:
        expected = expected.clamp(-limit, limit)
    np.testing.assert_allclose(actual, expected.numpy())
