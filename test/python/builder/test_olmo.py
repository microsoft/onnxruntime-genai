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


@pytest.mark.parametrize("skip", [False, True])
def test_olmo_layernorm_matches_torch(tmp_path, skip):
    config = SimpleNamespace(
        architectures=["OlmoForCausalLM"],
        _name_or_path="",
        hidden_act="silu",
        hidden_size=64,
        intermediate_size=128,
        max_position_embeddings=64,
        num_attention_heads=4,
        num_hidden_layers=1,
        num_key_value_heads=4,
        vocab_size=128,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )
    model = olmo.OLMoModel(config, ir.DataType.FLOAT, ir.DataType.FLOAT, "cpu", str(tmp_path), {})
    # A nonzero mean tests centering, and a small variance makes the choice of epsilon observable.
    hidden = torch.linspace(0, 0.01, config.hidden_size).reshape(1, 1, -1)
    inputs = {"hidden": hidden.numpy()}
    if skip:
        residual = hidden.flip(-1) * 0.5
        inputs["residual"] = residual.numpy()
        hidden = hidden + residual
    for name in inputs:
        model.graph.inputs.append(model.make_value(name, ir.DataType.FLOAT, hidden.shape))
    model.layernorm_attrs.update(root_input="hidden", skip_input="residual")
    model.make_layernorm(0, SimpleNamespace(), skip=skip, simple=model.layernorm_attrs["simple"], location="input")
    model.graph.outputs.append(model.values[model.layernorm_attrs["output_0"]])

    path = tmp_path / "olmo_layernorm.onnx"
    ir.save(model.model, path)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    (actual,) = session.run(None, inputs)
    expected = torch.nn.functional.layer_norm(hidden, (config.hidden_size,), eps=1e-5)
    np.testing.assert_allclose(actual, expected.numpy(), atol=1e-5)
