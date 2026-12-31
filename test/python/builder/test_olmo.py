# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License

"""Unit tests for the OLMo model builder.

OLMo normalizes with a non-parametric LayerNorm (mean-centered, no affine weights, eps=1e-5), not RMSNorm.
"""

from __future__ import annotations

import numpy as np
import pytest
from _builder_test_utils import load_builder_module

torch = pytest.importorskip("torch")
ort = pytest.importorskip("onnxruntime")
if not hasattr(ort, "InferenceSession"):
    # _builder_test_utils puts an empty onnxruntime module in place when the package is missing.
    pytest.skip("onnxruntime is not installed", allow_module_level=True)
if not hasattr(pytest.importorskip("onnx_ir"), "save"):
    # _builder_test_utils also puts a minimal onnx_ir stub in place when the package is missing.
    pytest.skip("onnx_ir is not installed", allow_module_level=True)

ir = load_builder_module("base").ir
olmo_module = load_builder_module("olmo")
OLMoModel = olmo_module.OLMoModel

transformers = pytest.importorskip("transformers")
pytestmark = pytest.mark.skipif(
    not hasattr(transformers, "OlmoForCausalLM"), reason="transformers does not provide the OLMo model classes"
)

# Differs from every hidden width: the builder takes the first Linear with vocab_size outputs as the LM head.
VOCAB_SIZE = 320


def _build_tiny_olmo(tmp_path):
    config = transformers.OlmoConfig(
        architectures=["OlmoForCausalLM"],
        vocab_size=VOCAB_SIZE,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=128,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        initializer_range=0.2,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        hf_model = transformers.OlmoForCausalLM(config).eval()

    model = OLMoModel(config, ir.DataType.FLOAT, ir.DataType.FLOAT, "cpu", None, {})
    model.load_weights = lambda input_path: hf_model
    model.make_model("")
    ir.save(model.model, tmp_path / "model.onnx")
    return model, hf_model


def test_olmo_uses_mean_centered_layernorm(tmp_path):
    model, _ = _build_tiny_olmo(tmp_path)
    norms = [node for node in model.model.graph if node.op_type.endswith("LayerNormalization")]
    assert norms
    assert {node.op_type for node in norms} <= {"LayerNormalization", "SkipLayerNormalization"}
    assert all(np.isclose(node.attributes["epsilon"].value, 1e-5) for node in norms)


def test_olmo_logits_match_transformers(tmp_path):
    model, hf_model = _build_tiny_olmo(tmp_path)
    session = ort.InferenceSession(str(tmp_path / "model.onnx"), providers=["CPUExecutionProvider"])

    input_ids = np.array([[5, 17, 33, 200, 9, 42, 7, 100]], dtype=np.int64)
    feeds = {"input_ids": input_ids, "attention_mask": np.ones_like(input_ids)}
    for graph_input in session.get_inputs():
        if graph_input.name.startswith("past_key_values"):
            feeds[graph_input.name] = np.zeros((1, model.num_kv_heads, 0, model.head_size), np.float32)
    logits = session.run(["logits"], feeds)[0]

    with torch.no_grad():
        expected = hf_model(torch.from_numpy(input_ids)).logits.numpy()
    np.testing.assert_allclose(logits, expected, rtol=1e-4, atol=1e-4)
