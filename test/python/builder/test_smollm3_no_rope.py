# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License

"""SmolLM3 layers with ``no_rope_layers[i] == 0`` must be built without RoPE (issue #2938).

The builder used to set ``use_rope_in_attn = False`` on those layers, which asks for a separate
RotaryEmbedding op instead of disabling RoPE, so the CPU build failed with ``KeyError: 'position_ids'``.
"""

from __future__ import annotations

import numpy as np
import pytest
from _builder_test_utils import load_builder_module

torch = pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
ir = pytest.importorskip("onnx_ir")
transformers = pytest.importorskip("transformers")

smollm = load_builder_module("smollm")

# Layers 0 and 2 have no RoPE (SmolLM3-3B skips RoPE on every 4th layer).
NO_ROPE_LAYERS = [0, 1, 0, 1]
HEAD_SIZE = 16


@pytest.fixture(scope="module")
def built_model(tmp_path_factory):
    if not hasattr(transformers, "SmolLM3Config"):
        # The transformers stub has no model classes.
        pytest.skip("transformers does not provide SmolLM3Config")
    config = transformers.SmolLM3Config(
        architectures=["SmolLM3ForCausalLM"],
        vocab_size=128,
        hidden_size=4 * HEAD_SIZE,
        intermediate_size=96,
        num_hidden_layers=len(NO_ROPE_LAYERS),
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        no_rope_layers=NO_ROPE_LAYERS,
        pad_token_id=0,
    )
    # Seed the weights without changing the global RNG for later tests.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        hf_model = transformers.SmolLM3ForCausalLM(config).eval()

    tmp_path = tmp_path_factory.mktemp("smollm3")
    model = smollm.SmolLM3Model(config, ir.DataType.FLOAT, ir.DataType.FLOAT, "cpu", str(tmp_path / "cache"), {})
    model.load_weights = lambda input_path: hf_model
    model.make_model("")
    model.save_model(str(tmp_path))
    return hf_model, tmp_path / model.filename


def test_no_rope_layers_skip_rotary(built_model):
    _, onnx_path = built_model
    graph = onnx.load(str(onnx_path), load_external_data=False).graph

    assert not [node.name for node in graph.node if node.op_type == "RotaryEmbedding"]
    gqa_nodes = [node for node in graph.node if node.op_type == "GroupQueryAttention"]
    assert len(gqa_nodes) == len(NO_ROPE_LAYERS)
    for has_rope, node in zip(NO_ROPE_LAYERS, gqa_nodes, strict=True):
        attrs = {attr.name: onnx.helper.get_attribute_value(attr) for attr in node.attribute}
        assert attrs.get("do_rotary", 0) == has_rope, node.name
        # GQA takes cos/sin caches as inputs 7 and 8 only when it applies RoPE.
        cos_sin = [name for name in node.input[7:9] if name]
        assert bool(cos_sin) == bool(has_rope), node.name


def test_prefill_logits_match_transformers(built_model):
    hf_model, onnx_path = built_model
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    input_ids = np.array([[3, 17, 42, 99, 5, 64, 8]], dtype=np.int64)
    attention_mask = np.ones_like(input_ids)
    feeds = {"input_ids": input_ids, "attention_mask": attention_mask}
    for node_arg in session.get_inputs():
        if node_arg.name.startswith("past_key_values."):
            feeds[node_arg.name] = np.zeros((1, node_arg.shape[1], 0, HEAD_SIZE), dtype=np.float32)
    logits = session.run(["logits"], feeds)[0]

    with torch.no_grad():
        expected = hf_model(torch.from_numpy(input_ids)).logits.numpy()
    np.testing.assert_allclose(logits, expected, rtol=1e-4, atol=1e-4)
