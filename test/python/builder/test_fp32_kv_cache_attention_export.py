# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License

"""Tests that a decoder with a KV cache is not built with packed `com.microsoft.Attention`.

Packed Attention takes its cache as one (2, batch_size, num_heads, past_sequence_length, head_size)
tensor and needs equal Q, K and V hidden sizes when there is a past, so it cannot serve ORT GenAI's
separate key/value caches. Before the fix, an FP32 CUDA export picked it anyway: the graph declared every
`present.*` output and no node produced one, and onnxruntime refused to load it (issue #3014).
"""

from __future__ import annotations

import numpy as np
import pytest
from _builder_test_utils import load_builder_module

torch = pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
if not hasattr(ort, "InferenceSession"):
    # _builder_test_utils puts an empty onnxruntime module in place when the package is missing.
    pytest.skip("onnxruntime is not installed", allow_module_level=True)

base_module = load_builder_module("base")
ir = base_module.ir
# The real transformers, or the stub that `load_builder_module` puts in its place when it is missing.
transformers = base_module.transformers

HEAD_SIZE = 16


def _tiny_llama():
    config = transformers.LlamaConfig(
        architectures=["LlamaForCausalLM"],
        vocab_size=128,
        hidden_size=4 * HEAD_SIZE,
        # Not 128: the builder takes the first Linear with vocab_size outputs as the LM head.
        intermediate_size=96,
        num_hidden_layers=2,
        # Fewer key/value heads than query heads, as in the models of #3014.
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    return transformers.LlamaForCausalLM(config), load_builder_module("llama").LlamaModel


@pytest.fixture(scope="module")
def fp32_cuda_export(tmp_path_factory):
    if not hasattr(transformers, "LlamaForCausalLM"):
        # The transformers stub has no model classes.
        pytest.skip("transformers does not provide LlamaForCausalLM")
    # Seed the weights without changing the global RNG for later tests.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        hf_model, builder_class = _tiny_llama()
    hf_model.eval()
    tmp_path = tmp_path_factory.mktemp("fp32_cuda")
    model = builder_class(hf_model.config, ir.DataType.FLOAT, ir.DataType.FLOAT, "cuda", str(tmp_path / "cache"), {})
    model.load_weights = lambda input_path: hf_model
    model.make_model("")
    model.save_model(str(tmp_path))
    return hf_model, model, tmp_path / model.filename


def test_a_decoder_with_a_kv_cache_does_not_use_packed_attention(fp32_cuda_export):
    _, model, path = fp32_cuda_export
    assert model.attention_attrs["op_type"] == "MultiHeadAttention"
    op_types = {node.op_type for node in onnx.load(str(path), load_external_data=False).graph.node}
    assert "Attention" not in op_types
    assert "MultiHeadAttention" in op_types


def test_every_graph_output_is_produced_by_a_node(fp32_cuda_export):
    _, _, path = fp32_cuda_export
    graph = onnx.load(str(path), load_external_data=False).graph
    produced = {output for node in graph.node for output in node.output}
    assert [o.name for o in graph.output if o.name not in produced] == []
    assert {"present.0.key", "present.0.value", "present.1.key", "present.1.value"} <= produced


def test_the_export_loads_and_matches_transformers_on_the_cpu(fp32_cuda_export):
    hf_model, _, path = fp32_cuda_export
    # The graph is built for CUDA; MultiHeadAttention also runs on the CPU, which is enough to load it.
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    input_ids = np.array([[3, 17, 42, 5, 99]], dtype=np.int64)
    feeds = {
        "input_ids": input_ids,
        "attention_mask": np.ones_like(input_ids),
        "position_ids": np.arange(input_ids.shape[1], dtype=np.int64)[None, :],
    }
    for node_arg in session.get_inputs():
        if node_arg.name.startswith("past_key_values."):
            feeds[node_arg.name] = np.zeros((1, node_arg.shape[1], 0, HEAD_SIZE), dtype=np.float32)
    feeds = {name: value for name, value in feeds.items() if name in {i.name for i in session.get_inputs()}}
    logits = session.run(["logits"], feeds)[0]
    with torch.no_grad():
        expected = hf_model(torch.from_numpy(input_ids)).logits.numpy()
    np.testing.assert_allclose(logits, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    ("config_class", "model_class", "builder_module", "builder_class", "options", "feature"),
    [
        ("MistralConfig", "MistralForCausalLM", "mistral", "MistralModel", {"sliding_window": 4}, "a sliding window"),
        (
            "Gemma2Config",
            "Gemma2ForCausalLM",
            "gemma",
            "Gemma2Model",
            # Full attention only, so the softcap is the one feature MultiHeadAttention lacks.
            {"attn_logit_softcapping": 50.0, "layer_types": ["full_attention", "full_attention"]},
            "an attention softcap",
        ),
    ],
)
def test_multi_head_attention_refuses_what_it_cannot_apply(
    config_class, model_class, builder_module, builder_class, options, feature, tmp_path
):
    if not hasattr(transformers, model_class):
        pytest.skip(f"transformers does not provide {model_class}")
    config = getattr(transformers, config_class)(
        architectures=[model_class],
        vocab_size=128,
        hidden_size=4 * HEAD_SIZE,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=HEAD_SIZE,
        max_position_embeddings=128,
        **options,
    )
    hf_model = getattr(transformers, model_class)(config)
    builder = getattr(load_builder_module(builder_module), builder_class)
    model = builder(config, ir.DataType.FLOAT, ir.DataType.FLOAT, "cuda", str(tmp_path / "cache"), {})
    assert model.attention_attrs["op_type"] == "MultiHeadAttention"
    model.load_weights = lambda input_path: hf_model
    with pytest.raises(NotImplementedError, match=feature):
        model.make_model("")
