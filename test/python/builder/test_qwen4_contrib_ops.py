# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import json
from types import MethodType, SimpleNamespace

import numpy as np
import onnx
import onnx_ir as ir
import onnxruntime as ort
import pytest
import torch
from _builder_test_utils import ort_runs_engram_op
from transformers import LlamaConfig

from models.builders.base import Model
from models.builders.qwen3_5 import Qwen35MoETextModel
from models.builders.qwen4 import (
    Qwen4ExpEngramModel,
    Qwen4ExpModel,
    Qwen4ExpMTPTextModel,
    Qwen4ExpTextModel,
)


def record_calls(model, method_names):
    model.calls = []

    def make_recorder(method_name):
        def record(self, *args, **kwargs):
            self.calls.append((method_name, args, kwargs))
            if method_name in {"make_matmul", "make_matmul_nbits"}:
                return args[1]
            return None

        return record

    for method_name in method_names:
        setattr(model, method_name, MethodType(make_recorder(method_name), model))


def make_sparse_model(paged):
    model = object.__new__(Qwen4ExpTextModel)
    model.use_paged_attention = paged
    model.ep = "cuda"
    model.hidden_rows_dim = "num_tokens"
    model.io_dtype = ir.DataType.FLOAT16
    model.num_attn_heads = 8
    model.num_kv_heads = 2
    model.head_size = 16
    model.sparse_indexer_attrs = {
        "num_heads": 4,
        "kv_heads": 1,
        "head_dim": 16,
        "token_budget": 32,
        "compress_ratio": 4,
        "state_capacity": 32,
        "fixed_cache": not paged,
    }
    model.layernorm_attrs = {"epsilon": 1e-6}
    model.rope_attrs = {"interleaved": 0, "cast": {"use_fp32": True}}
    model.attention_attrs = {
        "q_path": "query",
        "k_path": "key",
        "v_path": "value",
        "gate_path": "output_gate",
        "scale": 0.25,
        "softcap": None,
        "qk_norm_epsilon": 1e-6,
    }
    model.mask_attrs = {"seqlens_k": "seqlens", "total_seq_len": "total_length"}
    model.input_names = {
        "attention_mask": "attention_mask",
        "position_ids": "position_ids",
        "past_sequence_length": "past_sequence_length",
        "past.indexer": {3: "past.3.indexer_key"},
        "cumulative_sequence_lengths": "cumulative_sequence_lengths",
        "past_sequence_lengths": "past_sequence_lengths",
        "block_table": "block_table",
        "attention_metadata": "attention_metadata",
        "past.indexer_kv_buffer": {3: "past.3.indexer_kv_buffer"},
        "past.indexer_state_lengths": {3: "past.3.indexer_state_lengths"},
    }
    model.output_names = {
        "present.indexer": {3: "present.3.indexer_key"},
        "present.indexer_kv_buffer": {3: "present.3.indexer_kv_buffer"},
        "present.indexer_state_lengths": {3: "present.3.indexer_state_lengths"},
    }
    record_calls(
        model,
        [
            "make_initializer",
            "make_matmul",
            "make_split",
            "make_reshape",
            "make_cast",
            "make_gather",
            "make_sigmoid",
            "make_mul",
            "make_node",
            "make_value",
        ],
    )

    def make_attention_input_proj(self, layer_id, attention, root_input, **kwargs):
        if self.use_paged_attention:
            self.attention_attrs.update(q_path="query", k_path="key", v_path="value")
        else:
            self.attention_attrs.update(q_path="packed_qkv", k_path="", v_path="")
        if kwargs.get("indexer_proj") is not None:
            self.attention_attrs["indexer_qk_path"] = "index_qk"

    model.make_attention_input_proj = MethodType(make_attention_input_proj, model)
    model.get_qk_norm_weight_names = MethodType(lambda self, layer_id: ("q_norm", "k_norm"), model)
    model.make_rotary_embedding_caches = MethodType(lambda self: ("cos_cache", "sin_cache"), model)
    model.make_indexer_rope_caches = MethodType(lambda self, cos, sin: (cos, sin), model)
    model.make_key_value_cache_names = MethodType(
        lambda self, layer_id: ("past_key", "past_value", "present_key", "present_value"), model
    )
    model.make_selected_counts = MethodType(lambda self, layer_id, selected, capacity, packed: "selected_counts", model)
    return model


def make_attention():
    norm = SimpleNamespace(weight=torch.zeros(16))
    indexer = SimpleNamespace(
        index_qk_proj=SimpleNamespace(),
        q_layernorm=norm,
        k_layernorm=norm,
    )
    return SimpleNamespace(q_norm=norm, k_norm=norm, indexer=indexer, o_proj=SimpleNamespace(bias=None))


def test_dense_cuda_indexer_cache_shapes_are_symbolic(monkeypatch):
    def initialize_parent(self, config, io_dtype, onnx_dtype, ep, cache_dir, extra_options):
        self.kv_cache_attrs = {"quant_scheme": "none"}
        self.io_dtype = io_dtype
        self.ep = ep
        self.use_paged_attention = False
        self.hidden_size = 16
        self.layer_types = ["indexed_attention"]
        self.input_names = {"position_ids": "position_ids"}
        self.input_types = {}
        self.input_shapes = {}
        self.output_names = {}
        self.output_types = {}
        self.output_shapes = {}
        self.rope_attrs = {"cast": {"use_fp32": True}}
        self.attention_attrs = {}
        self.model = SimpleNamespace(metadata_props={})

    monkeypatch.setattr(Qwen35MoETextModel, "__init__", initialize_parent)
    config = SimpleNamespace(
        hc_count=1,
        ple_layer_ids=[],
        ple_embed_dim=8,
        ple_conv_kernel_size=2,
        ngram_size=2,
        eos_token_id=0,
        heads_per_ngram=1,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=32,
        indexer_compress_ratio=4,
        output_gate_type=None,
        hidden_act="silu",
    )

    model = Qwen4ExpTextModel(config, ir.DataType.FLOAT16, ir.DataType.FLOAT16, "cuda", None, {})

    assert model.sparse_indexer_attrs["fixed_cache"]
    assert model.input_shapes["past.indexer"] == ["batch_size", "past_sequence_length", 16]
    assert model.output_shapes["present.indexer"] == ["batch_size", "total_sequence_length", 16]
    assert model.input_shapes["past_sequence_length"] == [1]


def test_paged_indexer_state_shapes_are_fixed_capacity(monkeypatch):
    def initialize_parent(self, config, io_dtype, onnx_dtype, ep, cache_dir, extra_options):
        self.io_dtype = io_dtype
        self.ep = ep
        self.use_paged_attention = True
        self.hidden_rows_dim = "num_tokens"
        self.context_length = 128
        self.hidden_size = 16
        self.layer_types = ["indexed_attention"]
        self.context_length_attrs = {"state_window": 0, "state_window_dims": [], "state_update_capacity": 0}
        self.input_names = {}
        self.input_types = {}
        self.input_shapes = {"attention_metadata": [1]}
        self.input_names["position_ids"] = "position_ids"
        self.output_names = {}
        self.output_types = {}
        self.output_shapes = {}
        self.rope_attrs = {"cast": {"use_fp32": True}}
        self.attention_attrs = {}
        self.model = SimpleNamespace(metadata_props={})

    monkeypatch.setattr(Qwen35MoETextModel, "__init__", initialize_parent)
    config = SimpleNamespace(
        hc_count=1,
        ple_layer_ids=[],
        ple_embed_dim=8,
        ple_conv_kernel_size=2,
        ngram_size=2,
        eos_token_id=0,
        heads_per_ngram=1,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=32,
        indexer_compress_ratio=4,
        output_gate_type=None,
        hidden_act="silu",
    )

    model = Qwen4ExpTextModel(config, ir.DataType.FLOAT16, ir.DataType.FLOAT16, "cuda", None, {})

    assert not model.sparse_indexer_attrs["fixed_cache"]
    assert model.input_names["position_ids"] == "position_ids"
    assert model.input_shapes["attention_metadata"] == [5]
    assert model.sparse_indexer_attrs["state_capacity"] == 32
    assert model.input_shapes["past.indexer"] == ["batch_size", 32, 16]
    assert model.input_shapes["past.indexer_kv_buffer"] == ["batch_size", 7, 16]
    assert model.input_shapes["past.indexer_state_lengths"] == ["batch_size", 2]
    assert model.output_shapes["present.indexer"] == model.input_shapes["past.indexer"]
    assert model.output_shapes["present.indexer_kv_buffer"] == model.input_shapes["past.indexer_kv_buffer"]
    assert model.output_shapes["present.indexer_state_lengths"] == model.input_shapes["past.indexer_state_lengths"]
    assert "qwen4_exp.selected_index_names" not in model.model.metadata_props
    assert "qwen4_exp.selected_count_names" not in model.model.metadata_props

    config.ple_layer_ids = [2]
    external_model = Qwen4ExpTextModel(
        config,
        ir.DataType.FLOAT16,
        ir.DataType.FLOAT16,
        "cuda",
        None,
        {"state_update_capacity": 7, "text_only": True},
    )
    assert not external_model.use_cpu_embedding_gather
    assert external_model.input_names["engram_present_tokens"] == external_model.output_names["present.ple_tokens"]
    assert "present_ple_tokens" not in external_model.input_names.values()
    assert external_model.output_names["present.ple_tokens"] == {
        1: "present.1.ple_tokens",
    }
    assert "state_update.ple_tokens" in external_model.output_names
    assert external_model.output_names["state_update.ple_conv_value"] == {1: "state_update.1.ple_conv_value"}


def test_qwen4_ple_conv_state_layout_tracks_packed_execution(monkeypatch):
    def initialize_parent(self, config, io_dtype, onnx_dtype, ep, cache_dir, extra_options):
        self.io_dtype = io_dtype
        self.ep = ep
        self.use_paged_attention = extra_options["use_paged_attention"]
        self.hidden_rows_dim = "num_tokens"
        self.context_length = 128
        self.hidden_size = 16
        self.layer_types = ["linear_attention"]
        self.context_length_attrs = {"state_window": 0, "state_window_dims": [], "state_update_capacity": 0}
        self.input_names = {}
        self.input_types = {}
        self.input_shapes = {}
        self.output_names = {}
        self.output_types = {}
        self.output_shapes = {}
        self.rope_attrs = {"cast": {"use_fp32": True}}
        self.attention_attrs = {}
        self.model = SimpleNamespace(metadata_props={})

    monkeypatch.setattr(Qwen35MoETextModel, "__init__", initialize_parent)
    config = SimpleNamespace(
        hc_count=2,
        ple_layer_ids=[1],
        ple_embed_dim=8,
        ple_conv_kernel_size=4,
        ngram_size=3,
        eos_token_id=1,
        heads_per_ngram=2,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=32,
        indexer_compress_ratio=4,
        output_gate_type=None,
        hidden_act="silu",
    )

    dense = Qwen4ExpTextModel(
        config, ir.DataType.FLOAT16, ir.DataType.FLOAT16, "cuda", None, {"use_paged_attention": False}
    )
    packed = Qwen4ExpTextModel(
        config, ir.DataType.FLOAT16, ir.DataType.FLOAT16, "cuda", None, {"use_paged_attention": True}
    )

    assert dense.input_shapes["past.ple_conv"] == ["batch_size", 9, 32]
    assert packed.input_shapes["past.ple_conv"] == ["batch_size", 32, 9]
    assert dense.output_shapes["present.ple_conv"] == dense.input_shapes["past.ple_conv"]
    assert packed.output_shapes["present.ple_conv"] == packed.input_shapes["past.ple_conv"]


@pytest.mark.parametrize("linear_layers", [False, True])
def test_paged_qwen4_resolves_compact_capacity_for_ple_and_indexer(linear_layers):
    config = LlamaConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=32,
        max_position_embeddings=128,
        architectures=["Qwen4ExpForConditionalGeneration"],
        hc_count=2,
        ple_layer_ids=[2],
        ple_embed_dim=8,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=32,
        indexer_compress_ratio=4,
        output_gate_type=None,
    )
    # Set after construction so this fixture also works with older Transformers config validators.
    config.layer_types = ["linear_attention" if linear_layers else "indexed_attention", "indexed_attention"]
    if getattr(config, "rope_scaling", None) is None and hasattr(config, "rope_scaling"):
        del config.rope_scaling
    options = {"use_paged_attention": True, "text_only": True}
    with pytest.raises(ValueError, match="Qwen4 PLE and sparse indexer state_update_capacity must not exceed 8"):
        Qwen4ExpTextModel(
            config, ir.DataType.FLOAT16, ir.DataType.FLOAT16, "cuda", "", {**options, "state_update_capacity": 9}
        )
    options.update({"state_window": 8} if linear_layers else {"state_update_capacity": 7})
    model = Qwen4ExpTextModel(config, ir.DataType.FLOAT16, ir.DataType.FLOAT16, "cuda", "", options)

    assert model.layer_types == [
        "linear_attention" if linear_layers else "indexed_attention",
        "indexed_attention",
    ]
    assert model.context_length_attrs["state_update_capacity"] == 7
    assert model.output_shapes["state_update.ple_tokens"] == ["batch_size", 7, 2]
    assert model.output_shapes["state_update.ple_conv_value"] == ["batch_size", 7, 16]
    assert model.output_shapes["state_update.indexer"] == ["batch_size", 7, 16]
    if linear_layers:
        assert "state_update_capacity" not in options
        assert model.output_shapes["state_update.conv_value"][1] == 7

    sparse = make_sparse_model(paged=True)
    ple_model, ple = make_ple_model(paged=True)
    for emitter in (sparse, ple_model):
        emitter.context_length_attrs = model.context_length_attrs
        emitter.input_names.update(model.input_names)
        emitter.output_names.update(model.output_names)
        emitter.output_shapes = model.output_shapes
    sparse.make_qwen_sparse_attention(1, make_attention(), "hidden_states")
    indexer = next(kwargs for op, kwargs in emitted_nodes(sparse) if op == "PackedSparseAttentionIndexer")
    assert indexer["state_update_capacity"] == 7
    assert indexer["outputs"][6] == model.output_names["state_update.indexer"][1]

    ple_model.make_ple(1, ple, "hidden_states")
    conv = next(kwargs for op, kwargs in emitted_nodes(ple_model) if op == "VarlenCausalConvWithState")
    assert conv["state_update_capacity"] == 7
    assert any(
        kwargs.get("outputs") == [model.output_names["state_update.ple_tokens"][1]]
        for _, kwargs in emitted_nodes(ple_model)
    )
    assert conv["outputs"][2] == model.output_names["state_update.ple_conv_value"][1]
    update_shape = next(
        kwargs["shape"]
        for method, args, kwargs in ple_model.calls
        if method == "make_value" and args[0] == "state_update.1.ple_conv_value"
    )
    assert update_shape == model.output_shapes["state_update.ple_conv_value"]


def test_qwen4_gated_delta_net_expansion_emits_linear_attention():
    model = object.__new__(Qwen4ExpTextModel)
    model.linear_num_key_heads = 2
    model.linear_num_value_heads = 3
    model.input_names = {"past.recurrent": {4: "past"}}
    model.output_names = {"present.recurrent": {4: "present"}}
    record_calls(model, ["make_linear_attention"])
    model.make_gated_delta_net_gates_expansion = MethodType(lambda self, *args: ("q", "k", "v", "decay", "beta"), model)

    output = model.make_gated_delta_net_expansion(4, SimpleNamespace(), "conv", "b", "a")

    assert output == "/model/layers.4/linear_attn/LinearAttention/output_0"
    call = model.calls[0]
    assert call[0] == "make_linear_attention"
    assert call[2] == {
        "q_path": "q",
        "k_path": "k",
        "v_path": "v",
        "past_recurrent_state": "past",
        "present_recurrent_state": "present",
        "decay": "decay",
        "beta": "beta",
        "q_num_heads": 2,
        "kv_num_heads": 3,
        "update_rule": "gated_delta",
        "scale": 1.0,
    }


def test_qwen4_dense_linear_attention_layer_always_emits_gated_delta_net():
    model = object.__new__(Qwen4ExpTextModel)
    model.use_paged_attention = False
    model.io_dtype = ir.DataType.FLOAT16
    model.linear_conv_dim = 8
    model.input_names = {"past.conv": {2: "past.conv"}}
    model.output_names = {"present.conv": {2: "present.conv"}}
    calls = []
    model.make_linear_attention_input_proj = MethodType(
        lambda self, *args: ("z", "b", "a", "conv_input", "conv_weight"), model
    )
    model.make_initializer = MethodType(lambda self, *args, **kwargs: None, model)
    model.make_causal_conv_with_state = MethodType(lambda self, *args, **kwargs: None, model)
    model.make_transpose = MethodType(lambda self, *args, **kwargs: None, model)
    model.make_gated_delta_net_layer = MethodType(
        lambda self, *args: calls.append(("gated_delta_net", args)) or "gdn_output", model
    )
    model.make_linear_attention_output_proj = MethodType(lambda self, *args: calls.append(("output_proj", args)), model)
    model.make_linear_attention = MethodType(
        lambda self, *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected expansion")), model
    )
    attention = SimpleNamespace()

    model.make_qwen_gated_delta_net(2, attention, "hidden_states")

    assert calls == [
        (
            "gated_delta_net",
            (
                2,
                attention,
                "/model/layers.2/linear_attn/conv_out/Transpose/output_0",
                "b",
                "a",
            ),
        ),
        ("output_proj", (2, attention, "gdn_output", "z")),
    ]


def test_dense_gated_delta_net_emits_compact_state_update():
    model = object.__new__(Qwen4ExpTextModel)
    model.io_dtype = ir.DataType.FLOAT16
    record_calls(model, ["make_cast", "make_node", "make_value"])

    model.make_gated_delta_net(
        "/gdn",
        q_path="qkv",
        k_path="",
        v_path="",
        decay="decay",
        beta="beta",
        gate_shape=["batch_size", "sequence_length", 48],
        initial_state="past",
        final_state="present",
        state_shape=["batch_size", 48, 128, 128],
        output_shape=["batch_size", "sequence_length", 48, 128],
        a_log="a_log",
        dt_bias="dt_bias",
        state_update_capacity=1,
        state_update_capture_count="capture_count",
        state_update_active="capture_active",
        state_update_capsule="state_update.0.recurrent_capsule",
        state_update_capsule_shape=["batch_size", 7216],
    )

    node_call = next(call for call in model.calls if call[0] == "make_node")
    assert node_call[1][0] == "GatedDeltaNet"
    assert node_call[2]["inputs"][9:] == ["capture_count", "capture_active"]
    assert node_call[2]["outputs"] == [
        "/gdn/output_0",
        "present",
        "state_update.0.recurrent_capsule",
    ]
    assert node_call[2]["state_update_capacity"] == 1


def test_qwen_attention_packs_gated_qkv_before_splitting():
    model = object.__new__(Qwen4ExpTextModel)
    model.use_paged_attention = False
    model.int4_customized_weight_config = {}
    model.quant_attrs = {"nodes_to_exclude": []}
    model.exact_quant_override_names = set()
    model.io_dtype = ir.DataType.FLOAT16
    model.q_size = 128
    model.kv_size = 32
    model.num_attn_heads = 4
    model.head_size = 32
    model.attention_attrs = {
        "use_matmul_in_attn": False,
        "use_packed_matmul": True,
        "q_norm": True,
        "k_norm": True,
    }
    projection = lambda output_size: SimpleNamespace(  # noqa: E731
        weight=torch.zeros(output_size, 64, dtype=torch.float16), bias=None
    )
    attention = SimpleNamespace(q_proj=projection(256), k_proj=projection(32), v_proj=projection(32))
    record_calls(model, ["make_attention_unpacked", "make_split", "make_reshape"])

    def make_packed_matmul(self, q_proj, k_proj, v_proj, basename, root_input):
        self.calls.append(("make_packed_matmul", (q_proj, k_proj, v_proj, basename, root_input), {}))
        return basename

    model.make_packed_matmul = MethodType(make_packed_matmul, model)

    model.make_attention_input_proj(3, attention, "hidden_states")

    packed = next(call for call in model.calls if call[0] == "make_packed_matmul")
    assert packed[1][4] == "hidden_states"
    qkv_split = next(call for call in model.calls if call[0] == "make_split")
    assert qkv_split[2]["inputs"][1] == "/model/constants/INT64/[256, 32, 32]"
    assert qkv_split[2]["shapes"] == [
        ["batch_size", "sequence_length", 256],
        ["batch_size", "sequence_length", 32],
        ["batch_size", "sequence_length", 32],
    ]
    assert model.q_size == 128
    assert model.attention_attrs["q_path"] == "/model/layers.3/attn/q_proj/Reshape/output_0"
    assert model.attention_attrs["k_path"] == "/model/layers.3/attn/qkv_proj/Split/output_1"
    assert model.attention_attrs["v_path"] == "/model/layers.3/attn/qkv_proj/Split/output_2"


def test_qwen_linear_attention_packs_qkv_and_z():
    model = object.__new__(Qwen4ExpTextModel)
    model.io_dtype = ir.DataType.FLOAT16
    model.onnx_dtype = ir.DataType.FLOAT16
    model.quant_attrs = {"nodes_to_exclude": []}
    model.exact_quant_override_names = set()
    model.make_hidden_state_shape = MethodType(
        lambda self, last_dim: ["batch_size", "sequence_length", last_dim], model
    )
    record_calls(model, ["make_matmul", "make_split"])
    attention = SimpleNamespace(
        in_proj_qkv=SimpleNamespace(weight=torch.ones((10, 8))),
        in_proj_z=SimpleNamespace(weight=torch.full((6, 8), 2.0)),
    )

    qkv_name, z_name = model.make_linear_attention_qkv_z_proj(3, attention, "hidden_states")

    matmul = next(call for call in model.calls if call[0] == "make_matmul")
    assert matmul[1][0].weight.shape == (16, 8)
    torch.testing.assert_close(matmul[1][0].weight[:10], attention.in_proj_qkv.weight)
    torch.testing.assert_close(matmul[1][0].weight[10:], attention.in_proj_z.weight)
    assert matmul[1][1:] == ("/model/layers.3/linear_attn/qkv_z_proj/MatMul", "hidden_states")
    split = next(call for call in model.calls if call[0] == "make_split")
    assert split[1][1][1] == "/model/constants/INT64/[10, 6]"
    assert split[1][2] == [
        "/model/layers.3/linear_attn/qkv_proj/MatMul/output_0",
        "/model/layers.3/linear_attn/z_proj/MatMul/output_0",
    ]
    assert qkv_name == "/model/layers.3/linear_attn/qkv_proj/MatMul/output_0"
    assert z_name == "/model/layers.3/linear_attn/z_proj/MatMul/output_0"


def test_qwen_linear_attention_packs_prequantized_qkv_and_z():
    model = object.__new__(Qwen4ExpTextModel)
    model.io_dtype = ir.DataType.FLOAT16
    model.onnx_dtype = ir.DataType.INT4
    model.quant_attrs = {"nodes_to_exclude": [], "use_qdq": False}
    model.exact_quant_override_names = set()
    model.make_hidden_state_shape = MethodType(
        lambda self, last_dim: ["batch_size", "sequence_length", last_dim], model
    )
    record_calls(model, ["make_matmul_nbits", "make_split"])

    def projection(out_features, value):
        return SimpleNamespace(
            qweight=torch.full((out_features, 2, 2), value, dtype=torch.int32),
            scales=torch.full((out_features, 2), float(value)),
            qzeros=torch.full((out_features, 2), value, dtype=torch.int32),
            g_idx=None,
            in_features=8,
            out_features=out_features,
            bits=4,
            group_size=4,
        )

    attention = SimpleNamespace(in_proj_qkv=projection(10, 1), in_proj_z=projection(6, 2))
    model.make_linear_attention_qkv_z_proj(3, attention, "hidden_states")

    matmul = next(call for call in model.calls if call[0] == "make_matmul_nbits")
    packed = matmul[1][0]
    assert packed.qweight.shape == (16, 2, 2)
    assert packed.scales.shape == (16, 2)
    assert packed.qzeros.shape == (16, 2)
    assert packed.out_features == 16
    assert torch.all(packed.qweight[:10] == 1)
    assert torch.all(packed.qweight[10:] == 2)
    assert matmul[1][1:] == ("/model/layers.3/linear_attn/qkv_z_proj/MatMul", "hidden_states")


def test_qwen_linear_attention_packs_a_and_b():
    model = object.__new__(Qwen4ExpTextModel)
    model.io_dtype = ir.DataType.FLOAT16
    model.make_hidden_state_shape = MethodType(
        lambda self, last_dim: ["batch_size", "sequence_length", last_dim], model
    )
    record_calls(model, ["make_matmul", "make_split", "exclude_node_from_quantization"])
    attention = SimpleNamespace(
        in_proj_a=SimpleNamespace(weight=torch.ones((3, 8))),
        in_proj_b=SimpleNamespace(weight=torch.full((5, 8), 2.0)),
    )

    b_name, a_name = model.make_linear_attention_a_b_proj(3, attention, "hidden_states")

    matmul = next(call for call in model.calls if call[0] == "make_matmul")
    assert matmul[1][0].weight.shape == (8, 8)
    torch.testing.assert_close(matmul[1][0].weight[:3], attention.in_proj_a.weight)
    torch.testing.assert_close(matmul[1][0].weight[3:], attention.in_proj_b.weight)
    assert matmul[1][1:] == ("/model/layers.3/linear_attn/a_b_proj/MatMul", "hidden_states")
    split = next(call for call in model.calls if call[0] == "make_split")
    assert split[1][1][1] == "/model/constants/INT64/[3, 5]"
    assert split[1][2] == [
        "/model/layers.3/linear_attn/a_proj/MatMul/output_0",
        "/model/layers.3/linear_attn/b_proj/MatMul/output_0",
    ]
    exclusions = [call[1][0] for call in model.calls if call[0] == "exclude_node_from_quantization"]
    assert exclusions == ["/model/layers.3/linear_attn/a_b_proj/MatMul"]
    assert b_name == "/model/layers.3/linear_attn/b_proj/MatMul/output_0"
    assert a_name == "/model/layers.3/linear_attn/a_proj/MatMul/output_0"


def test_qwen_attention_emits_packed_qkv_with_separate_gate_and_indexer_qk():
    model = object.__new__(Qwen4ExpTextModel)
    model.use_paged_attention = False
    model.io_dtype = ir.DataType.FLOAT16
    model.q_size = 128
    model.kv_size = 32
    model.num_attn_heads = 4
    model.head_size = 32
    model.attention_attrs = {"use_packed_matmul": True}
    model.int4_customized_weight_config = {}
    model.quant_attrs = {"nodes_to_exclude": []}
    model.exact_quant_override_names = set()
    projection = lambda output_size, offset=0: SimpleNamespace(  # noqa: E731
        weight=torch.arange(offset, offset + output_size, dtype=torch.float16).unsqueeze(1).expand(-1, 64),
        bias=None,
        out_features=output_size,
    )
    attention = SimpleNamespace(q_proj=projection(256), k_proj=projection(32, 300), v_proj=projection(32, 400))
    indexer_proj = projection(40, 500)
    record_calls(model, ["make_matmul", "make_split"])

    def make_packed_matmul_class(self, *projections):
        self.calls.append(("make_packed_matmul_class", projections, {}))
        return SimpleNamespace()

    model.make_packed_matmul_class = MethodType(make_packed_matmul_class, model)

    model.make_attention_input_proj(3, attention, "hidden_states", indexer_proj=indexer_proj)

    packed = next(call for call in model.calls if call[0] == "make_packed_matmul_class")
    q_proj, k_proj, v_proj = packed[1]
    assert (k_proj, v_proj) == (attention.k_proj, attention.v_proj)
    expected_q_rows = torch.cat([torch.arange(head * 64, head * 64 + 32) for head in range(4)])
    torch.testing.assert_close(q_proj.weight[:, 0], expected_q_rows.to(torch.float16))

    matmuls = [call for call in model.calls if call[0] == "make_matmul"]
    assert [call[1][1] for call in matmuls] == [
        "/model/layers.3/attn/qkv_proj/MatMul",
        "/model/layers.3/attn/gate_proj/MatMul",
        "/model/layers.3/attn/indexer/index_qk_proj/MatMul",
    ]
    expected_gate_rows = expected_q_rows + 32
    torch.testing.assert_close(matmuls[1][1][0].weight[:, 0], expected_gate_rows.to(torch.float16))
    assert not any(call[0] == "make_split" for call in model.calls)
    assert model.attention_attrs["q_path"] == "/model/layers.3/attn/qkv_proj/MatMul/output_0"
    assert model.attention_attrs["k_path"] == ""
    assert model.attention_attrs["v_path"] == ""
    assert model.attention_attrs["gate_path"] == "/model/layers.3/attn/gate_proj/MatMul/output_0"
    assert model.attention_attrs["indexer_qk_path"] == ("/model/layers.3/attn/indexer/index_qk_proj/MatMul/output_0")


def test_packed_matmul_class_concatenates_four_int4_projections():
    model = object.__new__(Qwen4ExpTextModel)
    model.onnx_dtype = ir.DataType.INT4

    def projection(output_size, value):
        return SimpleNamespace(
            qweight=torch.full((output_size, 2, 16), value, dtype=torch.uint8),
            scales=torch.full((output_size, 2), float(value), dtype=torch.float16),
            qzeros=torch.zeros((output_size, 2), dtype=torch.uint8),
            g_idx=None,
            in_features=64,
            out_features=output_size,
            bits=4,
            group_size=32,
        )

    projections = [projection(size, index + 1) for index, size in enumerate((8, 2, 2, 4))]

    packed = model.make_packed_matmul_class(*projections)

    assert packed.qweight.shape == (16, 2, 16)
    assert packed.scales.shape == (16, 2)
    assert packed.qzeros.shape == (16, 2)
    assert packed.in_features == 64
    assert packed.out_features == 16
    assert packed.bits == 4
    assert packed.group_size == 32
    assert [packed.qweight[offset, 0, 0].item() for offset in (0, 8, 10, 12)] == [1, 2, 3, 4]


def test_qwen_attention_deinterleaves_prequantized_q_and_gate_rows():
    model = object.__new__(Qwen4ExpTextModel)
    projection = SimpleNamespace(
        qweight=torch.arange(8).reshape(8, 1, 1),
        scales=torch.arange(8).reshape(8, 1),
        qzeros=torch.arange(8).reshape(8, 1),
        g_idx=None,
        in_features=4,
        out_features=8,
        bits=4,
        group_size=4,
    )

    query = model.select_projection_outputs(projection, torch.tensor([0, 1, 4, 5]))
    gate = model.select_projection_outputs(projection, torch.tensor([2, 3, 6, 7]))

    assert query.out_features == gate.out_features == 4
    assert query.qweight.flatten().tolist() == [0, 1, 4, 5]
    assert query.scales.flatten().tolist() == [0, 1, 4, 5]
    assert query.qzeros.flatten().tolist() == [0, 1, 4, 5]
    assert gate.qweight.flatten().tolist() == [2, 3, 6, 7]
    assert gate.scales.flatten().tolist() == [2, 3, 6, 7]
    assert gate.qzeros.flatten().tolist() == [2, 3, 6, 7]


def test_qwen_attention_projection_selection_does_not_mutate_torch_module():
    model = object.__new__(Qwen4ExpTextModel)
    projection = torch.nn.Linear(4, 8, bias=False)
    projection.weight.data.copy_(torch.arange(32).reshape(8, 4))
    original = projection.weight.detach().clone()

    query = model.select_projection_outputs(projection, torch.tensor([0, 1, 4, 5]))
    gate = model.select_projection_outputs(projection, torch.tensor([2, 3, 6, 7]))

    assert torch.equal(projection.weight, original)
    assert torch.equal(query.weight, original[[0, 1, 4, 5]])
    assert torch.equal(gate.weight, original[[2, 3, 6, 7]])


@pytest.mark.parametrize("block", [32, 64, 128])
def test_qwen4_compact_fp8_experts_preserve_block_scales_and_interleave_gate_up(block):
    from models.loaders.qwen4 import Qwen4ModeloptModel  # noqa: PLC0415

    loader = object.__new__(Qwen4ModeloptModel)
    loader.quant_type = "fp8"
    loader.quant_attrs = {
        "compact_fp8_to_int4": True,
        "compact_moe_block_size": block,
        "compact_moe_scale_dtype": torch.float16,
    }

    def projection(rows, cols, sign):
        codes = sign * torch.arange(-8, 8).repeat(rows, cols // 16)
        scales = torch.arange(1, rows * cols // (128 * 128) + 1).view(rows // 128, cols // 128) / 8
        expected = codes * scales.repeat_interleave(128, 0).repeat_interleave(128, 1)
        return SimpleNamespace(weight=codes.to(torch.float8_e4m3fn), weight_scale_inv=scales), expected

    def unpack(raw, scales):
        low, high = raw & 15, raw >> 4
        codes = torch.stack((low, high), dim=-1).flatten(-2).to(torch.float32)
        return (codes - 8) * scales.float().repeat_interleave(block, -1)

    experts, gate_up, down = [], [], []
    for sign in (1, -1):
        gate_proj, gate = projection(128, 256, sign)
        up_proj, up = projection(128, 256, -sign)
        down_proj, result = projection(256, 128, sign)
        experts.append(SimpleNamespace(gate_proj=gate_proj, up_proj=up_proj, down_proj=down_proj))
        gate_up.append(torch.stack((gate, up), dim=1).flatten(0, 1))
        down.append(result)
    packed = loader.prepare_qmoe_experts(experts)
    assert packed.quant_type == "int"
    assert packed.gate_up_qweight.shape == (2, 256, 128)
    assert packed.down_qweight.shape == (2, 256, 64)
    assert packed.gate_up_scales.min() < 0 < packed.gate_up_scales.max()
    torch.testing.assert_close(unpack(packed.gate_up_qweight, packed.gate_up_scales), torch.stack(gate_up))
    torch.testing.assert_close(unpack(packed.down_qweight, packed.down_scales), torch.stack(down))


def test_qwen4_compact_layers_load_on_demand_and_close_on_cancel(monkeypatch):
    from models.loaders.qwen4 import Qwen4ModeloptModel  # noqa: PLC0415

    loader = object.__new__(Qwen4ModeloptModel)
    loader.quant_attrs = {"compact_fp8_to_int4": True}
    loader.num_layers = 2
    loader.embedding, loader.lm_head = object(), object()
    events = []
    monkeypatch.setattr(loader, "make_layer", lambda index: events.append(index) or index)
    monkeypatch.setattr(loader, "close", lambda: events.append("closed"))

    modules = loader.modules()
    assert next(modules) is loader.embedding
    assert events == []
    assert next(modules) == 0
    assert events == [0]
    modules.close()
    assert events == [0, "closed"]

    events.clear()
    assert list(loader.modules()) == [loader.embedding, 0, 1, loader.lm_head]
    assert events == [0, 1, "closed"]


def test_qwen4_staged_experts_round_trip_to_self_contained_external_data(tmp_path):
    model = object.__new__(Qwen4ExpTextModel)
    model.cache_dir = str(tmp_path / "cache")
    model.filename = "model.onnx"
    model.quant_type = "fp8"
    model.onnx_dtype = ir.DataType.INT4
    model.moe_attrs = {"op_type": "QMoE", "quant_type": "int", "weights_prepacked": 0}
    model.ep = "webgpu"
    model.matmul_attrs = {"weights_prepacked": 0}
    model.quant_attrs = {
        "use_qdq": False,
        "nodes_to_exclude": [],
        "bits": 4,
        "matmul_block_size": 32,
        "is_symmetric": True,
        "accuracy_level": 0,
        "op_types_to_quantize": ("MatMul",),
    }
    graph = ir.Graph([], [], nodes=[], opset_imports={"": 21}, name="expert_weights")
    model.model = ir.Model(graph, ir_version=10)
    expected = []
    for layer in range(2):
        names = model.make_moe_expert_names(layer)
        for i, key in enumerate(("gate_up_weight", "gate_up_scales", "down_weight", "down_scales")):
            data = (np.arange(512) + 10 * layer + i).astype(np.float16 if "scales" in key else np.uint8)
            tensor = ir.tensor(data, name=names[key])
            value = ir.Value(name=tensor.name, type=ir.TensorType(tensor.dtype), shape=tensor.shape, const_value=tensor)
            graph.register_initializer(value)
            graph.outputs.append(value)
            expected.append(data)
        model.stage_compact_experts(layer)

    staging_dir = model.expert_storage.name
    out_dir_1 = tmp_path / "out1"
    out_dir_2 = tmp_path / "out2"
    out_dir_1.mkdir()
    out_dir_2.mkdir()

    model.save_model(str(out_dir_1))
    assert not hasattr(model, "expert_storage")
    assert not (tmp_path / staging_dir).exists()

    # Re-saving to the same directory (retry) and to a second directory must both succeed after staging cleanup.
    model.save_model(str(out_dir_1))
    model.save_model(str(out_dir_2))

    for out_dir in (out_dir_1, out_dir_2):
        reloaded = ir.load(out_dir / "model.onnx")
        assert len(reloaded.graph.outputs) == len(expected)
        for output, data in zip(reloaded.graph.outputs, expected, strict=True):
            np.testing.assert_array_equal(output.const_value.numpy(), data)


def test_qwen_moe_emits_separate_shared_gate_up_and_router_matmuls():
    model = object.__new__(Qwen4ExpTextModel)
    model.use_paged_attention = False
    model.io_dtype = ir.DataType.FLOAT16
    model.hidden_size = 64
    model.intermediate_size = 256
    model.shared_expert_intermediate_size = 16
    model.moe_attrs = {"num_experts": 32}
    model.mlp_attrs = {}
    model.make_hidden_state_shape = MethodType(
        lambda self, last_dim: ["batch_size", "sequence_length", last_dim], model
    )
    projection = lambda output_size: SimpleNamespace(out_features=output_size, bias=None)  # noqa: E731
    shared_expert = SimpleNamespace(
        gate_proj=projection(16),
        up_proj=projection(16),
        down_proj=projection(64),
    )
    moe = SimpleNamespace(shared_expert=shared_expert, gate=projection(32))
    record_calls(
        model,
        [
            "make_split",
            "make_reshape",
            "make_activation",
            "make_mul",
            "make_matmul",
            "make_sigmoid",
            "make_mlp_proj_fused",
        ],
    )

    model.make_moe_router(3, moe, "hidden_states")
    output, gate = model.make_shared_expert(3, shared_expert, projection(1), "hidden_states")

    matmuls = [call[1][1] for call in model.calls if call[0] == "make_matmul"]
    assert matmuls == [
        "/model/layers.3/moe/router/MatMul",
        "/model/layers.3/mlp/gate_proj/MatMul",
        "/model/layers.3/mlp/up_proj/MatMul",
        "/model/layers.3/mlp/down_proj/MatMul",
        "/model/layers.3/shared_expert_gate/MatMul",
    ]
    assert not any(call[0] == "make_split" for call in model.calls)
    router_reshape = next(call for call in model.calls if call[0] == "make_reshape")
    assert router_reshape[1][1][0] == "/model/layers.3/moe/router/MatMul/output_0"
    mul = next(call for call in model.calls if call[0] == "make_mul")
    assert mul[1][1][1] == "/model/layers.3/mlp/up_proj/MatMul/output_0"
    assert output == "/model/layers.3/mlp/down_proj/MatMul/output_0"
    assert gate == "/model/layers.3/shared_expert_gate/Sigmoid/output_0"


def emitted_nodes(model):
    return [(args[0], kwargs) for method, args, kwargs in model.calls if method == "make_node"]


def test_mtp_residual_linear_shared_preserves_hyper_connection_shape():
    model = object.__new__(Qwen4ExpMTPTextModel)
    model.io_dtype = ir.DataType.FLOAT16
    model.use_paged_attention = False
    model.hidden_size = 8
    model.layernorm_attrs = {"add_offset": 1.0, "epsilon": 1e-6}
    model.hyper_connection_attrs = {"num_branches": 4, "hidden_size": 32}
    model.input_names = {"input_ids": "input_ids", "hidden_states": "hidden_states"}
    model.mtp_weights = SimpleNamespace(
        embedding=SimpleNamespace(weight=torch.ones((16, 8))),
        fc_embedding=SimpleNamespace(weight=torch.ones((8, 8))),
        fc_hidden=SimpleNamespace(weight=torch.ones((8, 8))),
        pre_fc_norm_embedding=SimpleNamespace(weight=torch.ones(8)),
        pre_fc_norm_hidden=SimpleNamespace(weight=torch.ones(32)),
    )
    record_calls(
        model,
        [
            "make_initializer",
            "make_node",
            "make_value",
            "make_reshape",
            "make_matmul",
            "make_unsqueeze",
            "make_add",
            "make_layernorm_subgraph",
        ],
    )
    model.make_hidden_state_shape = MethodType(
        lambda self, last_dim=None: ["batch_size", "sequence_length", last_dim or self.hidden_size], model
    )
    model.make_branchwise_rms_norm = MethodType(lambda self, *args: "hidden_norm", model)

    output = model.make_mtp_input_projection()

    norm_weight = next(
        call
        for call in model.calls
        if call[0] == "make_initializer" and call[1][1] == "model.mtp.pre_fc_norm_embedding.weight"
    )
    torch.testing.assert_close(norm_weight[1][0], torch.full((8,), 2.0))
    norm = next(call for call in model.calls if call[0] == "make_layernorm_subgraph")
    assert norm[2]["op_type"] == "SimplifiedLayerNormalization"
    assert norm[2]["inputs"] == ["/model/mtp/embed_tokens/Gather/output_0", "model.mtp.pre_fc_norm_embedding.weight"]
    hidden_projection = next(
        call for call in model.calls if call[0] == "make_matmul" and call[1][1].endswith("fc_hidden/MatMul")
    )
    assert hidden_projection[2]["output_shape"] == ["batch_size", "sequence_length", 4, 8]
    fusion = next(call for call in model.calls if call[0] == "make_add")
    assert fusion[1][3] == ["batch_size", "sequence_length", 4, 8]
    assert output == "/model/mtp/input_fusion/Reshape/output_0"


def test_paged_branchwise_norm_emits_fused_op():
    model = object.__new__(Qwen4ExpTextModel)
    model.use_paged_attention = True
    model.io_dtype = ir.DataType.FLOAT16
    model.hyper_connection_attrs = {"num_branches": 2}
    model.layernorm_attrs = {"epsilon": 1e-6}
    record_calls(model, ["make_initializer", "make_node", "make_value"])

    model.make_branchwise_rms_norm("/norm", "hidden_states", SimpleNamespace(weight=torch.zeros(16)), 8)

    initializers = [call for call in model.calls if call[0] == "make_initializer"]
    assert initializers[0][1][0].shape == (16,)
    assert torch.equal(initializers[0][1][0], torch.ones(16))
    norm = emitted_nodes(model)[0]
    assert norm[0] == "BranchwiseRMSNorm"
    assert norm[1]["inputs"] == ["hidden_states", "norm.weight"]
    assert norm[1]["domain"] == "com.microsoft"
    assert norm[1]["num_branches"] == 2
    assert norm[1]["epsilon"] == 1e-6


def test_dense_branchwise_norm_emits_fused_op():
    model = object.__new__(Qwen4ExpTextModel)
    model.use_paged_attention = False
    model.io_dtype = ir.DataType.BFLOAT16
    model.hyper_connection_attrs = {"num_branches": 4}
    model.layernorm_attrs = {"epsilon": 1e-6}
    record_calls(model, ["make_initializer", "make_node", "make_value"])

    output = model.make_branchwise_rms_norm("/norm", "hidden_states", SimpleNamespace(weight=torch.zeros(32)), 8)

    assert output == "/norm/output_0"
    norm = emitted_nodes(model)[0]
    assert norm[0] == "BranchwiseRMSNorm"
    assert norm[1]["num_branches"] == 4


def test_hyper_connection_emits_fused_ops():
    model = object.__new__(Qwen4ExpTextModel)
    model.use_paged_attention = False
    model.io_dtype = ir.DataType.FLOAT16
    model.hyper_connection_attrs = {"num_branches": 4, "hidden_size": 32}
    model.hidden_size = 8
    record_calls(
        model,
        [
            "make_matmul",
            "make_div",
            "make_sigmoid",
            "make_mul",
            "make_reshape",
            "make_split",
            "make_node",
            "make_value",
        ],
    )
    model.make_branchwise_rms_norm = MethodType(lambda self, *args: "normalized", model)
    weights = SimpleNamespace(
        input_mix_weight_down=SimpleNamespace(out_features=4, weight=torch.ones((4, 8))),
        input_mix_weight_up=SimpleNamespace(),
        block_inject_weight=SimpleNamespace(out_features=4, weight=torch.full((4, 8), 2.0)),
        hc_norm=SimpleNamespace(),
    )

    model.make_hyper_connection_mix(0, weights, "hidden_states", "attn")

    nodes = emitted_nodes(model)
    assert [op_type for op_type, _ in nodes] == ["ScaledSiLU", "HyperConnectionPreMix"]
    assert nodes[0][1]["inputs"] == ["/model/layers.0/attn_hyper_connection/input_mix_weight_down/MatMul/output_0"]
    assert nodes[0][1]["alpha"] == 0.25
    assert nodes[1][1]["inputs"] == [
        "normalized",
        "/model/layers.0/attn_hyper_connection/input_mix_weight_up/Sigmoid/output_0",
    ]
    assert nodes[1][1]["num_branches"] == 4
    assert nodes[1][1]["reduction_scale"] == 0.25
    matmuls = [call for call in model.calls if call[0] == "make_matmul"]
    assert matmuls[0][1][0].weight.shape == (8, 8)
    torch.testing.assert_close(matmuls[0][1][0].weight[:4], weights.input_mix_weight_down.weight)
    torch.testing.assert_close(matmuls[0][1][0].weight[4:], weights.block_inject_weight.weight)
    assert matmuls[0][1][1:] == (
        "/model/layers.0/attn_hyper_connection/input_mix_down_block_inject/MatMul",
        "normalized",
    )
    assert matmuls[1][1][2] == "/model/layers.0/attn_hyper_connection/input_mix_weight_down/SiLU/output_0"
    split = next(call for call in model.calls if call[0] == "make_split")
    assert split[1][1][1] == "/model/constants/INT64/[4, 4]"
    assert split[1][2] == [
        "/model/layers.0/attn_hyper_connection/input_mix_weight_down/MatMul/output_0",
        "/model/layers.0/attn_hyper_connection/block_inject_weight/MatMul/output_0",
    ]


@pytest.mark.parametrize("output_name", [None, "hidden_states_out"])
def test_hyper_connection_injection_emits_fused_post_mix(output_name):
    model = object.__new__(Qwen4ExpTextModel)
    model.use_paged_attention = False
    model.io_dtype = ir.DataType.FLOAT16
    model.hyper_connection_attrs = {"num_branches": 4, "hidden_size": 32}
    model.hidden_size = 8
    record_calls(model, ["make_node", "make_value"])

    output = model.make_hyper_connection_injection(
        0, "block_output", "hyper_input", "injection_weights", "attn", output_name=output_name
    )

    assert output == (output_name or "/model/layers.0/attn_hyper_connection/injection/output_0")
    post_mix = emitted_nodes(model)[0]
    assert post_mix[0] == "HyperConnectionPostMix"
    assert post_mix[1]["inputs"] == ["hyper_input", "block_output", "injection_weights"]
    assert post_mix[1]["outputs"] == [output]
    assert post_mix[1]["domain"] == "com.microsoft"
    assert post_mix[1]["num_branches"] == 4


@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("pre_final", [False, True])
def test_final_hidden_states_output_connects_to_post_mix(paged, pre_final):
    model = object.__new__(Qwen4ExpMTPTextModel)
    model.use_paged_attention = paged
    model.io_dtype = ir.DataType.FLOAT16
    model.hyper_connection_attrs = {
        "num_branches": 4,
        "hidden_size": 32,
        "tile_first_hidden_state": False,
        "emit_pre_final_hidden_states": pre_final,
    }
    model.hidden_size = 8
    model.num_layers = 1
    model.layer_types = ["indexed_attention"]
    model.ple_attrs = {"layer_ids": set()}
    model.include_hidden_states = True
    model.exclude_lm_head = False
    model.output_names = {"hidden_states": "hidden_states_out"}
    model.layernorm_attrs = {"root_input": "hidden_states", "skip_input": "attention_output"}
    record_calls(
        model, ["make_node", "make_value", "make_qwen_sparse_attention", "make_moe_preprocessing", "make_moe_router"]
    )
    model.get_attn_module = MethodType(lambda self, *args: object(), model)
    model.get_moe_module = MethodType(lambda self, *args: object(), model)
    model.make_moe_subgraph = MethodType(lambda self, *args: "moe_output", model)
    model.get_final_hyper_connection_mixer = MethodType(lambda self: object(), model)

    def mix(self, layer_id, weights, root_input, location, combine=True):
        self.calls.append(("mix", (layer_id, root_input, location), {"combine": combine}))
        if location == "final":
            Model.make_value(self, "final_output", self.io_dtype, [1, 8])
        return "final_output" if location == "final" else ("mixed", "residual", "injection")

    model.values = {}
    model.make_hyper_connection_mix = MethodType(mix, model)
    layer = SimpleNamespace(attn_hyper_connection=object(), mlp_hyper_connection=object())
    model.make_layer(0, layer)

    nodes = emitted_nodes(model)
    post_mix = [kwargs for op_type, kwargs in nodes if op_type == "HyperConnectionPostMix"][-1]
    identities = [kwargs for op_type, kwargs in nodes if op_type == "Identity"]
    final_mix = next(args for method, args, _ in model.calls if method == "mix" and args[2] == "final")
    assert final_mix[1] == post_mix["outputs"][0]
    if pre_final:
        assert post_mix["outputs"] == ["hidden_states_out"]
        assert not identities
        assert model.layernorm_attrs["root_input"] == "hidden_states_out"
        assert model.layernorm_attrs["output_0"] == "final_output"
    else:
        assert not identities
        assert model.values["hidden_states_out"].name == "hidden_states_out"
        assert model.layernorm_attrs["output_0"] == "hidden_states_out"


@pytest.mark.parametrize("ep", ["dml", "trt-rtx"])
def test_qwen_hyper_connection_expansions_use_provider_normalization(ep):
    model = object.__new__(Qwen4ExpTextModel)
    model.use_paged_attention = False
    model.io_dtype = ir.DataType.FLOAT16
    model.hyper_connection_attrs = {"num_branches": 4}
    model.hidden_size = 8
    model.layernorm_attrs = {"epsilon": 1e-6}
    grouped_value = SimpleNamespace(shape=ir.Shape(["batch_size", "sequence_length", 4, 8]))
    model.values = {"/norm/Reshape/output_0": grouped_value, "/norm/Cast/output_0": grouped_value}
    model.ep = ep
    model.extra_options = {}
    model.make_ep_expansions_init()
    record_calls(
        model,
        [
            "make_add",
            "make_div",
            "make_initializer",
            "make_mul",
            "make_node",
            "make_reduce_mean",
            "make_reshape",
            "make_sigmoid",
            "make_unsqueeze",
            "make_value",
        ],
    )

    model.make_branchwise_rms_norm("/norm", "streams", SimpleNamespace(weight=torch.zeros(32)), 8)
    model.make_scaled_silu("/silu", "down", ["batch_size", "sequence_length", 4], 4)
    model.make_hyper_connection_pre_mix("/pre", "normalized", "pre_mix", ["batch_size", "sequence_length"], 4)
    model.make_hyper_connection_post_mix(
        "/post", "streams", "block_output", "post_mix", ["batch_size", "sequence_length"], 4
    )

    standard_nodes = [op_type for op_type, _ in emitted_nodes(model)]
    assert standard_nodes == (
        ["Cast", "Pow", "Sqrt", "Cast", "Mul", "Add"]
        if ep == "trt-rtx"
        else ["SimplifiedLayerNormalization", "Add"]
    )
    assert all(onnx.defs.has(op_type) for op_type in standard_nodes if op_type != "SimplifiedLayerNormalization")
    assert not {
        "BranchwiseRMSNorm",
        "ScaledSiLU",
        "HyperConnectionPreMix",
        "HyperConnectionPostMix",
    }.intersection(standard_nodes)
    assert [call[0] for call in model.calls].count("make_reshape") == 5
    assert [call[0] for call in model.calls].count("make_mul") == (5 if ep == "trt-rtx" else 4)
    assert [call[0] for call in model.calls].count("make_reduce_mean") == (2 if ep == "trt-rtx" else 1)
    assert [call[0] for call in model.calls].count("make_add") == (1 if ep == "trt-rtx" else 0)


def test_gated_rms_norm_emits_configured_activation():
    model = object.__new__(Qwen4ExpTextModel)
    model.io_dtype = ir.DataType.FLOAT16
    model.attention_attrs = {"output_gate_type": "sigmoid"}
    record_calls(model, ["make_node", "make_value"])

    model.make_gated_rms_norm(
        "/gated_norm",
        "hidden_states",
        "norm_scale",
        "output_gate",
        ["num_tokens", 16],
        epsilon=1e-6,
    )

    gated_norm = emitted_nodes(model)[0]
    assert gated_norm[0] == "GatedRMSNorm"
    assert gated_norm[1]["inputs"] == ["hidden_states", "norm_scale", "output_gate"]
    assert gated_norm[1]["epsilon"] == 1e-6
    assert gated_norm[1]["activation"] == "sigmoid"


@pytest.mark.parametrize("paged", [False, True])
def test_multimodal_sparse_attention_uses_history_tables_and_explicit_mrope(paged):
    model = make_sparse_model(paged)
    model.sparse_rotary_attrs = {"multimodal": True}
    model.make_sparse_mrope_projections = MethodType(
        lambda self, *args: self.attention_attrs.update(q_path="rotated_q", k_path="rotated_k", v_path="v"), model
    )
    model.make_indexer_mrope_caches = MethodType(lambda self, *args: ("history_cos", "history_sin"), model)
    model.make_qwen_sparse_attention(3, make_attention(), "hidden_states")
    nodes = dict(emitted_nodes(model))
    indexer = nodes["PackedSparseAttentionIndexer" if paged else "SparseAttentionIndexer"]
    assert indexer["inputs"][4:6] == ["history_cos", "history_sin"]
    executor = nodes["SparsePagedAttention" if paged else "DynamicSparseAttention"]
    assert executor["inputs"][:3] == ["rotated_q", "rotated_k", "v"]
    assert executor["do_rotary"] == 0
    rotary_start = 14 if paged else 11
    assert executor["inputs"][rotary_start : rotary_start + 5] == [""] * 5
    assert not any(method == "make_gather" and args[1][0] == "position_ids" for method, args, _ in model.calls)


def test_dense_qwen_sparse_attention_emits_indexer_and_dynamic_executor():
    model = make_sparse_model(paged=False)

    model.make_qwen_sparse_attention(3, make_attention(), "hidden_states")

    nodes = emitted_nodes(model)
    op_types = [op_type for op_type, _ in nodes]
    assert "QwenSparseAttention" not in op_types
    assert op_types[-2:] == ["SparseAttentionIndexer", "DynamicSparseAttention"]

    indexer = nodes[-2][1]
    assert indexer["inputs"] == [
        "index_qk",
        "",
        "model.layers.3.attn.indexer.q_norm.weight",
        "model.layers.3.attn.indexer.k_norm.weight",
        "cos_cache",
        "sin_cache",
        "",
        "past.3.indexer_key",
        "",
        "",
        "",
        "",
        "past_sequence_length",
    ]
    assert indexer["outputs"] == [
        "/model/layers.3/attn/SparseAttentionIndexer/output_0",
        "present.3.indexer_key",
    ]
    assert indexer["policy_mode"] == "qsa"
    assert indexer["token_budget"] == 32
    assert indexer["compress_ratio"] == 4
    assert not any(op_type == "SimplifiedLayerNormalization" for op_type, _ in nodes)

    attention = nodes[-1][1]
    assert attention["inputs"][:3] == ["packed_qkv", "", ""]
    casts = [call for call in model.calls if call[0] == "make_cast"]
    assert not casts
    assert attention["inputs"][7:11] == [
        "/model/layers.3/attn/SparseAttentionIndexer/Flatten/output_0",
        "/model/layers.3/attn/SparseAttentionIndexer/CountsFlatten/output_0",
        "seqlens/output_0",
        "total_length/output_0",
    ]
    assert attention["inputs"][11:13] == ["cos_cache", "sin_cache"]
    assert attention["inputs"][13] == "/model/layers.3/attn/DynamicSparseAttention/position_ids/Gather/output_0"
    assert attention["inputs"][20] == "output_gate"
    assert not any(method in ("make_sigmoid", "make_mul") for method, _, _ in model.calls)
    position_gather = next(
        call
        for call in model.calls
        if call[0] == "make_gather" and call[1][0].endswith("DynamicSparseAttention/position_ids/Gather")
    )
    assert position_gather[1][1] == ["position_ids", "/model/constants/INT64/0"]
    assert position_gather[1][3] == ["batch_size", "sequence_length"]
    assert position_gather[2]["axis"] == 0
    assert attention["outputs"] == [
        "/model/layers.3/attn/DynamicSparseAttention/output_0",
        "present_key",
        "present_value",
    ]
    assert attention["is_causal"] == 1
    assert attention["attention_mode"] == "selected_only"
    assert attention["selected_kv_source"] == "main"


def test_dense_sparse_attention_keeps_unfused_gate_on_other_providers():
    model = make_sparse_model(paged=False)
    model.ep = "cpu"
    model.make_qwen_sparse_attention(3, make_attention(), "hidden_states")
    attention = next(kwargs for op_type, kwargs in emitted_nodes(model) if op_type == "DynamicSparseAttention")
    assert len(attention["inputs"]) == 17
    gate = next(args for method, args, _ in model.calls if method == "make_sigmoid")
    assert gate[1] == "output_gate"
    assert any(method == "make_mul" for method, _, _ in model.calls)


def test_paged_qwen_sparse_attention_emits_packed_indexer_and_shared_attention_schema():
    model = make_sparse_model(paged=True)

    model.make_qwen_sparse_attention(3, make_attention(), "hidden_states")

    nodes = emitted_nodes(model)
    assert [op_type for op_type, _ in nodes] == ["PackedSparseAttentionIndexer", "SparsePagedAttention"]
    indexer = nodes[0][1]
    assert indexer["inputs"][:8] == [
        "/model/layers.3/attn/PackedSparseAttentionIndexer/query",
        "/model/layers.3/attn/PackedSparseAttentionIndexer/key",
        "model.layers.3.attn.indexer.q_norm.weight",
        "model.layers.3.attn.indexer.k_norm.weight",
        "cos_cache",
        "sin_cache",
        "cumulative_sequence_lengths",
        "past_sequence_lengths",
    ]
    assert indexer["inputs"][12:] == [
        "past.3.indexer_key",
        "past.3.indexer_kv_buffer",
        "",
        "past.3.indexer_state_lengths",
    ]
    assert indexer["outputs"] == [
        "/model/layers.3/attn/PackedSparseAttentionIndexer/output_0",
        "/model/layers.3/attn/PackedSparseAttentionIndexer/output_1",
        "present.3.indexer_key",
        "present.3.indexer_kv_buffer",
        "",
        "present.3.indexer_state_lengths",
    ]
    assert indexer["state_capacity"] == 32
    assert indexer["token_budget"] == 32
    assert indexer["compress_ratio"] == 4

    split = next(call for call in model.calls if call[0] == "make_split")
    assert split[1][2] == [
        "/model/layers.3/attn/PackedSparseAttentionIndexer/query",
        "/model/layers.3/attn/PackedSparseAttentionIndexer/key",
    ]
    assert split[1][4] == [["num_tokens", 64], ["num_tokens", 16]]

    attention = nodes[1][1]
    assert len(attention["inputs"]) == 22
    assert attention["inputs"][5:11] == [
        "cumulative_sequence_lengths",
        "past_sequence_lengths",
        "block_table",
        "",
        "/model/layers.3/attn/PackedSparseAttentionIndexer/output_0",
        "/model/layers.3/attn/PackedSparseAttentionIndexer/output_1",
    ]
    assert attention["inputs"][14:19] == ["cos_cache", "sin_cache", "", "q_norm", "k_norm"]
    assert attention["inputs"][21] == "attention_metadata"
    assert attention["is_causal"] == 1
    assert "causal" not in attention


def test_paged_qwen_sparse_attention_appends_compact_update_abi():
    model = make_sparse_model(paged=True)
    model.context_length_attrs = {"state_update_capacity": 7}
    model.input_names.update(
        {
            "state_update.capture_count": "state_update_capture_count",
            "state_update.active": "state_update_active",
        }
    )
    model.output_names["state_update.indexer"] = {3: "state_update.3.indexer"}

    model.make_qwen_sparse_attention(3, make_attention(), "hidden_states")

    indexer = emitted_nodes(model)[0][1]
    assert indexer["inputs"][16:] == ["state_update_capture_count", "state_update_active"]
    assert indexer["outputs"][6] == "state_update.3.indexer"
    assert indexer["state_update_capacity"] == 7


def test_qwen_attention_gate_uses_resolved_attention_output():
    model = object.__new__(Qwen4ExpTextModel)
    model.io_dtype = ir.DataType.FLOAT16
    model.num_attn_heads = 8
    model.head_size = 16
    model.attention_attrs = {
        "gate_path": "/model/layers.3/attn/gate/Reshape/output_0",
        "o_path": "/model/layers.3/attn/DynamicSparseAttention/output_0",
    }
    model.layernorm_attrs = {"skip_input": ""}
    model.make_hidden_state_shape = MethodType(
        lambda self, last_dim: ["batch_size", "sequence_length", last_dim], model
    )
    record_calls(model, ["make_sigmoid", "make_mul", "make_matmul"])
    attention = SimpleNamespace(o_proj=SimpleNamespace(bias=None))

    model.make_attention_output_proj(3, attention, "hidden_states")

    gate = next(call for call in model.calls if call[0] == "make_mul")
    assert gate[1][1][0] == "/model/layers.3/attn/DynamicSparseAttention/output_0"


def make_ple_model(paged):
    model = object.__new__(Qwen4ExpTextModel)
    model.filename = "model.onnx"
    model.use_paged_attention = paged
    model.io_dtype = ir.DataType.FLOAT16
    model.hidden_size = 8
    model.hyper_connection_attrs = {"num_branches": 2, "hidden_size": 16}
    model.ple_attrs = {
        "embed_dim": 8,
        "ngram_size": 3,
        "heads_per_ngram": 2,
        "conv_kernel_size": 4,
        "conv_dilation": 3,
        "token_pad_id": 1,
    }
    model.layernorm_attrs = {"epsilon": 1e-5}
    model.values = {}
    model.input_names = {
        "input_ids": "input_ids",
        "attention_mask": "attention_mask",
        "engram_embeddings": "engram_embeddings",
        "past.ple_tokens": {1: "past.1.ple_tokens"},
        "past.ple_conv": {1: "past.1.ple_conv"},
        "cumulative_sequence_lengths": "cumulative_sequence_lengths",
    }
    model.output_names = {
        "present.ple_tokens": {1: "present.1.ple_tokens"},
        "present.ple_conv": {1: "present.1.ple_conv"},
    }
    record_calls(
        model,
        [
            "make_initializer",
            "make_node",
            "make_value",
            "make_gather",
            "make_unsqueeze",
            "make_reshape",
            "make_matmul",
            "make_add",
            "make_shape",
            "make_cast",
            "make_slice",
            "make_where",
            "make_concat",
            "make_sub",
            "make_mul",
        ],
    )
    norm = SimpleNamespace(weight=torch.zeros(16))
    ple = SimpleNamespace(
        key_proj=SimpleNamespace(),
        value_proj=SimpleNamespace(),
        norm_key=norm,
        norm_query=norm,
        norm_conv=norm,
        conv1d=SimpleNamespace(weight=torch.zeros((16, 1, 4))),
    )
    return model, ple


def test_dense_ple_emits_verified_contrib_schemas():
    model, ple = make_ple_model(paged=False)

    model.make_ple(1, ple, "hidden_states")

    assert not getattr(model, "external_data_files", {})

    nodes = emitted_nodes(model)
    assert not any(op in {"NGramHashMapping", "VarlenNGramHashMapping", "GatherBlockQuantized"} for op, _ in nodes)
    assert not any(method == "make_initializer" and "ngram_embedding" in args[1] for method, args, _ in model.calls)
    gate = next(kwargs for op_type, kwargs in nodes if op_type == "EngramGate")
    assert len(gate["inputs"]) == 6
    assert gate["outputs"] == [
        "/model/layers.1/ple/EngramGate/output_0",
        "/model/layers.1/ple/EngramGate/output_1",
    ]
    assert "hc_count" not in gate

    conv = next(kwargs for op_type, kwargs in nodes if op_type == "CausalConvWithState")
    assert conv["inputs"] == [
        "/model/layers.1/ple/EngramGate/FlattenNormed/output_0",
        "model.layers.1.ple.conv1d.weight",
        "",
        "past.1.ple_conv",
    ]
    assert conv["dilation"] == 3
    assert conv["channels_last"] == 1


def test_paged_ple_consumes_standalone_embeddings():
    model, ple = make_ple_model(paged=True)

    model.make_ple(1, ple, "hidden_states")

    nodes = emitted_nodes(model)
    assert not any(op in {"NGramHashMapping", "VarlenNGramHashMapping", "GatherBlockQuantized"} for op, _ in nodes)
    assert not any(method == "make_initializer" and "ngram_embedding" in args[1] for method, args, _ in model.calls)
    conv = next(kwargs for op_type, kwargs in nodes if op_type == "VarlenCausalConvWithState")
    assert conv["inputs"] == [
        "/model/layers.1/ple/EngramGate/FlattenNormed/output_0",
        "model.layers.1.ple.conv1d.weight",
        "cumulative_sequence_lengths",
        "",
        "past.1.ple_conv",
    ]
    assert conv["outputs"] == [
        "/model/layers.1/ple/VarlenCausalConvWithState/output_0",
        "present.1.ple_conv",
    ]
    assert conv["dilation"] == 3
    assert not any(op_type == "CausalConvWithState" for op_type, _ in nodes)


@pytest.mark.parametrize("compact_fp8_export", [False, True])
def test_paged_ple_appends_compact_token_and_conv_updates(compact_fp8_export):
    model, ple = make_ple_model(paged=True)
    model.compact_fp8_export = compact_fp8_export
    model.context_length_attrs = {"state_update_capacity": 7}
    model.input_names.update(
        {
            "state_update.capture_count": "state_update_capture_count",
            "state_update.active": "state_update_active",
        }
    )
    model.output_names.update(
        {
            "state_update.ple_tokens": {1: "state_update.1.ple_tokens"},
            "state_update.ple_conv_value": {1: "state_update.1.ple_conv_value"},
        }
    )
    model.output_shapes = {"state_update.ple_conv_value": ["batch_size", 7, 16]}

    model.make_ple(1, ple, "hidden_states")

    nodes = emitted_nodes(model)
    assert not any(op in {"NGramHashMapping", "VarlenNGramHashMapping", "GatherBlockQuantized"} for op, _ in nodes)
    updates = next(kwargs for op, kwargs in nodes if op == "Where" and kwargs["name"].endswith("token_state/Output"))
    assert updates["outputs"] == ["state_update.1.ple_tokens"]
    conv = next(kwargs for op_type, kwargs in nodes if op_type == "VarlenCausalConvWithState")
    expected_capture = ["state_update_capture_count"]
    if not compact_fp8_export:
        expected_capture.append("state_update_active")
    assert conv["inputs"][5:] == expected_capture
    assert conv["outputs"][2] == "state_update.1.ple_conv_value"
    assert conv["state_update_capacity"] == 7
    projections = [
        args
        for method, args, _ in model.calls
        if method == "make_matmul" and args[1].endswith(("/key_proj/MatMul", "/value_proj/MatMul"))
    ]
    assert len(projections) == 2
    assert all(args[2] == "engram_embeddings" for args in projections)


def test_paged_ple_emits_packed_engram_gate_shapes():
    model, ple = make_ple_model(paged=True)

    model.make_ple(1, ple, "hidden_states")

    gate = next(kwargs for op_type, kwargs in emitted_nodes(model) if op_type == "EngramGate")
    assert gate["inputs"][:3] == [
        "/model/layers.1/ple/EngramGate/input_0/Unsqueeze/output_0",
        "/model/layers.1/ple/EngramGate/input_1/Unsqueeze/output_0",
        "/model/layers.1/ple/EngramGate/input_2/Unsqueeze/output_0",
    ]

    reshapes = {args[0]: args for method, args, _ in model.calls if method == "make_reshape"}
    assert reshapes["/model/layers.1/ple/key_proj/Reshape"][1][1] == "/model/constants/INT64/[-1, 2, 8]"
    assert reshapes["/model/layers.1/ple/query/Reshape"][1][1] == "/model/constants/INT64/[-1, 2, 8]"
    assert reshapes["/model/layers.1/ple/key_proj/Reshape"][3] == ["num_tokens", 2, 8]
    assert reshapes["/model/layers.1/ple/query/Reshape"][3] == ["num_tokens", 2, 8]
    assert reshapes["/model/layers.1/ple/EngramGate/Flatten"][1][1] == "/model/constants/INT64/[-1, 16]"
    assert reshapes["/model/layers.1/ple/EngramGate/FlattenNormed"][1][1] == "/model/constants/INT64/[-1, 16]"

    value_shapes = {args[0]: args[2] for method, args, _ in model.calls if method == "make_value" and len(args) >= 3}
    assert value_shapes["/model/layers.1/ple/EngramGate/output_0"] == [1, "num_tokens", 2, 8]
    assert value_shapes["/model/layers.1/ple/EngramGate/output_1"] == [1, "num_tokens", 2, 8]


@pytest.mark.parametrize("ple_layer_id", [1, 4])
def test_qwen4_exp_engram_model_extracts_cpu_lookup_graph(tmp_path, ple_layer_id):
    embedding = SimpleNamespace(
        layer_multipliers=torch.tensor([0, 1, 2], dtype=torch.int64),
        ngram_heads_vocab_sizes=torch.tensor([7, 7, 7, 7], dtype=torch.int64),
        ngram_heads_offsets=torch.tensor([0, 7, 14, 21], dtype=torch.int64),
        eos_token_id=0,
        ngram_embedding=torch.nn.Embedding(28, 2),
    )
    ple = SimpleNamespace(ple_embedding=embedding)
    config = SimpleNamespace(ngram_size=3, heads_per_ngram=2, ple_embed_dim=8, ple_layer_ids=[ple_layer_id + 1])

    model = Qwen4ExpEngramModel(ple, config, ir.DataType.FLOAT16)
    model.save_model(tmp_path)

    assert [value.name for value in model.graph.inputs] == ["input_ids", f"past.{ple_layer_id}.ple_tokens"]
    assert [value.name for value in model.graph.outputs] == [
        "engram_embeddings",
        f"present.{ple_layer_id}.ple_tokens",
    ]
    assert [node.op_type for node in model.graph] == [
        "NGramHashMapping",
        "GatherBlockQuantized",
        "Cast",
        "Constant",
        "Reshape",
    ]
    assert (tmp_path / "engram.onnx").exists()
    assert (tmp_path / "engram.onnx.data").exists()
    exported = onnx.load(tmp_path / "engram.onnx", load_external_data=False)
    gather = next(node for node in exported.graph.node if node.op_type == "GatherBlockQuantized")
    assert {prop.key: prop.value for prop in gather.metadata_props} == {"layer_ann": "cpu_embedding"}
    reshape = next(node for node in exported.graph.node if node.op_type == "Reshape")
    assert list(reshape.output) == ["engram_embeddings"]
    table = next(
        initializer
        for initializer in exported.graph.initializer
        if initializer.name == "model.ple.ngram_embedding.weight"
    )
    assert next(entry.value for entry in table.external_data if entry.key == "location") == "engram.onnx.data"
    if not ort_runs_engram_op("NGramHashMapping"):
        pytest.skip("Installed ORT wheel lacks NGramHashMapping; graph construction and serialization passed")
    session = ort.InferenceSession(str(tmp_path / "engram.onnx"), providers=["CPUExecutionProvider"])
    inputs = {
        "input_ids": np.array([[1, 2, 3]], dtype=np.int64),
        f"past.{ple_layer_id}.ple_tokens": np.zeros((1, 2), dtype=np.int64),
    }
    embeddings, history = session.run(None, inputs)
    assert embeddings.shape == (1, 3, 8)
    assert np.isfinite(embeddings).all()
    np.testing.assert_array_equal(history, [[2, 3]])
    next_embeddings, next_history = session.run(
        None,
        {
            "input_ids": np.array([[4]], dtype=np.int64),
            f"past.{ple_layer_id}.ple_tokens": history,
        },
    )
    full_embeddings, full_history = session.run(
        None,
        {
            **inputs,
            "input_ids": np.array([[1, 2, 3, 4]], dtype=np.int64),
        },
    )
    np.testing.assert_array_equal(next_embeddings, full_embeddings[:, -1:, :])
    np.testing.assert_array_equal(next_history, full_history)


def test_qwen4_streamed_engram_keeps_fp8_bytes_and_cpu_lookup(tmp_path):
    values = (torch.arange(56).reshape(28, 2) / 4 - 7).to(torch.float8_e4m3fn)
    table = SimpleNamespace(weight_shards=list(values.split([7, 12, 9])),
                            weight_scale=torch.tensor([0.125]))
    embedding = SimpleNamespace(
        layer_multipliers=torch.tensor([0, 1, 2], dtype=torch.int64),
        ngram_heads_vocab_sizes=torch.tensor([7, 7, 7, 7], dtype=torch.int64),
        ngram_heads_offsets=torch.tensor([0, 7, 14, 21], dtype=torch.int64),
        eos_token_id=0,
        ngram_embedding=table,
    )
    config = SimpleNamespace(ngram_size=3, heads_per_ngram=2, ple_embed_dim=8, ple_layer_ids=[2])
    model = Qwen4ExpEngramModel(SimpleNamespace(ple_embedding=embedding), config, ir.DataType.FLOAT16,
                               scale_dtype=ir.DataType.FLOAT)
    model.save_model(tmp_path)
    model_path = tmp_path / "engram.onnx"
    proto = onnx.load(model_path, load_external_data=False)
    weights = next(t for t in proto.graph.initializer if t.name == "model.ple.ngram_embedding.weight")
    assert weights.data_type == onnx.TensorProto.FLOAT8E4M3FN
    assert list(weights.dims) == [28, 2]
    ext = {entry.key: entry.value for entry in weights.external_data}
    offset, length = int(ext.get("offset", 0)), int(ext["length"])
    assert (tmp_path / ext["location"]).read_bytes()[offset:offset + length] == values.view(torch.uint8).numpy().tobytes()
    if not ort_runs_engram_op("NGramHashMapping"):
        pytest.skip("Installed ORT wheel lacks NGramHashMapping; serialized FP8 bytes verified")

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    feeds = {"input_ids": np.array([[1, 2, 3]], dtype=np.int64), "past.1.ple_tokens": np.zeros((1, 2), np.int64)}
    actual = session.run(None, feeds)
    reference = tmp_path / "reference"
    reference.mkdir()
    embedding.ngram_embedding = SimpleNamespace(weight=values, weight_scale=table.weight_scale)
    Qwen4ExpEngramModel(SimpleNamespace(ple_embedding=embedding), config, ir.DataType.FLOAT16,
                       scale_dtype=ir.DataType.FLOAT).save_model(reference)
    expected = ort.InferenceSession(str(reference / "engram.onnx"), providers=["CPUExecutionProvider"]).run(None, feeds)
    for result, control in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(result, control)


@pytest.mark.parametrize("text_only", [False, True])
@pytest.mark.parametrize("include_mtp", [False, True])
@pytest.mark.parametrize("native_fp8", [False, True])
@pytest.mark.parametrize("paged", [False, True])
def test_qwen4_exp_only_standalone_model_stores_engram_table(tmp_path, monkeypatch, text_only, include_mtp, native_fp8, paged):
    embedding = SimpleNamespace(
        layer_multipliers=torch.tensor([0, 1, 2], dtype=torch.int64),
        ngram_heads_vocab_sizes=torch.tensor([7, 7, 7, 7], dtype=torch.int64),
        ngram_heads_offsets=torch.tensor([0, 7, 14, 21], dtype=torch.int64),
        eos_token_id=0,
        ngram_embedding=torch.nn.Embedding(28, 8),
    )
    ple = SimpleNamespace(ple_embedding=embedding)
    text_config = SimpleNamespace(ngram_size=3, heads_per_ngram=2, ple_embed_dim=8, ple_layer_ids=[2])
    if native_fp8:
        embedding.ngram_embedding = SimpleNamespace(
            weight=torch.linspace(-3, 3, 28 * 8).reshape(28, 8).to(torch.float8_e4m3fn),
            weight_scale=torch.tensor([0.25], dtype=torch.bfloat16),
        )
    table_name = "model.ple.ngram_embedding.weight"

    def component(filename):
        builder = Model.__new__(Model)
        builder.make_graph("decoder_without_engram_lookup")
        builder.make_initializer(torch.ones(8), "decoder.weight")
        builder.filename = filename
        builder.cache_dir = str(tmp_path / "cache")
        builder.quant_type = None
        builder.onnx_dtype = ir.DataType.FLOAT16
        return builder

    wrapper = object.__new__(Qwen4ExpModel)
    wrapper.text_only = text_only
    wrapper.input_path = "unused"
    wrapper.extra_options = {}
    wrapper.config = SimpleNamespace(text_config=text_config, vision_config=SimpleNamespace(out_hidden_size=8))
    wrapper.decoder = component("model.onnx")
    wrapper.decoder.io_dtype = ir.DataType.FLOAT16
    wrapper.decoder.use_paged_attention = paged
    wrapper.decoder.ple_attrs = {"layer_ids": {1}}
    wrapper.decoder.hidden_size = 8
    language_model = SimpleNamespace(
        layers=[None, SimpleNamespace(ple=ple)],
        embed_tokens=SimpleNamespace(weight=torch.zeros((2, 8))),
    )
    wrapper.decoder.load_weights = lambda _: SimpleNamespace(
        model=SimpleNamespace(language_model=language_model, visual=None)
    )
    wrapper.mtp = component("mtp.onnx") if include_mtp else None
    if wrapper.mtp is not None:
        wrapper.mtp.use_paged_attention = False
    wrapper.mtp_attrs = {}
    wrapper.share_initializers = lambda *args: []
    saved_components = []
    monkeypatch.setattr(
        "models.builders.qwen4.model.Qwen4ExpEmbeddingModel",
        lambda *args: SimpleNamespace(save_model=lambda _: saved_components.append("embedding")),
    )
    monkeypatch.setattr(
        "models.builders.qwen4.model.Qwen4ExpVisionModel",
        lambda *args: SimpleNamespace(save_model=lambda _: saved_components.append("vision")),
    )

    wrapper.save_model(tmp_path)

    assert saved_components == ([] if text_only else ["embedding", "vision"])
    assert (tmp_path / "engram.onnx").is_file()
    assert (tmp_path / "engram.onnx.data").is_file()
    filenames = ("engram.onnx", "model.onnx") + (("mtp.onnx",) if include_mtp else ())
    exported = [onnx.load(tmp_path / filename, load_external_data=False) for filename in filenames]
    assert any(node.op_type == "NGramHashMapping"
               for node in exported[0].graph.node)
    tables = [value for value in exported[0].graph.initializer if value.name == table_name]
    assert len(tables) == 1
    assert next(entry.value for entry in tables[0].external_data if entry.key == "location") == "engram.onnx.data"
    assert all(not any(value.name == table_name for value in model.graph.initializer) for model in exported[1:])
    assert {path.name for path in tmp_path.glob("*.data")} == {filename + ".data" for filename in filenames}
    loaded = [onnx.load(tmp_path / filename, load_external_data=True) for filename in filenames]
    table_values = [
        onnx.numpy_helper.to_array(next(value for value in loaded[0].graph.initializer if value.name == table_name))
    ]
    if native_fp8:
        assert all(value.data_type == onnx.TensorProto.FLOAT8E4M3FN for value in tables)
        expected_bytes = embedding.ngram_embedding.weight.view(torch.uint8).numpy()
        assert all((value.view("uint8") == expected_bytes).all() for value in table_values)
        scale = next(
            value for value in loaded[0].graph.initializer if value.name == "model.ple.ngram_embedding.weight_scale"
        )
        assert scale.data_type == onnx.TensorProto.FLOAT
        assert onnx.numpy_helper.to_array(scale).item() == 0.25
        assert embedding.ngram_embedding.weight_scale.dtype == torch.bfloat16
        lookup = next(node for node in loaded[0].graph.node if node.op_type == "GatherBlockQuantized")
        assert {value.key: value.value for value in lookup.metadata_props}["layer_ann"] == "cpu_embedding"


def tiny_qwen4_config():
    source = pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")
    return source.Qwen4ExpConfig(
        text_config={
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": 128,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0,
            "layer_types": ["linear_attention", "indexed_attention"],
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
            "num_experts": 2,
            "num_experts_per_tok": 1,
            "max_position_embeddings": 128,
            "mtp_num_hidden_layers": 0,
            "hc_count": 2,
            "hc_lowrank": 8,
            "ple_layer_ids": [1],
            "ple_embed_dim": 8,
            "ple_conv_kernel_size": 2,
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "ngram_vocab_size_base": 17,
            "make_ngram_vocab_size_divisible_by": 1,
            "split_ngram_parts": 2,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 16,
            "indexer_budget": 4,
            "indexer_compress_ratio": 4,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000,
                "partial_rotary_factor": 1.0,
                "mrope_section": [2, 3, 3],
                "mrope_interleaved": True,
            },
        },
        vision_config={
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "out_hidden_size": 32,
            "num_position_embeddings": 16,
        },
        image_token_id=125,
        vision_start_token_id=126,
        vision_end_token_id=127,
        architectures=["Qwen4ExpForConditionalGeneration"],
    )


def test_qwen4_exp_packed_vision_final_package_preserves_cpu_lookup(tmp_path, monkeypatch):
    from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: PLC0415
    from transformers import PreTrainedTokenizerFast  # noqa: PLC0415

    source = pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")
    config = tiny_qwen4_config()
    torch.manual_seed(7)
    weights = source.Qwen4ExpForConditionalGeneration(config).eval()
    source_path = tmp_path / "source"
    weights.save_pretrained(str(source_path))
    vocab = {f"token_{index}": index for index in range(125)}
    vocab.update({"<|image_pad|>": 125, "<|vision_start|>": 126, "<|vision_end|>": 127})
    tokenizer = Tokenizer(models.BPE(vocab, [], unk_token="token_0"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="token_0",
        bos_token="token_1",
        eos_token="token_2",
        additional_special_tokens=["<|image_pad|>", "<|vision_start|>", "<|vision_end|>"],
    )
    tokenizer.save_pretrained(str(source_path))
    (source_path / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "size": {"shortest_edge": 64, "longest_edge": 1024},
                "patch_size": 2,
                "temporal_patch_size": 2,
                "merge_size": 2,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
            }
        )
    )
    builder = Qwen4ExpModel(
        config,
        ir.DataType.FLOAT16,
        ir.DataType.FLOAT16,
        "cuda",
        str(tmp_path / "cache"),
        {"use_paged_attention": True, "exclude_embeds": True, "exclude_mtp": True},
    )
    monkeypatch.setattr(builder.decoder, "load_weights", lambda path: weights)
    builder.make_model(str(source_path))
    builder.save_model(str(tmp_path))
    builder.save_processing(str(source_path), {}, str(tmp_path))
    builder.make_genai_config(config, {}, str(tmp_path))

    lookup = ort.InferenceSession(str(tmp_path / "embedding.onnx"), providers=["CPUExecutionProvider"])
    ids = np.array([3, 7, 125, 9], dtype=np.int64)
    expected = weights.model.language_model.embed_tokens(torch.from_numpy(ids)).detach().numpy().astype(np.float16)
    np.testing.assert_array_equal(lookup.run(None, {"input_ids": ids})[0], expected)
    assert len(lookup.get_inputs()) == 1
    metadata = json.loads((tmp_path / "genai_config.json").read_text())["model"]
    assert metadata["type"] == "qwen4_exp"
    assert metadata["embedding"]["inputs"] == {"input_ids": "input_ids"}
    assert metadata["embedding"]["session_options"]["intra_op_num_threads"] == 1
    assert metadata["vision"]["patch_size"] == 2
    for filename in ("embedding.onnx", "vision.onnx", "engram.onnx", "text.onnx"):
        component = onnx.load(tmp_path / filename, load_external_data=False)
        assert all(
            entry.value == filename + ".data"
            for tensor in component.graph.initializer
            for entry in tensor.external_data
            if entry.key == "location"
        )
    decoder = ir.load(str(tmp_path / "text.onnx"))
    indexer = next(node for node in decoder.graph if node.op_type == "PackedSparseAttentionIndexer")
    attention = next(node for node in decoder.graph if node.op_type == "SparsePagedAttention")
    assert all(value not in decoder.graph.inputs for value in indexer.outputs[:2])
    assert all(value in attention.inputs for value in indexer.outputs[:2])


@pytest.mark.parametrize("option", ["mtp", "dflash2_path", "dspark_path"])
def test_qwen4_exp_packed_vision_rejects_unsupported_drafters(option):
    config = tiny_qwen4_config()
    config.text_config.mtp_num_hidden_layers = 1
    options = {"use_paged_attention": True, "exclude_embeds": True, "exclude_mtp": True}
    if option == "mtp":
        options["exclude_mtp"] = False
    else:
        options[option] = "drafter"
    with pytest.raises(ValueError, match="Packed Qwen4-Exp vision does not support"):
        Qwen4ExpModel(config, ir.DataType.FLOAT16, ir.DataType.FLOAT16, "cuda", "", options)


def test_qwen4_exp_packed_vision_rejects_visual_adapters_before_loading(monkeypatch):
    peft = pytest.importorskip("peft.utils.save_and_load")
    monkeypatch.setattr(
        peft, "load_peft_weights", lambda *args, **kwargs: {"model.visual.adapter.weight": torch.ones(1)}
    )
    builder = Qwen4ExpModel(
        tiny_qwen4_config(),
        ir.DataType.FLOAT16,
        ir.DataType.FLOAT16,
        "cuda",
        "",
        {"use_paged_attention": True, "exclude_embeds": True, "exclude_mtp": True, "adapter_path": "adapter"},
    )
    with pytest.raises(ValueError, match="vision-targeted adapters"):
        builder.make_model("unused")


@pytest.mark.parametrize("include_mtp", [False, True])
@pytest.mark.parametrize("ple_layer_id", [1, 4])
@pytest.mark.parametrize("ep", ["cpu", "cuda"])
@pytest.mark.parametrize("moe_quant_type", [None, "int", "fp4", "nvfp4", "fp8"])
@pytest.mark.parametrize("weights_prepacked", [None, -1, 0, 1])
def test_text_only_config_connects_external_engram(
    tmp_path, include_mtp, ple_layer_id, ep, moe_quant_type, weights_prepacked
):
    def write_decoder_config(config, extra_kwargs, out_dir):
        (out_dir / "genai_config.json").write_text(
            json.dumps(
                {
                    "model": {"type": "qwen4_exp_text", "decoder": {"inputs": {}}},
                }
            )
        )

    wrapper = object.__new__(Qwen4ExpModel)
    wrapper.text_only = True
    wrapper.decoder = SimpleNamespace(
        make_genai_config=write_decoder_config, ep=ep, moe_attrs={"quant_type": moe_quant_type}
    )
    if weights_prepacked is not None:
        wrapper.decoder.moe_attrs["weights_prepacked"] = weights_prepacked
    wrapper.mtp = object() if include_mtp else None
    mtp_calls = []
    wrapper.add_mtp_to_genai_config = lambda directory: mtp_calls.append(directory)

    wrapper.make_genai_config(
        SimpleNamespace(text_config=SimpleNamespace(ple_layer_ids=[ple_layer_id + 1])), {}, tmp_path
    )

    config = json.loads((tmp_path / "genai_config.json").read_text())["model"]
    assert config["type"] == "qwen4_exp_text"
    assert config["decoder"]["inputs"]["engram_embeddings"] == "engram_embeddings"
    assert config["decoder"].get("session_options", {}).get("session.disable_prepacking") == (
        "1" if ep == "cuda" and moe_quant_type == "nvfp4" and weights_prepacked != 1 else None
    )
    assert config["engram"]["filename"] == "engram.onnx"
    assert config["engram"]["inputs"] == {
        "input_ids": "input_ids",
        "past_ple_token_names": f"past.{ple_layer_id}.ple_tokens",
    }
    assert config["engram"]["outputs"] == {
        "embeddings": "engram_embeddings",
        "present_ple_token_names": f"present.{ple_layer_id}.ple_tokens",
    }
    assert config["engram"]["session_options"]["provider_options"] == [{ep: {}}]
    assert config["engram"]["session_options"].get("session.layer_assignment_settings") == (
        "cpu(=cpu_embedding)" if ep == "cuda" else None
    )
    assert "intra_op_num_threads" not in config["engram"]["session_options"]
    assert "embedding" not in config and "vision" not in config
    assert mtp_calls == ([tmp_path] if include_mtp else [])


def test_qwen4_decoder_config_needs_no_embedding_provider_assignment():
    model = object.__new__(Qwen4ExpTextModel)
    model.use_paged_attention = False
    model.ep = "cuda"
    model.ple_attrs = {"token_pad_id": 248044, "external": False}
    model.sparse_indexer_attrs = {"compress_ratio": 4, "fixed_cache": True}
    model.input_names = {"past_sequence_length": "past_sequence_length"}
    genai_config = {"model": {"decoder": {"inputs": {}, "outputs": {}, "session_options": {}}}}

    model.update_genai_config(genai_config)

    assert genai_config["model"]["decoder"]["inputs"]["past_sequence_length"] == "past_sequence_length"
    assert "session.layer_assignment_settings" not in genai_config["model"]["decoder"]["session_options"]


def test_qwen4_external_engram_keeps_decoder_cuda_only():
    model = object.__new__(Qwen4ExpTextModel)
    model.use_paged_attention = False
    model.ep = "cuda"
    model.ple_attrs = {"token_pad_id": 248044, "external": True}
    model.sparse_indexer_attrs = {"compress_ratio": 4, "fixed_cache": True}
    model.input_names = {"past_sequence_length": "past_sequence_length"}
    genai_config = {"model": {"decoder": {"inputs": {}, "outputs": {}, "session_options": {}}}}

    model.update_genai_config(genai_config)

    assert "session.layer_assignment_settings" not in genai_config["model"]["decoder"]["session_options"]


def test_qwen4_streamed_engram_validates_shards_and_is_idempotent(tmp_path):
    def base_embedding(table):
        return SimpleNamespace(
            layer_multipliers=torch.tensor([0, 1, 2], dtype=torch.int64),
            ngram_heads_vocab_sizes=torch.tensor([7, 7, 7, 7], dtype=torch.int64),
            ngram_heads_offsets=torch.tensor([0, 7, 14, 21], dtype=torch.int64),
            eos_token_id=0,
            ngram_embedding=table,
        )

    config = SimpleNamespace(ngram_size=3, heads_per_ngram=2, ple_embed_dim=8, ple_layer_ids=[2])

    with pytest.raises(ValueError, match="nonempty 2D FP8 E4M3"):
        Qwen4ExpEngramModel(
            SimpleNamespace(
                ple_embedding=base_embedding(SimpleNamespace(weight_shards=[], weight_scale=torch.ones(1)))
            ),
            config,
            ir.DataType.FLOAT16,
        )
    with pytest.raises(ValueError, match="nonempty 2D FP8 E4M3"):
        Qwen4ExpEngramModel(
            SimpleNamespace(
                ple_embedding=base_embedding(
                    SimpleNamespace(weight_shards=[torch.ones((4, 2), dtype=torch.float16)], weight_scale=torch.ones(1))
                )
            ),
            config,
            ir.DataType.FLOAT16,
        )

    # Non-contiguous shard slices must serialize identical FP8 bytes and support repeated saves to nonexistent dirs.
    full = (torch.arange(112).reshape(28, 4) / 8 - 7).to(torch.float8_e4m3fn)
    sliced = full[:, ::2]
    assert not sliced.is_contiguous()
    shards = [sliced[:10], sliced[10:]]
    model = Qwen4ExpEngramModel(
        SimpleNamespace(
            ple_embedding=base_embedding(SimpleNamespace(weight_shards=shards, weight_scale=torch.tensor([0.5])))
        ),
        config,
        ir.DataType.FLOAT16,
        scale_dtype=ir.DataType.FLOAT,
    )
    assert "model.ple.ngram_embedding.weight" in model.graph.initializers

    out_a = tmp_path / "nested" / "a"
    out_b = tmp_path / "nested" / "b"
    model.save_model(str(out_a))
    model.save_model(str(out_b))

    expected_bytes = sliced.contiguous().view(torch.uint8).numpy().tobytes()
    for out_dir in (out_a, out_b):
        proto = onnx.load(out_dir / "engram.onnx", load_external_data=False)
        weights = next(t for t in proto.graph.initializer if t.name == "model.ple.ngram_embedding.weight")
        ext = {entry.key: entry.value for entry in weights.external_data}
        offset, length = int(ext.get("offset", 0)), int(ext["length"])
        assert (out_dir / ext["location"]).read_bytes()[offset : offset + length] == expected_bytes


def test_qwen4_compact_expert_storage_preserves_staging_for_retry_and_cleans_up_on_success(tmp_path, monkeypatch):
    cache_dir = tmp_path / "cache_retry"
    model = object.__new__(Qwen4ExpTextModel)
    model.cache_dir = str(cache_dir)
    model.make_graph("compact_experts")
    model.make_initializer(torch.ones((2, 4), dtype=torch.uint8), "model.layers.0.mlp.moe.fc1.weight")
    model.make_initializer(torch.ones((2, 2), dtype=torch.float16), "model.layers.0.mlp.moe.fc1.scales")
    model.make_initializer(torch.ones((2, 4), dtype=torch.uint8), "model.layers.0.mlp.moe.fc2.weight")
    model.make_initializer(torch.ones((2, 2), dtype=torch.float16), "model.layers.0.mlp.moe.fc2.scales")
    model.make_moe_expert_names = lambda layer_id: {
        "gate_up_weight": f"model.layers.{layer_id}.mlp.moe.fc1.weight",
        "gate_up_scales": f"model.layers.{layer_id}.mlp.moe.fc1.scales",
        "down_weight": f"model.layers.{layer_id}.mlp.moe.fc2.weight",
        "down_scales": f"model.layers.{layer_id}.mlp.moe.fc2.scales",
    }
    model.stage_compact_experts(0)
    staging_dir = model.expert_storage.name
    assert cache_dir.is_dir()

    attempts = {"count": 0}

    def flaky_save(self, out_dir):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("transient disk error")

    monkeypatch.setattr(Model, "save_model", flaky_save)
    with pytest.raises(RuntimeError, match="transient disk error"):
        model.save_model(str(tmp_path / "out"))
    # Staging directory must remain intact so retry can succeed.
    assert hasattr(model, "expert_storage")
    assert (tmp_path / staging_dir).is_dir()

    model.save_model(str(tmp_path / "out"))
    assert not hasattr(model, "expert_storage")
    assert not (tmp_path / staging_dir).exists()
    assert not cache_dir.exists()


def test_qwen4_load_config_fallback_uses_real_lazy_config_mapping(monkeypatch):
    from transformers import CONFIG_MAPPING, PretrainedConfig  # noqa: PLC0415

    raw = {
        "model_type": "qwen4_moe",
        "text_config": {"model_type": "qwen4_moe_text", "hidden_size": 32},
    }
    monkeypatch.setattr(PretrainedConfig, "get_config_dict", classmethod(lambda cls, name, **kw: (raw, kw)))

    if "qwen4_exp" in CONFIG_MAPPING:
        resolved = Qwen4ExpModel.load_config("org/qwen4-remote", token="tok", revision="main")
        assert resolved is not None
        assert resolved.model_type == "qwen4_exp"
        assert resolved.text_config.model_type == "qwen4_exp_text"
        assert resolved.name_or_path == "org/qwen4-remote"
        assert raw["model_type"] == "qwen4_moe"
    else:
        assert Qwen4ExpModel.load_config("org/qwen4-remote") is None

    # Also verify a lazy-mapping-like object whose .get() returns None still resolves via __contains__ + __getitem__.
    class FakeConfig:
        @classmethod
        def from_dict(cls, data):
            return SimpleNamespace(model_type=data["model_type"], text_config=data["text_config"])

    class LazyMappingLike:
        def __contains__(self, key):
            return key == "qwen4_exp"

        def __getitem__(self, key):
            if key == "qwen4_exp":
                return FakeConfig
            raise KeyError(key)

        def get(self, key, default=None):
            return default

    monkeypatch.setattr("models.builders.qwen4.model.CONFIG_MAPPING", LazyMappingLike())
    resolved = Qwen4ExpModel.load_config("org/qwen4-remote")
    assert resolved.model_type == "qwen4_exp"
    assert resolved.text_config["model_type"] == "qwen4_exp_text"

    monkeypatch.setattr("models.builders.qwen4.model.CONFIG_MAPPING", {})
    assert Qwen4ExpModel.load_config("org/qwen4-remote") is None

    monkeypatch.setattr(
        PretrainedConfig, "get_config_dict", classmethod(lambda cls, name, **kw: ({"model_type": "llama"}, kw))
    )
    assert Qwen4ExpModel.load_config("org/llama") is None

    def raise_missing(cls, name, **kw):
        raise OSError("repo not found")

    monkeypatch.setattr(PretrainedConfig, "get_config_dict", classmethod(raise_missing))
    assert Qwen4ExpModel.load_config("org/missing") is None


def test_qwen4_moe_fp8_accepted_by_check_extra_options(monkeypatch):
    import models.builder as builder_module  # noqa: PLC0415

    fake_config = SimpleNamespace(
        model_type="qwen4_moe",
        quantization_config={"quant_method": "fp8"},
        vision_config=SimpleNamespace(out_hidden_size=128),
    )
    monkeypatch.setattr(builder_module, "get_hf_details", lambda *args, **kwargs: {"hf_config": fake_config})
    extra_options = {"use_paged_attention": "true", "exclude_embeds": "true", "num_blocks": "16"}
    builder_module.check_extra_options("org/qwen4", "", "", "int4", "webgpu", "", extra_options)
    assert extra_options["hf_details"]["hf_config"] is fake_config


def test_qwen4_loader_converts_non_compact_fp8_block_for_matmul_quantized():
    from models.loaders.qwen4 import Qwen4ModeloptModel  # noqa: PLC0415

    loader = object.__new__(Qwen4ModeloptModel)
    loader.quant_type = "fp8"
    loader.quant_attrs = {}

    model = object.__new__(Qwen4ExpTextModel)
    model.compact_fp8_export = False
    model.io_dtype = ir.DataType.FLOAT16
    model.use_paged_attention = True
    model.hidden_rows_dim = "num_tokens"
    model.make_graph("fp8_block_non_compact")
    weight = torch.ones((4, 128), dtype=torch.float8_e4m3fn)
    scale_inv = torch.tensor([[0.5]], dtype=torch.float32)
    matmul = SimpleNamespace(weight=weight, bias=None, weight_scale_inv=scale_inv, quant_type="none")
    loader.convert_fp8_linear(matmul, "model.language_model.layers.0.proj")
    assert matmul.quant_type == "fp8"
    assert matmul.block_size == 128
    assert tuple(matmul.weight_scale.shape) == (4, 1)

    name = model.make_matmul_quantized(matmul, "/model/layers.0/proj/MatMul", "x")
    assert name == "/model/layers.0/proj/MatMul"
    node = next(n for n in model.graph if n.op_type == "MatMulBlockQuantizedFp8Weight")
    assert node.attributes["block_size"].value == 128

    bad_matmul = SimpleNamespace(
        weight=weight, bias=None, weight_scale_inv=torch.ones((2, 2), dtype=torch.float32), quant_type="none"
    )
    with pytest.raises(ValueError, match="FP8"):
        loader.convert_fp8_linear(bad_matmul, "model.language_model.layers.0.bad")


def test_qwen4_pack_fp8_experts_int4_preserves_small_scales_and_rejects_overflow():
    from models.loaders.qwen4 import pack_fp8_experts_int4  # noqa: PLC0415

    # Small nonzero FP8 block whose ideal signed scale (~5.96e-8) is representable in FP16 subnormals.
    small_w = torch.full((4, 32), 1.0, dtype=torch.float8_e4m3fn)
    small_scale = torch.tensor([[4.7683716e-7]], dtype=torch.float32)
    proj = SimpleNamespace(weight=small_w, weight_scale_inv=small_scale)
    experts = SimpleNamespace(**{"0": SimpleNamespace(gate_proj=proj, up_proj=proj, down_proj=proj)})

    packed = pack_fp8_experts_int4(experts, num_experts=1, block_size=32, scale_dtype=torch.float16)
    assert torch.isfinite(packed.down_scales).all()
    assert (packed.down_scales != 0).all()
    # Reconstruct quantized nibbles and confirm nonzero signal was preserved instead of zeroed out.
    q = packed.down_qweight[0].to(torch.int16)
    lo = (q & 0xF) - 8
    hi = ((q >> 4) & 0xF) - 8
    dequant = torch.stack((lo, hi), dim=-1).reshape(4, 32).float() * packed.down_scales[0].float()
    assert torch.allclose(dequant, torch.full((4, 32), 4.7683716e-7), rtol=0.15, atol=1e-7)

    # Overflowing scale (> FP16 max 65504) must fail explicitly instead of emitting inf scales.
    huge_w = torch.full((4, 32), 256.0, dtype=torch.float8_e4m3fn)
    huge_scale = torch.tensor([[1.0e5]], dtype=torch.float32)
    huge_proj = SimpleNamespace(weight=huge_w, weight_scale_inv=huge_scale)
    huge_experts = SimpleNamespace(**{"0": SimpleNamespace(gate_proj=huge_proj, up_proj=huge_proj, down_proj=huge_proj)})
    with pytest.raises(ValueError, match="overflows"):
        pack_fp8_experts_int4(huge_experts, num_experts=1, block_size=32, scale_dtype=torch.float16)


def test_block_drafter_fp8_lm_head_pre_nbits_adoption_and_native_fp8_guard():
    from models.builders.block_drafter import BlockDrafterBuilder  # noqa: PLC0415

    def make_drafter(target_init_name, lm_head_quant, scale_shape=(1, 1)):
        drafter = object.__new__(BlockDrafterBuilder)
        drafter.make_graph("drafter_lm_head")
        drafter.vocab_size = 16
        drafter.hidden_size = 32
        drafter.io_dtype = ir.DataType.FLOAT16
        drafter.external_dtype = ir.DataType.FLOAT16
        drafter.lm_head_quant = dict(lm_head_quant) if lm_head_quant is not None else None
        drafter.lm_head_adoption = None
        drafter.weights = {
            "lm_head.weight": torch.ones((16, 32), dtype=torch.float8_e4m3fn),
            "lm_head.weight_scale_inv": torch.ones(scale_shape, dtype=torch.float32),
        }
        target = Model.__new__(Model)
        target.make_graph("target")
        if target_init_name is not None:
            target.make_initializer(torch.ones((1,), dtype=torch.float32), target_init_name)
        drafter.target_model = target.model
        return drafter

    # Pre-to_nbits compact target has float `lm_head.MatMul.weight` -> drafter must adopt target MatMulNBits.
    d_adopt = make_drafter("lm_head.MatMul.weight", {"bits": 4, "block_size": 32, "adopt_target": True})
    d_adopt.make_lm_head("hidden")
    assert d_adopt.lm_head_adoption is not None
    assert any(n.op_type == "MatMulNBits" for n in d_adopt.graph)

    # Native block-FP8 target has `lm_head.MatMul.fp8_weight` -> drafter must clear lm_head_quant and emit FP8 head.
    d_fp8 = make_drafter("lm_head.MatMul.fp8_weight", {"bits": 4, "block_size": 32, "adopt_target": True})
    d_fp8.make_lm_head("hidden")
    assert d_fp8.lm_head_adoption is None
    assert d_fp8.lm_head_quant is None
    assert any(n.op_type == "MatMulBlockQuantizedFp8Weight" for n in d_fp8.graph)

    # Malformed block scale shape must fail explicitly before repeat_interleave.
    d_bad = make_drafter(None, {"bits": 4, "block_size": 32, "adopt_target": False}, scale_shape=(2, 2))
    with pytest.raises(ValueError, match="FP8 LM head block scale"):
        d_bad.make_lm_head("hidden")


def test_qwen4_existing_cache_dir_is_not_removed_on_expert_storage_cleanup(tmp_path, monkeypatch):
    existing_cache = tmp_path / "preexisting_cache"
    existing_cache.mkdir()
    model = object.__new__(Qwen4ExpTextModel)
    model.cache_dir = str(existing_cache)
    model.make_graph("compact_experts_existing_cache")
    model.make_initializer(torch.ones((2, 4), dtype=torch.uint8), "model.layers.0.mlp.moe.fc1.weight")
    model.make_initializer(torch.ones((2, 2), dtype=torch.float16), "model.layers.0.mlp.moe.fc1.scales")
    model.make_initializer(torch.ones((2, 4), dtype=torch.uint8), "model.layers.0.mlp.moe.fc2.weight")
    model.make_initializer(torch.ones((2, 2), dtype=torch.float16), "model.layers.0.mlp.moe.fc2.scales")
    model.make_moe_expert_names = lambda layer_id: {
        "gate_up_weight": f"model.layers.{layer_id}.mlp.moe.fc1.weight",
        "gate_up_scales": f"model.layers.{layer_id}.mlp.moe.fc1.scales",
        "down_weight": f"model.layers.{layer_id}.mlp.moe.fc2.weight",
        "down_scales": f"model.layers.{layer_id}.mlp.moe.fc2.scales",
    }
    model.stage_compact_experts(0)
    monkeypatch.setattr(Model, "save_model", lambda self, out_dir: None)
    model.save_model(str(tmp_path / "out"))
    assert existing_cache.is_dir()


def test_qwen4_tokenizer_compat_fallback_and_processing_separation(tmp_path, monkeypatch):
    import builder as builder_module  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    compat = ckpt / "tokenizer-compat"
    fake_config = SimpleNamespace(architectures=["Qwen4MoeForConditionalGeneration"])
    fail_root = {"value": False}

    def fake_from_pretrained(name, **kwargs):
        if fail_root["value"] and name == str(ckpt):
            raise ValueError("incompatible root tokenizer")
        return SimpleNamespace(bos_token_id=1, eos_token_id=2, pad_token_id=0, get_vocab=dict)

    monkeypatch.setattr(builder_module.AutoConfig, "from_pretrained", lambda *args, **kwargs: fake_config)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", fake_from_pretrained)

    # Without tokenizer-compat directory: stays on hf_name
    details = builder_module.get_hf_details(str(ckpt), str(ckpt), str(tmp_path / "cache"), {})
    assert details["tokenizer_name"] == str(ckpt)

    # With tokenizer-compat directory AND valid root tokenizer: keeps root tokenizer
    compat.mkdir()
    details = builder_module.get_hf_details(str(ckpt), str(ckpt), str(tmp_path / "cache"), {})
    assert details["tokenizer_name"] == str(ckpt)

    # With tokenizer-compat directory AND failing root tokenizer: falls back to tokenizer-compat
    fail_root["value"] = True
    details = builder_module.get_hf_details(str(ckpt), str(ckpt), str(tmp_path / "cache"), {})
    assert details["tokenizer_name"] == str(compat)
    fail_root["value"] = False

    # Remote Hugging Face repo ID stays unchanged
    details = builder_module.get_hf_details("Qwen/Qwen4-Test", "", str(tmp_path / "cache"), {})
    assert details["tokenizer_name"] == "Qwen/Qwen4-Test"

    # With explicit model_specific_hf tokenizer override: preserves override
    details = builder_module.get_hf_details(
        str(ckpt),
        str(ckpt),
        str(tmp_path / "cache"),
        {"_model_specific_hf": {"base_model": str(ckpt), "tokenizer": "explicit/tok"}},
    )
    assert details["tokenizer_name"] == "explicit/tok"

    # save_processing uses tokenizer_name_or_path for tokenizer while keeping model_name_or_path for image processor
    saved = {}
    monkeypatch.setattr(
        "models.builders.base.AutoTokenizer.from_pretrained",
        lambda name, **kwargs: (
            saved.setdefault("tok_src", name)
            and SimpleNamespace(save_pretrained=lambda out: saved.setdefault("tok_out", out))
        ),
    )
    monkeypatch.setattr(
        "models.builders.qwen4.model.save_image_processor",
        lambda name, extra, out, token: saved.update(img_src=name, img_out=out),
    )
    wrapper = object.__new__(Qwen4ExpModel)
    wrapper.text_only = False
    wrapper.hf_token = True
    wrapper.decoder = object.__new__(Model)
    wrapper.decoder.hf_token = True
    wrapper.decoder.hf_remote = False
    wrapper.decoder.context_length = 128
    wrapper.decoder.extra_options = {"tokenizer_name_or_path": str(compat)}
    wrapper.save_processing(str(ckpt), {}, str(tmp_path / "out"))
    assert saved["tok_src"] == str(compat)
    assert saved["img_src"] == str(ckpt)


def test_qwen4_fp8_hyperconnections_and_fp32_expert_scales_and_dflash_fp8_head():
    from models.builders.block_drafter import BlockDrafterBuilder  # noqa: PLC0415
    from models.loaders.qwen4 import Qwen4ModeloptModel  # noqa: PLC0415

    # 1) FP8 hyperconnection down/inject projections: loader unpacks for compact export, converts to fp8 for native.
    for compact in (True, False):
        loader = object.__new__(Qwen4ModeloptModel)
        loader.quant_type = "fp8"
        loader.quant_attrs = {"compact_fp8_to_int4": compact}

        model = object.__new__(Qwen4ExpTextModel)
        model.io_dtype = ir.DataType.FLOAT16
        model.compact_fp8_export = compact
        record_calls(model, ["make_matmul", "make_split"])
        down = SimpleNamespace(
            weight=torch.ones((128, 128), dtype=torch.float8_e4m3fn),
            weight_scale_inv=torch.full((1, 1), 0.5),
            out_features=128,
            quant_type="none",
        )
        inject = SimpleNamespace(
            weight=torch.full((4, 128), 2.0, dtype=torch.float8_e4m3fn),
            weight_scale_inv=torch.full((1, 1), 0.25),
            out_features=4,
            quant_type="none",
        )
        loader.convert_fp8_linear(down, "attn_hyper_connection.input_mix_weight_down")
        loader.convert_fp8_linear(inject, "attn_hyper_connection.block_inject_weight")
        hc = SimpleNamespace(input_mix_weight_down=down, block_inject_weight=inject)
        down_name, inject_name = model.make_hyper_connection_down_inject_proj("/hc", hc, "norm", ["num_tokens"])
        assert down_name.endswith("input_mix_weight_down/MatMul")
        assert inject_name.endswith("block_inject_weight/MatMul")
        matmuls = [call for call in model.calls if call[0] == "make_matmul"]
        if compact:
            assert len(matmuls) == 1
            assert matmuls[0][1][0].weight.shape == (132, 128)
            torch.testing.assert_close(matmuls[0][1][0].weight[:128], torch.full((128, 128), 0.5))
            torch.testing.assert_close(matmuls[0][1][0].weight[128:], torch.full((4, 128), 0.5))
        else:
            assert len(matmuls) == 2

    # 2) FP32 I/O preserves FP32 expert scales so large finite scales (1e8) do not overflow to Inf.
    loader = object.__new__(Qwen4ModeloptModel)
    loader.quant_type = "fp8"
    loader.quant_attrs = {
        "compact_fp8_to_int4": True,
        "compact_moe_block_size": 32,
        "compact_moe_scale_dtype": torch.float32,
    }
    proj = SimpleNamespace(
        weight=torch.ones((128, 128), dtype=torch.float8_e4m3fn),
        weight_scale_inv=torch.full((1, 1), 1e8, dtype=torch.float32),
    )
    experts = SimpleNamespace(**{"0": SimpleNamespace(gate_proj=proj, up_proj=proj, down_proj=proj)})
    packed = loader.pack_compact_experts(experts, 1)
    assert packed.gate_up_scales.dtype == torch.float32
    assert torch.isfinite(packed.gate_up_scales).all()
    assert packed.down_scales.dtype == torch.float32
    assert torch.isfinite(packed.down_scales).all()

    # 3) DFlash2 block drafter adopts converted target INT4 LM head when target checkpoint has block-FP8 lm_head.
    drafter = object.__new__(BlockDrafterBuilder)
    drafter.vocab_size = 128
    drafter.hidden_size = 128
    drafter.io_dtype = ir.DataType.FLOAT16
    drafter.external_dtype = ir.DataType.FLOAT16
    drafter.weights = {
        "lm_head.weight": torch.ones((128, 128), dtype=torch.float8_e4m3fn),
        "lm_head.weight_scale_inv": torch.ones((1, 1), dtype=torch.float32),
    }
    drafter.lm_head_quant = {"bits": 4, "block_size": 32, "prepack": 0, "adopt_target": True}
    target_graph = ir.Graph([], [], nodes=[], opset_imports={"": 21}, name="target")
    for init_name in ("lm_head.MatMul.weight_Q4", "lm_head.MatMul.weight_scales"):
        t = ir.tensor(np.zeros((1,), dtype=np.uint8), name=init_name)
        target_graph.register_initializer(
            ir.Value(name=init_name, type=ir.TensorType(t.dtype), shape=t.shape, const_value=t)
        )
    drafter.target_model = ir.Model(target_graph, ir_version=10)
    record_calls(drafter, ["make_node", "make_value", "make_initializer"])
    drafter.out = lambda name: f"{name}/output_0"
    drafter.make_lm_head("hsel", "num_sample")
    assert emitted_nodes(drafter)[0][0] == "MatMulNBits"
    assert drafter.lm_head_adoption["op_type"] == "MatMulNBits"


def test_qwen4_compact_fp8_rejects_use_qdq_and_configures_mtp(monkeypatch):
    from quantization.quant_config import QuantConfig  # noqa: PLC0415

    config = QuantConfig.from_dict(
        {"io_dtype": "fp16", "weights": {"type": "int4"}, "moe": {"type": "int4", "block_size": 64}}
    )
    wrapper = object.__new__(Qwen4ExpModel)
    wrapper.decoder = SimpleNamespace(quant_type="fp8", quant_config=config, compact_fp8_export=True)
    wrapper.mtp_attrs = {"multimodal_rotary": False}
    captured = {}

    def mtp_builder(cfg, io_dtype, onnx_dtype, ep, cache_dir, extra_options, multimodal_rotary=False):
        captured.update(onnx_dtype=onnx_dtype, options=extra_options)
        return SimpleNamespace(sparse_indexer_attrs={"index_share": {"enabled": True}})

    monkeypatch.setitem(Qwen4ExpModel.make_mtp_model.__globals__, "Qwen4ExpMTPTextModel", mtp_builder)
    wrapper.make_mtp_model(
        SimpleNamespace(),
        ir.DataType.FLOAT16,
        ir.DataType.INT4,
        "webgpu",
        None,
        {"_quant_config": config, "aux_hidden_state_layers": "2,4", "text_only": True},
    )
    assert captured["onnx_dtype"] == ir.DataType.INT4
    assert captured["options"]["_quant_config"].weights.type == "int4"
    assert captured["options"]["_quant_config"].moe.type == "int4"
    assert "aux_hidden_state_layers" not in captured["options"]

    # Reject use_qdq=True under compact_fp8_export
    qdq_config = QuantConfig.from_dict(
        {
            "io_dtype": "fp16",
            "weights": {"type": "int4"},
            "moe": {"type": "int4", "block_size": 64},
            "format": {"use_qdq": True},
        }
    )
    text_config = tiny_qwen4_config()
    text_config.quantization_config = {"quant_method": "fp8", "weight_block_size": [128, 128]}
    with pytest.raises(ValueError, match="use_qdq=True"):
        Qwen4ExpTextModel(
            text_config,
            ir.DataType.FLOAT16,
            ir.DataType.INT4,
            "webgpu",
            "",
            {"text_only": True, "_quant_config": qdq_config},
        )


def test_standard_branchwise_rms_norm_fp16_emits_fusable_simplified_layernorm(tmp_path):
    model = object.__new__(Qwen4ExpTextModel)
    model.ep = "webgpu"
    model.io_dtype = ir.DataType.FLOAT16
    model.compact_fp8_export = True
    model.use_paged_attention = False
    model.hidden_size = 8
    model.hyper_connection_attrs = {"num_branches": 4, "hidden_size": 32}
    model.layernorm_attrs = {"epsilon": 1e-6}
    model.values = {}
    model.node_names = set()
    model.quant_attrs = {"nodes_to_exclude": []}
    model.extra_options = {}
    model.make_graph("branchwise_rms_fusable")
    model.make_ep_expansions_init()

    rng = np.random.default_rng(7)
    x_fp16 = rng.normal(size=(2, 3, 32)).astype(np.float16)
    weight = torch.from_numpy(rng.normal(size=32).astype(np.float32))

    model.graph.inputs.append(model.make_value("streams", ir.DataType.FLOAT16, list(x_fp16.shape)))
    output = model.make_branchwise_rms_norm("/norm", "streams", SimpleNamespace(weight=weight), 8)
    model.graph.outputs.append(model.values[output])
    assert [node.op_type for node in model.graph if node.op_type != "Constant"] == [
        "Reshape",
        "SimplifiedLayerNormalization",
        "Reshape",
        "Mul",
    ]
    assert model.graph.initializers["norm.norm_scale"].dtype == ir.DataType.FLOAT16
    assert model.graph.initializers["norm.weight"].dtype == ir.DataType.FLOAT16

    path = tmp_path / "branchwise_rms.onnx"
    ir.save(model.model, path)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    actual = session.run(None, {"streams": x_fp16})[0]

    grouped = x_fp16.astype(np.float32).reshape(2, 3, 4, 8)
    inv_rms = 1.0 / np.sqrt(np.mean(grouped**2, axis=-1, keepdims=True) + 1e-6)
    normalized = (grouped * inv_rms).reshape(2, 3, 32).astype(np.float16)
    expected = (normalized * (weight.numpy() + 1.0).astype(np.float16)).astype(np.float16)
    np.testing.assert_allclose(actual, expected, rtol=3e-3, atol=3e-3)


def test_qwen4_compact_fp8_large_finite_weight_quantizes_without_fp16_overflow():
    model = object.__new__(Qwen4ExpTextModel)
    model.ep = "webgpu"
    model.io_dtype = ir.DataType.FLOAT16
    model.onnx_dtype = ir.DataType.INT4
    model.compact_fp8_export = True
    model.use_paged_attention = False
    model.values = {}
    model.node_names = set()
    model.quant_type = "fp8"
    model.quantization_algo = "default"
    model.quant_attrs = {
        "bits": 4,
        "matmul_block_size": 32,
        "is_symmetric": True,
        "accuracy_level": 4,
        "op_types_to_quantize": ("MatMul",),
        "nodes_to_exclude": [],
        "use_qdq": False,
    }
    model.matmul_attrs = {"weights_prepacked": 0}
    model.extra_options = {}
    model.make_graph("large_fp8_linear")
    model.graph.inputs.append(model.make_value("x", ir.DataType.FLOAT16, [1, 1, 32]))
    # Finite FP8 weight 448 * 256 = 114688 overflows FP16 (max 65504) but INT4 scale (-14336) fits FP16.
    w = torch.full((32, 32), 114688.0, dtype=torch.float32)
    name = model.make_matmul_float(SimpleNamespace(weight=w), "/proj/MatMul", "x")
    model.graph.outputs.append(model.values[f"{name}/output_0"])

    quantized = model.to_nbits()
    scales = quantized.graph.initializers["proj.MatMul.weight_scales"]
    assert scales.dtype == ir.DataType.FLOAT16
    scale_arr = scales.const_value.numpy()
    assert np.isfinite(scale_arr).all()
    np.testing.assert_allclose(scale_arr, -14336.0)

    # Excluded from quantization -> unquantized FP32 overflow must raise clearly instead of casting to Inf.
    model2 = object.__new__(Qwen4ExpTextModel)
    model2.ep = "webgpu"
    model2.io_dtype = ir.DataType.FLOAT16
    model2.onnx_dtype = ir.DataType.INT4
    model2.compact_fp8_export = True
    model2.use_paged_attention = False
    model2.values = {}
    model2.node_names = set()
    model2.quant_type = "fp8"
    model2.quantization_algo = "default"
    model2.quant_attrs = {
        "bits": 4,
        "matmul_block_size": 32,
        "is_symmetric": True,
        "accuracy_level": 4,
        "op_types_to_quantize": ("MatMul",),
        "nodes_to_exclude": ["/proj/MatMul"],
        "use_qdq": False,
    }
    model2.matmul_attrs = {"weights_prepacked": 0}
    model2.extra_options = {}
    model2.make_graph("large_fp8_linear_excluded")
    model2.graph.inputs.append(model2.make_value("x", ir.DataType.FLOAT16, [1, 1, 32]))
    name2 = model2.make_matmul_float(SimpleNamespace(weight=w), "/proj/MatMul", "x")
    model2.graph.outputs.append(model2.values[f"{name2}/output_0"])
    with pytest.raises(ValueError, match="overflows FLOAT16"):
        model2.to_nbits()


def test_qwen4_pack_fp8_experts_rerounds_nibbles_after_fp16_scale_cast():
    import models.loaders.qwen4 as qwen4_loader  # noqa: PLC0415

    # Construct a block whose exact FP32 scale rounds noticeably when cast to FP16 so nibbles change.
    block = torch.zeros((1, 32), dtype=torch.float32)
    block[0, 0] = -8.0 * 1.00048828125  # scale = 1.00048828125 -> FP16 rounds to 1.0
    block[0, 1] = 3.501  # 3.501 / 1.000488 = 3.499 -> rounds to 3; 3.501 / 1.0 = 3.501 -> rounds to 4
    weight_fp8 = torch.zeros((1, 32), dtype=torch.float8_e4m3fn)
    scale_inv = torch.ones((1, 1), dtype=torch.float32)
    proj = SimpleNamespace(weight=weight_fp8, weight_scale_inv=scale_inv)
    experts = SimpleNamespace(**{"0": SimpleNamespace(gate_proj=proj, up_proj=proj, down_proj=proj)})

    orig_unpack = qwen4_loader.unpack_block_fp8
    try:
        qwen4_loader.unpack_block_fp8 = lambda _p: block.clone()
        packed = qwen4_loader.pack_fp8_experts_int4(experts, 1, 32, scale_dtype=torch.float16)
    finally:
        qwen4_loader.unpack_block_fp8 = orig_unpack

    assert float(packed.down_scales[0, 0, 0].item()) == 1.0
    byte0 = int(packed.down_qweight[0, 0, 0].item())
    nibble1 = ((byte0 >> 4) & 0xF) - 8
    assert nibble1 == 4


def test_standard_branchwise_rms_norm_bf16_weight_adds_one_in_fp32():
    model = object.__new__(Qwen4ExpTextModel)
    model.ep = "webgpu"
    model.io_dtype = ir.DataType.FLOAT16
    model.compact_fp8_export = True
    model.use_paged_attention = False
    model.hidden_size = 4
    model.hyper_connection_attrs = {"num_branches": 2, "hidden_size": 8}
    model.layernorm_attrs = {"epsilon": 1e-6}
    model.values = {}
    model.node_names = set()
    model.quant_attrs = {"nodes_to_exclude": []}
    model.extra_options = {}
    model.make_graph("bf16_norm_plus_one")
    model.make_ep_expansions_init()
    model.graph.inputs.append(model.make_value("streams", ir.DataType.FLOAT16, [1, 1, 8]))
    # 2^-8 = 0.00390625 is lost in BF16 (1.0 + 2^-8 == 1.0) but exact in FP16!
    bf16_weight = torch.full((8,), 2.0**-8, dtype=torch.bfloat16)
    model.make_branchwise_rms_norm("/norm", "streams", SimpleNamespace(weight=bf16_weight), 4)
    stored = model.graph.initializers["norm.weight"].const_value.numpy()
    np.testing.assert_allclose(stored, np.full((8,), 1.0 + 2.0**-8, dtype=np.float16))


def test_make_dflash2_model_passes_decoder_graph_when_exclude_embeds_true(monkeypatch, tmp_path):
    from models.builders.mtp import BlockDrafterModel  # noqa: PLC0415

    captured = {}

    class DummyDFlash2:
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)

        def make_model(self):
            pass

    import models.builders.dflash2 as dflash2_mod  # noqa: PLC0415

    monkeypatch.setattr(dflash2_mod, "DFlash2Builder", DummyDFlash2)
    decoder_model = object()
    embed_model = object()
    host = object.__new__(BlockDrafterModel)
    host.dflash2_path = str(tmp_path)
    host.dflash2_attrs = {
        "io_dtype": ir.DataType.FLOAT16,
        "num_draft_tokens": 7,
        "precision": "int4",
        "quant_config": None,
        "compute_dtype": ir.DataType.FLOAT16,
    }
    host.block_drafter_quant = lambda *a: None
    host.block_drafter_lm_head_quant = lambda: None
    host.block_drafter_embed_quant = lambda: None
    host.decoder = SimpleNamespace(
        model_name_or_path=str(tmp_path),
        cache_dir=str(tmp_path),
        hf_token=None,
        attention_attrs={"paged_block_size": 256},
        context_length=4096,
        ep="cuda",
        exclude_embeds=True,
        model=decoder_model,
        embedding_model=SimpleNamespace(model=embed_model),
    )
    host.make_dflash2_model(str(tmp_path))
    assert captured["target_model"] is decoder_model
    assert captured["exclude_embeds"] is True


def test_qwen4_compact_package_save_model_is_repeatable(tmp_path):
    embedding = SimpleNamespace(
        layer_multipliers=torch.tensor([0, 1, 2], dtype=torch.int64),
        ngram_heads_vocab_sizes=torch.tensor([7, 7, 7, 7], dtype=torch.int64),
        ngram_heads_offsets=torch.tensor([0, 7, 14, 21], dtype=torch.int64),
        eos_token_id=0,
        ngram_embedding=torch.nn.Embedding(28, 8),
    )
    ple = SimpleNamespace(ple_embedding=embedding)
    text_config = SimpleNamespace(ngram_size=3, heads_per_ngram=2, ple_embed_dim=8, ple_layer_ids=[2])

    decoder = Model.__new__(Model)
    decoder.make_graph("compact_decoder")
    decoder.make_initializer(torch.ones(8), "decoder.weight")
    decoder.filename = "model.onnx"
    decoder.cache_dir = str(tmp_path / "cache")
    decoder.quant_type = None
    decoder.onnx_dtype = ir.DataType.FLOAT16
    decoder.io_dtype = ir.DataType.FLOAT16
    decoder.use_paged_attention = True
    decoder.ple_attrs = {"layer_ids": {1}}
    decoder.hidden_size = 8
    decoder.compact_fp8_export = True
    decoder.engram_weights = ple
    reloads = []
    decoder.load_weights = lambda _: reloads.append(1) or SimpleNamespace(
        model=SimpleNamespace(language_model=SimpleNamespace(layers=[None, SimpleNamespace(ple=ple)]))
    )

    wrapper = object.__new__(Qwen4ExpModel)
    wrapper.text_only = True
    wrapper.input_path = "unused"
    wrapper.extra_options = {}
    wrapper.config = SimpleNamespace(text_config=text_config)
    wrapper.decoder = decoder
    wrapper.mtp = None
    wrapper.dflash2 = None

    out1 = tmp_path / "save1"
    out2 = tmp_path / "save2"
    out1.mkdir()
    out2.mkdir()
    wrapper.save_model(out1)
    assert not hasattr(decoder, "engram_weights")
    assert reloads == []
    wrapper.save_model(out2)
    assert reloads == [1]
    assert (out2 / "engram.onnx").is_file()


def test_qwen4_compact_package_save_model_reloads_ple_with_deferred_modelopt_loader(tmp_path):
    from safetensors.torch import save_file  # noqa: PLC0415

    import models.loaders.qwen4 as qwen4_loader  # noqa: PLC0415

    model_dir = tmp_path / "fp8_ckpt"
    model_dir.mkdir()
    config = {
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "quantization_config": {
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
            "activation_scheme": "dynamic",
        },
        "text_config": {
            "num_hidden_layers": 2,
            "hidden_size": 8,
            "vocab_size": 16,
            "eos_token_id": 0,
            "num_experts": 1,
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "ple_embed_dim": 8,
            "ple_layer_ids": [2],
        },
    }
    (model_dir / "config.json").write_text(json.dumps(config))
    tensors = {
        "model.language_model.embed_tokens.weight": torch.zeros((16, 8), dtype=torch.bfloat16),
        "lm_head.weight": torch.zeros((16, 8), dtype=torch.bfloat16),
        "model.language_model.norm.weight": torch.ones((8,), dtype=torch.bfloat16),
        "model.language_model.layers.1.ple.ple_embedding.layer_multipliers": torch.tensor([0, 1, 2], dtype=torch.int64),
        "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes": torch.tensor([7, 7, 7, 7], dtype=torch.int64),
        "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets": torch.tensor([0, 7, 14, 21], dtype=torch.int64),
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight": torch.randn((28, 8), dtype=torch.bfloat16),
    }
    save_file(tensors, str(model_dir / "model.safetensors"))

    quant_attrs = {"compact_fp8_to_int4": True, "stream_qwen4_engram": True}

    def load_deferred(path):
        loader = qwen4_loader.Qwen4ModeloptModel(
            "fp8", str(path), q_size=8, kv_size=8, intermediate_size=16, num_layers=2, quant_attrs=quant_attrs
        )
        assert loader.layers == []
        return loader

    initial_loader = load_deferred(model_dir)
    cached_ple = initial_loader.load_ple(1)

    decoder = Model.__new__(Model)
    decoder.make_graph("compact_deferred_decoder")
    decoder.make_initializer(torch.ones(8), "decoder.weight")
    decoder.filename = "model.onnx"
    decoder.cache_dir = str(tmp_path / "cache")
    decoder.quant_type = "fp8"
    decoder.quant_attrs = {"use_qdq": False}
    decoder.onnx_dtype = ir.DataType.FLOAT16
    decoder.io_dtype = ir.DataType.FLOAT16
    decoder.use_paged_attention = True
    decoder.ple_attrs = {"layer_ids": {1}}
    decoder.hidden_size = 8
    decoder.compact_fp8_export = True
    decoder.engram_weights = cached_ple
    decoder.load_weights = load_deferred

    wrapper = object.__new__(Qwen4ExpModel)
    wrapper.text_only = True
    wrapper.input_path = str(model_dir)
    wrapper.extra_options = {}
    wrapper.config = SimpleNamespace(
        text_config=SimpleNamespace(ngram_size=3, heads_per_ngram=2, ple_embed_dim=8, ple_layer_ids=[2])
    )
    wrapper.decoder = decoder
    wrapper.mtp = None
    wrapper.dflash2 = None

    out1 = tmp_path / "deferred_save1"
    out2 = tmp_path / "deferred_save2"
    out1.mkdir()
    out2.mkdir()
    wrapper.save_model(out1)
    assert not hasattr(decoder, "engram_weights")
    wrapper.save_model(out2)
    assert (out2 / "engram.onnx").is_file()


def test_qwen4_compact_fp8_rejects_uint4_and_asymmetric(tmp_path):
    from quantization.quant_config import QuantConfig  # noqa: PLC0415

    cfg = tiny_qwen4_config()
    cfg.quantization_config = {"quant_method": "fp8", "weight_block_size": [128, 128]}
    with pytest.raises(ValueError, match="requires symmetric INT4"):
        Qwen4ExpTextModel(cfg, ir.DataType.FLOAT16, ir.DataType.UINT4, "webgpu", str(tmp_path), {"text_only": True})

    asym_cfg = QuantConfig.from_dict({"io_dtype": "fp16", "weights": {"type": "int4", "symmetric": False}})
    with pytest.raises(ValueError, match="requires symmetric INT4"):
        Qwen4ExpTextModel(
            cfg,
            ir.DataType.FLOAT16,
            ir.DataType.INT4,
            "webgpu",
            str(tmp_path),
            {"text_only": True, "_quant_config": asym_cfg},
        )


def test_qwen4_compact_dense_int4_clamps_underflowing_scale():
    model = object.__new__(Qwen4ExpTextModel)
    model.ep = "webgpu"
    model.io_dtype = ir.DataType.FLOAT16
    model.onnx_dtype = ir.DataType.INT4
    model.compact_fp8_export = True
    model.use_paged_attention = False
    model.values = {}
    model.node_names = set()
    model.quant_type = "fp8"
    model.quantization_algo = "default"
    model.quant_attrs = {
        "bits": 4,
        "matmul_block_size": 32,
        "is_symmetric": True,
        "accuracy_level": 4,
        "op_types_to_quantize": ("MatMul",),
        "nodes_to_exclude": [],
        "use_qdq": False,
    }
    model.matmul_attrs = {"weights_prepacked": 0}
    model.extra_options = {}
    model.make_graph("underflow_dense_int4")
    model.graph.inputs.append(model.make_value("x", ir.DataType.FLOAT16, [1, 1, 32]))
    # Row 0 has a tiny nonzero value whose FP32 scale (~1e-8) underflows FP16 smallest subnormal (2^-24).
    # Row 1 is all zero and must keep a zero scale without producing NaNs.
    # Row 2 exceeds FP16 max (65504) so make_matmul_float routes this matrix through compact_fp32_weights.
    w = torch.zeros((3, 32), dtype=torch.float32)
    w[0, 0] = 8.0e-8
    w[2, 0] = 70000.0
    name = model.make_matmul_float(SimpleNamespace(weight=w), "/proj/MatMul", "x")
    model.graph.outputs.append(model.values[f"{name}/output_0"])

    nbits_model = model.to_nbits()
    inits = nbits_model.graph.initializers
    scale_key = next(k for k in inits if k.endswith("_scales") or k.endswith("_scale"))
    qw_key = next(k for k in inits if "_Q4" in k)
    scales = inits[scale_key].const_value.numpy()
    assert scales.dtype == np.float16
    assert np.isfinite(scales).all()
    min_fp16 = float(np.nextafter(np.float16(0.0), np.float16(1.0)))
    assert abs(float(scales.reshape(3, 1)[0, 0])) == pytest.approx(min_fp16)
    assert float(scales.reshape(3, 1)[1, 0]) == 0.0
    assert abs(float(scales.reshape(3, 1)[2, 0])) > 1000.0
    qw = inits[qw_key].const_value.numpy().reshape(3, 1, 16)
    nibble0 = int(qw[0, 0, 0] & 0xF) - 8
    assert abs(nibble0) == 1



