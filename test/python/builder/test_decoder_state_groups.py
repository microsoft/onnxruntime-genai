# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from _builder_test_utils import load_builder_module

BUILDERS_DIR = Path(__file__).parents[3] / "src" / "python" / "py" / "models" / "builders"
sys.path.insert(0, str(BUILDERS_DIR.parent))


def _load_builder_module(module_name):
    return load_builder_module(module_name)


sys.modules.setdefault("models", types.ModuleType("models"))
builders_package = sys.modules.setdefault("models.builders", types.ModuleType("models.builders"))
builders_package.__path__ = [str(BUILDERS_DIR)]

base_module = _load_builder_module("base")
qwen_module = _load_builder_module("qwen")
Model = base_module.Model
Qwen35TextModel = qwen_module.Qwen35TextModel
Qwen4ExpTextModel = qwen_module.Qwen4ExpTextModel


def test_prequantized_linear_attention_gate_is_rejected():
    model = Qwen35TextModel.__new__(Qwen35TextModel)

    with pytest.raises(ValueError, match="must remain dense"):
        model.require_dense_linear_attention_gate(SimpleNamespace(qweight=object()), "/linear_attn/a_proj/MatMul")


class _NoGenerationConfig:
    @staticmethod
    def from_pretrained(*args, **kwargs):
        raise FileNotFoundError("no generation_config.json")


def _make_config_model(model_type, layer_types=None, use_paged_attention=True):
    model = model_type.__new__(model_type)
    model.hf_token = None
    model.hf_remote = False
    model.ep = "cuda"
    model.ep_attrs = {"cuda": {}}
    model.extra_options = {}
    model.use_paged_attention = use_paged_attention
    model.use_windowed_paged_kv_cache = False
    model.past_present_share_buffer = False
    model.context_length = 262144
    model.context_length_attrs = {
        "state_window": 0,
        "state_window_dims": [],
        "state_update_capacity": 0,
        "window_kv_cache": True,
        "window_kv_cache_slack": 0,
    }
    model.filename = "model.onnx"
    model.head_size = 256
    model.hidden_size = 5120
    model.num_attn_heads = 24
    model.num_kv_heads = 4
    model.num_layers = 64
    model.model_type = "Qwen3_5_textForCausalLM"
    model.vocab_size = 248320
    model.window_size = None
    model.eps_with_windowed_kv_cache = {"cuda"}
    model.matmul_attrs = {"weights_prepacked": 0}
    model.attention_attrs = {"paged_block_size": 256}
    model.input_names = {
        "input_ids": "input_ids",
        "block_table": "block_table",
        "cumulative_sequence_lengths": "cumulative_sequence_lengths",
        "past_sequence_lengths": "past_sequence_lengths",
        "attention_metadata": "attention_metadata",
        "past_key_values.key": "past_key_values.%d.key",
        "past_key_values.value": "past_key_values.%d.value",
        "past.conv": "past.%d.conv",
        "past.recurrent": "past.%d.recurrent",
    }
    model.output_names = {
        "logits": "logits",
        "present.key": "present.%d.key",
        "present.value": "present.%d.value",
        "present.conv": "present.%d.conv",
        "present.recurrent": "present.%d.recurrent",
    }
    model.layer_types = layer_types if layer_types is not None else ["full_attention"] * model.num_layers
    return model


def _write_config(monkeypatch, tmp_path, model):
    hf_config = SimpleNamespace(eos_token_id=[248044], bos_token_id=248045, pad_token_id=248044)
    monkeypatch.setattr(base_module, "GenerationConfig", _NoGenerationConfig)
    make_config = Model.make_genai_config.__get__(model)
    make_config(hf_config, {}, str(tmp_path))
    return json.loads((tmp_path / "genai_config.json").read_text())


def test_composite_config_resolves_nested_and_tokenizer_special_token_ids(monkeypatch, tmp_path):
    hf_config = SimpleNamespace(text_config=SimpleNamespace(bos_token_id=None, eos_token_id=248044, pad_token_id=None))
    tokenizer = SimpleNamespace(
        bos_token_id=None,
        eos_token="<|im_end|>",
        eos_token_id=248046,
        pad_token_id=None,
        convert_tokens_to_ids=lambda _token: 248046,
    )
    monkeypatch.setattr(base_module, "GenerationConfig", _NoGenerationConfig)
    monkeypatch.setattr(base_module.AutoTokenizer, "from_pretrained", lambda *_args, **_kwargs: tokenizer)

    model = _make_config_model(Qwen35TextModel)
    model.model_name_or_path = "Qwen/Qwen3.5-2B"
    config = Model.make_genai_config.__get__(model)
    config(hf_config, {}, str(tmp_path))

    output = json.loads((tmp_path / "genai_config.json").read_text())["model"]
    assert output["bos_token_id"] == 1
    assert output["eos_token_id"] == [248046, 248044]
    assert output["pad_token_id"] == 248044


@pytest.mark.parametrize("eos_token", [None, "<|im_end|>"])
def test_special_token_resolution_ignores_unusable_tokenizer_eos(monkeypatch, eos_token):
    def fail_conversion(_token):
        raise ValueError("token conversion failed")

    tokenizer = SimpleNamespace(
        bos_token_id=None,
        eos_token=eos_token,
        eos_token_id=None,
        pad_token_id=None,
        convert_tokens_to_ids=fail_conversion,
    )
    monkeypatch.setattr(base_module.AutoTokenizer, "from_pretrained", lambda *_args, **_kwargs: tokenizer)

    model = _make_config_model(Qwen35TextModel)
    model.model_name_or_path = "Qwen/Qwen3.5-2B"
    config = SimpleNamespace(bos_token_id=None, eos_token_id=248044, pad_token_id=None)

    assert model.resolve_special_token_ids(config, {}) == (1, 248044, 248044)


def _recording_model():
    model = Model.__new__(Model)
    model.io_dtype = base_module.ir.DataType.FLOAT16
    model.nodes = []
    model.values = []
    model.casts = []
    model.make_node = lambda op_type, **kwargs: model.nodes.append((op_type, kwargs))
    model.make_value = lambda name, dtype, shape: model.values.append((name, dtype, shape))
    model.make_cast = lambda name, input_name, dtype, shape: (
        model.casts.append((name, input_name, dtype, shape)),
        model.values.append((f"{name}/output_0", dtype, shape)),
    )
    return model


def test_common_paged_builder_emits_paged_kv_group(monkeypatch, tmp_path):
    config = _write_config(monkeypatch, tmp_path, _make_config_model(Model))

    assert config["model"]["decoder"]["state_groups"] == [
        {
            "kind": "paged_kv",
            "layer_ids": list(range(64)),
        }
    ]


def test_common_nonpaged_builder_preserves_manifest_absence(monkeypatch, tmp_path):
    config = _write_config(
        monkeypatch,
        tmp_path,
        _make_config_model(Model, use_paged_attention=False),
    )

    assert "state_groups" not in config["model"]["decoder"]


@pytest.mark.parametrize(
    "ep,enabled,prepacked,expected",
    [
        ("cuda", True, 0, True),
        ("cuda", False, 0, False),
        ("cuda", False, 1, True),
        ("cpu", True, 0, False),
    ],
)
def test_fpa_intb_session_option_selection(monkeypatch, tmp_path, ep, enabled, prepacked, expected):
    model = _make_config_model(Model)
    model.ep = ep
    model.ep_attrs = {ep: {}}
    model.extra_options["enable_cuda_fpa_intb_gemm"] = enabled
    model.matmul_attrs["weights_prepacked"] = prepacked

    config = _write_config(monkeypatch, tmp_path, model)

    session_options = config["model"]["decoder"]["session_options"]
    assert ("ep.cuda.fpa_intb_gemm" in session_options) is expected


@pytest.mark.parametrize(
    "ep,prepacked,expected",
    [
        ("cuda", 0, False),
        ("cuda", 1, True),
        ("cuda", 2, True),
        ("cpu", 1, False),
    ],
)
def test_prepacked_matmulnbits_disables_bias_fusion(monkeypatch, tmp_path, ep, prepacked, expected):
    model = _make_config_model(Model)
    model.ep = ep
    model.ep_attrs = {ep: {}}
    model.matmul_attrs["weights_prepacked"] = prepacked

    config = _write_config(monkeypatch, tmp_path, model)

    session_options = config["model"]["decoder"]["session_options"]
    assert (session_options.get("optimization.disable_specified_optimizers") == "MatMulNBitsFusion") is expected


def test_qwen_all_attention_builder_emits_paged_kv_group(monkeypatch, tmp_path):
    config = _write_config(
        monkeypatch,
        tmp_path,
        _make_config_model(Qwen35TextModel, layer_types=["full_attention"] * 64),
    )

    assert config["model"]["decoder"]["state_groups"][0]["kind"] == "paged_kv"
    assert config["model"]["decoder"]["state_groups"][0]["layer_ids"] == list(range(64))


@pytest.mark.parametrize(
    ("layer_types", "expected"),
    [
        (
            ["sliding_attention"],
            [
                {
                    "kind": "paged_kv",
                    "layer_ids": [0],
                }
            ],
        ),
        (
            ["conv"],
            [
                {
                    "kind": "fixed_conv",
                    "layer_ids": [0],
                }
            ],
        ),
        (
            ["linear_attention"],
            [
                {
                    "kind": "fixed_conv",
                    "layer_ids": [0],
                },
                {
                    "kind": "fixed_recurrent",
                    "layer_ids": [0],
                },
            ],
        ),
    ],
)
def test_state_groups_are_added_only_for_matching_layers(layer_types, expected):
    model = _make_config_model(Model, layer_types=layer_types)

    inputs = {
        "past_key_names": "past_key_values.%d.key",
        "past_value_names": "past_key_values.%d.value",
        "past_conv_names": "past.%d.conv",
        "past_recurrent_names": "past.%d.recurrent",
    }
    outputs = {
        "present_key_names": "present.%d.key",
        "present_value_names": "present.%d.value",
        "present_conv_names": "present.%d.conv",
        "present_recurrent_names": "present.%d.recurrent",
    }
    assert model.make_decoder_state_groups(inputs, outputs) == expected


def test_qwen38_official_geometry_emits_exact_sparse_groups(monkeypatch, tmp_path):
    layer_types = ["full_attention" if (layer_id + 1) % 4 == 0 else "linear_attention" for layer_id in range(64)]
    config = _write_config(
        monkeypatch,
        tmp_path,
        _make_config_model(Qwen35TextModel, layer_types=layer_types),
    )

    groups = config["model"]["decoder"]["state_groups"]
    assert [group["kind"] for group in groups] == [
        "paged_kv",
        "fixed_conv",
        "fixed_recurrent",
    ]
    assert groups[0]["layer_ids"] == list(range(3, 64, 4))
    assert groups[1]["layer_ids"] == [i for i in range(64) if (i + 1) % 4 != 0]
    assert groups[2]["layer_ids"] == groups[1]["layer_ids"]
    decoder = config["model"]["decoder"]
    assert decoder["inputs"]["past_conv_names"] == "past.%d.conv"
    assert decoder["inputs"]["past_recurrent_names"] == "past.%d.recurrent"
    assert decoder["outputs"]["present_conv_names"] == "present.%d.conv"
    assert decoder["outputs"]["present_recurrent_names"] == "present.%d.recurrent"


@pytest.mark.parametrize(("ple_layer_ids", "layers"), [([1], ["linear_attention"]), ([], ["indexed_attention"])])
def test_qwen4_exp_rejects_deferred_ple_and_indexer_state(monkeypatch, ple_layer_ids, layers):
    def configure_parent(model, *_):
        model.layer_types = layers

    monkeypatch.setattr(qwen_module.Qwen35MoETextModel, "__init__", configure_parent)
    config = SimpleNamespace(ple_layer_ids=ple_layer_ids)
    with pytest.raises(ValueError, match="deferred_state_update does not support Qwen4 PLE or indexer state"):
        Qwen4ExpTextModel(config, None, None, "cuda", None, {"deferred_state_update": True})


def test_qwen4_exp_paged_state_groups_own_ple_and_sparse_kv():
    model = _make_config_model(
        Qwen4ExpTextModel,
        layer_types=["linear_attention", "indexed_attention"],
    )
    model.ple_attrs = {"layer_ids": {0}}

    groups = model.make_decoder_state_groups({}, {})

    assert groups == [
        {"kind": "paged_kv", "layer_ids": [1]},
        {"kind": "fixed_conv", "layer_ids": [0]},
        {"kind": "fixed_recurrent", "layer_ids": [0]},
        {"kind": "fixed_ple", "layer_ids": [0]},
    ]


def test_qwen4_exp_adds_indexer_group_only_with_complete_bindings():
    model = _make_config_model(
        Qwen4ExpTextModel,
        layer_types=["indexed_attention"],
    )
    model.ple_attrs = {"layer_ids": set()}
    model.input_names.update(
        {
            "past.indexer": {0: "past.0.indexer_key"},
            "past.indexer_kv_buffer": {0: "past.0.indexer_kv_buffer"},
            "past.indexer_state_lengths": {0: "past.0.indexer_state_lengths"},
        }
    )

    groups = model.make_decoder_state_groups({}, {})

    assert groups == [
        {"kind": "paged_kv", "layer_ids": [0]},
        {"kind": "fixed_indexer", "layer_ids": [0]},
    ]


def test_qwen4_exp_emits_complete_compact_ple_and_indexer_manifest(monkeypatch, tmp_path):
    model = _make_config_model(
        Qwen4ExpTextModel,
        layer_types=["linear_attention", "indexed_attention"],
    )
    model.num_layers = 2
    model.ple_attrs = {"layer_ids": {0}, "token_pad_id": 1, "external": False}
    model.sparse_indexer_attrs = {"compress_ratio": 4, "fixed_cache": False}
    model.linear_num_key_heads = 2
    model.context_length_attrs["state_update_capacity"] = 7
    model.input_names.update(
        {
            "state_update.capture_count": "state_update_capture_count",
            "state_update.active": "state_update_active",
            "past.indexer": {1: "past.1.indexer_key"},
            "past.indexer_kv_buffer": {1: "past.1.indexer_kv_buffer"},
            "past.indexer_state_lengths": {1: "past.1.indexer_state_lengths"},
        }
    )
    model.output_names.update(
        {
            "state_update.ple_tokens": {0: "state_update.0.ple_tokens"},
            "state_update.ple_conv_value": {0: "state_update.0.ple_conv_value"},
            "state_update.indexer": {1: "state_update.1.indexer"},
            "present.indexer": {1: "present.1.indexer_key"},
            "present.indexer_kv_buffer": {1: "present.1.indexer_kv_buffer"},
            "present.indexer_state_lengths": {1: "present.1.indexer_state_lengths"},
        }
    )

    decoder = _write_config(monkeypatch, tmp_path, model)["model"]["decoder"]

    assert decoder["outputs"]["state_update_ple_token_names"] == "state_update.%d.ple_tokens"
    assert decoder["outputs"]["state_update_ple_conv_value_names"] == "state_update.%d.ple_conv_value"
    assert decoder["outputs"]["state_update_indexer_names"] == "state_update.%d.indexer"
    assert decoder["state_groups"][-2:] == [
        {"kind": "fixed_ple", "layer_ids": [0], "state_update": {"capacity": 7}},
        {
            "kind": "fixed_indexer",
            "layer_ids": [1],
            "state_update": {"capacity": 7, "compress_ratio": 4},
        },
    ]


def test_qwen4_exp_config_emits_packed_indexer_state_group(monkeypatch, tmp_path):
    model = _make_config_model(
        Qwen4ExpTextModel,
        layer_types=["indexed_attention"],
    )
    model.num_layers = 1
    model.ple_attrs = {"layer_ids": set(), "token_pad_id": 248044, "external": False}
    model.sparse_indexer_attrs = {"compress_ratio": 4, "fixed_cache": False}
    model.input_names.update(
        {
            "past.indexer": {0: "past.0.indexer_key"},
            "past.indexer_kv_buffer": {0: "past.0.indexer_kv_buffer"},
            "past.indexer_state_lengths": {0: "past.0.indexer_state_lengths"},
        }
    )
    model.output_names.update(
        {
            "present.indexer": {0: "present.0.indexer_key"},
            "present.indexer_kv_buffer": {0: "present.0.indexer_kv_buffer"},
            "present.indexer_state_lengths": {0: "present.0.indexer_state_lengths"},
        }
    )

    decoder = _write_config(monkeypatch, tmp_path, model)["model"]["decoder"]

    assert decoder["state_groups"] == [
        {"kind": "paged_kv", "layer_ids": [0]},
        {"kind": "fixed_indexer", "layer_ids": [0]},
    ]
    assert decoder["inputs"]["past_indexer_names"] == "past.%d.indexer_key"
    assert decoder["inputs"]["past_indexer_kv_buffer_names"] == "past.%d.indexer_kv_buffer"
    assert decoder["inputs"]["past_indexer_state_lengths_names"] == "past.%d.indexer_state_lengths"


def test_qwen38_compact_state_update_bindings_are_emitted(monkeypatch, tmp_path):
    model = _make_config_model(Qwen35TextModel, layer_types=["linear_attention", "full_attention"])
    model.context_length_attrs["state_update_capacity"] = 3
    model.linear_num_key_heads = 2
    model.input_names["state_update.capture_count"] = "custom_state_update_capture_count"
    model.input_names["state_update.active"] = "custom_state_update_active"
    model.output_names["state_update.conv_value"] = {0: "state_update.0.conv_value"}
    model.output_names["state_update.recurrent_capsule"] = {0: "state_update.0.recurrent_capsule"}

    decoder = _write_config(monkeypatch, tmp_path, model)["model"]["decoder"]

    assert decoder["state_update_capacity"] == 3
    assert decoder["inputs"]["state_update_capture_count"] == "custom_state_update_capture_count"
    assert decoder["inputs"]["state_update_active"] == "custom_state_update_active"
    assert decoder["outputs"]["state_update_conv_value_names"] == "state_update.%d.conv_value"
    assert decoder["outputs"]["state_update_recurrent_capsule_names"] == "state_update.%d.recurrent_capsule"


def test_qwen38_capacity_without_bindings_is_not_recorded(monkeypatch, tmp_path):
    model = _make_config_model(Qwen35TextModel, layer_types=["linear_attention", "full_attention"])
    model.context_length_attrs["state_update_capacity"] = 3

    decoder = _write_config(monkeypatch, tmp_path, model)["model"]["decoder"]

    assert "state_update_capacity" not in decoder


def test_qwen38_compact_state_groups_are_checkpoint_free(monkeypatch, tmp_path):
    model = _make_config_model(
        Qwen35TextModel,
        layer_types=["linear_attention", "full_attention"],
    )
    model.num_layers = 2
    model.context_length_attrs["state_update_capacity"] = 3
    model.linear_num_key_heads = 2
    model.input_names["state_update.capture_count"] = "state_update_capture_count"
    model.input_names["state_update.active"] = "state_update_active"
    model.output_names["state_update.conv_value"] = {0: "state_update.0.conv_value"}
    model.output_names["state_update.recurrent_capsule"] = {0: "state_update.0.recurrent_capsule"}
    config = _write_config(monkeypatch, tmp_path, model)

    conv_group, recurrent_group = config["model"]["decoder"]["state_groups"][1:]
    assert conv_group["state_update"] == {
        "capacity": 3,
    }
    assert recurrent_group["state_update"] == {
        "capacity": 3,
        "key_head_count": 2,
    }
    for group in (conv_group, recurrent_group):
        assert "bindings" not in group
        assert "checkpoint_count" not in group
        assert "checkpoint_alignment" not in group


def test_varlen_ops_emit_compact_state_updates_at_exact_slots():
    model = _recording_model()
    model.make_varlen_causal_conv_with_state(
        "/conv",
        root_input="x",
        weight="weight",
        cumulative_sequence_length="cu",
        bias="bias",
        past_conv_state="past",
        present_conv_state="present",
        state_update_capture_count="capture_count",
        state_update_capacity=3,
        state_update_value="state_update.0.conv_value",
        output_shape=["num_tokens", 48],
        present_conv_shape=["batch_size", 48, 3],
        state_update_value_shape=["batch_size", 3, 48],
    )
    conv = model.nodes[-1][1]
    assert conv["inputs"] == ["x", "weight", "cu", "bias", "past", "capture_count"]
    assert conv["outputs"] == ["/conv/output_0", "present", "state_update.0.conv_value"]
    assert conv["state_update_capacity"] == 3
    assert conv["dilation"] == 1

    model.make_varlen_gated_delta_net(
        "/gdn",
        q_path="q",
        k_path="k",
        v_path="v",
        cumulative_sequence_length="cu",
        past_recurrent_state="past",
        present_recurrent_state="present",
        decay="a",
        beta="b",
        a_log="a_log",
        dt_bias="dt_bias",
        gate_shape=["num_tokens", 3],
        gate_activation="qwen",
        beta_activation="sigmoid",
        qk_l2_norm=1,
        scale=0.0,
        state_update_capture_count="capture_count",
        state_update_active="active",
        state_update_capacity=3,
        state_update_capsule="state_update.0.recurrent_capsule",
        state_update_capsule_shape=["batch_size", 105],
        output_shape=["num_tokens", 3, 8],
        present_recurrent_shape=["batch_size", 3, 8, 4],
    )
    gdn = model.nodes[-1][1]
    assert gdn["inputs"] == [
        "q",
        "k",
        "v",
        "cu",
        "/gdn/decay_fp32/Cast/output_0",
        "/gdn/beta_fp32/Cast/output_0",
        "past",
        "a_log",
        "dt_bias",
        "capture_count",
        "active",
    ]
    assert gdn["outputs"] == ["/gdn/output_0", "present", "state_update.0.recurrent_capsule"]
    assert gdn["state_update_capacity"] == 3
    assert gdn["scale"] == 0.0


def test_varlen_ops_place_pending_state_updates_at_inputs_11_and_12():
    model = _recording_model()
    model.make_varlen_causal_conv_with_state(
        "/conv",
        root_input="x",
        weight="weight",
        cumulative_sequence_length="cu",
        bias="bias",
        past_conv_state="past",
        present_conv_state="present",
        state_update_capture_count="capture_count",
        state_update_capacity=3,
        state_update_value="state_update.0.conv_value",
        pending_state_update="past_state_update.0.conv_value",
        state_update_pending_count="pending_count",
        output_shape=["num_tokens", 48],
        present_conv_shape=["batch_size", 48, 3],
        state_update_value_shape=["batch_size", 3, 48],
    )
    conv = model.nodes[-1][1]
    assert conv["inputs"] == ["x", "weight", "cu", "bias", "past", "capture_count"] + [""] * 5 + [
        "past_state_update.0.conv_value",
        "pending_count",
    ]

    model.make_varlen_gated_delta_net(
        "/gdn",
        q_path="q",
        k_path="",
        v_path="",
        cumulative_sequence_length="cu",
        past_recurrent_state="past",
        present_recurrent_state="present",
        decay="a",
        beta="b",
        a_log="a_log",
        dt_bias="dt_bias",
        gate_shape=["num_tokens", 3],
        gate_activation="qwen",
        beta_activation="sigmoid",
        qk_l2_norm=1,
        scale=0.0,
        state_update_capture_count="capture_count",
        state_update_active="active",
        state_update_capacity=3,
        state_update_capsule="state_update.0.recurrent_capsule",
        state_update_capsule_shape=["batch_size", 105],
        pending_state_update="past_state_update.0.recurrent_capsule",
        state_update_pending_count="pending_count",
        output_shape=["num_tokens", 3, 8],
        present_recurrent_shape=["batch_size", 3, 8, 4],
    )
    gdn = model.nodes[-1][1]
    assert len(gdn["inputs"]) == 13
    assert gdn["inputs"][11:] == ["past_state_update.0.recurrent_capsule", "pending_count"]


@pytest.mark.parametrize("deferred", [False, True])
def test_varlen_ops_bind_tree_parent_ids_at_input_13(deferred):
    model = _recording_model()
    model.input_names = {"tree_parent_ids": "tree_parent_ids"}
    pending = {"state_update_pending_count": "pending_count"} if deferred else {}
    model.make_varlen_causal_conv_with_state(
        "/conv",
        root_input="x",
        weight="weight",
        cumulative_sequence_length="cu",
        bias="bias",
        past_conv_state="past",
        present_conv_state="present",
        state_update_capture_count="capture_count",
        state_update_capacity=32,
        state_update_value="state_update.0.conv_value",
        output_shape=["num_tokens", 48],
        present_conv_shape=["batch_size", 48, 3],
        state_update_value_shape=["batch_size", 32, 48],
        **({"pending_state_update": "past_state_update.0.conv_value", **pending} if deferred else {}),
    )
    conv = model.nodes[-1][1]["inputs"]
    assert len(conv) == 14
    assert conv[5] == "capture_count"
    assert conv[13] == "tree_parent_ids"
    assert conv[11:13] == (["past_state_update.0.conv_value", "pending_count"] if deferred else ["", ""])

    model.make_varlen_gated_delta_net(
        "/gdn",
        q_path="q",
        k_path="",
        v_path="",
        cumulative_sequence_length="cu",
        past_recurrent_state="past",
        present_recurrent_state="present",
        decay="a",
        beta="b",
        a_log="a_log",
        dt_bias="dt_bias",
        gate_shape=["num_tokens", 3],
        gate_activation="qwen",
        beta_activation="sigmoid",
        qk_l2_norm=1,
        scale=0.0,
        state_update_capture_count="capture_count",
        state_update_active="active",
        state_update_capacity=32,
        state_update_capsule="state_update.0.recurrent_capsule",
        state_update_capsule_shape=["batch_size", 105],
        output_shape=["num_tokens", 3, 8],
        present_recurrent_shape=["batch_size", 3, 8, 4],
        **({"pending_state_update": "past_state_update.0.recurrent_capsule", **pending} if deferred else {}),
    )
    gdn = model.nodes[-1][1]["inputs"]
    assert len(gdn) == 14
    assert gdn[9:11] == ["capture_count", "active"]
    assert gdn[13] == "tree_parent_ids"


def test_tree_verification_validation_rejects_unbound_tree_ops():
    ir = base_module.ir
    model = Model.__new__(Model)
    model.input_names = {"tree_parent_ids": "tree_parent_ids"}
    tree = ir.Value(name="tree_parent_ids")
    x = ir.Value(name="x")
    bound = ir.node("VarlenCausalConvWithState", [x] + [None] * 12 + [tree], domain="com.microsoft", name="/bound")
    unbound = ir.node("GatedDeltaNet", [x], domain="com.microsoft", name="/unbound")
    model.model = SimpleNamespace(graph=[bound])
    model.validate_tree_parent_ids_bindings()

    model.model = SimpleNamespace(graph=[bound, unbound])
    with pytest.raises(ValueError, match="/unbound to read tree_parent_ids at input 13"):
        model.validate_tree_parent_ids_bindings()

    model.input_names = {}
    model.validate_tree_parent_ids_bindings()


def test_tree_verification_binds_tree_parent_ids_in_genai_config(monkeypatch, tmp_path):
    model = _make_config_model(Model)
    model.input_names["tree_parent_ids"] = "tree_parent_ids"

    decoder = _write_config(monkeypatch, tmp_path, model)["model"]["decoder"]

    assert decoder["inputs"]["tree_parent_ids"] == "tree_parent_ids"


def test_qwen35_tree_verification_requires_state_update_capacity():
    model = _packed_gated_delta_net_model(capacity=0)
    model.input_names["tree_parent_ids"] = "tree_parent_ids"

    with pytest.raises(ValueError, match="tree_verification requires a nonzero state_update_capacity"):
        model.configure_gated_delta_net_io()


def test_varlen_ops_omit_compact_state_updates_at_zero_capacity():
    model = _recording_model()
    model.make_varlen_causal_conv_with_state(
        "/conv",
        root_input="x",
        weight="weight",
        cumulative_sequence_length="cu",
        bias="bias",
        past_conv_state="past",
        present_conv_state="present",
        state_update_capacity=0,
        output_shape=["num_tokens", 48],
        present_conv_shape=["batch_size", 48, 3],
        dilation=3,
    )
    conv = model.nodes[-1][1]
    assert conv["inputs"] == ["x", "weight", "cu", "bias", "past"]
    assert conv["outputs"] == ["/conv/output_0", "present"]
    assert "state_update_capacity" not in conv
    assert conv["dilation"] == 3

    model.make_varlen_gated_delta_net(
        "/gdn",
        q_path="q",
        k_path="k",
        v_path="v",
        cumulative_sequence_length="cu",
        past_recurrent_state="past",
        present_recurrent_state="present",
        decay="a",
        beta="b",
        a_log="a_log",
        dt_bias="dt_bias",
        gate_shape=["num_tokens", 3],
        state_update_capacity=0,
        output_shape=["num_tokens", 3, 8],
        present_recurrent_shape=["batch_size", 3, 8, 4],
    )
    gdn = model.nodes[-1][1]
    assert gdn["inputs"] == [
        "q",
        "k",
        "v",
        "cu",
        "/gdn/decay_fp32/Cast/output_0",
        "/gdn/beta_fp32/Cast/output_0",
        "past",
        "a_log",
        "dt_bias",
    ]
    assert gdn["outputs"] == ["/gdn/output_0", "present"]
    assert "state_update_capacity" not in gdn


def test_varlen_gated_delta_net_requires_compact_state_update_input_pair():
    model = _recording_model()
    common = {
        "q_path": "q",
        "k_path": "k",
        "v_path": "v",
        "cumulative_sequence_length": "cu",
        "past_recurrent_state": "past",
        "present_recurrent_state": "present",
        "decay": "a",
        "beta": "b",
        "a_log": "a_log",
        "dt_bias": "dt_bias",
        "gate_shape": ["num_tokens", 3],
        "state_update_capacity": 3,
        "state_update_capsule": "capsule",
        "state_update_capsule_shape": ["batch_size", 105],
        "output_shape": ["num_tokens", 3, 8],
        "present_recurrent_shape": ["batch_size", 3, 8, 4],
    }

    with pytest.raises(ValueError, match="state_update_capture_count and state_update_active are required"):
        model.make_varlen_gated_delta_net("/gdn", **common)

    with pytest.raises(
        ValueError, match="state_update_capture_count and state_update_active must be provided together"
    ):
        model.make_varlen_gated_delta_net("/gdn", state_update_capture_count="capture_count", **common)


def test_dense_and_packed_gated_delta_net_share_one_attribute_policy():
    model = _recording_model()
    shared = dict(
        q_path="q",
        k_path="k",
        v_path="v",
        decay="a",
        beta="b",
        gate_shape=["batch_size", "sequence_length", 3],
        output_shape=["batch_size", "sequence_length", 3, 8],
    )
    model.make_gated_delta_net("/gdn", initial_state="past", final_state="present", state_shape=[3], **shared)
    dense = model.nodes[-1][1]

    model.make_varlen_gated_delta_net(
        "/varlen_gdn",
        cumulative_sequence_length="cu",
        past_recurrent_state="past",
        present_recurrent_state="present",
        present_recurrent_shape=[3],
        **shared,
    )
    packed = model.nodes[-1][1]

    attributes = ("update_rule", "scale", "gate_activation", "beta_activation", "qk_l2_norm", "chunk_size")
    assert {key: dense[key] for key in attributes} == {key: packed[key] for key in attributes}
    assert dense["scale"] == 0.0
    assert dense["chunk_size"] == 64


def test_dense_gated_delta_net_casts_gates_to_float32():
    model = _recording_model()
    model.make_gated_delta_net(
        "/gdn",
        q_path="q",
        k_path="k",
        v_path="v",
        initial_state="past",
        final_state="present",
        decay="a",
        beta="b",
        gate_shape=["batch_size", "sequence_length", 3],
        output_shape=["batch_size", "sequence_length", 3, 8],
        state_shape=["batch_size", 3, 8, 4],
    )

    assert model.casts == [
        ("/gdn/decay_fp32/Cast", "a", base_module.ir.DataType.FLOAT, ["batch_size", "sequence_length", 3]),
        ("/gdn/beta_fp32/Cast", "b", base_module.ir.DataType.FLOAT, ["batch_size", "sequence_length", 3]),
    ]
    assert model.nodes[-1][1]["inputs"][4:7] == [
        "/gdn/decay_fp32/Cast/output_0",
        "/gdn/beta_fp32/Cast/output_0",
        "past",
    ]


def test_dense_gated_delta_net_supports_bfloat16_io():
    model = _recording_model()
    model.io_dtype = base_module.ir.DataType.BFLOAT16
    model.make_gated_delta_net(
        "/gdn",
        q_path="q",
        k_path="k",
        v_path="v",
        initial_state="past",
        final_state="present",
        decay="a",
        beta="b",
        gate_shape=["batch_size", "sequence_length", 3],
        output_shape=["batch_size", "sequence_length", 3, 8],
        state_shape=["batch_size", 3, 8, 4],
    )

    assert model.values[-2] == (
        "/gdn/output_0",
        base_module.ir.DataType.BFLOAT16,
        ["batch_size", "sequence_length", 3, 8],
    )
    assert model.values[-1] == (
        "present",
        base_module.ir.DataType.FLOAT,
        ["batch_size", 3, 8, 4],
    )


@pytest.mark.parametrize(
    ("state_window", "ep", "message"),
    [
        (0, "cpu", "CUDA, WebGPU, AMDGPU or MLX execution provider"),
        (1, "cuda", "state_window must be 0 or at least 2"),
        (9, "amdgpu", "must not exceed 7"),
        (10, "mlx", "must not exceed 9"),
    ],
)
def test_qwen35_gated_delta_net_validation(state_window, ep, message):
    model = Qwen35TextModel.__new__(Qwen35TextModel)
    model.use_paged_attention = True
    model.io_dtype = base_module.ir.DataType.FLOAT16
    model.context_length_attrs = {"state_update_capacity": 0}
    with pytest.raises(ValueError, match=message):
        model.validate_gated_delta_net_options(state_window, ep)


@pytest.mark.parametrize("ep", ["cuda", "webgpu", "amdgpu", "mlx"])
def test_qwen35_gated_delta_net_supported_providers(ep):
    model = _amdgpu_gated_delta_net_model(capacity=0)
    model.ep = ep
    model.validate_gated_delta_net_options(0, ep)


def test_qwen35_gated_delta_net_mlx_paged_io_and_validation():
    model = _packed_gated_delta_net_model(capacity=8, io_dtype=base_module.ir.DataType.FLOAT16)
    model.ep = "mlx"
    model.validate_gated_delta_net_options(9, "mlx")
    model.configure_gated_delta_net_io()
    assert model.input_types["past.recurrent"] == base_module.ir.DataType.FLOAT
    assert model.output_types["present.recurrent"] == base_module.ir.DataType.FLOAT
    assert model.context_length_attrs["state_update_capacity"] == 8

    non_paged = Qwen35TextModel.__new__(Qwen35TextModel)
    non_paged.use_paged_attention = False
    non_paged.io_dtype = base_module.ir.DataType.FLOAT16
    non_paged.context_length_attrs = {"state_update_capacity": 3}
    with pytest.raises(ValueError, match="MLX compact recurrent state capture requires paged attention"):
        non_paged.validate_gated_delta_net_options(0, "mlx")

    over_limit = _packed_gated_delta_net_model(capacity=9, io_dtype=base_module.ir.DataType.FLOAT16)
    over_limit.ep = "mlx"
    with pytest.raises(ValueError, match="MLX compact state_update_capacity must not exceed 8"):
        over_limit.validate_gated_delta_net_options(0, "mlx")


@pytest.mark.parametrize("use_paged_attention", [False, True])
def test_qwen35_gated_delta_net_accepts_webgpu(use_paged_attention):
    model = Qwen35TextModel.__new__(Qwen35TextModel)
    model.use_paged_attention = use_paged_attention
    model.io_dtype = base_module.ir.DataType.FLOAT16
    model.context_length_attrs = {"state_update_capacity": 0}
    model.validate_gated_delta_net_options(0, "webgpu")


def test_qwen35_non_paged_gated_delta_net_accepts_webgpu_fp32():
    model = Qwen35TextModel.__new__(Qwen35TextModel)
    model.use_paged_attention = False
    model.io_dtype = base_module.ir.DataType.FLOAT
    model.context_length_attrs = {"state_update_capacity": 0}
    model.validate_gated_delta_net_options(0, "webgpu")


@pytest.mark.parametrize(
    "use_paged_attention,io_dtype",
    [(True, base_module.ir.DataType.FLOAT), (False, base_module.ir.DataType.BFLOAT16)],
)
def test_qwen35_gated_delta_net_rejects_unsupported_webgpu_dtype(use_paged_attention, io_dtype):
    model = Qwen35TextModel.__new__(Qwen35TextModel)
    model.use_paged_attention = use_paged_attention
    model.io_dtype = io_dtype
    model.context_length_attrs = {"state_update_capacity": 0}
    with pytest.raises(ValueError, match="WebGPU require FP16"):
        model.validate_gated_delta_net_options(0, "webgpu")


def _packed_gated_delta_net_model(
    capacity=3,
    layer_types=("linear_attention", "full_attention"),
    io_dtype=base_module.ir.DataType.FLOAT16,
):
    model = Qwen35TextModel.__new__(Qwen35TextModel)
    model.use_paged_attention = True
    model.ep = "cuda"
    model.context_length_attrs = {"state_window": 0, "state_update_capacity": capacity}
    model.io_dtype = io_dtype
    model.layer_types = list(layer_types)
    model.linear_conv_dim = 48
    model.linear_key_dim = 8
    model.linear_value_dim = 24
    model.linear_conv_kernel_dim = 4
    model.linear_num_key_heads = 2
    model.linear_num_value_heads = 3
    model.linear_key_head_dim = 4
    model.linear_value_head_dim = 8
    model.input_names = {}
    model.input_types = {"past.conv": model.io_dtype, "past.recurrent": model.io_dtype}
    model.input_shapes = {"past.conv": [4, "old"], "past.recurrent": [4, "old"]}
    model.output_names = {}
    model.output_types = {"present.conv": model.io_dtype, "present.recurrent": model.io_dtype}
    model.output_shapes = {"present.conv": [4, "old"], "present.recurrent": [4, "old"]}
    return model


def _amdgpu_gated_delta_net_model(capacity):
    model = _packed_gated_delta_net_model(capacity=capacity)
    model.ep = "amdgpu"
    model.linear_key_head_dim = model.linear_value_head_dim = 128
    model.linear_num_value_heads = 4
    model.linear_conv_dim = 1024
    return model


def test_amdgpu_paged_io_keeps_recurrent_state_float32():
    model = _amdgpu_gated_delta_net_model(capacity=0)

    model.configure_gated_delta_net_io()

    assert model.input_shapes["past.conv"] == ["batch_size", 1024, 3]
    assert model.input_shapes["past.recurrent"] == ["batch_size", 4, 128, 128]
    assert model.input_types["past.recurrent"] == base_module.ir.DataType.FLOAT
    assert model.output_types["present.recurrent"] == base_module.ir.DataType.FLOAT
    assert "state_update.capture_count" not in model.input_names


def test_amdgpu_compact_state_capture_keeps_recurrent_state_float32():
    model = _amdgpu_gated_delta_net_model(capacity=3)

    model.configure_gated_delta_net_io()
    assert model.input_types["past.recurrent"] == base_module.ir.DataType.FLOAT
    assert model.output_types["present.recurrent"] == base_module.ir.DataType.FLOAT
    assert "state_update.capture_count" in model.input_names
    assert "state_update.active" in model.input_names


def test_amdgpu_compact_state_capture_rejects_excess_capacity():
    model = _amdgpu_gated_delta_net_model(capacity=8)
    with pytest.raises(ValueError, match="must not exceed 7"):
        model.configure_gated_delta_net_io()


def test_amdgpu_paged_state_window_normalizes_compact_capacity():
    model = _amdgpu_gated_delta_net_model(capacity=0)
    model.context_length_attrs["state_window"] = 8

    model.configure_gated_delta_net_io()

    assert model.context_length_attrs["state_update_capacity"] == 7
    assert "state_update.capture_count" in model.input_names
    assert model.output_shapes["state_update.conv_value"] == ["batch_size", 7, 1024]


@pytest.mark.parametrize("attribute, value", [("linear_key_head_dim", 64), ("linear_value_head_dim", 64),
                                             ("linear_num_value_heads", 3)])
def test_amdgpu_packed_state_rejects_unsupported_geometry(attribute, value):
    model = _amdgpu_gated_delta_net_model(capacity=0)
    setattr(model, attribute, value)

    with pytest.raises(ValueError, match="head widths of 128 and evenly grouped heads"):
        model.configure_gated_delta_net_io()


def test_amdgpu_dense_state_rejects_compact_capture():
    model = _amdgpu_gated_delta_net_model(capacity=3)
    model.use_paged_attention = False

    with pytest.raises(ValueError, match="requires paged attention"):
        model.configure_gated_delta_net_io()


def test_qwen38_packed_bfloat16_io_keeps_recurrent_state_float32():
    model = _packed_gated_delta_net_model(io_dtype=base_module.ir.DataType.BFLOAT16)

    model.configure_gated_delta_net_io()

    assert model.input_types["past.conv"] == base_module.ir.DataType.BFLOAT16
    assert model.output_types["present.conv"] == base_module.ir.DataType.BFLOAT16
    assert model.input_types["past.recurrent"] == base_module.ir.DataType.FLOAT
    assert model.output_types["present.recurrent"] == base_module.ir.DataType.FLOAT


def test_qwen38_packed_io_uses_unwindowed_v_major_state_and_compact_updates():
    model = _packed_gated_delta_net_model()

    model.configure_gated_delta_net_io()

    assert model.input_shapes["past.conv"] == ["batch_size", 48, 3]
    assert model.output_shapes["present.conv"] == ["batch_size", 48, 3]
    assert model.input_types["past.recurrent"] == base_module.ir.DataType.FLOAT
    assert model.input_shapes["past.recurrent"] == ["batch_size", 3, 8, 4]
    assert model.output_shapes["state_update.conv_value"] == ["batch_size", 3, 48]
    assert model.output_shapes["state_update.recurrent_capsule"] == [
        "batch_size",
        3 * (3 + 2 * 4 + 3 * 8),
    ]
    assert model.output_names["state_update.recurrent_capsule"] == {0: "state_update.0.recurrent_capsule"}


def test_qwen38_capacity_is_cleared_without_linear_attention_layers():
    model = _packed_gated_delta_net_model(layer_types=("full_attention",))

    model.configure_gated_delta_net_io()

    assert model.context_length_attrs["state_update_capacity"] == 0
    assert "state_update.capture_count" not in model.input_names


def test_qwen38_packed_layer_reuses_declared_state_update_bindings(monkeypatch):
    model = _packed_gated_delta_net_model()
    model.configure_gated_delta_net_io()
    model.input_names["cumulative_sequence_lengths"] = "cumulative_sequence_lengths"
    model.input_names["past.recurrent"] = {0: "past"}
    model.output_names["present.recurrent"] = {0: "present"}
    model.make_split = lambda *args, **kwargs: None
    model.make_reshape = lambda *args, **kwargs: None
    model.make_initializer = lambda *args, **kwargs: None
    calls = []
    monkeypatch.setattr(Model, "make_varlen_gated_delta_net", lambda self, name, **kwargs: calls.append(kwargs))

    model.make_gated_delta_net_layer(0, SimpleNamespace(A_log="a_log", dt_bias="dt_bias"), "conv", "b", "a")

    gdn = calls[0]
    assert gdn["q_path"] == "conv"
    assert gdn["k_path"] == ""
    assert gdn["v_path"] == ""
    assert gdn["state_update_capture_count"] == model.input_names["state_update.capture_count"]
    assert gdn["state_update_active"] == model.input_names["state_update.active"]
    assert gdn["state_update_capsule"] == model.output_names["state_update.recurrent_capsule"][0]
    assert gdn["state_update_capsule_shape"] == model.output_shapes["state_update.recurrent_capsule"]
    assert gdn["present_recurrent_shape"] == model.output_shapes["present.recurrent"]
    assert model.make_conv_state_update_kwargs(0) == {
        "state_update_capacity": 3,
        "state_update_capture_count": model.input_names["state_update.capture_count"],
        "state_update_value": model.output_names["state_update.conv_value"][0],
        "state_update_value_shape": model.output_shapes["state_update.conv_value"],
    }


def test_qwen35_deferred_state_update_declares_pending_inputs():
    model = _packed_gated_delta_net_model()
    model.context_length_attrs["deferred_state_update"] = True

    model.configure_gated_delta_net_io()

    assert model.input_names["state_update.pending_count"] == "state_update_pending_count"
    assert model.input_shapes["state_update.pending_count"] == ["batch_size"]
    assert model.input_names["past_state_update.conv_value"] == {0: "past_state_update.0.conv_value"}
    assert model.input_shapes["past_state_update.conv_value"] == model.output_shapes["state_update.conv_value"]
    assert model.input_names["past_state_update.recurrent_capsule"] == {0: "past_state_update.0.recurrent_capsule"}
    assert model.input_types["past_state_update.recurrent_capsule"] == base_module.ir.DataType.FLOAT
    assert model.make_conv_state_update_kwargs(0)["pending_state_update"] == "past_state_update.0.conv_value"
    assert (
        model.make_recurrent_state_update_kwargs(0)["pending_state_update"] == "past_state_update.0.recurrent_capsule"
    )
    assert model.make_recurrent_state_update_kwargs(0)["state_update_pending_count"] == "state_update_pending_count"


def test_qwen35_deferred_state_update_requires_cuda():
    model = _packed_gated_delta_net_model()
    model.ep = "webgpu"
    model.context_length_attrs["deferred_state_update"] = True

    with pytest.raises(ValueError, match="deferred_state_update requires the CUDA EP"):
        model.configure_gated_delta_net_io()


def test_qwen38_dense_gated_delta_net_exports_raw_a_log(monkeypatch):
    model = Qwen35TextModel.__new__(Qwen35TextModel)
    model.ep = "cuda"
    model.context_length_attrs = {"state_update_capacity": 0}
    model.use_paged_attention = False
    model.io_dtype = base_module.ir.DataType.FLOAT16
    model.linear_key_dim = 8
    model.linear_value_dim = 24
    model.linear_num_key_heads = 2
    model.linear_num_value_heads = 3
    model.linear_key_head_dim = 4
    model.linear_value_head_dim = 8
    model.input_names = {"past.recurrent": {1: "past"}}
    model.output_names = {"present.recurrent": {1: "present"}}
    model.output_shapes = {"present.recurrent": ["batch_size", 3, 8, 4]}
    model.make_split = lambda *args, **kwargs: None
    model.make_reshape = lambda *args, **kwargs: None
    initializers = []
    model.make_initializer = lambda *args, **kwargs: initializers.append((args, kwargs))
    calls = []
    monkeypatch.setattr(Model, "make_gated_delta_net", lambda self, name, **kwargs: calls.append((name, kwargs)))

    a_log = torch.tensor([0.25, -0.5, 0.0])
    output = model.make_gated_delta_net_layer(
        1,
        SimpleNamespace(A_log=a_log, dt_bias="dt_bias_value"),
        "conv_output",
        "b",
        "a",
    )

    gdn = calls[0][1]
    assert gdn["q_path"] == "conv_output"
    assert gdn["k_path"] == ""
    assert gdn["v_path"] == ""
    assert gdn["a_log"] == "model.layers.1.linear_attn.A_log"
    assert gdn["state_shape"] == ["batch_size", 3, 8, 4]
    assert gdn["gate_shape"] == ["batch_size", "sequence_length", 3]
    assert "state_update_capacity" not in gdn
    exported_a_log = next(args[0] for args, _ in initializers if args[1] == gdn["a_log"])
    torch.testing.assert_close(exported_a_log, a_log)
    assert output.endswith("/gdn_out/Reshape/output_0")
