from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

BUILDERS_DIR = Path(__file__).parents[3] / "src" / "python" / "py" / "models" / "builders"
sys.path.insert(0, str(BUILDERS_DIR.parent))


def _load_builder_module(module_name):
    if f"models.builders.{module_name}" in sys.modules:
        return sys.modules[f"models.builders.{module_name}"]
    spec = importlib.util.spec_from_file_location(f"models.builders.{module_name}", BUILDERS_DIR / f"{module_name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[f"models.builders.{module_name}"] = module
    spec.loader.exec_module(module)
    return module


sys.modules.setdefault("models", types.ModuleType("models"))
builders_package = sys.modules.setdefault("models.builders", types.ModuleType("models.builders"))
builders_package.__path__ = [str(BUILDERS_DIR)]

base_module = _load_builder_module("base")
Model = base_module.Model


class _FakeGQAModel:
    input_names: dict[str, str]
    is_gqa_supported = Model.is_gqa_supported
    is_packed_attn_supported = Model.is_packed_attn_supported
    is_packed_matmul_supported = Model.is_packed_matmul_supported
    is_fused_rope_supported = Model.is_fused_rope_supported
    make_attention_init = Model.make_attention_init
    is_fused_qk_norm_gqa_supported = Model.is_fused_qk_norm_gqa_supported
    uses_windowed_kv_cache = Model.uses_windowed_kv_cache
    make_group_query_attention = Model.make_group_query_attention
    make_paged_attention = Model.make_paged_attention
    get_qk_norm_weight_names = Model.get_qk_norm_weight_names
    get_kv_cache_scale_names = Model.get_kv_cache_scale_names
    extend_with_optional_inputs = Model.extend_with_optional_inputs
    append_tree_parent_ids_input = Model.append_tree_parent_ids_input
    get_qk_norm_weight_inputs = Model.get_qk_norm_weight_inputs
    get_kv_cache_scale_inputs = Model.get_kv_cache_scale_inputs
    get_attention_op_attributes = Model.get_attention_op_attributes

    def __init__(self, ep="cpu"):
        self.ep = ep
        self.extra_options = {}
        self.context_length_attrs = {"window_kv_cache": True}
        self.use_paged_attention = False
        self.kv_cache_attrs = {"quant_scheme": "none", "quant_mode": "PER_TENSOR", "bit_width": 0}
        self.num_attn_heads = 8
        self.num_kv_heads = 2
        self.head_size = 16
        self.input_names = {}
        self.matmul_attrs = {"use_lora": False}
        self.window_size = -1
        self.attention_attrs = {
            "op_type": "GroupQueryAttention",
            "scale": 0.125,
            "softcap": 0.0,
            "rope": True,
            "use_rope_in_attn": True,
            "use_packed_matmul": False,
            "qk_norm_epsilon": 1e-6,
        }
        self.rope_attrs = {"interleaved": 0}
        self.io_dtype = None
        self.nodes = []

    def make_node(self, op_type, inputs, outputs, name, domain, **attributes):
        self.nodes.append({"inputs": inputs, "attributes": attributes})

    def make_value(self, *args, **kwargs):
        pass


def _initialize_cpu_gqa(head_size):
    model = _FakeGQAModel("cpu")
    model.io_dtype = base_module.ir.DataType.FLOAT
    model.head_size = head_size
    model.attention_attrs["use_rope_in_attn"] = False
    model.input_names = {"position_ids": "position_ids"}
    model.make_attention_init(config=None)
    return model


@pytest.mark.parametrize(
    ("head_size", "expected_fused_rope"),
    [(8, False), (16, True), (24, False), (32, True), (72, False)],
)
def test_cpu_gqa_uses_fused_rope_only_for_head_sizes_multiple_of_16(head_size, expected_fused_rope):
    model = _initialize_cpu_gqa(head_size)

    assert model.attention_attrs["use_rope_in_attn"] is expected_fused_rope
    assert ("position_ids" not in model.input_names) is expected_fused_rope


@pytest.mark.parametrize("head_size", [4, 12, 20])
def test_cpu_uses_multi_head_attention_fallback_when_gqa_head_size_is_not_multiple_of_8(head_size):
    model = _initialize_cpu_gqa(head_size)

    assert model.attention_attrs["op_type"] == "MultiHeadAttention"
    assert model.attention_attrs["use_packed_matmul"] is False
    assert model.attention_attrs["use_rope_in_attn"] is False
    assert "position_ids" in model.input_names


@pytest.mark.parametrize(("ep", "expected_fused_rope"), [("dml", False), ("cuda", True), ("webgpu", True)])
def test_non_cpu_fused_rope_support_is_unchanged(ep, expected_fused_rope):
    model = _FakeGQAModel(ep)
    model.head_size = 24

    assert model.is_fused_rope_supported() is expected_fused_rope


def test_cpu_does_not_enable_fused_qk_norm_gqa_by_default():
    assert not _FakeGQAModel("cpu").is_fused_qk_norm_gqa_supported()
    assert _FakeGQAModel("cuda").is_fused_qk_norm_gqa_supported()


@pytest.mark.parametrize("provider", ["cpu", "cuda", "webgpu", "dml", "trt-rtx"])
@pytest.mark.parametrize("op_type", ["GroupQueryAttention", "PagedAttention"])
@pytest.mark.parametrize("rope,use_rope_in_attn", [(False, False), (True, False), (True, True)])
def test_qk_norm_fusion_is_automatic_only_for_supported_attention(provider, op_type, rope, use_rope_in_attn):
    model = _FakeGQAModel(provider)
    model.attention_attrs.update(op_type=op_type, rope=rope, use_rope_in_attn=use_rope_in_attn)
    expected = provider in {"cuda", "webgpu"} and op_type == "GroupQueryAttention" and (not rope or use_rope_in_attn)
    assert model.is_fused_qk_norm_gqa_supported() is expected


def test_plain_gqa_omits_qk_norm_epsilon_attribute():
    model = _FakeGQAModel()

    model.make_group_query_attention("/gqa", q_path="q", k_path="k", v_path="v")

    assert "qk_norm_epsilon" not in model.nodes[-1]["attributes"]


def test_fused_qk_norm_gqa_emits_qk_norm_epsilon_attribute():
    model = _FakeGQAModel("cuda")

    model.make_group_query_attention(
        "/gqa",
        q_path="q",
        k_path="k",
        v_path="v",
        q_norm_weight="q_norm_weight",
        k_norm_weight="k_norm_weight",
    )

    assert model.nodes[-1]["attributes"]["qk_norm_epsilon"] == 1e-6


def test_paged_attention_preserves_sliding_window_size():
    model = _FakeGQAModel("cuda")
    model.window_size = 4096

    model.make_paged_attention(
        "/paged",
        q_path="q",
        k_path="k",
        v_path="v",
        cumulative_sequence_lengths="cumulative_sequence_lengths",
        past_sequence_lengths="past_sequence_lengths",
        block_table="block_table",
    )

    assert model.nodes[-1]["attributes"]["local_window_size"] == 4096


def test_quantized_gqa_emits_scale_inputs_and_attributes():
    model = _FakeGQAModel("cuda")
    model.kv_cache_attrs = {"quant_scheme": "int4_per_channel", "quant_mode": "PER_CHANNEL", "bit_width": 4}

    model.make_group_query_attention("/gqa", layer_id=3, q_path="q", k_path="k", v_path="v")

    node = model.nodes[-1]
    assert node["inputs"][12:14] == [
        "model.layers.3.attn.k_scale",
        "model.layers.3.attn.v_scale",
    ]
    assert node["attributes"]["k_quant_type"] == "PER_CHANNEL"
    assert node["attributes"]["v_quant_type"] == "PER_CHANNEL"
    assert node["attributes"]["kv_cache_bit_width"] == 4


def test_quantized_paged_attention_emits_scale_inputs_and_attributes():
    model = _FakeGQAModel("cuda")
    model.kv_cache_attrs = {"quant_scheme": "int8_per_channel", "quant_mode": "PER_CHANNEL", "bit_width": 8}

    model.make_paged_attention(
        "/paged",
        layer_id=3,
        q_path="q",
        k_path="k",
        v_path="v",
        cumulative_sequence_lengths="cumulative_sequence_lengths",
        past_sequence_lengths="past_sequence_lengths",
        block_table="block_table",
    )

    node = model.nodes[-1]
    assert node["inputs"][14:16] == [
        "model.layers.3.attn.k_scale",
        "model.layers.3.attn.v_scale",
    ]
    assert node["attributes"]["k_quant_type"] == "PER_CHANNEL"
    assert node["attributes"]["v_quant_type"] == "PER_CHANNEL"
    # PagedAttention derives the cache element type from the tensor, so it has no bit-width attribute.
    assert "kv_cache_bit_width" not in node["attributes"]


@pytest.mark.parametrize("quant_mode", ["PER_CHANNEL", "PER_TOKEN"])
def test_paged_attention_binds_tree_parent_ids_at_input_23(quant_mode):
    model = _FakeGQAModel("cuda")
    model.kv_cache_attrs = {"quant_scheme": "int8", "quant_mode": quant_mode, "bit_width": 8}
    model.input_names = {
        "tree_parent_ids": "tree_parent_ids",
        "past_key_values.key_scale": {3: "past_key_values.3.key_scale"},
        "past_key_values.value_scale": {3: "past_key_values.3.value_scale"},
    }
    model.output_names = {
        "present.key_scale": {3: "present.3.key_scale"},
        "present.value_scale": {3: "present.3.value_scale"},
    }

    model.make_paged_attention(
        "/paged",
        layer_id=3,
        q_path="q",
        k_path="k",
        v_path="v",
        cumulative_sequence_lengths="cumulative_sequence_lengths",
        past_sequence_lengths="past_sequence_lengths",
        block_table="block_table",
    )

    inputs = model.nodes[-1]["inputs"]
    assert len(inputs) == 24
    assert inputs[23] == "tree_parent_ids"
    assert inputs.count("tree_parent_ids") == 1


def test_quantized_paged_attention_requires_layer_id():
    model = _FakeGQAModel("cuda")
    model.kv_cache_attrs = {"quant_scheme": "int8_per_tensor", "quant_mode": "PER_TENSOR", "bit_width": 8}

    with pytest.raises(ValueError, match="layer_id is required"):
        model.make_paged_attention(
            "/paged",
            q_path="q",
            k_path="k",
            v_path="v",
            cumulative_sequence_lengths="cumulative_sequence_lengths",
            past_sequence_lengths="past_sequence_lengths",
            block_table="block_table",
        )


@pytest.mark.parametrize("provided", ["q_norm_weight", "k_norm_weight"])
def test_paged_attention_rejects_unpaired_qk_norm_weights(provided):
    model = _FakeGQAModel("cuda")

    with pytest.raises(ValueError, match="must be provided together"):
        model.make_paged_attention(
            "/paged",
            q_path="q",
            k_path="k",
            v_path="v",
            cumulative_sequence_lengths="cumulative_sequence_lengths",
            past_sequence_lengths="past_sequence_lengths",
            block_table="block_table",
            **{provided: "norm"},
        )


def test_get_qk_norm_weight_names_follows_convention():
    # The fused GQA path derives the Q/K norm weight names by convention (like `sinks`)
    # instead of storing them in attention_attrs; the initializer creation and the GQA
    # input must agree on these names.
    model = _FakeGQAModel("cuda")

    assert model.get_qk_norm_weight_names(3) == (
        "model.layers.3.attn.q_norm.layernorm.weight",
        "model.layers.3.attn.k_norm.layernorm.weight",
    )
