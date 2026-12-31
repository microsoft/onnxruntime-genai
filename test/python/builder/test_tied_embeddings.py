from __future__ import annotations

import functools
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import onnx
import onnx_ir as ir
import onnxruntime as ort
import pytest
import torch
from onnx import TensorProto, helper, numpy_helper

BUILDERS_DIR = Path(__file__).parents[3] / "src" / "python" / "py" / "models" / "builders"
sys.path.insert(0, str(BUILDERS_DIR.parent))

from quantization import QuantConfig, desugar_algo_config  # noqa: E402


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


def _make_model_for_tied_embeddings(
    *,
    shared_embeddings=None,
    tie_word_embeddings=None,
    onnx_dtype=ir.DataType.FLOAT16,
    op_types=("MatMul", "Gather"),
    nodes_to_exclude=(),
    exclude_embeds=False,
    exclude_lm_head=False,
    prune_lm_head=False,
    algo_config="default",
):
    model = Model.__new__(Model)
    model.extra_options = {"algo_config": algo_config}

    # Emulate builder.py behavior: default shared_embeddings based on tie_word_embeddings
    # if not explicitly provided
    if shared_embeddings is not None:
        model.extra_options["shared_embeddings"] = shared_embeddings
    elif tie_word_embeddings is not None:
        # This mirrors builder.py's logic: default shared_embeddings to tie_word_embeddings value
        model.extra_options["shared_embeddings"] = tie_word_embeddings

    model.onnx_dtype = onnx_dtype
    model.quant_attrs = {
        "op_types_to_quantize": op_types,
        "nodes_to_exclude": list(nodes_to_exclude),
    }
    model.exclude_embeds = exclude_embeds
    model.exclude_lm_head = exclude_lm_head
    model.prune_lm_head = prune_lm_head

    config = types.SimpleNamespace(tie_word_embeddings=tie_word_embeddings)
    model.make_tied_embeddings_init(config)
    return model


def test_shared_embeddings_option_overrides_config_tie_word_embeddings():
    model = _make_model_for_tied_embeddings(
        shared_embeddings=False,
        tie_word_embeddings=True,
        onnx_dtype=ir.DataType.INT4,
    )

    assert model.tied_quantized_embeddings is False
    assert model.tied_unquantized_embeddings is False


def test_tie_word_embeddings_defaults_to_false_when_unset_or_none():
    model_unset = _make_model_for_tied_embeddings()
    model_none = _make_model_for_tied_embeddings(tie_word_embeddings=None)

    assert model_unset.tied_quantized_embeddings is False
    assert model_unset.tied_unquantized_embeddings is False
    assert model_none.tied_quantized_embeddings is False
    assert model_none.tied_unquantized_embeddings is False


def test_tie_word_embeddings_true_enables_sharing_when_option_is_unset():
    # Base builder logic defaults shared_embeddings from config.tie_word_embeddings
    # when the explicit extra option is not provided.
    model = _make_model_for_tied_embeddings(
        tie_word_embeddings=True,
        onnx_dtype=ir.DataType.INT4,
        op_types=("MatMul", "Gather"),
    )

    assert model.tied_quantized_embeddings is True
    assert model.tied_unquantized_embeddings is False


@pytest.mark.parametrize(
    "exclude_embeds, exclude_lm_head",
    [
        (True, False),
        (False, True),
    ],
)
def test_shared_embeddings_are_disabled_when_embeddings_or_lm_head_are_excluded(
    exclude_embeds,
    exclude_lm_head,
):
    model = _make_model_for_tied_embeddings(
        shared_embeddings=True,
        tie_word_embeddings=True,
        onnx_dtype=ir.DataType.INT4,
        exclude_embeds=exclude_embeds,
        exclude_lm_head=exclude_lm_head,
    )

    assert model.tied_quantized_embeddings is False
    assert model.tied_unquantized_embeddings is False


@pytest.mark.parametrize(
    "onnx_dtype, op_types, nodes_to_exclude, exclude_embeds, exclude_lm_head, prune_lm_head, algo_config, expected_tied_quantized, expected_tied_unquantized",
    [
        (ir.DataType.INT4, ("MatMul", "Gather"), (), False, False, False, "default", True, False),
        (ir.DataType.INT4, ("MatMul", "Gather"), (), False, False, False, "rtn", True, False),
        (ir.DataType.UINT4, ("MatMul", "Gather"), (), False, False, False, "default", True, False),
        (ir.DataType.UINT4, ("MatMul", "Gather"), (), False, False, False, "k_quant", True, False),
        (ir.DataType.FLOAT16, ("MatMul", "Gather"), (), False, False, False, "default", False, True),
        (ir.DataType.INT4, ("MatMul",), (), False, False, False, "rtn", False, False),
        (ir.DataType.INT4, ("Gather",), (), False, False, False, "rtn", False, False),
        (
            ir.DataType.INT4,
            ("MatMul", "Gather"),
            ("/model/embed_tokens/Gather",),
            False,
            False,
            False,
            "rtn",
            False,
            False,
        ),
        (ir.DataType.INT4, ("MatMul", "Gather"), ("/lm_head/MatMul",), False, False, False, "rtn", False, False),
        (ir.DataType.INT4, ("MatMul", "Gather"), (), True, False, False, "rtn", False, False),
        (ir.DataType.INT4, ("MatMul", "Gather"), (), False, True, False, "rtn", False, False),
        (ir.DataType.INT4, ("MatMul", "Gather"), (), False, False, True, "rtn", True, False),
    ],
)
def test_tied_embedding_path_selection_matches_current_base_logic(
    onnx_dtype,
    op_types,
    nodes_to_exclude,
    exclude_embeds,
    exclude_lm_head,
    prune_lm_head,
    algo_config,
    expected_tied_quantized,
    expected_tied_unquantized,
):
    model = _make_model_for_tied_embeddings(
        shared_embeddings=True,
        tie_word_embeddings=False,
        onnx_dtype=onnx_dtype,
        op_types=op_types,
        nodes_to_exclude=nodes_to_exclude,
        exclude_embeds=exclude_embeds,
        exclude_lm_head=exclude_lm_head,
        prune_lm_head=prune_lm_head,
        algo_config=algo_config,
    )

    assert model.tied_quantized_embeddings is expected_tied_quantized
    assert model.tied_unquantized_embeddings is expected_tied_unquantized


@pytest.mark.parametrize(
    "onnx_dtype, op_types, nodes_to_exclude",
    [
        (ir.DataType.INT4, ("MatMul",), ("/lm_head/MatMul",)),
        (ir.DataType.UINT4, ("MatMul",), ("/lm_head/MatMul",)),
        (ir.DataType.INT4, ("MatMul", "Gather"), ("/lm_head/MatMul", "/model/embed_tokens/Gather")),
        (ir.DataType.UINT4, ("MatMul", "Gather"), ("/lm_head/MatMul", "/model/embed_tokens/Gather")),
    ],
)
def test_tied_unquantized_embeddings_can_be_true_in_int4_mode_when_both_quant_paths_are_disabled(
    onnx_dtype,
    op_types,
    nodes_to_exclude,
):
    model = _make_model_for_tied_embeddings(
        shared_embeddings=True,
        tie_word_embeddings=False,
        onnx_dtype=onnx_dtype,
        op_types=op_types,
        nodes_to_exclude=nodes_to_exclude,
        algo_config="rtn",
    )

    assert model.tied_quantized_embeddings is False
    assert model.tied_unquantized_embeddings is True


@pytest.mark.parametrize(
    "quantized_embeds, quantized_lm_head, algo_config, expected_tied_quantized, expected_tied_unquantized",
    [
        (True, True, "default", True, False),
        (True, True, "rtn", True, False),
        (True, True, "rtn_last", True, False),
        (True, True, "k_quant", True, False),
        (True, True, "k_quant_last", True, False),
        (True, True, "k_quant_mixed", True, False),
        (True, True, "k_quant_linear", True, False),
        (True, False, "rtn", False, False),
        (False, True, "rtn", False, False),
        (False, False, "rtn", False, True),
    ],
)
def test_shared_embeddings_prefers_quantized_path_only_when_both_layers_are_quantized(
    quantized_embeds,
    quantized_lm_head,
    algo_config,
    expected_tied_quantized,
    expected_tied_unquantized,
):
    op_types = tuple(op for enabled, op in ((quantized_embeds, "Gather"), (quantized_lm_head, "MatMul")) if enabled)
    model = _make_model_for_tied_embeddings(
        shared_embeddings=True,
        tie_word_embeddings=False,
        onnx_dtype=ir.DataType.INT4,
        op_types=op_types,
        algo_config=algo_config,
    )

    assert model.tied_quantized_embeddings is expected_tied_quantized
    assert model.tied_unquantized_embeddings is expected_tied_unquantized


# fmt: off
_TIED_QUANTIZED_EMBEDDING_WEIGHT_NAME_CASES = [
    ("default", 32, True, 4, "lm_head.MatMul.weight_Q4", "lm_head.MatMul.weight_scales", ""),
    ("default", 32, False, 4, "lm_head.MatMul.weight_Q4", "lm_head.MatMul.weight_scales", "lm_head.MatMul.weight_zero_points"),
    ("rtn", 32, True, 4, "lm_head.MatMul.weight_Q4G32", "lm_head.MatMul.weight_scale", ""),
    ("rtn", 32, False, 4, "lm_head.MatMul.weight_Q4G32", "lm_head.MatMul.weight_scale", "lm_head.MatMul.weight_zp"),
    ("rtn_last", 32, True, 8, "lm_head.MatMul.weight_Q8G32", "lm_head.MatMul.weight_scale", ""),
    ("rtn_last", 32, False, 8, "lm_head.MatMul.weight_Q8G32", "lm_head.MatMul.weight_scale", "lm_head.MatMul.weight_zp"),
    ("k_quant", 32, True, 4, "lm_head.MatMul.weight_Q4G32", "lm_head.MatMul.weight_scale", "lm_head.MatMul.weight_zp"),
    ("k_quant", 32, False, 4, "lm_head.MatMul.weight_Q4G32", "lm_head.MatMul.weight_scale", "lm_head.MatMul.weight_zp"),
    ("k_quant_last", 32, True, 8, "lm_head.MatMul.weight_Q8G32", "lm_head.MatMul.weight_scale", "lm_head.MatMul.weight_zp"),
    ("k_quant_last", 32, False, 8, "lm_head.MatMul.weight_Q8G32", "lm_head.MatMul.weight_scale", "lm_head.MatMul.weight_zp"),
    ("k_quant_mixed", 32, True, 8, "lm_head.MatMul.weight_Q8G32", "lm_head.MatMul.weight_scale", "lm_head.MatMul.weight_zp"),
    ("k_quant_mixed", 32, False, 8, "lm_head.MatMul.weight_Q8G32", "lm_head.MatMul.weight_scale", "lm_head.MatMul.weight_zp"),
    ("k_quant_linear", 32, True, 8, "lm_head.MatMul.weight_Q8G32", "lm_head.MatMul.weight_scale", "lm_head.MatMul.weight_zp"),
    ("k_quant_linear", 32, False, 8, "lm_head.MatMul.weight_Q8G32", "lm_head.MatMul.weight_scale", "lm_head.MatMul.weight_zp"),
]
# fmt: on


@pytest.mark.parametrize(
    "algo_config, matmul_block_size, is_symmetric, expected_bits, expected_weight, expected_scale, expected_zp",
    _TIED_QUANTIZED_EMBEDDING_WEIGHT_NAME_CASES,
)
def test_tied_quantized_embedding_weight_names_cover_all_supported_algorithms(
    algo_config,
    matmul_block_size,
    is_symmetric,
    expected_bits,
    expected_weight,
    expected_scale,
    expected_zp,
):
    model = Model.__new__(Model)
    model.extra_options = {"algo_config": algo_config}
    model.quantization_algo, model.matmul_mixed_precision = desugar_algo_config(model.extra_options)
    model.quant_attrs = {"is_symmetric": is_symmetric, "matmul_block_size": matmul_block_size}

    bits, block_size, weight_name, scale_name, zp_name = model.make_tied_quantized_embedding_input_names(None)

    assert bits == expected_bits
    assert block_size == matmul_block_size
    assert weight_name == expected_weight
    assert scale_name == expected_scale
    assert zp_name == expected_zp


def test_tied_quantized_embedding_weight_names_raise_for_unknown_algorithm():
    model = Model.__new__(Model)
    model.quantization_algo = "unexpected"
    model.matmul_mixed_precision = {}
    model.quant_attrs = {"is_symmetric": True, "matmul_block_size": 32}

    with pytest.raises(AssertionError, match="Unknown quantization algo config name detected"):
        model.make_tied_quantized_embedding_input_names(None)


def test_prequantized_lm_head_returns_matmul_nbits_names_with_zeros():
    """Pre-quantized lm_head (e.g. quant_auto) returns MatMulNBits initializer names and its group size."""
    lm_head = types.SimpleNamespace(qweight=object(), qzeros=object(), bits=4, group_size=64)
    model = Model.__new__(Model)

    bits, block_size, weight_name, scale_name, zp_name = model.make_tied_quantized_embedding_input_names(lm_head)

    assert bits == 4
    assert block_size == 64
    assert weight_name == "lm_head.MatMulNBits.qweight"
    assert scale_name == "lm_head.MatMulNBits.scales"
    assert zp_name == "lm_head.MatMulNBits.qzeros"


def test_prequantized_lm_head_returns_matmul_nbits_names_without_zeros():
    """Pre-quantized lm_head without zero-points returns empty zp name."""
    lm_head = types.SimpleNamespace(qweight=object(), qzeros=None, bits=4, group_size=64)
    model = Model.__new__(Model)

    bits, block_size, weight_name, scale_name, zp_name = model.make_tied_quantized_embedding_input_names(lm_head)

    assert bits == 4
    assert block_size == 64
    assert weight_name == "lm_head.MatMulNBits.qweight"
    assert scale_name == "lm_head.MatMulNBits.scales"
    assert zp_name == ""


def test_tied_quantized_embedding_names_come_from_the_given_lm_head():
    # The MTP graph passes its own LM head, which need not be the one in self.weights.
    model = Model.__new__(Model)
    model.extra_options = {"algo_config": "rtn"}
    model.quantization_algo, model.matmul_mixed_precision = desugar_algo_config(model.extra_options)
    model.quant_attrs = {"is_symmetric": True, "matmul_block_size": 32}
    prequantized_head = types.SimpleNamespace(qweight=object(), qzeros=None, bits=4, group_size=64)
    model.weights = types.SimpleNamespace(lm_head=prequantized_head)

    names = model.make_tied_quantized_embedding_input_names(types.SimpleNamespace(weight=object()))

    assert names == (4, 32, "lm_head.MatMul.weight_Q4G32", "lm_head.MatMul.weight_scale", "")


def _make_minimal_model_for_quantized_tied_embedding(*, algo_config, is_symmetric=True, quant_type=None):
    model = Model.__new__(Model)
    model.use_paged_attention = False
    model.use_cpu_embedding_gather = True
    model.extra_options = {"algo_config": algo_config}
    model.quantization_algo, model.matmul_mixed_precision = desugar_algo_config(model.extra_options)
    model.hidden_size = 64
    model.vocab_size = 32000
    model.io_dtype = ir.DataType.FLOAT16
    model.quant_attrs = {"is_symmetric": is_symmetric, "matmul_block_size": 32}
    model.quant_type = quant_type
    model.input_names = {"input_ids": "input_ids"}
    model.embed_attrs = {"scale": 1}
    model.layernorm_attrs = {
        "cast": {"use_fp32": False},
        "root_input": "",
        "skip_input": "",
    }
    model.tied_quantized_embeddings = True
    model.tied_unquantized_embeddings = False

    model._reshape_calls = []
    model._node_calls = []

    def _make_reshape(name, inputs, dtype, shape):
        model._reshape_calls.append((name, inputs, dtype, shape))

    def _make_node(op_type, inputs, outputs, name, **kwargs):
        model._node_calls.append((op_type, inputs, outputs, name, kwargs))

    def _make_value(_name, _dtype, shape=None):
        return shape

    model.make_reshape = _make_reshape
    model.make_node = _make_node
    model.make_value = _make_value

    return model


@pytest.mark.parametrize(
    "algo_config, is_symmetric, quant_type, expected_weight_name, expected_scale_name, expected_zp_name, expect_zp_input",
    [
        ("default", True, None, "lm_head.MatMul.weight_Q4", "lm_head.MatMul.weight_scales", None, False),
        (
            "default",
            False,
            None,
            "lm_head.MatMul.weight_Q4",
            "lm_head.MatMul.weight_scales",
            "lm_head.MatMul.weight_zero_points",
            True,
        ),
        ("rtn", True, None, "lm_head.MatMul.weight_Q4G32", "lm_head.MatMul.weight_scale", None, False),
        (
            "rtn",
            False,
            None,
            "lm_head.MatMul.weight_Q4G32",
            "lm_head.MatMul.weight_scale",
            "lm_head.MatMul.weight_zp",
            True,
        ),
        (
            "k_quant",
            True,
            None,
            "lm_head.MatMul.weight_Q4G32",
            "lm_head.MatMul.weight_scale",
            "lm_head.MatMul.weight_zp",
            True,
        ),
        (
            "k_quant",
            False,
            None,
            "lm_head.MatMul.weight_Q4G32",
            "lm_head.MatMul.weight_scale",
            "lm_head.MatMul.weight_zp",
            True,
        ),
        (
            "k_quant_linear",
            False,
            None,
            "lm_head.MatMul.weight_Q8G32",
            "lm_head.MatMul.weight_scale",
            "lm_head.MatMul.weight_zp",
            True,
        ),
    ],
)
def test_make_embedding_uses_algo_specific_lm_head_initializer_names_for_tied_quantized_embeddings(
    algo_config,
    is_symmetric,
    quant_type,
    expected_weight_name,
    expected_scale_name,
    expected_zp_name,
    expect_zp_input,
):
    model = _make_minimal_model_for_quantized_tied_embedding(
        algo_config=algo_config,
        is_symmetric=is_symmetric,
        quant_type=quant_type,
    )

    model.make_embedding(embedding=None)

    assert model._reshape_calls[0][1][0] == expected_weight_name

    gather_calls = [call for call in model._node_calls if call[0] == "GatherBlockQuantized"]
    assert len(gather_calls) == 1
    gather_inputs = gather_calls[0][1]
    if expected_scale_name:  # Only check scale name if it's not empty
        assert expected_scale_name in gather_inputs
    if expected_zp_name is not None:
        assert (expected_zp_name in gather_inputs) is expect_zp_input
    else:
        assert "lm_head.MatMul.weight_zp" not in gather_inputs
        assert "lm_head.MatMul.weight_zero_points" not in gather_inputs
    gather_kwargs = gather_calls[0][4]
    if algo_config == "k_quant_linear":
        assert gather_kwargs["bits"] == 8
    assert gather_kwargs["metadata_props"] == {"layer_ann": "cpu_embedding"}


def _make_tied_embedding_model(*, vocab_size, hidden_size, quant_attrs):
    model = Model.__new__(Model)
    model.use_paged_attention = False
    model.hidden_size = hidden_size
    model.vocab_size = vocab_size
    model.io_dtype = ir.DataType.FLOAT
    model.input_names = {"input_ids": "input_ids"}
    model.quant_attrs = quant_attrs
    model.tied_quantized_embeddings = True
    model.tied_unquantized_embeddings = False
    return model


def _make_builder_quantized_tied_embedding_model(
    *, vocab_size, hidden_size, block_size, extra_options, ep="cpu", weights_prepacked=0
):
    # A float LM head that `to_nbits` quantizes, with the tied embedding lookup reading it.
    quant_config = QuantConfig.from_extra_options(
        {**extra_options, "block_size": block_size}, precision="int4", execution_provider=ep
    )
    model = _make_tied_embedding_model(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        quant_attrs={
            "accuracy_level": 0,
            "matmul_block_size": block_size,
            "bits": 4,
            "is_symmetric": quant_config.weights.symmetric,
            "op_types_to_quantize": ("MatMul",),
            "nodes_to_exclude": [],
            "algo_config": None,
            "use_qdq": False,
        },
    )
    model.ep = ep
    model.matmul_attrs = {"weights_prepacked": weights_prepacked}
    model.quant_type = None
    model.quant_config = quant_config
    model.make_quant_init(config=None)
    weight = torch.randn(vocab_size, hidden_size, generator=torch.Generator().manual_seed(0))
    _add_lm_head_and_tied_embeddings(model, types.SimpleNamespace(weight=weight, bias=None), model.make_matmul_float)
    return model


def _add_lm_head_and_tied_embeddings(model, lm_head, make_lm_head):
    model.values = {}
    model.node_names = set()
    graph = ir.Graph(
        inputs=(), outputs=(), nodes=(), opset_imports={"": 21, "com.microsoft": 1}, name="tied_embedding_test"
    )
    model.model = ir.Model(graph, ir_version=10)
    graph.inputs.append(model.make_value("input_ids", ir.DataType.INT64, ["batch_size", "sequence_length"]))
    graph.inputs.append(model.make_value("hidden_states", ir.DataType.FLOAT, model.make_hidden_state_shape()))
    make_lm_head(lm_head, "/lm_head/MatMul", "hidden_states", logits=True)
    embeddings = model.make_embedding_lookup(None, "/model/embed_tokens", lm_head)
    graph.outputs.append(model.make_value(embeddings, ir.DataType.FLOAT, model.make_hidden_state_shape()))
    graph.outputs.append(model.make_value("logits"))


def _assert_embeddings_are_lm_head_rows(onnx_model, tmp_path, *, vocab_size, hidden_size):
    model_path = tmp_path / "tied_embedding.onnx"
    ir.save(onnx_model, model_path)
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_ids = np.linspace(0, vocab_size - 1, hidden_size).astype(np.int64)[None]
    # One-hot hidden states make the LM head return the dequantized weight: logits[k, t] = W[t, k].
    embeddings, logits = session.run(
        None, {"input_ids": input_ids, "hidden_states": np.eye(hidden_size, dtype=np.float32)[None]}
    )

    assert embeddings.shape == (1, hidden_size, hidden_size)
    np.testing.assert_allclose(embeddings[0], logits[0][:, input_ids[0]].T, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    "extra_options",
    [
        {},
        {"is_symmetric": False},
        {"matmul_mixed_precision": "last_matmul:int8"},
        {"matmul_mixed_precision": "last_matmul:int8", "is_symmetric": False},
        {"algo_config": "rtn"},
        {"algo_config": "rtn", "is_symmetric": False},
        {"algo_config": "rtn_last"},
        {"algo_config": "rtn_last", "is_symmetric": False},
        {"algo_config": "k_quant"},
        {"algo_config": "k_quant", "is_symmetric": False},
        {"algo_config": "k_quant_last"},
    ],
    ids=[
        "default",
        "default_asymmetric",
        "default_int8_head",
        "default_int8_head_asymmetric",
        "rtn",
        "rtn_asymmetric",
        "rtn_last",
        "rtn_last_asymmetric",
        "k_quant",
        "k_quant_asymmetric",
        "k_quant_last",
    ],
)
@pytest.mark.parametrize("hidden_size, block_size", [(64, 32), (96, 64)])
def test_tied_quantized_embeddings_read_the_quantized_lm_head_rows(tmp_path, extra_options, hidden_size, block_size):
    # (96, 64) pads each quantized LM head row to whole blocks, which the lookup has to slice off.
    vocab_size = 256
    model = _make_builder_quantized_tied_embedding_model(
        vocab_size=vocab_size, hidden_size=hidden_size, block_size=block_size, extra_options=extra_options
    )

    quantized = model.to_nbits()

    _assert_embeddings_are_lm_head_rows(quantized, tmp_path, vocab_size=vocab_size, hidden_size=hidden_size)
    slices = [node for node in quantized.graph if node.op_type == "Slice"]
    assert len(slices) == (0 if hidden_size % block_size == 0 else 1)


@pytest.mark.parametrize(
    "extra_options", [{}, {"matmul_mixed_precision": "last_matmul:int8"}], ids=["int4_head", "int8_head"]
)
def test_cuda_prepacking_keeps_the_tied_lm_head_weight_raw(tmp_path, extra_options):
    # The tied embedding reads the LM head weight in the raw blockwise layout.
    vocab_size, hidden_size = 256, 64
    model = _make_builder_quantized_tied_embedding_model(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        block_size=32,
        extra_options=extra_options,
        ep="cuda",
        weights_prepacked=1,
    )

    quantized = model.to_nbits()

    lm_head = next(node for node in quantized.graph if node.op_type == "MatMulNBits")
    assert "weight_prepacked" not in lm_head.attributes
    # Block drafters read this to know the LM head stays raw.
    assert model.tied_quantized_embeddings is True
    _assert_embeddings_are_lm_head_rows(quantized, tmp_path, vocab_size=vocab_size, hidden_size=hidden_size)


@pytest.mark.parametrize("with_zero_points", [False, True], ids=["symmetric", "asymmetric"])
# Even block counts only: onnxruntime 1.26 and older misread packed zero points of rows with an odd block count.
@pytest.mark.parametrize("hidden_size", [128, 96])
def test_tied_embeddings_use_the_group_size_of_a_prequantized_lm_head(tmp_path, hidden_size, with_zero_points):
    # A pre-quantized checkpoint (e.g. quant_auto) fixes the LM head's group size, whatever block_size the export uses.
    vocab_size, group_size = 256, 64
    k_blocks = (hidden_size + group_size - 1) // group_size
    rng = np.random.default_rng(0)
    qzeros = rng.integers(0, 256, (vocab_size, (k_blocks + 1) // 2), dtype=np.uint8)
    lm_head = types.SimpleNamespace(
        qweight=torch.from_numpy(rng.integers(0, 256, (vocab_size, k_blocks, group_size // 2), dtype=np.uint8)),
        scales=torch.from_numpy(rng.uniform(0.01, 0.1, (vocab_size, k_blocks)).astype(np.float32)),
        qzeros=torch.from_numpy(qzeros) if with_zero_points else None,
        bits=4,
        group_size=group_size,
        in_features=hidden_size,
        out_features=vocab_size,
    )
    model = _make_tied_embedding_model(
        vocab_size=vocab_size, hidden_size=hidden_size, quant_attrs={"accuracy_level": 0, "matmul_block_size": 32}
    )

    _add_lm_head_and_tied_embeddings(model, lm_head, model.make_matmul_nbits)

    _assert_embeddings_are_lm_head_rows(model.model, tmp_path, vocab_size=vocab_size, hidden_size=hidden_size)


def _make_minimal_model_for_embedding_branches(
    *, tied_quantized_embeddings=False, tied_unquantized_embeddings=False, can_reuse_lm_head=True
):
    model = Model.__new__(Model)
    model.use_paged_attention = False
    model.hidden_size = 64
    model.vocab_size = 32000
    model.io_dtype = ir.DataType.FLOAT16
    model.input_names = {"input_ids": "input_ids"}
    model.embed_attrs = {"scale": 1}
    model.layernorm_attrs = {
        "cast": {"use_fp32": False},
        "root_input": "",
        "skip_input": "",
    }
    model.tied_quantized_embeddings = tied_quantized_embeddings
    model.tied_unquantized_embeddings = tied_unquantized_embeddings
    model.weights = types.SimpleNamespace(lm_head=types.SimpleNamespace(can_reuse_as_embedding=can_reuse_lm_head))

    model._transpose_calls = []
    model._initializer_calls = []
    model._node_calls = []
    model._value_calls = []

    def _make_transpose(name, root_input, dtype, shape, perm):
        model._transpose_calls.append((name, root_input, dtype, shape, perm))

    def _make_initializer(tensor, name, to=None):
        model._initializer_calls.append((tensor, name, to))

    def _make_node(op_type, **kwargs):
        model._node_calls.append((op_type, kwargs))

    def _make_value(name, dtype, shape):
        model._value_calls.append((name, dtype, shape))

    model.make_transpose = _make_transpose
    model.make_initializer = _make_initializer
    model.make_node = _make_node
    model.make_value = _make_value
    return model


def test_make_embedding_unquantized_tied_path_emits_transpose_and_gather():
    model = _make_minimal_model_for_embedding_branches(
        tied_quantized_embeddings=False,
        tied_unquantized_embeddings=True,
    )

    model.make_embedding(embedding=None)

    assert len(model._transpose_calls) == 1
    transpose_call = model._transpose_calls[0]
    assert transpose_call[0] == "/model/embed_tokens/Transpose"
    assert transpose_call[1] == "lm_head.MatMul.weight"

    gather_calls = [call for call in model._node_calls if call[0] == "Gather"]
    assert len(gather_calls) == 1
    gather_inputs = gather_calls[0][1]["inputs"]
    assert gather_inputs[0] == "/model/embed_tokens/Transpose/output_0"
    assert gather_inputs[1] == "input_ids"

    assert model._initializer_calls == []


def test_make_embedding_non_tied_path_uses_embed_tokens_initializer_and_gather():
    model = _make_minimal_model_for_embedding_branches(
        tied_quantized_embeddings=False,
        tied_unquantized_embeddings=False,
    )
    embedding = object()

    model.make_embedding(embedding=embedding)

    assert len(model._initializer_calls) == 1
    initializer_call = model._initializer_calls[0]
    assert initializer_call[0] is embedding
    assert initializer_call[1] == "model.embed_tokens.weight"
    assert initializer_call[2] == ir.DataType.FLOAT16

    gather_calls = [call for call in model._node_calls if call[0] == "Gather"]
    assert len(gather_calls) == 1
    gather_inputs = gather_calls[0][1]["inputs"]
    assert gather_inputs[0] == "model.embed_tokens.weight"
    assert gather_inputs[1] == "input_ids"

    assert model._transpose_calls == []


def test_make_embedding_non_tied_int8_path_emits_cpu_gather_block_quantized():
    model = _make_minimal_model_for_embedding_branches(
        tied_quantized_embeddings=False,
        tied_unquantized_embeddings=False,
    )
    model.use_cpu_embedding_gather = True
    model.quant_attrs = {
        "bits": 4,
        "embedding_bits": 8,
        "is_symmetric": True,
        "matmul_block_size": 32,
        "nodes_to_exclude": [],
        "op_types_to_quantize": ("MatMul", "Gather"),
    }
    embedding = torch.tensor([[-1.0, 0.0, 0.5, 1.0] * 8], dtype=torch.float16)

    model.make_embedding(embedding)

    assert len(model._initializer_calls) == 2
    quantized_weight, weight_name, weight_type = model._initializer_calls[0]
    scales, scales_name, scales_type = model._initializer_calls[1]
    assert weight_name == "model.embed_tokens.weight_Q8"
    assert weight_type is None
    assert quantized_weight.dtype == torch.uint8
    assert quantized_weight.shape == embedding.shape
    assert scales_name == "model.embed_tokens.weight_scales"
    assert scales_type == ir.DataType.FLOAT16
    assert scales.shape == (1, 1)

    gather_calls = [call for call in model._node_calls if call[0] == "GatherBlockQuantized"]
    assert len(gather_calls) == 1
    gather = gather_calls[0][1]
    assert gather["inputs"] == [weight_name, "input_ids", scales_name]
    assert gather["bits"] == 8
    assert gather["block_size"] == 32
    assert gather["metadata_props"] == {"layer_ann": "cpu_embedding"}
    assert not [call for call in model._node_calls if call[0] == "Gather"]


@pytest.mark.parametrize("tied_quantized, tied_unquantized", [(True, False), (False, True)])
def test_make_embedding_incompatible_lm_head_keeps_checkpoint_embedding(tied_quantized, tied_unquantized):
    model = _make_minimal_model_for_embedding_branches(
        tied_quantized_embeddings=tied_quantized,
        tied_unquantized_embeddings=tied_unquantized,
        can_reuse_lm_head=False,
    )
    embedding = object()

    model.make_embedding(embedding=embedding)

    assert model._initializer_calls == [(embedding, "model.embed_tokens.weight", ir.DataType.FLOAT16)]
    gather_calls = [call for call in model._node_calls if call[0] == "Gather"]
    assert len(gather_calls) == 1
    assert gather_calls[0][1]["inputs"] == ["model.embed_tokens.weight", "input_ids"]
    assert model._transpose_calls == []
    # Block drafters read the flags, so the veto has to land in them.
    assert model.tied_quantized_embeddings is False
    assert model.tied_unquantized_embeddings is False


def _make_minimal_model_for_int4_matmul():
    model = Model.__new__(Model)
    model.use_paged_attention = False
    model.io_dtype = ir.DataType.FLOAT16
    model.quant_attrs = {"accuracy_level": 0, "is_symmetric": True}
    model.matmul_block_size = 32

    model._float_called = False
    model._initializers = []
    model._nodes = []
    model._values = []

    def _make_matmul_float(_matmul, _basename, _root_input, **_kwargs):
        model._float_called = True
        return "float_fallback"

    def _make_initializer(tensor, name, to=None):
        model._initializers.append((name, to, tensor))

    def _make_node(op_type, **kwargs):
        model._nodes.append((op_type, kwargs))

    def _make_value(name, dtype, shape):
        model._values.append((name, dtype, shape))

    model.make_matmul_float = _make_matmul_float
    model.make_initializer = _make_initializer
    model.make_node = _make_node
    model.make_value = _make_value
    return model


def test_nbits_matmul_defers_float_weight_to_graph_quantizer():
    # Raw float weights are not quantized inside make_matmul_nbits. They are emitted as a
    # float MatMul and quantized later by the graph-level `to_nbits` pass (which honors
    # `algo_config`). Because base.py runs for every EP, the CUDA-only CudaQuantizer
    # must never be invoked here.
    model = _make_minimal_model_for_int4_matmul()

    matmul = types.SimpleNamespace(weight=torch.zeros((128, 64), dtype=torch.float16), in_features=64, out_features=128)
    result = model.make_matmul_nbits(matmul, "/lm_head/MatMul", "hidden_states")

    assert result == "float_fallback"
    assert model._float_called is True
    assert not any(op_type == "MatMulNBits" for op_type, _ in model._nodes)


def test_nbits_matmul_emits_matmul_nbits_when_model_already_quantized():
    model = _make_minimal_model_for_int4_matmul()

    matmul = types.SimpleNamespace(
        qweight=object(),
        scales=object(),
        qzeros=object(),
        g_idx=object(),
        bits=4,
        group_size=32,
        in_features=64,
        out_features=128,
    )
    result = model.make_matmul_nbits(matmul, "/lm_head/MatMul", "hidden_states")

    assert result == "/lm_head/MatMulNBits"
    assert model._float_called is False
    assert any(op_type == "MatMulNBits" for op_type, _ in model._nodes)
    assert any(name == "lm_head.MatMulNBits.qweight" for name, _, _ in model._initializers)
    assert any(name == "lm_head.MatMulNBits.scales" for name, _, _ in model._initializers)


def _make_gbq_proto(
    *, data_type, data_dims, data_bytes, scales, zp_type=None, zp_dims=None, zp_bytes=None, extra_consumer=False
):
    inits = [
        helper.make_tensor("data", data_type, data_dims, data_bytes, raw=True),
        numpy_helper.from_array(scales.astype(np.float16), name="scales"),
    ]
    node_inputs = ["data", "indices", "scales"]
    if zp_type is not None:
        inits.append(helper.make_tensor("zp", zp_type, zp_dims, zp_bytes, raw=True))
        node_inputs.append("zp")
    nodes = [
        helper.make_node(
            "GatherBlockQuantized",
            inputs=node_inputs,
            outputs=["output"],
            domain="com.microsoft",
            bits=4,
            block_size=32,
            gather_axis=0,
            quantize_axis=1,
        )
    ]
    out_width = data_dims[1] * 2 if data_type == TensorProto.UINT8 else data_dims[1]
    outputs = [helper.make_tensor_value_info("output", TensorProto.FLOAT16, [None, out_width])]
    if extra_consumer:
        nodes.append(helper.make_node("Identity", inputs=["data"], outputs=["alias"]))
        outputs.append(helper.make_tensor_value_info("alias", data_type, data_dims))
    graph = helper.make_graph(
        nodes,
        "gbq_test",
        [helper.make_tensor_value_info("indices", TensorProto.INT64, [None])],
        outputs,
        initializer=inits,
    )
    return helper.make_model(
        graph,
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
    )


def test_mlx_repack_gather_block_quantized_symmetric_int4_matches_ort_cpu():
    rng = np.random.default_rng(7)
    vocab, hidden = 5, 64
    raw_bytes = rng.integers(0, 256, size=(vocab, hidden // 2), dtype=np.uint8).tobytes()
    scales = rng.uniform(0.05, 0.5, size=(vocab, hidden // 32)).astype(np.float16)
    proto = _make_gbq_proto(
        data_type=onnx.TensorProto.INT4,
        data_dims=[vocab, hidden],
        data_bytes=raw_bytes,
        scales=scales,
    )
    indices = np.array([0, 2, 4, 1], dtype=np.int64)
    expected = ort.InferenceSession(proto.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, {"indices": indices}
    )[0]

    model = Model.__new__(Model)
    model.ep = "mlx"
    model.repack_mlx_gather_block_quantized(proto)

    data_init = next(init for init in proto.graph.initializer if init.name == "data")
    assert data_init.data_type == onnx.TensorProto.UINT8
    assert list(data_init.dims) == [vocab, hidden // 2]
    assert data_init.raw_data == np.bitwise_xor(np.frombuffer(raw_bytes, dtype=np.uint8), np.uint8(0x88)).tobytes()

    actual = ort.InferenceSession(proto.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, {"indices": indices}
    )[0]
    np.testing.assert_array_equal(actual, expected)


@functools.cache
def _ort_cpu_gbq_uint8_supports_odd_row_padded_zp() -> bool:
    """Detect whether the installed ORT CPU GatherBlockQuantized indexes uint8 zero_points per row.

    The Windows DirectML CI pipeline pins ``onnxruntime-directml==1.25.0.dev20260125001``
    (in ``test/python/directml/ort/requirements.txt``), which predates
    microsoft/onnxruntime#28530 (May 2026). Pre-#28530 ORT CPU builds index uint8
    ``zero_points`` with a flat ``scale_idx >> 1`` offset that crosses row boundaries
    whenever ``num_blocks`` is odd.
    """
    probe = _make_gbq_proto(
        data_type=onnx.TensorProto.UINT8,
        data_dims=[2, 16],
        data_bytes=bytes(2 * 16),
        scales=np.ones((2, 1), dtype=np.float16),
        zp_type=onnx.TensorProto.UINT8,
        zp_dims=[2, 1],
        zp_bytes=bytes([1, 5]),
    )
    out = ort.InferenceSession(probe.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, {"indices": np.array([1], dtype=np.int64)}
    )[0]
    return float(out[0, 0]) == -5.0


@pytest.mark.parametrize("num_blocks", [2, 3])
def test_mlx_repack_gather_block_quantized_asymmetric_uint4_matches_ort_cpu(num_blocks):
    rng = np.random.default_rng(13 + num_blocks)
    vocab = 5
    hidden = num_blocks * 32
    raw_bytes = rng.integers(0, 256, size=(vocab, hidden // 2), dtype=np.uint8).tobytes()
    scales = rng.uniform(0.05, 0.5, size=(vocab, num_blocks)).astype(np.float16)
    zp_nibbles = rng.integers(0, 16, size=(vocab * num_blocks,), dtype=np.uint8)
    padded = zp_nibbles if zp_nibbles.size % 2 == 0 else np.append(zp_nibbles, np.uint8(0))
    zp_bytes = (padded[0::2] | (padded[1::2] << np.uint8(4))).astype(np.uint8).tobytes()

    proto = _make_gbq_proto(
        data_type=onnx.TensorProto.UINT4,
        data_dims=[vocab, hidden],
        data_bytes=raw_bytes,
        scales=scales,
        zp_type=onnx.TensorProto.UINT4,
        zp_dims=[vocab, num_blocks],
        zp_bytes=zp_bytes,
    )
    indices = np.array([4, 0, 3, 2, 1], dtype=np.int64)
    expected = ort.InferenceSession(proto.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, {"indices": indices}
    )[0]

    model = Model.__new__(Model)
    model.ep = "mlx"
    model.repack_mlx_gather_block_quantized(proto)

    inits = {init.name: init for init in proto.graph.initializer}
    assert inits["data"].data_type == onnx.TensorProto.UINT8
    assert list(inits["data"].dims) == [vocab, hidden // 2]
    assert inits["data"].raw_data == raw_bytes
    assert inits["zp"].data_type == onnx.TensorProto.UINT8
    assert list(inits["zp"].dims) == [vocab, (num_blocks + 1) // 2]

    expected_zp_rows = zp_nibbles.reshape(vocab, num_blocks)
    if num_blocks % 2 != 0:
        expected_zp_rows = np.pad(expected_zp_rows, ((0, 0), (0, 1)), mode="constant", constant_values=0)
    expected_zp_bytes = (
        (expected_zp_rows[:, 0::2] | (expected_zp_rows[:, 1::2] << np.uint8(4))).astype(np.uint8).tobytes()
    )
    assert inits["zp"].raw_data == expected_zp_bytes

    data_packed = np.frombuffer(inits["data"].raw_data, dtype=np.uint8).reshape(vocab, hidden // 2)
    q = np.empty((vocab, hidden), dtype=np.float32)
    q[:, 0::2] = data_packed & np.uint8(0x0F)
    q[:, 1::2] = (data_packed >> np.uint8(4)) & np.uint8(0x0F)
    zp_packed = np.frombuffer(inits["zp"].raw_data, dtype=np.uint8).reshape(vocab, (num_blocks + 1) // 2)
    zp_unpacked = np.empty((vocab, zp_packed.shape[1] * 2), dtype=np.float32)
    zp_unpacked[:, 0::2] = zp_packed & np.uint8(0x0F)
    zp_unpacked[:, 1::2] = (zp_packed >> np.uint8(4)) & np.uint8(0x0F)
    zp_full = np.repeat(zp_unpacked[:, :num_blocks], 32, axis=1)
    scales_full = np.repeat(scales.astype(np.float32), 32, axis=1)
    repacked_ref = ((q - zp_full) * scales_full).astype(np.float16)[indices]
    np.testing.assert_array_equal(repacked_ref, expected)

    # Only run the odd-num_blocks ORT CPU execution check when the installed ORT runtime
    # indexes row-padded uint8 zero_points per row (fixed in microsoft/onnxruntime#28530;
    # older pinned wheels such as onnxruntime-directml==1.25.0.dev20260125001 misread odd
    # rows). The exact byte and NumPy dequantization assertions above still validate the
    # repacked output unconditionally across all CI pipelines.
    if num_blocks % 2 == 0 or _ort_cpu_gbq_uint8_supports_odd_row_padded_zp():
        actual = ort.InferenceSession(proto.SerializeToString(), providers=["CPUExecutionProvider"]).run(
            None, {"indices": indices}
        )[0]
        np.testing.assert_array_equal(actual, expected)


def test_mlx_repack_gather_block_quantized_skips_non_mlx_and_shared_initializers():
    raw_bytes = bytes([0x12] * (3 * 16))
    scales = np.ones((3, 1), dtype=np.float16)

    non_mlx_proto = _make_gbq_proto(
        data_type=onnx.TensorProto.INT4,
        data_dims=[3, 32],
        data_bytes=raw_bytes,
        scales=scales,
    )
    non_mlx = Model.__new__(Model)
    non_mlx.ep = "cuda"
    non_mlx.repack_mlx_gather_block_quantized(non_mlx_proto)
    assert next(i for i in non_mlx_proto.graph.initializer if i.name == "data").data_type == onnx.TensorProto.INT4

    shared_proto = _make_gbq_proto(
        data_type=onnx.TensorProto.INT4,
        data_dims=[3, 32],
        data_bytes=raw_bytes,
        scales=scales,
        extra_consumer=True,
    )
    mlx = Model.__new__(Model)
    mlx.ep = "mlx"
    mlx.repack_mlx_gather_block_quantized(shared_proto)
    assert next(i for i in shared_proto.graph.initializer if i.name == "data").data_type == onnx.TensorProto.INT4
