# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Graph rewrites for the fused CUDA kernels (tools/python/qwen4/fused_kernels.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _qwen4_tools_test_utils import load_tools

BF16 = TensorProto.BFLOAT16
HIDDEN = 64


@pytest.fixture
def tool():
    with load_tools("fused_kernels") as (module,):
        yield module


class _Package:
    """A graph whose MatMulNBits weights are in an external file."""

    def __init__(self, directory):
        self.directory, self.nodes, self.initializers = directory, [], []
        self.data = bytearray()
        self.rng = np.random.default_rng(0)

    def external(self, name, values, data_type):
        tensor = TensorProto(name=name, data_type=data_type, data_location=TensorProto.EXTERNAL)
        tensor.dims.extend(values.shape)
        for key, value in (("location", "weights.data"), ("offset", len(self.data)), ("length", values.nbytes)):
            entry = tensor.external_data.add()
            entry.key, entry.value = key, str(value)
        self.data += values.tobytes()
        self.initializers.append(tensor)

    def value(self, name, values, dtype=np.float32):
        self.initializers.append(numpy_helper.from_array(np.array(values, dtype=dtype), name=name))

    def ints(self, name, values):
        self.value(name, values, np.int64)

    def dense(self, name, source, columns, bits):
        blocks = HIDDEN // 32
        self.external(
            f"{name}.w", self.rng.integers(0, 256, (columns, blocks, 4 * bits), dtype=np.uint8), TensorProto.UINT8
        )
        self.external(f"{name}.s", self.rng.integers(0, 65536, (columns, blocks), dtype=np.uint16), BF16)
        self.node(
            "MatMulNBits",
            [source, f"{name}.w", f"{name}.s"],
            [name],
            K=HIDDEN,
            N=columns,
            bits=bits,
            block_size=32,
            weight_prepacked=1,
        )

    def node(self, op_type, inputs, outputs, **attributes):
        contrib = ("QMoE", "GatedAdd", "MatMulNBits", "SkipSimplifiedLayerNormalization")
        domain = "com.microsoft" if op_type in contrib or op_type.startswith("GatedDeltaNet") else ""
        self.nodes.append(helper.make_node(op_type, inputs, outputs, name=outputs[0], domain=domain, **attributes))

    def model(self, inputs, outputs):
        (self.directory / "weights.data").write_bytes(self.data)
        values = [
            [v if hasattr(v, "name") else helper.make_tensor_value_info(v, BF16, None) for v in x]
            for x in (inputs, outputs)
        ]
        return helper.make_model(helper.make_graph(self.nodes, "g", *values, self.initializers))


def _rows(directory, model, name, dtype):
    tensor = next(t for t in model.graph.initializer if t.name == name)
    entries = {e.key: e.value for e in tensor.external_data}
    data = np.fromfile(directory / entries["location"], dtype, int(np.prod(tensor.dims)), offset=int(entries["offset"]))
    return data.reshape(tensor.dims[0], -1)


def test_split_projections_become_one_projection_per_part(tool, tmp_path):
    # [query | gate per head | key]: the first Split separates the key, the second one the interleaved heads.
    package = _Package(tmp_path)
    package.dense("merged", "x", 40, 4)
    package.ints("sizes", [32, 8])
    package.node("Split", ["merged", "sizes"], ["query_gate", "key"], axis=-1)
    package.ints("heads", [0, 0, 2, 16])
    package.node("Reshape", ["query_gate", "heads"], ["grid"])
    package.ints("halves", [8, 8])
    package.node("Split", ["grid", "halves"], ["query_grid", "gate_grid"], axis=-1)
    package.ints("flat", [0, 0, 16])
    package.node("Reshape", ["query_grid", "flat"], ["query"])
    package.node("Reshape", ["gate_grid", "flat"], ["gate"])
    model = package.model([helper.make_tensor_value_info("x", BF16, [1, 2, HIDDEN])], ["query", "gate", "key"])
    weight, scales = _rows(tmp_path, model, "merged.w", np.uint8), _rows(tmp_path, model, "merged.s", np.uint16)

    weights = tool._Weights(tmp_path)
    counts = []
    while count := tool.separate_split_projections(model, weights):
        counts.append(count)
    weights.save(model.graph, tmp_path, "new.data")

    assert counts == [1, 1]
    nodes = {n.output[0]: n for n in model.graph.node}
    assert set(nodes) == {"query", "gate", "key"}
    columns = {"query": [*range(8), *range(16, 24)], "gate": [*range(8, 16), *range(24, 32)], "key": [*range(32, 40)]}
    for name, chosen in columns.items():
        node = nodes[name]
        assert node.op_type == "MatMulNBits" and node.input[0] == "x"
        assert {a.name: a.i for a in node.attribute}["N"] == len(chosen)
        # Four columns are packed together, so a part takes whole groups of the packed weight.
        groups = [c // 4 for c in chosen[::4]]
        got = _rows(tmp_path, model, node.input[1], np.uint8).reshape(len(groups), -1)
        np.testing.assert_array_equal(got, weight.reshape(10, -1)[groups])
        np.testing.assert_array_equal(_rows(tmp_path, model, node.input[2], np.uint16), scales[chosen])
    assert {t.name for t in model.graph.initializer} == {i for n in model.graph.node for i in n.input[1:]}


def test_a_projection_with_another_consumer_stays_merged(tool, tmp_path):
    package = _Package(tmp_path)
    package.dense("merged", "x", 16, 4)
    package.ints("sizes", [8, 8])
    package.node("Split", ["merged", "sizes"], ["a", "b"], axis=-1)
    package.node("Identity", ["merged"], ["c"])
    model = package.model(["x"], ["a", "b", "c"])
    assert tool.separate_split_projections(model, tool._Weights(tmp_path)) == 0
    assert [n.op_type for n in model.graph.node] == ["MatMulNBits", "Split", "Identity"]


@pytest.mark.parametrize("axis", [0, 1])
def test_split_on_non_feature_axis_is_not_separated(tool, tmp_path, axis):
    package = _Package(tmp_path)
    package.dense("merged", "x", 16, 4)
    package.ints("sizes", [8, 8])
    package.node("Split", ["merged", "sizes"], ["a", "b"], axis=axis)
    model = package.model(
        [helper.make_tensor_value_info("x", BF16, [1, 16, HIDDEN])],
        ["a", "b"],
    )
    model.graph.value_info.append(helper.make_tensor_value_info("merged", BF16, [1, 16, 16]))
    assert tool.separate_split_projections(model, tool._Weights(tmp_path)) == 0
    assert [n.op_type for n in model.graph.node] == ["MatMulNBits", "Split"]


@pytest.mark.parametrize(
    ("lead_shape", "tail_shape"),
    [
        ([-1, 2, 16], [0, 0, 16]),  # leading Reshape flattens batch and sequence
        ([0, 0, 2, 16], [-1, 16]),  # trailing Reshape flattens batch and sequence
        ([0, 0, 2, 16], [0, 0, 2, 8]),  # trailing Reshape keeps 4D instead of flattening heads
        ([0, 0, 2, 16], [0, 0, 32]),  # trailing Reshape has unexpected feature width
    ],
)
def test_split_behind_unexpected_reshape_is_not_separated(tool, tmp_path, lead_shape, tail_shape):
    package = _Package(tmp_path)
    package.dense("merged", "x", 32, 4)
    package.ints("heads", lead_shape)
    package.node("Reshape", ["merged", "heads"], ["grid"])
    package.ints("halves", [8, 8])
    package.node("Split", ["grid", "halves"], ["a_grid", "b_grid"], axis=-1)
    package.ints("flat", tail_shape)
    package.node("Reshape", ["a_grid", "flat"], ["a"])
    package.node("Reshape", ["b_grid", "flat"], ["b"])
    model = package.model(["x"], ["a", "b"])
    assert tool.separate_split_projections(model, tool._Weights(tmp_path)) == 0
    assert [n.op_type for n in model.graph.node] == ["MatMulNBits", "Reshape", "Split", "Reshape", "Reshape"]


@pytest.mark.parametrize(
    ("x_shape", "merged_shape"),
    [
        ([1, 2, 1, HIDDEN], [1, 2, 1, 16]),  # original output is rank 3 while projection output is rank 4
        (None, None),  # projection rank cannot be established
        ([1, 2, HIDDEN], [1, 2, 1, 16]),  # input and output ranks disagree
    ],
)
def test_split_behind_rank_changing_or_unknown_reshape_is_not_separated(tool, tmp_path, x_shape, merged_shape):
    package = _Package(tmp_path)
    package.dense("merged", "x", 16, 4)
    package.ints("heads", [0, 0, 2, 8])
    package.node("Reshape", ["merged", "heads"], ["grid"])
    package.ints("halves", [4, 4])
    package.node("Split", ["grid", "halves"], ["a_grid", "b_grid"], axis=-1)
    package.ints("flat", [0, 0, 8])
    package.node("Reshape", ["a_grid", "flat"], ["a"])
    package.node("Reshape", ["b_grid", "flat"], ["b"])
    model = package.model([helper.make_tensor_value_info("x", BF16, x_shape)], ["a", "b"])
    if merged_shape is not None:
        model.graph.value_info.append(helper.make_tensor_value_info("merged", BF16, merged_shape))
    assert tool.separate_split_projections(model, tool._Weights(tmp_path)) == 0
    assert [n.op_type for n in model.graph.node] == ["MatMulNBits", "Reshape", "Split", "Reshape", "Reshape"]


def test_pooled_split_projection_is_not_separated_and_updates_pool(tool, tmp_path):
    model = _package_for_requantization(tmp_path)
    merged_w = {e.key: e.value for e in model.graph.initializer[0].external_data}
    pool = tmp_path / "weights_pool.txt"
    pool_text = (
        f"pools 1\npool 0 2 {merged_w['offset']} {merged_w['length']} 3 40 2 64 weights.data\nsession target merged 0\n"
    )
    pool.write_text(pool_text)
    weights = tool._Weights(tmp_path)
    assert tool.requantize_dense_projections(model, weights, _quantizer([]), 4) == 2
    pooled_names = tool._pooled_weight_names(model.graph, weights, [pool], tmp_path)
    assert "merged_proj.0.weight_t.qweight" in pooled_names
    skipped = set()
    assert tool.separate_split_projections(model, weights, pooled_names, skipped) == 0
    assert skipped == {"merged_proj.0.out"}
    weights.save(model.graph, tmp_path, "fused_target.data")
    weights.update_pool(model.graph, pool, tmp_path)
    updated = next(t for t in model.graph.initializer if t.name == "merged_proj.0.weight_t.qweight")
    ext = {e.key: e.value for e in updated.external_data}
    assert pool.read_text(encoding="utf-8").splitlines()[1] == (
        f"pool 0 2 {ext['offset']} {ext['length']} 3 32 2 16 fused_target.data"
    )

    # Removing a replaced pooled weight directly reports a descriptive ValueError instead of KeyError.
    pool.write_text(pool_text)
    kept = [t for t in model.graph.initializer if t.name != "merged_proj.0.weight_t.qweight"]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    with pytest.raises(ValueError, match="'merged_proj.0.weight_t.qweight' is no longer present in the graph"):
        weights.update_pool(model.graph, pool, tmp_path)


def test_requantize_does_not_drop_columns_for_non_feature_split(tool, tmp_path):
    model = _package_for_requantization(tmp_path)
    split = next(n for n in model.graph.node if n.op_type == "Split")
    tool._set_int(split, "axis", 1)
    model.graph.value_info.append(helper.make_tensor_value_info("merged_proj.0.out", BF16, [1, 40, 40]))
    weights = tool._Weights(tmp_path)
    assert tool.requantize_dense_projections(model, weights, _quantizer([]), 4) == 2
    assert list(split.output) == ["qkv", "z", "b", "a"]
    merged = next(n for n in model.graph.node if n.output[0] == "merged_proj.0.out")
    assert {a.name: a.i for a in merged.attribute}["N"] == 40


@pytest.mark.parametrize(("bits", "quant_type"), [(8, "nvfp4"), (4, "nvfp4"), (8, "")])
def test_shared_expert_moves_into_qmoe(tool, tmp_path, bits, quant_type):
    package = _Package(tmp_path)
    package.node("QMoE", ["x", "router", "w1", "s1", "", "w2", "s2"], ["routed"], k=8, quant_type=quant_type)
    package.dense("shared", "activation", HIDDEN, bits)
    package.node("GatedAdd", ["routed", "shared", "x", "gate_weight"], ["y"])
    model = package.model(["x", "router", "activation"], ["y"])
    # The operator takes INT8 weights only, and only NVFP4 experts have a kernel that computes the shared expert too.
    fused = bits == 8 and quant_type == "nvfp4"
    assert tool.fuse_shared_experts(model) == fused
    if fused:
        (node,) = model.graph.node
        assert node.op_type == "QMoE" and list(node.output) == ["y"] and len(node.input) == 25
        assert list(node.input[21:]) == ["activation", "shared.w", "shared.s", "gate_weight"]
        assert tool.fuse_shared_experts(model) == 0


def _quantizer(calls, wrong_checkpoint=False):
    """Stands in for the quantizer of build_package.py: every column of a weight has its own bytes."""

    def quantize(names, bits, search_scales, moments=None):
        calls.append((tuple(names), bits, search_scales, moments))
        columns = 16 if names == ["lm_head.weight"] else 40
        rng = np.random.default_rng(bits + 100 * wrong_checkpoint)
        blocks = rng.integers(0, 256, (columns, HIDDEN // 32, 4 * bits), dtype=np.uint8)
        return blocks, rng.integers(0, 65536, (columns, HIDDEN // 32), dtype=np.uint16)

    return quantize


def _package_for_requantization(tmp_path):
    package = _Package(tmp_path)
    quantize = _quantizer([])
    for name, source, columns in (("merged_proj.0", "x", 40), ("lm_head", "y", 16)):
        blocks, scales = quantize(["lm_head.weight"] if columns == 16 else ["in_proj"], 8, False)
        package.external(f"{name}.weight_t.qweight", blocks, TensorProto.UINT8)
        package.external(f"{name}.weight_t.scales", scales, BF16)
        weights = [f"{name}.weight_t.qweight", f"{name}.weight_t.scales"]
        attributes = {"K": HIDDEN, "N": columns, "bits": 8, "block_size": 32, "weight_prepacked": 1}
        package.node("MatMulNBits", [source, *weights], [f"{name}.out"], **attributes)
    # The recurrence's own gate projection made the last two parts unused.
    package.ints("sizes", [24, 8, 4, 4])
    package.node("Split", ["merged_proj.0.out", "sizes"], ["qkv", "z", "b", "a"], axis=-1)
    return package.model(["x", "y"], ["qkv", "z", "lm_head.out"])


def test_dense_projections_become_int4_without_unused_columns(tool, tmp_path):
    model, calls = _package_for_requantization(tmp_path), []
    head = {e.key: e.value for e in model.graph.initializer[2].external_data}
    pool = tmp_path / "weights_pool.txt"
    pool.write_text(f"pools 1\npool 0 2 {head['offset']} {head['length']} 3 16 2 32 weights.data\nsession target h 0\n")
    weights = tool._Weights(tmp_path)
    assert tool.requantize_dense_projections(model, weights, _quantizer(calls), 4) == 2
    weights.save(model.graph, tmp_path, "new.data")
    weights.update_pool(model.graph, pool)

    inputs = tuple(
        f"model.language_model.layers.0.linear_attn.in_proj_{part}.weight" for part in ("qkv", "z", "b", "a")
    )
    # INT8 first, to compare with the package.
    assert calls == [
        (inputs, 8, False, None),
        (inputs, 4, True, None),
        (("lm_head.weight",), 8, False, None),
        (("lm_head.weight",), 4, True, None),
    ]
    nodes = {n.output[0]: n for n in model.graph.node}
    split = nodes["qkv"]
    assert list(split.output) == ["qkv", "z"]
    assert tool._Index(model.graph).ints(split.input[1]) == [24, 8]
    for name, columns, source in (("merged_proj.0", 32, "in_proj"), ("lm_head", 16, "lm_head.weight")):
        attributes = {a.name: a.i for a in nodes[f"{name}.out"].attribute}
        assert (attributes["bits"], attributes["N"]) == (4, columns)
        blocks, scales = _quantizer([])([source], 4, True)
        got = _rows(tmp_path, model, f"{name}.weight_t.qweight", np.uint8)
        np.testing.assert_array_equal(got, blocks[:columns].reshape(columns, -1))
        np.testing.assert_array_equal(_rows(tmp_path, model, f"{name}.weight_t.scales", np.uint16), scales[:columns])
    new = next(t for t in model.graph.initializer if t.name == "lm_head.weight_t.qweight")
    new = {e.key: e.value for e in new.external_data}
    assert pool.read_text().splitlines()[1] == f"pool 0 2 {new['offset']} {new['length']} 3 16 2 16 new.data"


def test_nested_decoder_updates_package_relative_pool_paths_and_reloads(tool, tmp_path):
    target_dir = tmp_path / "target"
    target_dir.mkdir()
    model = _package_for_requantization(target_dir)
    target_path = target_dir / "decoder.onnx"
    onnx.save(model, target_path)
    head = {e.key: e.value for e in model.graph.initializer[2].external_data}
    pool = tmp_path / "weights_pool.txt"
    pool.write_text(
        f"pools 1\npool 0 2 {head['offset']} {head['length']} 3 16 2 32 target/weights.data\nsession target h 0\n"
    )

    weights = tool._Weights(target_dir)
    assert tool.requantize_dense_projections(model, weights, _quantizer([]), 4) == 2
    weights.save(model.graph, target_dir, "fused_target.data")
    tool._replace_model(model, target_path)
    weights.update_pool(model.graph, pool, tmp_path)

    new = next(t for t in model.graph.initializer if t.name == "lm_head.weight_t.qweight")
    new_ext = {e.key: e.value for e in new.external_data}
    pool_line = pool.read_text(encoding="utf-8").splitlines()[1]
    assert pool_line == f"pool 0 2 {new_ext['offset']} {new_ext['length']} 3 16 2 16 target/fused_target.data"

    # Verify both the saved pool slice on disk and reloading the nested ONNX model with external data.
    parts = pool_line.split()
    pool_bytes = (tmp_path / parts[-1]).read_bytes()[int(parts[3]) : int(parts[3]) + int(parts[4])]
    expected_blocks, _ = _quantizer([])(["lm_head.weight"], 4, True)
    assert pool_bytes == np.ascontiguousarray(expected_blocks).tobytes()

    reloaded = onnx.load(target_path, load_external_data=True)
    reloaded_head = next(t for t in reloaded.graph.initializer if t.name == "lm_head.weight_t.qweight")
    assert numpy_helper.to_array(reloaded_head).tobytes() == pool_bytes


def test_int4_projections_are_quantized_with_the_statistics_of_their_int8_weight(tool, tmp_path):
    class Moments:
        def matrix(self, name, blocks, scales):
            return name, blocks.tobytes(), scales.tobytes()

    model, calls = _package_for_requantization(tmp_path), []
    tool.requantize_dense_projections(model, tool._Weights(tmp_path), _quantizer(calls), 4, Moments())
    merged, head = (_quantizer([])(names, 8, False) for names in (["in_proj"], ["lm_head.weight"]))
    assert [moments for *_, moments in calls] == [
        None,
        ("merged_proj.0.weight_t", *(rows.tobytes() for rows in merged)),
        None,
        ("lm_head.weight_t", *(rows.tobytes() for rows in head)),
    ]


def test_weights_of_another_checkpoint_are_rejected(tool, tmp_path):
    model = _package_for_requantization(tmp_path)
    with pytest.raises(ValueError, match="not quantized from the weights of this checkpoint"):
        tool.requantize_dense_projections(model, tool._Weights(tmp_path), _quantizer([], wrong_checkpoint=True), 4)


@pytest.mark.parametrize(("attribute", "value"), [("bits", 4), ("weight_prepacked", 0)])
def test_packages_without_int8_projections_are_rejected(tool, tmp_path, attribute, value):
    # The LM head of a package with INT4 projections is INT8, so converting it alone would look like a success.
    model = _package_for_requantization(tmp_path)
    tool._set_int(model.graph.node[0], attribute, value)
    with pytest.raises(ValueError, match="merged_proj.0.weight_t.qweight is not a prepacked INT8 weight"):
        tool.requantize_dense_projections(model, tool._Weights(tmp_path), _quantizer([]), 4)


def test_sensitive_projections_stay_int8(tool):
    def sources(name):
        return tool._dense_sources(name, 4)

    assert sources("model.layers.7.self_attn.o_proj.weight_t") == [
        "model.language_model.layers.7.self_attn.o_proj.weight"
    ]
    assert sources("model.layers.11.self_attn.o_proj.weight_t") is None
    assert sources("model.layers.0.linear_attn.out_proj.weight_t") is None
    assert sources("model.layers.0.mlp.shared_expert.down_proj") is None
    assert sources("merged_proj.2.weight_t") is None
    # Layers 0, 1, 2, 3 have the merged projections 0, 3, 5, 7; layer 3 is a sparse-attention layer.
    assert sources("merged_proj.3.weight_t")[0] == "model.language_model.layers.1.linear_attn.in_proj_qkv.weight"
    assert (
        sources("merged_proj.7.weight_t")[0] == "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight"
    )


@pytest.mark.parametrize(("data_type", "dtype"), [(BF16, np.uint16), (TensorProto.FLOAT, np.uint32)])
def test_decay_moves_before_beta(tool, tmp_path, data_type, dtype):
    package = _Package(tmp_path)
    weight = np.arange(HIDDEN * 8, dtype=dtype).reshape(HIDDEN, 8)
    package.external("gate_weight", weight, data_type)
    package.node("MatMul", ["x", "gate_weight"], ["gates"])
    package.ints("sizes", [4, 4])
    package.node("Split", ["gates", "sizes"], ["beta", "decay"], axis=-1)
    package.node("GatedDeltaNet", ["qkv", "", "", "", "decay", "beta"], ["y"])
    model = package.model(["x", "qkv"], ["y"])
    weights = tool._Weights(tmp_path)
    assert tool.order_decay_before_beta(model, weights) == 1
    assert tool.order_decay_before_beta(model, weights) == 0
    weights.save(model.graph, tmp_path, "new.data")
    assert list(model.graph.node[1].output) == ["decay", "beta"]
    got = _rows(tmp_path, model, "gate_weight", dtype)
    np.testing.assert_array_equal(got, np.concatenate([weight[:, 4:], weight[:, :4]], axis=1))


def test_draft_head_keeps_the_first_and_the_special_tokens(tool, tmp_path):
    package = _Package(tmp_path)
    package.dense("logits", "x", 32, 4)
    package.ints("k", [2])
    package.node("Cast", ["logits"], ["logits_f32"], to=TensorProto.FLOAT)
    package.node("TopK", ["logits_f32", "k"], ["values", "tokens"])
    package.node("Identity", ["tokens"], ["candidates"])
    model = package.model(["x"], ["values", "candidates"])
    weight, scales = _rows(tmp_path, model, "logits.w", np.uint8), _rows(tmp_path, model, "logits.s", np.uint16)
    weights = tool._Weights(tmp_path)
    assert tool.shrink_draft_head(model, weights, tokens=12, special_tokens=8) == 1
    weights.save(model.graph, tmp_path, "new.data")
    kept = [*range(12), *range(24, 32)]
    assert {a.name: a.i for a in model.graph.node[0].attribute}["N"] == len(kept)
    np.testing.assert_array_equal(
        _rows(tmp_path, model, "logits.w", np.uint8).reshape(5, -1), weight.reshape(8, -1)[[0, 1, 2, 6, 7]]
    )
    np.testing.assert_array_equal(_rows(tmp_path, model, "logits.s", np.uint16), scales[kept])
    # The candidates are token IDs again.
    gather = next(n for n in model.graph.node if n.op_type == "Gather")
    assert list(gather.output) == ["tokens"]
    assert tool._Index(model.graph).ints(gather.input[0]) == kept
    assert tool.shrink_draft_head(model, weights, tokens=12, special_tokens=8) == 0


def _drafter(package, block, change=""):
    """x -> (norm -> prepare mix -> projection -> finish mix) twice -> norm, like the DFlash2 builder writes it."""
    package.ints("shape", [-1, HIDDEN])
    package.ints("start", [0])
    package.ints("end", [-2 if change == "shift by two rows" else -1])
    zero = (
        np.ones((1, HIDDEN), dtype=np.float32)
        if change == "nonzero pad row"
        else np.zeros((1, HIDDEN), dtype=np.float32)
    )
    package.value("zero_row", zero)
    tap_mask = np.ones((1, block, 4, 1, 1), dtype=np.float32)
    tap_mask[0, 0, 1, 0, 0] = 0.0
    tap_mask[0, 0, 3, 0, 0] = 0.0
    if change == "changed tap":
        tap_mask[0, 0, 1, 0, 0] = 1.0
    elif change == "changed later tap":
        tap_mask[0, 1, 1, 0, 0] = 0.0
    package.value("first_rows", tap_mask)

    def mix(name, x, factors):
        package.node("Mul", [x, factors[0]], [f"{name}.a"])
        package.node("Slice", [x, "start", "end", "start"], [f"{name}.rows"])
        concat_inputs = [f"{name}.rows", "zero_row"] if change == "shift up" else ["zero_row", f"{name}.rows"]
        package.node("Concat", concat_inputs, [f"{name}.shifted"], axis=0)
        package.node("Mul", [f"{name}.shifted", factors[1]], [f"{name}.b"])
        package.node("Sub" if change == f"subtract in {name}" else "Add", [f"{name}.a", f"{name}.b"], [name])
        return name

    residual = "x"
    package.node("SimplifiedLayerNormalization", ["x", "norm0"], ["normed0"], epsilon=1e-6)
    for i in range(2):
        package.value(f"base{i}", np.zeros((1, 1, 4, 8, 1)))
        package.node("MatMul", [f"normed{i}", f"kernel_projection{i}"], [f"projected{i}"])
        package.node("Reshape", [f"projected{i}", "shape"], [f"factors{i}"])
        package.node("Sub" if change == "subtract the base" else "Add", [f"base{i}", f"factors{i}"], [f"based{i}"])
        package.node("Mul", [f"based{i}", "first_rows"], [f"masked{i}"])
        package.node("Reshape", [f"masked{i}", "shape"], [f"all{i}"])
        package.node(
            "Split", [f"all{i}"], [f"split{i}.{j}" for j in range(4)], axis=0 if change == "wrong split axis" else 1
        )
        for j in range(4):
            package.node("Reshape", [f"split{i}.{j}", "shape"], [f"factor{i}.{j}"])
        prepared = mix(f"prepare{i}", f"normed{i}", [f"factor{i}.0", f"factor{i}.1"])
        package.dense(f"block{i}", prepared, HIDDEN, 4)
        finished = mix(f"finish{i}", f"block{i}", [f"factor{i}.2", f"factor{i}.3"])
        outputs = [f"normed{i + 1}", "", "", f"residual{i + 1}"][: 4 if i == 0 else 1]
        package.node("SkipSimplifiedLayerNormalization", [residual, finished, f"norm{i + 1}"], outputs, epsilon=1e-6)
        residual = f"residual{i + 1}"
    outputs = ["normed2", "normed1"] if change == "another reader" else ["normed2"]
    return package.model(["x", "norm0", "norm1", "norm2", "kernel_projection0", "kernel_projection1"], outputs)


def test_drafter_sublayers_become_transitions(tool, tmp_path):
    model = _drafter(_Package(tmp_path), block=4)
    assert tool.fuse_draft_transitions(model, 4) == 3
    nodes = list(model.graph.node)
    assert [n.op_type for n in nodes] == ["ShiftMixTransition", "MatMulNBits"] * 2 + ["ShiftMixTransition"]
    assert [(list(n.input), list(n.output)) for n in nodes[::2]] == [
        (["", "", "x", "norm0", "kernel_projection0", "base0"], ["prepare0", "", "shift_mix.0.finish_mix"]),
        (
            ["block0", "shift_mix.0.finish_mix", "x", "norm1", "kernel_projection1", "base1"],
            ["prepare1", "residual1", "shift_mix.1.finish_mix"],
        ),
        (["block1", "shift_mix.1.finish_mix", "residual1", "norm2"], ["normed2"]),
    ]
    assert {a.name: a.i for a in nodes[0].attribute}["block_length"] == 4
    assert {t.name for t in model.graph.initializer} == {
        "base0",
        "base1",
        *(f"block{i}.{x}" for i in (0, 1) for x in "ws"),
    }


@pytest.mark.parametrize(
    "change",
    [
        "subtract the base",
        "subtract in prepare0",
        "subtract in finish1",
        "shift by two rows",
        "shift up",
        "nonzero pad row",
        "changed tap",
        "changed later tap",
        "wrong split axis",
        "another reader",
        "",
    ],
)
def test_other_drafter_layouts_are_rejected(tool, tmp_path, change):
    model = _drafter(_Package(tmp_path), block=4, change=change)
    with pytest.raises(ValueError, match="unexpected drafter layout" if change else "blocks of 8 rows"):
        tool.fuse_draft_transitions(model, 4 if change else 8)


@pytest.fixture
def package(tool, tmp_path, monkeypatch):
    """A package and its config. The graph rewrites are replaced by stubs that only give each graph a new weight."""
    calls = {}

    def count(name, *replaced):
        def rewrite(model, *args, **kwargs):
            calls[name] = args
            for tensor in model.graph.initializer:
                if tensor.name in replaced:
                    args[0].replace(tensor, np.ones((2, 8), dtype=np.uint8), [2, 8])
            return 1

        monkeypatch.setattr(tool, name, rewrite)

    count("order_decay_before_beta", "gate")
    count("shrink_draft_head", "head")
    for name in (
        "fuse_gated_delta_net_mixer",
        "use_active_verify_rows",
        "defer_state_updates",
        "fuse_draft_transitions",
        "fuse_draft_scores",
        "fuse_engram_injection",
    ):
        count(name)
    for path, weight in (("target/decoder.onnx", "gate"), ("draft.onnx", "head")):
        (tmp_path / path).parent.mkdir(exist_ok=True)
        graph = _Package((tmp_path / path).parent)
        graph.external(weight, np.zeros((4, 8), dtype=np.uint8), TensorProto.UINT8)
        graph.node("MatMul", ["x", weight], ["y"])
        (tmp_path / path).write_bytes(graph.model(["x"], ["y"]).SerializeToString())
    (tmp_path / "weights_pool.txt").write_text("session target head 5\nsession dflash2 head 5\nsession dflash2 cos 6\n")
    decoder = {"filename": "target/decoder.onnx", "session_options": {}}
    config = {"model": {"decoder": decoder, "dflash2": {"filename": "draft.onnx", "block_size": 4}}}
    config["runtime_profiles"] = [{"overlay": {"model": {"decoder": {"filename": "target/decoder.onnx"}}}}]
    return tmp_path, config, calls


def test_the_configured_graphs_are_rewritten(tool, package):
    path, config, calls = package
    tool.apply_fused_kernels(path, config)
    assert calls["defer_state_updates"] == (4,) and calls["fuse_draft_transitions"] == (4,)
    for graph, data, weight in (
        ("target/decoder.onnx", "fused_target.data", "gate"),
        ("draft.onnx", "fused_drafter.data", "head"),
    ):
        model = onnx.load(path / graph, load_external_data=False)
        assert model.graph.initializer[0].external_data[0].value == data
        assert _rows((path / graph).parent, model, weight, np.uint8).tolist() == [[1] * 8] * 2
    # The drafter's head is no longer the one of the pool.
    assert (path / "weights_pool.txt").read_text() == "session target head 5\nsession dflash2 cos 6\n"
    assert config["model"]["decoder"]["session_options"] == tool.FUSED_SESSION_OPTIONS


def test_configured_weight_pool_manifest_is_updated(tool, package):
    path, config, _ = package
    (path / "weights_pool.txt").unlink()
    custom = path / "shared" / "custom_pool.txt"
    custom.parent.mkdir(parents=True, exist_ok=True)
    custom.write_text(
        "pools 1\n"
        "pool 0 2 0 32 2 4 8 target/weights.data\n"
        "session target head 5\n"
        "session dflash2 head 5\n"
        "session dflash2 cos 6\n"
    )
    config["model"]["qwen4_graph"] = {"prefill": {"weights_pool": "shared/custom_pool.txt"}}
    tool.apply_fused_kernels(path, config)
    assert custom.read_text() == (
        "pools 1\npool 0 2 0 16 2 2 8 target/fused_target.data\nsession target head 5\nsession dflash2 cos 6\n"
    )
    reloaded = onnx.load(path / "target/decoder.onnx", load_external_data=True)
    assert numpy_helper.to_array(reloaded.graph.initializer[0]).tolist() == [[1] * 8] * 2


def test_a_target_that_verifies_trees_decides_on_its_rows(tool, package):
    path, config, calls = package
    model = onnx.load(path / "target" / "decoder.onnx", load_external_data=False)
    model.graph.input.append(helper.make_tensor_value_info("tree_parent_ids", TensorProto.INT32, None))
    (path / "target" / "decoder.onnx").write_bytes(model.SerializeToString())
    assert "active verify rows" not in tool.apply_fused_kernels(path, config)
    assert "use_active_verify_rows" not in calls and "defer_state_updates" in calls


@pytest.mark.parametrize("drafter, cost", [({"selector_top_k": 16}, 0.045), ({"selector_top_k": 32}, 0.08)])
def test_profiles_adapt_only_where_everything_stays_on_the_gpu(tool, drafter, cost):
    def profile(name, options, **batching):
        overlay = {"model": {"decoder": {"session_options": options}}}
        return {"id": name, "overlay": {**overlay, "engine": {"dynamic_batching": batching}} if batching else overlay}

    resident = {"session.moe.offload.mode": "disabled"}
    unchanged = [
        profile("offloaded", {"session.moe.offload.mode": "static"}),
        profile("kv-offload", {**resident, "ep.cuda.dsa_kv_hot_cache_tokens": "65536"}),
        profile("unset", {}),
    ]
    profiles = [
        profile("one slot", resident, max_snapshots=2),
        profile("slots", resident, max_batch_size=4, max_scheduled_tokens=16384),
        *json.loads(json.dumps(unchanged)),
    ]
    config = {
        "model": {"dflash2": drafter},
        "engine": {"dynamic_batching": {"max_batch_size": 1}},
        "runtime_profiles": profiles,
    }
    assert tool.adapt_resident_profiles(config) == ["one slot", "slots"]
    one, several = (p["overlay"] for p in profiles[:2])
    prefill = {"chunk": 10240, "max_chunk": 10240, "min_chunk": 2048}
    assert one["model"]["qwen4_graph"] == {"prefill": prefill, "verify_row_cost": cost}
    assert several["model"]["qwen4_graph"] == {"prefill": {"max_chunk": 8192, "min_chunk": 2048}}
    batching = {**tool.SNAPSHOT_MEMORY, "max_snapshots": 2, "max_scheduled_tokens": 10240}
    assert one["engine"]["dynamic_batching"] == batching
    assert several["engine"]["dynamic_batching"] == {"max_batch_size": 4, "max_scheduled_tokens": 16384}
    assert profiles[2:] == unchanged


def _engram(package, change=""):
    """The n-gram embeddings behind a hyper connection, for two streams of 8 values."""
    for name, values in (("to_4d", [0, 0, 2, 8]), ("to_3d", [0, 0, -1]), ("last", [-1]), ("before_last", [-2])):
        package.ints(name, values)
    package.ints("sizes", [16, 8])
    package.value("divisor", 2.5)
    package.value("floor", 0.25)
    package.node("Reshape", ["streams", "to_4d"], ["streams_4d"])
    package.node("Unsqueeze", ["post_gate", "last"], ["post_gate_4d"])
    package.node("Unsqueeze", ["block", "before_last"], ["block_4d"])
    package.node("Mul", ["post_gate_4d", "block_4d"], ["gated_block"])
    package.node("Add", ["streams_4d", "gated_block"], ["x_4d"])
    package.node("Reshape", ["x_4d", "to_3d"], ["x"])
    package.node("Split", ["memory", "sizes"], ["key", "value"], axis=-1)
    for name, source in (("key", "key"), ("query", "x")):
        package.node("BranchwiseRMSNorm", [source, f"{name}_scale"], [f"{name}_n"], epsilon=1e-6, num_branches=2)
        package.node("Reshape", [f"{name}_n", "to_4d"], [f"{name}_4d"])
    package.node("Mul", ["key_4d", "query_4d"], ["product"])
    package.node("ReduceSum", ["product", "last"], ["sum"], keepdims=1)
    package.node("CastLike", ["divisor", "sum"], ["divisor_t"])
    package.node("Div", ["sum", "divisor_t"], ["score"])
    package.node("Sign", ["score"], ["sign"])
    package.node("Abs", ["score"], ["magnitude"])
    package.node("CastLike", ["floor", "score"], ["floor_t"])
    package.node("Max", ["magnitude", "floor_t"], ["clamped"])
    package.node("Sqrt", ["clamped"], ["root"])
    package.node("Mul", ["sign", "root"], ["logit"])
    package.node("Tanh" if change == "gate" else "Sigmoid", ["logit"], ["gate"])
    package.node("Unsqueeze", ["value", "before_last"], ["value_4d"])
    package.node("Mul", ["gate", "value_4d"], ["gated_4d"])
    package.node("Reshape", ["gated_4d", "to_3d"], ["gated"])
    package.node("BranchwiseRMSNorm", ["gated", "value_scale"], ["normed"], epsilon=1e-6, num_branches=2)
    package.node(
        "CausalConvWithState",
        ["normed", "conv_weight", "", "past", "tree_parent_ids"],
        ["conv", "present", "state_update.1.value"],
        activation="silu",
        channels_last=1,
        dilation=3,
        input_channel_offset=0,
        ndim=1,
        state_channels_last=0,
        state_length=9,
        state_update_capacity=8,
    )
    package.node("Add", ["gated", "conv"], ["added"])
    package.node("Add", ["x", "added"], ["y"])


def test_ngram_embeddings_become_one_operator(tool, tmp_path):
    package = _Package(tmp_path)
    _engram(package)
    model = package.model(["streams", "block", "post_gate", "memory"], ["y", "present", "state_update.1.value"])
    assert tool.fuse_engram_injection(model) == 1
    (node,) = model.graph.node
    assert node.op_type == "EngramInjection" and node.domain == "com.microsoft"
    inputs = ["streams", "block", "post_gate", "memory", "key_scale", "query_scale", "value_scale", "conv_weight"]
    assert list(node.input) == [*inputs, "past", "tree_parent_ids"]
    assert list(node.output) == ["y", "present", "state_update.1.value"]
    attributes = {a.name: helper.get_attribute_value(a) for a in node.attribute}
    assert attributes.pop("epsilon") == pytest.approx(1e-6)
    assert attributes == {
        "num_branches": 2,
        "score_divisor": 2.5,
        "score_epsilon": 0.25,
        "dilation": 3,
        "state_length": 9,
        "state_update_capacity": 8,
    }
    assert not model.graph.initializer
    assert tool.fuse_engram_injection(model) == 0


def test_other_ngram_embeddings_are_rejected(tool, tmp_path):
    package = _Package(tmp_path)
    _engram(package, "gate")
    with pytest.raises(ValueError, match="unexpected n-gram embedding"):
        tool.fuse_engram_injection(package.model(["streams"], ["y", "present"]))


def _selector(package, mapped):
    package.node("MatMulNBits", ["hidden", "head"], ["logits"])
    package.node("Cast", ["logits"], ["logits_f32"], to=TensorProto.FLOAT)
    for name, values in (("k", [16]), ("ids_shape", [-1, 7, 16]), ("starts", [0]), ("ends", [6]), ("one", [1])):
        package.ints(name, values)
    package.node("TopK", ["logits_f32", "k"], ["values", "rows"])
    if mapped:
        package.node("Gather", ["token_ids", "rows"], ["tokens"])
    package.node("Reshape", ["tokens" if mapped else "rows", "ids_shape"], ["ids"])
    package.node("Cast", ["ids"], ["draft_candidate_ids"], to=TensorProto.INT32)
    package.node("MatMul", ["hidden", "projection"], ["projected"])
    package.node("Reshape", ["projected", "ids_shape"], ["projected_4d"])
    package.node("Reshape", ["input_ids", "ids_shape"], ["blocks"])
    package.node("Slice", ["blocks", "starts", "one", "one"], ["anchor"])
    package.node("Reshape", ["anchor", "ids_shape"], ["anchor_3d"])
    package.node("Tile", ["anchor_3d", "ids_shape"], ["anchors"])
    package.node("Slice", ["ids", "starts", "ends", "one"], ["earlier"])
    package.node("Concat", ["anchors", "earlier"], ["previous"], axis=1)
    package.node("Gather", ["first_codes", "previous"], ["first"])
    package.node("Gather", ["second_codes", "ids"], ["second"])
    package.node("Mul", ["first", "projected_4d"], ["left"])
    package.node("Transpose", ["second"], ["right"], perm=[0, 1, 3, 2])
    package.node("MatMul", ["left", "right"], ["pair"])
    package.node("Cast", ["pair"], ["pair_f32"], to=TensorProto.FLOAT)
    package.node("Reshape", ["values", "ids_shape"], ["unary"])
    package.node("Reshape", ["unary", "ids_shape"], ["unary_4d"])
    package.node("Mul", ["unary_4d", "unary_scale"], ["unary_scaled"])
    package.node("Mul", ["pair_f32", "pair_scale"], ["pair_scaled"])
    package.node("Add", ["pair_scaled", "unary_scaled"], ["draft_scores"])


@pytest.mark.parametrize("mapped", [True, False])
def test_draft_selector_becomes_one_operator(tool, tmp_path, mapped):
    package = _Package(tmp_path)
    _selector(package, mapped)
    model = package.model(["hidden", "input_ids"], ["draft_candidate_ids", "draft_scores"])
    assert tool.fuse_draft_scores(model) == 1
    assert [n.op_type for n in model.graph.node] == ["MatMulNBits", "MatMul", "DraftCandidateScores"]
    node = model.graph.node[-1]
    codes = ["first_codes", "second_codes", "unary_scale", "pair_scale"]
    assert list(node.input) == ["logits", "projected", "input_ids", *codes, "token_ids" if mapped else ""]
    assert list(node.output) == ["draft_candidate_ids", "draft_scores"]
    assert {a.name: a.i for a in node.attribute} == {"top_k": 16}
    assert tool.fuse_draft_scores(model) == 0


def test_attention_projections_move_behind_the_indexer(tool, tmp_path):
    package = _Package(tmp_path)
    package.node("HyperConnectionLowRankMix", ["streams"], ["x"])
    package.dense("query", "x", 32, 4)
    package.dense("gate", "x", 32, 4)
    package.node("MatMul", ["x", "index_weight"], ["index_keys"])
    package.dense("key", "x", 32, 4)
    package.node("Cast", ["x"], ["x32"], to=TensorProto.FLOAT)
    package.node("MatMul", ["x32", "value_weight"], ["value"])
    package.node("PackedSparseAttentionIndexer", ["index_keys"], ["indices"])
    inputs = ["query", "key", "value", "", "", "", "", "indices", *[""] * 12, "gate"]
    package.node("DynamicSparseAttention", inputs, ["y"])
    model = package.model(["streams"], ["y"])
    assert tool.order_attention_projections(model) == 5
    names = ["x", "index_keys", "indices", "query", "gate", "key", "x32", "value", "y"]
    assert [node.name for node in model.graph.node] == names
    assert tool.order_attention_projections(model) == 0


@pytest.mark.parametrize(
    "problem",
    ["profile", "companion", "file", "pipeline_base", "pipeline_profile"],
)
def test_packages_that_cannot_be_rewritten_are_rejected(tool, package, problem):
    path, config, _ = package
    error, message = ValueError, "one target graph and a DFlash2 drafter"
    if problem == "profile":
        config["runtime_profiles"][0]["overlay"]["model"]["decoder"]["filename"] = "model.onnx"
    elif problem == "companion":
        (path / "target" / "decoder_64k.onnx").write_bytes((path / "target" / "decoder.onnx").read_bytes())
    elif problem == "pipeline_base":
        config["model"]["qwen4_graph"] = {"pipeline_devices": "0,1"}
        message = "split target"
    elif problem == "pipeline_profile":
        config["runtime_profiles"][0]["overlay"]["model"]["qwen4_graph"] = {"pipeline_devices": "auto"}
        message = "split target"
    else:
        # The source package may have a weight file of this name, and the export links to it.
        (path / "fused_drafter.data").write_bytes(b"source")
        error, message = FileExistsError, "fused_drafter.data"
    with pytest.raises(error, match=message):
        tool.apply_fused_kernels(path, config)
    if problem == "file":
        assert (path / "fused_drafter.data").read_bytes() == b"source"


@pytest.mark.parametrize("spec", ["", "off", "none", "single", " OFF "])
def test_disabled_pipeline_devices_is_allowed(tool, package, spec):
    path, config, _ = package
    config["model"]["qwen4_graph"] = {"pipeline_devices": spec}
    tool.apply_fused_kernels(path, config)


@pytest.mark.parametrize("complete, trees", [(True, []), (True, ["", "", "", "tree_parent_ids"]), (False, [])])
def test_mixers_defer_their_state_updates(tool, tmp_path, complete, trees):
    package = _Package(tmp_path)
    package.dense("projected", "x", 32, 4)
    package.node("MatMul", ["x", "gate_weight"], ["gates"])
    package.node(
        "GatedDeltaNetMixer",
        ["projected", "", "gates", "", "cw", "", "pc", "pr", "a", "d", "n", "state_update_capture_count", *trees],
        ["y", "nc", "nr", "state_update.0.conv_state", "state_update.0.recurrent_capsule"],
        state_update_capacity=7,
    )
    info = helper.make_tensor_value_info
    model = package.model(
        ["x", info("state_update_capture_count", TensorProto.INT32, ["batch"])],
        [
            "y",
            info("state_update.0.conv_state", BF16, ["batch", 7, 32]),
            info("state_update.0.recurrent_capsule", TensorProto.FLOAT, ["batch", 7 * 10]),
        ],
    )
    if not complete:
        # A layer that is still computed by the separate operators.
        model.graph.output.append(info("state_update.1.recurrent_capsule", TensorProto.FLOAT, ["batch", 7 * 10]))
        with pytest.raises(ValueError, match="no GatedDeltaNetMixer computes state_update.1.recurrent_capsule"):
            tool.defer_state_updates(model, 8)
        return
    assert tool.defer_state_updates(model, 8) == 1
    assert tool.order_gate_projections(model) == 1
    gate, projection, mixer = model.graph.node
    assert (gate.op_type, projection.op_type) == ("MatMul", "MatMulNBits")
    pending = [
        "pending_state_update.0.conv_state",
        "pending_state_update.0.recurrent_capsule",
        "pending_state_update_count",
    ]
    assert list(mixer.input[12:]) == pending + trees[3:]
    shapes = {v.name: tool._dims(v) for v in [*model.graph.input, *model.graph.output]}
    assert shapes[pending[0]] == shapes["state_update.0.conv_state"] == ["batch", 8, 32]
    assert shapes[pending[1]] == shapes["state_update.0.recurrent_capsule"] == ["batch", 80]
    assert shapes[pending[2]] == ["batch"]
    assert tool.defer_state_updates(model, 8) == 0
    assert tool.order_gate_projections(model) == 0
