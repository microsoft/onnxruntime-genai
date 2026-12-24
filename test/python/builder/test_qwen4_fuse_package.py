# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Graph rewrites for the fused CUDA kernels (tools/python/qwen4/fuse_package.py)."""

from __future__ import annotations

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
    with load_tools("fuse_package") as (module,):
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

    def ints(self, name, values):
        self.initializers.append(numpy_helper.from_array(np.array(values, dtype=np.int64), name=name))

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
        domain = "" if op_type in ("Split", "Reshape", "MatMul", "Identity", "Cast", "TopK") else "com.microsoft"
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
    model = package.model(["x"], ["query", "gate", "key"])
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


@pytest.mark.parametrize("bits", [8, 4])
def test_shared_expert_moves_into_qmoe(tool, tmp_path, bits):
    package = _Package(tmp_path)
    package.node("QMoE", ["x", "router", "w1", "s1", "", "w2", "s2"], ["routed"], k=8)
    package.dense("shared", "activation", HIDDEN, bits)
    package.node("GatedAdd", ["routed", "shared", "x", "gate_weight"], ["y"])
    model = package.model(["x", "router", "activation"], ["y"])
    # The operator takes INT8 weights only.
    assert tool.fuse_shared_experts(model) == (1 if bits == 8 else 0)
    if bits == 8:
        (node,) = model.graph.node
        assert node.op_type == "QMoE" and list(node.output) == ["y"] and len(node.input) == 25
        assert list(node.input[21:]) == ["activation", "shared.w", "shared.s", "gate_weight"]
        assert tool.fuse_shared_experts(model) == 0


def _quantizer(calls, wrong_checkpoint=False):
    """Stands in for the quantizer of build_package.py: every column of a weight has its own bytes."""

    def quantize(names, bits, search_scales):
        calls.append((tuple(names), bits, search_scales))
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
        (inputs, 8, False),
        (inputs, 4, True),
        (("lm_head.weight",), 8, False),
        (("lm_head.weight",), 4, True),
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


def test_weights_of_another_checkpoint_are_rejected(tool, tmp_path):
    model = _package_for_requantization(tmp_path)
    with pytest.raises(ValueError, match="not quantized from the weights of this checkpoint"):
        tool.requantize_dense_projections(model, tool._Weights(tmp_path), _quantizer([], wrong_checkpoint=True), 4)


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


def test_decay_moves_before_beta(tool, tmp_path):
    package = _Package(tmp_path)
    weight = np.arange(HIDDEN * 8, dtype=np.uint16).reshape(HIDDEN, 8)
    package.external("gate_weight", weight, BF16)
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
    got = _rows(tmp_path, model, "gate_weight", np.uint16)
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


@pytest.mark.parametrize("same", [True, False])
def test_the_drafter_reads_pooled_weights_from_the_target_file(tool, tmp_path, same):
    rng = np.random.default_rng(0)
    embedding, head = (rng.integers(0, 256, (8, 5000), dtype=np.uint8) for _ in range(2))
    (tmp_path / "model.onnx.data").write_bytes(b"\0" * 4096 + (embedding if same else embedding + 1).tobytes())
    package = _Package(tmp_path)
    package.external("embedding", embedding, TensorProto.UINT8)
    package.external("head", head, TensorProto.UINT8)
    package.node("Gather", ["embedding", "ids"], ["x"])
    package.node("MatMul", ["x", "head"], ["y"])
    model = package.model(["ids"], ["y"])
    (tmp_path / "weights.data").replace(tmp_path / "dflash2.onnx.data")
    for tensor in model.graph.initializer:
        tensor.external_data[0].value = "dflash2.onnx.data"
    (tmp_path / "dflash2.onnx").write_bytes(model.SerializeToString())
    (tmp_path / "weights_pool.txt").write_text(
        "pools 1\npool 5 2 4096 40000 2 8 5000 model.onnx.data\nsession target embedding 5\nsession dflash2 embedding 5\n"
    )
    if not same:
        with pytest.raises(ValueError, match="differs from the shared weight"):
            tool.share_pooled_drafter_weights(tmp_path)
        return
    assert tool.share_pooled_drafter_weights(tmp_path) == 1
    assert (tmp_path / "dflash2.onnx.data").read_bytes() == head.tobytes()
    result = onnx.load(tmp_path / "dflash2.onnx", load_external_data=False)
    assert {t.name: t.external_data[0].value for t in result.graph.initializer} == {
        "embedding": "model.onnx.data",
        "head": "dflash2.onnx.data",
    }
    for name, values in (("embedding", embedding), ("head", head)):
        np.testing.assert_array_equal(_rows(tmp_path, result, name, np.uint8), values)
    assert tool.share_pooled_drafter_weights(tmp_path) == 0


def test_mixers_defer_their_state_updates(tool, tmp_path):
    package = _Package(tmp_path)
    package.dense("projected", "x", 32, 4)
    package.node("MatMul", ["x", "gate_weight"], ["gates"])
    package.node(
        "GatedDeltaNetMixer",
        ["projected", "", "gates", "", "cw", "", "pc", "pr", "a", "d", "n", "state_update_capture_count"],
        ["y", "nc", "nr", "state_update.0.conv", "state_update.0.recurrent"],
        state_update_capacity=7,
    )
    info = helper.make_tensor_value_info
    model = package.model(
        ["x", info("state_update_capture_count", TensorProto.INT32, ["batch"])],
        [
            "y",
            info("state_update.0.conv", BF16, ["batch", 7, 32]),
            info("state_update.0.recurrent", TensorProto.FLOAT, ["batch", 7 * 10]),
        ],
    )
    assert tool.defer_state_updates(model) == 1
    assert tool.order_gate_projections(model) == 1
    gate, projection, mixer = model.graph.node
    assert (gate.op_type, projection.op_type) == ("MatMul", "MatMulNBits")
    pending = ["pending_state_update.0.conv", "pending_state_update.0.recurrent", "pending_state_update_count"]
    assert list(mixer.input[12:]) == pending
    shapes = {v.name: tool._dims(v) for v in [*model.graph.input, *model.graph.output]}
    assert shapes[pending[0]] == shapes["state_update.0.conv"] == ["batch", 8, 32]
    assert shapes[pending[1]] == shapes["state_update.0.recurrent"] == ["batch", 80]
    assert shapes[pending[2]] == ["batch"]
    assert tool.defer_state_updates(model) == 0
    assert tool.order_gate_projections(model) == 0
