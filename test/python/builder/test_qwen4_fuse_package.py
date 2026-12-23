# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Graph rewrites for the fused CUDA kernels (tools/python/qwen4/fuse_package.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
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
        domain = "" if op_type in ("Split", "Reshape", "MatMul", "Identity") else "com.microsoft"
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
