# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Fusion of the Gated DeltaNet mixer into com.microsoft.GatedDeltaNetMixer (tools/python/qwen4/gdn_mixer.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _qwen4_tools_test_utils import load_tools

HK, HV, D, K = 2, 6, 4, 4
G = HV // HK
CONV = 2 * HK * D + HV * D
VALUE = HV * D


@pytest.fixture
def gdn_mixer():
    with load_tools("gdn_mixer") as (module,):
        yield module


def _ints(name, values):
    return numpy_helper.from_array(np.array(values, dtype=np.int64), name=name)


def _floats(name, shape, rng: np.random.Generator | None = None):
    arr = np.zeros(shape, dtype=np.float32) if rng is None else rng.standard_normal(shape).astype(np.float32) * 0.25
    return numpy_helper.from_array(arr, name=name)


def _layer_model(
    merged: bool,
    transpose: bool,
    capacity: int = 7,
    extra_core_user: bool = False,
    expose_z_rows: bool = False,
    expose_grid_shape: bool = False,
    late_z_proj: bool = False,
    rng: np.random.Generator | None = None,
    trees: tuple[str, str] = ("", ""),
):
    """One Gated DeltaNet layer as the Qwen3.8 packages export it. `trees` names the parent rows of the convolution and of
    the recurrence of a target that verifies trees."""
    inits = [
        _floats("w_conv", [CONV, 1, K], rng),
        _floats("a_log", [HV], rng),
        _floats("dt_bias", [HV], rng),
        _floats("norm_w", [D], rng),
        _ints("row_shape", [-1, D]),
        _ints("out_value_dim", [VALUE]),
    ]
    nodes = []
    if merged:
        assert not late_z_proj
        inits += [
            _floats("w_proj", [8, CONV + VALUE], rng),
            _floats("w_gates", [8, 2 * HV], rng),
            _ints("split_proj", [CONV, VALUE]),
            _ints("split_gates", [HV, HV]),
        ]
        nodes += [
            helper.make_node("MatMul", ["x", "w_proj"], ["proj"], name="proj"),
            helper.make_node("Split", ["proj", "split_proj"], ["qkv", "z"], name="split_proj", axis=-1),
            helper.make_node("MatMul", ["x", "w_gates"], ["gates"], name="gates"),
            helper.make_node("Split", ["gates", "split_gates"], ["decay", "beta"], name="split_gates", axis=-1),
        ]
    else:
        inits += [
            _floats("w_qkv", [8, CONV], rng),
            _floats("w_z", [8, VALUE], rng),
            _floats("w_decay", [8, HV], rng),
            _floats("w_beta", [8, HV], rng),
        ]
        early = ("qkv", "decay", "beta") if late_z_proj else ("qkv", "z", "decay", "beta")
        nodes += [helper.make_node("MatMul", ["x", f"w_{n}"], [n], name=n) for n in early]
    conv_outputs = ["conv_out", "present_conv"] + (["conv_update"] if capacity else [])
    gdn_outputs = ["core", "present_state"] + (["capsule"] if capacity else [])
    nodes += [
        helper.make_node(
            "CausalConvWithState",
            ["qkv", "w_conv", "", "past_conv", *([trees[0]] if trees[0] else [])],
            conv_outputs,
            name="layers.0/conv",
            domain="com.microsoft",
            activation="silu",
            channels_last=1,
            state_channels_last=0,
            state_length=4,
            state_update_capacity=capacity,
            input_channels=CONV,
            input_channel_offset=0,
        ),
        helper.make_node(
            "GatedDeltaNet",
            ["conv_out", "", "", "", "decay", "beta", "past_state", "a_log", "dt_bias"]
            + (["capture_count"] if capacity else [])
            + (["", "", "", trees[1]] if trees[1] else []),
            gdn_outputs,
            name="layers.0/GatedDeltaNet",
            domain="com.microsoft",
            update_rule="gated_delta",
            gate_activation="softplus",
            beta_activation="sigmoid",
            qk_l2_norm=1,
            scale=0.0,
            state_update_capacity=capacity,
        ),
    ]
    if transpose:
        inits.append(_ints("grid_shape", [-1, HK, G, D]))
        nodes += [
            helper.make_node("Reshape", ["core", "grid_shape"], ["core_grid"], name="grid"),
            helper.make_node("Transpose", ["core_grid"], ["core_grid_t"], name="transpose_heads", perm=[0, 2, 1, 3]),
            helper.make_node("Reshape", ["core_grid_t", "row_shape"], ["norm_in"], name="rows"),
        ]
    else:
        nodes.append(helper.make_node("Reshape", ["core", "row_shape"], ["norm_in"], name="rows"))
    if late_z_proj:
        nodes.append(helper.make_node("MatMul", ["x", "w_z"], ["z"], name="z"))
    nodes += [
        helper.make_node("Reshape", ["z", "row_shape"], ["z_rows"], name="z_rows"),
        helper.make_node(
            "GatedRMSNorm",
            ["norm_in", "norm_w", "z_rows"],
            ["norm_out"],
            name="norm",
            domain="com.microsoft",
            epsilon=1e-6,
            activation="sigmoid",
        ),
        helper.make_node("Shape", ["x"], ["x_bs"], name="x_bs", start=0, end=2),
        helper.make_node("Concat", ["x_bs", "out_value_dim"], ["out_shape"], name="out_shape_concat", axis=0),
        helper.make_node("Reshape", ["norm_out", "out_shape"], ["y"], name="out"),
    ]
    outputs = [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", "seq", VALUE])]
    for name, shape in (("present_conv", ["batch", CONV, 4]), ("present_state", ["batch", HV, D, D])):
        outputs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape))
    if capacity:
        outputs += [
            helper.make_tensor_value_info("conv_update", TensorProto.FLOAT, ["batch", capacity, CONV]),
            helper.make_tensor_value_info("capsule", TensorProto.FLOAT, ["batch", capacity * (HV + HK * D + VALUE)]),
        ]
    if extra_core_user:
        outputs.append(helper.make_tensor_value_info("core", TensorProto.FLOAT, None))
    if expose_z_rows:
        outputs.append(helper.make_tensor_value_info("z_rows", TensorProto.FLOAT, None))
    if expose_grid_shape:
        outputs.append(helper.make_tensor_value_info("grid_shape", TensorProto.INT64, [4]))
    inputs = [
        helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", "seq", 8]),
        helper.make_tensor_value_info("past_conv", TensorProto.FLOAT, ["batch", CONV, 4]),
        helper.make_tensor_value_info("past_state", TensorProto.FLOAT, ["batch", HV, D, D]),
    ]
    if capacity:
        inputs.append(helper.make_tensor_value_info("capture_count", TensorProto.INT32, ["batch"]))
    inputs += [helper.make_tensor_value_info(name, TensorProto.INT32, ["rows"]) for name in sorted(set(trees) - {""})]
    graph = helper.make_graph(nodes, "gdn_layer", inputs, outputs, inits)
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
    )


def _topologically_valid(model):
    produced = {i.name for i in model.graph.input} | {t.name for t in model.graph.initializer}
    for node in model.graph.node:
        missing = [x for x in node.input if x and x not in produced]
        assert not missing, f"{node.name} reads {missing} before they are produced"
        produced.update(o for o in node.output if o)
    assert {o.name for o in model.graph.output} <= produced


def _mixer(model):
    mixers = [n for n in model.graph.node if n.op_type == "GatedDeltaNetMixer"]
    assert len(mixers) == 1
    return mixers[0], {a.name: helper.get_attribute_value(a) for a in mixers[0].attribute}


def test_merged_projections_are_read_without_their_splits(gdn_mixer):
    model = _layer_model(merged=True, transpose=True)
    assert gdn_mixer.fuse_gated_delta_net_mixer(model) == 1
    ops = [n.op_type for n in model.graph.node]
    for gone in ("Split", "CausalConvWithState", "GatedDeltaNet", "Transpose", "GatedRMSNorm"):
        assert gone not in ops
    mixer, attrs = _mixer(model)
    assert list(mixer.input) == [
        "proj",
        "",
        "gates",
        "",
        "w_conv",
        "",
        "past_conv",
        "past_state",
        "a_log",
        "dt_bias",
        "norm_w",
        "capture_count",
    ]
    assert list(mixer.output)[1:] == ["present_conv", "present_state", "conv_update", "capsule"]
    assert attrs["transpose_value_heads"] == 1
    assert attrs["state_update_capacity"] == 7
    assert attrs["state_length"] == 4
    assert attrs["norm_activation"] == b"sigmoid"
    assert attrs["epsilon"] == pytest.approx(1e-6)
    # The norm's output keeps its name and shape, restored by a Reshape of the mixer output.
    restore = next(n for n in model.graph.node if n.output[0] == "norm_out")
    assert restore.op_type == "Reshape" and list(restore.input) == [mixer.output[0], "row_shape"]
    assert not {t.name for t in model.graph.initializer} & {"split_proj", "split_gates", "grid_shape"}
    _topologically_valid(model)


def test_separate_projections_without_capture_or_transpose(gdn_mixer):
    model = _layer_model(merged=False, transpose=False, capacity=0)
    assert gdn_mixer.fuse_gated_delta_net_mixer(model) == 1
    mixer, attrs = _mixer(model)
    assert list(mixer.input)[:4] == ["qkv", "z", "decay", "beta"]
    assert mixer.input[11] == ""
    assert list(mixer.output)[1:] == ["present_conv", "present_state"]
    assert attrs["transpose_value_heads"] == 0
    assert attrs["state_update_capacity"] == 0
    assert "MatMul" in [n.op_type for n in model.graph.node]
    _topologically_valid(model)


def test_tree_parents_reach_the_mixer(gdn_mixer):
    model = _layer_model(merged=True, transpose=False, trees=("parents", "parents"))
    assert gdn_mixer.fuse_gated_delta_net_mixer(model) == 1
    _topologically_valid(model)
    mixer = next(n for n in model.graph.node if n.op_type == "GatedDeltaNetMixer")
    assert list(mixer.input[11:]) == ["capture_count", "", "", "", "parents"]
    for trees in (("parents", ""), ("", "parents"), ("parents", "other")):
        assert gdn_mixer.fuse_gated_delta_net_mixer(_layer_model(merged=True, transpose=False, trees=trees)) == 0


def test_layers_with_other_users_of_intermediates_are_left_alone(gdn_mixer):
    model = _layer_model(merged=True, transpose=True, extra_core_user=True)
    assert gdn_mixer.fuse_gated_delta_net_mixer(model) == 0
    assert "GatedDeltaNet" in [n.op_type for n in model.graph.node]


def test_apply_to_package_replaces_every_decoder_graph(gdn_mixer, tmp_path):
    onnx.save(_layer_model(merged=True, transpose=True), str(tmp_path / "model.onnx"))
    # The variants (KV-cache type, context tiers) are fused too; a hard-linked graph is replaced, not written through.
    onnx.save(_layer_model(merged=True, transpose=True), str(tmp_path / "model_int8kv.onnx"))
    (tmp_path / "model_64k.onnx").hardlink_to(tmp_path / "model_int8kv.onnx")
    preserved_link = tmp_path / "unfused_hardlink.onnx"
    preserved_link.hardlink_to(tmp_path / "model.onnx")
    assert gdn_mixer.apply_gdn_mixer_to_package(tmp_path) == 1
    for name in ("model.onnx", "model_int8kv.onnx", "model_64k.onnx"):
        _mixer(onnx.load(str(tmp_path / name)))
    # The external hard link to the original model.onnx inode must still hold the unfused graph.
    assert "GatedDeltaNet" in [n.op_type for n in onnx.load(str(preserved_link)).graph.node]
    assert not list(tmp_path.glob("*.tmp*"))


def test_apply_to_package_cleans_up_temp_file_and_keeps_original_on_failure(gdn_mixer, tmp_path, monkeypatch):
    model_path = tmp_path / "model.onnx"
    onnx.save(_layer_model(merged=True, transpose=True), str(model_path))
    original_bytes = model_path.read_bytes()

    def _boom(self, target):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(Path, "replace", _boom)
    with pytest.raises(OSError, match="simulated replace failure"):
        gdn_mixer.apply_gdn_mixer_to_package(tmp_path)
    assert model_path.read_bytes() == original_bytes
    assert not list(tmp_path.glob("*.tmp*"))


def test_externalized_constants_resolve_relative_to_package_dir(gdn_mixer, tmp_path, monkeypatch):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    model = _layer_model(merged=True, transpose=True)
    onnx.save_model(
        model,
        str(pkg / "model.onnx"),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="weights.bin",
        size_threshold=0,
    )
    monkeypatch.chdir(other_cwd)
    # Without base_dir, externalized constants are treated as unavailable rather than raising FileNotFoundError.
    unloaded = onnx.load(str(pkg / "model.onnx"), load_external_data=False)
    assert gdn_mixer.fuse_gated_delta_net_mixer(unloaded) == 0
    # apply_gdn_mixer_to_package passes the model directory so external constants resolve from any CWD.
    assert gdn_mixer.apply_gdn_mixer_to_package(pkg) == 1
    fused = onnx.load(str(pkg / "model.onnx"), load_external_data=False)
    mixer, attrs = _mixer(fused)
    assert list(mixer.input)[:4] == ["proj", "", "gates", ""]
    assert attrs["transpose_value_heads"] == 1
    _topologically_valid(fused)


def test_rejects_stale_or_input_relative_restore_shapes(gdn_mixer):
    # Case 1: Transpose with no following Reshape leaves a stale pre-transpose shape.
    model = _layer_model(merged=False, transpose=True, capacity=0)
    nodes = list(model.graph.node)
    rows_node = next(n for n in nodes if n.name == "rows")
    norm_node = next(n for n in nodes if n.name == "norm")
    norm_node.input[0] = rows_node.input[0]
    nodes.remove(rows_node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    assert gdn_mixer.fuse_gated_delta_net_mixer(model) == 0

    # Case 2: Reshape([-1, D]) -> Reshape([0, D]) -> GatedRMSNorm uses an input-relative 0 dimension.
    model2 = _layer_model(merged=False, transpose=False, capacity=0)
    model2.graph.initializer.append(_ints("zero_row_shape", [0, D]))
    nodes2 = list(model2.graph.node)
    rows_idx = next(i for i, n in enumerate(nodes2) if n.name == "rows")
    norm_node2 = next(n for n in nodes2 if n.name == "norm")
    nodes2.insert(
        rows_idx + 1,
        helper.make_node("Reshape", ["norm_in", "zero_row_shape"], ["norm_in_rel"], name="rows_rel"),
    )
    norm_node2.input[0] = "norm_in_rel"
    del model2.graph.node[:]
    model2.graph.node.extend(nodes2)
    assert gdn_mixer.fuse_gated_delta_net_mixer(model2) == 0


def test_preserves_gate_reshape_when_exposed_as_graph_output(gdn_mixer):
    model = _layer_model(merged=True, transpose=True, expose_z_rows=True)
    assert gdn_mixer.fuse_gated_delta_net_mixer(model) == 1
    # z_rows and split_proj must stay in the graph so the exposed graph output remains valid.
    assert any(n.output[0] == "z_rows" for n in model.graph.node)
    mixer, _ = _mixer(model)
    assert list(mixer.input)[:2] == ["qkv", "z"]
    _topologically_valid(model)


def test_preserves_initializer_exposed_as_graph_output(gdn_mixer):
    model = _layer_model(merged=True, transpose=True, expose_grid_shape=True)
    assert gdn_mixer.fuse_gated_delta_net_mixer(model) == 1
    assert "grid_shape" in {t.name for t in model.graph.initializer}
    _topologically_valid(model)


def test_topologically_orders_late_gate_projection(gdn_mixer):
    model = _layer_model(merged=False, transpose=True, late_z_proj=True)
    assert gdn_mixer.fuse_gated_delta_net_mixer(model) == 1
    _mixer(model)
    _topologically_valid(model)


@pytest.mark.parametrize("merged", [True, False])
@pytest.mark.parametrize("transpose", [True, False])
@pytest.mark.parametrize(
    ("seq_len", "capacity", "capture_count"),
    [(1, 0, 0), (4, 7, 4), (8, 7, 7)],
)
def test_ort_cuda_execution_parity(gdn_mixer, merged, transpose, seq_len, capacity, capture_count):
    ort = pytest.importorskip("onnxruntime")
    if not hasattr(ort, "get_available_providers") or not hasattr(ort, "InferenceSession"):
        pytest.skip("onnxruntime package is not installed")
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        pytest.skip("CUDAExecutionProvider is not available")

    rng = np.random.default_rng(1234 + seq_len * 17 + int(merged) * 3 + int(transpose))
    original = _layer_model(merged=merged, transpose=transpose, capacity=capacity, rng=rng)
    fused = onnx.ModelProto()
    fused.CopyFrom(original)
    assert gdn_mixer.fuse_gated_delta_net_mixer(fused) == 1

    missing_op_markers = (
        "No Op registered for",
        "Could not find an implementation for",
        "is not a registered function/op",
    )

    def create_session(model):
        try:
            return ort.InferenceSession(model.SerializeToString(), providers=["CUDAExecutionProvider"])
        except Exception as exc:
            if not any(marker in str(exc) for marker in missing_op_markers):
                raise
            pytest.skip(f"Required GDN contrib ops unavailable in onnxruntime: {exc}")
            raise AssertionError("pytest.skip returned") from exc

    orig_sess = create_session(original)
    fused_sess = create_session(fused)
    if (
        "CUDAExecutionProvider" not in orig_sess.get_providers()
        or "CUDAExecutionProvider" not in fused_sess.get_providers()
    ):
        pytest.skip("CUDAExecutionProvider could not be activated")

    batch = 1
    feeds = {
        "x": rng.standard_normal((batch, seq_len, 8)).astype(np.float32) * 0.25,
        "past_conv": rng.standard_normal((batch, CONV, 4)).astype(np.float32) * 0.25,
        "past_state": rng.standard_normal((batch, HV, D, D)).astype(np.float32) * 0.25,
    }
    if capacity:
        feeds["capture_count"] = np.array([capture_count], dtype=np.int32)

    orig_outs = orig_sess.run(None, feeds)
    fused_outs = fused_sess.run(None, feeds)
    assert len(orig_outs) == len(fused_outs)
    for out_info, expected, actual in zip(original.graph.output, orig_outs, fused_outs, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-3, err_msg=f"mismatch on {out_info.name}")
