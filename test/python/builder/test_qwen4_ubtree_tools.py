# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The Qwen4 UBTree package tools (tools/python/qwen4_ubtree): input checks, and the graphs and config they write."""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper
from onnx.reference import ReferenceEvaluator

REPO_ROOT = Path(__file__).resolve().parents[3]
TOOLS = [REPO_ROOT / "tools" / "python" / name for name in ("qwen4_ubtree", "qwen4")]
MODULES = (
    "build_ubtree_package",
    "drafter_package",
    "make_tree_target",
    "package_paths",
    "tree_package",
    "replay_package",
    "qwen4_engine_util",
)
TAPS = [19, 23, 27, 31, 35]


@pytest.fixture
def builder(monkeypatch):
    for folder in reversed(TOOLS):
        monkeypatch.syspath_prepend(str(folder))
    # --keep-source-drafter must run without the training stack.
    for name in ("torch", "safetensors", "safetensors.torch"):
        monkeypatch.setitem(sys.modules, name, None)
    for name in MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield importlib.import_module("build_ubtree_package")
    for name in MODULES:
        sys.modules.pop(name, None)


@pytest.fixture
def tree(builder):
    return sys.modules["tree_package"]


def _dflash2(**fields):
    return {
        "filename": "dflash2.onnx",
        "num_hidden_layers": 5,
        "num_key_value_heads": 2,
        "head_size": 128,
        "block_size": 8,
        "num_draft_tokens": 7,
        "selector_top_k": 16,
        "mask_token_id": 248077,
        "sliding_window": 2048,
        **fields,
    }


def _config(batching, profiles=(), **dflash2):
    """The parts of the Qwen4-35B-A3B package config the tools read."""
    return {
        "model": {
            "vocab_size": 248320,
            "decoder": {
                "filename": "model_int8kv.onnx",
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "num_key_value_heads": 2,
                "head_size": 256,
            },
            "dflash2": _dflash2(**dflash2),
        },
        "engine": {"dynamic_batching": batching},
        "runtime_profiles": [{"overlay": {"engine": {"dynamic_batching": dict(p)}}} for p in profiles],
    }


def _write_config(builder, tmp_path, config, drafter=None):
    source, out = tmp_path / "source", tmp_path / "out"
    source.mkdir()
    out.mkdir()
    (source / "genai_config.json").write_text(json.dumps(config))
    args = argparse.Namespace(tree_budget=7, supertree_width=12, sampled_proposal="greedy_path", tail_temperature=None)
    builder.write_config(source, out, drafter or {"filename": "dflash2.onnx"}, args)
    return json.loads((out / "genai_config.json").read_text())


def _pools(config):
    sections = [config, *(profile["overlay"] for profile in config["runtime_profiles"])]
    batching = [section["engine"]["dynamic_batching"] for section in sections]
    return [(b.get("max_batch_size"), b.get("num_blocks")) for b in batching]


@pytest.mark.parametrize(("slots", "blocks"), [(1, 4), (4, 10), (8, 17)])
def test_reserved_blocks_match_the_published_packages(tree, slots, blocks):
    # The Qwen4-35B-A3B packages give every slot 1024 blocks: 1028, 4106 and 8209 for 1, 4 and 8 slots.
    assert tree.reserved_drafter_blocks(_config({})["model"], {"max_batch_size": slots}) == blocks


def test_every_pool_is_cut_to_one_slot_of_its_source(builder, tmp_path):
    profiles = [
        {"max_batch_size": 8, "num_blocks": 8209},
        {"num_blocks": 2058},  # four slots of 512 blocks, from the base batch
        {"max_batch_size": 1, "num_blocks": 516},
        {"max_batch_size": 4, "num_blocks": 522},  # its budget cannot hold the base context
        {"max_scheduled_tokens": 2048},
        {"max_batch_size": 1},  # one slot already, which owned all 4102 target blocks of the base
        {"max_batch_size": 8},  # eight slots of 511 blocks: the base context fits
    ]
    config = _write_config(builder, tmp_path, _config({"max_batch_size": 4, "num_blocks": 4106}, profiles))
    assert _pools(config) == [
        (1, 1028),
        (1, 1028),
        (None, 1028),
        (1, 516),
        (1, 522),
        (None, None),
        (1, 4106),
        (1, None),
    ]


def test_every_slot_setting_of_a_config_without_dynamic_batching_is_one(builder, tmp_path):
    source = _config({})
    del source["engine"]
    source["model"]["qwen4_graph"] = {"max_batch_size": 4}
    source["search"] = {"batch_size": 4}
    config = _write_config(builder, tmp_path, source)
    assert config["model"]["qwen4_graph"]["max_batch_size"] == config["search"]["batch_size"] == 1

    # The runtime rejects a batching overlay without a base section.
    source["runtime_profiles"] = [{"id": "gpu", "overlay": {"engine": {"dynamic_batching": {"max_batch_size": 2}}}}]
    with pytest.raises(ValueError, match=r"'gpu' overlays engine\.dynamic_batching"):
        builder.configure_tree(source, tree_budget=7, supertree_width=7)


def test_every_profile_runs_the_drafter_of_the_package(builder, tmp_path):
    source = _config({"max_batch_size": 1, "num_blocks": 1028})
    source["runtime_profiles"] = [
        {"id": "a", "overlay": {"model": {"dflash2": {"filename": "dflash2.onnx"}}}},
        {"id": "b", "overlay": {"model": {"ubtree": {"filename": "dflash2_int8.onnx"}}}},
        {"id": "c", "overlay": {"model": {"decoder": {"filename": "model_int8kv.onnx"}}}},
    ]
    config = _write_config(builder, tmp_path, source, _dflash2(filename="ubtree.onnx"))
    overlays = [profile["overlay"]["model"] for profile in config["runtime_profiles"]]
    assert overlays[0]["dflash2"]["filename"] == overlays[1]["ubtree"]["filename"] == "ubtree.onnx"
    assert "dflash2" not in overlays[2]


def test_a_profile_that_only_sizes_the_kv_hot_cache_stays_valid(builder, tree, tmp_path):
    source = _config({"max_batch_size": 1, "num_blocks": 1028})
    source["model"] |= {"type": "qwen4_graph", "context_length": 262144}
    options = {tree.KV_HOT_CACHE_TOKENS: "4096"}
    eligibility = {"minimum_total_device_memory_bytes": 1}
    overlay = {"model": {"decoder": {"session_options": options}}}
    source["runtime_profiles"] = [{"id": "hot-cache", "eligibility": eligibility, "overlay": overlay}]
    config = _write_config(builder, tmp_path, source)
    overlay = config["runtime_profiles"][0]["overlay"]
    assert overlay["model"]["decoder"]["session_options"] == {tree.KV_HOT_CACHE_TOKENS: "0"}
    # The runtime rejects a profile that overrides nothing.
    pytest.importorskip("onnxruntime_genai").Config(str(tmp_path / "out"))


def test_a_larger_drafter_reserves_its_own_ring(builder, tree, tmp_path):
    drafter = _dflash2(filename="ubtree.onnx", num_hidden_layers=10, sliding_window=4096, mask_token_id=7)
    config = _write_config(builder, tmp_path, _config({"max_batch_size": 1, "num_blocks": 1028}), drafter)
    assert config["model"]["dflash2"].items() >= drafter.items()
    reserved = tree.reserved_drafter_blocks(config["model"], {"max_batch_size": 1})
    assert reserved > 4
    assert _pools(config) == [(1, 1024 + reserved)]


def test_legacy_sampling_alias_is_dropped(builder, tmp_path):
    source = _config({"max_batch_size": 1, "num_blocks": 1028}, independent_sampling=True)
    dflash2 = _write_config(builder, tmp_path, source)["model"]["dflash2"]
    assert "independent_sampling" not in dflash2
    assert dflash2["sampled_proposal"] == "greedy_path"


def _external(location, offset=0, length=16):
    tensor = TensorProto(name="weight", data_type=TensorProto.FLOAT, dims=[4])
    tensor.data_location = TensorProto.EXTERNAL
    for key, value in (("location", location), ("offset", offset), ("length", length)):
        tensor.external_data.add(key=key, value=str(value))
    return tensor


def test_external_data_stays_inside_the_package(tree, tmp_path):
    package = tmp_path / "package"
    package.mkdir()
    values = np.arange(8, dtype=np.float32)
    for folder in (tmp_path, package):
        (folder / "model.onnx.data").write_bytes(values.tobytes())
    (package / "link.data").symlink_to(tmp_path / "model.onnx.data")

    read = tree.float32_initializer(_external("model.onnx.data", offset=16), package)
    np.testing.assert_array_equal(read, values[4:])
    for location in ("../model.onnx.data", str(tmp_path / "model.onnx.data"), "link.data", ""):
        with pytest.raises(ValueError, match="must be a file inside"):
            tree.float32_initializer(_external(location), package)
    with pytest.raises(ValueError, match="exceeds"):
        tree.float32_initializer(_external("model.onnx.data", offset=20), package)


def _target(inputs, extra=()):
    nodes = [helper.make_node("Concat", list(inputs), ["aux_hidden_states"], axis=-1), *extra]
    graph = helper.make_graph(
        nodes,
        "target",
        [helper.make_tensor_value_info("position_ids", TensorProto.INT64, ["batch", "sequence_length"])],
        [helper.make_tensor_value_info("aux_hidden_states", TensorProto.BFLOAT16, None)],
    )
    return helper.make_model(graph)


def _opening_mixes(taps):
    return [f"v_model.layers.{tap + 1}.attn_hyper_connection.HyperConnectionPreMix_{tap}" for tap in taps]


def _checkpoint(feature_tap_mode=None, **fields):
    mode = {} if feature_tap_mode is None else {"feature_tap_mode": feature_tap_mode}
    return {
        "hidden_size": 2048,
        "vocab_size": 248320,
        "sliding_window": 2048,
        "is_causal": True,
        "dflash_config": {"target_layer_ids": TAPS, **mode},
        **fields,
    }


@pytest.mark.parametrize(
    ("checkpoint", "taps", "problem"),
    [
        (_checkpoint(), _opening_mixes(TAPS), None),
        (_checkpoint(is_causal=False), [f"dflash_aux_layer_{tap}_mean" for tap in TAPS], None),
        (_checkpoint(), _opening_mixes([5, 15, 25, 35, 38]), "target_layer_ids"),
        (_checkpoint(), [f"dflash_aux_layer_{tap}_mean" for tap in TAPS], "is_causal"),
        (_checkpoint(hidden_size=2560), _opening_mixes(TAPS), "hidden_size"),
        (_checkpoint(use_sliding_window=False), _opening_mixes(TAPS), "sliding attention window"),
        (_checkpoint(feature_tap_mode="attn_mix"), _opening_mixes(TAPS), None),
        (_checkpoint(feature_tap_mode="hc_mean"), _opening_mixes(TAPS), "feature_tap_mode hc_mean"),
    ],
)
def test_drafter_must_fit_the_target(builder, tmp_path, checkpoint, taps, problem):
    source, drafter = tmp_path / "source", tmp_path / "drafter"
    source.mkdir()
    drafter.mkdir()
    (drafter / "config.json").write_text(json.dumps(checkpoint))
    (source / "genai_config.json").write_text(json.dumps(_config({})))
    onnx.save(_target(taps), source / "model_int8kv.onnx")
    if problem is None:
        builder.check_drafter(drafter, source)
    else:
        with pytest.raises(ValueError, match=problem):
            builder.check_drafter(drafter, source)


def _node(op_type, name, inputs, outputs, **attributes):
    return helper.make_node(op_type, inputs, outputs, name=name, domain="com.microsoft", **attributes)


def _chain_target(epsilons=(1e-6, 1e-6), cos=("cos", "cos"), rows=7):
    """A folded chain target reduced to the nodes that tree verification touches; layers 3 and 7 have QSA indexers."""
    nodes = [
        _node(
            "GatedDeltaNet",
            "layers.0/gdn",
            ["x"],
            ["y", "", "state_update.0.recurrent_capsule"],
            state_update_capacity=rows,
        ),
        _node(
            "CausalConvWithState",
            "layers.0/conv",
            ["x", "w"],
            ["z", "", "state_update.0.conv_value"],
            state_update_capacity=rows,
        ),
        helper.make_node("Slice", ["hidden_states", "head.start", "head.end", "head.axis"], ["hidden_states.last"]),
        helper.make_node("ArgMax", ["hidden_states.last"], ["next_tokens"], axis=-1, keepdims=0),
        _node(
            "SpeculativePrefixCommit", "fold/SpeculativePrefixCommit", ["next_tokens"], ["fold.ctl_out"], head_rows=8
        ),
    ]
    inputs = [helper.make_tensor_value_info("position_ids", TensorProto.INT64, ["batch", "sequence_length"])]
    outputs = [
        helper.make_tensor_value_info("state_update.0.recurrent_capsule", TensorProto.FLOAT, ["batch", rows * 6]),
        helper.make_tensor_value_info("state_update.0.conv_value", TensorProto.BFLOAT16, ["batch", rows, 4]),
    ]
    generator = np.random.default_rng(0)
    initializers = [
        onnx.numpy_helper.from_array(generator.random((16, 4), dtype=np.float32), name) for name in {*cos, "sin"}
    ]
    initializers += [
        onnx.numpy_helper.from_array(np.array([value], dtype=np.int64), f"head.{name}")
        for name, value in (("start", -8), ("end", np.iinfo(np.int64).max), ("axis", 1))
    ]
    for layer, epsilon, table in zip((3, 7), epsilons, cos, strict=True):
        initializers.append(onnx.numpy_helper.from_array(generator.random(128, dtype=np.float32), f"knorm.{layer}"))
        nodes.append(
            _node(
                "PackedSparseAttentionIndexer",
                f"model/layers.{layer}/self_attn/indexer",
                ["qk", "", "qnorm", f"knorm.{layer}", table, "sin"],
                [f"selected.{layer}"],
                policy_mode="qsa",
                epsilon=epsilon,
                state_update_capacity=rows,
            )
        )
        inputs.append(
            helper.make_tensor_value_info(f"past_key_values.{layer}.index_key", TensorProto.FLOAT, ["batch", 8, 128])
        )
    inputs.append(helper.make_tensor_value_info("hidden_states", TensorProto.FLOAT, ["batch", "sequence_length", 4]))
    return helper.make_model(helper.make_graph(nodes, "target", inputs, outputs, initializer=initializers))


def _next_tokens(target, rows):
    """The next tokens that the LM head of ``target`` gives a run of ``rows`` rows."""
    head = helper.make_graph(
        [node for node in target.graph.node if node.op_type in ("Slice", "ArgMax")],
        "head",
        [value for value in target.graph.input if value.name == "hidden_states"],
        [helper.make_tensor_value_info("next_tokens", TensorProto.INT64, None)],
        initializer=[tensor for tensor in target.graph.initializer if tensor.name.startswith("head.")],
    )
    hidden_states = np.random.default_rng(0).random((1, rows, 4), dtype=np.float32)
    return ReferenceEvaluator(helper.make_model(head)).run(None, {"hidden_states": hidden_states})[0]


def test_a_chain_target_gains_the_tree_inputs_and_a_capture_row_per_verify_row(builder, tree, tmp_path):
    onnx.save(_chain_target(), tmp_path / "chain.onnx")
    model = builder.ir.load(tmp_path / "chain.onnx")
    builder.make_tree_target.migrate(model, tree_budget=5)
    builder.ir.save(model, tmp_path / "tree.onnx")
    target = onnx.load(tmp_path / "tree.onnx")
    assert tree.tree_rows(target) == 6
    nodes = {node.op_type: node for node in target.graph.node}
    assert nodes["GatedDeltaNet"].input[13] == nodes["CausalConvWithState"].input[4] == "tree_parent_ids"
    indexer = nodes["PackedSparseAttentionIndexer"].input
    assert (indexer[11], indexer[22]) == (nodes["Reshape"].output[0], "tree_parent_ids")
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim][1:] for v in target.graph.output}
    assert shapes == {"state_update.0.recurrent_capsule": [36], "state_update.0.conv_value": [6, 4]}
    # The runtime binds one next token per verify row to every run, also to a prompt chunk of more rows.
    assert _next_tokens(target, rows=20).shape == (1, 6)
    with pytest.raises(ValueError, match="already present"):
        builder.make_tree_target.migrate(model, tree_budget=5)

    start = next(tensor for tensor in target.graph.initializer if tensor.name == "head.start")
    start.CopyFrom(onnx.numpy_helper.from_array(np.array([-8], dtype=np.int64), start.name))
    with pytest.raises(ValueError, match="row counts are 6, 8"):
        tree.tree_rows(target)


def _without(model, op_type):
    kept = [node for node in model.graph.node if node.op_type != op_type]
    del model.graph.node[:]
    model.graph.node.extend(kept)
    return model


def _with_mixer(model):
    model.graph.node.append(_node("GatedDeltaNetMixer", "layers.1/mixer", ["x"], ["m"]))
    return model


def _with_bf16_caches(model):
    model.graph.input[1].type.tensor_type.elem_type = TensorProto.BFLOAT16
    return model


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (_with_mixer, r"layers\.1/mixer.*--gdn-mixer"),
        (_with_bf16_caches, r"past_key_values\.3\.index_key.*float32"),
        (lambda model: _without(model, "SpeculativePrefixCommit"), "no SpeculativePrefixCommit node"),
        (lambda model: _without(model, "Slice"), "needs one Slice of hidden_states"),
    ],
    ids=["fused mixer", "bfloat16 index cache", "not folded", "no LM head rows"],
)
def test_targets_that_cannot_be_migrated_are_rejected(builder, tmp_path, change, problem):
    onnx.save(change(_chain_target()), tmp_path / "chain.onnx")
    with pytest.raises(ValueError, match=problem):
        builder.make_tree_target.migrate(builder.ir.load(tmp_path / "chain.onnx"), tree_budget=7)


def test_indexers_must_share_the_constants_the_commit_uses(tree, tmp_path):
    tree.write_qsa_constants(tmp_path, tmp_path, _chain_target())
    lines = (tmp_path / "tree_qsa_constants.txt").read_text().splitlines()
    assert "epsilon 9.99999997e-07" in lines
    assert [line.split()[1] for line in lines if line.startswith("knorm")] == ["3", "7"]
    with pytest.raises(ValueError, match="layers 3 and 7 use different epsilons"):
        tree.write_qsa_constants(tmp_path, tmp_path, _chain_target(epsilons=(1e-5, 1e-6)))
    with pytest.raises(ValueError, match="layers 3 and 7 use different rotary cos tables"):
        tree.write_qsa_constants(tmp_path, tmp_path, _chain_target(cos=("cos", "cos.7")))
    # Two copies of one table are one table.
    copies = _chain_target(cos=("cos", "cos.7"))
    tables = {tensor.name: tensor for tensor in copies.graph.initializer}
    tables["cos.7"].raw_data = tables["cos"].raw_data
    tree.write_qsa_constants(tmp_path, tmp_path, copies)


def _source_package(folder):
    folder.mkdir()
    config = _config({"max_batch_size": 1, "num_blocks": 1028}, [{"max_scheduled_tokens": 2048}])
    config["runtime_profiles"][0]["overlay"]["model"] = {"decoder": {"filename": "model_128k.onnx"}}
    (folder / "genai_config.json").write_text(json.dumps(config))
    for name in ("model_int8kv.onnx", "model_128k.onnx"):
        onnx.save(_chain_target(), folder / name)
    onnx.save(_target(_opening_mixes(TAPS)), folder / "dflash2.onnx")
    for name in ("dflash2.onnx.data", "model.onnx.data", "weights_pool.txt"):
        (folder / name).write_text(name)
    return folder


def _files(folder):
    return {path.relative_to(folder).as_posix(): path.read_bytes() for path in folder.rglob("*") if path.is_file()}


def _build(builder, monkeypatch, source, out):
    argv = ["build", "--source", str(source), "--out", str(out), "--keep-source-drafter"]
    monkeypatch.setattr(sys, "argv", argv)
    builder.main()


def test_a_failed_build_leaves_the_previous_package_and_the_source_unchanged(builder, tmp_path, monkeypatch):
    source, out = _source_package(tmp_path / "source"), tmp_path / "out"
    _build(builder, monkeypatch, source, out)
    package = _files(out)
    # The chain-only variant stays behind, and its profile runs the tree target.
    assert "model_128k.onnx" not in package
    assert json.loads(package["genai_config.json"])["runtime_profiles"][0]["overlay"]["model"]["decoder"] == {
        "filename": "model_int8kv.onnx"
    }

    (source / "model.onnx.data").unlink()
    (source / "model.onnx.data").write_text("new weights")
    before = _files(source)
    with monkeypatch.context() as patch:

        def fail(_):
            raise RuntimeError("late failure")

        patch.setattr(builder, "check_tree_package", fail)
        with pytest.raises(RuntimeError, match="late failure"):
            _build(builder, patch, source, out)
    assert _files(out) == package
    assert _files(source) == before
    assert sorted(path.name for path in tmp_path.iterdir()) == ["out", "source"]

    # A tree package is a source too: the files the build writes are new ones, not links it would write through.
    _build(builder, monkeypatch, out, tmp_path / "rebuilt")
    assert _files(out) == package
    _build(builder, monkeypatch, source, out)
    assert _files(out)["model.onnx.data"] == b"new weights"


def test_every_target_the_runtime_can_select_must_use_the_constants_of_the_package(
    builder, tree, tmp_path, monkeypatch
):
    out = tmp_path / "out"
    _build(builder, monkeypatch, _source_package(tmp_path / "source"), out)

    def add_target(name, change):
        """A copy of the target whose rotary tables are ``change`` of the original ones."""
        model = onnx.load(out / "model_int8kv.onnx")
        for tensor in model.graph.initializer:
            if tensor.name in ("cos", "sin"):
                tensor.CopyFrom(onnx.numpy_helper.from_array(change(onnx.numpy_helper.to_array(tensor)), tensor.name))
        onnx.save(model, out / name)

    add_target("model_8k.onnx", lambda table: table[:8])  # the same rotation for a shorter context
    tree.check_tree_package(out)
    # No config names it: ORT_QWEN4_CONTEXT_LENGTH and a profile's context_length select it.
    add_target("model_1m.onnx", lambda table: table * 1.5)
    with pytest.raises(
        ValueError, match=r"replace 'model_int8kv\.onnx' by 'model_1m\.onnx', whose QSA indexers use other"
    ):
        tree.check_tree_package(out)


def test_a_weight_file_must_have_every_byte_a_graph_refers_to(builder, tree, tmp_path, monkeypatch):
    source, out = _source_package(tmp_path / "source"), tmp_path / "out"
    target = _chain_target()
    target.graph.initializer.append(_external("model.onnx.data", offset=16))
    onnx.save(target, source / "model_int8kv.onnx")
    (source / "model.onnx.data").write_bytes(bytes(32))
    _build(builder, monkeypatch, source, out)
    package = _files(out)
    (source / "model.onnx.data").unlink()
    (source / "model.onnx.data").write_bytes(bytes(31))
    with pytest.raises(ValueError, match=r"model_int8kv\.onnx.* range exceeds 'model\.onnx\.data'"):
        _build(builder, monkeypatch, source, out)
    assert _files(out) == package


def test_the_drafter_the_config_names_is_kept_with_all_its_weight_files(builder, tmp_path, monkeypatch):
    source, out = _source_package(tmp_path / "source"), tmp_path / "out"
    config = json.loads((source / "genai_config.json").read_text())
    config["model"]["dflash2"]["filename"] = "ubtree.onnx"
    (source / "genai_config.json").write_text(json.dumps(config))
    for name in ("dflash2.onnx", "dflash2.onnx.data", "model.onnx.data"):
        (source / name).unlink()
    own = ("ubtree.onnx.data", "fused_drafter.data")
    for graph, locations in (("model_int8kv.onnx", ["model.onnx.data"]), ("ubtree.onnx", ["model.onnx.data", *own])):
        model = _chain_target() if graph == "model_int8kv.onnx" else _target(_opening_mixes(TAPS))
        for location in locations:
            (source / location).write_bytes(location.ljust(16).encode())
            model.graph.initializer.append(_external(location))
        onnx.save(model, source / graph)
    _build(builder, monkeypatch, source, out)
    package = _files(out)
    assert json.loads(package["genai_config.json"])["model"]["dflash2"]["filename"] == "ubtree.onnx"
    for name in ("ubtree.onnx", "model.onnx.data", *own):
        assert package[name] == (source / name).read_bytes()

    # A trained drafter replaces it, with the weights that no other graph needs.
    trained = tmp_path / "trained"
    trained.mkdir()
    builder.link_unchanged(source, trained)
    assert (trained / "model.onnx.data").exists()
    assert not any((trained / name).exists() for name in ("ubtree.onnx", *own))


def test_a_folder_that_is_no_package_is_not_replaced(builder, tmp_path, monkeypatch, capsys):
    source, out = _source_package(tmp_path / "source"), tmp_path / "out"
    out.mkdir()
    (out / "notes.txt").write_text("keep")
    with pytest.raises(SystemExit):
        _build(builder, monkeypatch, source, out)
    assert "is not a model package" in capsys.readouterr().err
    assert _files(out) == {"notes.txt": b"keep"}


def test_an_int4_head_needs_no_int8_head_of_the_target(builder, tmp_path):
    def shared(name):
        tensor = _external("model.onnx.data")
        tensor.name = name
        return tensor

    target = _target(_opening_mixes(TAPS))
    embedding = ("model.embed_tokens.weight", "model.embed_tokens.weight.row_scales")
    target.graph.initializer.extend(shared(name) for name in embedding)
    onnx.save(target, tmp_path / "model_int8kv.onnx")
    onnx.save(_target(_opening_mixes(TAPS)), tmp_path / "drafter.onnx")
    (tmp_path / "genai_config.json").write_text(json.dumps(_config({}, filename="drafter.onnx")))
    assert set(builder.shared_locations(tmp_path, lm_head_bits=4)) == set(embedding)
    with pytest.raises(ValueError, match=r"lm_head\.weight_t\.qweight"):
        builder.shared_locations(tmp_path, lm_head_bits=8)


@pytest.mark.parametrize(
    ("trained", "embedding", "problem"),
    [
        ({"block_size": 16}, "model.onnx.data", None),
        ({"block_size": 8}, "model.onnx.data", None),
        ({"block_size": 16, "is_causal": False}, "model.onnx.data", "blocks of 16 rows cannot draft blocks of 8"),
        ({"block_size": 4}, "model.onnx.data", "blocks of 4 rows cannot draft blocks of 8"),
        ({"block_size": 16}, "dflash2.onnx.data", "before its kernels were fused"),
    ],
)
def test_another_drafter_keeps_the_drafts_per_step_and_the_source(
    builder, tmp_path, monkeypatch, trained, embedding, problem
):
    @dataclasses.dataclass
    class Arch:
        block_size: int
        is_causal: bool = True
        num_draft_tokens: int = 15
        selector_top_k: int = 32
        num_hidden_layers: int = 6
        num_key_value_heads: int = 2
        head_dim: int = 128
        mask_token_id: int = 7
        sliding_window: int = 1024

        @classmethod
        def from_hf_dir(cls, folder):
            return cls(**trained)

    def export(checkpoint, out, shared, quantize, **options):
        for name in ("dflash2.onnx", "dflash2.onnx.data"):
            (out / name).write_bytes(b"new")
        exported.update(options, shared=sorted(shared))

    package = sys.modules["drafter_package"]
    monkeypatch.setitem(
        sys.modules, "graph_builder", types.SimpleNamespace(DFlashArchSpec=Arch, build_dflash2_from_hf=export)
    )
    source, out, checkpoint, exported = tmp_path / "source", tmp_path / "out", tmp_path / "checkpoint", {}
    for folder in (source, out, checkpoint):
        folder.mkdir()
    names = ["model.embed_tokens.weight", "model.embed_tokens.weight.row_scales"]
    target, drafter = _target(_opening_mixes(TAPS)), _target(_opening_mixes(TAPS))
    for name, location in [(n, embedding) for n in names] + [(n, "dflash2.onnx.data") for n in package.INT4_LM_HEAD]:
        tensor = _external(location)
        tensor.name = name
        drafter.graph.initializer.append(tensor)
    drafter.graph.initializer.append(TensorProto(name="dflash2.cos_cache", data_type=TensorProto.FLOAT, dims=[300, 64]))
    onnx.save(target, source / "model_int8kv.onnx")
    onnx.save(drafter, source / "dflash2.onnx")
    (source / "dflash2.onnx.data").write_bytes(b"old" * 8)
    (checkpoint / "config.json").write_text(json.dumps(_checkpoint()))
    config = _config({})
    (source / "genai_config.json").write_text(json.dumps(config))
    before = _files(source)
    for name in before:
        os.link(source / name, out / name)

    if problem is not None:
        with pytest.raises(ValueError, match=problem):
            package.replace_drafter(source, out, config, checkpoint, None)
        assert _files(out) == before
        return
    package.replace_drafter(source, out, config, checkpoint, None)
    assert _files(source) == before
    assert (out / "dflash2.onnx").read_bytes() == (out / "dflash2.onnx.data").read_bytes() == b"new"
    arch = exported["dflash_arch"]
    assert (arch.block_size, arch.num_draft_tokens, arch.selector_top_k) == (8, 7, 32)
    assert (exported["max_position"], exported["shared"]) == (300, names)
    assert exported["int4_lm_head"] == {n: ((b"old" * 8)[:16], TensorProto.FLOAT, [4]) for n in package.INT4_LM_HEAD}
    changed = {"num_hidden_layers": 6, "selector_top_k": 32, "mask_token_id": 7, "sliding_window": 1024}
    assert config["model"]["dflash2"] == _dflash2(**changed)


@pytest.fixture
def replay(builder, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime_genai", types.ModuleType("onnxruntime_genai"))
    return importlib.import_module("replay_package")


def test_a_resumed_replay_covers_the_saved_requests_of_the_same_run_only(replay, tmp_path):
    out = tmp_path / "out.jsonl"
    protocol = {"seed": 1, "temperature": 1.0}
    assert replay.saved_records(out, protocol) == []
    saved = {"id": "a", "output_ids": [1, 2, 3, 4, 5], "rounds": 2, "decode_seconds": 2.0}
    out.write_text(json.dumps(saved) + "\n")
    assert replay.saved_records(out, protocol) == [saved]

    new = {"id": "b", "output_ids": [1, 2, 3], "rounds": 2, "decode_seconds": 1.0}
    assert replay.summarize([saved, new], resumed=1) == {"requests": 2, "resumed": 1, "al": 2.0, "decode_tps": 2.0}
    assert replay.summarize([saved], resumed=1)["decode_tps"] == 2.0

    with pytest.raises(SystemExit, match=r"another run \(seed differ\)"):
        replay.saved_records(out, {**protocol, "seed": 2})
    out.with_suffix(".protocol.json").unlink()
    with pytest.raises(SystemExit, match="another run"):
        replay.saved_records(out, protocol)


@pytest.mark.parametrize(
    "option", [["--selector-top-k", "32"], ["--draft-block", "4"], ["--lm-head-bits", "8"]], ids=lambda o: o[0]
)
def test_keep_source_drafter_rejects_trained_drafter_options(builder, tmp_path, monkeypatch, capsys, option):
    out = tmp_path / "out"
    argv = ["build", "--source", str(tmp_path), "--out", str(out), "--keep-source-drafter", *option]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        builder.main()
    assert option[0] in capsys.readouterr().err
    assert not out.exists()
