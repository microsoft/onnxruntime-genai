# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""The Qwen4 UBTree package tools (tools/python/qwen4_ubtree): input checks and the config they write."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

REPO_ROOT = Path(__file__).resolve().parents[3]
TOOLS = [REPO_ROOT / "tools" / "python" / name for name in ("qwen4_ubtree", "qwen4")]
MODULES = ("build_ubtree_package", "make_tree_target", "package_paths")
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
            "decoder": {"hidden_size": 2048, "num_hidden_layers": 40, "num_key_value_heads": 2, "head_size": 256},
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
def test_reserved_blocks_match_the_published_packages(builder, slots, blocks):
    # The Qwen4-35B-A3B packages give every slot 1024 blocks: 1028, 4106 and 8209 for 1, 4 and 8 slots.
    assert builder.reserved_drafter_blocks(_config({})["model"], {"max_batch_size": slots}) == blocks


def test_every_pool_is_cut_to_one_slot_of_its_source(builder, tmp_path):
    profiles = [
        {"max_batch_size": 8, "num_blocks": 8209},
        {"num_blocks": 2058},  # four slots of 512 blocks, from the base batch
        {"max_batch_size": 1, "num_blocks": 516},
        {"max_batch_size": 4, "num_blocks": 522},  # its budget cannot hold the base context
        {"max_scheduled_tokens": 2048},
    ]
    config = _write_config(builder, tmp_path, _config({"max_batch_size": 4, "num_blocks": 4106}, profiles))
    assert _pools(config) == [(1, 1028), (1, 1028), (None, 1028), (1, 516), (1, 522), (None, None)]


def test_a_larger_drafter_reserves_its_own_ring(builder, tmp_path):
    drafter = _dflash2(filename="ubtree.onnx", num_hidden_layers=10, sliding_window=4096, mask_token_id=7)
    config = _write_config(builder, tmp_path, _config({"max_batch_size": 1, "num_blocks": 1028}), drafter)
    assert config["model"]["dflash2"].items() >= drafter.items()
    reserved = builder.reserved_drafter_blocks(config["model"], {"max_batch_size": 1})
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


def test_external_data_stays_inside_the_package(builder, tmp_path):
    package = tmp_path / "package"
    package.mkdir()
    values = np.arange(8, dtype=np.float32)
    for folder in (tmp_path, package):
        (folder / "model.onnx.data").write_bytes(values.tobytes())
    (package / "link.data").symlink_to(tmp_path / "model.onnx.data")

    read = builder.float32_initializer(_external("model.onnx.data", offset=16), package)
    np.testing.assert_array_equal(read, values[4:])
    for location in ("../model.onnx.data", str(tmp_path / "model.onnx.data"), "link.data", ""):
        with pytest.raises(ValueError, match="must be a file inside"):
            builder.float32_initializer(_external(location), package)
    with pytest.raises(ValueError, match="exceeds"):
        builder.float32_initializer(_external("model.onnx.data", offset=20), package)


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


def _checkpoint(**fields):
    return {
        "hidden_size": 2048,
        "vocab_size": 248320,
        "sliding_window": 2048,
        "is_causal": True,
        "dflash_config": {"target_layer_ids": TAPS},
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
        with pytest.raises(SystemExit, match=problem):
            builder.check_drafter(drafter, source)


def test_fused_mixers_are_rejected(builder):
    mixer = helper.make_node("GatedDeltaNetMixer", ["x"], ["y"], name="layers.0/mixer", domain="com.microsoft")
    with pytest.raises(ValueError, match=r"layers\.0/mixer.*--gdn-mixer"):
        builder.make_tree_target.patch(_target(_opening_mixes(TAPS), [mixer]))


def test_output_with_other_target_variants_is_rejected(builder, tmp_path):
    (tmp_path / "target").mkdir()
    for name in ("model_int8kv.onnx", "ubtree.onnx"):
        (tmp_path / name).touch()
    builder.reject_stale_targets(tmp_path)
    for name in ("model_128k.onnx", "target/model_s4.onnx"):
        (tmp_path / name).touch()
    with pytest.raises(SystemExit, match=r"model_128k\.onnx, target/model_s4\.onnx"):
        builder.reject_stale_targets(tmp_path)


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
