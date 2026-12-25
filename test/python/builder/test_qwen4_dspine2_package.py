# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Unit tests for ``tools/python/qwen4/build_dspine2_package.py``.

The widened ``aux_hidden_states`` output of the target graph has to reproduce the layout that the drafter reads
(``dspine2_onnx.pack_aux_rows``); the tests run the block-id subgraph with the ONNX reference evaluator against it and check
the structural discovery, the widening, the config and the package assembly on a synthetic package.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
from _qwen4_tools_test_utils import load_tools
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

SELECTION_WIDTH = 2051  # 2048 selected tokens (512 blocks of 4) + 3 tail tokens
ROWS = 8


@pytest.fixture(scope="module")
def tools():
    with load_tools("build_dspine2_package", "dspine2_onnx") as (builder, drafter):
        yield builder, drafter


def selections(rng, valid_blocks, context):
    """Packed QSA selections ``[rows, 2051]``: the tokens of the selected blocks in score order, 3 tail tokens, -1 padding."""
    out = np.full((len(valid_blocks), SELECTION_WIDTH), -1, dtype=np.int32)
    for row, count in enumerate(valid_blocks):
        blocks = rng.choice(context // 4, size=count, replace=False)
        tokens = (blocks[:, None] * 4 + np.arange(4)).reshape(-1)
        out[row, : tokens.size] = tokens
        out[row, 2048:] = context + np.arange(3)
    return out


def test_block_id_columns_match_pack_aux_rows(tools):
    builder, drafter = tools
    names = [f"selection_{i}" for i in range(len(builder.QSA_LAYERS))]
    nodes, initializers, output = builder.block_id_subgraph(names, "reference")
    graph = helper.make_graph(
        nodes,
        "block_ids",
        [helper.make_tensor_value_info(n, TensorProto.INT32, ["tokens", SELECTION_WIDTH]) for n in names]
        + [helper.make_tensor_value_info("reference", TensorProto.FLOAT, ["batch", "sequence", 2048])],
        [helper.make_tensor_value_info(output, TensorProto.BFLOAT16, ["batch", "sequence", 5120])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    onnx.checker.check_model(model)

    rng = np.random.default_rng(0)
    taps, h_prev = torch.zeros(1, 7, 2048, dtype=torch.bfloat16), torch.zeros(1, 2048, dtype=torch.bfloat16)
    # 262,143 tokens: the largest block id + 1 (65,536) needs hi = 256, the last exact bf16 integer
    for context, valid in ((9000, [512] * ROWS), (262143, [512, 300, 1, 0, 7, 512, 64, 5]), (40, [10] * ROWS)):
        feeds = {n: selections(rng, valid, context) for n in names}
        feeds["reference"] = np.zeros((1, ROWS, 2048), dtype=np.float32)
        got = ReferenceEvaluator(model).run(None, feeds)[0].astype(np.float32)
        assert got.shape == (1, ROWS, 5120)
        for row in range(ROWS):
            first = [feeds[n][row, 0:2048:4].astype(np.int64) for n in names]
            groups = torch.from_numpy(np.stack([np.where(f < 0, -1, f // 4) for f in first]))
            expected = drafter.pack_aux_rows(taps, h_prev, groups)[0, builder.BLOCK_ID_COL :].float().numpy()
            np.testing.assert_array_equal(got[0, row], expected)


def synthetic_target(width: int = 10240) -> onnx.ModelProto:
    """A structural stand-in for ``model_int8kv.onnx``: the nodes and names ``discover_taps`` looks at, no real math."""
    nodes, inputs, initializers = [], [], []
    bf16 = TensorProto.BFLOAT16

    def tensor(name, dtype=bf16, shape=("batch", "sequence", 2048)):
        return helper.make_tensor_value_info(name, dtype, list(shape))

    def tap(layer, suffix):
        name = f"v_model.layers.{layer}.attn_hyper_connection.HyperConnectionPreMix_{suffix}"
        inputs.append(tensor(f"stream_{layer}"))
        nodes.append(helper.make_node("Identity", [f"stream_{layer}"], [name], name=f"mix_{layer}"))
        return name

    features = [tap(layer, 100 + layer) for layer in (20, 24, 28, 32, 36)]
    for layer in (34, 38):
        tap(layer, 100 + layer)
    inputs.append(tensor("final_stream"))
    h_prev = "v_model.hyper_connection_mixer.HyperConnectionPreMix_999"
    nodes.append(
        helper.make_node("HyperConnectionLowRankMix", ["final_stream"], [h_prev], name="final_mix", domain="com.microsoft")
    )
    nodes.append(helper.make_node("Identity", [h_prev], ["logits"], name="lm_head"))
    for layer in (23, 27, 31, 35, 39):
        inputs.append(tensor(f"past_key_values.{layer}.key", TensorProto.INT8, ("batch", 2, "kv_capacity", 256)))
        selection = f"v_model.layers.{layer}.self_attn.indexer.SparseAttentionIndexer_{layer}_0"
        nodes.append(
            helper.make_node(
                "PackedSparseAttentionIndexer",
                ["final_stream"],
                [selection],
                name=f"indexer_{layer}",
                domain="com.microsoft",
                policy_mode="qsa",
                compress_ratio=4,
                token_budget=2048,
            )
        )
        scales = []
        for kind in ("key", "value"):
            name = f"node_GuardedDSA_{layer}.kv_int8.{kind}_scale"
            initializers.append(numpy_helper.from_array(np.full(512, layer, dtype=np.float32), name))
            scales.append(name)
        attention_inputs = [""] * 20
        attention_inputs[3], attention_inputs[7] = f"past_key_values.{layer}.key", selection
        attention_inputs[18], attention_inputs[19] = scales
        nodes.append(
            helper.make_node(
                "DynamicSparseAttention", attention_inputs, [f"attention_{layer}"], name=f"attention_{layer}", domain="com.microsoft"
            )
        )
    nodes.append(helper.make_node("Concat", features, ["aux_hidden_states"], name="dflash_aux/Concat", axis=-1))
    graph = helper.make_graph(
        nodes,
        "target",
        inputs,
        [tensor("aux_hidden_states", shape=("batch", "sequence_length", width)), tensor("logits", shape=("batch", "sequence", 8))],
        initializer=initializers,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)])


def test_discover_taps_and_widen(tools):
    builder, _ = tools
    model = synthetic_target()
    taps = builder.discover_taps(model)
    assert [builder.tap_layer(n) for n in taps.features] == [20, 24, 28, 32, 36]
    assert [builder.tap_layer(n) for n in taps.gdn] == [34, 38]
    assert taps.h_prev == "v_model.hyper_connection_mixer.HyperConnectionPreMix_999"
    assert [s.split(".")[2] for s in taps.selections] == ["23", "27", "31", "35", "39"]
    assert float(taps.kv_scales[27][1][0]) == 27.0

    builder.widen_aux_output(model, taps)
    builder.check_topological_order(model)
    final = next(n for n in model.graph.node if "aux_hidden_states" in n.output)
    assert len(final.input) == 5 + 2 + 1 + 1 and final.input[7] == taps.h_prev
    assert model.graph.node[-1].output[0] == "aux_hidden_states"
    shape = model.graph.output[0].type.tensor_type.shape.dim
    assert shape[-1].dim_value == builder.AUX_WIDTH == 21504
    assert shape[-2].dim_param == "aux_rows"


@pytest.mark.parametrize("rows", [20, 8, 5])
def test_widened_aux_output_keeps_the_last_verify_rows(tools, rows):
    """A run of S rows emits min(S, 8) aux rows: the taps and block ids are cut to the rows that h_prev already has."""
    import ml_dtypes

    builder, drafter = tools
    model = synthetic_target()
    taps = builder.discover_taps(model)
    builder.widen_aux_output(model, taps)
    kept = min(rows, builder.VERIFY_ROWS)

    # the nodes of the widening only; the stand-in graph around them is not executable
    nodes = [n for n in model.graph.node if n.name.startswith(builder.PREFIX) or n.output[0] == "aux_hidden_states"]
    produced = {out for n in nodes for out in n.output}
    wanted = [name for n in nodes for name in n.input if name and name not in produced]
    initializers = [i for i in model.graph.initializer if i.name in wanted]
    sources = [name for name in dict.fromkeys(wanted) if name not in {i.name for i in initializers}]
    bf16 = TensorProto.BFLOAT16
    graph_inputs = [
        helper.make_tensor_value_info(name, TensorProto.INT32, ["rows", SELECTION_WIDTH])
        if name in taps.selections
        else helper.make_tensor_value_info(name, bf16, [1, "kept" if name == taps.h_prev else "rows", 2048])
        for name in sources
    ]
    graph = helper.make_graph(
        nodes, "aux", graph_inputs, [helper.make_tensor_value_info("aux_hidden_states", bf16, [1, "kept", builder.AUX_WIDTH])],
        initializer=initializers,
    )
    sub = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    sub.ir_version = 10

    rng = np.random.default_rng(rows)
    feeds = {}
    for name in sources:
        if name in taps.selections:
            feeds[name] = selections(rng, [512] * rows, 9000)
        else:
            count = kept if name == taps.h_prev else rows
            feeds[name] = rng.standard_normal((1, count, 2048)).astype(np.float32).astype(ml_dtypes.bfloat16)
    got = ReferenceEvaluator(sub).run(None, feeds)[0].astype(np.float32)
    assert got.shape == (1, kept, builder.AUX_WIDTH)

    def last_rows(names):
        return np.concatenate([feeds[name][0, -kept:].astype(np.float32) for name in names], axis=-1)

    for names, start in ((taps.features, 0), (taps.gdn, builder.GDN_COL), ([taps.h_prev], builder.H_PREV_COL)):
        expected = last_rows(names)
        np.testing.assert_array_equal(got[0, :, start : start + expected.shape[1]], expected)
    zeros = torch.zeros(1, 7, 2048, dtype=torch.bfloat16), torch.zeros(1, 2048, dtype=torch.bfloat16)
    for row in range(kept):
        source_row = rows - kept + row
        first = [feeds[name][source_row, 0:2048:4].astype(np.int64) for name in taps.selections]
        groups = torch.from_numpy(np.stack([np.where(f < 0, -1, f // 4) for f in first]))
        expected = drafter.pack_aux_rows(*zeros, groups)[0, builder.BLOCK_ID_COL :].float().numpy()
        np.testing.assert_array_equal(got[0, row, builder.BLOCK_ID_COL :], expected)


def test_discover_taps_rejects_other_targets(tools):
    builder, _ = tools
    model = synthetic_target()
    next(n for n in model.graph.node if n.name == "dflash_aux/Concat").input.pop()
    with pytest.raises(ValueError, match="concatenates the taps of layers"):
        builder.discover_taps(model)

    model = synthetic_target()
    indexer = next(n for n in model.graph.node if n.op_type == "PackedSparseAttentionIndexer")
    next(a for a in indexer.attribute if a.name == "policy_mode").s = b"dsa"
    with pytest.raises(ValueError, match="is not QSA 4 / 2048"):
        builder.discover_taps(model)

    model = synthetic_target()
    next(n for n in model.graph.node if n.name == "lm_head").input[0] = "final_stream"
    with pytest.raises(ValueError, match="final hyper-connection mix"):
        builder.discover_taps(model)


SOURCE_CONFIG = {
    "model": {
        "type": "qwen4_graph",
        "decoder": {"filename": "model_int8kv.onnx", "session_options": {"provider_options": [{"cuda": {"enable_cuda_graph": "1"}}]}},
        "dflash2": {"filename": "dflash2.onnx", "session_options": {"provider_options": [{"cuda": {"enable_cuda_graph": "1"}}]}},
        "qwen4_graph": {"ple_table": "ple_table.txt"},
    },
    "engine": {"dynamic_batching": {"max_batch_size": 1, "num_blocks": 1028, "max_scheduled_tokens": 8192}},
    "runtime_profiles": [
        {"id": "big", "overlay": {"engine": {"dynamic_batching": {"num_blocks": 8209, "max_batch_size": 8, "max_scheduled_tokens": 8192}}}},
        {"id": "only_blocks", "overlay": {"engine": {"dynamic_batching": {"num_blocks": 516}}}},
        {"id": "decoder", "overlay": {"model": {"decoder": {"filename": "x.onnx"}}}},
    ],
}

POOL = "qwen38_weights_pool 1\npool 0 1 0 8 2 1 1 f\nsession target a 0\nsession dflash2 a 0\nsession target b 1\nsession dflash2 b 1\n"


def test_config_and_weights_pool(tools):
    builder, _ = tools
    config = builder.dspine2_config(SOURCE_CONFIG)
    model = config["model"]
    assert "dflash2" not in model
    assert model["dspine2"]["filename"] == "dspine2.onnx"
    assert model["dspine2"]["session_options"] == SOURCE_CONFIG["model"]["dflash2"]["session_options"]
    assert (model["dspine2"]["block_size"], model["dspine2"]["num_draft_tokens"], model["dspine2"]["selector_top_k"]) == (8, 7, 1)
    assert model["dspine2"]["main_aux_hidden_states"] == "aux_hidden_states"
    profiles = {p["id"]: p["overlay"] for p in config["runtime_profiles"]}
    assert profiles["big"]["engine"]["dynamic_batching"] == {"max_scheduled_tokens": 8192}
    assert "engine" not in profiles["only_blocks"]
    assert profiles["decoder"] == {"model": {"decoder": {"filename": "x.onnx"}}}
    assert config["engine"] == SOURCE_CONFIG["engine"]
    assert SOURCE_CONFIG["model"]["dflash2"]["filename"] == "dflash2.onnx"  # the source is not modified

    wide = json.loads(json.dumps(SOURCE_CONFIG))
    wide["engine"]["dynamic_batching"]["max_batch_size"] = 4
    with pytest.raises(ValueError, match="more than one request slot"):
        builder.dspine2_config(wide)

    assert builder.dspine2_weights_pool(POOL) == (
        "qwen38_weights_pool 1\npool 0 1 0 8 2 1 1 f\nsession target a 0\nsession target b 1\n"
    )


def write_drafter_export(folder: Path, builder, weight: torch.Tensor | None = None) -> None:
    """A drafter with the right inputs: an Identity, or with ``weight`` [N, K] (BF16) a BF16 Gemm by ``lm_head_w``."""

    names = ["aux_hidden_states", "num_rows", "anchor_token", "committed_length", "gdn_hist", "gdn_hist_valid"]
    names += [f"{kind}_{layer}" for layer in builder.QSA_LAYERS for kind in ("key", "value")]
    names += [f"gdn_state_{layer}" for layer in builder.GDN_LAYERS]
    folder.mkdir()
    if weight is None:
        graph = helper.make_graph(
            [helper.make_node("Identity", [names[0]], ["draft_candidate_ids"])],
            "drafter",
            [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1]) for n in names],
            [helper.make_tensor_value_info("draft_candidate_ids", TensorProto.FLOAT, [1])],
        )
        onnx.save(helper.make_model(graph), str(folder / "dspine2.onnx"))
        (folder / "dspine2.onnx.data").write_bytes(b"drafter weights")
        return
    bf16 = TensorProto.BFLOAT16
    raw = weight.view(torch.int16).numpy().tobytes()
    graph = helper.make_graph(
        [helper.make_node("Gemm", [names[0], "lm_head_w"], ["draft_candidate_ids"], transB=1)],
        "drafter",
        [helper.make_tensor_value_info(n, bf16 if n == names[0] else TensorProto.FLOAT, [8, weight.shape[1]] if n == names[0] else [1]) for n in names],
        [helper.make_tensor_value_info("draft_candidate_ids", bf16, [8, weight.shape[0]])],
        [helper.make_tensor("lm_head_w", bf16, list(weight.shape), raw, raw=True)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    onnx.save(model, str(folder / "dspine2.onnx"), save_as_external_data=True, all_tensors_to_one_file=True, location="dspine2.onnx.data", size_threshold=0)


def test_build_links_the_target_and_replaces_only_the_changed_files(tools, tmp_path):
    builder, _ = tools
    source = tmp_path / "source"
    source.mkdir()
    external = numpy_helper.from_array(np.zeros(4, dtype=np.float32), "weight")
    onnx.external_data_helper.set_external_data(external, "model.onnx.data", offset=0, length=16)
    external.ClearField("raw_data")
    model = synthetic_target()
    model.graph.initializer.append(external)
    onnx.save(model, str(source / "model_int8kv.onnx"))
    (source / "model.onnx.data").write_bytes(b"x" * 16)
    (source / "tokenizer.json").write_text("{}")
    (source / "dflash2.onnx").write_bytes(b"old drafter")
    (source / "dflash2.onnx.data").write_bytes(b"old drafter data")
    (source / "README.md").write_text("old readme")
    (source / "genai_config.json").write_text(json.dumps(SOURCE_CONFIG))
    (source / "weights_pool.txt").write_text(POOL)
    (source / ".cache").mkdir()
    source_graph = (source / "model_int8kv.onnx").read_bytes()
    write_drafter_export(tmp_path / "export", builder)

    out, notes = tmp_path / "package", tmp_path / "notes"
    args = argparse.Namespace(
        source=source,
        out=out,
        drafter=tmp_path / "hf_drafter",
        target_hf=tmp_path / "hf_target",
        device="cpu",
        capacity=4096,
        vocab_topk="tencent",
        reuse_drafter=tmp_path / "export",
        notes_dir=notes,
        quant="none",
        quant_method="mse",
        tree_temperature=0.0,
        fused="none",
        custom_ops_lib=None,
    )
    builder.build(args)

    assert sorted(p.name for p in out.iterdir()) == [
        "dspine2.onnx",
        "dspine2.onnx.data",
        "genai_config.json",
        "model.onnx.data",
        "model_int8kv.onnx",
        "tokenizer.json",
        "weights_pool.txt",
    ]
    assert os.path.samestat(os.stat(out / "model.onnx.data"), os.stat(source / "model.onnx.data"))
    assert os.path.samestat(os.stat(out / "tokenizer.json"), os.stat(source / "tokenizer.json"))
    assert (source / "model_int8kv.onnx").read_bytes() == source_graph
    assert (source / "dflash2.onnx").read_bytes() == b"old drafter"

    widened = onnx.load(str(out / "model_int8kv.onnx"), load_external_data=False)
    assert widened.graph.output[0].type.tensor_type.shape.dim[-1].dim_value == builder.AUX_WIDTH
    reference = next(i for i in widened.graph.initializer if i.name == "weight")
    assert reference.data_location == TensorProto.EXTERNAL
    assert {e.key: e.value for e in reference.external_data}["location"] == "model.onnx.data"

    assert (out / "weights_pool.txt").read_text() == builder.dspine2_weights_pool(POOL)
    config = json.loads((out / "genai_config.json").read_text())
    assert "dspine2" in config["model"] and "dflash2" not in config["model"]
    assert json.loads((notes / "genai_config.json").read_text()) == config
    assert json.loads((notes / "build_recipe.json").read_text())["aux_width"] == builder.AUX_WIDTH
    assert "model.dspine2" in (notes / "README.md").read_text()


def test_build_refuses_a_drafter_with_other_inputs(tools, tmp_path):
    builder, _ = tools
    source = tmp_path / "source"
    source.mkdir()
    onnx.save(synthetic_target(), str(source / "model_int8kv.onnx"))
    (source / "genai_config.json").write_text(json.dumps(SOURCE_CONFIG))
    (source / "weights_pool.txt").write_text(POOL)
    write_drafter_export(tmp_path / "export", builder)
    stale = onnx.load(str(tmp_path / "export" / "dspine2.onnx"))
    stale.graph.input.pop()
    onnx.save(stale, str(tmp_path / "export" / "dspine2.onnx"))
    out = tmp_path / "package"
    args = argparse.Namespace(
        source=source,
        out=out,
        drafter=tmp_path / "d",
        target_hf=tmp_path / "t",
        device="cpu",
        capacity=4096,
        vocab_topk="tencent",
        reuse_drafter=tmp_path / "export",
        notes_dir=None,
        quant="none",
        quant_method="mse",
        tree_temperature=0.0,
        fused="none",
        custom_ops_lib=None,
    )
    with pytest.raises(ValueError, match="unexpected drafter inputs"):
        builder.build(args)
    assert not out.exists()
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []


def test_build_quantizes_the_drafter_and_leaves_the_reused_export_alone(tools, tmp_path):
    pytest.importorskip("onnx_ir")
    builder, _ = tools
    source = tmp_path / "source"
    source.mkdir()
    onnx.save(synthetic_target(), str(source / "model_int8kv.onnx"))
    (source / "genai_config.json").write_text(json.dumps(SOURCE_CONFIG))
    (source / "weights_pool.txt").write_text(POOL)
    torch.manual_seed(0)
    write_drafter_export(tmp_path / "export", builder, torch.randn(64, 64).bfloat16())
    exported = {name: (tmp_path / "export" / name).read_bytes() for name in ("dspine2.onnx", "dspine2.onnx.data")}

    out, notes = tmp_path / "package", tmp_path / "notes"
    args = argparse.Namespace(
        source=source,
        out=out,
        drafter=tmp_path / "d",
        target_hf=tmp_path / "t",
        device="cpu",
        capacity=4096,
        vocab_topk="tencent",
        reuse_drafter=tmp_path / "export",
        notes_dir=notes,
        quant="p1",
        quant_method="mse",
        tree_temperature=0.0,
        fused="none",
        custom_ops_lib=None,
    )
    builder.build(args)

    drafter = onnx.load(str(out / "dspine2.onnx"), load_external_data=False)
    assert [(n.op_type, n.domain) for n in drafter.graph.node] == [("MatMulNBits", "com.microsoft")]
    assert (out / "dspine2.onnx.data").stat().st_size < len(exported["dspine2.onnx.data"])  # 4 bits instead of 16 per weight
    assert not (out / "quantized").exists()
    assert {name: (tmp_path / "export" / name).read_bytes() for name in exported} == exported
    recipe = json.loads((notes / "build_recipe.json").read_text())
    assert [(w["name"], w["bits"]) for w in recipe["quantization"]["weights"]] == [("lm_head_w", 4)]
    assert "prepacked INT4/INT8 `MatMulNBits`" in (notes / "README.md").read_text()


def test_fused_aux_output_is_one_node_over_the_same_taps(tools):
    builder, _ = tools
    model = synthetic_target()
    taps = builder.discover_taps(model)
    builder.widen_aux_output(model, taps, fused=True)
    builder.check_topological_order(model)
    node = next(n for n in model.graph.node if "aux_hidden_states" in n.output)
    assert (node.op_type, node.domain) == ("Dspine2AuxRows", "com.dspine2")
    assert list(node.input) == [*taps.features, *taps.gdn, taps.h_prev, *taps.selections]
    assert not any(n.name.startswith(builder.PREFIX) for n in model.graph.node)
    assert {(o.domain, o.version) for o in model.opset_import} >= {("com.dspine2", 1)}
    assert model.graph.output[0].type.tensor_type.shape.dim[-1].dim_value == builder.AUX_WIDTH


def test_trees_need_a_tree_target_and_the_int4_tail(tools):
    builder, _ = tools
    chains, trees = synthetic_target(), synthetic_target()
    trees.graph.input.append(helper.make_tensor_value_info("tree_parent_ids", TensorProto.INT32, ["batch", "sequence"]))
    builder.check_tree_target(chains, False)
    builder.check_tree_target(trees, True)
    for model, drafts_trees in ((chains, True), (trees, False)):
        with pytest.raises(ValueError):
            builder.check_tree_target(model, drafts_trees)

    int4 = builder.dq.QuantPolicy.parse("int4")
    assert builder.drafter_options(int4, ("tail",), 1.75)["tree_temperature"] == 1.75
    for policy, regions in ((int4, ("qsa",)), (builder.dq.QuantPolicy.parse("int8"), ("tail",))):
        with pytest.raises(ValueError):
            builder.drafter_options(policy, regions, 1.75)

    assert builder.dspine2_config(SOURCE_CONFIG, drafts_trees=True)["model"]["dspine2"]["tree_budget"] == 7
    assert "tree_budget" not in builder.dspine2_config(SOURCE_CONFIG)["model"]["dspine2"]


def test_fused_regions_ship_and_register_the_ops_library(tools, tmp_path, monkeypatch):
    builder, drafter = tools
    assert builder.parse_fused("none") == builder.parse_fused("") == ()
    assert builder.parse_fused("qsa, tail,qsa") == ("qsa", "tail")
    assert builder.parse_fused("all") == tuple(drafter.FUSED_REGIONS)
    with pytest.raises(ValueError, match="unknown --fused regions"):
        builder.parse_fused("qsa,nope")

    config = builder.dspine2_config(SOURCE_CONFIG, "libdspine2_ops.so")
    assert config["model"]["dspine2"]["session_options"]["custom_ops_library"] == "libdspine2_ops.so"
    assert config["model"]["decoder"]["session_options"]["custom_ops_library"] == "libdspine2_ops.so"  # Dspine2AuxRows
    assert "custom_ops_library" not in SOURCE_CONFIG["model"]["dflash2"]["session_options"]
    assert "custom_ops_library" not in SOURCE_CONFIG["model"]["decoder"]["session_options"]
    plain = builder.dspine2_config(SOURCE_CONFIG)["model"]
    assert "custom_ops_library" not in plain["dspine2"]["session_options"]
    assert plain["decoder"] == SOURCE_CONFIG["model"]["decoder"]

    source = tmp_path / "source"
    source.mkdir()
    onnx.save(synthetic_target(), str(source / "model_int8kv.onnx"))
    (source / "genai_config.json").write_text(json.dumps(SOURCE_CONFIG))
    (source / "weights_pool.txt").write_text(POOL)
    write_drafter_export(tmp_path / "export", builder)
    library = tmp_path / "libdspine2_ops.so"
    library.write_bytes(b"ops")

    def export(args, kv_scales, out, options):
        assert args.fused_regions == ("qsa", "tail")
        exported_options.append(options)
        for name in ("dspine2.onnx", "dspine2.onnx.data"):
            builder.link_or_copy(tmp_path / "export" / name, out / name)

    exported_options = []
    monkeypatch.setattr(builder, "export_drafter", export)
    options = dict(
        source=source,
        drafter=tmp_path / "d",
        target_hf=tmp_path / "t",
        device="cpu",
        capacity=4096,
        vocab_topk="tencent",
        notes_dir=tmp_path / "notes",
        quant="none",
        quant_method="mse",
        tree_temperature=0.0,
    )
    out = tmp_path / "package"
    builder.build(argparse.Namespace(out=out, reuse_drafter=None, fused="qsa,tail", custom_ops_lib=library, **options))
    assert (out / "libdspine2_ops.so").read_bytes() == b"ops"
    config = json.loads((out / "genai_config.json").read_text())
    assert config["model"]["dspine2"]["session_options"]["custom_ops_library"] == "libdspine2_ops.so"
    assert "qsa, tail run as `com.dspine2` custom ops" in (tmp_path / "notes" / "README.md").read_text()
    assert exported_options == [{}]  # quant none: the tail keeps its BF16 weights

    # a 4-bit policy hands the six tail weights to the fused tail op packed; without the tail region they are plain GEMMs
    int4 = builder.dq.QuantPolicy.parse("int4", "max")
    assert builder.drafter_options(int4, ("qsa", "tail")) == {"tail_weights": "int4", "tail_quant_method": "max"}
    assert builder.drafter_options(int4, ("qsa",)) == {}
    assert builder.drafter_options(builder.dq.QuantPolicy.parse("int8"), ("tail",)) == {}
    out4 = tmp_path / "package4"
    builder.build(
        argparse.Namespace(out=out4, reuse_drafter=None, fused="qsa,tail", custom_ops_lib=library, **{**options, "quant": "int4"})
    )
    assert exported_options[-1] == {"tail_weights": "int4", "tail_quant_method": "mse"}
    recipe = json.loads((tmp_path / "notes" / "build_recipe.json").read_text())
    assert recipe["quantization"]["tail_weights"] == "int4"
    assert "`tail_q4_*`" in (tmp_path / "notes" / "README.md").read_text()
    with pytest.raises(ValueError, match="cannot be combined with --reuse-drafter"):
        builder.build(
            argparse.Namespace(out=tmp_path / "p2", reuse_drafter=tmp_path / "export", fused="qsa", custom_ops_lib=library, **options)
        )
    with pytest.raises(ValueError, match="--custom-ops-lib needs --fused"):
        builder.build(
            argparse.Namespace(out=tmp_path / "p3", reuse_drafter=tmp_path / "export", fused="none", custom_ops_lib=library, **options)
        )
    assert not (tmp_path / "p2").exists() and not (tmp_path / "p3").exists()
