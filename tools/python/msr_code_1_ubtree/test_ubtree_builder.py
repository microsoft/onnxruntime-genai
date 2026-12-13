# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Unit tests for UBTreeBuilder and UBTree package assembly."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnx_ir as ir
import pytest
import safetensors.torch as st
import torch
from onnx import TensorProto, helper, numpy_helper

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src" / "python" / "py" / "models"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_packages_ubtree import (  # noqa: E402
    EXPECTED_TREE_OP_COUNTS,
    TREE_PARENT_IDS_INPUT_INDEX,
    link_onnx_with_external_data,
    main,
    make_exl3_ubtree_graphs,
    make_ubtree_dflash2_config_section,
    require_tree_target,
    require_tree_target_config,
    wire_int4_lm_head_onto_ubtree,
)
from builders.ubtree import UBTreeBuilder  # noqa: E402


@pytest.mark.parametrize("exl3_overlaps_output", [False, True])
def test_package_cli_refuses_overlapping_paths(tmp_path, monkeypatch, exl3_overlaps_output):
    src = tmp_path / "src_int4"
    src.mkdir()
    source_weights = src / "model.onnx.data"
    source_weights.write_bytes(b"checkpoint")
    dst_int4 = tmp_path / "out_int4" if exl3_overlaps_output else src
    args = [
        "build_packages_ubtree.py",
        "--src-int4-pkg",
        str(src),
        "--dst-int4-pkg",
        str(dst_int4),
        "--ubtree-ckpt",
        str(tmp_path / "draft"),
        "--target-bf16-dir",
        str(tmp_path / "reference"),
    ]
    if exl3_overlaps_output:
        args += [
            "--src-exl3-pkg",
            str(tmp_path / "src_exl3"),
            "--dst-exl3-pkg",
            str(dst_int4 / "out_exl3"),
        ]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit, match="--dst-int4-pkg" if exl3_overlaps_output else "--src-int4-pkg"):
        main()
    assert source_weights.read_bytes() == b"checkpoint"


def test_ubtree_builder_synthetic_graph() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        draft_dir = root / "draft"
        target_dir = root / "target"
        out_dir = root / "out"
        draft_dir.mkdir()
        target_dir.mkdir()
        out_dir.mkdir()

        vocab_size = 64
        hidden_size = 32
        inter_size = 64
        num_heads = 4
        num_kv_heads = 2
        head_dim = 8
        rank = 16
        cand_k = 8
        block_size = 4

        draft_cfg = {
            "architectures": ["Qwen3UBTreeDraftModel"],
            "hidden_size": hidden_size,
            "intermediate_size": inter_size,
            "num_hidden_layers": 1,
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_kv_heads,
            "head_dim": head_dim,
            "vocab_size": vocab_size,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "block_size": block_size,
            "mask_token_id": vocab_size - 1,
            "dflash_config": {
                "mask_token_id": vocab_size - 1,
                "target_layer_ids": [1, 3],
            },
            "ubtree_config": {
                "rank": rank,
                "candidate_k": cand_k,
                "depth_condition_count": block_size - 1,
                "token_factorizer": "target_embedding_mlp",
                "target_embedding_dim": hidden_size,
                "factorizer_hidden_width": 16,
                "tree_supertree_width": 4,
                "tree_budget": 7,
                "tree_depth_bonus": 0.0,
            },
        }
        (draft_dir / "config.json").write_text(json.dumps(draft_cfg), encoding="utf-8")
        (target_dir / "config.json").write_text(
            json.dumps({"hidden_size": hidden_size, "vocab_size": vocab_size}), encoding="utf-8"
        )

        torch.manual_seed(0)
        embed_w = torch.randn(vocab_size, hidden_size, dtype=torch.bfloat16)
        st.save_file(
            {"model.embed_tokens.weight": embed_w, "lm_head.weight": embed_w.clone()},
            str(target_dir / "model.safetensors"),
        )

        draft_weights = {
            "fc.weight": torch.randn(hidden_size, hidden_size * 2, dtype=torch.bfloat16),
            "hidden_norm.weight": torch.ones(hidden_size, dtype=torch.bfloat16),
            "norm.weight": torch.ones(hidden_size, dtype=torch.bfloat16),
            "layers.0.input_layernorm.weight": torch.ones(hidden_size, dtype=torch.bfloat16),
            "layers.0.post_attention_layernorm.weight": torch.ones(hidden_size, dtype=torch.bfloat16),
            "layers.0.self_attn.q_proj.weight": torch.randn(num_heads * head_dim, hidden_size, dtype=torch.bfloat16),
            "layers.0.self_attn.k_proj.weight": torch.randn(num_kv_heads * head_dim, hidden_size, dtype=torch.bfloat16),
            "layers.0.self_attn.v_proj.weight": torch.randn(num_kv_heads * head_dim, hidden_size, dtype=torch.bfloat16),
            "layers.0.self_attn.o_proj.weight": torch.randn(hidden_size, num_heads * head_dim, dtype=torch.bfloat16),
            "layers.0.self_attn.q_norm.weight": torch.ones(head_dim, dtype=torch.bfloat16),
            "layers.0.self_attn.k_norm.weight": torch.ones(head_dim, dtype=torch.bfloat16),
            "layers.0.mlp.gate_proj.weight": torch.randn(inter_size, hidden_size, dtype=torch.bfloat16),
            "layers.0.mlp.up_proj.weight": torch.randn(inter_size, hidden_size, dtype=torch.bfloat16),
            "layers.0.mlp.down_proj.weight": torch.randn(hidden_size, inter_size, dtype=torch.bfloat16),
            "ubtree_selector.hidden_projection.weight": torch.randn(rank, hidden_size, dtype=torch.bfloat16),
            "ubtree_selector.depth_conditioner.unary_log_scale": torch.zeros(block_size - 1, dtype=torch.float32),
            "ubtree_selector.depth_conditioner.correction_log_scale": torch.zeros(block_size - 1, dtype=torch.float32),
            "ubtree_selector.tied_token_factorizer.predecessor_mlp.input_projection.weight": torch.randn(
                16, hidden_size, dtype=torch.bfloat16
            ),
            "ubtree_selector.tied_token_factorizer.predecessor_mlp.output_projection.weight": torch.randn(
                rank, 16, dtype=torch.bfloat16
            ),
            "ubtree_selector.tied_token_factorizer.successor_mlp.input_projection.weight": torch.randn(
                16, hidden_size, dtype=torch.bfloat16
            ),
            "ubtree_selector.tied_token_factorizer.successor_mlp.output_projection.weight": torch.randn(
                rank, 16, dtype=torch.bfloat16
            ),
        }
        st.save_file(draft_weights, str(draft_dir / "model.safetensors"))

        builder = UBTreeBuilder(
            draft_dir=str(draft_dir),
            target_dir=str(target_dir),
            io_dtype=ir.DataType.FLOAT16,
            paged_block_size=16,
            max_position_embeddings=1024,
            filename="ubtree.onnx",
            quant=None,
            lm_head_quant=None,
            ep="cuda",
            compute_dtype=ir.DataType.BFLOAT16,
            exclude_embeds=True,
            embed_weight=embed_w,
        )
        builder.cache_dir = str(out_dir / "_cache")
        model = builder.make_model()

        in_names = [v.name for v in model.graph.inputs]
        out_names = [v.name for v in model.graph.outputs]
        assert "aux_hidden_states" in in_names
        assert "inputs_embeds" in in_names
        assert out_names[:2] == ["draft_candidate_ids", "draft_scores"]
        assert "ubtree.selector.predecessor_codebook" in model.graph.initializers
        assert "ubtree.selector.successor_codebook" in model.graph.initializers
        op_types = [n.op_type for n in model.graph]
        assert "PagedAttention" in op_types
        assert "TopK" in op_types
        assert "LogSoftmax" in op_types

        sec = builder.genai_config_section()
        assert sec["is_ubtree"] is True
        assert sec["tree_budget"] == 7
        assert sec["supertree_width"] == 4


def test_config_helpers() -> None:
    cfg = {
        "model": {
            "decoder": {
                "inputs": {"tree_parent_ids": "tree_parent_ids"},
                "state_update_capacity": 32,
                "state_groups": [{"kind": "paged_kv"}, {"state_update": {"capacity": 32}}],
            }
        }
    }
    require_tree_target_config(cfg)
    stale = json.loads(json.dumps(cfg))
    stale["model"]["decoder"]["state_groups"][1]["state_update"]["capacity"] = 7
    with pytest.raises(ValueError, match="tree_verification=true"):
        require_tree_target_config(stale)
    unbound = json.loads(json.dumps(cfg))
    del unbound["model"]["decoder"]["inputs"]["tree_parent_ids"]
    with pytest.raises(ValueError, match="tree_parent_ids"):
        require_tree_target_config(unbound)

    sec = make_ubtree_dflash2_config_section("ubtree.onnx", [], tree_budget=15, tree_budget_mb=7)
    assert sec["is_ubtree"] is True
    assert sec["tree_budget"] == 15
    assert sec["tree_budget_multibatch"] == 7


def _save_external(model: onnx.ModelProto, path: Path, data_name: str) -> None:
    onnx.save_model(
        model,
        str(path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=data_name,
        size_threshold=0,
    )


def _make_model(nodes, inputs, outputs, initializers) -> onnx.ModelProto:
    graph = helper.make_graph(nodes, "g", inputs, outputs, initializers)
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
    )


def _tensor(name: str, array: np.ndarray) -> onnx.TensorProto:
    return numpy_helper.from_array(array, name)


def _make_base_ubtree(
    pkg: Path, rng: np.random.Generator, io_dtype: int = TensorProto.FLOAT16, own: np.ndarray | None = None
) -> np.ndarray:
    """Tiny UBTree graph whose LM head still points at unresolved target weight names."""
    if own is None:
        own = rng.standard_normal((4, 4)).astype(np.float32)
    nodes = [
        helper.make_node("MatMul", ["aux_hidden_states", "ubtree.own"], ["h"], name="/ubtree/fc"),
        helper.make_node(
            "MatMulNBits",
            ["h", "lm_head.MatMul.weight_Q4", "lm_head.MatMul.weight_scales"],
            ["logits"],
            name="/lm_head/MatMul",
            domain="com.microsoft",
            K=4,
            N=8,
            bits=4,
            block_size=32,
        ),
    ]
    model = _make_model(
        nodes,
        [
            helper.make_tensor_value_info("aux_hidden_states", io_dtype, ["n", 4]),
            helper.make_tensor_value_info("inputs_embeds", io_dtype, ["n", 4]),
        ],
        [helper.make_tensor_value_info("logits", io_dtype, ["n", 8])],
        [_tensor("ubtree.own", own)],
    )
    _save_external(model, pkg / "ubtree.onnx", "ubtree.onnx.data")
    return own


def _shared_bytes(pkg: Path, record: dict) -> bytes:
    with open(pkg / record["data_file"], "rb") as f:
        f.seek(int(record["offset"]))
        return f.read(int(record["length"]))


def _tree_target(path: Path, *, capacity: int = 32, unbound_op: str | None = None, tree_input: bool = True) -> Path:
    nodes = []
    for op_type, count in EXPECTED_TREE_OP_COUNTS.items():
        index = TREE_PARENT_IDS_INPUT_INDEX[op_type]
        for i in range(count):
            inputs = ["x"] + [""] * (index - 1) + ["tree_parent_ids"]
            if op_type == unbound_op and i == count - 1:
                inputs = inputs[:-1]
            attrs = {} if op_type == "PagedAttention" else {"state_update_capacity": capacity}
            nodes.append(
                helper.make_node(
                    op_type, inputs, [f"{op_type}.{i}"], name=f"/{op_type}/{i}", domain="com.microsoft", **attrs
                )
            )
    inputs = [helper.make_tensor_value_info("x", TensorProto.FLOAT16, ["num_tokens", 4])]
    if tree_input:
        inputs.append(helper.make_tensor_value_info("tree_parent_ids", TensorProto.INT32, ["num_tokens"]))
    outputs = [helper.make_tensor_value_info(node.output[0], TensorProto.FLOAT16, None) for node in nodes]
    onnx.save_model(_make_model(nodes, inputs, outputs, []), str(path))
    return path


def test_require_tree_target_accepts_builder_export_and_rejects_untreed_graphs(tmp_path) -> None:
    require_tree_target(_tree_target(tmp_path / "ok.onnx"))
    with pytest.raises(ValueError, match="tree_verification=true"):
        require_tree_target(_tree_target(tmp_path / "no_input.onnx", tree_input=False))
    with pytest.raises(ValueError, match="does not read tree_parent_ids at input 13"):
        require_tree_target(_tree_target(tmp_path / "unbound.onnx", unbound_op="GatedDeltaNet"))
    with pytest.raises(ValueError, match="captures 7 state updates"):
        require_tree_target(_tree_target(tmp_path / "small.onnx", capacity=7))


def test_int4_and_exl3_packages_reload_external_tensors(tmp_path) -> None:
    rng = np.random.default_rng(0)

    # INT4: the target owns the MatMulNBits LM head in model.onnx.data.
    int4 = tmp_path / "int4"
    int4.mkdir()
    q4 = rng.integers(0, 255, size=(8, 1, 16), dtype=np.uint8)
    scales = rng.standard_normal((8,)).astype(np.float16)
    target = _make_model(
        [
            helper.make_node(
                "MatMulNBits",
                ["x", "lm_head.MatMul.weight_Q4", "lm_head.MatMul.weight_scales"],
                ["logits"],
                name="/lm_head/MatMul",
                domain="com.microsoft",
                K=4,
                N=8,
                bits=4,
                block_size=32,
                accuracy_level=4,
            )
        ],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, ["n", 4])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT16, ["n", 8])],
        [_tensor("lm_head.MatMul.weight_Q4", q4), _tensor("lm_head.MatMul.weight_scales", scales)],
    )
    _save_external(target, int4 / "model.onnx", "model.onnx.data")
    own = _make_base_ubtree(int4, rng)

    int4_shared = wire_int4_lm_head_onto_ubtree(int4 / "ubtree.onnx", int4 / "model.onnx")

    reloaded = onnx.load(str(int4 / "ubtree.onnx"))
    inits = {i.name: numpy_helper.to_array(i) for i in reloaded.graph.initializer}
    np.testing.assert_array_equal(inits["lm_head.MatMul.weight_Q4"], q4)
    np.testing.assert_array_equal(inits["lm_head.MatMul.weight_scales"], scales)
    np.testing.assert_array_equal(inits["ubtree.own"], own)
    lm_node = next(n for n in reloaded.graph.node if n.name == "/lm_head/MatMul")
    assert {a.name: helper.get_attribute_value(a) for a in lm_node.attribute}["accuracy_level"] == 4
    assert {r["name"] for r in int4_shared} == {"lm_head.MatMul.weight_Q4", "lm_head.MatMul.weight_scales"}
    for record in int4_shared:
        assert record["data_file"] == "model.onnx.data"
        assert _shared_bytes(int4, record) == inits[record["name"]].tobytes()

    # EXL3: the target LM head is MatMulPacked with suh/svh at input indexes 3/4.
    exl3 = tmp_path / "exl3"
    exl3.mkdir()
    trellis = rng.integers(0, 255, size=(8, 6), dtype=np.uint8)
    suh = rng.standard_normal((4,)).astype(np.float32)
    svh = rng.standard_normal((8,)).astype(np.float32)
    target_inputs = ["x", "lm_head.trellis", "", "lm_head.suh", "lm_head.svh"]
    exl3_target = _make_model(
        [
            helper.make_node(
                "MatMulPacked",
                target_inputs,
                ["logits"],
                name="/lm_head/MatMulPacked",
                domain="com.microsoft",
                K=4,
                N=8,
                packed_type=3,
            )
        ],
        [helper.make_tensor_value_info("x", TensorProto.BFLOAT16, ["n", 4])],
        [helper.make_tensor_value_info("logits", TensorProto.BFLOAT16, ["n", 8])],
        [_tensor("lm_head.trellis", trellis), _tensor("lm_head.suh", suh), _tensor("lm_head.svh", svh)],
    )
    _save_external(exl3_target, exl3 / "model_int8kv.onnx", "exl3_small_weights.data")
    # The FP16 drafter keeps the INT4 package's weights; the BF16 drafter is its own BF16-I/O export.
    (exl3 / "ubtree_fp16.onnx.data").write_bytes((int4 / "ubtree.onnx.data").read_bytes())
    _make_base_ubtree(exl3, rng, io_dtype=TensorProto.BFLOAT16, own=own)

    with pytest.raises(ValueError, match="aux_hidden_states"):
        make_exl3_ubtree_graphs(exl3 / "ubtree.onnx", exl3 / "ubtree.onnx", exl3 / "model_int8kv.onnx", exl3)
    exl3_shared = make_exl3_ubtree_graphs(int4 / "ubtree.onnx", exl3 / "ubtree.onnx", exl3 / "model_int8kv.onnx", exl3)

    expected = {"lm_head.trellis": trellis, "lm_head.suh": suh, "lm_head.svh": svh}
    for name, io_dtype, data_file in (
        ("ubtree_fp16.onnx", TensorProto.FLOAT16, "ubtree_fp16.onnx.data"),
        ("ubtree.onnx", TensorProto.BFLOAT16, "ubtree.onnx.data"),
    ):
        unloaded = onnx.load(str(exl3 / name), load_external_data=False).graph
        own_init = next(i for i in unloaded.initializer if i.name == "ubtree.own")
        assert {e.key: e.value for e in own_init.external_data}["location"] == data_file
        assert {i.name: i.type.tensor_type.elem_type for i in unloaded.input}["aux_hidden_states"] == io_dtype
        assert not any(n.op_type == "Cast" for n in unloaded.node)
        graph = onnx.load(str(exl3 / name)).graph
        inits = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
        assert not any(n.startswith("lm_head.MatMul.") for n in inits)
        for tensor_name, array in expected.items():
            np.testing.assert_array_equal(inits[tensor_name], array)
        np.testing.assert_array_equal(inits["ubtree.own"], own)
        lm_node = next(n for n in graph.node if n.name == "/ubtree/lm_head/MatMulPacked")
        assert lm_node.op_type == "MatMulPacked"
        assert list(lm_node.input) == ["h", *target_inputs[1:]]
    assert {r["name"] for r in exl3_shared} == set(expected)
    for record in exl3_shared:
        assert _shared_bytes(exl3, record) == expected[record["name"]].tobytes()


def test_link_onnx_with_external_data_copies_sidecars(tmp_path) -> None:
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    table = np.arange(32, dtype=np.float32).reshape(8, 4)
    model = _make_model(
        [helper.make_node("Gather", ["table", "ids"], ["embeds"])],
        [helper.make_tensor_value_info("ids", TensorProto.INT64, ["n"])],
        [helper.make_tensor_value_info("embeds", TensorProto.FLOAT, ["n", 4])],
        [_tensor("table", table)],
    )
    _save_external(model, src / "embedding_fp16.onnx", "embedding_fp16.onnx.data")

    link_onnx_with_external_data(src, dst, "embedding_fp16.onnx")

    # The sidecar may be a hard link, which onnx.load rejects; ONNX Runtime loads it like GenAI does.
    ort = pytest.importorskip("onnxruntime")
    session = ort.InferenceSession(str(dst / "embedding_fp16.onnx"), providers=["CPUExecutionProvider"])
    ids = np.array([3, 0, 7], dtype=np.int64)
    (embeds,) = session.run(None, {"ids": ids})
    np.testing.assert_array_equal(embeds, table[ids])


if __name__ == "__main__":
    test_ubtree_builder_synthetic_graph()
    test_config_helpers()
    print("ALL UBTREE BUILDER TESTS PASSED!")
