# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Unit tests for UBTreeBuilder and UBTree package graph patching."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import onnx_ir as ir
import pytest
import safetensors.torch as st
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src" / "python" / "py" / "models"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_packages_ubtree import main, make_ubtree_dflash2_config_section, update_decoder_state_capacity  # noqa: E402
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
        st.save_file({"model.embed_tokens.weight": embed_w, "lm_head.weight": embed_w.clone()}, str(target_dir / "model.safetensors"))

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
            "ubtree_selector.tied_token_factorizer.predecessor_mlp.input_projection.weight": torch.randn(16, hidden_size, dtype=torch.bfloat16),
            "ubtree_selector.tied_token_factorizer.predecessor_mlp.output_projection.weight": torch.randn(rank, 16, dtype=torch.bfloat16),
            "ubtree_selector.tied_token_factorizer.successor_mlp.input_projection.weight": torch.randn(16, hidden_size, dtype=torch.bfloat16),
            "ubtree_selector.tied_token_factorizer.successor_mlp.output_projection.weight": torch.randn(rank, 16, dtype=torch.bfloat16),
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
                "inputs": {},
                "state_update_capacity": 7,
                "state_groups": [{"state_update": {"capacity": 7}}],
            }
        }
    }
    update_decoder_state_capacity(cfg, capacity=32)
    assert cfg["model"]["decoder"]["inputs"]["tree_parent_ids"] == "tree_parent_ids"
    assert cfg["model"]["decoder"]["state_update_capacity"] == 32
    assert cfg["model"]["decoder"]["state_groups"][0]["state_update"]["capacity"] == 32

    sec = make_ubtree_dflash2_config_section("ubtree.onnx", [], tree_budget=15, tree_budget_mb=7)
    assert sec["is_ubtree"] is True
    assert sec["tree_budget"] == 15
    assert sec["tree_budget_multibatch"] == 7


if __name__ == "__main__":
    test_ubtree_builder_synthetic_graph()
    test_config_helpers()
    print("ALL UBTREE BUILDER TESTS PASSED!")
