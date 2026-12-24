# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Unit tests for UBTreeBuilder and UBTree package assembly."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import onnx_ir as ir
import pytest
import safetensors.torch as st
import torch
from onnx import TensorProto, helper, numpy_helper
from tokenizers import Tokenizer
from tokenizers import models as tokenizer_models
from transformers import PreTrainedTokenizerFast

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src" / "python" / "py" / "models"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_packages_ubtree import (  # noqa: E402
    BATCH4_PROFILE_ID,
    EXL3_VARIANT,
    EXPECTED_TREE_OP_COUNTS,
    GIB,
    INT4_VARIANT,
    build_packages,
    insert_memory_tier,
    inspect_target_package,
    link_onnx_with_external_data,
    main,
    paged_block_size,
    prepare_package_config,
    require_text_only_target,
    require_tree_target,
    require_tree_target_config,
    update_runtime_profiles,
)
from builders.base import tree_parent_ids_input_positions  # noqa: E402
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


VOCAB_SIZE = 64
HIDDEN_SIZE = 32


def _write_checkpoints(
    root: Path, *, head_dim: int = 8, target_layer_ids: tuple[int, ...] = (1, 3)
) -> tuple[Path, Path, torch.Tensor]:
    """Write a one-layer UBTree draft checkpoint and the target config/embedding it reads."""
    draft_dir = root / "draft"
    target_dir = root / "target"
    draft_dir.mkdir()
    target_dir.mkdir()

    vocab_size = VOCAB_SIZE
    hidden_size = HIDDEN_SIZE
    inter_size = 64
    num_heads = hidden_size // head_dim
    num_kv_heads = num_heads // 2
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
            "target_layer_ids": target_layer_ids,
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
        "fc.weight": torch.randn(hidden_size, hidden_size * len(target_layer_ids), dtype=torch.bfloat16),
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
    return draft_dir, target_dir, embed_w


@pytest.mark.parametrize("override_settings", [False, True])
def test_ubtree_builder_synthetic_graph(tmp_path, override_settings) -> None:
    draft_dir, target_dir, embed_w = _write_checkpoints(tmp_path)
    config_path = draft_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if override_settings:
        config["ubtree_config"].update(candidate_k="6", tree_budget="40", tree_depth_bonus="0.5")
    else:
        del config["ubtree_config"]["tree_depth_bonus"]
    config_path.write_text(json.dumps(config), encoding="utf-8")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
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
    assert sec["tree_budget"] == (31 if override_settings else 7)
    assert sec["tree_depth_bonus"] == (0.5 if override_settings else 0.0)
    assert sec["supertree_width"] == 4
    top_k = 6 if override_settings else 8
    assert sec["selector_top_k"] == top_k
    assert tuple(model.graph.outputs[0].shape)[1:] == (3, top_k)
    assert tuple(model.graph.outputs[1].shape)[1:] == (3, top_k, top_k)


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


def _shared_bytes(pkg: Path, record: dict) -> bytes:
    with open(pkg / record["data_file"], "rb") as f:
        f.seek(int(record["offset"]))
        return f.read(int(record["length"]))


def _tree_nodes(*, capacity: int = 32, unbound_op: str | None = None) -> list[onnx.NodeProto]:
    nodes = []
    positions = tree_parent_ids_input_positions()
    for op_type, count in EXPECTED_TREE_OP_COUNTS.items():
        index = positions[op_type]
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
    return nodes


def _tree_target(path: Path, *, capacity: int = 32, unbound_op: str | None = None, tree_input: bool = True) -> Path:
    nodes = _tree_nodes(capacity=capacity, unbound_op=unbound_op)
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


RTX_5090_TOTAL_BYTES = 34190917632


def _matching_profiles(profiles: list[dict], total_bytes: int, integrated: bool = False) -> list[str]:
    """Mirror GenAI's total-device-memory eligibility check."""
    matches = []
    for profile in profiles:
        eligibility = profile.get("eligibility", {})
        if eligibility.get("is_integrated", integrated) != integrated:
            continue
        if (
            eligibility.get("minimum_total_device_memory_bytes", 0)
            <= total_bytes
            <= eligibility.get("maximum_total_device_memory_bytes", 1 << 62)
        ):
            matches.append(profile["id"])
    return matches


def _tier(profile_id: str, low: int, high: int, **overlay) -> dict:
    return {
        "id": profile_id,
        "eligibility": {
            "minimum_total_device_memory_bytes": low,
            "maximum_total_device_memory_bytes": high,
            "is_integrated": False,
        },
        "overlay": overlay,
    }


def _write_target_package(
    pkg: Path,
    *,
    head: str = "nbits",
    decoders: tuple[tuple[str, int], ...] = (("model.onnx", TensorProto.FLOAT16),),
    block_size: int = 16,
    profiles: list[dict] | None = None,
    model_extra: dict | None = None,
    asymmetric: bool = False,
    aux_name: str = "aux_hidden_states",
    data_name: str = "weights/model-00001-of-00001.data",
) -> dict:
    """Write a tree-verification target package whose sidecars use shard-style names in subdirectories."""
    rng = np.random.default_rng(0)
    (pkg / data_name).parent.mkdir(parents=True)
    (pkg / "embeds").mkdir()
    if head == "nbits":
        head_inputs = ["lm_head.MatMul.weight_Q4", "lm_head.MatMul.weight_scales"]
        head_tensors = {
            head_inputs[0]: rng.integers(0, 255, size=(VOCAB_SIZE, 1, 16), dtype=np.uint8),
            head_inputs[1]: rng.standard_normal((VOCAB_SIZE,)).astype(np.float16),
        }
        if asymmetric:
            head_inputs.append("lm_head.MatMul.weight_zero_points")
            head_tensors[head_inputs[-1]] = np.full(VOCAB_SIZE, 0x76, dtype=np.uint8)
        head_node = helper.make_node(
            "MatMulNBits",
            ["x", *head_inputs],
            ["logits"],
            name="/lm_head/MatMul_Q4",
            domain="com.microsoft",
            K=HIDDEN_SIZE,
            N=VOCAB_SIZE,
            bits=4,
            block_size=32,
            accuracy_level=4,
        )
    else:
        head_inputs = ["lm_head.trellis", "", "lm_head.suh", "lm_head.svh"]
        head_tensors = {
            "lm_head.trellis": rng.integers(0, 255, size=(VOCAB_SIZE, 6), dtype=np.uint8),
            "lm_head.suh": rng.standard_normal((HIDDEN_SIZE,)).astype(np.float16),
            "lm_head.svh": rng.standard_normal((VOCAB_SIZE,)).astype(np.float16),
        }
        head_node = helper.make_node(
            "MatMulPacked",
            ["x", *head_inputs],
            ["logits"],
            name="/lm_head/MatMulPacked",
            domain="com.microsoft",
            K=HIDDEN_SIZE,
            N=VOCAB_SIZE,
            packed_type=3,
        )
    tree_nodes = _tree_nodes()
    for index, (name, dtype) in enumerate(decoders):
        if index == 0:
            nodes = [*tree_nodes, helper.make_node("Identity", ["x"], [aux_name]), head_node]
            initializers = [_tensor(key, value) for key, value in head_tensors.items()]
            initializers.append(_tensor("model.layers.0.weight", rng.standard_normal((8,)).astype(np.float32)))
            model = _make_model(
                nodes,
                [
                    helper.make_tensor_value_info("x", dtype, ["num_tokens", HIDDEN_SIZE]),
                    helper.make_tensor_value_info("tree_parent_ids", TensorProto.INT32, ["num_tokens"]),
                ],
                [
                    *(helper.make_tensor_value_info(n.output[0], TensorProto.FLOAT16, None) for n in tree_nodes),
                    helper.make_tensor_value_info(aux_name, dtype, ["num_tokens", HIDDEN_SIZE]),
                    helper.make_tensor_value_info("logits", dtype, ["num_tokens", VOCAB_SIZE]),
                ],
                initializers,
            )
            _save_external(model, pkg / name, data_name)
            continue
        # Every decoder shares the first one's sidecar, like an EXL3 package's FP16 and BF16 graphs.
        model = onnx.load(str(pkg / decoders[0][0]), load_external_data=False)
        for value in (*model.graph.input[:1], *model.graph.output[-2:]):
            value.type.tensor_type.elem_type = dtype
        onnx.save_model(model, str(pkg / name))

    embedding = _make_model(
        [helper.make_node("Gather", ["table", "ids"], ["embeds"])],
        [helper.make_tensor_value_info("ids", TensorProto.INT64, ["n"])],
        [helper.make_tensor_value_info("embeds", TensorProto.FLOAT16, ["n", HIDDEN_SIZE])],
        [_tensor("table", rng.standard_normal((VOCAB_SIZE, HIDDEN_SIZE)).astype(np.float16))],
    )
    _save_external(embedding, pkg / "embedding.onnx", "embeds/table.bin")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (pkg / name).write_text("{}", encoding="utf-8")
    cfg = {
        "model": {
            "decoder": {
                "filename": decoders[0][0],
                "inputs": {"tree_parent_ids": "tree_parent_ids"},
                "outputs": {"aux_hidden_states": aux_name},
                "state_update_capacity": 32,
                "state_groups": [{"kind": "paged_kv"}, {"state_update": {"capacity": 32}}],
                "shared_initializers": [
                    {"name": "embed", "data_file": "embeds/table.bin", "offset": "0", "length": "4096"}
                ],
            },
            "embedding": {"filename": "embedding.onnx"},
            **(model_extra or {}),
        },
        "engine": {"dynamic_batching": {"block_size": block_size}},
        "runtime_profiles": profiles or [],
    }
    (pkg / "genai_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return {**head_tensors, "model.layers.0.weight": None}


def _lm_head_node(path: Path) -> onnx.NodeProto:
    return next(n for n in onnx.load(str(path), load_external_data=False).graph.node if n.name == "/lm_head/MatMul")


def _assert_self_contained(path: Path) -> None:
    graph = onnx.load(str(path), load_external_data=False).graph
    locations = {entry.value for init in graph.initializer for entry in init.external_data if entry.key == "location"}
    assert locations == {f"{path.name}.data"}


def test_qwen35_text_only_int4_export_to_ubtree_package(tmp_path):
    source = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    # Use a tiny BF16 checkpoint with the real 64-layer attention pattern and run both CLIs,
    # including target quantization, unmodified graph copy, and drafter LM-head adoption.
    config = source.Qwen3_5Config(
        architectures=["Qwen3_5ForConditionalGeneration"],
        text_config={
            "hidden_size": HIDDEN_SIZE,
            "intermediate_size": 64,
            "num_hidden_layers": 64,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": VOCAB_SIZE,
            "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "max_position_embeddings": 128,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000,
                "partial_rotary_factor": 1.0,
                "mrope_section": [1, 1, 2],
            },
        },
        vision_config={"depth": 1, "hidden_size": 32, "num_heads": 4, "intermediate_size": 64, "out_hidden_size": 32},
    )
    weights = source.Qwen3_5ForConditionalGeneration(config).to(torch.bfloat16).eval()
    source_dir = tmp_path / "checkpoint"
    weights.save_pretrained(str(source_dir))
    vocab = {str(i): i for i in range(VOCAB_SIZE)}
    tokenizer = Tokenizer(tokenizer_models.WordLevel(vocab, unk_token="0"))
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="0", bos_token="1", eos_token="2").save_pretrained(
        str(source_dir)
    )
    export = tmp_path / "export"
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(REPO_ROOT / "src/python/py/models/builder.py"),
            "-i",
            str(source_dir),
            "-o",
            str(export),
            "-c",
            str(tmp_path / "cache"),
            "-p",
            "int4",
            "-e",
            "cuda",
            "--extra_options",
            "text_only=true",
            "exclude_embeds=true",
            "exclude_mtp=true",
            "use_paged_attention=true",
            "tree_verification=true",
            "state_update_capacity=32",
            "aux_hidden_state_layers=6,20,34,48,62",
        ],
        check=True,
    )
    draft, _, _ = _write_checkpoints(tmp_path, target_layer_ids=(5, 19, 33, 47, 61))
    dst = tmp_path / "package"
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(Path(__file__).with_name("build_packages_ubtree.py")),
            "--src-int4-pkg",
            str(export),
            "--dst-int4-pkg",
            str(dst),
            "--ubtree-ckpt",
            str(draft),
            "--target-bf16-dir",
            str(source_dir),
        ],
        check=True,
    )

    model = json.loads((dst / "genai_config.json").read_text(encoding="utf-8"))["model"]
    assert model["type"] == "qwen3_5_text"
    assert {"vision", "image_token_id", "vision_start_token_id", "mtp"}.isdisjoint(model)
    for filename in ("model.onnx", "model.onnx.data", "embedding.onnx", "embedding.onnx.data"):
        assert (dst / filename).read_bytes() == (export / filename).read_bytes()
    assert not (dst / "vision.onnx").exists()
    assert "input_ids" not in model["decoder"]["inputs"]
    assert model["decoder"]["inputs"]["inputs_embeds"] == "inputs_embeds"
    assert model["embedding"]["inputs"] == {"input_ids": "input_ids"}
    assert model["embedding"]["outputs"] == {"inputs_embeds": "inputs_embeds"}
    assert model["dflash2"]["aux_hidden_state_layers"] == [6, 20, 34, 48, 62]
    assert model["dflash2"]["filename"] == "ubtree.onnx"
    assert _lm_head_node(dst / "ubtree.onnx").op_type == "MatMulNBits"
    _assert_self_contained(dst / "ubtree.onnx")
    ort = pytest.importorskip("onnxruntime")
    session = ort.InferenceSession(str(dst / "embedding.onnx"), providers=["CPUExecutionProvider"])
    ids = np.array([3, 7, 9], dtype=np.int64)
    expected = weights.model.language_model.embed_tokens(torch.from_numpy(ids)).detach().to(torch.float16).numpy()
    np.testing.assert_array_equal(session.run(None, {"input_ids": ids})[0], expected)


@pytest.mark.parametrize(
    ("aux_name", "data_name"),
    [
        ("aux_hidden_states", "weights/model-00001-of-00001.data"),
        ("custom_aux_hidden_states", "weights/model-00001-of-00001.data"),
        ("aux_hidden_states", "_tmp_cache/weights.bin"),
    ],
)
def test_int4_package_adopts_lm_head_from_config_named_graphs(tmp_path, aux_name, data_name) -> None:
    draft_dir, target_dir, embed_w = _write_checkpoints(tmp_path)
    src = tmp_path / "src"
    tensors = _write_target_package(
        src,
        aux_name=aux_name,
        data_name=data_name,
        profiles=[
            _tier("24-to-less-than-32-gib", 24 * GIB, 32 * GIB - 1, search={"chunk_size": 1024}),
            _tier(
                "32-to-less-than-40-gib",
                32 * GIB,
                40 * GIB - 1,
                engine={"dynamic_batching": {"num_blocks": 1, "prefix_caching": True}},
            ),
        ],
    )
    config_path = src / "genai_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["model"]["mtp"] = {"filename": "mtp.onnx"}
    shared_file = "shared/weight.bin"
    (src / shared_file).parent.mkdir()
    (src / shared_file).write_bytes(b"extra weight bytes")
    standalone_record = {
        "name": "separate_weight",
        "data_file": shared_file,
        "data_type": TensorProto.UINT8,
        "shape": [6],
        "offset": "6",
        "length": "6",
    }
    config["model"]["decoder"]["shared_initializers"].append(standalone_record)
    config["engine"]["dynamic_batching"]["prefix_caching"] = True
    config_path.write_text(json.dumps(config), encoding="utf-8")
    target = inspect_target_package(src)
    assert target.page_size == 16
    assert target.sidecars == {
        "model.onnx": [data_name],
        "embedding.onnx": ["embeds/table.bin"],
    }

    dst = tmp_path / "dst"
    dst.mkdir()
    (dst / "genai_config.json").write_text("previous config", encoding="utf-8")
    (dst / "obsolete.bin").write_bytes(b"previous weights")
    build_packages([(target, dst, INT4_VARIANT)], draft_dir, target_dir, embed_w)

    assert not (dst / "obsolete.bin").exists()
    assert not list(tmp_path.glob(".dst.*"))
    assert (dst / data_name).read_bytes() == (src / data_name).read_bytes()
    assert (dst / "embeds" / "table.bin").is_file()
    assert (dst / shared_file).read_bytes() == (src / shared_file).read_bytes()
    cfg = json.loads((dst / "genai_config.json").read_text(encoding="utf-8"))
    assert "mtp" not in cfg["model"]
    assert cfg["engine"]["dynamic_batching"]["prefix_caching"] is False
    dflash2 = cfg["model"]["dflash2"]
    assert dflash2["filename"] == "ubtree.onnx"
    assert dflash2["is_ubtree"] is True
    assert dflash2["main_aux_hidden_states"] == aux_name
    assert (dflash2["block_size"], dflash2["num_hidden_layers"], dflash2["selector_top_k"]) == (4, 1, 8)
    assert dflash2["aux_hidden_state_layers"] == [2, 4]
    assert dflash2["tree_budget"] == dflash2["tree_budget_multibatch"] == 7
    assert cfg["speculative"]["max_draft_tokens"] == 7
    head = _lm_head_node(dst / "ubtree.onnx")
    assert head.op_type == "MatMulNBits"
    assert list(head.input[1:]) == ["lm_head.MatMul.weight_Q4", "lm_head.MatMul.weight_scales"]
    assert {a.name: helper.get_attribute_value(a) for a in head.attribute}["accuracy_level"] == 4
    _assert_self_contained(dst / "ubtree.onnx")
    drafter = onnx.load(str(dst / "ubtree.onnx"), load_external_data=False).graph
    key = next(value for value in drafter.input if value.name == "past_key_values.0.key")
    assert key.type.tensor_type.shape.dim[1].dim_value == 16

    shared = [r for r in dflash2["shared_initializers"] if r["name"].startswith("lm_head.")]
    assert {r["name"] for r in shared} == {"lm_head.MatMul.weight_Q4", "lm_head.MatMul.weight_scales"}
    for record in shared:
        assert record["data_file"] == data_name
        assert _shared_bytes(dst, record) == tensors[record["name"]].tobytes()
    assert [r["name"] for r in cfg["model"]["decoder"]["shared_initializers"]] == [
        r["name"] for r in dflash2["shared_initializers"]
    ]
    assert standalone_record in dflash2["shared_initializers"]
    assert _shared_bytes(dst, standalone_record) == b"weight"

    profiles = cfg["runtime_profiles"]
    for total in (32 * GIB, RTX_5090_TOTAL_BYTES):
        assert _matching_profiles(profiles, total) == [BATCH4_PROFILE_ID]
    assert _matching_profiles(profiles, 24 * GIB) == ["24-to-less-than-32-gib"]
    assert _matching_profiles(profiles, 40 * GIB - 1) == ["32-to-less-than-40-gib"]
    tier = next(p for p in profiles if p["id"] == "32-to-less-than-40-gib")
    assert tier["overlay"]["engine"]["dynamic_batching"] == {
        "num_blocks": 900,
        "max_scheduled_tokens": 1024,
        "prefix_caching": False,
    }


def test_same_dtype_profile_cannot_share_a_different_lm_head(tmp_path) -> None:
    draft_dir, target_dir, embed_w = _write_checkpoints(tmp_path)
    src = tmp_path / "source"
    other = "model_profile.onnx"
    tensors = _write_target_package(
        src,
        decoders=(("model.onnx", TensorProto.FLOAT16), (other, TensorProto.FLOAT16)),
        profiles=[_tier("40g", 40 * GIB, 48 * GIB - 1, model={"decoder": {"filename": other}})],
    )
    graph = onnx.load(src / other)
    name = "lm_head.MatMul.weight_scales"
    initializer = next(init for init in graph.graph.initializer if init.name == name)
    changed = tensors[name].copy()
    changed.flat[0] = 2 if changed.flat[0] != 2 else 4
    initializer.CopyFrom(_tensor(name, changed))
    _save_external(graph, src / other, "weights/profile.data")

    target = inspect_target_package(src)
    dst = tmp_path / "out"
    with pytest.raises(ValueError, match=r"LM head tensor .* holds different bytes than model_profile\.onnx"):
        build_packages([(target, dst, INT4_VARIANT)], draft_dir, target_dir, embed_w)
    assert not dst.exists()
    assert not list(tmp_path.glob(".out.*"))


def test_package_preflight_rejects_asymmetric_int4_lm_head(tmp_path) -> None:
    src = tmp_path / "src"
    _write_target_package(src, asymmetric=True)
    with pytest.raises(ValueError, match="symmetric INT4 LM head"):
        inspect_target_package(src)


def _require_cuda_ubtree():
    """Return onnxruntime, or skip unless its CUDA provider can execute an exported UBTree graph."""
    ort = pytest.importorskip("onnxruntime")
    if "CUDAExecutionProvider" not in ort.get_available_providers() or not torch.cuda.is_available():
        pytest.skip("CUDA is required to execute the exported UBTree graph.")
    if not any(
        schema.name == "PagedAttention"
        and schema.domain == "com.microsoft"
        and schema.since_version == 1
        and schema.max_input >= 17
        and "is_causal" in schema.attributes
        for schema in ort.capi._pybind_state.get_all_operator_schema()
    ):
        pytest.skip("ONNX Runtime lacks PagedAttention support for attention_metadata and is_causal.")
    return ort


def _open_ubtree_session(ort, path: Path):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(str(path), options, providers=["CUDAExecutionProvider"])
    assert "CUDAExecutionProvider" in session.get_providers()
    return session


def _run_ubtree(ort, session, feeds: dict[str, np.ndarray], caches: dict) -> dict[str, np.ndarray]:
    """Run one drafter step. ``caches`` holds the KV cache OrtValues, which the step updates in place."""
    binding = session.io_binding()
    for name, value in feeds.items():
        binding.bind_cpu_input(name, value)
    for name, value in caches.items():
        binding.bind_ortvalue_input(name, value)
    names = [output.name for output in session.get_outputs()]
    for name in names:
        if name.startswith("present."):
            binding.bind_ortvalue_output(name, caches[name.replace("present.", "past_key_values.")])
        else:
            binding.bind_output(name, "cuda", 0)
    session.run_with_iobinding(binding)
    return dict(zip(names, binding.copy_outputs_to_cpu(), strict=True))


def test_saved_ubtree_matches_inline_embedding_reference_on_cuda(tmp_path) -> None:
    ort = _require_cuda_ubtree()
    draft_dir, target_dir, embed_w = _write_checkpoints(tmp_path, head_dim=16)
    src = tmp_path / "src"
    _write_target_package(src)
    ids = np.array([3, VOCAB_SIZE - 1, VOCAB_SIZE - 1, VOCAB_SIZE - 1], dtype=np.int64)
    rng = np.random.default_rng(42)
    feeds = {
        "input_ids": ids,
        "aux_hidden_states": (rng.standard_normal((3, 2 * HIDDEN_SIZE)) * 0.01).astype(np.float16),
        "qkv_row_map": np.array([4, 5, 6, 0, 1, 2, 3], dtype=np.int32),
        "block_row_index": np.arange(3, 7, dtype=np.int32),
        "cumulative_sequence_lengths": np.array([0, 7], dtype=np.int32),
        "past_sequence_lengths": np.array([0], dtype=np.int32),
        "block_table": np.array([[0]], dtype=np.int32),
        "attention_metadata": np.array([7, 7, 7], dtype=np.int32),
        "past_key_values.0.key": np.zeros((1, 16, 1, 16), dtype=np.float16),
        "past_key_values.0.value": np.zeros((1, 16, 1, 16), dtype=np.float16),
    }

    def export_and_run(exclude_embeds: bool) -> dict[str, np.ndarray]:
        builder = UBTreeBuilder(
            str(draft_dir),
            str(target_dir),
            ir.DataType.FLOAT16,
            paged_block_size=16,
            max_position_embeddings=128,
            filename=f"ubtree-{exclude_embeds}.onnx",
            lm_head_quant={"bits": 4, "block_size": 32, "adopt_target": True},
            compute_dtype=ir.DataType.FLOAT16,
            exclude_embeds=exclude_embeds,
            skip_lm_head_weight=True,
        )
        builder.make_model()
        builder.adopt_target_tensors(str(src / "model.onnx"))
        builder.save_model(str(tmp_path))
        session = _open_ubtree_session(ort, tmp_path / builder.filename)
        inputs = dict(feeds)
        if exclude_embeds:
            inputs["inputs_embeds"] = embed_w.to(torch.float16).numpy()[ids]
        caches = {
            name: ort.OrtValue.ortvalue_from_numpy(inputs.pop(name), "cuda", 0)
            for name in list(inputs)
            if name.startswith("past_key_values.")
        }
        return _run_ubtree(ort, session, inputs, caches)

    expected = export_and_run(False)
    actual = export_and_run(True)
    assert actual["draft_candidate_ids"].shape == (1, 3, 8)
    np.testing.assert_array_equal(actual["draft_candidate_ids"], expected["draft_candidate_ids"])
    for name in ("draft_scores", "present.0.key", "present.0.value"):
        assert np.isfinite(actual[name]).all()
        assert np.any(actual[name] != 0)
        np.testing.assert_array_equal(actual[name], expected[name])


class _TorchUBTree:
    """UBTree draft model in float32 PyTorch, written from the published model rather than from the ONNX builder.

    A pre-norm Qwen3 block attends without a mask to a growing cache of projected target features and to itself. The
    selector scores each (predecessor, successor) candidate pair as
    ``exp(unary) * lm_head_logit(successor) + exp(correction) * sum_r pred_r * hidden_r * succ_r``.
    """

    def __init__(self, draft_dir: Path, target_dir: Path):
        cfg = json.loads((draft_dir / "config.json").read_text(encoding="utf-8"))
        self.w = {name: value.float() for name, value in st.load_file(str(draft_dir / "model.safetensors")).items()}
        target = st.load_file(str(target_dir / "model.safetensors"))
        self.embedding, self.lm_head = target["model.embed_tokens.weight"].float(), target["lm_head.weight"].float()
        self.num_layers, self.num_heads = cfg["num_hidden_layers"], cfg["num_attention_heads"]
        self.num_kv_heads, self.head_dim = cfg["num_key_value_heads"], cfg["head_dim"]
        self.eps, self.top_k = cfg["rms_norm_eps"], cfg["ubtree_config"]["candidate_k"]
        self.inv_freq = cfg["rope_theta"] ** (-torch.arange(0, self.head_dim, 2, dtype=torch.float64) / self.head_dim)
        self.context = [None] * self.num_layers

    def linear(self, name: str, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(x, self.w[f"{name}.weight"])

    def norm(self, name: str, x: torch.Tensor) -> torch.Tensor:
        return x / (x.square().mean(-1, keepdim=True) + self.eps).sqrt() * self.w[f"{name}.weight"]

    def rotate(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        angles = (positions[:, None].double() * self.inv_freq).float()[:, None]
        low, high = x.chunk(2, dim=-1)
        return torch.cat((low * angles.cos() - high * angles.sin(), high * angles.cos() + low * angles.sin()), dim=-1)

    def attention(self, layer: int, block: torch.Tensor, context: torch.Tensor) -> tuple[torch.Tensor, ...]:
        prefix = f"layers.{layer}.self_attn"
        past = 0 if self.context[layer] is None else self.context[layer][0].shape[0]
        rows = torch.cat((context, block))
        positions = past + torch.arange(rows.shape[0])
        query = self.norm(f"{prefix}.q_norm", self.linear(f"{prefix}.q_proj", block).unflatten(-1, (-1, self.head_dim)))
        query = self.rotate(query, positions[context.shape[0] :])
        key = self.norm(f"{prefix}.k_norm", self.linear(f"{prefix}.k_proj", rows).unflatten(-1, (-1, self.head_dim)))
        key = self.rotate(key, positions)
        value = self.linear(f"{prefix}.v_proj", rows).unflatten(-1, (-1, self.head_dim))
        if past:
            key, value = (torch.cat(pair) for pair in zip(self.context[layer], (key, value), strict=True))
        committed = past + context.shape[0]
        self.context[layer] = (key[:committed], value[:committed])
        groups = self.num_heads // self.num_kv_heads
        output = torch.nn.functional.scaled_dot_product_attention(
            query.transpose(0, 1), *(t.repeat_interleave(groups, dim=1).transpose(0, 1) for t in (key, value))
        )
        return self.linear(f"{prefix}.o_proj", output.transpose(0, 1).flatten(1)), key, value

    def factors(self, role: str, tokens: torch.Tensor) -> torch.Tensor:
        # The published model materializes these tables in the checkpoint's BF16, unlike the rest of this reference.
        prefix = f"ubtree_selector.tied_token_factorizer.{role}_mlp"
        project_in, project_out = (self.w[f"{prefix}.{end}_projection.weight"].bfloat16() for end in ("input", "output"))
        hidden = torch.nn.functional.linear(self.embedding.bfloat16(), project_in)
        return torch.nn.functional.linear(torch.nn.functional.silu(hidden), project_out)[tokens].float()

    @torch.inference_mode()
    def step(self, aux: torch.Tensor, block_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        context = self.norm("hidden_norm", self.linear("fc", aux))
        x = self.embedding[block_ids]
        outputs = {}
        for i in range(self.num_layers):
            attention, outputs[f"present.{i}.key"], outputs[f"present.{i}.value"] = self.attention(
                i, self.norm(f"layers.{i}.input_layernorm", x), context
            )
            x = x + attention
            h = self.norm(f"layers.{i}.post_attention_layernorm", x)
            gate = torch.nn.functional.silu(self.linear(f"layers.{i}.mlp.gate_proj", h))
            x = x + self.linear(f"layers.{i}.mlp.down_proj", gate * self.linear(f"layers.{i}.mlp.up_proj", h))
        hidden = self.norm("norm", x)[1:]

        unary, candidates = (hidden @ self.lm_head.T).topk(self.top_k)
        predecessors = torch.cat((block_ids[:1].expand(1, self.top_k), candidates[:-1]))
        correction = torch.einsum(
            "dpr,dr,dsr->dps",
            self.factors("predecessor", predecessors),
            self.linear("ubtree_selector.hidden_projection", hidden),
            self.factors("successor", candidates),
        )
        unary_scale, correction_scale = (
            self.w[f"ubtree_selector.depth_conditioner.{name}_log_scale"].exp()[:, None, None]
            for name in ("unary", "correction")
        )
        outputs["draft_candidate_ids"] = candidates[None]
        outputs["draft_scores"] = (unary_scale * unary[:, None] + correction_scale * correction).log_softmax(-1)[None]
        return outputs


def test_saved_ubtree_matches_pytorch_reference_on_cuda(tmp_path) -> None:
    ort = _require_cuda_ubtree()
    draft_dir, target_dir, _ = _write_checkpoints(tmp_path, head_dim=16)

    # Two layers, distinct norms and per-depth scales, an untied LM head, and weights that keep activations near one.
    config = json.loads((draft_dir / "config.json").read_text(encoding="utf-8"))
    config["num_hidden_layers"] = 2
    (draft_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    weights = st.load_file(str(draft_dir / "model.safetensors"))
    weights.update({k.replace("layers.0.", "layers.1."): v for k, v in weights.items() if k.startswith("layers.0.")})
    generator = torch.Generator().manual_seed(1)

    def random_like(name: str, value: torch.Tensor) -> torch.Tensor:
        noise = torch.randn(value.shape, generator=generator)
        if value.ndim == 2:
            return (noise / value.shape[1] ** 0.5).to(value.dtype)
        return (0.3 * noise + (0.0 if name.endswith("log_scale") else 1.0)).to(value.dtype)

    st.save_file({k: random_like(k, v) for k, v in weights.items()}, str(draft_dir / "model.safetensors"))
    st.save_file(
        {
            name: torch.randn(VOCAB_SIZE, HIDDEN_SIZE, generator=generator).to(torch.bfloat16)
            for name in ("model.embed_tokens.weight", "lm_head.weight")
        },
        str(target_dir / "model.safetensors"),
    )

    page = 16
    builder = UBTreeBuilder(
        str(draft_dir),
        str(target_dir),
        ir.DataType.FLOAT16,
        paged_block_size=page,
        max_position_embeddings=128,
        compute_dtype=ir.DataType.FLOAT16,
        exclude_embeds=False,
    )
    builder.make_model()
    builder.save_model(str(tmp_path))
    session = _open_ubtree_session(ort, tmp_path / builder.filename)
    reference = _TorchUBTree(draft_dir, target_dir)

    # Swapped physical pages; the second step reads the context that the first one cached, across the page boundary.
    block_table = np.array([[1, 0]], dtype=np.int32)
    caches = {
        f"past_key_values.{i}.{kind}": ort.OrtValue.ortvalue_from_numpy(
            np.zeros((2, page, reference.num_kv_heads, reference.head_dim), dtype=np.float16), "cuda", 0
        )
        for i in range(reference.num_layers)
        for kind in ("key", "value")
    }
    block = config["block_size"]
    past = 0
    for context, anchor in ((14, 3), (5, 11)):
        aux = torch.randn(context, 2 * HIDDEN_SIZE, generator=generator).to(torch.float16)
        ids = torch.tensor([anchor] + [config["mask_token_id"]] * (block - 1))
        rows = context + block
        actual = _run_ubtree(
            ort,
            session,
            {
                "input_ids": ids.numpy(),
                "aux_hidden_states": aux.numpy(),
                "qkv_row_map": np.r_[block:rows, 0:block].astype(np.int32),
                "block_row_index": np.arange(context, rows, dtype=np.int32),
                "cumulative_sequence_lengths": np.array([0, rows], dtype=np.int32),
                "past_sequence_lengths": np.array([past], dtype=np.int32),
                "block_table": block_table,
                "attention_metadata": np.array([rows, past + rows, past + rows], dtype=np.int32),
            },
            caches,
        )
        expected = {name: value.numpy() for name, value in reference.step(aux.float(), ids).items()}
        np.testing.assert_array_equal(actual["draft_candidate_ids"], expected["draft_candidate_ids"])
        np.testing.assert_allclose(actual["draft_scores"], expected["draft_scores"], atol=0.05, err_msg=f"past={past}")
        for name in (f"present.{i}.{kind}" for i in range(reference.num_layers) for kind in ("key", "value")):
            cached = actual[name][block_table[0]].reshape(-1, *actual[name].shape[2:])[: past + rows]
            np.testing.assert_allclose(cached, expected[name], atol=0.01, err_msg=f"{name}, past={past}")
        past += context


@pytest.mark.parametrize("drafter_key", ["ubtree", "dflash2"])
def test_runtime_profile_rejects_unsupported_drafter_options(tmp_path, drafter_key) -> None:
    src = tmp_path / "src"
    _write_target_package(src)
    target = inspect_target_package(src)
    cfg = {
        "runtime_profiles": [
            {"id": "test-profile", "overlay": {"model": {drafter_key: {"session_options": {}}}}}
        ]
    }

    with pytest.raises(ValueError, match=rf"test-profile.*model\.{drafter_key}.*filename"):
        update_runtime_profiles(cfg, target, target.drafter_names(), EXL3_VARIANT)


@pytest.mark.parametrize(
    ("profile_ids", "match"),
    [
        ((BATCH4_PROFILE_ID,), "reserved for batch-4 tuning"),
        (("large", "large"), "duplicate runtime profile id"),
        (("large", "larger"), "runtime profile eligibility ranges overlap"),
    ],
)
def test_invalid_final_profile_prevents_staging_any_variant(tmp_path, monkeypatch, profile_ids, match):
    first_src, second_src = tmp_path / "first-src", tmp_path / "second-src"
    _write_target_package(first_src)
    _write_target_package(
        second_src,
        profiles=[_tier(profile_id, 40 * GIB, 48 * GIB, search={"chunk_size": 1024}) for profile_id in profile_ids],
    )
    first_dst, second_dst = tmp_path / "first-dst", tmp_path / "second-dst"
    first_dst.mkdir()
    (first_dst / "genai_config.json").write_bytes(b"old config")
    (first_dst / "model.onnx").write_bytes(b"old graph")
    monkeypatch.setattr(
        "build_packages_ubtree.make_staging_dir", lambda _: pytest.fail("profiles must be checked before staging")
    )

    packages = [
        (inspect_target_package(first_src), first_dst, INT4_VARIANT),
        (inspect_target_package(second_src), second_dst, EXL3_VARIANT),
    ]
    with pytest.raises(ValueError, match=match):
        build_packages(packages, tmp_path / "draft", tmp_path / "reference", None)
    assert (first_dst / "genai_config.json").read_bytes() == b"old config"
    assert (first_dst / "model.onnx").read_bytes() == b"old graph"
    assert not second_dst.exists()


def test_profile_clipping_rejects_an_empty_final_memory_range(tmp_path):
    src = tmp_path / "src"
    profile = _tier("lower", 24 * GIB, 32 * GIB, search={"chunk_size": 1024})
    profile["eligibility"]["minimum_free_device_memory_bytes"] = 30 * GIB
    _write_target_package(src, profiles=[profile])
    with pytest.raises(ValueError, match=r"'lower' has an empty memory eligibility range"):
        prepare_package_config(inspect_target_package(src), INT4_VARIANT)


@pytest.mark.parametrize("failure", ["write", "publish"])
def test_failed_package_rebuild_preserves_existing_package(tmp_path, monkeypatch, failure):
    draft, reference, embed_weight = _write_checkpoints(tmp_path)
    src, dst = tmp_path / "src", tmp_path / "dst"
    _write_target_package(src)
    dst.mkdir()
    original = {"genai_config.json": b"old config", "model.onnx": b"old graph", "ubtree.onnx.data": b"old weights"}
    for filename, data in original.items():
        (dst / filename).write_bytes(data)

    if failure == "write":
        write_text = Path.write_text

        def fail_config(self, *args, **kwargs):
            if self.name == "genai_config.json" and self.parent.name.startswith(".dst.staging-"):
                assert (self.parent / "ubtree.onnx.data").is_file()
                assert (dst / "genai_config.json").read_bytes() == original["genai_config.json"]
                raise OSError("injected config write failure")
            return write_text(self, *args, **kwargs)

        monkeypatch.setattr(Path, "write_text", fail_config)
    else:
        rename = Path.rename

        def fail_publish(self, target):
            if self.name.startswith(".dst.staging-") and target == dst:
                assert (self / "genai_config.json").is_file()
                raise OSError("injected publish rename failure")
            return rename(self, target)

        monkeypatch.setattr(Path, "rename", fail_publish)

    with pytest.raises(OSError, match="injected"):
        build_packages([(inspect_target_package(src), dst, INT4_VARIANT)], draft, reference, embed_weight)
    assert {path.name: path.read_bytes() for path in dst.iterdir()} == original
    assert not list(tmp_path.glob(".dst.*"))


def test_exl3_package_adopts_matmul_packed_head_per_decoder_dtype(tmp_path) -> None:
    draft_dir, target_dir, embed_w = _write_checkpoints(tmp_path)
    src = tmp_path / "src"
    stale = {
        "model": {
            "decoder": {"filename": "model_int8kv.onnx"},
            "ubtree": {"filename": "old-ubtree.onnx"},
        }
    }
    tensors = _write_target_package(
        src,
        head="packed",
        decoders=(("model.onnx", TensorProto.FLOAT16), ("model_int8kv.onnx", TensorProto.BFLOAT16)),
        profiles=[_tier("30-to-less-than-40-gib", 30 * GIB, 40 * GIB - 1, **stale)],
        model_extra={"dspark": {"filename": "old-dspark.onnx"}},
    )
    profile_decoder = src / "model_int8kv.onnx"
    profile_graph = onnx.load(profile_decoder, load_external_data=False)
    original_blob = src / "weights/model-00001-of-00001.data"
    profile_blob = src / "weights/int8kv.data"
    profile_blob.write_bytes(b"padding!" + original_blob.read_bytes())
    for initializer in profile_graph.graph.initializer:
        for entry in initializer.external_data:
            if entry.key == "location":
                entry.value = "weights/int8kv.data"
            elif entry.key == "offset":
                entry.value = str(int(entry.value) + 8)
    onnx.save(profile_graph, profile_decoder)
    target = inspect_target_package(src)
    assert target.decoders == ["model.onnx", "model_int8kv.onnx"]
    assert not (src / "model_exl3_target.safetensors").exists()

    dst = tmp_path / "dst"
    build_packages([(target, dst, EXL3_VARIANT)], draft_dir, target_dir, embed_w)

    for name, dtype in (("ubtree.onnx", TensorProto.FLOAT16), ("ubtree_bf16.onnx", TensorProto.BFLOAT16)):
        head = _lm_head_node(dst / name)
        assert head.op_type == "MatMulPacked"
        assert list(head.input[1:]) == ["lm_head.trellis", "", "lm_head.suh", "lm_head.svh"]
        assert {a.name: helper.get_attribute_value(a) for a in head.attribute}["packed_type"] == 3
        _assert_self_contained(dst / name)
        graph = onnx.load(str(dst / name), load_external_data=False).graph
        assert {v.name: v.type.tensor_type.elem_type for v in graph.input}["aux_hidden_states"] == dtype

    cfg = json.loads((dst / "genai_config.json").read_text(encoding="utf-8"))
    assert "dspark" not in cfg["model"]
    shared = [r for r in cfg["model"]["dflash2"]["shared_initializers"] if r["name"].startswith("lm_head.")]
    assert {r["name"] for r in shared} == {"lm_head.trellis", "lm_head.suh", "lm_head.svh"}
    for record in shared:
        assert _shared_bytes(dst, record) == tensors[record["name"]].tobytes()
    profiles = {p["id"]: p for p in cfg["runtime_profiles"]}
    profile_model = profiles["30-to-less-than-40-gib"]["overlay"]["model"]
    assert "ubtree" not in profile_model
    assert profile_model["dflash2"] == {"filename": "ubtree_bf16.onnx"}
    batch4 = profiles[BATCH4_PROFILE_ID]["overlay"]["model"]
    assert batch4["decoder"] == {"filename": "model_int8kv.onnx"}
    assert batch4["dflash2"] == {"filename": "ubtree_bf16.onnx"}
    assert _matching_profiles(cfg["runtime_profiles"], RTX_5090_TOTAL_BYTES) == [BATCH4_PROFILE_ID]
    assert _matching_profiles(cfg["runtime_profiles"], 34 * GIB) == ["30-to-less-than-40-gib"]


@pytest.mark.parametrize(
    "decoder_overlay, field",
    [({"filename": "model_32g.onnx"}, "filename"), ({"session_options": {"offload": "required"}}, "session_options")],
)
def test_batch4_rejects_displacing_int4_decoder_overrides(tmp_path, decoder_overlay, field):
    source = tmp_path / "source"
    _write_target_package(
        source,
        decoders=(("model.onnx", TensorProto.FLOAT16), ("model_32g.onnx", TensorProto.FLOAT16)),
        profiles=[
            _tier("32-to-less-than-40-gib", 32 * GIB, 40 * GIB - 1, model={"decoder": decoder_overlay}),
        ],
    )
    target = inspect_target_package(source)
    with pytest.raises(ValueError, match=rf"32-to-less-than-40-gib.*displace model\.decoder\.{field}"):
        update_runtime_profiles(copy.deepcopy(target.cfg), target, target.drafter_names(), INT4_VARIANT)


def test_target_with_generated_drafter_name_is_rejected(tmp_path) -> None:
    src = tmp_path / "src"
    _write_target_package(src, decoders=(("ubtree.onnx", TensorProto.FLOAT16),))

    with pytest.raises(ValueError, match="conflicts with generated UBTree files"):
        inspect_target_package(src)


@pytest.mark.parametrize(
    ("data_file", "length", "error", "match"),
    [
        ("weights/missing.bin", "1", FileNotFoundError, "does not exist"),
        ("../outside.bin", "1", ValueError, "package-relative"),
        ("embeds/table.bin", "4097", ValueError, "byte range exceeds"),
        ("tokenizer.json", "-1", ValueError, "unsigned decimal strings"),
        ("genai_config.json", "1", ValueError, "conflicts with generated UBTree files"),
    ],
)
def test_target_validates_retained_shared_initializer_files(tmp_path, data_file, length, error, match) -> None:
    src = tmp_path / "src"
    _write_target_package(src)
    config_path = src / "genai_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["model"]["embedding"]["shared_initializers"] = [
        {"name": "weight", "data_file": data_file, "length": length}
    ]
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(error, match=match):
        inspect_target_package(src)


def test_target_sidecar_named_genai_config_is_rejected(tmp_path) -> None:
    src = tmp_path / "src"
    _write_target_package(src)
    graph_path = src / "model.onnx"
    graph = onnx.load(str(graph_path), load_external_data=False)
    for initializer in graph.graph.initializer:
        for entry in initializer.external_data:
            if entry.key == "location":
                entry.value = "genai_config.json"
    onnx.save_model(graph, str(graph_path))

    config_path = src / "genai_config.json"
    config = config_path.read_bytes()
    sidecar_size = (src / "weights" / "model-00001-of-00001.data").stat().st_size
    config_path.write_bytes(config + b" " * max(0, sidecar_size - len(config)))

    with pytest.raises(ValueError, match="genai_config.json.*conflicts with generated UBTree files"):
        inspect_target_package(src)


def test_target_without_shared_embedding_is_rejected(tmp_path) -> None:
    src = tmp_path / "src"
    _write_target_package(src)
    config_path = src / "genai_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    del config["model"]["embedding"]
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match=r"UBTree requires model\.embedding\.filename"):
        inspect_target_package(src)


def test_multimodal_target_is_rejected_before_output(tmp_path, monkeypatch) -> None:
    src = tmp_path / "src"
    _write_target_package(src, model_extra={"vision": {"filename": "vision.onnx"}})
    dst = tmp_path / "dst"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_packages_ubtree.py",
            "--src-int4-pkg",
            str(src),
            "--dst-int4-pkg",
            str(dst),
            "--ubtree-ckpt",
            str(tmp_path / "draft"),
            "--target-bf16-dir",
            str(tmp_path / "reference"),
        ],
    )
    with pytest.raises(ValueError, match=r"model\.vision.*text-only"):
        main()
    assert not dst.exists()

    text = {"model": {"decoder": {}}, "runtime_profiles": [{"id": "p", "overlay": {"model": {"speech": {}}}}]}
    with pytest.raises(ValueError, match=r"runtime profile 'p' model\.speech"):
        require_text_only_target(text)
    with pytest.raises(ValueError, match=r"model\.decoder\.pipeline"):
        require_text_only_target({"model": {"decoder": {"pipeline": [{}]}}})


def test_paged_block_size_follows_target_config() -> None:
    assert paged_block_size({"engine": {"dynamic_batching": {"block_size": 128}}}) == 128
    assert paged_block_size({"engine": {"dynamic_batching": {}}}) == 256
    with pytest.raises(ValueError, match="dynamic_batching"):
        paged_block_size({"engine": {}})
    with pytest.raises(ValueError, match="positive integer"):
        paged_block_size({"engine": {"dynamic_batching": {"block_size": 0}}})
    mismatched = {
        "engine": {"dynamic_batching": {"block_size": 128}},
        "runtime_profiles": [{"id": "big", "overlay": {"engine": {"dynamic_batching": {"block_size": 256}}}}],
    }
    with pytest.raises(ValueError, match="'big' changes the KV page size to 256"):
        paged_block_size(mismatched)


@pytest.mark.parametrize(
    ("location", "offset", "length", "match"),
    [
        ("../outside.bin", 0, 16, "unsafe external data location"),
        (None, 0, 16, "unsafe external data location"),
        ("missing.bin", 0, 16, "does not exist"),
        ("data.bin", 8, 16, "range exceeds"),
        ("data.bin", 0, 8, "range is too small"),
    ],
)
def test_link_onnx_with_external_data_rejects_unsafe_sidecars(tmp_path, location, offset, length, match) -> None:
    src = tmp_path / "pkg" / "src"
    dst = tmp_path / "pkg" / "dst"
    src.mkdir(parents=True)
    (src / "data.bin").write_bytes(bytes(16))
    (tmp_path / "pkg" / "outside.bin").write_bytes(bytes(16))
    if location is None:
        location = str((tmp_path / "pkg" / "outside.bin").resolve())
    tensor = TensorProto(name="w", data_type=TensorProto.FLOAT, dims=[4], data_location=TensorProto.EXTERNAL)
    for key, value in (("location", location), ("offset", str(offset)), ("length", str(length))):
        entry = tensor.external_data.add()
        entry.key, entry.value = key, value
    model = _make_model(
        [helper.make_node("Identity", ["w"], ["y"])],
        [],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [4])],
        [tensor],
    )
    onnx.save_model(model, str(src / "graph.onnx"))

    with pytest.raises(ValueError, match=match):
        link_onnx_with_external_data(src, dst, "graph.onnx")
    assert not dst.exists()


def test_batch4_tier_auto_selects_on_32_gib_devices() -> None:
    profiles = [
        _tier("24-to-less-than-32-gib", 24 * GIB, 32 * GIB - 1),
        _tier("32-to-less-than-40-gib", 32 * GIB, 40 * GIB - 1),
        {"id": "igpu", "eligibility": {"minimum_total_device_memory_bytes": 0, "is_integrated": True}},
    ]
    batch4 = _tier(BATCH4_PROFILE_ID, 30 * GIB, 34 * GIB - 1)
    insert_memory_tier(profiles, batch4, {})
    for total in (32 * GIB, RTX_5090_TOTAL_BYTES, 30 * GIB, 34 * GIB - 1):
        assert _matching_profiles(profiles, total) == [BATCH4_PROFILE_ID]
    assert _matching_profiles(profiles, 30 * GIB - 1) == ["24-to-less-than-32-gib"]
    assert _matching_profiles(profiles, 34 * GIB) == ["32-to-less-than-40-gib"]
    assert _matching_profiles(profiles, 32 * GIB, integrated=True) == ["igpu"]

    with pytest.raises(ValueError, match="cannot make room"):
        insert_memory_tier([_tier("inner", 31 * GIB, 33 * GIB)], copy.deepcopy(batch4), {})
    with pytest.raises(ValueError, match="cannot make room"):
        insert_memory_tier([_tier("outer", 16 * GIB, 64 * GIB)], copy.deepcopy(batch4), {})


def test_batch4_tier_rejects_clipping_device_type_coverage() -> None:
    unrestricted = _tier("24-to-less-than-32-gib", 24 * GIB, 32 * GIB - 1)
    del unrestricted["eligibility"]["is_integrated"]
    profiles = [unrestricted]
    with pytest.raises(ValueError, match="24-to-less-than-32-gib.*is_integrated"):
        insert_memory_tier(profiles, _tier(BATCH4_PROFILE_ID, 30 * GIB, 34 * GIB - 1), {})
    assert _matching_profiles(profiles, 31 * GIB, integrated=True) == ["24-to-less-than-32-gib"]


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
    sys.exit(pytest.main([__file__, "-q"]))
