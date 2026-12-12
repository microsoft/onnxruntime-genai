#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Build Qwen3.8-27B / MSR-Code-1 + UBTree ONNX Runtime GenAI model packages.

The source target packages must already be exported for tree verification (model builder options
``use_paged_attention=true state_update_capacity=32 tree_verification=true``); this tool checks that
contract, adds the UBTree drafters, and never edits the target graph or its decoder bindings.
"""

from __future__ import annotations

import argparse
import copy
import filecmp
import json
import os
import shutil
import sys
import time
from pathlib import Path

import onnx
import onnx_ir as ir
import safetensors.torch as st
from onnx import TensorProto, helper

TOOLS_PYTHON = Path(__file__).resolve().parents[1]
if str(TOOLS_PYTHON) not in sys.path:
    sys.path.insert(0, str(TOOLS_PYTHON))
GENAI_PY_MODELS = Path(__file__).resolve().parents[3] / "src" / "python" / "py" / "models"
if str(GENAI_PY_MODELS) not in sys.path:
    sys.path.insert(0, str(GENAI_PY_MODELS))

from builders.base import TREE_PARENT_IDS_INPUT_INDEX  # noqa: E402
from builders.ubtree import UBTreeBuilder  # noqa: E402
from qwen38_flash_next.package_paths import reject_output_overlap  # noqa: E402

STATE_UPDATE_CAPACITY = 32
# Qwen3.8-27B / MSR-Code-1: 16 full-attention layers and 48 linear-attention layers.
EXPECTED_TREE_OP_COUNTS = {"PagedAttention": 16, "VarlenCausalConvWithState": 48, "GatedDeltaNet": 48}
TARGET_EXPORT_HINT = (
    "export the target with the model builder options "
    f"use_paged_attention=true state_update_capacity={STATE_UPDATE_CAPACITY} tree_verification=true"
)


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def share_identical_file(path: Path, existing: Path) -> bool:
    """Replace ``path`` with a link to ``existing`` when both hold the same bytes."""
    if path.stat().st_size != existing.stat().st_size or not filecmp.cmp(path, existing, shallow=False):
        return False
    link_or_copy(existing, path)
    return True


def external_data_info(tensor: onnx.TensorProto) -> dict[str, str]:
    return {entry.key: entry.value for entry in tensor.external_data}


def external_data_files(model: onnx.ModelProto) -> set[str]:
    """Return the external-data locations referenced anywhere in ``model`` (including subgraphs)."""
    files = set()
    for tensor in onnx.external_data_helper._get_all_tensors(model):
        if tensor.data_location == TensorProto.EXTERNAL:
            location = external_data_info(tensor).get("location")
            if location:
                files.add(location)
    return files


def link_onnx_with_external_data(src_dir: Path, dst_dir: Path, onnx_name: str) -> None:
    """Link ``onnx_name`` and every external-data sidecar it references from ``src_dir`` into ``dst_dir``."""
    src_onnx = src_dir / onnx_name
    link_or_copy(src_onnx, dst_dir / onnx_name)
    for location in sorted(external_data_files(onnx.load(str(src_onnx), load_external_data=False))):
        src_file = src_dir / location
        if not src_file.is_file():
            raise FileNotFoundError(f"{src_onnx}: external data file {location!r} does not exist")
        dst_file = dst_dir / location
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        link_or_copy(src_file, dst_file)


def require_external_data_in_package(onnx_path: Path) -> None:
    """Fail when a saved graph references external data that is missing from its package directory."""
    model = onnx.load(str(onnx_path), load_external_data=False)
    missing = sorted(loc for loc in external_data_files(model) if not (onnx_path.parent / loc).is_file())
    if missing:
        raise FileNotFoundError(f"{onnx_path}: missing external data files {missing}")


def shared_initializer_records(tensors: list[onnx.TensorProto]) -> list[dict]:
    """Describe externally stored tensors as genai_config ``shared_initializers`` records."""
    records = []
    for tensor in tensors:
        info = external_data_info(tensor)
        if tensor.data_location != TensorProto.EXTERNAL or "location" not in info:
            raise ValueError(f"{tensor.name}: shared drafter initializers must be stored as external data")
        length = info.get("length")
        if length is None:
            itemsize = helper.tensor_dtype_to_np_dtype(tensor.data_type).itemsize
            count = 1
            for dim in tensor.dims:
                count *= int(dim)
            length = str(count * itemsize)
        records.append(
            {
                "name": tensor.name,
                "data_file": info["location"],
                "offset": info.get("offset", "0"),
                "length": length,
                "data_type": int(tensor.data_type),
                "shape": [int(dim) for dim in tensor.dims],
            }
        )
    return records


def merge_shared_initializers(existing: list[dict], records: list[dict]) -> list[dict]:
    merged = list(existing)
    names = {entry["name"] for entry in merged}
    merged.extend(record for record in records if record["name"] not in names)
    return merged


def retarget_lm_head(
    drafter: onnx.ModelProto,
    drafter_node: onnx.NodeProto,
    target: onnx.ModelProto,
    target_node: onnx.NodeProto,
) -> list[onnx.TensorProto]:
    """Make ``drafter_node`` run the target LM head: same operator, weight inputs, and attributes.

    The activation input stays the drafter's own. Every weight input of the target node is copied
    into the drafter graph with its external-data record, and the copied tensors are returned so the
    caller can register them as shared initializers.
    """
    target_inits = {init.name: init for init in target.graph.initializer}
    drafter_inits = {init.name: init for init in drafter.graph.initializer}
    copied = []
    for name in target_node.input[1:]:
        if not name:
            continue
        if name not in target_inits:
            raise ValueError(f"target LM head input {name!r} is not an initializer")
        if name not in drafter_inits:
            drafter.graph.initializer.append(copy.deepcopy(target_inits[name]))
        copied.append(target_inits[name])

    act_in = drafter_node.input[0]
    drafter_node.op_type = target_node.op_type
    drafter_node.domain = target_node.domain
    del drafter_node.input[:]
    drafter_node.input.extend([act_in, *target_node.input[1:]])
    del drafter_node.attribute[:]
    drafter_node.attribute.extend(copy.deepcopy(target_node.attribute))
    return copied


def relocate_external_data(model: onnx.ModelProto, old_location: str, new_location: str) -> None:
    """Point every initializer stored in ``old_location`` at ``new_location`` instead."""
    for tensor in model.graph.initializer:
        if tensor.data_location != TensorProto.EXTERNAL:
            continue
        for entry in tensor.external_data:
            if entry.key == "location" and entry.value == old_location:
                entry.value = new_location


def require_tree_target(onnx_path: Path, capacity: int = STATE_UPDATE_CAPACITY) -> None:
    """Fail unless the target graph was exported for UBTree tree verification.

    The model builder's ``tree_verification`` option declares ``tree_parent_ids`` and binds it to every
    tree-aware op; this package tool only checks that contract and never edits the target graph.
    """
    graph = onnx.load(str(onnx_path), load_external_data=False).graph
    tree_input = next((value for value in graph.input if value.name == "tree_parent_ids"), None)
    if (
        tree_input is None
        or tree_input.type.tensor_type.elem_type != TensorProto.INT32
        or len(tree_input.type.tensor_type.shape.dim) != 1
    ):
        raise ValueError(f"{onnx_path}: missing the int32 rank-1 tree_parent_ids input; {TARGET_EXPORT_HINT}")

    counts = dict.fromkeys(TREE_PARENT_IDS_INPUT_INDEX, 0)
    for node in graph.node:
        index = TREE_PARENT_IDS_INPUT_INDEX.get(node.op_type)
        if index is None:
            continue
        counts[node.op_type] += 1
        if len(node.input) <= index or node.input[index] != "tree_parent_ids":
            raise ValueError(f"{onnx_path}: {node.name} does not read tree_parent_ids at input {index}")
        if node.op_type != "PagedAttention":
            attrs = {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}
            if attrs.get("state_update_capacity") != capacity:
                raise ValueError(
                    f"{onnx_path}: {node.name} captures {attrs.get('state_update_capacity', 0)} state updates, "
                    f"not {capacity}; {TARGET_EXPORT_HINT}"
                )
    if counts != EXPECTED_TREE_OP_COUNTS:
        raise ValueError(f"{onnx_path}: expected tree-aware ops {EXPECTED_TREE_OP_COUNTS}, got {counts}")


def require_tree_target_config(cfg: dict, capacity: int = STATE_UPDATE_CAPACITY) -> None:
    """Fail unless the target genai_config binds tree_parent_ids and the UBTree state-update capacity."""
    decoder = cfg["model"]["decoder"]
    if decoder.get("inputs", {}).get("tree_parent_ids") != "tree_parent_ids":
        raise ValueError(f"genai_config.json does not bind model.decoder.inputs.tree_parent_ids; {TARGET_EXPORT_HINT}")
    capacities = {decoder.get("state_update_capacity")}
    capacities.update(
        group["state_update"].get("capacity") for group in decoder.get("state_groups", []) if "state_update" in group
    )
    if capacities != {capacity}:
        raise ValueError(
            f"genai_config.json state-update capacities {capacities} are not {capacity}; {TARGET_EXPORT_HINT}"
        )


def link_tree_target(src_pkg: Path, dst_pkg: Path, onnx_name: str) -> None:
    require_tree_target(src_pkg / onnx_name)
    link_onnx_with_external_data(src_pkg, dst_pkg, onnx_name)
    print(f"  Linked tree-verification target graph: {onnx_name}")


def build_ubtree_drafter(
    out_dir: Path,
    ubtree_ckpt: Path,
    target_bf16_dir: Path,
    embed_weight,
    io_dtype: ir.DataType,
    filename: str = "ubtree.onnx",
) -> None:
    """Export the UBTree drafter with ``io_dtype`` I/O; its LM head is wired to the target afterwards."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_f in (out_dir / filename, out_dir / f"{filename}.data"):
        if old_f.exists():
            old_f.unlink()

    builder = UBTreeBuilder(
        draft_dir=str(ubtree_ckpt),
        target_dir=str(target_bf16_dir),
        io_dtype=io_dtype,
        paged_block_size=256,
        max_position_embeddings=262144,
        filename=filename,
        quant={"bits": 4, "block_size": 32, "prepack": 0},
        lm_head_quant={"bits": 4, "block_size": 32, "adopt_target": True},
        ep="cuda",
        compute_dtype=ir.DataType.BFLOAT16,
        exclude_embeds=True,
        embed_weight=embed_weight,
        skip_lm_head_weight=True,
    )
    builder.cache_dir = str(out_dir / "_tmp_cache")
    os.makedirs(builder.cache_dir, exist_ok=True)
    builder.make_model()
    # The LM head is retargeted onto the target's weights after saving, so the drafter data file stores
    # only UBTree's own weights (~1.28 GB) and the LM head points directly at the target's data file.
    builder.lm_head_adoption = None
    builder.save_model(str(out_dir))
    shutil.rmtree(builder.cache_dir, ignore_errors=True)


def wire_int4_lm_head_onto_ubtree(ubtree_onnx: Path, target_onnx: Path) -> list[dict]:
    """Point the UBTree LM head at the target's INT4 LM head weights in the same package.

    The copied initializers keep their external-data records into the target's data file, which is
    linked into the package. They are returned as ``shared_initializers`` records so GenAI binds the
    same device copy to the drafter instead of loading the LM head a second time.
    """
    tgt = onnx.load(str(target_onnx), load_external_data=False)
    tgt_lm_node = next(
        n
        for n in tgt.graph.node
        if n.op_type == "MatMulNBits" and len(n.input) > 1 and n.input[1] == "lm_head.MatMul.weight_Q4"
    )

    ub = onnx.load(str(ubtree_onnx), load_external_data=False)
    ub_lm_node = next(n for n in ub.graph.node if n.name == "/lm_head/MatMul")
    copied = retarget_lm_head(ub, ub_lm_node, tgt, tgt_lm_node)
    onnx.save_model(ub, str(ubtree_onnx), save_as_external_data=False)
    require_external_data_in_package(ubtree_onnx)
    return shared_initializer_records(copied)


def find_exl3_lm_head(exl3_target_onnx: Path) -> tuple[onnx.ModelProto, onnx.NodeProto]:
    tgt = onnx.load(str(exl3_target_onnx), load_external_data=False)
    tgt_lm_node = next(
        n
        for n in tgt.graph.node
        if n.op_type == "MatMulPacked" and len(n.input) > 1 and n.input[1] == "lm_head.trellis"
    )
    return tgt, tgt_lm_node


def retarget_exl3_lm_head(ubtree: onnx.ModelProto, tgt: onnx.ModelProto, tgt_lm_node: onnx.NodeProto) -> list:
    # The INT4 LM head tensors the drafter may still reference are replaced by the EXL3 target's.
    kept_inits = [i for i in ubtree.graph.initializer if not i.name.startswith("lm_head.MatMul.")]
    del ubtree.graph.initializer[:]
    ubtree.graph.initializer.extend(kept_inits)
    lm_node = next(n for n in ubtree.graph.node if n.name == "/lm_head/MatMul")
    # Reuse the target node's full input list after the activation so optional inputs (e.g. suh/svh
    # at indexes 3/4) keep their positions.
    copied = retarget_lm_head(ubtree, lm_node, tgt, tgt_lm_node)
    lm_node.name = "/ubtree/lm_head/MatMulPacked"
    return copied


def require_io_dtype(model: onnx.ModelProto, names: tuple[str, ...], dtype: int, path: Path) -> None:
    for value in model.graph.input:
        if value.name in names and value.type.tensor_type.elem_type != dtype:
            raise ValueError(f"{path}: {value.name} is {value.type.tensor_type.elem_type}, expected {dtype}")


def make_exl3_ubtree_graphs(
    base_fp16_ubtree_onnx: Path, bf16_ubtree_onnx: Path, exl3_target_onnx: Path, dst_dir: Path
) -> list[dict]:
    """Wire the EXL3 LM head onto both exported UBTree drafters and return its ``shared_initializers``.

    ``ubtree_fp16.onnx`` reuses the FP16-I/O drafter exported for the INT4 package, with its weights in
    ``ubtree_fp16.onnx.data`` (paired with the FP16-KV ``model.onnx``). ``ubtree.onnx`` is the drafter
    exported with BF16 I/O in ``dst_dir`` (paired with the INT8-KV ``model_int8kv.onnx``).
    """
    tgt, tgt_lm_node = find_exl3_lm_head(exl3_target_onnx)
    io_names = ("aux_hidden_states", "inputs_embeds")

    ub_fp16 = onnx.load(str(base_fp16_ubtree_onnx), load_external_data=False)
    require_io_dtype(ub_fp16, io_names, TensorProto.FLOAT16, base_fp16_ubtree_onnx)
    relocate_external_data(ub_fp16, "ubtree.onnx.data", "ubtree_fp16.onnx.data")
    copied = retarget_exl3_lm_head(ub_fp16, tgt, tgt_lm_node)
    onnx.save_model(ub_fp16, str(dst_dir / "ubtree_fp16.onnx"), save_as_external_data=False)

    ub_bf16 = onnx.load(str(bf16_ubtree_onnx), load_external_data=False)
    require_io_dtype(ub_bf16, io_names, TensorProto.BFLOAT16, bf16_ubtree_onnx)
    retarget_exl3_lm_head(ub_bf16, tgt, tgt_lm_node)
    onnx.save_model(ub_bf16, str(dst_dir / "ubtree.onnx"), save_as_external_data=False)

    for name in ("ubtree_fp16.onnx", "ubtree.onnx"):
        require_external_data_in_package(dst_dir / name)
    print("  Wired EXL3 LM head onto ubtree.onnx (BF16 I/O) and ubtree_fp16.onnx (FP16 I/O)")
    return shared_initializer_records(copied)


def make_ubtree_dflash2_config_section(
    filename: str, shared_inits: list[dict], tree_budget: int = 15, tree_budget_mb: int = 7
) -> dict:
    return {
        "filename": filename,
        "is_ubtree": True,
        "session_options": {
            "ep.cuda.fpa_intb_gemm": "1",
            "session.use_device_allocator_for_initializers": "1",
            "session.paged_attention.skip_input_sanitizer": "1",
            "ep.cuda.matmul_nbits_m_chunk_size": "512",
            "ep.cuda.enable_gemm_auto_tune": "1",
            "provider_options": [
                {
                    "cuda": {
                        "enable_cuda_graph": "1",
                    }
                }
            ],
        },
        "num_hidden_layers": 5,
        "num_key_value_heads": 4,
        "head_size": 256,
        "block_size": 16,
        "num_draft_tokens": 15,
        "selector_top_k": 64,
        "mask_token_id": 248319,
        "sliding_window": -1,
        "tree_budget": tree_budget,
        "tree_budget_multibatch": tree_budget_mb,
        "supertree_width": 12,
        "tree_depth_bonus": 0.0,
        "main_aux_hidden_states": "aux_hidden_states",
        "inputs": {
            "aux_hidden_states": "aux_hidden_states",
            "input_ids": "input_ids",
            "qkv_row_map": "qkv_row_map",
            "block_row_index": "block_row_index",
            "cumulative_sequence_lengths": "cumulative_sequence_lengths",
            "past_sequence_lengths": "past_sequence_lengths",
            "block_table": "block_table",
            "attention_metadata": "attention_metadata",
            "past_key_names": "past_key_values.%d.key",
            "past_value_names": "past_key_values.%d.value",
            "inputs_embeds": "inputs_embeds",
        },
        "outputs": {
            "candidate_ids": "draft_candidate_ids",
            "scores": "draft_scores",
            "present_key_names": "present.%d.key",
            "present_value_names": "present.%d.value",
        },
        "aux_hidden_state_layers": [6, 20, 34, 48, 62],
        "shared_initializers": shared_inits,
    }


def build_int4_package(
    src_int4_pkg: Path,
    dst_int4_pkg: Path,
    ubtree_ckpt: Path,
    target_bf16_dir: Path,
    embed_weight,
) -> None:
    print(f"\n=== [1/2] Building {dst_int4_pkg} ===", flush=True)
    dst_int4_pkg.mkdir(parents=True, exist_ok=True)
    for fname in (
        "chat_template.jinja",
        "config.json",
        "generation_config.json",
        "model.onnx.data",
        "tokenizer.json",
        "tokenizer_config.json",
    ):
        link_or_copy(src_int4_pkg / fname, dst_int4_pkg / fname)
    link_onnx_with_external_data(src_int4_pkg, dst_int4_pkg, "embedding.onnx")

    cfg = json.loads((src_int4_pkg / "genai_config.json").read_text(encoding="utf-8"))
    require_tree_target_config(cfg)
    link_tree_target(src_int4_pkg, dst_int4_pkg, "model.onnx")
    build_ubtree_drafter(dst_int4_pkg, ubtree_ckpt, target_bf16_dir, embed_weight, ir.DataType.FLOAT16)
    lm_head_shared = wire_int4_lm_head_onto_ubtree(dst_int4_pkg / "ubtree.onnx", dst_int4_pkg / "model.onnx")

    shared_inits = merge_shared_initializers(
        copy.deepcopy(cfg["model"]["decoder"].get("shared_initializers", [])), lm_head_shared
    )
    cfg["model"]["dflash2"] = make_ubtree_dflash2_config_section(
        "ubtree.onnx", shared_inits, tree_budget=15, tree_budget_mb=7
    )
    cfg["speculative"] = {"max_draft_tokens": 15}

    for prof in cfg.get("runtime_profiles", []):
        if prof["id"] == "32-to-less-than-40-gib":
            prof["overlay"]["engine"]["dynamic_batching"]["num_blocks"] = 900
            prof["overlay"]["engine"]["dynamic_batching"]["max_scheduled_tokens"] = 1024
    cfg.setdefault("runtime_profiles", []).append(
        {
            "id": "32g-batch4",
            "eligibility": {
                "minimum_total_device_memory_bytes": 3,
                "maximum_total_device_memory_bytes": 4,
                "is_integrated": False,
            },
            "overlay": {
                "engine": {
                    "dynamic_batching": {
                        "num_blocks": 880,
                        "max_batch_size": 4,
                        "max_scheduled_tokens": 1024,
                    }
                },
                "search": {"chunk_size": 1024},
            },
        }
    )
    (dst_int4_pkg / "genai_config.json").write_text(json.dumps(cfg, indent=4), encoding="utf-8")
    print(f"=== Completed {dst_int4_pkg} ===", flush=True)


def build_exl3_package(
    src_exl3_pkg: Path,
    dst_exl3_pkg: Path,
    base_int4_pkg: Path,
    ubtree_ckpt: Path,
    target_bf16_dir: Path,
    embed_weight,
) -> None:
    print(f"\n=== [2/2] Building {dst_exl3_pkg} ===", flush=True)
    dst_exl3_pkg.mkdir(parents=True, exist_ok=True)
    for fname in (
        "chat_template.jinja",
        "config.json",
        "embedding.safetensors",
        "exl3_export.json",
        "exl3_small_weights.data",
        "generation_config.json",
        "model_exl3_target.safetensors",
        "native_fp16_weights.data",
        "tokenizer.json",
        "tokenizer_config.json",
    ):
        link_or_copy(src_exl3_pkg / fname, dst_exl3_pkg / fname)
    for onnx_name in ("embedding.onnx", "embedding_fp16.onnx"):
        link_onnx_with_external_data(src_exl3_pkg, dst_exl3_pkg, onnx_name)

    cfg = json.loads((src_exl3_pkg / "genai_config.json").read_text(encoding="utf-8"))
    require_tree_target_config(cfg)
    for onnx_name in ("model.onnx", "model_int8kv.onnx"):
        link_tree_target(src_exl3_pkg, dst_exl3_pkg, onnx_name)
        require_external_data_in_package(dst_exl3_pkg / onnx_name)

    # The FP16-I/O drafter from the INT4 package keeps its weights; the BF16-I/O drafter is exported
    # with its own I/O dtype rather than derived from the FP16 graph.
    link_or_copy(base_int4_pkg / "ubtree.onnx.data", dst_exl3_pkg / "ubtree_fp16.onnx.data")
    build_ubtree_drafter(dst_exl3_pkg, ubtree_ckpt, target_bf16_dir, embed_weight, ir.DataType.BFLOAT16)
    lm_head_shared = make_exl3_ubtree_graphs(
        base_int4_pkg / "ubtree.onnx", dst_exl3_pkg / "ubtree.onnx", dst_exl3_pkg / "model_int8kv.onnx", dst_exl3_pkg
    )
    if share_identical_file(dst_exl3_pkg / "ubtree.onnx.data", dst_exl3_pkg / "ubtree_fp16.onnx.data"):
        print("  BF16- and FP16-I/O drafters store identical weights; linked ubtree.onnx.data")

    shared_inits = merge_shared_initializers(
        copy.deepcopy(cfg["model"]["decoder"].get("shared_initializers", [])), lm_head_shared
    )
    cfg["model"]["dflash2"] = make_ubtree_dflash2_config_section(
        "ubtree_fp16.onnx", shared_inits, tree_budget=15, tree_budget_mb=7
    )
    cfg["speculative"] = {"max_draft_tokens": 15}

    for prof in cfg.get("runtime_profiles", []):
        ov_model = prof.get("overlay", {}).get("model", {})
        if ov_model.get("dflash2", {}).get("filename") == "dflash2.onnx":
            ov_model["dflash2"]["filename"] = "ubtree.onnx"
        if prof["id"] == "30-to-less-than-40-gib":
            prof["overlay"]["engine"]["dynamic_batching"]["num_blocks"] = 1024
            prof["overlay"]["engine"]["dynamic_batching"]["max_scheduled_tokens"] = 1024

    cfg.setdefault("runtime_profiles", []).append(
        {
            "id": "32g-batch4",
            "eligibility": {
                "minimum_total_device_memory_bytes": 3,
                "maximum_total_device_memory_bytes": 4,
                "is_integrated": False,
            },
            "overlay": {
                "model": {
                    "decoder": {"filename": "model_int8kv.onnx"},
                    "dflash2": {"filename": "ubtree.onnx"},
                    "embedding": {"filename": "embedding.onnx"},
                },
                "engine": {
                    "dynamic_batching": {
                        "num_blocks": 920,
                        "max_batch_size": 4,
                        "max_scheduled_tokens": 1024,
                        "dflash2_max_snapshots": 0,
                    }
                },
                "search": {"chunk_size": 1024},
            },
        }
    )
    (dst_exl3_pkg / "genai_config.json").write_text(json.dumps(cfg, indent=4), encoding="utf-8")
    print(f"=== Completed {dst_exl3_pkg} ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ubtree-ckpt", type=Path, required=True, help="Path to HF Qwen3.8-27B-UBTree checkpoint")
    ap.add_argument("--target-bf16-dir", type=Path, required=True, help="Path to HF BF16 target checkpoint directory")
    ap.add_argument("--src-int4-pkg", type=Path, required=True, help="Source INT4 DFlash2 ONNX package directory")
    ap.add_argument("--dst-int4-pkg", type=Path, required=True, help="Output INT4 UBTree ONNX package directory")
    ap.add_argument(
        "--src-exl3-pkg", type=Path, default=None, help="Optional source EXL3 DFlash2 ONNX package directory"
    )
    ap.add_argument(
        "--dst-exl3-pkg", type=Path, default=None, help="Optional output EXL3 UBTree ONNX package directory"
    )
    ap.add_argument("--embedding-safetensors", type=Path, default=None, help="Optional embedding.safetensors path")
    args = ap.parse_args()

    inputs = {
        "--ubtree-ckpt": args.ubtree_ckpt,
        "--target-bf16-dir": args.target_bf16_dir,
        "--src-int4-pkg": args.src_int4_pkg,
        "--src-exl3-pkg": args.src_exl3_pkg,
        "--embedding-safetensors": args.embedding_safetensors,
    }
    reject_output_overlap(args.dst_int4_pkg, inputs)
    if args.src_exl3_pkg and args.dst_exl3_pkg:
        reject_output_overlap(args.dst_exl3_pkg, {**inputs, "--dst-int4-pkg": args.dst_int4_pkg})

    t0 = time.perf_counter()
    emb_path = args.embedding_safetensors or (
        args.src_exl3_pkg / "embedding.safetensors" if args.src_exl3_pkg else None
    )
    embed_weight = None
    if emb_path and emb_path.is_file():
        emb_dict = st.load_file(str(emb_path))
        embed_weight = emb_dict["model.language_model.embed_tokens.weight"]
    build_int4_package(args.src_int4_pkg, args.dst_int4_pkg, args.ubtree_ckpt, args.target_bf16_dir, embed_weight)
    if args.src_exl3_pkg and args.dst_exl3_pkg:
        build_exl3_package(
            args.src_exl3_pkg,
            args.dst_exl3_pkg,
            args.dst_int4_pkg,
            args.ubtree_ckpt,
            args.target_bf16_dir,
            embed_weight,
        )
    print(f"\nALL PACKAGES BUILT IN {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
