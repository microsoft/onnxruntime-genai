#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Build Qwen3.8-27B / MSR-Code-1 + UBTree ONNX Runtime GenAI model packages."""

from __future__ import annotations

import argparse
import copy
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

from builders.ubtree import UBTreeBuilder  # noqa: E402
from qwen38_flash_next.package_paths import reject_output_overlap  # noqa: E402

STATE_UPDATE_CAPACITY = 32
GDN_TRANSITION_WIDTH = 48 + 16 * 128 + 48 * 128  # 8240 floats per transition


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def set_int_attr(node: onnx.NodeProto, attr_name: str, val: int) -> None:
    for a in node.attribute:
        if a.name == attr_name:
            a.i = int(val)
            return
    node.attribute.append(helper.make_attribute(attr_name, int(val)))


def ensure_input_at(node: onnx.NodeProto, idx: int, name: str) -> None:
    while len(node.input) <= idx:
        node.input.append("")
    node.input[idx] = name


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


def resize_state_update_capacity(graph: onnx.GraphProto, capacity: int) -> None:
    """Resize captured ``state_update.*`` outputs and the matching deferred ``past_state_update.*`` inputs."""
    for value in [*graph.output, *graph.input]:
        name = value.name
        if not name.startswith(("state_update.", "past_state_update.")):
            continue
        dims = value.type.tensor_type.shape.dim
        if name.endswith(".conv_value") and len(dims) == 3:
            dims[1].ClearField("dim_param")
            dims[1].dim_value = capacity
        elif name.endswith(".recurrent_capsule") and len(dims) == 2:
            dims[1].ClearField("dim_param")
            dims[1].dim_value = capacity * GDN_TRANSITION_WIDTH

    # Remove any internal value_info with stale capacity shapes
    kept_vi = [vi for vi in graph.value_info if not vi.name.startswith(("state_update.", "past_state_update."))]
    del graph.value_info[:]
    graph.value_info.extend(kept_vi)


def patch_target_onnx(src_onnx: Path, dst_onnx: Path, capacity: int = STATE_UPDATE_CAPACITY) -> None:
    model = onnx.load(str(src_onnx), load_external_data=False)
    g = model.graph

    if not any(inp.name == "tree_parent_ids" for inp in g.input):
        g.input.append(helper.make_tensor_value_info("tree_parent_ids", TensorProto.INT32, ["num_tokens"]))

    n_pa, n_conv, n_gdn = 0, 0, 0
    for node in g.node:
        if node.op_type == "PagedAttention":
            ensure_input_at(node, 23, "tree_parent_ids")
            n_pa += 1
        elif node.op_type == "VarlenCausalConvWithState":
            set_int_attr(node, "state_update_capacity", capacity)
            ensure_input_at(node, 13, "tree_parent_ids")
            n_conv += 1
        elif node.op_type == "GatedDeltaNet":
            set_int_attr(node, "state_update_capacity", capacity)
            ensure_input_at(node, 13, "tree_parent_ids")
            n_gdn += 1

    if (n_pa, n_conv, n_gdn) != (16, 48, 48):
        raise RuntimeError(f"{src_onnx}: expected (16, 48, 48) ops, got {(n_pa, n_conv, n_gdn)}")

    resize_state_update_capacity(g, capacity)

    onnx.save_model(model, str(dst_onnx), save_as_external_data=False)
    print(f"  Patched target graph: {dst_onnx.name} (capacity={capacity}, tree_parent_ids wired)")


def build_ubtree_base_int4(out_dir: Path, ubtree_ckpt: Path, target_bf16_dir: Path, embed_weight) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_f in (out_dir / "ubtree.onnx", out_dir / "ubtree.onnx.data"):
        if old_f.exists():
            old_f.unlink()

    builder = UBTreeBuilder(
        draft_dir=str(ubtree_ckpt),
        target_dir=str(target_bf16_dir),
        io_dtype=ir.DataType.FLOAT16,
        paged_block_size=256,
        max_position_embeddings=262144,
        filename="ubtree.onnx",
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
    # Defer lm_head external-data wiring to wire_int4_lm_head_onto_ubtree so ubtree.onnx.data
    # stores only UBTree's own weights (~1.28 GB) and points lm_head directly at model.onnx.data.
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


def make_exl3_ubtree_graphs(base_fp16_ubtree_onnx: Path, exl3_target_onnx: Path, dst_dir: Path) -> list[dict]:
    """Create the EXL3 UBTree graphs and return ``shared_initializers`` records for their LM head."""
    tgt = onnx.load(str(exl3_target_onnx), load_external_data=False)
    tgt_lm_node = next(
        n
        for n in tgt.graph.node
        if n.op_type == "MatMulPacked" and len(n.input) > 1 and n.input[1] == "lm_head.trellis"
    )

    # 1) ubtree_fp16.onnx: FLOAT16 external I/O (paired with model.onnx FP16 KV)
    ub_fp16 = onnx.load(str(base_fp16_ubtree_onnx), load_external_data=False)
    kept_inits = [i for i in ub_fp16.graph.initializer if not i.name.startswith("lm_head.MatMul.")]
    del ub_fp16.graph.initializer[:]
    ub_fp16.graph.initializer.extend(kept_inits)

    lm_node = next(n for n in ub_fp16.graph.node if n.name == "/lm_head/MatMul")
    # Reuse the target node's full input list after the activation so optional inputs (e.g. suh/svh
    # at indexes 3/4) keep their positions.
    copied = retarget_lm_head(ub_fp16, lm_node, tgt, tgt_lm_node)
    lm_node.name = "/ubtree/lm_head/MatMulPacked"

    onnx.save_model(ub_fp16, str(dst_dir / "ubtree_fp16.onnx"), save_as_external_data=False)

    # 2) ubtree.onnx: BFLOAT16 external I/O (paired with model_int8kv.onnx INT8 KV)
    ub_bf16 = copy.deepcopy(ub_fp16)
    for inp in ub_bf16.graph.input:
        if inp.name in ("aux_hidden_states", "inputs_embeds"):
            inp.type.tensor_type.elem_type = TensorProto.BFLOAT16

    # Bypass /ubtree/aux/Cast, /ubtree/embed_tokens/Cast, and /lm_head/Cast since external is already BF16!
    remap = {
        "/ubtree/aux/Cast/output_0": "aux_hidden_states",
        "/ubtree/embed_tokens/Cast/output_0": "inputs_embeds",
        "/lm_head/Cast/output_0": "/ubtree/select/Flatten/output_0",
    }
    drop_names = {"/ubtree/aux/Cast", "/ubtree/embed_tokens/Cast", "/lm_head/Cast"}
    new_nodes = []
    for node in ub_bf16.graph.node:
        if node.name in drop_names:
            continue
        for idx, inp_name in enumerate(node.input):
            if inp_name in remap:
                node.input[idx] = remap[inp_name]
        new_nodes.append(node)
    del ub_bf16.graph.node[:]
    ub_bf16.graph.node.extend(new_nodes)

    kept_vi = [vi for vi in ub_bf16.graph.value_info if vi.name not in remap and vi.name != "/lm_head/MatMul/output_0"]
    del ub_bf16.graph.value_info[:]
    ub_bf16.graph.value_info.extend(kept_vi)
    onnx.save_model(ub_bf16, str(dst_dir / "ubtree.onnx"), save_as_external_data=False)
    for name in ("ubtree_fp16.onnx", "ubtree.onnx"):
        require_external_data_in_package(dst_dir / name)
    print("  Created EXL3 ubtree.onnx (BF16 I/O) and ubtree_fp16.onnx (FP16 I/O)")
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


def update_decoder_state_capacity(cfg: dict, capacity: int = STATE_UPDATE_CAPACITY) -> None:
    dec = cfg["model"]["decoder"]
    dec["inputs"]["tree_parent_ids"] = "tree_parent_ids"
    dec["state_update_capacity"] = capacity
    for grp in dec.get("state_groups", []):
        if "state_update" in grp:
            grp["state_update"]["capacity"] = capacity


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

    patch_target_onnx(src_int4_pkg / "model.onnx", dst_int4_pkg / "model.onnx")
    require_external_data_in_package(dst_int4_pkg / "model.onnx")
    build_ubtree_base_int4(dst_int4_pkg, ubtree_ckpt, target_bf16_dir, embed_weight)
    lm_head_shared = wire_int4_lm_head_onto_ubtree(dst_int4_pkg / "ubtree.onnx", dst_int4_pkg / "model.onnx")

    cfg = json.loads((src_int4_pkg / "genai_config.json").read_text(encoding="utf-8"))
    update_decoder_state_capacity(cfg)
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


def build_exl3_package(src_exl3_pkg: Path, dst_exl3_pkg: Path, base_int4_pkg: Path) -> None:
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

    patch_target_onnx(src_exl3_pkg / "model.onnx", dst_exl3_pkg / "model.onnx")
    patch_target_onnx(src_exl3_pkg / "model_int8kv.onnx", dst_exl3_pkg / "model_int8kv.onnx")
    for onnx_name in ("model.onnx", "model_int8kv.onnx"):
        require_external_data_in_package(dst_exl3_pkg / onnx_name)

    link_or_copy(base_int4_pkg / "ubtree.onnx.data", dst_exl3_pkg / "ubtree.onnx.data")
    lm_head_shared = make_exl3_ubtree_graphs(
        base_int4_pkg / "ubtree.onnx", dst_exl3_pkg / "model_int8kv.onnx", dst_exl3_pkg
    )

    cfg = json.loads((src_exl3_pkg / "genai_config.json").read_text(encoding="utf-8"))
    update_decoder_state_capacity(cfg)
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
        build_exl3_package(args.src_exl3_pkg, args.dst_exl3_pkg, args.dst_int4_pkg)
    print(f"\nALL PACKAGES BUILT IN {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
