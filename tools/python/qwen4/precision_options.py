#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Flexible component-level precision configuration and post-build ONNX/package transformer
for Qwen3.8-Flash-Next RC5 packages built by `build_package.py` and GGUF packages built by `build_package_gguf.py`.

Supports independent control over:
  - `--precision-profile {default,fp32,fp32_fp16kv}`: preset combinations
  - `--kv-cache-dtype {int8,bf16,fp16}`: QSA full-attention KV cache element type (12 layers)
  - `--rotary-cache-dtype {bf16,fp32}`: QSA `model.rotary_emb.{cos,sin}_cache` element type (`[262144, 32]`)
  - `--indexer-dtype {default,int8,bf16,fp32}`: QSA Lightning Indexer projection, norms, RoPE caches & buffers
  - `--gdn-gate-dtype {default,int8,bf16,fp32}`: GatedDeltaNet `alpha`/`beta` (`in_proj_a`/`in_proj_b`) projections & `TG` inputs
  - `--gdn-precision {bf16,fp32}`: `"ep.cuda.gated_delta_net_bf16_precision"` session option
  - `--ple-engram {default,int8,iq4_nl,q8_0}`: Per-Layer Embedding (PLE) engram table quantization
  - `--ple-norm-dtype {bf16,fp32}`: Layer 1 PLE `BranchwiseRMSNorm` scale precision (`M = BFloat16` vs `float`)
  - `--small-weights-source {default,gguf,hf_bf16}`: GGUF small weights source (`hc_*`, `shared_expert.*`)

`--qsa-qkv-dtype` other than `default` requires `--indexer-dtype fp32`: the FP16 QSA projections replace the fused INT8
`SplitQsa` projection, which also produces the indexer projection.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import shutil
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
import onnx
import torch
from gdn_mixer import _topological_sort
from graph_builder import compute_dflash2_reserved_blocks, recover_profile_arch, sync_bank_metadata_from_models
from onnx import TensorProto, helper, numpy_helper
from package_io import (
    CONTEXT_TIERS,
    AlignedBlobWriter,
    HFCheckpointReader,
    append_file_range,
    apply_clean_package_config,
    build_context_tier_model,
    compute_gguf_model_weight_stats,
    default_gguf_runtime_profiles,
    default_qmoe_runtime_profiles,
    ensure_unified_dynamic_cache_model,
    estimate_gguf_peak_vram_and_thresholds,
    existing_popularity_file,
    finalize_clean_package_dir,
    format_gguf_ple_table_lines,
    iter_model_tensors,
    load_runtime_profiles_from_json,
    make_ext_init,
    model_external_data_files,
    package_relative_name,
    read_gguf_tensor_infos,
    read_ple_table_spec,
    resolve_runtime_profile_graphs,
    save_model_replacing,
    set_inline_f32,
    set_runtime_profiles_popularity_file,
    validate_engram_gguf,
    write_all,
    write_text_replacing,
)
from rope import (
    DEFAULT_ROPE,
    DRAFT_NAMES,
    TARGET_NAMES,
    ContextCapacity,
    RopeConfig,
    dflash_rope,
    position_config,
    target_rope,
)

DEFAULT_HF_DIR = Path("/data/tlwu/Qwen3.8-Flash-Next")
DEFAULT_ENGRAM_Q8_GGUF = Path("/data/tlwu/qwen_flash_next_ggufs/engram/Qwen3.8-Flash-Next-engram-Q8_0.gguf_file")
DEFAULT_ENGRAM_IQ4_GGUF = Path("/data/tlwu/qwen_flash_next_ggufs/engram/Qwen3.8-Flash-Next-engram-IQ4_NL.gguf_file")


@dataclasses.dataclass
class PrecisionConfig:
    profile: str = "default"
    kv_cache_dtype: str = "int8"  # int8 | bf16 | fp16
    rotary_cache_dtype: str = "bf16"  # bf16 | fp32
    qsa_qkv_dtype: str = "default"  # default | v_rc5_fp16 | kv_fp16 | fp16
    indexer_dtype: str = "default"  # default | int8 | bf16 | fp32
    gdn_gate_dtype: str = "default"  # default | int8 | bf16 | fp32
    gdn_precision: str = "bf16"  # bf16 | fp32
    ple_engram: str = "default"  # default | int8 | iq4_nl | q8_0
    ple_norm_dtype: str = "bf16"  # bf16 | fp32
    small_weights_source: str = "default"  # default | gguf | hf_bf16
    # emit model_int8kv.onnx alongside model.onnx when kv_cache_dtype in ("bf16", "fp16")
    emit_int8kv_variant: bool = False
    # emit model_1m.onnx (YaRN-4, 1M context capacity) coexisting alongside model.onnx (256K Standard RoPE)
    emit_1m_yarn_variant: bool = False
    consolidate_data_files: bool | None = None  # defaults to True under per-model, False under separate
    external_data_layout: str = "per-model"  # separate | per-model
    # optional INT8 PLE file count (1..128; defaults to 1 under per-model, 10 under separate)
    ple_num_files: int | None = None
    engram_gguf_path: Path | None = None

    def __post_init__(self) -> None:
        if self.consolidate_data_files is None:
            self.consolidate_data_files = self.external_data_layout == "per-model"
        elif not self.consolidate_data_files and self.external_data_layout == "per-model":
            self.external_data_layout = "separate"

    def is_non_default(self) -> bool:
        return (
            self.profile != "default"
            or self.kv_cache_dtype != "int8"
            or self.rotary_cache_dtype != "bf16"
            or self.qsa_qkv_dtype != "default"
            or self.indexer_dtype not in ("default", "int8", "bf16")
            or self.gdn_gate_dtype not in ("default", "int8", "bf16")
            or self.gdn_precision != "bf16"
            or self.ple_engram not in ("default",)
            or self.ple_norm_dtype != "bf16"
            or self.small_weights_source not in ("default", "gguf")
            or self.emit_int8kv_variant
            or self.emit_1m_yarn_variant
        )

    def wants_consolidation(self) -> bool:
        return (
            self.consolidate_data_files
            or self.external_data_layout == "per-model"
            or resolve_ple_relayout_count(self.external_data_layout, self.ple_num_files) is not None
        )

    def effective_ple_num_files(self) -> int:
        if self.ple_num_files is not None:
            return int(self.ple_num_files)
        return 1 if self.external_data_layout == "per-model" else 10

    def validate(self) -> None:
        if self.qsa_qkv_dtype != "default" and self.indexer_dtype != "fp32":
            raise ValueError(
                f"--qsa-qkv-dtype {self.qsa_qkv_dtype} requires --indexer-dtype fp32 (got {self.indexer_dtype}): "
                "the FP16 QSA projections replace the fused INT8 SplitQsa projection that also produces the indexer projection"
            )
        if self.external_data_layout not in ("separate", "per-model"):
            raise ValueError(
                f"--external-data-layout must be one of separate, per-model (got {self.external_data_layout!r})"
            )
        if self.ple_num_files is not None and not (1 <= int(self.ple_num_files) <= 128):
            raise ValueError(f"--ple-num-files must be between 1 and 128 (got {self.ple_num_files})")

    def to_dict(self) -> dict[str, object]:
        d = dataclasses.asdict(self)
        if d["engram_gguf_path"] is not None:
            d["engram_gguf_path"] = str(d["engram_gguf_path"])
        return d


def precision_config_needs_hf_checkpoint(pcfg: PrecisionConfig) -> bool:
    """Return True when `apply_precision_config_to_package` reads BF16 tensors from `hf_dir`."""
    return (
        pcfg.gdn_gate_dtype == "fp32"
        or pcfg.indexer_dtype == "fp32"
        or pcfg.qsa_qkv_dtype != "default"
        or pcfg.ple_norm_dtype == "fp32"
    )


def validate_gguf_precision_config(pcfg: PrecisionConfig) -> None:
    """Reject precision overrides that are not supported on packed GGUF graphs/packages."""
    pcfg.validate()
    if pcfg.ple_engram == "int8":
        raise ValueError("--ple-engram int8 is not supported for GGUF packages; use default, iq4_nl, or q8_0")
    if pcfg.indexer_dtype == "int8":
        raise ValueError("--indexer-dtype int8 is not supported for GGUF packages; use default, bf16, or fp32")
    if pcfg.gdn_gate_dtype == "int8":
        raise ValueError("--gdn-gate-dtype int8 is not supported for GGUF packages; use default, bf16, or fp32")


def add_precision_cli_args(ap: argparse.ArgumentParser) -> None:
    grp = ap.add_argument_group("Component Precision & Long-Context Options")
    grp.add_argument(
        "--precision-profile",
        choices=("default", "fp32", "fp32_fp16kv", "fp32_fp16kv_v2", "fp32_int8kv_v2"),
        default="default",
        help=(
            "Preset precision profile: 'default' (standard INT8 KV / BF16 kernels), "
            "'fp32' (BF16 KV + FP32 Indexer + FP32 GDN gates/state + Q8_0 Engram + FP32 PLE norm + HF BF16 small weights), "
            "'fp32_fp16kv' (same as 'fp32' with FP16 KV cache + FP32 QSA rotary caches and FP16 RMSNormRotary Q/K outputs), "
            "'fp32_fp16kv_v2' (RC5-calibrated FP16 V + FP16 KV cache + FP32 QSA rotary caches + FP32 Indexer + FP32 GDN gates/state + native INT8 PLE), "
            "or 'fp32_int8kv_v2' (same as 'fp32_fp16kv_v2' with INT8 KV cache for VRAM-limited offload). "
            "Any individual component flag below overrides the profile."
        ),
    )
    grp.add_argument(
        "--kv-cache-dtype",
        choices=("int8", "bf16", "fp16"),
        default=None,
        help="QSA full-attention KV cache dtype across the 12 QSA layers (int8, bf16, or fp16)",
    )
    grp.add_argument(
        "--rotary-cache-dtype",
        choices=("bf16", "fp32"),
        default=None,
        help="Element type for QSA model.rotary_emb.{cos,sin}_cache [262144, 32] (bf16 or fp32)",
    )
    grp.add_argument(
        "--qsa-qkv-dtype",
        choices=("default", "v_rc5_fp16", "kv_fp16", "fp16"),
        default=None,
        help="QSA full-attention projection precision across the 12 QSA layers (default, v_rc5_fp16 for lossless RC5-calibrated FP16 V, kv_fp16 for FP16 K/V, or fp16 for FP16 Q/K/V/O)",
    )
    grp.add_argument(
        "--indexer-dtype",
        choices=("default", "int8", "bf16", "fp32"),
        default=None,
        help="QSA Lightning Indexer precision (default/int8/bf16 or fp32 for 100%% FP32 Indexer)",
    )
    grp.add_argument(
        "--gdn-gate-dtype",
        choices=("default", "int8", "bf16", "fp32"),
        default=None,
        help="GatedDeltaNet alpha/beta gate projection & TG input precision (default/int8/bf16 or fp32)",
    )
    grp.add_argument(
        "--gdn-precision",
        choices=("bf16", "fp32"),
        default=None,
        help="ep.cuda.gated_delta_net_bf16_precision session option (bf16 or fp32)",
    )
    grp.add_argument(
        "--ple-engram",
        choices=("default", "int8", "iq4_nl", "q8_0"),
        default=None,
        help="Per-Layer Embedding (PLE) engram table format (default, int8, iq4_nl, or q8_0)",
    )
    grp.add_argument(
        "--ple-norm-dtype",
        choices=("bf16", "fp32"),
        default=None,
        help="Layer 1 PLE BranchwiseRMSNorm scale dtype (bf16 or fp32)",
    )
    grp.add_argument(
        "--small-weights-source",
        choices=("default", "gguf", "hf_bf16"),
        default=None,
        help="For GGUF builds: source for small weights hc_* and shared_expert.* (gguf or hf_bf16)",
    )
    grp.add_argument(
        "--emit-int8kv-variant",
        dest="emit_int8kv_variant",
        action="store_true",
        default=None,
        help="When building an FP16/BF16 KV cache package, also emit model_int8kv.onnx sharing all weights for VRAM-limited offload",
    )
    grp.add_argument(
        "--no-emit-int8kv-variant",
        dest="emit_int8kv_variant",
        action="store_false",
        default=None,
        help="Disable emitting model_int8kv.onnx alongside model.onnx",
    )
    grp.add_argument(
        "--emit-1m-yarn-variant",
        dest="emit_1m_yarn_variant",
        action="store_true",
        default=None,
        help="Emit coexisting model_1m.onnx (YaRN-4, 1,048,576 context) alongside model.onnx (262,144 Standard RoPE)",
    )
    grp.add_argument(
        "--no-emit-1m-yarn-variant",
        dest="emit_1m_yarn_variant",
        action="store_false",
        default=None,
        help="Disable emitting coexisting model_1m.onnx alongside model.onnx",
    )
    grp.add_argument(
        "--consolidate-data-files",
        dest="consolidate_data_files",
        action="store_true",
        default=None,
        help="Consolidate all target decoder external .data files into a single model.onnx.data file",
    )
    grp.add_argument(
        "--no-consolidate-data-files",
        dest="consolidate_data_files",
        action="store_false",
        default=None,
        help="Do not consolidate target decoder external .data files into model.onnx.data",
    )
    grp.add_argument(
        "--external-data-layout",
        choices=("separate", "per-model"),
        default=None,
        help=(
            "Control external .data file consolidation (default: 'per-model'): 'per-model' (1 .data file per "
            "component: model.onnx.data, dflash2.onnx.data, embedding.onnx.data, and 64 KiB-aligned PLE .data "
            "file(s)), so every graph stays loadable with its own weight file, or 'separate' (keep per-bank .data "
            "files)"
        ),
    )
    grp.add_argument(
        "--ple-num-files",
        type=int,
        default=None,
        help=(
            "Number of INT8 PLE shard .data files (1..128; defaults to 1 under the per-model layout, 10 otherwise). "
            "An explicit count is kept by the consolidation pass of fresh builds and clean exports"
        ),
    )


def resolve_precision_config(args: argparse.Namespace) -> PrecisionConfig:
    prof = getattr(args, "precision_profile", "default") or "default"
    if prof == "fp32":
        cfg = PrecisionConfig(
            profile="fp32",
            kv_cache_dtype="bf16",
            rotary_cache_dtype="bf16",
            indexer_dtype="fp32",
            gdn_gate_dtype="fp32",
            gdn_precision="fp32",
            ple_engram="q8_0",
            ple_norm_dtype="fp32",
            small_weights_source="hf_bf16",
        )
    elif prof == "fp32_fp16kv":
        cfg = PrecisionConfig(
            profile="fp32_fp16kv",
            kv_cache_dtype="fp16",
            rotary_cache_dtype="fp32",
            indexer_dtype="fp32",
            gdn_gate_dtype="fp32",
            gdn_precision="fp32",
            ple_engram="q8_0",
            ple_norm_dtype="fp32",
            small_weights_source="hf_bf16",
        )
    elif prof == "fp32_fp16kv_v2":
        cfg = PrecisionConfig(
            profile="fp32_fp16kv_v2",
            kv_cache_dtype="fp16",
            rotary_cache_dtype="fp32",
            qsa_qkv_dtype="v_rc5_fp16",
            indexer_dtype="fp32",
            gdn_gate_dtype="fp32",
            gdn_precision="fp32",
            ple_engram="default",
            ple_norm_dtype="fp32",
            small_weights_source="hf_bf16",
            emit_int8kv_variant=True,
            consolidate_data_files=True,
        )
    elif prof == "fp32_int8kv_v2":
        cfg = PrecisionConfig(
            profile="fp32_int8kv_v2",
            kv_cache_dtype="int8",
            rotary_cache_dtype="fp32",
            qsa_qkv_dtype="v_rc5_fp16",
            indexer_dtype="fp32",
            gdn_gate_dtype="fp32",
            gdn_precision="fp32",
            ple_engram="default",
            ple_norm_dtype="fp32",
            small_weights_source="hf_bf16",
        )
    else:
        cfg = PrecisionConfig(profile="default")

    if getattr(args, "kv_cache_dtype", None) is not None:
        cfg.kv_cache_dtype = args.kv_cache_dtype
    if getattr(args, "rotary_cache_dtype", None) is not None:
        cfg.rotary_cache_dtype = args.rotary_cache_dtype
    elif cfg.kv_cache_dtype == "fp16" and prof == "default":
        # Default rotary_cache_dtype to fp32 when fp16 KV cache is explicitly requested
        cfg.rotary_cache_dtype = "fp32"
    if getattr(args, "qsa_qkv_dtype", None) is not None:
        cfg.qsa_qkv_dtype = args.qsa_qkv_dtype
    if getattr(args, "indexer_dtype", None) is not None:
        cfg.indexer_dtype = args.indexer_dtype
    if getattr(args, "gdn_gate_dtype", None) is not None:
        cfg.gdn_gate_dtype = args.gdn_gate_dtype
    if getattr(args, "gdn_precision", None) is not None:
        cfg.gdn_precision = args.gdn_precision
    if getattr(args, "ple_engram", None) is not None:
        cfg.ple_engram = args.ple_engram
    if getattr(args, "ple_norm_dtype", None) is not None:
        cfg.ple_norm_dtype = args.ple_norm_dtype
    if getattr(args, "small_weights_source", None) is not None:
        cfg.small_weights_source = args.small_weights_source
    if getattr(args, "emit_int8kv_variant", None) is not None:
        cfg.emit_int8kv_variant = bool(args.emit_int8kv_variant)
    if getattr(args, "emit_1m_yarn_variant", None) is not None:
        cfg.emit_1m_yarn_variant = bool(args.emit_1m_yarn_variant)
    if getattr(args, "consolidate_data_files", None) is not None:
        cfg.consolidate_data_files = bool(args.consolidate_data_files)
        if not cfg.consolidate_data_files and getattr(args, "external_data_layout", None) is None:
            cfg.external_data_layout = "separate"
    if getattr(args, "external_data_layout", None) is not None:
        cfg.external_data_layout = str(args.external_data_layout)
        if cfg.external_data_layout == "per-model":
            cfg.consolidate_data_files = True
        elif getattr(args, "consolidate_data_files", None) is None:
            cfg.consolidate_data_files = False
    if getattr(args, "ple_num_files", None) is not None:
        cfg.ple_num_files = int(args.ple_num_files)
    if getattr(args, "engram_gguf", None) is not None:
        cfg.engram_gguf_path = args.engram_gguf
    cfg.validate()
    return cfg


PLE_SSD_ALIGN = 65536  # 64 KiB: aligns with Windows MapViewOfFile granularity, Linux 4K/64K pages, and NVMe SSD blocks


def resolve_ple_relayout_count(external_data_layout: str, ple_num_files: int | None) -> int | None:
    """Return the PLE `.data` file count the post-build consolidation pass must produce, or `None` to keep the layout.

    An explicit `ple_num_files` always wins, so a fresh build keeps the count it emitted and a clean export rewrites the
    source package's PLE files to that count. Without one, the `per-model` layout merges PLE into one file and the
    `separate` layout keeps whatever the package has.
    """
    if ple_num_files is not None:
        return int(ple_num_files)
    return 1 if external_data_layout == "per-model" else None


def relayout_ple_data_files(
    pkg_dir: Path,
    num_files: int,
    *,
    shard_align: int = PLE_SSD_ALIGN,
    single_file_name: str = "ple_int8.data",
) -> dict[str, object]:
    """Rewrite the PLE `.data` shards referenced by `ple_table.txt` into `num_files` `shard_align`-byte aligned files.

    One file is named `single_file_name`; several are `ple/ple_int8_00..{N-1:02d}.data`, with the shards distributed in
    table order like the builder does. Default alignment is `65536` bytes (64 KiB) to match Windows `MapViewOfFile`
    allocation granularity, Linux 4 KiB / 64 KiB pages, and NVMe SSD direct-read boundaries. A table that already uses
    `num_files` files is left untouched, as are `.gguf`-backed tables. The shards and table are staged together.
    """
    return _relayout_ple_data_files(
        pkg_dir, num_files, shard_align=shard_align, single_file_name=single_file_name, already_staged=False
    )


def _relayout_ple_data_files(
    pkg_dir: Path,
    num_files: int,
    *,
    shard_align: int = PLE_SSD_ALIGN,
    single_file_name: str = "ple_int8.data",
    already_staged: bool,
) -> dict[str, object]:
    if not (1 <= int(num_files) <= 128):
        raise ValueError(f"PLE file count must be between 1 and 128 (got {num_files})")
    ple_table_path = pkg_dir / "ple_table.txt"
    if not ple_table_path.is_file():
        return {"consolidated": False}

    raw_lines = ple_table_path.read_text(encoding="utf-8").splitlines()
    head_dim = 0
    fmt = "int8"
    shard_entries: list[tuple[int, str, int, int]] = []
    for idx, ln in enumerate(raw_lines):
        parts = ln.split()
        if not parts:
            continue
        if parts[0] == "head_dim" and len(parts) >= 2:
            head_dim = int(parts[1])
        elif parts[0] == "format" and len(parts) >= 2:
            fmt = parts[1].lower()
        elif parts[0] == "shard" and len(parts) >= 4:
            shard_entries.append((idx, parts[1], int(parts[2]), int(parts[3])))

    if not shard_entries or head_dim <= 0:
        return {"consolidated": False}

    src_files = {rel for _, rel, _, _ in shard_entries}
    if any(rel.endswith(".gguf") for rel in src_files):
        return {"consolidated": False}
    num_files = min(int(num_files), len(shard_entries))
    if len(src_files) == num_files:
        return {"consolidated": False}

    if fmt == "iq4_nl":
        row_bytes = (head_dim // 32) * 18
    elif fmt == "q8_0":
        row_bytes = (head_dim // 32) * 34
    else:
        row_bytes = head_dim

    dst_names = [single_file_name] if num_files == 1 else [f"ple/ple_int8_{i:02d}.data" for i in range(num_files)]
    paths = {Path(p) for p in (*src_files, *dst_names, "ple_table.txt")}
    if any(p.anchor or ".." in p.parts for p in paths):
        raise ValueError("PLE relayout requires package-local shard and destination paths")
    if already_staged:
        return _rewrite_ple_shards(pkg_dir, dst_names, raw_lines, shard_entries, src_files, row_bytes, shard_align)
    with _staged_package_update(pkg_dir, paths) as stage:
        return _rewrite_ple_shards(stage, dst_names, raw_lines, shard_entries, src_files, row_bytes, shard_align)


def _rewrite_ple_shards(
    pkg_dir: Path,
    dst_names: list[str],
    raw_lines: list[str],
    shard_entries: list[tuple[int, str, int, int]],
    src_files: set[str],
    row_bytes: int,
    shard_align: int,
) -> dict[str, object]:
    num_files = len(dst_names)
    base_count, rem = divmod(len(shard_entries), num_files)

    # Destination names may coincide with source shards, so every file is staged before any source is replaced.
    staged: list[tuple[Path, Path]] = []
    new_lines = list(raw_lines)
    total_bytes = 0
    entry_idx = 0
    try:
        for file_idx, dst_name in enumerate(dst_names):
            tmp_path = pkg_dir / f"{dst_name}.tmp.{os.getpid()}"
            tmp_path.parent.mkdir(parents=True, exist_ok=True)
            staged.append((tmp_path, pkg_dir / dst_name))
            cur_off = 0
            with open(tmp_path, "wb") as out_f:
                out_fd = out_f.fileno()
                for _ in range(base_count + (1 if file_idx < rem else 0)):
                    line_idx, rel, off, rows = shard_entries[entry_idx]
                    entry_idx += 1
                    pad = (shard_align - (cur_off % shard_align)) % shard_align
                    if pad > 0:
                        write_all(out_fd, b"\x00" * pad)
                        cur_off += pad
                    nbytes = rows * row_bytes
                    append_file_range(out_fd, pkg_dir / rel, off, nbytes)
                    new_lines[line_idx] = f"shard {dst_name} {cur_off} {rows}"
                    cur_off += nbytes
                tail_pad = (shard_align - (cur_off % shard_align)) % shard_align
                if tail_pad > 0:
                    write_all(out_fd, b"\x00" * tail_pad)
                    cur_off += tail_pad
            total_bytes += cur_off
        for tmp_path, dst_path in staged:
            tmp_path.replace(dst_path)
    finally:
        for tmp_path, _ in staged:
            if tmp_path.exists():
                tmp_path.unlink()

    write_text_replacing(pkg_dir / "ple_table.txt", "\n".join(new_lines) + "\n")

    removed_files: list[str] = []
    for rel in sorted(src_files - set(dst_names)):
        p_old = pkg_dir / rel
        if p_old.exists() or p_old.is_symlink():
            p_old.unlink()
            removed_files.append(rel)
    ple_dir = pkg_dir / "ple"
    if ple_dir.is_dir() and not any(ple_dir.iterdir()):
        ple_dir.rmdir()

    return {
        "consolidated": True,
        "target_ple_file": dst_names[0] if num_files == 1 else None,
        "ple_files": dst_names,
        "total_bytes": total_bytes,
        "removed_files": removed_files,
    }


def consolidate_ple_data_files(
    pkg_dir: Path,
    target_ple_name: str = "ple_int8.data",
    *,
    shard_align: int = PLE_SSD_ALIGN,
) -> dict[str, object]:
    """Merge multi-file PLE `.data` shards referenced by `ple_table.txt` into a single `shard_align`-byte aligned file.

    Single-file PLE tables (such as `ple_iq4_nl.data` or `.gguf`) are left untouched.
    """
    return relayout_ple_data_files(pkg_dir, 1, shard_align=shard_align, single_file_name=target_ple_name)


def apply_external_data_layout(
    pkg_dir: Path,
    *,
    external_data_layout: str,
    consolidate_data_files: bool,
    ple_num_files: int | None,
    include_bank_metadata: bool,
) -> dict[str, object] | None:
    """Apply the resolved external `.data` layout to a built package; the one place every build/export path calls."""
    ple_count = resolve_ple_relayout_count(external_data_layout, ple_num_files)
    if consolidate_data_files or external_data_layout == "per-model":
        return consolidate_package_external_data(
            pkg_dir,
            "model.onnx.data",
            include_bank_metadata=include_bank_metadata,
            ple_num_files=ple_count,
        )
    if ple_count is not None:
        return relayout_ple_data_files(pkg_dir, ple_count)
    return None


def consolidate_package_external_data(
    pkg_dir: Path,
    target_data_name: str = "model.onnx.data",
    *,
    include_bank_metadata: bool = True,
    ple_num_files: int | None = None,
) -> dict[str, object]:
    """Stage the complete per-model relayout, reload every graph, and roll back replacement failures."""
    # A package whose only decoder is nested (e.g. `decoder/model.onnx`) has no root graph to merge, but an
    # explicit PLE relayout still applies. It stages only the PLE table and shards, and nothing when they already match.
    if not (pkg_dir / "model.onnx").is_file() and not any(pkg_dir.glob("model_*.onnx")):
        if ple_num_files is None:
            return {"consolidated": False}
        return relayout_ple_data_files(pkg_dir, ple_num_files)
    with _staged_package_update(pkg_dir) as stage:
        return consolidate_package_external_data_staged(
            stage, target_data_name, include_bank_metadata=include_bank_metadata, ple_num_files=ple_num_files
        )


@contextmanager
def _staged_package_update(pkg_dir: Path, paths: set[Path] | None = None):
    """Prepare replacements against a hard-linked snapshot; writers must replace files, never edit them in place."""
    stage = pkg_dir.with_name(f".{pkg_dir.name}.consolidate.{os.getpid()}")
    stage.mkdir()
    backup = stage / ".originals"
    moved: list[Path] = []
    installed: list[Path] = []
    retain_backup = False

    # A copied original is the only link to its inode; once a writer replaces it, POSIX file systems may hand the freed
    # inode number to a later replacement, which `samestat` would then mistake for the untouched original. Holding the
    # copies open keeps their inodes allocated. (NTFS file IDs carry a sequence number, and open files cannot be replaced.)
    def cleanup_stage() -> None:
        if not retain_backup:
            shutil.rmtree(stage)

    with ExitStack() as pinned:
        pinned.callback(cleanup_stage)
        originals = {}
        candidates = pkg_dir.rglob("*") if paths is None else (pkg_dir / rel for rel in paths)
        for src in (p for p in candidates if p.is_file()):
            rel = src.relative_to(pkg_dir)
            dst = stage / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(src.resolve(), dst)
            except OSError:
                shutil.copy2(src, dst)
                if os.name != "nt":
                    pinned.enter_context(dst.open("rb"))
            originals[rel] = dst.stat()
        yield stage
        finished = {p.relative_to(stage) for p in stage.rglob("*") if p.is_file()}
        changed = {
            rel
            for rel in originals.keys() | finished
            if rel not in originals or rel not in finished or not os.path.samestat(originals[rel], (stage / rel).stat())
        }
        if not changed:
            return
        # A lexically package-local path under a directory symlink would be replaced or removed outside the package.
        root = pkg_dir.resolve()
        for rel in sorted(changed):
            if not (pkg_dir / rel).parent.resolve().is_relative_to(root):
                raise ValueError(f"Refusing to update {rel.as_posix()}: its folder resolves outside {pkg_dir}")
        if paths is None:
            graphs = {g.relative_to(stage) for g in stage.rglob("*.onnx")}
        else:
            # Scoped staging: a staged graph supersedes the package copy, and a graph the update removes is gone.
            graphs = {g.relative_to(pkg_dir) for g in pkg_dir.rglob("*.onnx")} - (originals.keys() - finished)
            graphs |= {rel for rel in finished if rel.suffix == ".onnx"}
        for rel_graph in sorted(graphs):
            graph = stage / rel_graph if paths is None or rel_graph in finished else pkg_dir / rel_graph
            model = onnx.load(str(graph), load_external_data=False)
            # The slices were byte-verified while writing. Reload the serialized references and check every range
            # without materializing a complete 35B decoder (or rejecting the package's intentional hard links).
            for loc, end in model_external_data_files(model, rel_graph.as_posix()).items():
                data = stage / loc if paths is None or Path(loc) in changed else pkg_dir / loc
                if not data.is_file() or (end is not None and data.stat().st_size < end):
                    raise RuntimeError(f"Staged graph {graph.name} references missing or truncated data: {loc}")
        backup.mkdir()
        try:
            for rel in sorted(changed):
                if rel in originals:
                    old = backup / rel
                    old.parent.mkdir(parents=True, exist_ok=True)
                    (pkg_dir / rel).replace(old)
                    moved.append(rel)
                if rel in finished:
                    dst = pkg_dir / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    (stage / rel).replace(dst)
                    installed.append(rel)
        except BaseException:
            try:
                for rel in reversed(installed):
                    (pkg_dir / rel).unlink()
                for rel in reversed(moved):
                    (backup / rel).replace(pkg_dir / rel)
            except BaseException as error:
                retain_backup = True
                raise RuntimeError(f"Could not restore the package; original files retained in {backup}") from error
            raise
        directories = (
            pkg_dir.rglob("*")
            if paths is None
            else {pkg_dir / parent for rel in changed for parent in rel.parents if parent != Path(".")}
        )
        for directory in sorted(directories, reverse=True):
            if directory.is_dir() and not any(directory.iterdir()):
                directory.rmdir()


def consolidate_package_external_data_staged(
    pkg_dir: Path,
    target_data_name: str = "model.onnx.data",
    *,
    include_bank_metadata: bool = True,
    ple_num_files: int | None = None,
) -> dict[str, object]:
    """Consolidate external `.data` files in `pkg_dir` into `4096`-byte page-aligned per-model blobs.

    - Merges all target decoder `.data` files (of `model.onnx` and every `model_*.onnx` variant) into `model.onnx.data`.
    - Folds any auxiliary `.data` files of `dflash2.onnx` (e.g., `dflash2_lmhead_*.data`) into `dflash2.onnx.data`, so
      the drafter's own weights stay loadable from its own weight file; `embedding.onnx.data` is kept separate
      (required for zero-copy UVA exact-size mapping).
    - Every graph of the package, `weights_pool.txt` and (with `include_bank_metadata`) `bank_metadata.json` that
      references a merged file is rewritten. Each merged blob is staged and its slices verified against their sources
      before it replaces existing data, and a source file is only removed once nothing references it any more.
    - With `ple_num_files`: also rewrites the PLE shards into that many 64 KiB-aligned files (see
      `relayout_ple_data_files`).
    """
    decoder_paths = [p for p in [pkg_dir / "model.onnx", *sorted(pkg_dir.glob("model_*.onnx"))] if p.exists()]
    if not decoder_paths and ple_num_files is None:
        return {"consolidated": False}
    dflash_path = pkg_dir / "dflash2.onnx"
    dflash_data_name = "dflash2.onnx.data"
    other_paths = sorted(p for p in pkg_dir.rglob("*.onnx") if p not in decoder_paths)
    graphs = {p: onnx.load(str(p), load_external_data=False) for p in decoder_paths + other_paths}
    graph_paths = {id(model): path for path, model in graphs.items()}

    pool_path = pkg_dir / "weights_pool.txt"
    pool_lines = pool_path.read_text().splitlines() if pool_path.exists() else []
    bank_meta_path = pkg_dir / "bank_metadata.json"
    bank_meta_data = (
        json.loads(bank_meta_path.read_text()) if (include_bank_metadata and bank_meta_path.is_file()) else None
    )
    page_align = 4096

    def external_inits(m_proto: onnx.ModelProto):
        for t in iter_model_tensors(m_proto):
            if t.data_location == TensorProto.EXTERNAL:
                ext = {kv.key: kv.value for kv in t.external_data}
                location = package_relative_name(ext.get("location", ""), f"external data of {t.name}")
                ext["location"] = (graph_paths[id(m_proto)].parent.relative_to(pkg_dir) / location).as_posix()
                if "length" not in ext:
                    ext["length"] = str((pkg_dir / ext["location"]).stat().st_size - int(ext.get("offset", 0)))
                yield t, ext

    def is_mergeable(loc: str, keep: set[str]) -> bool:
        return bool(loc) and loc not in keep and not loc.endswith(".gguf") and "/" not in loc

    def referenced_files() -> set[str]:
        refs = {ext.get("location", "") for m_proto in graphs.values() for _t, ext in external_inits(m_proto)}
        for ln in pool_lines:
            parts = ln.split()
            if len(parts) >= 8 and parts[0] == "pool":
                refs.add(parts[-1])
        if bank_meta_data is not None:
            refs.update(str(m.get("location", "")) for m in bank_meta_data.get("tensor_locations", {}).values())
        return refs

    def verify_staged(staged_path: Path, off_map: dict[tuple[str, int, int], int]) -> None:
        chunk = 8 << 20
        with open(staged_path, "rb") as staged_f:
            for (loc, off, length), new_off in off_map.items():
                with open(pkg_dir / loc, "rb") as src_f:
                    src_f.seek(off)
                    staged_f.seek(new_off)
                    remaining = length
                    while remaining > 0:
                        n = min(chunk, remaining)
                        if src_f.read(n) != staged_f.read(n):
                            raise RuntimeError(
                                f"Staged {staged_path.name} does not match {loc}[{off}:{off + length}]; "
                                "existing package data was left unchanged"
                            )
                        remaining -= n

    def merge_files_into(
        src_files: set[str], dst_name: str, primary_paths: list[Path], *, primary_only: bool = False
    ) -> tuple[int, list[str]]:
        """Merge every slice of `src_files` any consumer references into `dst_name` and rewrite all consumers."""
        if (pkg_dir / dst_name).exists():
            src_files = src_files | {dst_name}
        slices_ordered: list[tuple[str, int, int]] = []
        seen_slices: set[tuple[str, int, int]] = set()

        def add_slice(key: tuple[str, int, int]) -> None:
            if key not in seen_slices:
                seen_slices.add(key)
                slices_ordered.append(key)

        consumer_paths = [*primary_paths, *(p for p in graphs if p not in primary_paths)]
        for p in consumer_paths:
            for _t, ext in external_inits(graphs[p]):
                loc = ext.get("location", "")
                if loc in src_files and (not primary_only or p in primary_paths or loc == dst_name):
                    add_slice((loc, int(ext.get("offset", 0)), int(ext["length"])))
        for ln in pool_lines:
            parts = ln.split()
            if (
                len(parts) >= 8
                and parts[0] == "pool"
                and parts[-1] in src_files
                and (not primary_only or parts[-1] == dst_name)
            ):
                add_slice((parts[-1], int(parts[3]), int(parts[4])))
        if bank_meta_data is not None:
            for meta in bank_meta_data.get("tensor_locations", {}).values():
                loc = str(meta.get("location", ""))
                if loc in src_files and (pkg_dir / loc).is_file() and (not primary_only or loc == dst_name):
                    add_slice((loc, int(meta.get("offset", 0)), int(meta.get("length", 0))))

        tmp_data_path = pkg_dir / f"{dst_name}.tmp.{os.getpid()}"
        slice_new_offset: dict[tuple[str, int, int], int] = {}
        cur_off = 0
        try:
            with open(tmp_data_path, "wb") as out_f:
                out_fd = out_f.fileno()
                for loc, off, length in slices_ordered:
                    pad = (page_align - (cur_off % page_align)) % page_align
                    if pad > 0:
                        write_all(out_fd, b"\x00" * pad)
                        cur_off += pad
                    slice_new_offset[(loc, off, length)] = cur_off
                    append_file_range(out_fd, pkg_dir / loc, off, length)
                    cur_off += length
                tail_pad = (page_align - (cur_off % page_align)) % page_align
                if tail_pad > 0:
                    write_all(out_fd, b"\x00" * tail_pad)
                    cur_off += tail_pad
            verify_staged(tmp_data_path, slice_new_offset)
            tmp_data_path.replace(pkg_dir / dst_name)
        finally:
            if tmp_data_path.exists():
                tmp_data_path.unlink()

        for p, m_proto in graphs.items():
            changed = False
            for t, ext in external_inits(m_proto):
                loc = ext.get("location", "")
                if loc not in src_files or (primary_only and p not in primary_paths and loc != dst_name):
                    continue
                key = (loc, int(ext.get("offset", 0)), int(ext["length"]))
                del t.external_data[:]
                new_location = os.path.relpath(pkg_dir / dst_name, p.parent).replace("\\", "/")
                for k, v in (
                    ("location", new_location),
                    ("offset", str(slice_new_offset[key])),
                    ("length", str(key[2])),
                ):
                    entry = t.external_data.add()
                    entry.key = k
                    entry.value = v
                changed = True
            if changed:
                save_model_replacing(m_proto, p)

        if any(len(ln.split()) >= 8 and ln.split()[0] == "pool" and ln.split()[-1] in src_files for ln in pool_lines):
            for i, ln in enumerate(pool_lines):
                parts = ln.split()
                if (
                    len(parts) >= 8
                    and parts[0] == "pool"
                    and parts[-1] in src_files
                    and (not primary_only or parts[-1] == dst_name)
                ):
                    key = (parts[-1], int(parts[3]), int(parts[4]))
                    parts[3] = str(slice_new_offset[key])
                    parts[-1] = dst_name
                    pool_lines[i] = " ".join(parts)
            write_text_replacing(pool_path, "\n".join(pool_lines) + "\n")

        if bank_meta_data is not None:
            for meta in bank_meta_data.get("tensor_locations", {}).values():
                loc = str(meta.get("location", ""))
                if loc in src_files and (not primary_only or loc == dst_name):
                    key = (loc, int(meta.get("offset", 0)), int(meta.get("length", 0)))
                    if key in slice_new_offset:
                        meta["location"] = dst_name
                        meta["offset"] = slice_new_offset[key]
            write_text_replacing(bank_meta_path, json.dumps(bank_meta_data, indent=2) + "\n")

        still_referenced = referenced_files()
        removed: list[str] = []
        for loc in sorted(src_files - {dst_name} - still_referenced):
            p_old = pkg_dir / loc
            if p_old.exists() or p_old.is_symlink():
                p_old.unlink()
            removed.append(loc)
        return cur_off, removed

    removed_files: list[str] = []
    cur_off = 0

    keep_separate = {"embedding.onnx.data", dflash_data_name}
    old_files = {
        ext.get("location", "")
        for p in decoder_paths
        for _t, ext in external_inits(graphs[p])
        if is_mergeable(ext.get("location", ""), keep_separate)
    }
    did_target_merge = bool(old_files - {target_data_name})
    if did_target_merge:
        cur_off, removed = merge_files_into(old_files, target_data_name, decoder_paths)
        removed_files.extend(removed)

    # Fold the drafter's auxiliary .data files (e.g. `dflash2_lmhead_int4_sm80.data`) into `dflash2.onnx.data`.
    did_dflash_merge = False
    if dflash_path in graphs:
        inherited_files = {
            ext.get("location", "")
            for _t, ext in external_inits(graphs[dflash_path])
            if ext.get("location", "") in {target_data_name, "embedding.onnx.data"}
        }
        df_files = {
            ext.get("location", "")
            for _t, ext in external_inits(graphs[dflash_path])
            if is_mergeable(ext.get("location", ""), {target_data_name, "embedding.onnx.data"})
        }
        if df_files - {dflash_data_name}:
            _df_bytes, removed = merge_files_into(df_files, dflash_data_name, [dflash_path])
            removed_files.extend(removed)
            did_dflash_merge = True
        if inherited_files:
            _df_bytes, removed = merge_files_into(
                inherited_files | {dflash_data_name}, dflash_data_name, [dflash_path], primary_only=True
            )
            removed_files.extend(removed)
            did_dflash_merge = True

    ple_info: dict[str, object] = {"consolidated": False}
    if ple_num_files is not None:
        ple_info = _relayout_ple_data_files(pkg_dir, ple_num_files, already_staged=True)
        if ple_info.get("consolidated"):
            removed_files.extend(ple_info.get("removed_files", []))

    if bank_meta_path.is_file() and (did_target_merge or did_dflash_merge):
        sync_bank_metadata_from_models(pkg_dir)

    any_consolidated = did_target_merge or did_dflash_merge or bool(ple_info.get("consolidated"))
    if not any_consolidated:
        return {"consolidated": False}

    return {
        "consolidated": True,
        "target_data_file": target_data_name,
        "total_bytes": cur_off,
        "removed_files": sorted(set(removed_files)),
        "ple_consolidation": ple_info,
    }


def compute_f32_rope_caches(
    max_rotary_rows: int = 262144, rope_config: RopeConfig = DEFAULT_ROPE
) -> tuple[bytes, bytes, bytes, bytes]:
    """Return `(cos64_f32_bytes, sin64_f32_bytes, cos32_f32_bytes, sin32_f32_bytes)` in `float32`."""
    cos_t, sin_t = target_rope(torch.arange(max_rotary_rows, dtype=torch.float32), rope_config)
    cos32 = np.ascontiguousarray(cos_t.to(torch.float32).numpy(), dtype=np.float32)
    sin32 = np.ascontiguousarray(sin_t.to(torch.float32).numpy(), dtype=np.float32)
    cos64 = np.ascontiguousarray(np.concatenate([cos32, cos32], axis=-1), dtype=np.float32)
    sin64 = np.ascontiguousarray(np.concatenate([sin32, sin32], axis=-1), dtype=np.float32)
    return cos64.tobytes(), sin64.tobytes(), cos32.tobytes(), sin32.tobytes()


def strip_target_only_rotary_from_weights_pool(pkg_dir: Path) -> None:
    """Remove target-only rotary/indexer pool bindings from `weights_pool.txt` so coexisting `model.onnx` (256K)
    and `model_1m.onnx` (1M YaRN) each load their own rotary tables without `OrtSessionOptions::AddInitializer`
    collisions, while retaining cross-session shared weights (`lm_head` / `embed_tokens`).
    """
    pool_path = pkg_dir / "weights_pool.txt"
    if not pool_path.is_file():
        return
    raw_lines = pool_path.read_text(encoding="utf-8").splitlines()
    if not raw_lines or raw_lines[0].strip() not in ("qwen4_weights_pool 1", "qwen38_weights_pool 1"):
        return

    target_rotary_names = set(TARGET_NAMES)
    pools_by_id: dict[int, list[str]] = {}
    session_entries: list[tuple[str, str, int]] = []
    for ln in raw_lines[1:]:
        parts = ln.split()
        if not parts:
            continue
        if parts[0] == "pool" and len(parts) >= 8:
            pools_by_id[int(parts[1])] = parts
        elif parts[0] == "session" and len(parts) == 4:
            sess_label, t_name, pid = parts[1], parts[2], int(parts[3])
            if sess_label == "target" and t_name in target_rotary_names:
                continue
            session_entries.append((sess_label, t_name, pid))

    used_pids = sorted({pid for _, _, pid in session_entries if pid in pools_by_id})
    old_to_new = {old_pid: new_pid for new_pid, old_pid in enumerate(used_pids)}
    new_lines = ["qwen4_weights_pool 1"]
    for old_pid in used_pids:
        parts = list(pools_by_id[old_pid])
        parts[1] = str(old_to_new[old_pid])
        new_lines.append(" ".join(parts))
    for sess_label, t_name, old_pid in session_entries:
        if old_pid in old_to_new:
            new_lines.append(f"session {sess_label} {t_name} {old_to_new[old_pid]}")
    write_text_replacing(pool_path, "\n".join(new_lines) + "\n")


def _dflash2_rope_theta_of_package(pkg_dir: Path) -> float | None:
    """The drafter RoPE theta recorded in `bank_metadata.json` (its `position_config` or `dflash_arch`), if any."""
    meta_path = pkg_dir / "bank_metadata.json"
    if not meta_path.is_file():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    declared = (meta.get("position_config") or {}).get("dflash_rope_theta")
    if declared is None:
        declared = (meta.get("dflash_arch") or {}).get("rope_theta")
    return float(declared) if declared is not None else None


def _read_initializer_bytes(pkg_dir: Path, tensor: TensorProto) -> bytes:
    if tensor.data_location != TensorProto.EXTERNAL:
        return bytes(tensor.raw_data)
    ext = {e.key: e.value for e in tensor.external_data}
    with open(pkg_dir / ext["location"], "rb") as f:
        f.seek(int(ext.get("offset", 0)))
        return f.read(int(ext["length"]))


def extend_dflash2_rope_tables(pkg_dir: Path, draft_rows: int = 1048592, *, rope_theta: float | None = None) -> bool:
    """Extend `dflash2.onnx` + `dflash2.onnx.data` standard-RoPE tables to `draft_rows` (repacking without dead bytes).

    The tables keep the drafter's own RoPE: `rope_theta` (default: the theta recorded in `bank_metadata.json`, else the
    DFlash2 default 10000), the head dimension implied by the existing tables' width and their element type. The rows the
    tables already have must be reproduced bit for bit, so a theta that does not match the checkpoint is refused instead of
    silently rewriting the drafter's existing positions.
    """
    dflash_path = pkg_dir / "dflash2.onnx"
    dflash_data_path = pkg_dir / "dflash2.onnx.data"
    if not dflash_path.is_file() or not dflash_data_path.is_file():
        return False

    df_proto = onnx.load(str(dflash_path), load_external_data=False)
    inits = {t.name: t for t in df_proto.graph.initializer}
    if all(
        name in inits and len(inits[name].dims) >= 1 and int(inits[name].dims[0]) >= draft_rows for name in DRAFT_NAMES
    ):
        return False
    missing = [name for name in DRAFT_NAMES if name not in inits]
    if len(missing) == len(DRAFT_NAMES):
        return False
    if missing:
        raise ValueError(f"dflash2.onnx has no {missing} to extend")
    layouts = {(tuple(int(d) for d in inits[name].dims), int(inits[name].data_type)) for name in DRAFT_NAMES}
    if len(layouts) != 1:
        raise ValueError(f"dflash2.onnx RoPE tables disagree on shape or dtype: {sorted(layouts)}")
    (old_dims, table_dtype) = layouts.pop()
    if len(old_dims) != 2 or old_dims[0] <= 0 or old_dims[1] <= 0:
        raise ValueError(f"dflash2.onnx RoPE tables have an unexpected shape {list(old_dims)}")
    if table_dtype not in (TensorProto.BFLOAT16, TensorProto.FLOAT):
        raise ValueError(f"dflash2.onnx RoPE tables have an unsupported dtype {table_dtype}")
    width = old_dims[1]
    if rope_theta is None:
        rope_theta = _dflash2_rope_theta_of_package(pkg_dir)
    theta = 10000.0 if rope_theta is None else float(rope_theta)

    df_cos, df_sin = dflash_rope(np.arange(draft_rows, dtype=np.float64), head_dim=2 * width, theta=theta)

    def _serialize(table: torch.Tensor) -> bytes:
        if table_dtype == TensorProto.BFLOAT16:
            return table.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()
        return np.ascontiguousarray(table.to(torch.float32).numpy(), dtype=np.float32).tobytes()

    new_draft_bytes = {"dflash2.cos_cache": _serialize(df_cos), "dflash2.sin_cache": _serialize(df_sin)}
    for name, raw in new_draft_bytes.items():
        old = _read_initializer_bytes(pkg_dir, inits[name])
        if raw[: len(old)] != old:
            raise ValueError(
                f"Extending {name} with rope_theta={theta} would change its existing {old_dims[0]} rows; "
                "pass the drafter checkpoint's rope_theta"
            )

    # Only the drafter graph, its data and the rewritten metadata change; staging them alone keeps the copy fallback (when
    # hard links are unavailable) from duplicating the whole package. Everything else is read from `pkg_dir`.
    drafter_files = {Path("dflash2.onnx"), Path("dflash2.onnx.data"), Path("bank_metadata.json")}
    with _staged_package_update(pkg_dir, drafter_files) as stage:
        _rewrite_dflash2_rope_tables_staged(
            stage, df_proto, new_draft_bytes, table_dtype, draft_rows, width, theta, read_only_dir=pkg_dir
        )
    return True


def _rewrite_dflash2_rope_tables_staged(
    pkg_dir: Path,
    df_proto: onnx.ModelProto,
    new_draft_bytes: dict[str, bytes],
    table_dtype: int,
    draft_rows: int,
    width: int,
    theta: float,
    *,
    read_only_dir: Path | None = None,
) -> None:
    page_align = 4096
    dflash_path = pkg_dir / "dflash2.onnx"
    dflash_data_path = pkg_dir / "dflash2.onnx.data"
    tmp_data = pkg_dir / f"dflash2.onnx.data.tmp.{os.getpid()}"
    remapped_slices: dict[tuple[int, int], int] = {}
    cur_off = 0
    try:
        with open(tmp_data, "wb") as out_f:
            out_fd = out_f.fileno()
            for idx, t in enumerate(df_proto.graph.initializer):
                if t.name in new_draft_bytes:
                    pad = (page_align - (cur_off % page_align)) % page_align
                    if pad:
                        write_all(out_fd, b"\x00" * pad)
                        cur_off += pad
                    raw = new_draft_bytes[t.name]
                    write_all(out_fd, raw)
                    df_proto.graph.initializer[idx].CopyFrom(
                        make_ext_init(t.name, "dflash2.onnx.data", cur_off, len(raw), table_dtype, [draft_rows, width])
                    )
                    cur_off += len(raw)
                elif t.data_location == TensorProto.EXTERNAL:
                    ext = {e.key: e.value for e in t.external_data}
                    if ext.get("location") != "dflash2.onnx.data":
                        continue
                    old_off = int(ext.get("offset", 0))
                    ln = int(ext["length"])
                    key = (old_off, ln)
                    if key not in remapped_slices:
                        pad = (page_align - (cur_off % page_align)) % page_align
                        if pad:
                            write_all(out_fd, b"\x00" * pad)
                            cur_off += pad
                        append_file_range(out_fd, dflash_data_path, old_off, ln)
                        remapped_slices[key] = cur_off
                        cur_off += ln
                    df_proto.graph.initializer[idx].CopyFrom(
                        make_ext_init(
                            t.name, "dflash2.onnx.data", remapped_slices[key], ln, int(t.data_type), list(t.dims)
                        )
                    )
            tail_pad = (page_align - (cur_off % page_align)) % page_align
            if tail_pad:
                write_all(out_fd, b"\x00" * tail_pad)
        tmp_data.replace(dflash_data_path)
    finally:
        if tmp_data.exists():
            tmp_data.unlink()

    save_model_replacing(df_proto, dflash_path)
    meta_path = pkg_dir / "bank_metadata.json"
    if meta_path.is_file():
        sync_bank_metadata_from_models(pkg_dir, read_only_dir)
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(metadata.get("position_config"), dict):
            metadata["position_config"]["draft_rows"] = draft_rows
            metadata["position_config"]["dflash_rope_theta"] = theta
        write_text_replacing(meta_path, json.dumps(metadata, indent=2) + "\n")


def emit_coexisting_1m_yarn_variant(
    pkg_dir: Path,
    *,
    model_proto: onnx.ModelProto | None = None,
    rope_cfg: RopeConfig | None = None,
    context_length: int = 1048576,
    append_to_consolidated_data: bool = False,
    dflash_rope_theta: float | None = None,
) -> str:
    """Emit coexisting `model_1m.onnx` (YaRN-4, unified dynamic cache up to `context_length`) alongside `model.onnx`,
    extending `dflash2.onnx` standard-RoPE coverage (with the drafter's own `dflash_rope_theta`, see
    `extend_dflash2_rope_tables`) and stripping target-only rotary entries from `weights_pool.txt`.
    """
    eff_rope = RopeConfig(rope_type="yarn", factor=4.0) if rope_cfg is None else rope_cfg
    cap = ContextCapacity(context_length, "unified")
    out_onnx_name = ContextCapacity(context_length, "fixed").graph_filename

    # Use the same source-tree import convention as the package graph builder, without requiring an installed SDK.
    models_dir = Path(__file__).resolve().parents[3] / "src" / "python" / "py" / "models"
    if str(models_dir) not in sys.path:
        sys.path.insert(0, str(models_dir))
    import onnx_ir as ir  # noqa: PLC0415
    from builders.onnx_source import OnnxSourceModel  # noqa: PLC0415

    base_model = onnx.load(str(pkg_dir / "model.onnx"), load_external_data=False)
    if model_proto is not None and model_proto != base_model:
        raise ValueError("YaRN source must match the saved model.onnx; export the source before building its variant")
    source = OnnxSourceModel.load_source(pkg_dir / "model.onnx")
    inits_map = {t.name: t for t in base_model.graph.initializer}

    rotary_dt = (
        int(inits_map["model.rotary_emb.cos_cache"].data_type)
        if "model.rotary_emb.cos_cache" in inits_map
        else TensorProto.FLOAT
    )
    indexer_dt = (
        int(inits_map["capture.indexer_cos_cache.folded"].data_type)
        if "capture.indexer_cos_cache.folded" in inits_map
        else TensorProto.FLOAT
    )

    cos_t, sin_t = target_rope(
        torch.arange(cap.positional_rows, dtype=torch.float32),
        eff_rope,
        require_hf_reference=False,
    )

    def _serialize_table(tensor: torch.Tensor, dt: int) -> bytes:
        if dt == TensorProto.BFLOAT16:
            return tensor.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()
        return np.ascontiguousarray(tensor.to(torch.float32).numpy(), dtype=np.float32).tobytes()

    cos64_t = torch.cat([cos_t, cos_t], dim=-1)
    sin64_t = torch.cat([sin_t, sin_t], dim=-1)
    all_table_specs = (
        ("model.rotary_emb.cos_cache", _serialize_table(cos_t, rotary_dt), rotary_dt, [cap.positional_rows, 32]),
        ("model.rotary_emb.sin_cache", _serialize_table(sin_t, rotary_dt), rotary_dt, [cap.positional_rows, 32]),
        (
            "capture.indexer_cos_cache.folded",
            _serialize_table(cos64_t, indexer_dt),
            indexer_dt,
            [cap.positional_rows, 64],
        ),
        (
            "capture.indexer_sin_cache.folded",
            _serialize_table(sin64_t, indexer_dt),
            indexer_dt,
            [cap.positional_rows, 64],
        ),
    )
    table_specs = tuple(spec for spec in all_table_specs if spec[0] in inits_map)

    cons_data_path = pkg_dir / "model.onnx.data"
    new_ext_inits: dict[str, TensorProto] = {}
    if (
        append_to_consolidated_data
        and cons_data_path.is_file()
        and not cons_data_path.is_symlink()
        and cons_data_path.stat().st_nlink == 1
    ):
        page_align = 4096
        cur_off = cons_data_path.stat().st_size
        with open(cons_data_path, "ab") as f_cons:
            out_fd = f_cons.fileno()
            for name, raw_bytes, dt, dims in table_specs:
                pad = (page_align - (cur_off % page_align)) % page_align
                if pad:
                    write_all(out_fd, b"\x00" * pad)
                    cur_off += pad
                write_all(out_fd, raw_bytes)
                new_ext_inits[name] = make_ext_init(name, "model.onnx.data", cur_off, len(raw_bytes), dt, dims)
                cur_off += len(raw_bytes)
            tail_pad = (page_align - (cur_off % page_align)) % page_align
            if tail_pad:
                write_all(out_fd, b"\x00" * tail_pad)
    else:
        # A previous variant or a hard-linked companion may still own an existing rotary shard.
        yarn_filename = "yarn_1m_rope.data"
        suffix = 1
        while (pkg_dir / yarn_filename).exists() or (pkg_dir / yarn_filename).is_symlink():
            yarn_filename = f"yarn_1m_rope_{suffix}.data"
            suffix += 1
        yarn_writer = AlignedBlobWriter(pkg_dir, yarn_filename)
        for name, raw_bytes, dt, dims in table_specs:
            info = yarn_writer.write_raw(raw_bytes, dt, dims)
            new_ext_inits[name] = make_ext_init(name, *info)

    initializers = {}
    for name, tensor in new_ext_inits.items():
        ext = {e.key: e.value for e in tensor.external_data}
        initializers[name] = ir.ExternalTensor(
            ext["location"],
            int(ext["offset"]),
            int(ext["length"]),
            ir.DataType(tensor.data_type),
            shape=ir.Shape(tensor.dims),
            name=name,
            base_dir=str(pkg_dir.resolve()),
        )
    if "contrib_const_dsa_total_seq" in inits_map:
        initializers["contrib_const_dsa_total_seq"] = ir.tensor(np.array([cap.kv_capacity], dtype=np.int32))

    value_shapes = {}
    for value in [*base_model.graph.input, *base_model.graph.output, *base_model.graph.value_info]:
        if not value.type.HasField("tensor_type") or not value.type.tensor_type.HasField("shape"):
            continue
        shape = [
            d.dim_param or (d.dim_value if d.HasField("dim_value") else None)
            for d in value.type.tensor_type.shape.dim
        ]
        if value.name in ("past_position_ids", "present_position_ids") and len(shape) == 2:
            shape[1] = "kv_capacity"
        elif value.name.endswith((".key", ".value")) and len(shape) == 4:
            shape[2] = "kv_capacity"
        elif value.name.endswith(".index_key") and len(shape) == 3:
            shape[1] = "state_capacity"
        else:
            continue
        value_shapes[value.name] = shape
    node_attributes = {
        index: {"state_capacity": cap.state_capacity}
        for index, node in enumerate(base_model.graph.node)
        if node.op_type == "PackedSparseAttentionIndexer" and any(a.name == "state_capacity" for a in node.attribute)
    }
    props = {p.key: p.value for p in base_model.metadata_props}
    props["experiment.fixed_kv_capacity"] = str(cap.kv_capacity)
    props["qwen4.position_config"] = json.dumps(
        position_config(eff_rope, cap.positional_rows, cap.positional_rows, cap),
        sort_keys=True,
    )
    variant = OnnxSourceModel(
        source,
        extra_options={"filename": out_onnx_name},
        initializers=initializers,
        value_shapes=value_shapes,
        node_attributes=node_attributes,
        metadata_props=props,
    )
    variant.save_model(pkg_dir, preserve_external_data=True)

    extend_dflash2_rope_tables(pkg_dir, cap.positional_rows, rope_theta=dflash_rope_theta)
    strip_target_only_rotary_from_weights_pool(pkg_dir)
    return out_onnx_name


def write_gguf_ple_table(
    out_dir: Path,
    engram_kind: str,
    engram_gguf: Path | None = None,
    *,
    validate_engram: bool = False,
) -> str:
    """Write `ple_table.txt` for a `q8_0` or `iq4_nl` engram GGUF.

    The table names its format with a `format` line and has no `scale` line: GGUF blocks carry their own fp16 scales, and a
    runtime without the `format` line refuses the table instead of decoding it as INT8.
    """
    if engram_gguf is None:
        engram_gguf = DEFAULT_ENGRAM_Q8_GGUF if engram_kind == "q8_0" else DEFAULT_ENGRAM_IQ4_GGUF
    engram_gguf = Path(engram_gguf).expanduser()
    if not engram_gguf.is_file():
        raise FileNotFoundError(f"Missing engram GGUF: {engram_gguf}")
    ple_table_path = out_dir / "ple_table.txt"
    ple_spec = read_ple_table_spec(ple_table_path if ple_table_path.is_file() else None)
    if validate_engram:
        engram_dst_name, ple_format, ple_row_bytes, engram_tensor_offset = validate_engram_gguf(
            engram_gguf, ple_spec, expected_kind=engram_kind
        )
    else:
        engram_ts, _data_offset = read_gguf_tensor_infos(engram_gguf)
        if len(engram_ts) != 1 or engram_ts[0]["name"] != "per_layer_token_embd.weight":
            raise ValueError(
                f"{engram_gguf} must hold only per_layer_token_embd.weight, got {[t['name'] for t in engram_ts]}"
            )
        engram_tensor_offset = int(engram_ts[0]["data_offset"])
        ggml_type = engram_ts[0]["ggml_type"]
        head_dim = int(ple_spec["head_dim"])
        if ggml_type == 8:
            engram_dst_name = "Qwen3.8-Flash-Next-engram-Q8_0.gguf"
            ple_format = "q8_0"
            ple_row_bytes = (head_dim // 32) * 34
        elif ggml_type == 20:
            engram_dst_name = "Qwen3.8-Flash-Next-engram-IQ4_NL.gguf"
            ple_format = "iq4_nl"
            ple_row_bytes = (head_dim // 32) * 18
        else:
            raise ValueError(f"Unsupported engram ggml_type={ggml_type}")

    dst = out_dir / engram_dst_name
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(engram_gguf, dst)
    except OSError:
        shutil.copy2(engram_gguf, dst)

    if (out_dir / "ple").is_dir():
        shutil.rmtree(out_dir / "ple")

    ple_lines = format_gguf_ple_table_lines(engram_dst_name, ple_format, engram_tensor_offset, ple_row_bytes, ple_spec)
    write_text_replacing(ple_table_path, "\n".join(ple_lines) + "\n")
    return engram_dst_name


def apply_precision_config_to_package(
    pkg_dir: Path,
    pcfg: PrecisionConfig,
    hf_dir: Path = DEFAULT_HF_DIR,
    *,
    clean_package: bool = False,
    tactic_cache_dir: Path | None = None,
    runtime_profiles: list[dict] | None = None,
    runtime_profiles_json: Path | None = None,
    _defer_clean_finalize: bool = False,
) -> dict[str, object]:
    """Apply `pcfg` component precision overrides in-place to a built RC5 or GGUF package at `pkg_dir`."""
    if not pcfg.is_non_default():
        if clean_package and not _defer_clean_finalize:
            finalize_clean_package_dir(pkg_dir, tactic_cache_dir=tactic_cache_dir)
        return {"applied": False, "config": pcfg.to_dict()}
    pcfg.validate()

    manifest_path = pkg_dir / "package_manifest.json"
    manifest_init = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
    if manifest_init is not None and manifest_init.get("position_config"):
        raise ValueError("Precision overrides are not qualified for configurable RoPE/context exports")

    model_path = pkg_dir / "model.onnx"
    model = onnx.load(str(model_path), load_external_data=False)
    is_gguf_pkg = bool(
        (manifest_init is not None and "gguf_shards" in manifest_init)
        or any(n.op_type in ("MoEPacked", "MatMulPacked", "GatherPacked") for n in model.graph.node)
    )
    if is_gguf_pkg:
        validate_gguf_precision_config(pcfg)

    hf_reader = HFCheckpointReader(
        Path(hf_dir).expanduser(),
        require_checkpoint=precision_config_needs_hf_checkpoint(pcfg),
    )
    inits_by_name = {t.name: t for t in model.graph.initializer}

    # 1. Optional PLE engram override (q8_0 or iq4_nl) — validated before modifying existing package files
    if pcfg.ple_engram in ("q8_0", "iq4_nl"):
        write_gguf_ple_table(
            pkg_dir,
            pcfg.ple_engram,
            pcfg.engram_gguf_path,
            validate_engram=is_gguf_pkg or (pkg_dir / "ple_table.txt").is_file(),
        )

    # 2. Optional RoPE / Indexer cache, FP32 GDN/Indexer projections, and FP16 QSA projections
    #    All precision-override tensors are packed into the single `attn_consts.data` file.
    max_rotary_rows = 262144
    rope_cfg = DEFAULT_ROPE
    if "model.rotary_emb.cos_cache" in inits_by_name and len(inits_by_name["model.rotary_emb.cos_cache"].dims) >= 1:
        max_rotary_rows = int(inits_by_name["model.rotary_emb.cos_cache"].dims[0])
    bank_meta_path = pkg_dir / "bank_metadata.json"
    if bank_meta_path.is_file():
        pos_cfg = json.loads(bank_meta_path.read_text()).get("position_config")
        if isinstance(pos_cfg, dict):
            if "target_rows" in pos_cfg:
                max_rotary_rows = int(pos_cfg["target_rows"])
            if "rope" in pos_cfg and isinstance(pos_cfg["rope"], dict):
                rope_cfg = RopeConfig.from_dict(pos_cfg["rope"])
    cos64_f32_bytes, sin64_f32_bytes, cos32_f32_bytes, sin32_f32_bytes = compute_f32_rope_caches(
        max_rotary_rows, rope_cfg
    )
    pool_path = pkg_dir / "weights_pool.txt"
    pool_lines = pool_path.read_text().splitlines() if pool_path.exists() else []

    ac_path = pkg_dir / "attn_consts.data"
    old_ac_bytes = b""
    idx_cos_loc = ""
    if "capture.indexer_cos_cache.folded" in inits_by_name:
        idx_cos_loc = {e.key: e.value for e in inits_by_name["capture.indexer_cos_cache.folded"].external_data}.get(
            "location", ""
        )
    if ac_path.is_symlink() or ac_path.exists():
        if pcfg.indexer_dtype != "fp32" and idx_cos_loc == "attn_consts.data":
            old_ac_bytes = ac_path.read_bytes()
        ac_path.unlink()

    for legacy_blob in (
        "fp32_gates_and_indexer.data",
        "fp16_qsa_v_rc5.data",
        "fp16_qsa_kv.data",
        "fp16_qsa_qkv_o.data",
    ):
        p_leg = pkg_dir / legacy_blob
        if p_leg.is_symlink() or p_leg.exists():
            p_leg.unlink()

    ac_writer = AlignedBlobWriter(pkg_dir, "attn_consts.data")

    def add_ac_ext(onnx_name: str, raw_bytes: bytes, dt: int, dims: list[int]) -> tuple[str, int, int, int, list[int]]:
        info = ac_writer.write_raw(raw_bytes, dt, dims)
        inits_by_name[onnx_name] = make_ext_init(onnx_name, *info)
        return info

    if pcfg.indexer_dtype == "fp32":
        c64_info = add_ac_ext(
            "capture.indexer_cos_cache.folded", cos64_f32_bytes, TensorProto.FLOAT, [max_rotary_rows, 64]
        )
        s64_info = add_ac_ext(
            "capture.indexer_sin_cache.folded", sin64_f32_bytes, TensorProto.FLOAT, [max_rotary_rows, 64]
        )
        new_pool: list[str] = []
        for ln in pool_lines:
            if ln.startswith("pool 2 "):
                new_pool.append(f"pool 2 1 {c64_info[1]} {c64_info[2]} 2 {max_rotary_rows} 64 attn_consts.data")
            elif ln.startswith("pool 3 "):
                new_pool.append(f"pool 3 1 {s64_info[1]} {s64_info[2]} 2 {max_rotary_rows} 64 attn_consts.data")
            else:
                new_pool.append(ln)
        pool_lines = new_pool
    elif old_ac_bytes:
        ac_writer.write_raw(old_ac_bytes, TensorProto.UINT8, [len(old_ac_bytes)])

    if pcfg.rotary_cache_dtype == "fp32":
        c32_info = add_ac_ext("model.rotary_emb.cos_cache", cos32_f32_bytes, TensorProto.FLOAT, [max_rotary_rows, 32])
        s32_info = add_ac_ext("model.rotary_emb.sin_cache", sin32_f32_bytes, TensorProto.FLOAT, [max_rotary_rows, 32])
        new_pool = []
        for ln in pool_lines:
            if ln.startswith("pool 0 "):
                new_pool.append(f"pool 0 1 {c32_info[1]} {c32_info[2]} 2 {max_rotary_rows} 32 attn_consts.data")
            elif ln.startswith("pool 1 "):
                new_pool.append(f"pool 1 1 {s32_info[1]} {s32_info[2]} 2 {max_rotary_rows} 32 attn_consts.data")
            else:
                new_pool.append(ln)
        pool_lines = new_pool

    if pool_lines:
        write_text_replacing(pool_path, "\n".join(pool_lines) + "\n")

    # 3. Optional FP32 GDN gate projections & FP32 Indexer projections (packed into attn_consts.data)
    qmoe_layer_count = sum(1 for n in model.graph.node if n.domain == "com.microsoft" and n.op_type == "QMoE")
    num_layers = qmoe_layer_count if qmoe_layer_count > 0 else 48
    qsa_layers = sorted(
        int(m.group(1))
        for n in model.graph.node
        if n.op_type == "PackedSparseAttentionIndexer"
        for m in (re.search(r"layers\.(\d+)/", n.name),)
        if m is not None
    )
    if not qsa_layers:
        qsa_layers = list(range(3, num_layers, 4))
    qsa_layer_set = set(qsa_layers)

    if pcfg.gdn_gate_dtype == "fp32" or pcfg.indexer_dtype == "fp32":
        for lid in range(num_layers):
            lpfx = f"model.language_model.layers.{lid}"
            if lid not in qsa_layer_set and pcfg.gdn_gate_dtype == "fp32":
                w_a = np.ascontiguousarray(
                    hf_reader.read_bf16_tensor(f"{lpfx}.linear_attn.in_proj_a.weight").float().numpy().T,
                    dtype=np.float32,
                )
                w_b = np.ascontiguousarray(
                    hf_reader.read_bf16_tensor(f"{lpfx}.linear_attn.in_proj_b.weight").float().numpy().T,
                    dtype=np.float32,
                )
                add_ac_ext(
                    f"model.layers.{lid}.linear_attn.alpha.weight_t.f32",
                    w_a.tobytes(),
                    TensorProto.FLOAT,
                    list(w_a.shape),
                )
                add_ac_ext(
                    f"model.layers.{lid}.linear_attn.beta.weight_t.f32",
                    w_b.tobytes(),
                    TensorProto.FLOAT,
                    list(w_b.shape),
                )
            elif lid in qsa_layer_set and pcfg.indexer_dtype == "fp32":
                w_iqk = np.ascontiguousarray(
                    hf_reader.read_bf16_tensor(f"{lpfx}.self_attn.indexer.index_qk_proj.weight").float().numpy().T,
                    dtype=np.float32,
                )
                add_ac_ext(
                    f"model.layers.{lid}.self_attn.indexer_qk.weight_t.f32",
                    w_iqk.tobytes(),
                    TensorProto.FLOAT,
                    list(w_iqk.shape),
                )

    # 3b. Optional FP16 QSA V (`v_rc5_fp16`), K/V (`kv_fp16`), or Q/K/V/O (`fp16`) projections (packed into attn_consts.data)
    if pcfg.qsa_qkv_dtype == "v_rc5_fp16":
        for lid in qsa_layers:
            lpfx = f"model.language_model.layers.{lid}"
            w_v_hf = hf_reader.read_bf16_tensor(f"{lpfx}.self_attn.v_proj.weight")
            v_rows, v_cols = int(w_v_hf.shape[0]), int(w_v_hf.shape[1])
            w_f32 = w_v_hf.float().reshape(v_rows, v_cols // 32, 32)
            scales_bf16 = (w_f32.abs().amax(dim=-1) / 127.0).to(torch.bfloat16)
            scales_f32 = scales_bf16.float().unsqueeze(-1)
            q_signed = torch.where(scales_f32 > 0, torch.round(w_f32 / scales_f32), torch.zeros_like(w_f32)).clamp(
                -128.0, 127.0
            )
            w_bf16_deq = (q_signed.to(torch.bfloat16) * scales_bf16.unsqueeze(-1)).float().reshape(v_rows, v_cols)
            w_v_fp16_t = np.ascontiguousarray(w_bf16_deq.numpy().T, dtype=np.float16)
            add_ac_ext(
                f"model.layers.{lid}.self_attn.v.rc5_deq.fp16",
                w_v_fp16_t.tobytes(),
                TensorProto.FLOAT16,
                list(w_v_fp16_t.shape),
            )
    elif pcfg.qsa_qkv_dtype == "kv_fp16":
        kv_split_dims = [512, 512]
        for lid in qsa_layers:
            lpfx = f"model.language_model.layers.{lid}"
            w_k = hf_reader.read_bf16_tensor(f"{lpfx}.self_attn.k_proj.weight").float().numpy().astype(np.float16).T
            w_v = hf_reader.read_bf16_tensor(f"{lpfx}.self_attn.v_proj.weight").float().numpy().astype(np.float16).T
            kv_split_dims = [int(w_k.shape[1]), int(w_v.shape[1])]
            w_kv = np.ascontiguousarray(np.concatenate([w_k, w_v], axis=1), dtype=np.float16)
            add_ac_ext(
                f"model.layers.{lid}.self_attn.kv.weight_t.fp16", w_kv.tobytes(), TensorProto.FLOAT16, list(w_kv.shape)
            )
        inits_by_name["const_split_qsa_kv_512_512"] = numpy_helper.from_array(
            np.array(kv_split_dims, dtype=np.int64), name="const_split_qsa_kv_512_512"
        )
    elif pcfg.qsa_qkv_dtype == "fp16":
        qkv_split_dims = [12288, 512, 512]
        for lid in qsa_layers:
            lpfx = f"model.language_model.layers.{lid}"
            w_q = hf_reader.read_bf16_tensor(f"{lpfx}.self_attn.q_proj.weight").float().numpy().astype(np.float16).T
            w_k = hf_reader.read_bf16_tensor(f"{lpfx}.self_attn.k_proj.weight").float().numpy().astype(np.float16).T
            w_v = hf_reader.read_bf16_tensor(f"{lpfx}.self_attn.v_proj.weight").float().numpy().astype(np.float16).T
            qkv_split_dims = [int(w_q.shape[1]), int(w_k.shape[1]), int(w_v.shape[1])]
            w_qkv = np.ascontiguousarray(np.concatenate([w_q, w_k, w_v], axis=1), dtype=np.float16)
            add_ac_ext(
                f"model.layers.{lid}.self_attn.qkv.weight_t.fp16",
                w_qkv.tobytes(),
                TensorProto.FLOAT16,
                list(w_qkv.shape),
            )
            w_o = np.ascontiguousarray(
                hf_reader.read_bf16_tensor(f"{lpfx}.self_attn.o_proj.weight").float().numpy().astype(np.float16).T,
                dtype=np.float16,
            )
            add_ac_ext(
                f"model.layers.{lid}.self_attn.o_proj.weight_t.fp16",
                w_o.tobytes(),
                TensorProto.FLOAT16,
                list(w_o.shape),
            )
        inits_by_name["const_split_qsa_qkv_12288_512_512"] = numpy_helper.from_array(
            np.array(qkv_split_dims, dtype=np.int64), name="const_split_qsa_qkv_12288_512_512"
        )

    # 4. Inline norms (indexer q/k layernorm and Layer 1 PLE norms)
    if pcfg.indexer_dtype == "fp32":
        for name in list(inits_by_name.keys()):
            m_iq = re.match(r"^v_model\.layers\.(\d+)\.self_attn\.indexer\.q_layernorm\..*\.folded\.bf16$", name)
            m_ik = re.match(r"^v_model\.layers\.(\d+)\.self_attn\.indexer\.k_layernorm\..*\.folded\.bf16$", name)
            if m_iq:
                lid = int(m_iq.group(1))
                w = 1.0 + hf_reader.read_bf16_tensor(
                    f"model.language_model.layers.{lid}.self_attn.indexer.q_layernorm.weight"
                ).float().numpy().astype(np.float32)
                set_inline_f32(inits_by_name[name], w.flatten())
            elif m_ik:
                lid = int(m_ik.group(1))
                w = 1.0 + hf_reader.read_bf16_tensor(
                    f"model.language_model.layers.{lid}.self_attn.indexer.k_layernorm.weight"
                ).float().numpy().astype(np.float32)
                set_inline_f32(inits_by_name[name], w.flatten())

    if pcfg.ple_norm_dtype == "fp32":
        for p_key, oname in (
            ("model.language_model.layers.1.ple.norm_key.weight", "v_model.layers.1.ple.norm_key.Add_200.folded"),
            ("model.language_model.layers.1.ple.norm_query.weight", "v_model.layers.1.ple.norm_query.Add_204.folded"),
            ("model.language_model.layers.1.ple.norm_conv.weight", "v_model.layers.1.ple.norm_conv.Add_224.folded"),
        ):
            if oname in inits_by_name:
                w = 1.0 + hf_reader.read_bf16_tensor(p_key).float().numpy().astype(np.float32)
                set_inline_f32(inits_by_name[oname], w.flatten())

    kv_scale_inits: dict[str, TensorProto] = {}
    orig_dsa_scale_inputs: dict[str, list[str]] = {}
    for name, tp in inits_by_name.items():
        if re.match(r"^node_GuardedDSA_\d+_(k|v)_scale$", name):
            tp_copy = TensorProto()
            tp_copy.CopyFrom(tp)
            kv_scale_inits[name] = tp_copy
    for n in model.graph.node:
        if n.op_type == "DynamicSparseAttention" and len(n.input) >= 20 and n.input[18] and n.input[19]:
            orig_dsa_scale_inputs[n.name] = [n.input[18], n.input[19]]

    if pcfg.kv_cache_dtype in ("bf16", "fp16"):
        for name in list(inits_by_name.keys()):
            if re.match(r"^node_GuardedDSA_\d+_(k|v)_scale$", name):
                del inits_by_name[name]

    # 5. Rewrite nodes in model.graph.node
    node_by_output = {o: n for n in model.graph.node for o in n.output}
    existing_node_names = {n.name for n in model.graph.node}
    removed_qsa_mm_names: set[str] = set()
    packed_qsa_projs: dict[int, dict[str, onnx.NodeProto]] = {}
    for n in model.graph.node:
        if n.op_type == "MatMulPacked" and len(n.input) >= 2:
            m_qsa_p = re.match(r"^model\.layers\.(\d+)\.self_attn\.(q|k|v)\.gguf_weight$", n.input[1])
            if m_qsa_p:
                packed_qsa_projs.setdefault(int(m_qsa_p.group(1)), {})[m_qsa_p.group(2)] = n

    if pcfg.qsa_qkv_dtype == "fp16" and pcfg.indexer_dtype == "fp32":
        for n in model.graph.node:
            if n.op_type == "Split" and n.name.endswith("/SplitQsa"):
                mm_node = node_by_output.get(n.input[0])
                if mm_node is not None and mm_node.op_type == "MatMulNBits":
                    removed_qsa_mm_names.add(mm_node.name)
        for projs in packed_qsa_projs.values():
            if {"q", "k", "v"} <= projs.keys():
                removed_qsa_mm_names.add(projs["k"].name)
                removed_qsa_mm_names.add(projs["v"].name)
    elif pcfg.qsa_qkv_dtype == "kv_fp16" and pcfg.indexer_dtype == "fp32":
        for projs in packed_qsa_projs.values():
            if {"k", "v"} <= projs.keys():
                removed_qsa_mm_names.add(projs["v"].name)

    new_nodes: list[onnx.NodeProto] = []
    for n in model.graph.node:
        if n.name in removed_qsa_mm_names:
            continue
        if n.op_type == "RMSNormRotary":
            out_fp16 = (
                1 if (pcfg.kv_cache_dtype == "fp16" or pcfg.qsa_qkv_dtype in ("v_rc5_fp16", "kv_fp16", "fp16")) else 0
            )
            attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
            attrs["output_fp16"] = out_fp16
            new_nodes.append(
                helper.make_node(
                    "RMSNormRotary",
                    list(n.input),
                    list(n.output),
                    name=n.name,
                    domain=n.domain,
                    **attrs,
                )
            )
        elif n.op_type == "DynamicSparseAttention" and (
            pcfg.kv_cache_dtype in ("bf16", "fp16") or pcfg.qsa_qkv_dtype in ("v_rc5_fp16", "kv_fp16", "fp16")
        ):
            has_output_gate = len(n.input) > 20 and bool(n.input[20])
            if pcfg.kv_cache_dtype in ("bf16", "fp16"):
                if has_output_gate:
                    dsa_inputs = list(n.input)
                    dsa_inputs[18] = ""
                    dsa_inputs[19] = ""
                else:
                    dsa_inputs = list(n.input[:18])
            else:
                dsa_inputs = list(n.input)
            if pcfg.qsa_qkv_dtype == "kv_fp16" and len(dsa_inputs) > 14 and dsa_inputs[14]:
                # The unfused RMSNormRotary converted BF16 Q to FP16. Fused DSA shares TQuery for Q and K.
                q_fp16 = f"{dsa_inputs[0]}.fp16"
                new_nodes.append(
                    helper.make_node(
                        "Cast", [dsa_inputs[0]], [q_fp16], name=f"{n.name}/CastQueryF16", to=TensorProto.FLOAT16
                    )
                )
                dsa_inputs[0] = q_fp16
            dsa_attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
            dsa_attrs.setdefault("kv_num_heads", 2)
            dsa_attrs.setdefault("num_heads", 24)
            dsa_attrs.setdefault("scale", 0.0625)
            if pcfg.qsa_qkv_dtype == "fp16":
                dsa_out_orig = n.output[0]
                dsa_out_bf16 = f"{dsa_out_orig}.bf16"
                dsa_outputs = [dsa_out_bf16, *n.output[1:]]
                dsa_attrs["output_bf16"] = 1
                if has_output_gate:
                    gate_bf16 = f"{dsa_inputs[20]}.bf16"
                    new_nodes.append(
                        helper.make_node(
                            "Cast",
                            [dsa_inputs[20]],
                            [gate_bf16],
                            name=f"{n.name}/CastOutputGateBF16",
                            to=TensorProto.BFLOAT16,
                        )
                    )
                    dsa_inputs[20] = gate_bf16
                new_nodes.extend(
                    [
                        helper.make_node(
                            "DynamicSparseAttention",
                            dsa_inputs,
                            dsa_outputs,
                            name=n.name,
                            domain=n.domain,
                            **dsa_attrs,
                        ),
                        helper.make_node(
                            "Cast",
                            [dsa_out_bf16],
                            [dsa_out_orig],
                            name=f"{n.name}/CastOutputF16",
                            to=TensorProto.FLOAT16,
                        ),
                    ]
                )
            elif pcfg.qsa_qkv_dtype in ("v_rc5_fp16", "kv_fp16"):
                dsa_attrs["output_bf16"] = 1
                new_nodes.append(
                    helper.make_node(
                        "DynamicSparseAttention",
                        dsa_inputs,
                        list(n.output),
                        name=n.name,
                        domain=n.domain,
                        **dsa_attrs,
                    )
                )
            else:
                new_nodes.append(
                    helper.make_node(
                        "DynamicSparseAttention",
                        dsa_inputs,
                        list(n.output),
                        name=n.name,
                        domain=n.domain,
                        **dsa_attrs,
                    )
                )
        elif (
            pcfg.qsa_qkv_dtype == "fp16"
            and len(n.input) >= 2
            and (
                (
                    n.op_type == "MatMulNBits"
                    and re.match(r"^model\.layers\.(\d+)\.self_attn\.o_proj\.weight_t\.qweight$", n.input[1])
                )
                or (
                    n.op_type == "MatMulPacked"
                    and re.match(r"^model\.layers\.(\d+)\.self_attn\.o_proj\.gguf_weight$", n.input[1])
                )
            )
        ):
            m_o = re.match(r"^model\.layers\.(\d+)\.self_attn\.o_proj\.(?:weight_t\.qweight|gguf_weight)$", n.input[1])
            assert m_o is not None
            lid = int(m_o.group(1))
            o_out = n.output[0]
            o_fp16 = f"{o_out}.fp16"
            new_nodes.extend(
                [
                    helper.make_node(
                        "MatMul",
                        [n.input[0], f"model.layers.{lid}.self_attn.o_proj.weight_t.fp16"],
                        [o_fp16],
                        name=f"{n.name}/o_proj/MatMulF16",
                    ),
                    helper.make_node(
                        "Cast",
                        [o_fp16],
                        [o_out],
                        name=f"{n.name}/o_proj/CastOutBF16",
                        to=TensorProto.BFLOAT16,
                    ),
                ]
            )
        elif (
            n.op_type == "MatMulPacked"
            and pcfg.qsa_qkv_dtype == "v_rc5_fp16"
            and pcfg.indexer_dtype == "fp32"
            and len(n.input) >= 2
            and re.match(r"^model\.layers\.(\d+)\.self_attn\.v\.gguf_weight$", n.input[1])
        ):
            m_v = re.match(r"^model\.layers\.(\d+)\.self_attn\.v\.gguf_weight$", n.input[1])
            assert m_v is not None
            lid = int(m_v.group(1))
            a_name = n.input[0]
            a_fp16_name = f"{a_name}.v_cast_fp16"
            new_nodes.extend(
                [
                    helper.make_node(
                        "Cast", [a_name], [a_fp16_name], name=f"{n.name}/CastInputF16", to=TensorProto.FLOAT16
                    ),
                    helper.make_node(
                        "MatMul",
                        [a_fp16_name, f"model.layers.{lid}.self_attn.v.rc5_deq.fp16"],
                        list(n.output),
                        name=f"{n.name}/MatMulF16",
                    ),
                ]
            )
        elif (
            n.op_type == "MatMulPacked"
            and pcfg.qsa_qkv_dtype == "kv_fp16"
            and pcfg.indexer_dtype == "fp32"
            and len(n.input) >= 2
            and re.match(r"^model\.layers\.(\d+)\.self_attn\.k\.gguf_weight$", n.input[1])
        ):
            m_k = re.match(r"^model\.layers\.(\d+)\.self_attn\.k\.gguf_weight$", n.input[1])
            assert m_k is not None
            lid = int(m_k.group(1))
            v_node = packed_qsa_projs[lid]["v"]
            a_name = n.input[0]
            a_fp16_name = f"{a_name}.kv_cast_fp16"
            k_out = n.output[0]
            v_out = v_node.output[0]
            kv_fp16_out = f"{k_out}.kv_fp16"
            new_nodes.extend(
                [
                    helper.make_node(
                        "Cast", [a_name], [a_fp16_name], name=f"{n.name}/CastInputF16", to=TensorProto.FLOAT16
                    ),
                    helper.make_node(
                        "MatMul",
                        [a_fp16_name, f"model.layers.{lid}.self_attn.kv.weight_t.fp16"],
                        [kv_fp16_out],
                        name=f"{n.name}/kv/MatMulF16",
                    ),
                    helper.make_node(
                        "Split",
                        [kv_fp16_out, "const_split_qsa_kv_512_512"],
                        [k_out, v_out],
                        name=f"{n.name}/kv/SplitKvF16",
                        axis=-1,
                    ),
                ]
            )
        elif (
            n.op_type == "MatMulPacked"
            and pcfg.qsa_qkv_dtype == "fp16"
            and pcfg.indexer_dtype == "fp32"
            and len(n.input) >= 2
            and re.match(r"^model\.layers\.(\d+)\.self_attn\.q\.gguf_weight$", n.input[1])
        ):
            m_q = re.match(r"^model\.layers\.(\d+)\.self_attn\.q\.gguf_weight$", n.input[1])
            assert m_q is not None
            lid = int(m_q.group(1))
            k_node = packed_qsa_projs[lid]["k"]
            v_node = packed_qsa_projs[lid]["v"]
            a_name = n.input[0]
            a_fp16_name = f"{a_name}.qkv_cast_fp16"
            q_out = n.output[0]
            k_out = k_node.output[0]
            v_out = v_node.output[0]
            qkv_fp16_out = f"{q_out}.qkv_fp16"
            new_nodes.extend(
                [
                    helper.make_node(
                        "Cast", [a_name], [a_fp16_name], name=f"{n.name}/CastInputF16", to=TensorProto.FLOAT16
                    ),
                    helper.make_node(
                        "MatMul",
                        [a_fp16_name, f"model.layers.{lid}.self_attn.qkv.weight_t.fp16"],
                        [qkv_fp16_out],
                        name=f"{n.name}/qkv/MatMulF16",
                    ),
                    helper.make_node(
                        "Split",
                        [qkv_fp16_out, "const_split_qsa_qkv_12288_512_512"],
                        [q_gate_out := q_out, k_out, v_out],
                        name=f"{n.name}/qkv/SplitQsaF16",
                        axis=-1,
                    ),
                ]
            )
            _ = q_gate_out
        elif (
            n.op_type == "Split"
            and n.name.endswith("/SplitGdn")
            and pcfg.gdn_gate_dtype == "fp32"
            and f"{n.name}/beta/MatMulF32" not in existing_node_names
        ):
            mm_node = node_by_output[n.input[0]]
            a_name = mm_node.input[0]
            m_in_layer = re.search(r"layers\.(\d+)\.", a_name)
            assert m_in_layer is not None
            lid = int(m_in_layer.group(1))
            qkv_out, z_out, b_out, a_out = n.output[0], n.output[1], n.output[2], n.output[3]
            unused_b = f"{b_out}.unused_int8"
            unused_a = f"{a_out}.unused_int8"
            a_f32_name = f"{a_name}.cast_f32"
            new_nodes.extend(
                [
                    helper.make_node(
                        "Split", list(n.input), [qkv_out, z_out, unused_b, unused_a], name=n.name, axis=-1
                    ),
                    helper.make_node(
                        "Cast", [a_name], [a_f32_name], name=f"{n.name}/CastInputF32", to=TensorProto.FLOAT
                    ),
                    helper.make_node(
                        "MatMul",
                        [a_f32_name, f"model.layers.{lid}.linear_attn.beta.weight_t.f32"],
                        [b_out],
                        name=f"{n.name}/beta/MatMulF32",
                    ),
                    helper.make_node(
                        "MatMul",
                        [a_f32_name, f"model.layers.{lid}.linear_attn.alpha.weight_t.f32"],
                        [a_out],
                        name=f"{n.name}/alpha/MatMulF32",
                    ),
                ]
            )
        elif (
            n.op_type == "Split"
            and n.name.endswith("/SplitQsa")
            and pcfg.qsa_qkv_dtype == "v_rc5_fp16"
            and pcfg.indexer_dtype == "fp32"
        ):
            mm_node = node_by_output[n.input[0]]
            a_name = mm_node.input[0]
            m_in_layer = re.search(r"layers\.(\d+)\.", a_name)
            assert m_in_layer is not None
            lid = int(m_in_layer.group(1))
            iqk_out, q_gate_out, k_out, v_out = n.output[0], n.output[1], n.output[2], n.output[3]
            unused_iqk = iqk_out if iqk_out.endswith(".unused_int8") else f"{iqk_out}.unused_int8"
            unused_v = f"{v_out}.unused_int8"
            a_fp16_name = f"{a_name}.cast_fp16"
            new_nodes.append(
                helper.make_node(
                    "Split",
                    list(n.input),
                    [unused_iqk, q_gate_out, k_out, unused_v],
                    name=n.name,
                    axis=-1,
                )
            )
            if f"{n.name}/indexer_qk/MatMulF32" not in existing_node_names:
                a_f32_name = f"{a_name}.cast_f32"
                new_nodes.extend(
                    [
                        helper.make_node(
                            "Cast", [a_name], [a_f32_name], name=f"{n.name}/CastInputF32", to=TensorProto.FLOAT
                        ),
                        helper.make_node(
                            "MatMul",
                            [a_f32_name, f"model.layers.{lid}.self_attn.indexer_qk.weight_t.f32"],
                            [iqk_out],
                            name=f"{n.name}/indexer_qk/MatMulF32",
                        ),
                    ]
                )
            new_nodes.extend(
                [
                    helper.make_node(
                        "Cast", [a_name], [a_fp16_name], name=f"{n.name}/CastInputF16", to=TensorProto.FLOAT16
                    ),
                    helper.make_node(
                        "MatMul",
                        [a_fp16_name, f"model.layers.{lid}.self_attn.v.rc5_deq.fp16"],
                        [v_out],
                        name=f"{n.name}/v/MatMulF16",
                    ),
                ]
            )
        elif (
            n.op_type == "Split"
            and n.name.endswith("/SplitQsa")
            and pcfg.qsa_qkv_dtype == "kv_fp16"
            and pcfg.indexer_dtype == "fp32"
        ):
            mm_node = node_by_output[n.input[0]]
            a_name = mm_node.input[0]
            m_in_layer = re.search(r"layers\.(\d+)\.", a_name)
            assert m_in_layer is not None
            lid = int(m_in_layer.group(1))
            iqk_out, q_gate_out, k_out, v_out = n.output[0], n.output[1], n.output[2], n.output[3]
            unused_iqk = iqk_out if iqk_out.endswith(".unused_int8") else f"{iqk_out}.unused_int8"
            unused_k = f"{k_out}.unused_int8"
            unused_v = f"{v_out}.unused_int8"
            a_fp16_name = f"{a_name}.cast_fp16"
            kv_fp16_out = f"{n.input[0]}.kv_fp16"
            new_nodes.append(
                helper.make_node(
                    "Split",
                    list(n.input),
                    [unused_iqk, q_gate_out, unused_k, unused_v],
                    name=n.name,
                    axis=-1,
                )
            )
            if f"{n.name}/indexer_qk/MatMulF32" not in existing_node_names:
                a_f32_name = f"{a_name}.cast_f32"
                new_nodes.extend(
                    [
                        helper.make_node(
                            "Cast", [a_name], [a_f32_name], name=f"{n.name}/CastInputF32", to=TensorProto.FLOAT
                        ),
                        helper.make_node(
                            "MatMul",
                            [a_f32_name, f"model.layers.{lid}.self_attn.indexer_qk.weight_t.f32"],
                            [iqk_out],
                            name=f"{n.name}/indexer_qk/MatMulF32",
                        ),
                    ]
                )
            new_nodes.extend(
                [
                    helper.make_node(
                        "Cast", [a_name], [a_fp16_name], name=f"{n.name}/CastInputF16", to=TensorProto.FLOAT16
                    ),
                    helper.make_node(
                        "MatMul",
                        [a_fp16_name, f"model.layers.{lid}.self_attn.kv.weight_t.fp16"],
                        [kv_fp16_out],
                        name=f"{n.name}/kv/MatMulF16",
                    ),
                    helper.make_node(
                        "Split",
                        [kv_fp16_out, "const_split_qsa_kv_512_512"],
                        [k_out, v_out],
                        name=f"{n.name}/kv/SplitKvF16",
                        axis=-1,
                    ),
                ]
            )
        elif (
            n.op_type == "Split"
            and n.name.endswith("/SplitQsa")
            and pcfg.qsa_qkv_dtype == "fp16"
            and pcfg.indexer_dtype == "fp32"
        ):
            mm_node = node_by_output[n.input[0]]
            a_name = mm_node.input[0]
            m_in_layer = re.search(r"layers\.(\d+)\.", a_name)
            assert m_in_layer is not None
            lid = int(m_in_layer.group(1))
            iqk_out, q_gate_out, k_out, v_out = n.output[0], n.output[1], n.output[2], n.output[3]
            a_fp16_name = f"{a_name}.cast_fp16"
            qkv_fp16_out = f"{n.input[0]}.qkv_fp16"
            if f"{n.name}/indexer_qk/MatMulF32" not in existing_node_names:
                a_f32_name = f"{a_name}.cast_f32"
                new_nodes.extend(
                    [
                        helper.make_node(
                            "Cast", [a_name], [a_f32_name], name=f"{n.name}/CastInputF32", to=TensorProto.FLOAT
                        ),
                        helper.make_node(
                            "MatMul",
                            [a_f32_name, f"model.layers.{lid}.self_attn.indexer_qk.weight_t.f32"],
                            [iqk_out],
                            name=f"{n.name}/indexer_qk/MatMulF32",
                        ),
                    ]
                )
            new_nodes.extend(
                [
                    helper.make_node(
                        "Cast", [a_name], [a_fp16_name], name=f"{n.name}/CastInputF16", to=TensorProto.FLOAT16
                    ),
                    helper.make_node(
                        "MatMul",
                        [a_fp16_name, f"model.layers.{lid}.self_attn.qkv.weight_t.fp16"],
                        [qkv_fp16_out],
                        name=f"{n.name}/qkv/MatMulF16",
                    ),
                    helper.make_node(
                        "Split",
                        [qkv_fp16_out, "const_split_qsa_qkv_12288_512_512"],
                        [q_gate_out, k_out, v_out],
                        name=f"{n.name}/qkv/SplitQsaF16",
                        axis=-1,
                    ),
                ]
            )
        elif (
            n.op_type == "Split"
            and n.name.endswith("/SplitQsa")
            and pcfg.indexer_dtype == "fp32"
            and f"{n.name}/indexer_qk/MatMulF32" not in existing_node_names
        ):
            mm_node = node_by_output[n.input[0]]
            a_name = mm_node.input[0]
            m_in_layer = re.search(r"layers\.(\d+)\.", a_name)
            assert m_in_layer is not None
            lid = int(m_in_layer.group(1))
            iqk_out, q_gate_out, k_out, v_out = n.output[0], n.output[1], n.output[2], n.output[3]
            unused_iqk = f"{iqk_out}.unused_int8"
            a_f32_name = f"{a_name}.cast_f32"
            new_nodes.extend(
                [
                    helper.make_node(
                        "Split", list(n.input), [unused_iqk, q_gate_out, k_out, v_out], name=n.name, axis=-1
                    ),
                    helper.make_node(
                        "Cast", [a_name], [a_f32_name], name=f"{n.name}/CastInputF32", to=TensorProto.FLOAT
                    ),
                    helper.make_node(
                        "MatMul",
                        [a_f32_name, f"model.layers.{lid}.self_attn.indexer_qk.weight_t.f32"],
                        [iqk_out],
                        name=f"{n.name}/indexer_qk/MatMulF32",
                    ),
                ]
            )
        elif n.op_type == "MatMul" and n.name.endswith("/alpha/MatMul") and pcfg.gdn_gate_dtype == "fp32":
            a_name = n.input[0]
            m_in_layer = re.search(r"layers\.(\d+)\.", n.input[1])
            assert m_in_layer is not None
            lid = int(m_in_layer.group(1))
            a_f32_name = f"{a_name}.cast_f32"
            new_nodes.extend(
                [
                    helper.make_node(
                        "Cast", [a_name], [a_f32_name], name=f"{n.name}/CastInputF32", to=TensorProto.FLOAT
                    ),
                    helper.make_node(
                        "MatMul",
                        [a_f32_name, f"model.layers.{lid}.linear_attn.alpha.weight_t.f32"],
                        list(n.output),
                        name=f"{n.name}F32",
                    ),
                ]
            )
        elif n.op_type == "MatMul" and n.name.endswith("/beta/MatMul") and pcfg.gdn_gate_dtype == "fp32":
            a_name = n.input[0]
            m_in_layer = re.search(r"layers\.(\d+)\.", n.input[1])
            assert m_in_layer is not None
            lid = int(m_in_layer.group(1))
            a_f32_name = f"{a_name}.beta_cast_f32"
            new_nodes.extend(
                [
                    helper.make_node(
                        "Cast", [a_name], [a_f32_name], name=f"{n.name}/CastInputF32", to=TensorProto.FLOAT
                    ),
                    helper.make_node(
                        "MatMul",
                        [a_f32_name, f"model.layers.{lid}.linear_attn.beta.weight_t.f32"],
                        list(n.output),
                        name=f"{n.name}F32",
                    ),
                ]
            )
        elif n.op_type == "MatMul" and n.name.endswith("/indexer_qk/MatMul") and pcfg.indexer_dtype == "fp32":
            a_name = n.input[0]
            m_in_layer = re.search(r"layers\.(\d+)\.", n.input[1])
            assert m_in_layer is not None
            lid = int(m_in_layer.group(1))
            a_f32_name = f"{a_name}.cast_f32"
            new_nodes.extend(
                [
                    helper.make_node(
                        "Cast", [a_name], [a_f32_name], name=f"{n.name}/CastInputF32", to=TensorProto.FLOAT
                    ),
                    helper.make_node(
                        "MatMul",
                        [a_f32_name, f"model.layers.{lid}.self_attn.indexer_qk.weight_t.f32"],
                        list(n.output),
                        name=f"{n.name}F32",
                    ),
                ]
            )
        else:
            new_nodes.append(n)

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)

    # 6. Update graph inputs and outputs for KV cache and Indexer
    kv_elem_type = (
        TensorProto.FLOAT16
        if pcfg.kv_cache_dtype == "fp16"
        else (TensorProto.BFLOAT16 if pcfg.kv_cache_dtype == "bf16" else TensorProto.INT8)
    )
    for vi in model.graph.input:
        if re.match(r"^past_key_values\.\d+\.(key|value)$", vi.name) and pcfg.kv_cache_dtype in ("bf16", "fp16"):
            vi.type.tensor_type.elem_type = kv_elem_type
        elif re.match(r"^past_key_values\.\d+\.index_buffer$", vi.name) and pcfg.indexer_dtype == "fp32":
            vi.type.tensor_type.elem_type = TensorProto.FLOAT

    for vi in model.graph.output:
        if re.match(r"^present\.\d+\.(key|value)$", vi.name) and pcfg.kv_cache_dtype in ("bf16", "fp16"):
            vi.type.tensor_type.elem_type = kv_elem_type
        elif re.match(r"^present\.\d+\.index_buffer$", vi.name) and pcfg.indexer_dtype == "fp32":
            vi.type.tensor_type.elem_type = TensorProto.FLOAT
        elif re.match(r"^state_update\.\d+\.indexer_value$", vi.name) and pcfg.indexer_dtype == "fp32":
            vi.type.tensor_type.elem_type = TensorProto.FLOAT

    used_inputs = {inp for n in model.graph.node for inp in n.input if inp}
    final_inits = [init_tp for name, init_tp in inits_by_name.items() if name in used_inputs]
    del model.graph.initializer[:]
    model.graph.initializer.extend(final_inits)
    ensure_unified_dynamic_cache_model(model)
    save_model_replacing(model, model_path)

    # Context-tier graphs are copies of model.onnx; rebuild them so they match the transformed graph and attn_consts.data.
    rebuilt_tiers: list[str] = []
    for tier, (kv_cap, st_cap) in CONTEXT_TIERS.items():
        tier_path = pkg_dir / f"model_{tier}.onnx"
        if tier_path.exists():
            save_model_replacing(build_context_tier_model(model, kv_cap, st_cap), tier_path)
            rebuilt_tiers.append(tier)

    emitted_int8kv_onnx: str | None = None
    if (
        pcfg.emit_int8kv_variant
        and pcfg.kv_cache_dtype in ("bf16", "fp16")
        and kv_scale_inits
        and orig_dsa_scale_inputs
    ):
        model_int8kv = onnx.ModelProto()
        model_int8kv.CopyFrom(model)
        for n in model_int8kv.graph.node:
            if n.op_type == "DynamicSparseAttention" and n.name in orig_dsa_scale_inputs:
                while len(n.input) < 20:
                    n.input.append("")
                n.input[18], n.input[19] = orig_dsa_scale_inputs[n.name]
        for vi in model_int8kv.graph.input:
            if re.match(r"^past_key_values\.\d+\.(key|value)$", vi.name):
                vi.type.tensor_type.elem_type = TensorProto.INT8
        for vi in model_int8kv.graph.output:
            if re.match(r"^present\.\d+\.(key|value)$", vi.name):
                vi.type.tensor_type.elem_type = TensorProto.INT8
        int8_inits_map = {t.name: t for t in model_int8kv.graph.initializer}
        int8_inits_map.update(kv_scale_inits)
        used_int8_inputs = {inp for n in model_int8kv.graph.node for inp in n.input if inp}
        final_int8_inits = [init_tp for name, init_tp in int8_inits_map.items() if name in used_int8_inputs]
        del model_int8kv.graph.initializer[:]
        model_int8kv.graph.initializer.extend(final_int8_inits)
        ensure_unified_dynamic_cache_model(model_int8kv)
        emitted_int8kv_onnx = "model_int8kv.onnx"
        save_model_replacing(model_int8kv, pkg_dir / emitted_int8kv_onnx)

    emitted_1m_onnx: str | None = None
    if pcfg.emit_1m_yarn_variant:
        emitted_1m_onnx = emit_coexisting_1m_yarn_variant(pkg_dir, model_proto=model)

    # 7. Optionally consolidate external .data files (and PLE shards)
    keep_bank_meta = not clean_package or _defer_clean_finalize
    if (pkg_dir / "bank_metadata.json").is_file() and keep_bank_meta:
        sync_bank_metadata_from_models(pkg_dir)
    consolidation_info = apply_external_data_layout(
        pkg_dir,
        external_data_layout=pcfg.external_data_layout,
        consolidate_data_files=bool(pcfg.consolidate_data_files),
        ple_num_files=pcfg.ple_num_files,
        include_bank_metadata=keep_bank_meta,
    )

    # Copy tactic cache TSV for model_int8kv.onnx if model.onnx tactic cache exists
    if emitted_int8kv_onnx is not None and not clean_package:
        src_tsv = pkg_dir / "model.onnx.matmulnbits_fpa_intb.tsv"
        dst_tsv = pkg_dir / f"{emitted_int8kv_onnx}.matmulnbits_fpa_intb.tsv"
        if src_tsv.exists() and not dst_tsv.exists():
            shutil.copy2(src_tsv, dst_tsv)

    # Recompute GGUF weight/cache VRAM estimates when transforming a GGUF package
    updated_gguf_vram: dict[str, object] | None = None
    final_model = onnx.load(str(model_path), load_external_data=False) if is_gguf_pkg else model
    cfg_path = pkg_dir / "genai_config.json"
    gcfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else None

    if is_gguf_pkg:
        stats = compute_gguf_model_weight_stats(final_model)
        prev_vram = (manifest_init or {}).get("vram_and_blocks", {})
        base_small_file_bytes = int(prev_vram.get("baseline_small_file_bytes", stats["non_gguf_bytes"]))
        base_non_gguf_bytes = int(prev_vram.get("baseline_non_gguf_tensor_bytes", stats["non_gguf_bytes"]))
        eff_weight_bytes = stats["gguf_bytes"] + base_small_file_bytes + (stats["non_gguf_bytes"] - base_non_gguf_bytes)
        prefill_chunk_long = 8192
        prefill_chunk_32k = 4096
        if isinstance(gcfg, dict):
            model_sec = gcfg.get("model", {})
            qwen_sec = model_sec.get("qwen4_graph") or model_sec.get("qwen38_graph") or {}
            if isinstance(qwen_sec, dict):
                prefill_sec = qwen_sec.get("prefill", {})
                if isinstance(prefill_sec, dict) and prefill_sec.get("chunk"):
                    prefill_chunk_long = int(prefill_sec["chunk"])
            for prof_entry in gcfg.get("runtime_profiles", []):
                if isinstance(prof_entry, dict) and prof_entry.get("id") == "gpu-32k":
                    s_ov = prof_entry.get("overlay", {}).get("search", {})
                    if isinstance(s_ov, dict) and s_ov.get("chunk_size"):
                        prefill_chunk_32k = int(s_ov["chunk_size"])
        updated_gguf_vram = estimate_gguf_peak_vram_and_thresholds(
            eff_weight_bytes,
            moe_bytes=stats["moe_bytes"],
            kv_cache_dtype=pcfg.kv_cache_dtype,
            prefill_chunk_32k=prefill_chunk_32k,
            prefill_chunk_long=prefill_chunk_long,
        )
        updated_gguf_vram["baseline_small_file_bytes"] = base_small_file_bytes
        updated_gguf_vram["baseline_non_gguf_tensor_bytes"] = base_non_gguf_bytes

    # 8. Update genai_config.json session options and runtime_profiles
    if isinstance(gcfg, dict):
        gcfg["model"]["decoder"]["session_options"]["ep.cuda.gated_delta_net_bf16_precision"] = pcfg.gdn_precision
        explicit_profiles = (
            load_runtime_profiles_from_json(runtime_profiles_json)
            if runtime_profiles_json is not None
            else (json.loads(json.dumps(runtime_profiles)) if runtime_profiles is not None else None)
        )
        dec_cfg = gcfg.get("model", {}).get("decoder", {})
        is_qwen4_35b = int(dec_cfg.get("num_hidden_layers", 48)) == 40 and int(dec_cfg.get("hidden_size", 2560)) == 2048
        if explicit_profiles is not None:
            gcfg["runtime_profiles"] = explicit_profiles
        elif is_qwen4_35b and gcfg.get("runtime_profiles"):
            pass
        elif is_gguf_pkg and updated_gguf_vram is not None and "runtime_profiles" in gcfg:
            if emitted_int8kv_onnx is not None:
                gcfg["model"]["decoder"]["filename"] = "model.onnx"
            dec_fname = (
                None
                if emitted_int8kv_onnx is not None
                else gcfg.get("model", {}).get("decoder", {}).get("filename", "model.onnx")
            )
            gcfg["runtime_profiles"] = default_gguf_runtime_profiles(
                int(updated_gguf_vram["total_weight_bytes"]),  # type: ignore[arg-type]
                dec_fname,
                kv_cache_dtype=pcfg.kv_cache_dtype,
                prefill_chunk_32k=int(updated_gguf_vram["prefill_chunk_32k"]),  # type: ignore[arg-type]
                prefill_chunk_long=int(updated_gguf_vram["prefill_chunk_long"]),  # type: ignore[arg-type]
                popularity_file=existing_popularity_file(pkg_dir, gcfg),
                offload_decoder_filename=emitted_int8kv_onnx,
                clean_package=clean_package,
            )
        elif not is_gguf_pkg and gcfg.get("runtime_profiles"):
            if emitted_int8kv_onnx is not None:
                gcfg["model"]["decoder"]["filename"] = "model.onnx"
            dec_fname = (
                None
                if emitted_int8kv_onnx is not None
                else gcfg.get("model", {}).get("decoder", {}).get("filename", "model.onnx")
            )
            x_int4 = y_int3 = z_int2 = 0
            bs4, bs3, bs2 = 32, 64, 64
            for n in final_model.graph.node:
                if n.domain == "com.microsoft" and n.op_type == "QMoE":
                    attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
                    bits = int(attrs.get("expert_weight_bits", 4))
                    bs = int(attrs.get("block_size", 32 if bits == 4 else 64))
                    if bits == 4:
                        x_int4 += 1
                        bs4 = bs
                    elif bits == 3:
                        y_int3 += 1
                        bs3 = bs
                    elif bits == 2:
                        z_int2 += 1
                        bs2 = bs
            if x_int4 + y_int3 + z_int2 > 0:
                arch, dflash_arch = recover_profile_arch(pkg_dir, final_model)
                gcfg["runtime_profiles"] = default_qmoe_runtime_profiles(
                    dec_fname,
                    x_int4=x_int4,
                    y_int3=y_int3,
                    z_int2=z_int2,
                    bs4=bs4,
                    bs3=bs3,
                    bs2=bs2,
                    hidden_size=arch.hidden_size,
                    inter_size=arch.moe_intermediate_size,
                    num_experts=arch.num_experts,
                    reserved_blocks=compute_dflash2_reserved_blocks(arch, dflash_arch),
                    reserved_blocks_by_batch={
                        b: compute_dflash2_reserved_blocks(arch, dflash_arch, max_batch=b) for b in (1, 2, 4, 8)
                    },
                    popularity_file=existing_popularity_file(pkg_dir, gcfg),
                    kv_cache_dtype=pcfg.kv_cache_dtype,
                    offload_decoder_filename=emitted_int8kv_onnx,
                    clean_package=clean_package,
                )
        elif emitted_int8kv_onnx is not None:
            gcfg["model"]["decoder"]["filename"] = "model.onnx"
            for prof_entry in gcfg.get("runtime_profiles", []):
                dec_ov = prof_entry.get("overlay", {}).get("model", {}).get("decoder", {})
                sopts = dec_ov.get("session_options", {})
                if sopts.get("session.moe.offload.mode") == "required":
                    dec_ov["filename"] = emitted_int8kv_onnx
                elif "filename" in dec_ov:
                    del dec_ov["filename"]
        if clean_package:
            apply_clean_package_config(gcfg, tactic_cache_dir=tactic_cache_dir)
        resolve_runtime_profile_graphs(gcfg, {p.name for p in pkg_dir.glob("*.onnx")})
        set_runtime_profiles_popularity_file(gcfg.get("runtime_profiles"), existing_popularity_file(pkg_dir, gcfg))
        write_text_replacing(cfg_path, json.dumps(gcfg, indent=2) + "\n")

    # 9. Update package_manifest.json
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        manifest["precision_config"] = pcfg.to_dict()
        if is_gguf_pkg:
            if isinstance(manifest.get("ops"), dict):
                manifest["ops"]["MatMulPacked"] = sum(1 for n in final_model.graph.node if n.op_type == "MatMulPacked")
            if updated_gguf_vram is not None:
                manifest["vram_and_blocks"] = updated_gguf_vram
        if emitted_int8kv_onnx is not None or emitted_1m_onnx is not None:
            variants_dict: dict[str, str] = {f"{pcfg.kv_cache_dtype}_kv": "model.onnx"}
            if emitted_int8kv_onnx is not None:
                variants_dict["int8_kv"] = emitted_int8kv_onnx
            if emitted_1m_onnx is not None:
                variants_dict[f"{pcfg.kv_cache_dtype}_kv_1m_yarn4"] = emitted_1m_onnx
            manifest["onnx_variants"] = variants_dict
        if consolidation_info is not None and consolidation_info.get("consolidated"):
            manifest["external_data_files"] = [
                fname
                for fname in ("model.onnx.data", "dflash2.onnx.data", "embedding.onnx.data")
                if (pkg_dir / fname).exists()
            ]
        write_text_replacing(manifest_path, json.dumps(manifest, indent=2) + "\n")

    if clean_package and not _defer_clean_finalize:
        finalize_clean_package_dir(pkg_dir, tactic_cache_dir=tactic_cache_dir)

    return {
        "applied": True,
        "config": pcfg.to_dict(),
        "emitted_int8kv_onnx": emitted_int8kv_onnx,
        "emitted_1m_onnx": emitted_1m_onnx,
        "rebuilt_context_tiers": rebuilt_tiers,
        "consolidation": consolidation_info,
    }


def fuse_dsa_qknorm_rotary_gate(model: onnx.ModelProto) -> int:
    """Fuse RMSNormRotary(Q/K) + Sigmoid + Mul output gate into DynamicSparseAttention in-place.

    Rewrites every matching block:
      RMSNormRotary (Q) + RMSNormRotary (K) + DynamicSparseAttention + Sigmoid + Mul
    into a single DynamicSparseAttention node using inputs[11..15] (FP32 cos/sin caches,
    position_ids, FP32 q/k norm weights) and input[20] (pre-sigmoid output_gate), setting
    do_rotary=1 and qk_norm_epsilon. Returns the number of fused DSA blocks.
    """
    graph = model.graph
    producer = {out: n for n in graph.node for out in n.output if out}
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for n in graph.node:
        for inp in n.input:
            if inp:
                consumers.setdefault(inp, []).append(n)

    init_names = {i.name for i in graph.initializer}
    node_index = {id(n): idx for idx, n in enumerate(graph.node)}
    nodes_to_remove: set[int] = set()
    insert_before: dict[int, list[onnx.NodeProto]] = {}

    def _get_attr(node: onnx.NodeProto, name: str, default=None):
        for a in node.attribute:
            if a.name == name:
                return helper.get_attribute_value(a)
        return default

    def _set_attr(node: onnx.NodeProto, name: str, value) -> None:
        for a in node.attribute:
            if a.name == name:
                node.attribute.remove(a)
                break
        node.attribute.append(helper.make_attribute(name, value))

    fused_count = 0
    for dsa in list(graph.node):
        if dsa.op_type != "DynamicSparseAttention":
            continue

        pq = producer.get(dsa.input[0]) if len(dsa.input) > 0 else None
        pk = producer.get(dsa.input[1]) if len(dsa.input) > 1 else None
        out_consumers = consumers.get(dsa.output[0], []) if len(dsa.output) > 0 else []
        if (
            pq is None
            or pq.op_type != "RMSNormRotary"
            or len(consumers.get(dsa.input[0], [])) != 1
            or pk is None
            or pk.op_type != "RMSNormRotary"
            or len(consumers.get(dsa.input[1], [])) != 1
            or len(out_consumers) != 1
            or out_consumers[0].op_type != "Mul"
        ):
            continue

        mul_node = out_consumers[0]
        other_inputs = [x for x in mul_node.input if x != dsa.output[0]]
        if len(other_inputs) != 1:
            continue
        sig_node = producer.get(other_inputs[0])
        if sig_node is None or sig_node.op_type != "Sigmoid" or len(consumers.get(other_inputs[0], [])) != 1:
            continue

        q_pos, q_cos, q_sin = pq.input[2], pq.input[3], pq.input[4]
        k_pos, k_cos, k_sin = pk.input[2], pk.input[3], pk.input[4]
        if (q_pos, q_cos, q_sin) != (k_pos, k_cos, k_sin):
            continue
        eps_q = float(_get_attr(pq, "epsilon", 1e-6))
        eps_k = float(_get_attr(pk, "epsilon", 1e-6))
        if abs(eps_q - eps_k) > 1e-9:
            continue
        if _get_attr(pq, "output_fp16", 0) or _get_attr(pk, "output_fp16", 0):
            continue

        gate_3d = sig_node.input[0]
        gate_reshape = producer.get(gate_3d)
        if gate_reshape is None or gate_reshape.op_type != "Reshape":
            continue
        shape_3d_const = gate_reshape.input[1]
        if shape_3d_const not in init_names:
            continue

        pk_src = producer.get(pk.input[0])
        if pk_src is None or pk_src.op_type != "Reshape" or len(consumers.get(pk.input[0], [])) != 1:
            continue
        graph_outputs = {out.name for out in graph.output}
        if any(out in graph_outputs for node in (pq, pk, pk_src, sig_node) for out in node.output):
            continue
        if dsa.output[0] in graph_outputs:
            continue
        k_3d_name = pk_src.input[0]

        q_3d_name = f"{dsa.name}/QsaProjPrep/q_only_3d"
        q_reshape = helper.make_node(
            "Reshape",
            inputs=[pq.input[0], shape_3d_const],
            outputs=[q_3d_name],
            name=f"{dsa.name}/QsaProjPrep/ReshapeQ3D",
        )
        insert_before.setdefault(node_index[id(dsa)], []).append(q_reshape)

        while len(dsa.input) < 21:
            dsa.input.append("")
        dsa.input[0] = q_3d_name
        dsa.input[1] = k_3d_name
        dsa.input[11] = q_cos
        dsa.input[12] = q_sin
        dsa.input[13] = q_pos
        dsa.input[14] = pq.input[1]
        dsa.input[15] = pk.input[1]
        dsa.input[20] = gate_3d

        _set_attr(dsa, "do_rotary", 1)
        _set_attr(dsa, "qk_norm_epsilon", eps_q)
        dsa.output[0] = mul_node.output[0]

        nodes_to_remove.add(node_index[id(pk_src)])
        nodes_to_remove.add(node_index[id(pq)])
        nodes_to_remove.add(node_index[id(pk)])
        nodes_to_remove.add(node_index[id(sig_node)])
        nodes_to_remove.add(node_index[id(mul_node)])
        fused_count += 1

    if fused_count == 0:
        return 0

    new_nodes = []
    for idx, n in enumerate(graph.node):
        if idx in insert_before:
            new_nodes.extend(insert_before[idx])
        if idx not in nodes_to_remove:
            new_nodes.append(n)
    # Legacy graphs emit the output-gate Reshape after the attention node, so the fused node consumes it before it is
    # produced; restore a topological order.
    new_nodes = _topological_sort(graph, new_nodes)
    del graph.node[:]
    graph.node.extend(new_nodes)

    live_tensors = set()
    for n in graph.node:
        live_tensors.update(t for t in n.input if t)
        live_tensors.update(t for t in n.output if t)
    kept_vi = [vi for vi in graph.value_info if vi.name in live_tensors]
    del graph.value_info[:]
    graph.value_info.extend(kept_vi)
    kept_inits = [init for init in graph.initializer if init.name in live_tensors]
    del graph.initializer[:]
    graph.initializer.extend(kept_inits)
    return fused_count
