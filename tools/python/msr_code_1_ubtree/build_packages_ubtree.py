#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Build Qwen3.8-27B / MSR-Code-1 + UBTree ONNX Runtime GenAI model packages.

The source target packages must already be exported for tree verification (model builder options
``use_paged_attention=true state_update_capacity=32 tree_verification=true``); this tool checks that
contract, adds the UBTree drafters, and never edits the target graph or its decoder bindings.

Supported inputs are text-only paged-attention GenAI packages of the 64-layer Qwen3.8-27B target: an INT4
model-builder package and, optionally, an EXL3 package (for example the output of
``qwen_3.8_27b/build_package_exl3.py``). Graph filenames come from ``genai_config.json`` (``model.decoder``,
``model.embedding`` and every runtime-profile overlay), and each graph is linked together with the external-data
files its own initializers name, after checking that they stay inside the package and cover every tensor's bytes.
Files referenced by retained ``shared_initializers`` descriptors are also validated and linked, even if no graph
references them as external data.
Packages that configure vision, speech or encoder components are rejected before any output is written. The
drafter uses the target's configured auxiliary output binding and ``engine.dynamic_batching.block_size``.
The discrete-only batch-4 tier is rejected if it would narrow a tier without a device-type restriction or
replace an existing tier's decoder, session options, or other non-tuning settings. Final profile layouts
are checked before staging. Each completed package is published by renaming its sibling staging directory;
an existing package is restored if that directory cannot be installed.

One drafter is exported per activation dtype of the configured decoders (``ubtree.onnx`` for the base decoder,
``ubtree_<dtype>.onnx`` for another), each adopting its paired decoder's LM head (INT4 ``MatMulNBits`` or EXL3
``MatMulPacked``). Every drafter keeps its own copy of the head, and ``shared_initializers`` let GenAI bind the
target's device copy instead of loading it twice.
"""

from __future__ import annotations

import argparse
import copy
import filecmp
import json
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path, PurePosixPath

import numpy as np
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

from builders.base import tree_parent_ids_input_positions  # noqa: E402
from builders.ubtree import UBTreeBuilder  # noqa: E402
from loaders.component import ComponentModelLoader  # noqa: E402
from qwen4.package_paths import make_staging_dir, publish_staged_dir, reject_output_overlap  # noqa: E402

STATE_UPDATE_CAPACITY = 32
# Qwen3.8-27B / MSR-Code-1: 16 full-attention layers and 48 linear-attention layers.
EXPECTED_TREE_OP_COUNTS = {"PagedAttention": 16, "VarlenCausalConvWithState": 48, "GatedDeltaNet": 48}
TARGET_EXPORT_HINT = (
    "export the target with the model builder options "
    f"use_paged_attention=true state_update_capacity={STATE_UPDATE_CAPACITY} tree_verification=true"
)
# GenAI's default `engine.dynamic_batching.block_size`.
DEFAULT_PAGED_BLOCK_SIZE = 256
# Multimodal components whose graphs and processor assets this text-only tool does not export.
UNSUPPORTED_MODEL_SECTIONS = ("vision", "speech", "encoder")
REQUIRED_METADATA_FILES = ("tokenizer.json", "tokenizer_config.json")
OPTIONAL_METADATA_FILES = (
    "chat_template.jinja",
    "config.json",
    "embedding.safetensors",
    "generation_config.json",
    "special_tokens_map.json",
    "exl3_export.json",
)
DRAFTER_DTYPES = {
    TensorProto.FLOAT16: (ir.DataType.FLOAT16, "fp16"),
    TensorProto.BFLOAT16: (ir.DataType.BFLOAT16, "bf16"),
}
GIB = 1 << 30
# 32 GiB-class GPUs report a little less than 32 GiB in total (an RTX 5090 reports ~31.8 GiB), so the batch-4 tier
# spans 30 GiB up to, but not including, 34 GiB.
BATCH4_PROFILE_ID = "32g-batch4"
BATCH4_TOTAL_MEMORY_BYTES = (30 * GIB, 34 * GIB - 1)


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


def package_file(pkg: Path, name: str, label: str) -> Path:
    """Resolve a config-named package file, refusing names that could leave ``pkg``."""
    text = str(name)
    relative = PurePosixPath(text)
    if (
        not text
        or relative.is_absolute()
        or "\\" in text
        or ":" in text
        or any(part in ("", ".", "..") for part in text.split("/"))
    ):
        raise ValueError(f"{label} ({name!r}) must be a package-relative path without '.' or '..' parts")
    path = pkg / text
    try:
        path.resolve().relative_to(pkg.resolve())
    except ValueError as error:
        raise ValueError(f"{label} ({name!r}) resolves outside {pkg}") from error
    if not path.is_file():
        raise FileNotFoundError(f"{label} ({name!r}) does not exist in {pkg}")
    return path


def graph_sidecars(pkg: Path, graph: str) -> list[str]:
    """Return the package-relative external-data files of ``graph`` after validating every tensor reference.

    The shared component loader rejects absolute, traversing or missing locations and tensor byte ranges that do not
    fit inside their file.
    """
    path = package_file(pkg, graph, "ONNX graph")
    loader = ComponentModelLoader(path, graph)
    proto = onnx.load(str(path), load_external_data=False)
    files = loader.external_data_files(list(loader.iter_external_tensors(proto)))
    graph_dir = PurePosixPath(graph).parent
    return sorted((graph_dir / location).as_posix() for location, _ in files)


def link_onnx_with_external_data(src_dir: Path, dst_dir: Path, onnx_name: str) -> list[str]:
    """Link ``onnx_name`` and every validated external-data sidecar it references from ``src_dir`` into ``dst_dir``."""
    sidecars = graph_sidecars(src_dir, onnx_name)
    for rel in (onnx_name, *sidecars):
        dst_file = dst_dir / rel
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        link_or_copy(src_dir / rel, dst_file)
    return sidecars


def external_data_info(tensor: onnx.TensorProto) -> dict[str, str]:
    return {entry.key: entry.value for entry in tensor.external_data}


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


def byte_ranges_equal(path_a: Path, offset_a: int, path_b: Path, offset_b: int, length: int) -> bool:
    chunk = 8 << 20
    with open(path_a, "rb") as file_a, open(path_b, "rb") as file_b:
        file_a.seek(offset_a)
        file_b.seek(offset_b)
        remaining = length
        while remaining:
            size = min(chunk, remaining)
            data_a = file_a.read(size)
            if len(data_a) != size or data_a != file_b.read(size):
                return False
            remaining -= size
    return True


def shared_initializers_match(pkg: Path, base: list[dict], other: list[dict]) -> bool:
    if len(base) != len(other):
        return False
    for a, b in zip(base, other, strict=True):
        if a == b:
            continue
        if any(a[key] != b[key] for key in ("name", "length", "data_type", "shape")):
            return False
        if not byte_ranges_equal(
            pkg / a["data_file"], int(a["offset"]), pkg / b["data_file"], int(b["offset"]), int(a["length"])
        ):
            return False
    return True


def lm_head_shared_initializers(drafter_onnx: Path, target_onnx: Path, target_rel: str) -> list[dict]:
    """Return ``shared_initializers`` records that bind the drafter's adopted LM head to the target's bytes.

    The drafter saved its own copy of every LM-head weight; each record names the target's copy (package-relative
    ``data_file``) and is only emitted once both copies are verified to hold the same bytes.
    """
    drafter = onnx.load(str(drafter_onnx), load_external_data=False)
    target = onnx.load(str(target_onnx), load_external_data=False)
    node = next((n for n in drafter.graph.node if n.name == "/lm_head/MatMul"), None)
    if node is None:
        raise ValueError(f"{drafter_onnx}: missing the /lm_head/MatMul node")
    names = [name for name in node.input[1:] if name]
    drafter_inits = {init.name: init for init in drafter.graph.initializer}
    target_inits = {init.name: init for init in target.graph.initializer}
    missing = [name for name in names if name not in target_inits or name not in drafter_inits]
    if missing:
        raise ValueError(f"{drafter_onnx}: LM head initializers {missing} are not shared with {target_rel}")
    target_dir = PurePosixPath(target_rel).parent
    records = shared_initializer_records([target_inits[name] for name in names])
    for record, own in zip(records, shared_initializer_records([drafter_inits[name] for name in names]), strict=True):
        if (record["data_type"], record["shape"], record["length"]) != (own["data_type"], own["shape"], own["length"]):
            raise ValueError(f"{drafter_onnx}: LM head tensor {record['name']} does not match {target_rel}")
        if not byte_ranges_equal(
            drafter_onnx.parent / own["data_file"],
            int(own["offset"]),
            target_onnx.parent / record["data_file"],
            int(record["offset"]),
            int(record["length"]),
        ):
            raise ValueError(f"{drafter_onnx}: LM head tensor {record['name']} holds different bytes than {target_rel}")
        record["data_file"] = (target_dir / record["data_file"]).as_posix()
    return records


def require_tree_target(onnx_path: Path, capacity: int = STATE_UPDATE_CAPACITY) -> None:
    """Check that the target graph and LM head are compatible with UBTree.

    The model builder's ``tree_verification`` option declares ``tree_parent_ids`` and binds it to every
    tree-aware op. The packager never edits the target graph and only adopts symmetric INT4 heads.
    """
    graph = onnx.load(str(onnx_path), load_external_data=False).graph
    tree_input = next((value for value in graph.input if value.name == "tree_parent_ids"), None)
    if (
        tree_input is None
        or tree_input.type.tensor_type.elem_type != TensorProto.INT32
        or len(tree_input.type.tensor_type.shape.dim) != 1
    ):
        raise ValueError(f"{onnx_path}: missing the int32 rank-1 tree_parent_ids input; {TARGET_EXPORT_HINT}")

    positions = tree_parent_ids_input_positions()
    counts = dict.fromkeys(positions, 0)
    for node in graph.node:
        if (
            (node.domain, node.op_type) == ("com.microsoft", "MatMulNBits")
            and len(node.input) > 3
            and node.input[1] == "lm_head.MatMul.weight_Q4"
            and node.input[3]
        ):
            raise ValueError(f"{onnx_path}: UBTree requires a symmetric INT4 LM head (no explicit zero points)")
        index = positions.get(node.op_type)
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


def require_text_only_target(cfg: dict) -> None:
    """Reject targets with multimodal components: their graphs and processor assets are not exported."""
    found = [f"model.{name}" for name in UNSUPPORTED_MODEL_SECTIONS if cfg["model"].get(name)]
    if cfg["model"]["decoder"].get("pipeline"):
        found.append("model.decoder.pipeline")
    for profile in cfg.get("runtime_profiles", []):
        overlay = profile.get("overlay", {}).get("model", {})
        found.extend(
            f"runtime profile {profile.get('id')!r} model.{name}"
            for name in UNSUPPORTED_MODEL_SECTIONS
            if name in overlay
        )
    if found:
        raise ValueError(
            f"genai_config.json configures {', '.join(found)}; this tool builds text-only UBTree packages and does "
            "not export vision, speech or encoder graphs or their processor assets. Export a text-only target "
            "package first."
        )


def paged_block_size(cfg: dict) -> int:
    """Return the target's KV page size, which the drafter's paged KV cache has to share."""
    batching = cfg.get("engine", {}).get("dynamic_batching")
    if not isinstance(batching, dict):
        raise ValueError(f"genai_config.json has no engine.dynamic_batching section; {TARGET_EXPORT_HINT}")
    size = batching.get("block_size", DEFAULT_PAGED_BLOCK_SIZE)
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise ValueError(
            f"genai_config.json engine.dynamic_batching.block_size must be a positive integer, got {size!r}"
        )
    for profile in cfg.get("runtime_profiles", []):
        overlay = profile.get("overlay", {}).get("engine", {}).get("dynamic_batching", {})
        if overlay.get("block_size", size) != size:
            raise ValueError(
                f"runtime profile {profile.get('id')!r} changes the KV page size to {overlay['block_size']}, but one "
                f"drafter graph serves every profile with the target's {size}-token pages"
            )
    return size


def graph_output_dtype(onnx_path: Path, name: str) -> int:
    graph = onnx.load(str(onnx_path), load_external_data=False).graph
    value = next((output for output in graph.output if output.name == name), None)
    if value is None:
        raise ValueError(f"{onnx_path}: missing the {name} output the UBTree drafter reads")
    return value.type.tensor_type.elem_type


@dataclass
class TargetPackage:
    """A validated source package: its config, the graphs it configures, and the drafter each decoder pairs with."""

    src: Path
    cfg: dict
    page_size: int
    aux_name: str
    decoders: list[str]
    embeddings: list[str]
    decoder_dtypes: dict[str, int]
    sidecars: dict[str, list[str]] = field(default_factory=dict)
    shared_initializer_files: list[str] = field(default_factory=list)

    @property
    def graphs(self) -> list[str]:
        return [*self.decoders, *(name for name in self.embeddings if name not in self.decoders)]

    def drafter_names(self) -> dict[int, str]:
        """Map each decoder activation dtype to its drafter filename; the base decoder's is ``ubtree.onnx``."""
        base_dtype = self.decoder_dtypes[self.decoders[0]]
        names = {}
        for decoder in self.decoders:
            dtype = self.decoder_dtypes[decoder]
            names.setdefault(dtype, "ubtree.onnx" if dtype == base_dtype else f"ubtree_{DRAFTER_DTYPES[dtype][1]}.onnx")
        return names


def configured_graphs(cfg: dict, section: str, default: str | None) -> list[str]:
    """Return ``model.<section>.filename`` followed by every distinct runtime-profile overlay of it."""
    names = []
    base = cfg["model"].get(section, {}).get("filename", default) if section in cfg["model"] or default else None
    if base:
        names.append(base)
    for profile in cfg.get("runtime_profiles", []):
        name = profile.get("overlay", {}).get("model", {}).get(section, {}).get("filename")
        if name and name not in names:
            names.append(name)
    return names


def retained_shared_initializer_files(src: Path, cfg: dict) -> list[str]:
    files = set()
    models = [cfg["model"], *(p.get("overlay", {}).get("model", {}) for p in cfg.get("runtime_profiles", []))]
    for model in models:
        # The packager replaces dflash2/ubtree and drops mtp; those source descriptors are not retained.
        for section in ("decoder", "embedding", "draft"):
            for record in model.get(section, {}).get("shared_initializers", []):
                label = f"model.{section}.shared_initializers[{record['name']!r}]"
                name = record["data_file"]
                path = package_file(src, name, f"{label}.data_file")
                offset = record.get("offset", "")
                length = record["length"]
                if offset == "":
                    offset = "0"
                if not all(
                    isinstance(value, str) and value.isascii() and value.isdecimal() for value in (offset, length)
                ):
                    raise ValueError(f"{label}: offset and length must be unsigned decimal strings")
                if int(offset) + int(length) > path.stat().st_size:
                    raise ValueError(f"{label}: byte range exceeds {name!r}")
                files.add(name)
    return sorted(files)


def inspect_target_package(src: Path) -> TargetPackage:
    """Validate a source package before any output is written."""
    cfg = json.loads(package_file(src, "genai_config.json", "genai_config.json").read_text(encoding="utf-8"))
    require_text_only_target(cfg)
    require_tree_target_config(cfg)
    page_size = paged_block_size(cfg)
    for name in REQUIRED_METADATA_FILES:
        package_file(src, name, name)
    decoders = configured_graphs(cfg, "decoder", "model.onnx")
    if not cfg["model"].get("embedding", {}).get("filename"):
        raise ValueError(
            f"{src}: UBTree requires model.embedding.filename for the shared token embedding; "
            "for the CUDA INT4 builder export, add text_only=true exclude_embeds=true exclude_mtp=true"
        )
    embeddings = configured_graphs(cfg, "embedding", None)
    aux_name = cfg["model"]["decoder"].get("outputs", {}).get("aux_hidden_states", "aux_hidden_states")
    decoder_dtypes = {}
    for decoder in decoders:
        path = package_file(src, decoder, "model.decoder.filename")
        require_tree_target(path)
        dtype = graph_output_dtype(path, aux_name)
        if dtype not in DRAFTER_DTYPES:
            raise ValueError(f"{path}: {aux_name} must be FP16 or BF16 for the UBTree drafter, got {dtype}")
        decoder_dtypes[decoder] = dtype
    package = TargetPackage(src, cfg, page_size, aux_name, decoders, embeddings, decoder_dtypes)
    package.sidecars = {graph: graph_sidecars(src, graph) for graph in package.graphs}
    package.shared_initializer_files = retained_shared_initializer_files(src, cfg)
    generated = {
        path.casefold() for name in package.drafter_names().values() for path in (name, f"{name}.data")
    }
    generated.add("genai_config.json")
    target_files = {*package.graphs, *package.shared_initializer_files}
    target_files.update(sidecar for files in package.sidecars.values() for sidecar in files)
    for path in sorted(target_files):
        if path.split("/", 1)[0].casefold() in generated:
            raise ValueError(f"{src}: target file {path!r} conflicts with generated UBTree files")
    return package


def build_ubtree_drafter(
    out_dir: Path,
    ubtree_ckpt: Path,
    target_bf16_dir: Path,
    embed_weight,
    io_dtype: ir.DataType,
    target_onnx: Path,
    paged_block_size: int,
    filename: str = "ubtree.onnx",
) -> dict:
    """Export a UBTree drafter with ``io_dtype`` I/O that adopts ``target_onnx``'s LM head.

    The shared block-drafter adoption path copies the target's LM-head operator, attributes and weights into the
    drafter before it is saved, so the drafter graph is self-contained. Return the matching runtime config.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_f in (out_dir / filename, out_dir / f"{filename}.data"):
        if old_f.exists():
            old_f.unlink()

    builder = UBTreeBuilder(
        draft_dir=str(ubtree_ckpt),
        target_dir=str(target_bf16_dir),
        io_dtype=io_dtype,
        paged_block_size=paged_block_size,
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
    with tempfile.TemporaryDirectory(dir=out_dir, prefix=".ubtree-cache-") as cache_dir:
        builder.cache_dir = cache_dir
        builder.make_model()
        builder.adopt_target_tensors(str(target_onnx))
        load_adopted_lm_head(builder)
        builder.save_model(str(out_dir))
    section = builder.genai_config_section()
    section["aux_hidden_state_layers"] = [int(layer) + 1 for layer in builder.target_layer_ids]
    return section


def load_adopted_lm_head(builder: UBTreeBuilder) -> None:
    """Read the adopted LM-head tensors into memory before the drafter is saved.

    The target sidecars were linked into the output package and validated by ``graph_sidecars``; onnx_ir refuses
    to read hard-linked external data lazily, so the adopted bytes are read here instead.
    """
    node = next(node for node in builder.graph if node.name == "/lm_head/MatMul")
    for value in node.inputs[1:]:
        tensor = None if value is None else value.const_value
        if not isinstance(tensor, ir.ExternalTensor):
            continue
        with open(tensor.path, "rb") as file:
            file.seek(tensor.offset or 0)
            data = file.read(tensor.nbytes)
        if len(data) != tensor.nbytes:
            raise ValueError(f"{tensor.path}: LM head tensor {tensor.name} is truncated")
        array = np.frombuffer(data, dtype=tensor.dtype.numpy()).reshape(tensor.shape.numpy())
        value.const_value = ir.Tensor(array, dtype=tensor.dtype, name=tensor.name)


def insert_memory_tier(profiles: list[dict], profile: dict, base_config: dict) -> None:
    """Append ``profile``, narrowing existing tiers so no two total-device-memory ranges overlap.

    GenAI rejects overlapping eligibility ranges, so a tier that straddles one edge of the new range is clipped to
    end before (or start after) it. A tier inside the new range, or one that would have to be split, is an error.
    Clipping must preserve device-type coverage. The batch-4 tier can retune batching and chunk size, but must not
    drop other source overrides.
    """
    def displaced_field(source: dict, replacement: dict, base: dict, prefix: tuple[str, ...] = ()) -> str | None:
        for key, value in source.items():
            path = (*prefix, key)
            if isinstance(value, dict):
                if field := displaced_field(value, replacement.get(key, {}), base.get(key, {}), path):
                    return field
            elif key in replacement and (prefix == ("engine", "dynamic_batching") or path == ("search", "chunk_size")):
                continue
            elif value != replacement.get(key, base.get(key)):
                return ".".join(path)
        return None

    eligibility = profile["eligibility"]
    low = eligibility["minimum_total_device_memory_bytes"]
    high = eligibility["maximum_total_device_memory_bytes"]
    for other in profiles:
        if other.get("id") == profile["id"]:
            raise ValueError(f"runtime profile {profile['id']!r} is reserved for batch-4 tuning")
        other_eligibility = other.get("eligibility", {})
        other_integrated = other_eligibility.get("is_integrated", other_eligibility.get("is_integrated_device"))
        integrated = eligibility.get("is_integrated", eligibility.get("is_integrated_device"))
        if other_integrated is not None and integrated is not None and other_integrated != integrated:
            continue
        other_low = other_eligibility.get("minimum_total_device_memory_bytes", 0)
        other_high = other_eligibility.get("maximum_total_device_memory_bytes")
        if other_low > high or (other_high is not None and other_high < low):
            continue
        if other_integrated is None and integrated is not None:
            raise ValueError(
                f"runtime profile {other.get('id')!r} covers all device types; cannot clip it for "
                f"{profile['id']!r} with is_integrated={integrated}"
            )
        inside = other_low >= low and other_high is not None and other_high <= high
        around = other_low < low and (other_high is None or other_high > high)
        if inside or around:
            raise ValueError(
                f"runtime profile {other.get('id')!r} cannot make room for {profile['id']!r} "
                f"({low}..{high} bytes of total device memory)"
            )
        if field := displaced_field(other.get("overlay", {}), profile["overlay"], base_config):
            raise ValueError(
                f"runtime profile {other.get('id')!r}: adding {profile['id']!r} would displace {field}"
            )
        if other_low < low:
            other_eligibility["maximum_total_device_memory_bytes"] = low - 1
        else:
            other_eligibility["minimum_total_device_memory_bytes"] = high + 1
    profiles.append(profile)


def validate_profile_layout(profiles: list[dict]) -> None:
    """Check final profile IDs and eligibility intervals using GenAI's runtime matching rules."""
    ranges = {}
    limit = 2**53 - 1
    memory_fields = {
        "minimum_total_device_memory_bytes",
        "maximum_total_device_memory_bytes",
        "minimum_free_device_memory_bytes",
        "maximum_free_device_memory_bytes",
        "minimum_effective_host_memory_bytes",
        "maximum_effective_host_memory_bytes",
        "minimum_available_host_memory_bytes",
    }
    for profile in profiles:
        profile_id = profile.get("id")
        if not isinstance(profile_id, str) or not profile_id:
            raise ValueError("runtime profile id must be a non-empty string")
        if profile_id in ranges:
            raise ValueError(f"duplicate runtime profile id: {profile_id!r}")
        eligibility = profile.get("eligibility", {})
        integrated = eligibility.get("is_integrated", eligibility.get("is_integrated_device"))
        for key, value in eligibility.items():
            if key in ("is_integrated", "is_integrated_device"):
                if not isinstance(value, bool) or value != integrated:
                    raise ValueError(f"runtime profile {profile_id!r} has invalid device type eligibility")
            elif key not in memory_fields:
                raise ValueError(f"runtime profile {profile_id!r} has unknown eligibility field {key!r}")
            elif not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= limit:
                raise ValueError(f"runtime profile {profile_id!r}: {key} must be an exact non-negative integer")
        if "minimum_total_device_memory_bytes" not in eligibility:
            raise ValueError(f"runtime profile {profile_id!r} is missing minimum_total_device_memory_bytes")
        overlay = profile["overlay"]
        if not any(
            (
                *overlay.get("model", {}).values(),
                overlay.get("engine", {}).get("dynamic_batching"),
                overlay.get("search"),
                overlay.get("speculative"),
            )
        ):
            raise ValueError(f"runtime profile {profile_id!r} does not contain any overlay fields")
        total_min, total_max = (
            eligibility["minimum_total_device_memory_bytes"],
            eligibility.get("maximum_total_device_memory_bytes", limit),
        )
        free_min, free_max = (
            eligibility.get("minimum_free_device_memory_bytes", 0),
            eligibility.get("maximum_free_device_memory_bytes", limit),
        )
        host_min = max(
            eligibility.get("minimum_effective_host_memory_bytes", 0),
            eligibility.get("minimum_available_host_memory_bytes", 0),
        )
        host_max = eligibility.get("maximum_effective_host_memory_bytes", limit)
        if max(total_min, free_min) > total_max or free_min > free_max or host_min > host_max:
            raise ValueError(f"runtime profile {profile_id!r} has an empty memory eligibility range")
        ranges[profile_id] = ((total_min, total_max), (free_min, free_max), (host_min, host_max), integrated)

    for (first_id, first), (second_id, second) in combinations(ranges.items(), 2):
        if first[3] is not None and second[3] is not None and first[3] != second[3]:
            continue
        total, free, host = [(max(a[0], b[0]), min(a[1], b[1])) for a, b in zip(first[:3], second[:3], strict=True)]
        if max(total[0], free[0]) <= total[1] and free[0] <= free[1] and host[0] <= host[1]:
            raise ValueError(f"runtime profile eligibility ranges overlap: {first_id!r} and {second_id!r}")


@dataclass
class PackageVariant:
    """Runtime-profile tuning of one package flavour."""

    label: str
    tier_batching: dict[str, dict] = field(default_factory=dict)
    batch4_batching: dict = field(default_factory=dict)
    # Decoder/embedding graphs the batch-4 tier runs, applied only when the source config references them.
    batch4_model: dict[str, str] = field(default_factory=dict)


INT4_VARIANT = PackageVariant(
    label="INT4",
    tier_batching={"32-to-less-than-40-gib": {"num_blocks": 900, "max_scheduled_tokens": 1024}},
    batch4_batching={"num_blocks": 880, "max_batch_size": 4, "max_scheduled_tokens": 1024},
)
EXL3_VARIANT = PackageVariant(
    label="EXL3",
    tier_batching={"30-to-less-than-40-gib": {"num_blocks": 1024, "max_scheduled_tokens": 1024}},
    batch4_batching={"num_blocks": 920, "max_batch_size": 4, "max_scheduled_tokens": 1024, "dflash2_max_snapshots": 0},
    batch4_model={"decoder": "model_int8kv.onnx", "embedding": "embedding.onnx"},
)


def update_runtime_profiles(
    cfg: dict, target: TargetPackage, drafters: dict[int, str], variant: PackageVariant
) -> None:
    """Point every profile at the drafter its decoder pairs with, tune the variant tiers and add the batch-4 tier."""
    base_decoder = target.decoders[0]
    base_drafter = drafters[target.decoder_dtypes[base_decoder]]

    def assign_drafter(model_overlay: dict, profile_id: str) -> None:
        decoder = model_overlay.get("decoder", {}).get("filename", base_decoder)
        drafter = drafters[target.decoder_dtypes[decoder]]
        for key in ("ubtree", "dflash2"):
            if key in model_overlay:
                options = model_overlay[key]
                if not isinstance(options, dict) or options.keys() - {"filename"}:
                    raise ValueError(f"Runtime profile {profile_id!r}: model.{key} supports only 'filename'")
        if (alias := model_overlay.pop("ubtree", None)) is not None:
            model_overlay["dflash2"] = alias
        model_overlay.pop("dspark", None)
        if drafter != base_drafter or "dflash2" in model_overlay:
            model_overlay.setdefault("dflash2", {})["filename"] = drafter

    profiles = cfg.setdefault("runtime_profiles", [])
    for profile in profiles:
        overlay = profile.setdefault("overlay", {})
        model_overlay = overlay.get("model")
        if model_overlay is not None:
            model_overlay.pop("mtp", None)
            assign_drafter(model_overlay, profile["id"])
        batching_overlay = overlay.get("engine", {}).get("dynamic_batching")
        if batching_overlay is not None and "prefix_caching" in batching_overlay:
            batching_overlay["prefix_caching"] = False
        batching = variant.tier_batching.get(profile.get("id"))
        if batching:
            overlay.setdefault("engine", {}).setdefault("dynamic_batching", {}).update(batching)

    overlay = {"engine": {"dynamic_batching": dict(variant.batch4_batching)}, "search": {"chunk_size": 1024}}
    decoder = variant.batch4_model.get("decoder")
    embedding = variant.batch4_model.get("embedding")
    if decoder in target.decoders and (embedding is None or embedding in target.embeddings):
        model_overlay = {"decoder": {"filename": decoder}}
        if embedding is not None:
            model_overlay["embedding"] = {"filename": embedding}
        assign_drafter(model_overlay, BATCH4_PROFILE_ID)
        overlay = {"model": model_overlay, **overlay}
    low, high = BATCH4_TOTAL_MEMORY_BYTES
    insert_memory_tier(
        profiles,
        {
            "id": BATCH4_PROFILE_ID,
            "eligibility": {
                "minimum_total_device_memory_bytes": low,
                "maximum_total_device_memory_bytes": high,
                "is_integrated": False,
            },
            "overlay": overlay,
        },
        cfg,
    )


def prepare_package_config(target: TargetPackage, variant: PackageVariant) -> dict:
    cfg = copy.deepcopy(target.cfg)
    for section in ("mtp", "ubtree", "dspark"):
        cfg["model"].pop(section, None)
    # The new drafter owns this budget; source per-profile overrides must not be clipped away
    # just because they match the old base config.
    cfg.pop("speculative", None)
    cfg["engine"]["dynamic_batching"]["prefix_caching"] = False
    drafters = target.drafter_names()
    cfg["model"]["dflash2"] = {"filename": drafters[target.decoder_dtypes[target.decoders[0]]]}
    update_runtime_profiles(cfg, target, drafters, variant)
    validate_profile_layout(cfg["runtime_profiles"])
    return cfg


def write_staged_package(
    target: TargetPackage,
    dst_pkg: Path,
    ubtree_ckpt: Path,
    target_bf16_dir: Path,
    embed_weight,
    cfg: dict,
) -> None:
    src_pkg = target.src
    optional_metadata = [name for name in OPTIONAL_METADATA_FILES if (src_pkg / name).is_file()]
    for fname in dict.fromkeys((*REQUIRED_METADATA_FILES, *optional_metadata, *target.shared_initializer_files)):
        dst_file = dst_pkg / fname
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        link_or_copy(package_file(src_pkg, fname, fname), dst_file)
    for graph in target.graphs:
        link_onnx_with_external_data(src_pkg, dst_pkg, graph)
        print(f"  Linked {graph} with {len(target.sidecars[graph])} external-data file(s)")

    drafters = target.drafter_names()
    shared_by_drafter: dict[str, list[dict]] = {}
    configs_by_drafter: dict[str, dict] = {}
    for dtype, filename in drafters.items():
        decoder, *other_decoders = [name for name in target.decoders if target.decoder_dtypes[name] == dtype]
        io_dtype, dtype_name = DRAFTER_DTYPES[dtype]
        configs_by_drafter[filename] = build_ubtree_drafter(
            dst_pkg, ubtree_ckpt, target_bf16_dir, embed_weight, io_dtype, dst_pkg / decoder, target.page_size, filename
        )
        shared_by_drafter[filename] = lm_head_shared_initializers(dst_pkg / filename, dst_pkg / decoder, decoder)
        for other in other_decoders:
            lm_head_shared_initializers(dst_pkg / filename, dst_pkg / other, other)
        print(f"  Exported {filename} ({dtype_name.upper()} I/O, {target.page_size}-token KV pages) for {decoder}")

    base_drafter = drafters[target.decoder_dtypes[target.decoders[0]]]
    lm_head_shared = shared_by_drafter[base_drafter]
    for filename, records in shared_by_drafter.items():
        # Profiles only switch graph filenames, so every drafter has to share the same target LM-head bytes.
        if not shared_initializers_match(dst_pkg, lm_head_shared, records):
            raise ValueError(f"{filename} shares a different target LM head than {base_drafter}")
        if filename != base_drafter and share_identical_file(
            dst_pkg / f"{filename}.data", dst_pkg / f"{base_drafter}.data"
        ):
            print(f"  {filename} and {base_drafter} store identical weights; linked {filename}.data")

    decoder_cfg = cfg["model"]["decoder"]
    shared_inits = merge_shared_initializers(copy.deepcopy(decoder_cfg.get("shared_initializers", [])), lm_head_shared)
    decoder_cfg["shared_initializers"] = copy.deepcopy(shared_inits)
    drafter_cfg = configs_by_drafter[base_drafter]
    tree_budget = min(drafter_cfg["tree_budget"], 15)
    drafter_cfg.update(
        main_aux_hidden_states=target.aux_name,
        shared_initializers=shared_inits,
        tree_budget=tree_budget,
        tree_budget_multibatch=min(tree_budget, 7),
        tree_depth_bonus=0.0,
        session_options={
            "ep.cuda.fpa_intb_gemm": "1",
            "session.use_device_allocator_for_initializers": "1",
            "session.paged_attention.skip_input_sanitizer": "1",
            "ep.cuda.matmul_nbits_m_chunk_size": "512",
            "ep.cuda.enable_gemm_auto_tune": "1",
            "provider_options": [{"cuda": {"enable_cuda_graph": "1"}}],
        },
    )
    cfg["model"]["dflash2"] = drafter_cfg
    cfg["speculative"] = {"max_draft_tokens": tree_budget}
    (dst_pkg / "genai_config.json").write_text(json.dumps(cfg, indent=4), encoding="utf-8")


def build_packages(
    packages: list[tuple[TargetPackage, Path, PackageVariant]],
    ubtree_ckpt: Path,
    target_bf16_dir: Path,
    embed_weight,
) -> None:
    # Plan every requested variant before writing any files. Never build in a live package directory.
    configs = [prepare_package_config(target, variant) for target, _, variant in packages]
    for _, dst_pkg, _ in packages:
        if dst_pkg.exists() and not dst_pkg.is_dir():
            raise ValueError(f"Output package {dst_pkg} must be a directory")
    staged: list[tuple[Path, Path]] = []
    try:
        for (target, dst_pkg, variant), cfg in zip(packages, configs, strict=True):
            print(f"\n=== Building {variant.label} package {dst_pkg} ===", flush=True)
            stage = make_staging_dir(dst_pkg)
            staged.append((stage, dst_pkg))
            write_staged_package(target, stage, ubtree_ckpt, target_bf16_dir, embed_weight, cfg)
        for stage, dst_pkg in staged:
            publish_staged_dir(stage, dst_pkg)
            print(f"=== Completed {dst_pkg} ===", flush=True)
    finally:
        for stage, _ in staged:
            if stage.exists():
                shutil.rmtree(stage, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ubtree-ckpt", type=Path, required=True, help="Path to HF Qwen3.8-27B-UBTree checkpoint")
    ap.add_argument("--target-bf16-dir", type=Path, required=True, help="Path to HF BF16 target checkpoint directory")
    ap.add_argument("--src-int4-pkg", type=Path, required=True, help="Source INT4 tree-verification package directory")
    ap.add_argument("--dst-int4-pkg", type=Path, required=True, help="Output INT4 UBTree ONNX package directory")
    ap.add_argument(
        "--src-exl3-pkg", type=Path, default=None, help="Optional source EXL3 tree-verification package directory"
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
    build_exl3 = bool(args.src_exl3_pkg and args.dst_exl3_pkg)
    if build_exl3:
        reject_output_overlap(args.dst_exl3_pkg, {**inputs, "--dst-int4-pkg": args.dst_int4_pkg})

    t0 = time.perf_counter()
    int4_target = inspect_target_package(args.src_int4_pkg)
    exl3_target = inspect_target_package(args.src_exl3_pkg) if build_exl3 else None
    emb_path = args.embedding_safetensors or (
        args.src_exl3_pkg / "embedding.safetensors" if args.src_exl3_pkg else None
    )
    embed_weight = None
    if emb_path and emb_path.is_file():
        emb_dict = st.load_file(str(emb_path))
        embed_weight = emb_dict["model.language_model.embed_tokens.weight"]
    packages = [(int4_target, args.dst_int4_pkg, INT4_VARIANT)]
    if exl3_target is not None:
        packages.append((exl3_target, args.dst_exl3_pkg, EXL3_VARIANT))
    build_packages(packages, args.ubtree_ckpt, args.target_bf16_dir, embed_weight)
    print(f"\nALL PACKAGES BUILT IN {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
