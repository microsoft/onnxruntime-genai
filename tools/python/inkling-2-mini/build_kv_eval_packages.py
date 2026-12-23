# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Create independently configured, weight-hardlinked Inkling KV evaluation packages.

A runtime KV cache format is part of the model, so each package gets a graph variant of model.onnx that stores the
format (written by onnxruntime.tools.kv_cache_format_variant) and declares it in decoder.kv_cache.format.

Requirements for the variants other than fp16 and int8:
- Builder: an ONNX Runtime Python package built from microsoft/onnxruntime main at or after commit 048b64ed7f13
  (2026-12-21). It has the tool, the tool's `model_path` argument, and the KV format grammar GenAI vendors in
  src/engine/kv_cache_format.h. The ONNX Runtime 1.32 wheels do not include the tool. A CPU-only build is enough.
- Runtime: the CUDA plugin execution provider built from the same revision or later, with onnxruntime_USE_FP8_KV_CACHE
  and onnxruntime_USE_INT4_KV_CACHE enabled (the default). A build without a format's kernels rejects the variant when
  it creates the session.
- Checked with microsoft/onnxruntime 23e8ecebe7e2: the tool writes every default variant of a PagedAttention graph with
  bfloat16 activations, and a k8v4 variant runs on the CUDA plugin execution provider.

All graphs are made before any package directory is created, so a failed run leaves nothing behind.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import os
import shutil
from collections.abc import Callable
from pathlib import Path

VARIANTS = (
    "fp16",
    "int8",
    "bf16",
    "bf16k_fp16v",
    "int8_g64",
    "int8_token_head",
    "fp8_row",
    "nvfp4_g16",
    "k8v4",
)
# Package suffixes that predate a preset rename keep their directory name. Parked presets map to the equivalent pair
# spec or shorthand word.
PRESET_FOR_VARIANT = {"fp8_row": "fp8_token_head", "bf16k_fp16v": "k=bf16|v=fp16", "int8_token_head": "int8"}
# Variants the source package already ships as a graph of its own.
EXPORTED_GRAPHS = {"fp16": "model.onnx", "int8": "model_int8kv.onnx"}


def load_variant_tool() -> Callable[..., bytes | None]:
    """Returns make_kv_cache_format_variant, or fails when the installed ONNX Runtime cannot write variants."""
    requirement = (
        "KV cache format variants need an ONNX Runtime Python package built from microsoft/onnxruntime main at or "
        "after commit 048b64ed7f13. Install one, or pass --variants fp16 int8 to use only the exported graphs."
    )
    # Imported here: native-format packages and --help work with ONNX Runtime builds without the tool.
    try:
        from onnxruntime.tools.kv_cache_format_variant import make_kv_cache_format_variant  # noqa: PLC0415
    except ImportError as error:
        raise RuntimeError(
            f"onnxruntime.tools.kv_cache_format_variant is not available ({error}). {requirement}"
        ) from error
    if "model_path" not in inspect.signature(make_kv_cache_format_variant).parameters:
        raise RuntimeError(f"The installed kv_cache_format_variant tool does not accept model_path. {requirement}")
    return make_kv_cache_format_variant


def make_variant_graphs(source: Path, variants) -> dict[str, bytes | None]:
    """The graph of each variant that is not an exported graph; None when its format leaves model.onnx unchanged."""
    formats = {v: PRESET_FOR_VARIANT.get(v, v) for v in variants if v not in EXPORTED_GRAPHS}
    if not formats:
        return {}
    make_variant = load_variant_tool()
    source_graph = source / "model.onnx"
    model = source_graph.read_bytes()
    return {v: make_variant(model, kv_format=f, model_path=str(source_graph)) for v, f in formats.items()}


def build_packages(source: Path, output_root: Path, variants=VARIANTS) -> dict[str, str]:
    source = source.resolve(strict=True)
    original = json.loads((source / "genai_config.json").read_text(encoding="utf-8"))
    profile = next(p for p in original["runtime_profiles"] if p["id"] == "gpu-24g-256k-int8kv-offload")
    offload_options = profile["overlay"]["model"]["decoder"]["session_options"]
    graph_hashes = {
        name: hashlib.sha256((source / name).read_bytes()).hexdigest() for name in ("model.onnx", "model_int8kv.onnx")
    }
    for variant in variants:
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant}; expected one of {VARIANTS}")
    for item in source.iterdir():
        if not item.is_file():
            raise ValueError(f"Unexpected subdirectory in model package: {item}")
    destinations = {variant: output_root / f"{source.name}-KV-{variant}" for variant in variants}
    for destination in destinations.values():
        if destination.exists():
            raise FileExistsError(f"Package directory already exists: {destination}")
    graphs = make_variant_graphs(source, variants)

    packages = {}
    created = []
    try:
        for variant, destination in destinations.items():
            destination.mkdir(parents=True, exist_ok=False)
            created.append(destination)
            write_package(source, destination, variant, graphs.get(variant), original, offload_options, graph_hashes)
            packages[variant] = str(destination)
    except BaseException:
        for destination in created:
            shutil.rmtree(destination)
        raise
    return packages


def write_package(
    source: Path,
    destination: Path,
    variant: str,
    graph: bytes | None,
    original: dict,
    offload_options: dict,
    graph_hashes: dict[str, str],
) -> None:
    for item in source.iterdir():
        if item.name not in ("genai_config.json", "package_manifest.json"):
            os.link(item, destination / item.name)
    config = copy.deepcopy(original)
    config["runtime_profiles"] = []
    decoder = config["model"]["decoder"]
    decoder["session_options"].update(offload_options)
    if variant in EXPORTED_GRAPHS:
        decoder["filename"] = EXPORTED_GRAPHS[variant]
        selection = "exported graph"
    else:
        decoder["filename"] = "model.onnx"
        selection = "source graph (the format leaves it unchanged)"
        if graph is not None:
            # The variant references model.onnx's external data files, which are linked next to it.
            decoder["filename"] = f"model_{variant}.onnx"
            selection = "graph variant"
            target = destination / decoder["filename"]
            # A file of that name is a hard link to the source package's; replace the link, not the shared file.
            target.unlink(missing_ok=True)
            target.write_bytes(graph)
        decoder["kv_cache"] = {"format": {"preset": PRESET_FOR_VARIANT.get(variant, variant)}}
    (destination / "genai_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    target_sha256 = hashlib.sha256((destination / decoder["filename"]).read_bytes()).hexdigest()
    manifest = {
        "source_package": str(source),
        "variant": variant,
        "graph_sha256": graph_hashes,
        "target_format_selection": selection,
        "target_graph": decoder["filename"],
        "target_graph_sha256": target_sha256,
        "source_graph_unchanged": variant not in EXPORTED_GRAPHS and graph is None,
        "draft_format": "unchanged native DFlash2 cache",
        "weight_storage": "hardlinks; treat shared model files as immutable",
        "runtime_profiles": "disabled to prevent automatic INT8 override",
        "offload_policy": "identical to source gpu-24g-256k-int8kv-offload profile",
    }
    (destination / "package_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    args = parser.parse_args()
    packages = build_packages(args.source, args.output_root, args.variants)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(packages, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(packages, indent=2))


if __name__ == "__main__":
    main()
