# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Create independently configured, weight-hardlinked Inkling KV evaluation packages."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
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
# Package suffixes that predate a preset rename keep their directory name.
PRESET_FOR_VARIANT = {"fp8_row": "fp8_token_head"}


def build_packages(source: Path, output_root: Path, variants=VARIANTS) -> dict[str, str]:
    source = source.resolve(strict=True)
    original = json.loads((source / "genai_config.json").read_text(encoding="utf-8"))
    profile = next(p for p in original["runtime_profiles"] if p["id"] == "gpu-24g-256k-int8kv-offload")
    offload_options = profile["overlay"]["model"]["decoder"]["session_options"]
    graph_hashes = {
        name: hashlib.sha256((source / name).read_bytes()).hexdigest() for name in ("model.onnx", "model_int8kv.onnx")
    }
    packages = {}
    for variant in variants:
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant}; expected one of {VARIANTS}")
        destination = output_root / f"{source.name}-KV-{variant}"
        destination.mkdir(parents=True, exist_ok=False)
        for item in source.iterdir():
            if not item.is_file():
                raise ValueError(f"Unexpected subdirectory in model package: {item}")
            if item.name not in ("genai_config.json", "package_manifest.json"):
                os.link(item, destination / item.name)
        config = copy.deepcopy(original)
        config["runtime_profiles"] = []
        decoder = config["model"]["decoder"]
        decoder["filename"] = "model_int8kv.onnx" if variant == "int8" else "model.onnx"
        decoder["session_options"].update(offload_options)
        if variant not in ("fp16", "int8"):
            decoder["kv_cache"] = {"format": {"preset": PRESET_FOR_VARIANT.get(variant, variant)}}
        (destination / "genai_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        manifest = {
            "source_package": str(source),
            "variant": variant,
            "graph_sha256": graph_hashes,
            "target_format_selection": "exported graph" if variant in ("fp16", "int8") else "runtime transformer",
            "draft_format": "unchanged native DFlash2 cache",
            "weight_storage": "hardlinks; treat shared model files as immutable",
            "runtime_profiles": "disabled to prevent automatic INT8 override",
            "offload_policy": "identical to source gpu-24g-256k-int8kv-offload profile",
        }
        (destination / "package_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        packages[variant] = str(destination)
    return packages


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
