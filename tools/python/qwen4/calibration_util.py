# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Session helpers shared by `calibrate_qwen4_kv.py` and `calibrate_qwen4_dense.py`."""

from __future__ import annotations

import ctypes
import json
import os
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch


def _resolve_windows_library(candidate: Path) -> Path:
    if os.name == "nt" and not candidate.exists() and candidate.suffix.lower() != ".dll":
        with_dll = candidate.with_name(candidate.name + ".dll")
        if with_dll.exists():
            return with_dll
    return candidate


def _is_within_dir(path: Path, directory: Path) -> bool:
    try:
        path.relative_to(directory)
    except ValueError:
        return False
    return True


def custom_ops_paths(
    pkg,
    options,
    name,
    fallback=None,
    *,
    allow_custom_ops: bool = True,
    ep_dirs: Iterable[Path] = (),
    trusted_dirs: Iterable[Path] = (),
    include_cwd: bool = True,
):
    """Validates and resolves custom-op library paths with the GenAI runtime allow-list checks.

    Rejects path traversal (`..`), unresolved bare names, and files (or symlink targets) outside the allowed directories.
    When `allow_custom_ops` is False, package metadata alone cannot load libraries unless an explicit `trusted_dirs` entry
    grants permission for the directory containing the library.
    """
    if not options.get("custom_ops_library") and not options.get("custom_ops_libraries"):
        options = fallback or {}
    libraries = ([options["custom_ops_library"]] if options.get("custom_ops_library") else []) + options.get(
        "custom_ops_libraries", []
    )
    if not libraries:
        return []
    pkg_dir = Path(pkg).resolve()
    explicit_dirs = [Path(d).expanduser().resolve() for d in trusted_dirs]
    if not allow_custom_ops and not explicit_dirs:
        raise PermissionError(
            f"{name} session configures custom-op libraries ({', '.join(str(lib) for lib in libraries)}), "
            "which are not loaded from package metadata alone; pass --trust-custom-ops or --allow-custom-ops-dir"
        )
    allowed_dirs: list[Path] = []
    if allow_custom_ops:
        candidates = [pkg_dir, *(Path(d).expanduser().resolve() for d in ep_dirs)]
        if include_cwd:
            candidates.append(Path.cwd().resolve())
        for directory in candidates:
            if directory not in allowed_dirs:
                allowed_dirs.append(directory)
    for directory in explicit_dirs:
        if directory not in allowed_dirs:
            allowed_dirs.append(directory)

    validated: list[Path] = []
    for configured in libraries:
        if not isinstance(configured, str) or not configured:
            raise ValueError(f"{name} custom-op library must be a non-empty path: {configured!r}")
        if ".." in configured:
            raise ValueError(f"{name} custom-op library must not contain path traversal (..): {configured}")
        lib_path = Path(configured)
        resolved: Path | None = None
        if not lib_path.is_absolute():
            for directory in allowed_dirs:
                candidate = _resolve_windows_library(directory / lib_path)
                if candidate.exists():
                    resolved = candidate.resolve()
                    break
        else:
            candidate = _resolve_windows_library(lib_path)
            if candidate.exists():
                resolved = candidate.resolve()
        if resolved is None or not resolved.is_file():
            raise FileNotFoundError(f"{name} custom-op library was not found in any allowed directory: {configured}")
        if not any(_is_within_dir(resolved, directory) for directory in allowed_dirs):
            raise ValueError(f"{name} custom-op library path is not within an allowed directory: {resolved}")
        if resolved not in validated:
            validated.append(resolved)
    return validated


def create_embedding_session(
    ort,
    pkg,
    *,
    allow_custom_ops: bool = True,
    ep_dirs: Iterable[Path] = (),
    trusted_dirs: Iterable[Path] = (),
):
    import onnx  # noqa: PLC0415
    from package_io import package_relative_name, resolve_inside_root, validate_model_external_data  # noqa: PLC0415

    pkg = Path(pkg).resolve()
    graph = json.loads((pkg / "genai_config.json").read_text())["model"].get("embedding", {})
    if not graph.get("filename"):
        raise ValueError("inputs_embeds calibration requires model.embedding.filename")
    emb_rel = package_relative_name(graph["filename"], "model.embedding.filename")
    emb_path = resolve_inside_root(pkg, emb_rel, "model.embedding.filename")
    if not emb_path.is_file():
        raise FileNotFoundError(f"Missing embedding graph in {pkg}: {emb_rel}")
    emb_model = onnx.load(str(emb_path), load_external_data=False)
    validate_model_external_data(pkg, emb_model, emb_rel)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.enable_cpu_mem_arena = False
    for library in custom_ops_paths(
        pkg,
        graph.get("session_options", {}),
        "embedding",
        allow_custom_ops=allow_custom_ops,
        ep_dirs=ep_dirs,
        trusted_dirs=trusted_dirs,
    ):
        so.register_custom_ops_library(str(library))
    session = ort.InferenceSession(str(emb_path), sess_options=so, providers=["CPUExecutionProvider"])
    return (
        session,
        graph.get("inputs", {}).get("input_ids", "input_ids"),
        graph.get("outputs", {}).get("embeddings", "inputs_embeds"),
    )


def run_embeddings(ort, session, input_name, output_name, tokens: np.ndarray, device) -> torch.Tensor:
    meta = next((meta for meta in session.get_inputs() if meta.name == input_name), None)
    if meta is None or len(meta.shape) not in (1, 2):
        raise ValueError(f"embedding input {input_name!r} must exist and have rank 1 or 2")
    ids = tokens.reshape(-1) if len(meta.shape) == 1 else tokens
    binding = session.io_binding()
    binding.bind_cpu_input(input_name, np.ascontiguousarray(ids, dtype=np.int64))
    binding.bind_output(output_name, "cpu")
    session.run_with_iobinding(binding)
    output = binding.get_outputs()[0]
    if output.data_type() == "tensor(bfloat16)":
        # CPU/DirectML wheels need not expose DLPack, and OrtValue.numpy() does not support BF16.
        # Copy the raw CPU storage so the tensor also survives the binding's lifetime.
        raw = bytearray(ctypes.string_at(output.data_ptr(), int(np.prod(output.shape())) * 2))
        embeddings = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(output.shape())
    else:
        embeddings = torch.from_numpy(output.numpy().copy())
    return embeddings.reshape(1, tokens.shape[1], -1).to(device=device).contiguous()
