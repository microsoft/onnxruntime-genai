# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Session helpers shared by `calibrate_qwen4_kv.py` and `calibrate_qwen4_dense.py`."""

from __future__ import annotations

import ctypes
import json

import numpy as np
import torch


def custom_ops_paths(pkg, options, name, fallback=None):
    if not options.get("custom_ops_library") and not options.get("custom_ops_libraries"):
        options = fallback or {}
    libraries = ([options["custom_ops_library"]] if options.get("custom_ops_library") else []) + options.get(
        "custom_ops_libraries", []
    )
    paths = list(dict.fromkeys((pkg / lib).resolve() for lib in libraries))
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"{name} custom-op library not found: {path}")
    return paths


def create_embedding_session(ort, pkg):
    pkg = pkg.resolve()
    graph = json.loads((pkg / "genai_config.json").read_text())["model"].get("embedding", {})
    if not graph.get("filename"):
        raise ValueError("inputs_embeds calibration requires model.embedding.filename")
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.enable_cpu_mem_arena = False
    for library in custom_ops_paths(pkg, graph.get("session_options", {}), "embedding"):
        so.register_custom_ops_library(str(library))
    session = ort.InferenceSession(str(pkg / graph["filename"]), sess_options=so, providers=["CPUExecutionProvider"])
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
