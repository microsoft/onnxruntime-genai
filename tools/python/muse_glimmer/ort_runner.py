# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Run an exported Muse Glimmer decoder for one request directly with ONNX Runtime and the CUDA plugin EP.

Mirrors the GenAI Engine bindings: the CPU embedding model produces inputs_embeds, global layers own one KV block per
paged block of positions (128 in these packages), sliding-window layers share a ring of blocks addressed through
block_table_windowed, and the caches are bound to both the past input and the present output so successive calls
continue the request. Select the GPU with CUDA_VISIBLE_DEVICES and the CUDA plugin EP library with GLIMMER_EP_LIB
(default: the plugin of the installed onnxruntime package; a package that bundles one loads it on import, so
GLIMMER_EP_LIB must then name that library).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from genai_tools import merged, plugin_library, prompt_settings, resolve_overlay
from onnx import TensorProto

_ONNX_FROM_TORCH = {
    torch.bfloat16: TensorProto.BFLOAT16,
    torch.float32: TensorProto.FLOAT,
    torch.float16: TensorProto.FLOAT16,
    torch.int32: TensorProto.INT32,
    torch.int64: TensorProto.INT64,
    torch.int8: TensorProto.INT8,
    torch.uint8: TensorProto.UINT8,
}
_TORCH_FROM_TYPE = {
    "tensor(bfloat16)": torch.bfloat16,
    "tensor(float)": torch.float32,
    "tensor(float16)": torch.float16,
    "tensor(int8)": torch.int8,
    "tensor(uint8)": torch.uint8,
    "tensor(int32)": torch.int32,
}


def register_cuda_plugin(library: str) -> None:
    """Registers `library` as the CUDAExecutionProvider plugin. An onnxruntime package with a bundled CUDA plugin
    registers (and loads) it on import, and the loader keeps that library even after re-registration, so a different
    library cannot take effect in this process: fail instead of silently running the bundled plugin."""
    bundled = Path(ort.__file__).parent / "capi" / "libonnxruntime_providers_cuda.so"
    if bundled.is_file() and Path(library).resolve() != bundled.resolve():
        raise RuntimeError(
            f"onnxruntime registered its bundled CUDA plugin {bundled} on import, so {library} (GLIMMER_EP_LIB) cannot "
            "be used in this process; copy it over the bundled library instead"
        )
    try:
        ort.register_execution_provider_library("CUDAExecutionProvider", library)
    except Exception as exc:
        if "already" not in str(exc).lower():
            raise


class OrtGlimmer:
    def __init__(
        self,
        model_dir,
        plugin=None,
        max_tokens=16384,
        block_size=None,
        chunk=4096,
        session_config=None,
        enable_profiling=False,
        provider_options=None,
        profile=None,
        fp8_prefill=None,
    ):
        """profile, fp8_prefill: as genai_tools.resolve_overlay, for the session options. This runner has no other
        runtime-profile selection, so without them a package runs with its base config. `session_config` entries come
        last."""
        self.ort = ort
        model_dir = Path(model_dir)
        cfg = json.loads((model_dir / "genai_config.json").read_text())
        overlay, profile = resolve_overlay(cfg, profile, fp8_prefill)
        cfg = merged(cfg, overlay)
        dec = cfg["model"]["decoder"]
        block_size = block_size or cfg.get("engine", {}).get("dynamic_batching", {}).get("block_size", 256)
        self.window = dec.get("sliding_window", {}).get("window_size", 0)
        self.windowed = set(dec.get("sliding_window", {}).get("layers", []))
        register_cuda_plugin(plugin or plugin_library())
        so = ort.SessionOptions()
        options = {k: v for k, v in dec.get("session_options", {}).items() if k not in ("provider_options", "log_id")}
        options.update(session_config or {})
        self.settings = prompt_settings(profile, options, chunk)
        for key, value in options.items():
            so.add_session_config_entry(key, str(value))
        if enable_profiling:
            so.enable_profiling = True
        devices = [d for d in ort.get_ep_devices() if d.ep_name == "CUDAExecutionProvider"]
        if not devices:
            raise RuntimeError("CUDAExecutionProvider plugin device not found")
        popts = {}
        for entry in dec.get("session_options", {}).get("provider_options", []):
            popts.update(entry.get("cuda", {}))
        popts["enable_cuda_graph"] = "0"  # this runner feeds changing shapes to one session
        popts.update(provider_options or {})
        so.add_provider_for_devices([devices[0]], popts)
        self.sess = ort.InferenceSession(str(model_dir / dec["filename"]), sess_options=so)
        emb_so = ort.SessionOptions()
        emb_so.intra_op_num_threads = 8
        self.emb = ort.InferenceSession(
            str(model_dir / cfg["model"]["embedding"]["filename"]),
            sess_options=emb_so,
            providers=["CPUExecutionProvider"],
        )
        self.inputs = {i.name: i for i in self.sess.get_inputs()}
        self.outputs = {o.name: o for o in self.sess.get_outputs()}
        self.device = torch.device("cuda", 0)
        self.block_size = block_size
        self.num_blocks = math.ceil(max_tokens / block_size)
        self.ring_blocks = math.ceil((chunk + self.window - 1) / block_size) if self.window else self.num_blocks
        self.chunk = chunk
        self.max_tokens = max_tokens
        self.state = {}
        for name, info in self.inputs.items():
            if not name.startswith("past_key_values."):
                continue
            layer = int(name.split(".")[1])
            blocks = self.ring_blocks if layer in self.windowed else self.num_blocks
            shape = [blocks, block_size, info.shape[2], info.shape[3]]
            self.state[name] = torch.zeros(shape, dtype=_TORCH_FROM_TYPE[info.type], device=self.device)
        self.table = torch.arange(self.num_blocks, dtype=torch.int32, device=self.device).reshape(1, -1)
        self.table_windowed = (
            torch.arange(self.num_blocks, dtype=torch.int32, device=self.device) % self.ring_blocks
        ).reshape(1, -1)
        self.past = 0

    def reset(self):
        for t in self.state.values():
            t.zero_()
        self.past = 0

    def _bind(self, io, name, t: torch.Tensor, output=False):
        fn = io.bind_output if output else io.bind_input
        fn(name, "cuda", 0, _ONNX_FROM_TORCH[t.dtype], list(t.shape), t.data_ptr())

    def embed(self, ids) -> torch.Tensor:
        ids_t = torch.tensor(ids, dtype=torch.int64)
        out = torch.empty(len(ids), self.inputs["inputs_embeds"].shape[1], dtype=torch.bfloat16)
        io = self.emb.io_binding()
        io.bind_input("input_ids", "cpu", 0, TensorProto.INT64, list(ids_t.shape), ids_t.data_ptr())
        io.bind_output("inputs_embeds", "cpu", 0, TensorProto.BFLOAT16, list(out.shape), out.data_ptr())
        self.emb.run_with_iobinding(io)
        return out.to(self.device)

    @torch.no_grad()
    def forward(self, ids, logits_rows=None) -> torch.Tensor:
        """Process `ids` (continuing the request). Returns FP32 logits for `logits_rows` (default: all rows)."""
        n = len(ids)
        if self.past + n > self.max_tokens:
            raise ValueError("request exceeds the allocated KV blocks")
        if self.window and n > self.chunk:
            raise ValueError("a step may not exceed the chunk the window ring was sized for")
        rows = list(range(n)) if logits_rows is None else list(logits_rows)
        io = self.sess.io_binding()
        emb = self.embed(ids)
        cu = torch.tensor([0, n], dtype=torch.int32, device=self.device)
        past = torch.tensor([self.past], dtype=torch.int32, device=self.device)
        rows_t = torch.tensor(rows, dtype=torch.int32, device=self.device)
        logits = torch.empty(
            len(rows),
            self.outputs["logits"].shape[1],
            dtype=_TORCH_FROM_TYPE[self.outputs["logits"].type],
            device=self.device,
        )
        self._bind(io, "inputs_embeds", emb)
        self._bind(io, "cumulative_sequence_lengths", cu)
        self._bind(io, "past_sequence_lengths", past)
        self._bind(io, "block_table", self.table)
        if "block_table_windowed" in self.inputs:
            self._bind(io, "block_table_windowed", self.table_windowed)
        if "tree_parent_ids" in self.inputs:
            # A package for draft trees: -2 marks rows that follow each other, as the Engine passes them.
            linear = torch.full((n,), -2, dtype=torch.int32, device=self.device)
            self._bind(io, "tree_parent_ids", linear)
        self._bind(io, "logits_indices", rows_t)
        if "tree_parent_ids" in self.inputs:
            linear = torch.full((n,), -2, dtype=torch.int32, device=self.device)
            self._bind(io, "tree_parent_ids", linear)
        total = self.past + n
        io.bind_cpu_input("attention_metadata", np.array([n, total, total], dtype=np.int32))
        for name, t in self.state.items():
            _, layer, kind = name.split(".")
            self._bind(io, name, t)
            self._bind(io, f"present.{layer}.{kind}", t, output=True)
        self._bind(io, "logits", logits, output=True)
        torch.cuda.synchronize()
        self.sess.run_with_iobinding(io)
        torch.cuda.synchronize()
        self.past = total
        return logits.float()

    def prefill(self, ids, chunk=None, logits_from=0) -> torch.Tensor:
        """Feed `ids` in chunks; returns logits for rows >= logits_from (absolute positions within `ids`)."""
        chunk = chunk or self.chunk
        out = []
        for s in range(0, len(ids), chunk):
            piece = ids[s : s + chunk]
            rows = [i for i in range(len(piece)) if s + i >= logits_from]
            if rows:
                out.append(self.forward(piece, rows))
            else:
                self.forward(piece, [len(piece) - 1])
        return torch.cat(out) if out else torch.empty(0)

    def greedy(self, prompt, max_new: int, eos=(200001, 200008)) -> list[int]:
        out = []
        logits = self.prefill(prompt, logits_from=len(prompt) - 1)
        for _ in range(max_new):
            t = int(logits[-1].argmax())
            out.append(t)
            if t in eos:
                break
            logits = self.forward([t])
        return out
