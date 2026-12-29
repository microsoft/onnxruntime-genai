# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# ruff: noqa: PLC0415
"""Run an exported NemoChonk decoder for one request directly with ONNX Runtime and the CUDA plugin EP.

The state tensors are torch allocations bound to both the past input and the present output (aliased, as the Engine
binds them), so successive calls continue the same request. Used for parity and KLD checks against pytorch_ref.
Select the GPU with CUDA_VISIBLE_DEVICES; the first CUDA EP device is used.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from onnx import TensorProto

DEFAULT_PLUGIN = os.environ.get("NEMOCHONK_EP_LIB", "libonnxruntime_providers_cuda.so")

_ONNX_FROM_TORCH = {
    torch.bfloat16: TensorProto.BFLOAT16,
    torch.float32: TensorProto.FLOAT,
    torch.float16: TensorProto.FLOAT16,
    torch.int32: TensorProto.INT32,
    torch.int64: TensorProto.INT64,
    torch.int8: TensorProto.INT8,
}
_TORCH_FROM_ONNX = {v: k for k, v in _ONNX_FROM_TORCH.items()}


class OrtNemoChonk:
    def __init__(
        self,
        model_dir,
        plugin=DEFAULT_PLUGIN,
        max_tokens=8192,
        block_size=256,
        session_config=None,
        enable_profiling=False,
        filename=None,
    ):
        import onnxruntime as ort

        self.ort = ort
        model_dir = Path(model_dir)
        cfg = json.loads((model_dir / "genai_config.json").read_text())
        dec = cfg["model"]["decoder"]
        groups = {g["kind"]: g["layer_ids"] for g in dec["state_groups"]}
        self.attn_layers = groups.get("paged_kv", [])
        self.gdp_layers = groups.get("fixed_recurrent", [])
        try:
            ort.register_execution_provider_library("CUDAExecutionProvider", plugin)
        except Exception as exc:
            if "already" not in str(exc).lower():
                raise
        so = ort.SessionOptions()
        options = {k: v for k, v in dec.get("session_options", {}).items() if k not in ("provider_options", "log_id")}
        options.update(session_config or {})
        for key, value in options.items():
            so.add_session_config_entry(key, str(value))
        if enable_profiling:
            so.enable_profiling = True
        devices = [d for d in ort.get_ep_devices() if d.ep_name == "CUDAExecutionProvider"]
        if not devices:
            raise RuntimeError("CUDAExecutionProvider plugin device not found")
        provider_options = {}
        for entry in dec.get("session_options", {}).get("provider_options", []):
            provider_options.update(entry.get("cuda", {}))
        # GenAI captures graphs per bucketed shape; this runner feeds changing shapes and bindings to one session.
        provider_options["enable_cuda_graph"] = "0"
        so.add_provider_for_devices([devices[0]], provider_options)
        self.sess = ort.InferenceSession(str(model_dir / (filename or dec["filename"])), sess_options=so)
        self.inputs = {i.name: i for i in self.sess.get_inputs()}
        self.outputs = {o.name: o for o in self.sess.get_outputs()}
        self.device = torch.device("cuda", 0)
        self.block_size = block_size
        self.num_blocks = math.ceil(max_tokens / block_size)
        self.max_tokens = max_tokens
        self.state = {}
        for name, info in self.inputs.items():
            shape = info.shape
            if name.startswith("past_key_values."):
                shape = [self.num_blocks, block_size, shape[2], shape[3]]
            elif name.startswith(("past_conv.", "past_recurrent.", "past.")):
                shape = [1, *shape[1:]]
            else:
                continue
            dtype = _TORCH_FROM_ONNX[
                {
                    "tensor(bfloat16)": TensorProto.BFLOAT16,
                    "tensor(float)": TensorProto.FLOAT,
                    "tensor(int32)": TensorProto.INT32,
                    "tensor(int8)": TensorProto.INT8,
                    "tensor(float16)": TensorProto.FLOAT16,
                }[info.type]
            ]
            self.state[name] = torch.zeros(shape, dtype=dtype, device=self.device)
        self.past = 0

    @staticmethod
    def present_name(past: str) -> str:
        if past.startswith("past_key_values."):
            _, layer, kind = past.split(".")
            return f"present.{layer}.{kind}"
        if past.startswith("past_conv."):
            return past.replace("past_conv.", "present_conv.")
        if past.startswith("past_recurrent."):
            return past.replace("past_recurrent.", "present_recurrent.")
        return past.replace("past.", "present.", 1)

    def reset(self):
        for t in self.state.values():
            t.zero_()
        self.past = 0

    def _bind(self, io, name, t: torch.Tensor, output=False):
        fn = io.bind_output if output else io.bind_input
        fn(name, "cuda", 0, _ONNX_FROM_TORCH[t.dtype], list(t.shape), t.data_ptr())

    @torch.no_grad()
    def forward(self, ids, logits_rows=None, extra=None, fetch=None) -> torch.Tensor:
        """Process `ids` (continuing the request). Returns FP32 logits for `logits_rows` (default: all rows).

        `extra` binds additional device inputs (e.g. the MTP head's hidden_states); `fetch` binds caller-allocated
        device tensors to additional outputs (e.g. the target's hidden_states).
        """
        n = len(ids)
        if self.past + n > self.max_tokens:
            raise ValueError("request exceeds the allocated KV blocks")
        rows = list(range(n)) if logits_rows is None else list(logits_rows)
        io = self.sess.io_binding()
        ids_t = torch.tensor(ids, dtype=torch.int64, device=self.device)
        cu = torch.tensor([0, n], dtype=torch.int32, device=self.device)
        past = torch.tensor([self.past], dtype=torch.int32, device=self.device)
        table = torch.arange(self.num_blocks, dtype=torch.int32, device=self.device).reshape(1, -1)
        rows_t = torch.tensor(rows, dtype=torch.int32, device=self.device)
        logits_dtype = {
            "tensor(float)": torch.float32,
            "tensor(float16)": torch.float16,
            "tensor(bfloat16)": torch.bfloat16,
        }[self.outputs["logits"].type]
        logits = torch.empty(len(rows), self.outputs["logits"].shape[1], dtype=logits_dtype, device=self.device)
        self._bind(io, "input_ids", ids_t)
        self._bind(io, "cumulative_sequence_lengths", cu)
        self._bind(io, "past_sequence_lengths", past)
        self._bind(io, "block_table", table)
        self._bind(io, "logits_indices", rows_t)
        total = self.past + n
        io.bind_cpu_input("attention_metadata", np.array([n, 0, total, 0, total], dtype=np.int32))
        # MTP-capable packages also take the speculative state_update capture controls; plain forwards capture nothing.
        if "state_update_capture_count" in self.inputs:
            capture_count = torch.zeros(1, dtype=torch.int32, device=self.device)
            self._bind(io, "state_update_capture_count", capture_count)
        if "state_update_active" in self.inputs:
            io.bind_cpu_input("state_update_active", np.zeros(1, dtype=np.int32))
        for name, t in self.state.items():
            self._bind(io, name, t)
            self._bind(io, self.present_name(name), t, output=True)
        self._bind(io, "logits", logits, output=True)
        keep = {name: t.contiguous() for name, t in (extra or {}).items()}  # alive until the run completes
        for name, t in keep.items():
            self._bind(io, name, t)
        for name, t in (fetch or {}).items():
            self._bind(io, name, t, output=True)
        torch.cuda.synchronize()
        self.sess.run_with_iobinding(io)
        torch.cuda.synchronize()
        self.past = total
        return logits.float()

    def prefill(self, ids, chunk=4096, logits_from=0) -> torch.Tensor:
        """Feed `ids` in chunks; returns logits for rows >= logits_from (absolute positions within `ids`)."""
        out = []
        for s in range(0, len(ids), chunk):
            piece = ids[s : s + chunk]
            rows = [i for i in range(len(piece)) if s + i >= logits_from]
            if rows:
                out.append(self.forward(piece, rows))
            else:
                self.forward(piece, [len(piece) - 1])
        return torch.cat(out) if out else torch.empty(0)
