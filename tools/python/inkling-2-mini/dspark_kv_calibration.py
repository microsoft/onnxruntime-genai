#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""
Calibrate and apply per-channel INT8 KV cache quantization (`k_quant_type="PER_CHANNEL"`,
`v_quant_type="PER_CHANNEL"`) to `dspark.onnx` in an exported Inkling-2-Mini ONNX package,
and update `genai_config.json` `num_blocks` for the reduced (4.0 + 1.5 = 5.5 MiB/block) pool.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
try:
    import torch
except ModuleNotFoundError as exc:  # allows non-PyTorch package/config helpers on ARM64
    if exc.name != "torch":
        raise
    torch = None  # type: ignore[assignment]

PAGED_BLOCK_SIZE = 256
_DLL_HANDLES: list[Any] = []


def _setup_ort_plugin(ort_lib_dir: str, plugin_dll: str) -> Any:
    import platform as _platform

    cand_dirs = [ort_lib_dir]
    if plugin_dll:
        cand_dirs.append(str(Path(plugin_dll).resolve().parent))
    is_arm64 = _platform.machine().lower() in ("arm64", "aarch64")
    cuda_path = os.environ.get("CUDA_PATH", "")
    if cuda_path:
        if is_arm64:
            cand_dirs.append(os.path.join(cuda_path, "bin", "arm64"))
        cand_dirs.append(os.path.join(cuda_path, "bin"))
        cand_dirs.append(os.path.join(cuda_path, "bin", "x64"))
    for env_key in ("CUDNN_HOME", "CUDNN_PATH"):
        cdir = os.environ.get(env_key, "")
        if cdir:
            if is_arm64:
                cand_dirs.append(os.path.join(cdir, "bin", "arm64"))
            cand_dirs.append(os.path.join(cdir, "bin"))
            cand_dirs.append(os.path.join(cdir, "bin", "x64"))
    for d in cand_dirs:
        if d and os.path.isdir(d) and hasattr(os, "add_dll_directory"):
            _DLL_HANDLES.append(os.add_dll_directory(d))
    import onnxruntime as ort

    if plugin_dll and os.path.isfile(plugin_dll):
        unregister = getattr(ort, "unregister_execution_provider_library", None)
        if unregister is not None:
            try:
                unregister("CUDAExecutionProvider")
            except RuntimeError as exc:
                if "not registered" not in str(exc).casefold():
                    raise
                # A first-time registration is expected; other unregister failures should not be hidden.
        try:
            ort.register_execution_provider_library("CUDAExecutionProvider", plugin_dll)
        except Exception as exc:
            if "already registered" not in str(exc):
                raise
    return ort


def calibrate_dspark_kv_scales(
    pkg_dir: Path,
    *,
    out_json: Path | None = None,
    method: str = "mse",
    num_seqs: int = 8,
    target_seq: int = 2048,
    ort_lib_dir: str = "",
    plugin_dll: str = "",
) -> dict[str, Any]:
    """Calibrate per-channel INT8 K/V scales for the 3-layer DSpark drafter (`dspark.onnx`)."""
    if torch is None:
        raise RuntimeError("PyTorch is required for DSpark KV calibration")
    ort_lib_dir = ort_lib_dir or os.environ.get("ORT_LIB_DIR", "")
    plugin_dll = plugin_dll or os.environ.get("ORT_CUDA_PLUGIN_PATH", "")
    pkg_dir = pkg_dir.resolve()
    if out_json is None:
        out_json = pkg_dir / "dspark_kv_scales_int8_per_channel.json"

    genai_py = Path(__file__).resolve().parents[3] / "src" / "python" / "py"
    if genai_py.is_dir() and str(genai_py) not in sys.path:
        sys.path.insert(0, str(genai_py))
    from models.quantization.kv_cache_calibration import (  # type: ignore[import-not-found]
        _mse_threshold,
        _pair_envelope,
        _subsample,
        _tokenize_corpus,
    )

    ort = _setup_ort_plugin(ort_lib_dir, plugin_dll)
    import onnxruntime_genai as og

    tok = og.Tokenizer(str(pkg_dir))

    class _TokAdapter:
        def encode(self, text: str) -> list[int]:
            return [int(x) for x in tok.encode(text)]

    seqs = _tokenize_corpus(_TokAdapter(), num_seqs=num_seqs, target_seq=target_seq)

    # Load dspark.onnx and build a temporary BF16-KV tap graph exposing `/dspark/l{i}/k_all` and `v_all`
    dspark_orig = onnx.load(str(pkg_dir / "dspark.onnx"), load_external_data=False)
    dspark_tap = onnx.ModelProto()
    dspark_tap.CopyFrom(dspark_orig)

    n_layers = 3
    n_kv = 8
    head_dim = 128
    channels = n_kv * head_dim
    block_sz = 8

    # Ensure the temporary tap graph runs with BF16 KV cache (so re-calibration also works on an already-INT8 dspark.onnx)
    drop_scale_names: set[str] = set()
    for node in dspark_tap.graph.node:
        if node.op_type == "PagedAttention":
            if len(node.input) >= 16:
                if node.input[14]:
                    drop_scale_names.add(node.input[14])
                    node.input[14] = ""
                if node.input[15]:
                    drop_scale_names.add(node.input[15])
                    node.input[15] = ""
            for attr in list(node.attribute):
                if attr.name in ("k_quant_type", "v_quant_type"):
                    node.attribute.remove(attr)
    for vi in list(dspark_tap.graph.input) + list(dspark_tap.graph.output):
        if vi.name.startswith("past_key_values.") or vi.name.startswith("present."):
            vi.type.tensor_type.elem_type = TensorProto.BFLOAT16

    for i in range(n_layers):
        dspark_tap.graph.output.append(
            helper.make_tensor_value_info(f"/dspark/l{i}/k_all", TensorProto.BFLOAT16, ["num_tokens", channels])
        )
        dspark_tap.graph.output.append(
            helper.make_tensor_value_info(f"/dspark/l{i}/v_all", TensorProto.BFLOAT16, ["num_tokens", channels])
        )

    tmp_tap_path = pkg_dir / "_dspark_calib_tap_tmp.onnx"
    onnx.save(dspark_tap, str(tmp_tap_path))

    ep_devices = [d for d in ort.get_ep_devices() if d.ep_name == "CUDAExecutionProvider"]
    if not ep_devices:
        tmp_tap_path.unlink(missing_ok=True)
        raise RuntimeError("CUDAExecutionProvider plugin device not found")

    def _make_cuda_sess(onnx_file: Path) -> Any:
        so = ort.SessionOptions()
        so.add_session_config_entry("session.use_device_allocator_for_initializers", "1")
        so.add_session_config_entry("session.use_external_initializer_file_buffers_directly", "1")
        so.add_session_config_entry("ep.cuda.fpa_intb_gemm", "1")
        so.add_provider_for_devices(ep_devices, {})
        return ort.InferenceSession(str(onnx_file), sess_options=so)

    emb_sess = None
    if (pkg_dir / "embedding.onnx").is_file():
        emb_sess = ort.InferenceSession(str(pkg_dir / "embedding.onnx"), providers=["CPUExecutionProvider"])

    def _embed_ids_gpu(ids_i64: np.ndarray) -> torch.Tensor:
        assert emb_sess is not None
        eb = emb_sess.io_binding()
        eb.bind_cpu_input("input_ids", ids_i64)
        eb.bind_output("inputs_embeds", "cpu")
        emb_sess.run_with_iobinding(eb)
        out_val = eb.get_outputs()[0]
        sh = out_val.shape()
        raw_u16 = (ctypes.c_uint16 * int(np.prod(sh))).from_address(out_val.data_ptr())
        return torch.from_numpy(np.ctypeslib.as_array(raw_u16).reshape(sh).copy()).to("cuda").view(torch.bfloat16)

    k_amax = np.zeros((n_layers, channels), dtype=np.float32)
    v_amax = np.zeros((n_layers, channels), dtype=np.float32)
    k_buf: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    v_buf: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    per_seq_budget = 2048

    try:
        # Phase 1: Collect `aux_hidden_states` from `model.onnx` across all calibration sequences,
        # then release `model.onnx` before loading `dspark` so peak VRAM stays tiny!
        target_sess = _make_cuda_sess(pkg_dir / "model.onnx")
        t_in_types = {m.name: m.type for m in target_sess.get_inputs()}
        t_uses_embeds = "inputs_embeds" in t_in_types and "input_ids" not in t_in_types
        t_int8_kv = t_in_types.get("past_key_values.0.key") == "tensor(int8)"
        BFLOAT16_ONNX = 16
        KV_ONNX = 3 if t_int8_kv else BFLOAT16_ONNX

        n_t_blocks = (target_seq + PAGED_BLOCK_SIZE - 1) // PAGED_BLOCK_SIZE + 1
        t_kv_k = [
            torch.zeros((n_t_blocks, PAGED_BLOCK_SIZE, 8, 128), dtype=torch.int8 if t_int8_kv else torch.bfloat16, device="cuda")
            for _ in range(48)
        ]
        t_kv_v = [
            torch.zeros((n_t_blocks, PAGED_BLOCK_SIZE, 8, 128), dtype=torch.int8 if t_int8_kv else torch.bfloat16, device="cuda")
            for _ in range(48)
        ]
        t_conv_in = [torch.zeros((1, 6656, 3), dtype=torch.bfloat16, device="cuda") for _ in range(48)]
        t_conv_out = [torch.empty_like(t_conv_in[0]) for _ in range(48)]
        t_upd_out = [torch.empty((1, 7, 6656), dtype=torch.bfloat16, device="cuda") for _ in range(48)]

        aux_cpu_list: list[torch.Tensor] = []
        for ids_np in seqs:
            ids_1d = np.asarray(ids_np, dtype=np.int64).reshape(-1)
            L = int(ids_1d.shape[0])
            for k_t, v_t, c_t in zip(t_kv_k, t_kv_v, t_conv_in):
                k_t.zero_()
                v_t.zero_()
                c_t.zero_()
            io = target_sess.io_binding()
            if t_uses_embeds:
                emb_gpu = _embed_ids_gpu(ids_1d)
                io.bind_input("inputs_embeds", "cuda", 0, BFLOAT16_ONNX, emb_gpu.shape, emb_gpu.data_ptr())
            else:
                io.bind_cpu_input("input_ids", ids_1d)
            pos_ids = np.arange(L, dtype=np.int64)
            cu_seqlens = np.array([0, L], dtype=np.int32)
            past_lens = np.array([0], dtype=np.int32)
            bt = np.arange(n_t_blocks, dtype=np.int32).reshape(1, -1)
            attn_meta = np.array([L, L, 1], dtype=np.int32)
            logits_idx = np.array([L - 1], dtype=np.int32)
            cap_cnt = np.array([0], dtype=np.int32)

            io.bind_cpu_input("position_ids", pos_ids)
            io.bind_cpu_input("cumulative_sequence_lengths", cu_seqlens)
            io.bind_cpu_input("past_sequence_lengths", past_lens)
            io.bind_cpu_input("block_table", bt)
            io.bind_cpu_input("block_table_windowed", bt)
            io.bind_cpu_input("attention_metadata", attn_meta)
            io.bind_cpu_input("logits_indices", logits_idx)
            io.bind_cpu_input("state_update_capture_count", cap_cnt)

            out_logits = torch.empty((1, 200058), dtype=torch.float32, device="cuda")
            out_aux = torch.empty((L, 9216), dtype=torch.bfloat16, device="cuda")
            for v in range(48):
                io.bind_input(f"past_key_values.{v}.key", "cuda", 0, KV_ONNX, t_kv_k[v].shape, t_kv_k[v].data_ptr())
                io.bind_input(f"past_key_values.{v}.value", "cuda", 0, KV_ONNX, t_kv_v[v].shape, t_kv_v[v].data_ptr())
                io.bind_output(f"present.{v}.key", "cuda", 0, KV_ONNX, t_kv_k[v].shape, t_kv_k[v].data_ptr())
                io.bind_output(f"present.{v}.value", "cuda", 0, KV_ONNX, t_kv_v[v].shape, t_kv_v[v].data_ptr())
                io.bind_input(f"past.{v}.conv", "cuda", 0, BFLOAT16_ONNX, t_conv_in[v].shape, t_conv_in[v].data_ptr())
                io.bind_output(f"present.{v}.conv", "cuda", 0, BFLOAT16_ONNX, t_conv_out[v].shape, t_conv_out[v].data_ptr())
                io.bind_output(f"state_update.{v}.conv_value", "cuda", 0, BFLOAT16_ONNX, t_upd_out[v].shape, t_upd_out[v].data_ptr())
            io.bind_output("logits", "cuda", 0, 1, out_logits.shape, out_logits.data_ptr())
            io.bind_output("aux_hidden_states", "cuda", 0, BFLOAT16_ONNX, out_aux.shape, out_aux.data_ptr())
            target_sess.run_with_iobinding(io)
            torch.cuda.synchronize()
            aux_cpu_list.append(out_aux.cpu())

        del target_sess, t_kv_k, t_kv_v, t_conv_in, t_conv_out, t_upd_out
        gc.collect()
        torch.cuda.empty_cache()

        # Phase 2: Run instrumented `dspark` tap graph on each sequence's `aux_hidden_states` + block tokens
        dspark_sess = _make_cuda_sess(tmp_tap_path)
        d_in_names = {m.name for m in dspark_sess.get_inputs()}
        d_uses_embeds = "inputs_embeds" in d_in_names
        cand_meta = next(m for m in dspark_sess.get_outputs() if m.name == "draft_candidate_ids")
        n_spec_out = int(cand_meta.shape[1]) if isinstance(cand_meta.shape[1], int) else (block_sz - 1)
        top_k_out = int(cand_meta.shape[2]) if isinstance(cand_meta.shape[2], int) else 16

        n_d_blocks = (target_seq + block_sz + PAGED_BLOCK_SIZE - 1) // PAGED_BLOCK_SIZE + 1
        d_kv_k = [torch.zeros((n_d_blocks, PAGED_BLOCK_SIZE, n_kv, head_dim), dtype=torch.bfloat16, device="cuda") for _ in range(n_layers)]
        d_kv_v = [torch.zeros((n_d_blocks, PAGED_BLOCK_SIZE, n_kv, head_dim), dtype=torch.bfloat16, device="cuda") for _ in range(n_layers)]

        for seq_idx, (ids_np, aux_cpu) in enumerate(zip(seqs, aux_cpu_list)):
            ids_1d = np.asarray(ids_np, dtype=np.int64).reshape(-1)
            L = int(ids_1d.shape[0])
            tot = L + block_sz
            aux_gpu = aux_cpu.to("cuda")
            blk_ids = np.zeros((block_sz,), dtype=np.int64)
            blk_ids[0] = int(ids_1d[-1])

            q_row_map = np.array([0] * L + list(range(block_sz)), dtype=np.int32)
            qkv_row_map = np.array([block_sz + r for r in range(L)] + list(range(block_sz)), dtype=np.int32)
            block_row_index = np.array([L + r for r in range(block_sz)], dtype=np.int32)
            anchor_idx = np.array([L - 1], dtype=np.int32)
            cu_seqlens = np.array([0, tot], dtype=np.int32)
            past_lens = np.array([0], dtype=np.int32)
            bt = np.arange(n_d_blocks, dtype=np.int32).reshape(1, -1)
            attn_meta = np.array([tot, tot, tot], dtype=np.int32)

            for kt, vt in zip(d_kv_k, d_kv_v):
                kt.zero_()
                vt.zero_()

            io = dspark_sess.io_binding()
            io.bind_input("aux_hidden_states", "cuda", 0, BFLOAT16_ONNX, aux_gpu.shape, aux_gpu.data_ptr())
            io.bind_cpu_input("input_ids", blk_ids)
            if d_uses_embeds:
                blk_emb_gpu = _embed_ids_gpu(blk_ids)
                io.bind_input("inputs_embeds", "cuda", 0, BFLOAT16_ONNX, blk_emb_gpu.shape, blk_emb_gpu.data_ptr())
            io.bind_cpu_input("anchor_row_index", anchor_idx)
            io.bind_cpu_input("q_row_map", q_row_map)
            io.bind_cpu_input("qkv_row_map", qkv_row_map)
            io.bind_cpu_input("block_row_index", block_row_index)
            io.bind_cpu_input("cumulative_sequence_lengths", cu_seqlens)
            io.bind_cpu_input("past_sequence_lengths", past_lens)
            io.bind_cpu_input("block_table", bt)
            io.bind_cpu_input("attention_metadata", attn_meta)

            cand_out = torch.empty((1, n_spec_out, top_k_out), dtype=torch.int32, device="cuda")
            scores_out = torch.empty((1, n_spec_out, top_k_out, top_k_out), dtype=torch.float32, device="cuda")
            io.bind_output("draft_candidate_ids", "cuda", 0, TensorProto.INT32, cand_out.shape, cand_out.data_ptr())
            io.bind_output("draft_scores", "cuda", 0, TensorProto.FLOAT, scores_out.shape, scores_out.data_ptr())

            tap_k = [torch.empty((tot, channels), dtype=torch.bfloat16, device="cuda") for _ in range(n_layers)]
            tap_v = [torch.empty((tot, channels), dtype=torch.bfloat16, device="cuda") for _ in range(n_layers)]
            for i in range(n_layers):
                io.bind_input(f"past_key_values.{i}.key", "cuda", 0, BFLOAT16_ONNX, d_kv_k[i].shape, d_kv_k[i].data_ptr())
                io.bind_input(f"past_key_values.{i}.value", "cuda", 0, BFLOAT16_ONNX, d_kv_v[i].shape, d_kv_v[i].data_ptr())
                io.bind_output(f"present.{i}.key", "cuda", 0, BFLOAT16_ONNX, d_kv_k[i].shape, d_kv_k[i].data_ptr())
                io.bind_output(f"present.{i}.value", "cuda", 0, BFLOAT16_ONNX, d_kv_v[i].shape, d_kv_v[i].data_ptr())
                io.bind_output(f"/dspark/l{i}/k_all", "cuda", 0, BFLOAT16_ONNX, tap_k[i].shape, tap_k[i].data_ptr())
                io.bind_output(f"/dspark/l{i}/v_all", "cuda", 0, BFLOAT16_ONNX, tap_v[i].shape, tap_v[i].data_ptr())

            dspark_sess.run_with_iobinding(io)
            torch.cuda.synchronize()

            for i in range(n_layers):
                k_np = tap_k[i].float().cpu().numpy()
                v_np = tap_v[i].float().cpu().numpy()
                k_env = _pair_envelope(k_np, n_kv, head_dim)
                k_amax[i] = np.maximum(k_amax[i], np.abs(k_env).max(axis=0))
                v_amax[i] = np.maximum(v_amax[i], np.abs(v_np).max(axis=0))
                k_buf[i].append(_subsample(k_env, per_seq_budget).astype(np.float16))
                v_buf[i].append(_subsample(v_np, per_seq_budget).astype(np.float16))

        del dspark_sess, d_kv_k, d_kv_v
    finally:
        del emb_sess
        tmp_tap_path.unlink(missing_ok=True)
        gc.collect()
        torch.cuda.empty_cache()

    qmax, qneg, qpos = 128.0, -128.0, 127.0
    k_thr = k_amax.copy()
    v_thr = v_amax.copy()
    if method == "mse":
        for i in range(n_layers):
            ks = np.concatenate(k_buf[i], axis=0).astype(np.float32)
            vs = np.concatenate(v_buf[i], axis=0).astype(np.float32)
            k_thr[i] = _mse_threshold(ks, k_amax[i], qmax, qneg, qpos)
            v_thr[i] = _mse_threshold(vs, v_amax[i], qmax, qneg, qpos)

    k_scales = np.maximum(k_thr, 1e-6) / qmax
    v_scales = np.maximum(v_thr, 1e-6) / qmax

    payload = {
        "quant_type": "int8_per_channel",
        "method": method,
        "k_rotary_envelope": True,
        "num_layers": n_layers,
        "num_kv_heads": n_kv,
        "head_size": head_dim,
        "scales": {
            "k_scales": k_scales.tolist(),
            "v_scales": v_scales.tolist(),
        },
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[DSpark KV Calib] Wrote {out_json} (k_scale max={k_scales.max():.5f}, v_scale max={v_scales.max():.5f})",
        flush=True,
    )
    return payload


def apply_int8_kv_to_dspark_package(
    pkg_dir: Path,
    dspark_kv_scales: dict[str, Any],
    *,
    num_blocks_24g: int = 705,
    label_24g: str = "128k",
) -> None:
    """Rewrite `dspark.onnx` to INT8 per-channel KV cache and update `genai_config.json` `num_blocks`."""
    pkg_dir = pkg_dir.resolve()
    dspark_path = pkg_dir / "dspark.onnx"
    model = onnx.load(str(dspark_path), load_external_data=False)

    ks_list = dspark_kv_scales["scales"]["k_scales"]
    vs_list = dspark_kv_scales["scales"]["v_scales"]
    n_kv = int(dspark_kv_scales.get("num_kv_heads", 8))
    head_dim = int(dspark_kv_scales.get("head_size", 128))
    assert len(ks_list) == 3 and len(vs_list) == 3

    # Remove any prior dspark scale initializers before inserting fresh ones
    kept_inits = [
        tp for tp in model.graph.initializer if not (tp.name.startswith("dspark.l") and tp.name.endswith((".k_scale", ".v_scale")))
    ]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_inits)

    for i in range(3):
        ks_arr = np.asarray(ks_list[i], dtype=np.float32).reshape(n_kv, 1, head_dim)
        vs_arr = np.asarray(vs_list[i], dtype=np.float32).reshape(n_kv, 1, head_dim)
        model.graph.initializer.append(numpy_helper.from_array(ks_arr, f"dspark.l{i}.k_scale"))
        model.graph.initializer.append(numpy_helper.from_array(vs_arr, f"dspark.l{i}.v_scale"))

    pa_idx = 0
    for node in model.graph.node:
        if node.op_type == "PagedAttention":
            while len(node.input) < 17:
                node.input.append("")
            node.input[14] = f"dspark.l{pa_idx}.k_scale"
            node.input[15] = f"dspark.l{pa_idx}.v_scale"
            for attr in list(node.attribute):
                if attr.name in ("k_quant_type", "v_quant_type"):
                    node.attribute.remove(attr)
            node.attribute.append(helper.make_attribute("k_quant_type", "PER_CHANNEL"))
            node.attribute.append(helper.make_attribute("v_quant_type", "PER_CHANNEL"))
            pa_idx += 1
    assert pa_idx == 3, f"Expected 3 PagedAttention nodes in dspark.onnx, found {pa_idx}"

    for vi in list(model.graph.input) + list(model.graph.output):
        if vi.name.startswith("past_key_values.") or vi.name.startswith("present."):
            vi.type.tensor_type.elem_type = TensorProto.INT8

    onnx.save(model, str(dspark_path))

    # Update genai_config.json: with 4.0 MiB/block target INT8 + 1.5 MiB/block dspark INT8,
    # num_blocks = 705 yields floor((4.0 * 705 - 1.54) / 5.5) = 512 target blocks = FULL 131,072 (128K) context!
    cfg_path = pkg_dir / "genai_config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["engine"]["dynamic_batching"]["num_blocks"] = num_blocks_24g
        for rp in cfg.get("runtime_profiles", []):
            rp_id = rp.get("id", "")
            if "24g" in rp_id:
                if "integrated" in rp_id:
                    rp["id"] = f"integrated-gpu-24g-{label_24g}" if "-" in rp_id.split("24g")[-1] else rp_id
                else:
                    rp["id"] = f"gpu-24g-{label_24g}"
                rp["overlay"]["engine"]["dynamic_batching"]["num_blocks"] = num_blocks_24g
            elif "32g" in rp_id or "48g" in rp_id:
                rp["overlay"]["engine"]["dynamic_batching"]["num_blocks"] = max(num_blocks_24g, 705)
            elif "16g" in rp_id:
                old_b = int(rp["overlay"]["engine"]["dynamic_batching"]["num_blocks"])
                if old_b == 48:
                    rp["overlay"]["engine"]["dynamic_batching"]["num_blocks"] = 89
                elif old_b == 897:
                    rp["overlay"]["engine"]["dynamic_batching"]["num_blocks"] = num_blocks_24g
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    manifest_path = pkg_dir / "package_manifest.json"
    if manifest_path.is_file():
        mf = json.loads(manifest_path.read_text(encoding="utf-8"))
        mf["dspark_kv_cache_scheme"] = "int8_per_channel"
        mf["dspark_kv_scale_file"] = "dspark_kv_scales_int8_per_channel.json"
        manifest_path.write_text(json.dumps(mf, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pkg", type=Path, required=True, help="Exported ONNX package directory")
    parser.add_argument("--method", default="mse", choices=["mse", "minmax"])
    parser.add_argument("--num-seqs", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--num-blocks-24g", type=int, default=705)
    parser.add_argument("--label-24g", default="128k")
    parser.add_argument("--ort-lib-dir", default=os.environ.get("ORT_LIB_DIR", ""))
    parser.add_argument("--plugin", default=os.environ.get("ORT_CUDA_PLUGIN_PATH", ""))
    args = parser.parse_args()

    t0 = time.perf_counter()
    scales_file = args.pkg / "dspark_kv_scales_int8_per_channel.json"
    scales = calibrate_dspark_kv_scales(
        args.pkg,
        out_json=scales_file,
        method=args.method,
        num_seqs=args.num_seqs,
        target_seq=args.seq_len,
        ort_lib_dir=args.ort_lib_dir,
        plugin_dll=args.plugin,
    )
    apply_int8_kv_to_dspark_package(
        args.pkg,
        scales,
        num_blocks_24g=args.num_blocks_24g,
        label_24g=args.label_24g,
    )
    print(f"[DSpark INT8 KV] Updated {args.pkg} in {time.perf_counter() - t0:.2f}s", flush=True)


def apply_dspark_shortlist_to_package(
    src_pkg_dir: Path,
    dst_pkg_dir: Path,
    *,
    shortlist_vocab: int = 65536,
) -> Path:
    """Convert an exported GGUF or INT4 Inkling-2-Mini package to a SuperBPE shortlisted `dspark.onnx` package."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_package_gguf import ExternalBlobWriter, build_dspark_shortlist_vocab_map

    src_pkg_dir = src_pkg_dir.resolve()
    dst_pkg_dir = dst_pkg_dir.resolve()
    if src_pkg_dir == dst_pkg_dir:
        raise ValueError("dst_pkg_dir must differ from src_pkg_dir")

    dspark_model = onnx.load(str(src_pkg_dir / "dspark.onnx"), load_external_data=False)
    markov_node = next(n for n in dspark_model.graph.node if n.op_type == "InklingMarkovHead")
    if len(markov_node.input) > 7 and markov_node.input[7]:
        raise ValueError("source package already has a dspark vocabulary shortlist")
    unpadded_vocab = int(next(a.i for a in markov_node.attribute if a.name == "unpadded_vocab_size"))
    if not (0 < shortlist_vocab < unpadded_vocab):
        raise ValueError(f"shortlist_vocab ({shortlist_vocab}) must be in (0, {unpadded_vocab})")
    vocab_map = build_dspark_shortlist_vocab_map(src_pkg_dir, unpadded_vocab, shortlist_vocab)
    eff_vocab = int(vocab_map.shape[0])
    init_map = {tp.name: tp for tp in dspark_model.graph.initializer}
    lm_outputs = {"dspark.base_logits", "dspark.base_logits_padded"}
    lm_mp_nodes = [n for n in dspark_model.graph.node if n.op_type == "MatMulPacked" and set(n.output) & lm_outputs]
    lm_mnb_nodes = [n for n in dspark_model.graph.node if n.op_type == "MatMulNBits" and set(n.output) & lm_outputs]
    if not lm_mp_nodes and not lm_mnb_nodes:
        raise RuntimeError("Could not find shared lm_head MatMulPacked or MatMulNBits node in dspark.onnx")
    if not lm_mp_nodes and any(a.name == "weight_prepacked" and a.i != 0 for a in lm_mnb_nodes[0].attribute):
        raise ValueError(
            "Offline shortlist slicing is not supported for CUTLASS weight_prepacked=1 MatMulNBits; "
            "re-export dspark.onnx via build_package_int4.py --dspark-shortlist-vocab instead."
        )

    dst_pkg_dir.mkdir(parents=True, exist_ok=True)

    # Hardlink or copy all files except dspark.onnx, dspark.onnx.data, and genai_config.json
    skip_names = {"dspark.onnx", "dspark.onnx.data", "genai_config.json"}
    for item in src_pkg_dir.iterdir():
        if item.name in skip_names or not item.is_file():
            continue
        dst_item = dst_pkg_dir / item.name
        if dst_item.exists():
            dst_item.unlink()
        try:
            os.link(item, dst_item)
        except OSError:
            import shutil

            shutil.copy2(item, dst_item)

    def _read_ext_bytes(tp: TensorProto) -> np.ndarray:
        dtype_map = {
            TensorProto.UINT8: np.uint8,
            TensorProto.INT8: np.int8,
            TensorProto.FLOAT: np.float32,
            TensorProto.FLOAT16: np.uint16,
            TensorProto.BFLOAT16: np.uint16,
            TensorProto.INT32: np.int32,
            TensorProto.INT64: np.int64,
        }
        np_dt = dtype_map[tp.data_type]
        shape = tuple(int(d) for d in tp.dims)
        if tp.data_location == TensorProto.EXTERNAL:
            ext = {kv.key: kv.value for kv in tp.external_data}
            loc = src_pkg_dir / ext["location"]
            off = int(ext.get("offset", "0"))
            length = int(ext["length"])
            with loc.open("rb") as f:
                f.seek(off)
                raw = f.read(length)
            return np.frombuffer(raw, dtype=np_dt).reshape(shape).copy()
        return numpy_helper.to_array(tp).copy()

    for name in skip_names:
        (dst_pkg_dir / name).unlink(missing_ok=True)

    blob = ExternalBlobWriter(dst_pkg_dir, "dspark.onnx.data")
    new_inits: dict[str, TensorProto] = {}

    removed_shared_names: set[str] = set()
    if lm_mp_nodes:
        removed_shared_names.add(lm_mp_nodes[0].input[1])
    elif lm_mnb_nodes:
        removed_shared_names.update((lm_mnb_nodes[0].input[1], lm_mnb_nodes[0].input[2]))

    # Copy existing dspark initializers except shared lm_head, fold_weight, fold_bias, const.s_vocab
    skip_inits = {
        *removed_shared_names,
        "dspark.fold_weight.q8",
        "dspark.fold_bias",
        "const.s_vocab",
    }
    for name, tp in init_map.items():
        if name in skip_inits:
            continue
        if tp.data_location == TensorProto.EXTERNAL:
            ext = {kv.key: kv.value for kv in tp.external_data}
            if ext.get("location") == "dspark.onnx.data":
                arr = _read_ext_bytes(tp)
                new_inits[name] = blob.write_raw(arr.tobytes(), tp.data_type, list(tp.dims), name)
            else:
                new_tp = TensorProto()
                new_tp.CopyFrom(tp)
                new_inits[name] = new_tp
        else:
            new_tp = TensorProto()
            new_tp.CopyFrom(tp)
            new_inits[name] = new_tp

    # Slice fold_weight.q8 and fold_bias by vocab_map
    fold_q8 = _read_ext_bytes(init_map["dspark.fold_weight.q8"])[vocab_map]
    fold_bias = _read_ext_bytes(init_map["dspark.fold_bias"])[vocab_map]
    new_inits["dspark.fold_weight.q8"] = blob.write_raw(
        fold_q8.tobytes(), TensorProto.UINT8, list(fold_q8.shape), "dspark.fold_weight.q8"
    )
    new_inits["dspark.fold_bias"] = blob.write_f32(fold_bias.astype(np.float32), "dspark.fold_bias")
    new_inits["dspark.vocab_map"] = blob.write_raw(
        vocab_map.tobytes(), TensorProto.INT32, [eff_vocab], "dspark.vocab_map"
    )
    new_inits["const.s_vocab"] = numpy_helper.from_array(np.array([eff_vocab], dtype=np.int64), "const.s_vocab")

    # Slice either GGUF MatMulPacked lm_head or un-prepacked INT4 MatMulNBits lm_head
    new_nodes: list[onnx.NodeProto] = []
    if lm_mp_nodes:
        lm_w_name = lm_mp_nodes[0].input[1]
        w_lm = _read_ext_bytes(init_map[lm_w_name])[vocab_map]
        new_inits["dspark.lm_head.shortlist_weight"] = blob.write_raw(
            w_lm.tobytes(), init_map[lm_w_name].data_type, list(w_lm.shape), "dspark.lm_head.shortlist_weight"
        )
        for n in dspark_model.graph.node:
            if n.name == "/dspark/lm_head/SliceUnpadded":
                continue
            nc = onnx.NodeProto()
            nc.CopyFrom(n)
            if nc.op_type == "MatMulPacked" and lm_w_name in nc.input:
                nc.input[1] = "dspark.lm_head.shortlist_weight"
                nc.output[0] = "dspark.base_logits"
                for a in nc.attribute:
                    if a.name == "N":
                        a.i = eff_vocab
            new_nodes.append(nc)
    elif lm_mnb_nodes:
        mnb_node = lm_mnb_nodes[0]
        q4_name, sc_name = mnb_node.input[1], mnb_node.input[2]
        n_orig = int(init_map[q4_name].dims[0])
        w_q4 = _read_ext_bytes(init_map[q4_name])[vocab_map]
        s_init = init_map[sc_name]
        s_raw = _read_ext_bytes(s_init).reshape(n_orig, -1)[vocab_map]
        s_shape = [eff_vocab] + [int(d) for d in s_init.dims[1:]] if len(s_init.dims) > 1 else [int(s_raw.size)]
        new_inits["dspark.lm_head.shortlist.weight_Q4"] = blob.write_raw(
            w_q4.tobytes(), init_map[q4_name].data_type, list(w_q4.shape), "dspark.lm_head.shortlist.weight_Q4"
        )
        new_inits["dspark.lm_head.shortlist.weight_scales"] = blob.write_raw(
            s_raw.tobytes(), s_init.data_type, s_shape, "dspark.lm_head.shortlist.weight_scales"
        )
        for n in dspark_model.graph.node:
            if n.name == "/dspark/lm_head/SliceUnpadded":
                continue
            nc = onnx.NodeProto()
            nc.CopyFrom(n)
            if nc.op_type == "MatMulNBits" and q4_name in nc.input:
                nc.input[1] = "dspark.lm_head.shortlist.weight_Q4"
                nc.input[2] = "dspark.lm_head.shortlist.weight_scales"
                nc.output[0] = "dspark.base_logits"
                for a in nc.attribute:
                    if a.name == "N":
                        a.i = eff_vocab
            new_nodes.append(nc)
    for nc in new_nodes:
        if nc.op_type == "InklingMarkovHead":
            if len(nc.input) == 7:
                nc.input.append("dspark.vocab_map")
            else:
                nc.input[7] = "dspark.vocab_map"
            for a in nc.attribute:
                if a.name == "unpadded_vocab_size":
                    a.i = eff_vocab

    blob.close()
    del dspark_model.graph.node[:]
    dspark_model.graph.node.extend(new_nodes)
    del dspark_model.graph.initializer[:]
    dspark_model.graph.initializer.extend(new_inits.values())
    value_infos = []
    for value_info in dspark_model.graph.value_info:
        if value_info.name == "dspark.base_logits_padded":
            continue
        if value_info.name == "dspark.base_logits" and value_info.type.tensor_type.shape.dim:
            value_info.type.tensor_type.shape.dim[-1].dim_value = eff_vocab
        value_infos.append(value_info)
    del dspark_model.graph.value_info[:]
    dspark_model.graph.value_info.extend(value_infos)
    onnx.save_model(dspark_model, str(dst_pkg_dir / "dspark.onnx"), save_as_external_data=False)

    gcfg = json.loads((src_pkg_dir / "genai_config.json").read_text(encoding="utf-8"))
    for sec in (
        gcfg.get("model", {}).get("decoder"),
        gcfg.get("model", {}).get("dflash2"),
        gcfg.get("speculative"),
    ):
        if isinstance(sec, dict) and isinstance(sec.get("shared_initializers"), list):
            sec["shared_initializers"] = [
                entry
                for entry in sec["shared_initializers"]
                if entry.get("name") not in removed_shared_names and entry.get("model_initializer") not in removed_shared_names
            ]
    (dst_pkg_dir / "genai_config.json").write_text(json.dumps(gcfg, indent=2) + "\n", encoding="utf-8")
    return dst_pkg_dir


if __name__ == "__main__":
    main()
