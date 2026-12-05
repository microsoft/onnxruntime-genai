#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""
Export Unsloth Inkling-2-Mini GGUF models (UD-IQ4_XS, UD-Q4_K_M, etc.) and the
corresponding DSpark speculative drafter GGUF (`dspark-Inkling-2-Mini-Q8_0.gguf` or BF16)
to ONNX Runtime GenAI model packages for the CUDA plugin EP:

  - Target model (`model.onnx`):
      * 24 physical layers unrolled across 48 visits (prelude 0..5, 3 passes over core 6..17, coda 18..23)
        sharing physical layer initializers across loop passes without weight duplication
      * `com.microsoft::GatherPacked` on `token_embd.weight` (shared with `dspark.onnx`)
      * `com.microsoft::MatMulPacked` on attention projections & `output.weight` (shared with `dspark.onnx`)
      * `com.microsoft::MoEPacked` (`activation_type="situ"`, `routing_type="sigmoid"`, fused `gate_up`)
        pointing directly to `.gguf` byte offsets (`NVFP4`, `Q4_K`, `Q5_K`, `Q5_0`, `Q8_0`, `IQ4_XS`, `IQ4_NL`)
      * `com.microsoft::InklingAttnRes`, `com.microsoft::InklingLoopControl`,
        `com.microsoft::VarlenCausalConvWithState` (packed `[B, 6656, 3]` `FixedConv` + `state_update`), and
        `com.microsoft::PagedAttention` (40 windowed SWA slots + 8 full-attention slots with inline relative bias)
      * Emits `aux_hidden_states` `[num_tokens, 9216]` tapped at visits `[5, 23, 41]` + final norm `48`

  - Drafter model (`dspark.onnx`):
      * 3-layer DFlare + bidirectional `com.microsoft::PagedAttention` + `com.microsoft::MatMulPacked`
      * `com.microsoft::InklingMarkovHead` (`rnn_hidden` 7-step recurrent Markov head with Q8_0 folded
        `output.weight @ hidden_out` projection + Top-K candidate lattice)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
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

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from gguf_utils import MmapGgufReader, dequant_gguf_bytes_torch  # noqa: E402

ALIGN_BYTES = 256
PAGED_BLOCK_SIZE = 256
STATE_UPDATE_CAPACITY = 7
CONV_TOTAL_CHANNELS = 6656  # 1024 (K) + 1024 (V) + 2304 (attn_post) + 2304 (ffn_post)
_DLL_HANDLES: list[Any] = []


def align_up(offset: int, align: int = ALIGN_BYTES) -> int:
    return (offset + align - 1) & ~(align - 1)


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = arr.view(np.uint32)
    u16 = ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype(np.uint16)
    return np.where(np.isnan(arr), np.uint16(0x7FC0), u16)


def quantize_f32_to_q8_0_bytes(arr_2d: np.ndarray) -> bytes:
    """Quantize a 2D float32 array `[rows, cols]` (`cols % 32 == 0`) into GGML Q8_0 bytes."""
    rows, cols = arr_2d.shape
    assert cols % 32 == 0
    x = np.ascontiguousarray(arr_2d, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(x), axis=1)  # [n_blk]
    d_f32 = amax / 127.0
    d_f16 = d_f32.astype(np.float16)
    d_back = d_f16.astype(np.float32)
    inv_d = np.where(d_back > 0.0, 1.0 / d_back, 0.0)[:, None]
    qs = np.clip(np.rint(x * inv_d), -127, 127).astype(np.int8)
    out = np.empty((x.shape[0], 34), dtype=np.uint8)
    out[:, 0:2] = d_f16.view(np.uint8).reshape(-1, 2)
    out[:, 2:34] = qs.view(np.uint8)
    return out.tobytes()


def link_or_copy_file(src: Path, dst: Path) -> None:
    src = src.resolve()
    if dst.resolve() == src:
        return  # Already the same file; unlinking dst would delete the source.
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def make_ext_init(
    name: str,
    location: str,
    offset: int,
    length: int,
    data_type: int,
    dims: list[int] | tuple[int, ...],
) -> TensorProto:
    tp = TensorProto()
    tp.name = name
    tp.data_type = int(data_type)
    tp.dims.extend(int(d) for d in dims)
    tp.data_location = TensorProto.EXTERNAL
    for k, v in (("location", location), ("offset", str(offset)), ("length", str(length))):
        entry = tp.external_data.add()
        entry.key = k
        entry.value = v
    return tp


class ExternalBlobWriter:
    def __init__(self, out_dir: Path, filename: str) -> None:
        self.filename = filename
        self.path = out_dir / filename
        self._fh = open(self.path, "wb")  # noqa: SIM115
        self.pos = 0

    def write_raw(self, raw: bytes, dtype: int, dims: list[int] | tuple[int, ...], name: str) -> TensorProto:
        pad = align_up(self.pos) - self.pos
        if pad:
            self._fh.write(b"\x00" * pad)
            self.pos += pad
        off = self.pos
        self._fh.write(raw)
        self.pos += len(raw)
        return make_ext_init(name, self.filename, off, len(raw), dtype, dims)

    def write_f32(self, arr: np.ndarray, name: str) -> TensorProto:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        return self.write_raw(a.tobytes(), TensorProto.FLOAT, a.shape, name)

    def write_bf16(self, arr_f32: np.ndarray, name: str) -> TensorProto:
        u16 = f32_to_bf16_u16(arr_f32)
        return self.write_raw(u16.tobytes(), TensorProto.BFLOAT16, u16.shape, name)

    def close(self) -> None:
        self._fh.close()


def _shared_init_descriptor(tp: TensorProto) -> dict[str, Any]:
    ext = {e.key: e.value for e in tp.external_data}
    return {
        "name": tp.name,
        "data_file": ext["location"],
        "offset": ext.get("offset", "0"),
        "length": ext["length"],
        "data_type": int(tp.data_type),
        "shape": [int(d) for d in tp.dims],
    }


def build_cpu_embedding_onnx(
    emb_ti: dict[str, Any],
    gguf_filename: str,
    hidden: int,
    out_dir: Path,
) -> None:
    """Build standalone CPU `embedding.onnx` using `GatherPacked` directly over `token_embd.weight` in `.gguf`."""
    emb_init = make_ext_init(
        "model.embed_tokens.weight",
        gguf_filename,
        int(emb_ti["data_offset"]),
        int(emb_ti["n_bytes"]),
        TensorProto.UINT8,
        emb_ti["onnx_u8_shape"],
    )
    emb_node = helper.make_node(
        "GatherPacked",
        ["model.embed_tokens.weight", "input_ids"],
        ["inputs_embeds"],
        name="/embed/GatherPacked",
        domain="com.microsoft",
        K=hidden,
        packed_type=int(emb_ti["ggml_type"]),
        output_dtype=int(TensorProto.BFLOAT16),
    )
    emb_graph = helper.make_graph(
        [emb_node],
        "inkling2_cpu_embedding_gguf",
        [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["num_tokens"])],
        [helper.make_tensor_value_info("inputs_embeds", TensorProto.BFLOAT16, ["num_tokens", hidden])],
        [emb_init],
    )
    emb_model = helper.make_model(
        emb_graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
    )
    onnx.save(emb_model, str(out_dir / "embedding.onnx"))


def build_target_onnx(
    gr: MmapGgufReader,
    gguf_filename: str,
    out_dir: Path,
    device: torch.device,
    *,
    cpu_embed: bool = False,
    kv_scales: dict[str, Any] | None = None,
    reuse_small_weights: bool = False,
    kv_mode: str = "",
    out_filename: str = "model.onnx",
) -> tuple[dict[str, TensorProto], list[int], dict[str, Any]]:
    """Build `model.onnx` + `gguf_small_weights.data` and return (shared_inits, swa_visits, meta_info)."""
    meta = gr.metadata
    arch = meta["general.architecture"]
    is_mainline = arch == "inkling2_loop"
    pfx = arch

    eps = float(meta[f"{pfx}.attention.layer_norm_rms_epsilon"])
    is_swa_24 = [bool(x) for x in meta[f"{pfx}.attention.sliding_window_pattern"][:24]]
    block_sz = int(meta[f"{pfx}.attn_res.block_size"])
    swa_win = int(meta[f"{pfx}.attention.sliding_window"])
    qk_clip = float(meta[f"{pfx}.attention.qk_clip"])
    rel_clip = float(meta[f"{pfx}.attention.relative_clip"])
    n_floor = float(meta[f"{pfx}.attention.log_scale_floor"])
    alpha = float(meta[f"{pfx}.attention.log_scale_alpha"])
    topk = int(meta[f"{pfx}.expert_used_count"])
    route_scale = float(meta[f"{pfx}.expert_weights_scale"])
    situ_beta = float(meta[f"{pfx}.activation.situ_beta"])
    situ_lb = float(meta[f"{pfx}.activation.situ_linear_beta"])
    softcap = float(meta[f"{pfx}.final_logit_softcapping"])
    padded_vocab = int(meta[f"{pfx}.vocab_size"])
    unpadded_vocab = int(meta[f"{pfx}.vocab_size_unpadded"])
    hidden = int(meta[f"{pfx}.embedding_length"])
    head_dim = int(meta[f"{pfx}.attention.key_length"])
    n_heads = 24
    n_kv_heads = 8
    d_rel = int(meta[f"{pfx}.attention.relative_length"])
    rel_extent = int(meta[f"{pfx}.attention.relative_extent"])
    core_start = int(meta[f"{pfx}.loop.start" if is_mainline else f"{pfx}.loop.core_start"])
    core_end = int(meta[f"{pfx}.loop.end" if is_mainline else f"{pfx}.loop.core_end"])
    n_passes = int(meta[f"{pfx}.loop.count" if is_mainline else f"{pfx}.num_loops"])
    context_len = int(meta[f"{pfx}.context_length"])

    small_meta_path = out_dir / "gguf_small_weights_meta.json"
    inits: dict[str, TensorProto] = {}

    def reg_gguf(onnx_name: str, gguf_name: str) -> dict[str, Any]:
        ti = gr.tensors[gguf_name]
        if onnx_name not in inits:
            inits[onnx_name] = make_ext_init(
                onnx_name,
                gguf_filename,
                ti["data_offset"],
                ti["n_bytes"],
                TensorProto.UINT8,
                ti["onnx_u8_shape"],
            )
        return ti

    emb_ti = reg_gguf("model.embed_tokens.weight", "token_embd.weight")
    lm_ti = gr.tensors["output.weight"]
    inits["lm_head.gguf_weight"] = make_ext_init(
        "lm_head.gguf_weight",
        gguf_filename,
        lm_ti["data_offset"],
        unpadded_vocab * int(lm_ti["row_bytes"]),
        TensorProto.UINT8,
        [unpadded_vocab, int(lm_ti["row_bytes"])],
    )

    if reuse_small_weights and small_meta_path.is_file():
        for desc in json.loads(small_meta_path.read_text(encoding="utf-8")):
            inits[desc["name"]] = make_ext_init(
                desc["name"],
                desc["data_file"],
                int(desc["offset"]),
                int(desc["length"]),
                int(desc["data_type"]),
                list(desc["shape"]),
            )
    else:
        blob = ExternalBlobWriter(out_dir, "gguf_small_weights.data")
        small_descs: list[dict[str, Any]] = []

        def reg_f32(onnx_name: str, arr: np.ndarray) -> str:
            if onnx_name not in inits:
                tp = blob.write_f32(arr, onnx_name)
                inits[onnx_name] = tp
                small_descs.append(_shared_init_descriptor(tp))
            return onnx_name

        def reg_bf16(onnx_name: str, arr_f32: np.ndarray) -> str:
            if onnx_name not in inits:
                tp = blob.write_bf16(arr_f32, onnx_name)
                inits[onnx_name] = tp
                small_descs.append(_shared_init_descriptor(tp))
            return onnx_name

        reg_bf16("model.embed_norm.weight", gr.dequant("token_embd_norm.weight", device).cpu().numpy())

        out_q_arr = gr.dequant("output_res_query.weight", device).cpu().numpy().reshape(1, hidden)
        out_norm_arr = gr.dequant("output_norm.weight", device).cpu().numpy().reshape(1, hidden)
        reg_f32("model.output_res_query.weight", out_q_arr)
        reg_f32("model.output_norm.weight", out_norm_arr)

        cp_q = None
        cp_kv = None
        if not is_mainline:
            cp_q = gr.dequant("loop_res_query.weight", device).cpu().numpy()  # [24, 2304]
            cp_kv = gr.dequant("loop_kv_res_query.weight", device).cpu().numpy()

        for ip in range(24):
            bp = f"blk.{ip}"
            is_swa = is_swa_24[ip]

            # Attention projections (direct GGUF)
            reg_gguf(f"phys.{ip}.wq", f"{bp}.attn_q.weight")
            reg_gguf(f"phys.{ip}.wk", f"{bp}.attn_k.weight")
            reg_gguf(f"phys.{ip}.wv", f"{bp}.attn_v.weight")
            reg_gguf(f"phys.{ip}.wr", f"{bp}.attn_rel.weight")
            reg_gguf(f"phys.{ip}.wgate", f"{bp}.attn_gate.weight")
            reg_gguf(f"phys.{ip}.wsink", f"{bp}.attn_sink_proj.weight")
            reg_gguf(f"phys.{ip}.wo", f"{bp}.attn_output.weight")

            # MoE experts (direct GGUF, fused gate_up)
            reg_gguf(f"phys.{ip}.moe_gate_up", f"{bp}.ffn_gate_up_exps.weight")
            reg_gguf(f"phys.{ip}.moe_down", f"{bp}.ffn_down_exps.weight")
            if f"{bp}.ffn_gate_up_exps.scale" in gr.tensors:
                reg_f32(f"phys.{ip}.moe_gate_up_scale", gr.dequant(f"{bp}.ffn_gate_up_exps.scale", device).cpu().numpy())
                reg_f32(f"phys.{ip}.moe_down_scale", gr.dequant(f"{bp}.ffn_down_exps.scale", device).cpu().numpy())

            # Router [n_experts, hidden] BF16 packed as UINT8 [n_experts, hidden * 2] + bias [n_experts] FP32
            router_w_u16 = f32_to_bf16_u16(gr.dequant(f"{bp}.ffn_gate_inp.weight", device).cpu().numpy())  # [128, 2304]
            rw_tp = blob.write_raw(
                router_w_u16.tobytes(),
                TensorProto.UINT8,
                [int(router_w_u16.shape[0]), int(router_w_u16.shape[1]) * 2],
                f"phys.{ip}.router_w",
            )
            inits[f"phys.{ip}.router_w"] = rw_tp
            small_descs.append(_shared_init_descriptor(rw_tp))
            reg_f32(f"phys.{ip}.router_bias", gr.dequant(f"{bp}.exp_probs_b.bias", device).cpu().numpy())

            # AttnRes queries & norms
            in_core = core_start <= ip < core_end
            if ip > 0:
                aq = gr.dequant(f"{bp}.attn_res_query.weight", device).cpu().numpy().reshape(-1, hidden)
                reg_f32(f"phys.{ip}.attn_res_q", aq)
            mq = gr.dequant(f"{bp}.ffn_res_query.weight", device).cpu().numpy().reshape(1, hidden)
            reg_f32(f"phys.{ip}.ffn_res_q", mq)
            ffn_nw = gr.dequant(f"{bp}.ffn_norm.weight", device).cpu().numpy().reshape(1, hidden)
            reg_f32(f"phys.{ip}.ffn_norm_2d", ffn_nw)
            if in_core:
                reg_f32(f"phys.{ip}.ffn_norm_1d", ffn_nw.reshape(hidden))

            if is_swa:
                anw = gr.dequant(f"{bp}.attn_norm.weight", device).cpu().numpy()
                if ip == 0:
                    reg_bf16(f"phys.{ip}.attn_norm_bf16", anw.reshape(hidden))
                else:
                    reg_f32(f"phys.{ip}.attn_norm_2d", anw.reshape(1, hidden))
                if in_core:
                    reg_f32(f"phys.{ip}.attn_norm_1d", anw.reshape(hidden))
            else:
                qn = gr.dequant(f"{bp}.attn_q_inp_norm.weight", device).cpu().numpy().reshape(hidden)
                kn = gr.dequant(f"{bp}.attn_k_inp_norm.weight", device).cpu().numpy().reshape(hidden)
                vn = gr.dequant(f"{bp}.attn_v_inp_norm.weight", device).cpu().numpy().reshape(hidden)
                reg_f32(f"phys.{ip}.qkv_norm_2d", np.stack([qn, kn, vn], axis=0))
                if in_core:
                    reg_f32(f"phys.{ip}.q_norm_1d", qn)
                    reg_f32(f"phys.{ip}.k_norm_1d", kn)
                    reg_f32(f"phys.{ip}.v_norm_1d", vn)

                # Dynamic conv tap projections: [32, 2304] BF16 each (fused into InklingAttnProj!)
                kp = gr.dequant(f"{bp}.attn_k_conv_proj.weight", device).cpu().numpy()
                vp = gr.dequant(f"{bp}.attn_v_conv_proj.weight", device).cpu().numpy()
                reg_bf16(f"phys.{ip}.k_conv_proj", kp)
                reg_bf16(f"phys.{ip}.v_conv_proj", vp)

            # Short conv static weights: KV merged [2048, 1, 4], attn_post [2304, 1, 4], ffn_post [2304, 1, 4]
            kw = gr.dequant(f"{bp}.attn_k_conv.weight", device).cpu().numpy()  # [1024, 4]
            vw = gr.dequant(f"{bp}.attn_v_conv.weight", device).cpu().numpy()  # [1024, 4]
            reg_f32(f"phys.{ip}.kv_conv_w", np.concatenate([kw, vw], axis=0).reshape(-1, 1, 4))
            reg_f32(f"phys.{ip}.attn_post_conv_w", gr.dequant(f"{bp}.attn_post_conv.weight", device).cpu().numpy().reshape(-1, 1, 4))
            reg_f32(f"phys.{ip}.ffn_post_conv_w", gr.dequant(f"{bp}.ffn_post_conv.weight", device).cpu().numpy().reshape(-1, 1, 4))

            # Q/R L2-clip scales & relative bias [16, 1024]
            reg_f32(f"phys.{ip}.q_clip_scale", gr.dequant(f"{bp}.attn_q_clip.weight", device).cpu().numpy())
            reg_f32(f"phys.{ip}.r_clip_scale", gr.dequant(f"{bp}.attn_rel_clip.weight", device).cpu().numpy())
            rel_b = gr.dequant(f"{bp}.attn_rel_bias.weight", device).cpu().numpy().T.copy()  # [16, 1024]
            reg_f32(f"phys.{ip}.rel_bias", rel_b)

            # Loop controllers for core layers 6..17
            if core_start <= ip < core_end:
                ci = ip - core_start
                if is_mainline:
                    mq4 = gr.dequant(f"{bp}.loop_msg_query.weight", device).cpu().numpy()  # [4, 2304]
                    cnames = ("q_ctrl", "k_ctrl", "v_ctrl", "ffn_ctrl")
                else:
                    assert cp_q is not None and cp_kv is not None
                    mq4 = np.stack([cp_q[2 * ci], cp_kv[2 * ci], cp_kv[2 * ci + 1], cp_q[2 * ci + 1]], axis=0)
                    cnames = ("attn", "k", "v", "mlp")
                reg_f32(f"phys.{ip}.loop_msg_q", mq4)
                for c_idx, cn in enumerate(cnames):
                    wd = gr.dequant(f"{bp}.loop_{cn}_down.weight", device).cpu().numpy().T  # [4608, 64]
                    wg = gr.dequant(f"{bp}.loop_{cn}_gain.weight", device).cpu().numpy().T  # [64, 2304]
                    wf = gr.dequant(f"{bp}.loop_{cn}_forget.weight", device).cpu().numpy().T  # [64, 2304]
                    reg_bf16(f"phys.{ip}.ctrl.{c_idx}.w_down", wd)
                    reg_bf16(f"phys.{ip}.ctrl.{c_idx}.w_gf", np.concatenate([wg, wf], axis=1))  # [64, 4608]

        blob.close()
        small_meta_path.write_text(json.dumps(small_descs, indent=2) + "\n", encoding="utf-8")

    if reuse_small_weights:
        for ip in range(24):
            bp = f"blk.{ip}"
            reg_gguf(f"phys.{ip}.wq", f"{bp}.attn_q.weight")
            reg_gguf(f"phys.{ip}.wk", f"{bp}.attn_k.weight")
            reg_gguf(f"phys.{ip}.wv", f"{bp}.attn_v.weight")
            reg_gguf(f"phys.{ip}.wr", f"{bp}.attn_rel.weight")
            reg_gguf(f"phys.{ip}.wgate", f"{bp}.attn_gate.weight")
            reg_gguf(f"phys.{ip}.wsink", f"{bp}.attn_sink_proj.weight")
            reg_gguf(f"phys.{ip}.wo", f"{bp}.attn_output.weight")
            reg_gguf(f"phys.{ip}.moe_gate_up", f"{bp}.ffn_gate_up_exps.weight")
            reg_gguf(f"phys.{ip}.moe_down", f"{bp}.ffn_down_exps.weight")

    use_int8_kv = kv_scales is not None
    if use_int8_kv:
        ks_list = kv_scales["scales"]["k_scales"]
        vs_list = kv_scales["scales"]["v_scales"]
        assert len(ks_list) == 48 and len(vs_list) == 48
        for v in range(48):
            ks_arr = np.asarray(ks_list[v], dtype=np.float32).reshape(n_kv_heads, 1, head_dim)
            vs_arr = np.asarray(vs_list[v], dtype=np.float32).reshape(n_kv_heads, 1, head_dim)
            inits[f"visit.{v}.k_scale"] = numpy_helper.from_array(ks_arr, f"visit.{v}.k_scale")
            inits[f"visit.{v}.v_scale"] = numpy_helper.from_array(vs_arr, f"visit.{v}.v_scale")

    nodes: list[onnx.NodeProto] = []
    swa_visits: list[int] = []

    # 0. Embedding + RMSNorm
    if cpu_embed:
        emb_src = "inputs_embeds"
    else:
        emb_src = "embed.raw"
        nodes.append(
            helper.make_node(
                "GatherPacked",
                ["model.embed_tokens.weight", "input_ids"],
                [emb_src],
                name="/embed/GatherPacked",
                domain="com.microsoft",
                K=hidden,
                packed_type=int(emb_ti["ggml_type"]),
                output_dtype=int(TensorProto.BFLOAT16),
            )
        )
    nodes.append(
        helper.make_node(
            "SimplifiedLayerNormalization",
            [emb_src, "model.embed_norm.weight"],
            ["embed.normed"],
            name="/embed/RMSNorm",
            axis=-1,
            epsilon=eps,
            stash_type=1,
        )
    )

    aux_taps: list[str] = []

    def emit_visit(
        ip: int,
        visit: int,
        cur_in: str,
        blocks: list[str],
        msgs: list[str] | None,
    ) -> str:
        if visit in (5, 23, 41):
            aux_taps.append(cur_in)

        bp = f"blk.{ip}"
        vp = f"/v{visit}_p{ip}"
        is_swa = is_swa_24[ip]
        if is_swa:
            swa_visits.append(visit)

        inp_sa = cur_in

        # 1. Attention input mixing + optional loop controllers + input RMSNorms
        if ip == 0:
            assert msgs is None
            nodes.append(
                helper.make_node(
                    "SimplifiedLayerNormalization",
                    [cur_in, f"phys.{ip}.attn_norm_bf16"],
                    [f"{vp}/in_qkv"],
                    name=f"{vp}/attn_in_norm",
                    axis=-1,
                    epsilon=eps,
                    stash_type=1,
                )
            )
            in_q = in_k = in_v = f"{vp}/in_qkv"
        elif msgs is None:
            if is_swa:
                nodes.append(
                    helper.make_node(
                        "InklingAttnRes",
                        [f"phys.{ip}.attn_res_q", f"phys.{ip}.attn_norm_2d", *blocks, cur_in],
                        [f"{vp}/in_qkv"],
                        name=f"{vp}/attn_res",
                        domain="com.microsoft",
                        eps=eps,
                    )
                )
                in_q = in_k = in_v = f"{vp}/in_qkv"
            else:
                in_q, in_k, in_v = f"{vp}/in_q", f"{vp}/in_k", f"{vp}/in_v"
                nodes.append(
                    helper.make_node(
                        "InklingAttnRes",
                        [f"phys.{ip}.attn_res_q", f"phys.{ip}.qkv_norm_2d", *blocks, cur_in],
                        [in_q, in_k, in_v],
                        name=f"{vp}/attn_res",
                        domain="com.microsoft",
                        eps=eps,
                    )
                )
        else:
            if is_swa:
                mix0 = f"{vp}/mix_qkv"
                nodes.append(
                    helper.make_node(
                        "InklingAttnRes",
                        [f"phys.{ip}.attn_res_q", "", *blocks, cur_in],
                        [mix0],
                        name=f"{vp}/attn_res",
                        domain="com.microsoft",
                        eps=eps,
                    )
                )
                raw_ins = [mix0, mix0, mix0]
                norm_names = [f"phys.{ip}.attn_norm_1d"] * 3
            else:
                raw_ins = [f"{vp}/mix_q", f"{vp}/mix_k", f"{vp}/mix_v"]
                nodes.append(
                    helper.make_node(
                        "InklingAttnRes",
                        [f"phys.{ip}.attn_res_q", "", *blocks, cur_in],
                        raw_ins,
                        name=f"{vp}/attn_res",
                        domain="com.microsoft",
                        eps=eps,
                    )
                )
                norm_names = [f"phys.{ip}.q_norm_1d", f"phys.{ip}.k_norm_1d", f"phys.{ip}.v_norm_1d"]

            ctrl_outs = [f"{vp}/in_q", f"{vp}/in_k", f"{vp}/in_v"]
            for j in range(3):
                nodes.append(
                    helper.make_node(
                        "InklingLoopControl",
                        [
                            raw_ins[j],
                            msgs[j],
                            f"phys.{ip}.ctrl.{j}.w_down",
                            f"phys.{ip}.ctrl.{j}.w_gf",
                            norm_names[j],
                        ],
                        [ctrl_outs[j]],
                        name=f"{vp}/ctrl_{j}",
                        domain="com.microsoft",
                        eps=eps,
                    )
                )
            in_q, in_k, in_v = ctrl_outs

        # 2. Fused Q, K, V, R, Gate, Sink (+ optional K/V dynamic conv tap) projections
        def emit_mmp(a_t: str, w_init: str, gguf_key: str, out_t: str, tag: str) -> None:
            ti = gr.tensors[gguf_key]
            nodes.append(
                helper.make_node(
                    "MatMulPacked",
                    [a_t, w_init],
                    [out_t],
                    name=f"{vp}/{tag}/MatMulPacked",
                    domain="com.microsoft",
                    K=int(ti["dims"][0]),
                    N=int(ti["dims"][1]),
                    packed_type=int(ti["ggml_type"]),
                    activation_type="none",
                )
            )

        q_raw, kv_cat, r_raw, gate_raw, sink_raw = (
            f"{vp}/q_raw",
            f"{vp}/kv_raw_cat",
            f"{vp}/r_raw",
            f"{vp}/gate_raw",
            f"{vp}/sink_raw",
        )
        proj_inputs = [
            in_q,
            in_k,
            in_v,
            f"phys.{ip}.wq",
            f"phys.{ip}.wk",
            f"phys.{ip}.wv",
            f"phys.{ip}.wr",
            f"phys.{ip}.wgate",
            f"phys.{ip}.wsink",
        ]
        proj_outputs = [q_raw, kv_cat, r_raw, gate_raw, sink_raw]
        dyn_arg = ""
        num_dyn = 0
        if not is_swa:
            kvd_3d = f"{vp}/kvd_3d"
            proj_inputs.extend([f"phys.{ip}.k_conv_proj", f"phys.{ip}.v_conv_proj"])
            proj_outputs.append(kvd_3d)
            dyn_arg = kvd_3d
            num_dyn = 16

        nodes.append(
            helper.make_node(
                "InklingAttnProj",
                proj_inputs,
                proj_outputs,
                name=f"{vp}/InklingAttnProj",
                domain="com.microsoft",
                K=hidden,
                N_q=n_heads * head_dim,
                N_kv=n_kv_heads * head_dim,
                N_r=n_heads * d_rel,
                N_gate=n_heads * head_dim,
                N_sink=n_heads,
                wq_type=int(gr.tensors[f"{bp}.attn_q.weight"]["ggml_type"]),
                wk_type=int(gr.tensors[f"{bp}.attn_k.weight"]["ggml_type"]),
                wv_type=int(gr.tensors[f"{bp}.attn_v.weight"]["ggml_type"]),
                wr_type=int(gr.tensors[f"{bp}.attn_rel.weight"]["ggml_type"]),
                wgate_type=int(gr.tensors[f"{bp}.attn_gate.weight"]["ggml_type"]),
                wsink_type=int(gr.tensors[f"{bp}.attn_sink_proj.weight"]["ggml_type"]),
            )
        )

        # 3. Fused KV VarlenCausalConvWithState (packed [T, 2048] K+V)
        kv_conv, kv_st, kv_upd = f"{vp}/kv_conv", f"{vp}/kv_st", f"{vp}/kv_upd"
        kv_conv_inputs = [
            kv_cat,
            f"phys.{ip}.kv_conv_w",
            "cumulative_sequence_lengths",
            "",
            f"past.{visit}.conv",
            "state_update_capture_count",
        ]
        kv_conv_kwargs: dict[str, Any] = {
            "activation": "none",
            "dilation": 1,
            "state_update_capacity": STATE_UPDATE_CAPACITY,
            "skip_connection": 1,
            "output_scale": (1.0 / 3.0) if num_dyn > 0 else float(1.0 / math.sqrt(5.0)),
            "state_slice_offset": 0,
            "total_state_channels": CONV_TOTAL_CHANNELS,
        }
        if num_dyn > 0:
            kv_conv_inputs.append(dyn_arg)
            kv_conv_kwargs["group_size"] = (2 * n_kv_heads * head_dim) // num_dyn
            kv_conv_kwargs["delta_offset"] = 0
            kv_conv_kwargs["delta_layout"] = "group_major"
        nodes.append(
            helper.make_node(
                "VarlenCausalConvWithState",
                kv_conv_inputs,
                [kv_conv, kv_st, kv_upd],
                name=f"{vp}/kv_sconv",
                domain="com.microsoft",
                **kv_conv_kwargs,
            )
        )

        # 4. Extended PagedAttention (packed KV, 2D head_sink, inline rel_query/rel_bias, output_gate, Q/K/R L2-clip, V-RMSNorm)
        attn_val = f"{vp}/attn_val"
        bt_input = "block_table_windowed" if is_swa else "block_table"
        attn_inputs = [
            q_raw,
            kv_conv,
            "",
            f"past_key_values.{visit}.key",
            f"past_key_values.{visit}.value",
            "cumulative_sequence_lengths",
            "past_sequence_lengths",
            bt_input,
            "",
            "",
            "",
            sink_raw,
            "",
            "",
            f"visit.{visit}.k_scale" if use_int8_kv else "",
            f"visit.{visit}.v_scale" if use_int8_kv else "",
            "attention_metadata",
            r_raw,
            f"phys.{ip}.rel_bias",
            gate_raw,
            f"phys.{ip}.q_clip_scale",
            f"phys.{ip}.r_clip_scale",
        ]
        if not is_swa:
            attn_inputs.append("position_ids")
        nodes.append(
            helper.make_node(
                "PagedAttention",
                attn_inputs,
                [attn_val, f"present.{visit}.key", f"present.{visit}.value"],
                name=f"{vp}/PagedAttention",
                domain="com.microsoft",
                num_heads=n_heads,
                kv_num_heads=n_kv_heads,
                local_window_size=swa_win if is_swa else -1,
                is_causal=1,
                do_rotary=0,
                qk_norm_epsilon=eps,
                k_quant_type="PER_CHANNEL" if use_int8_kv else "NONE",
                v_quant_type="PER_CHANNEL" if use_int8_kv else "NONE",
                qk_clip=qk_clip,
                rel_clip=rel_clip,
                v_rms_norm=1,
                log_scale_floor=0.0 if is_swa else n_floor,
                log_scale_alpha=0.0 if is_swa else alpha,
            )
        )

        # 5. Output projection + attn_post VarlenCausalConvWithState (+ residual when ip % block_sz != 0)
        attn_proj = f"{vp}/attn_proj"
        emit_mmp(attn_val, f"phys.{ip}.wo", f"{bp}.attn_output.weight", attn_proj, "wo")

        first_in_blk = (ip % block_sz) == 0
        if first_in_blk:
            blocks.append(inp_sa)
        cur_mid, attn_st, attn_upd = f"{vp}/cur_mid", f"{vp}/attn_st", f"{vp}/attn_upd"
        nodes.append(
            helper.make_node(
                "VarlenCausalConvWithState",
                [
                    attn_proj,
                    f"phys.{ip}.attn_post_conv_w",
                    "cumulative_sequence_lengths",
                    "",
                    f"past.{visit}.conv",
                    "state_update_capture_count",
                    "",
                    "",
                    "" if first_in_blk else inp_sa,
                    kv_st,
                    kv_upd,
                ],
                [cur_mid, attn_st, attn_upd],
                name=f"{vp}/attn_post_sconv",
                domain="com.microsoft",
                activation="none",
                dilation=1,
                state_update_capacity=STATE_UPDATE_CAPACITY,
                skip_connection=1,
                output_scale=float(1.0 / math.sqrt(5.0)),
                state_slice_offset=2048,
                total_state_channels=CONV_TOTAL_CHANNELS,
            )
        )

        # 6. MLP AttnRes + optional loop controller + MoEPacked (SITU + sigmoid router) + ffn_post_conv state commit
        ffn_inp = cur_mid
        if msgs is None:
            cur_m = f"{vp}/cur_m"
            nodes.append(
                helper.make_node(
                    "InklingAttnRes",
                    [f"phys.{ip}.ffn_res_q", f"phys.{ip}.ffn_norm_2d", *blocks, cur_mid],
                    [cur_m],
                    name=f"{vp}/ffn_res",
                    domain="com.microsoft",
                    eps=eps,
                )
            )
        else:
            mix_m = f"{vp}/mix_m"
            cur_m = f"{vp}/cur_m"
            nodes.append(
                helper.make_node(
                    "InklingAttnRes",
                    [f"phys.{ip}.ffn_res_q", "", *blocks, cur_mid],
                    [mix_m],
                    name=f"{vp}/ffn_res",
                    domain="com.microsoft",
                    eps=eps,
                )
            )
            nodes.append(
                helper.make_node(
                    "InklingLoopControl",
                    [
                        mix_m,
                        msgs[3],
                        f"phys.{ip}.ctrl.3.w_down",
                        f"phys.{ip}.ctrl.3.w_gf",
                        f"phys.{ip}.ffn_norm_1d",
                    ],
                    [cur_m],
                    name=f"{vp}/ctrl_3",
                    domain="com.microsoft",
                    eps=eps,
                )
            )

        router_logits = f"{vp}/router_logits"
        nodes.append(
            helper.make_node(
                "MatMulPacked",
                [cur_m, f"phys.{ip}.router_w"],
                [router_logits],
                name=f"{vp}/router_mm",
                domain="com.microsoft",
                K=hidden,
                N=int(gr.tensors[f"{bp}.ffn_gate_inp.weight"]["dims"][1]),
                packed_type=30,
                activation_type="none",
                output_dtype=int(TensorProto.FLOAT),
            )
        )

        gu_ti = gr.tensors[f"{bp}.ffn_gate_up_exps.weight"]
        dn_ti = gr.tensors[f"{bp}.ffn_down_exps.weight"]
        has_scales = f"{bp}.ffn_gate_up_exps.scale" in gr.tensors
        moe_out = f"{vp}/moe_out"
        nodes.append(
            helper.make_node(
                "MoEPacked",
                [
                    cur_m,
                    router_logits,
                    f"phys.{ip}.moe_gate_up",
                    "",
                    f"phys.{ip}.moe_down",
                    "",
                    f"phys.{ip}.moe_gate_up_scale" if has_scales else "",
                    f"phys.{ip}.moe_down_scale" if has_scales else "",
                    f"phys.{ip}.router_bias",
                ],
                [moe_out],
                name=f"{vp}/MoEPacked",
                domain="com.microsoft",
                k=topk,
                normalize_routing_weights=1,
                routed_scaling_factor=route_scale,
                routing_epsilon=1e-20,
                activation_type="situ",
                routing_type="sigmoid",
                situ_beta=situ_beta,
                situ_linear_beta=situ_lb,
                gate_type=int(gu_ti["ggml_type"]),
                up_type=int(gu_ti["ggml_type"]),
                down_type=int(dn_ti["ggml_type"]),
            )
        )

        cur_out = f"{vp}/out"
        nodes.append(
            helper.make_node(
                "VarlenCausalConvWithState",
                [
                    moe_out,
                    f"phys.{ip}.ffn_post_conv_w",
                    "cumulative_sequence_lengths",
                    "",
                    f"past.{visit}.conv",
                    "state_update_capture_count",
                    "",
                    "",
                    ffn_inp,
                    attn_st,
                    attn_upd,
                ],
                [cur_out, f"present.{visit}.conv", f"state_update.{visit}.conv_value"],
                name=f"{vp}/ffn_post_sconv_commit",
                domain="com.microsoft",
                activation="none",
                dilation=1,
                state_update_capacity=STATE_UPDATE_CAPACITY,
                skip_connection=1,
                output_scale=float(1.0 / math.sqrt(5.0)),
                state_slice_offset=4352,
                total_state_channels=CONV_TOTAL_CHANNELS,
            )
        )
        return cur_out

    # Unroll 48 visits matching Inkling2Loop execution
    cur = "embed.normed"
    blocks_list: list[str] = []
    visit_idx = 0
    for ip in range(0, core_start):
        cur = emit_visit(ip, visit_idx, cur, blocks_list, None)
        visit_idx += 1

    prelude = cur
    prelude_blocks = list(blocks_list)
    for p_idx in range(n_passes):
        bank: list[str] = []
        bank_out: str | None = None
        if p_idx > 0:
            bank = list(blocks_list[len(prelude_blocks) + 1 :])
            bank_out = cur
            cur = prelude
            blocks_list = list(prelude_blocks)
        for ip in range(core_start, core_end):
            msgs_4: list[str] | None = None
            if p_idx > 0:
                assert bank_out is not None
                msgs_4 = [f"/loop_p{p_idx}_ip{ip}/msg_{c}" for c in range(4)]
                nodes.append(
                    helper.make_node(
                        "InklingAttnRes",
                        [f"phys.{ip}.loop_msg_q", "", *bank, bank_out],
                        msgs_4,
                        name=f"/loop_p{p_idx}_ip{ip}/msg_mix",
                        domain="com.microsoft",
                        eps=eps,
                    )
                )
            cur = emit_visit(ip, visit_idx, cur, blocks_list, msgs_4)
            visit_idx += 1

    for ip in range(core_end, 24):
        cur = emit_visit(ip, visit_idx, cur, blocks_list, None)
        visit_idx += 1

    assert visit_idx == 48

    # Final output AttnRes + RMSNorm
    nodes.append(
        helper.make_node(
            "InklingAttnRes",
            ["model.output_res_query.weight", "model.output_norm.weight", *blocks_list, cur],
            ["final.hidden"],
            name="/output/attn_res_norm",
            domain="com.microsoft",
            eps=eps,
        )
    )
    aux_taps.append("final.hidden")
    assert len(aux_taps) == 4
    nodes.append(helper.make_node("Concat", aux_taps, ["aux_hidden_states"], name="/output/aux_concat", axis=-1))

    # Selected LM head + fused Tensor-Core MatMulPacked unpadded vocab & tanh softcap
    nodes.append(
        helper.make_node("Gather", ["final.hidden", "logits_indices"], ["final.selected"], name="/lm_head/Gather", axis=0)
    )
    nodes.append(
        helper.make_node(
            "MatMulPacked",
            ["final.selected", "lm_head.gguf_weight"],
            ["logits"],
            name="/lm_head/MatMulPacked",
            domain="com.microsoft",
            K=hidden,
            N=unpadded_vocab,
            packed_type=int(lm_ti["ggml_type"]),
            activation_type="softcap",
            softcap=softcap,
            output_dtype=int(TensorProto.FLOAT),
        )
    )

    first_token_vi = (
        helper.make_tensor_value_info("inputs_embeds", TensorProto.BFLOAT16, ["num_tokens", hidden])
        if cpu_embed
        else helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["num_tokens"])
    )
    graph_inputs = [
        first_token_vi,
        helper.make_tensor_value_info("position_ids", TensorProto.INT64, ["num_tokens"]),
        helper.make_tensor_value_info("cumulative_sequence_lengths", TensorProto.INT32, ["batch_size_plus_1"]),
        helper.make_tensor_value_info("past_sequence_lengths", TensorProto.INT32, ["batch_size"]),
        helper.make_tensor_value_info("block_table", TensorProto.INT32, ["batch_size", "max_blocks"]),
        helper.make_tensor_value_info("block_table_windowed", TensorProto.INT32, ["batch_size", "max_blocks"]),
        helper.make_tensor_value_info("attention_metadata", TensorProto.INT32, [3]),
        helper.make_tensor_value_info("logits_indices", TensorProto.INT32, ["num_logits"]),
        helper.make_tensor_value_info("state_update_capture_count", TensorProto.INT32, ["batch_size"]),
    ]
    graph_outputs = [
        helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["num_logits", unpadded_vocab]),
        helper.make_tensor_value_info("aux_hidden_states", TensorProto.BFLOAT16, ["num_tokens", 4 * hidden]),
    ]
    if kv_mode == "fp16":
        kv_elem_type = TensorProto.FLOAT16
    elif use_int8_kv or kv_mode == "int8":
        kv_elem_type = TensorProto.INT8
    else:
        kv_elem_type = TensorProto.BFLOAT16
    for v in range(48):
        graph_inputs.append(
            helper.make_tensor_value_info(
                f"past_key_values.{v}.key", kv_elem_type, ["num_blocks", PAGED_BLOCK_SIZE, n_kv_heads, head_dim]
            )
        )
        graph_inputs.append(
            helper.make_tensor_value_info(
                f"past_key_values.{v}.value", kv_elem_type, ["num_blocks", PAGED_BLOCK_SIZE, n_kv_heads, head_dim]
            )
        )
        graph_outputs.append(
            helper.make_tensor_value_info(
                f"present.{v}.key", kv_elem_type, ["num_blocks", PAGED_BLOCK_SIZE, n_kv_heads, head_dim]
            )
        )
        graph_outputs.append(
            helper.make_tensor_value_info(
                f"present.{v}.value", kv_elem_type, ["num_blocks", PAGED_BLOCK_SIZE, n_kv_heads, head_dim]
            )
        )
    for v in range(48):
        graph_inputs.append(
            helper.make_tensor_value_info(f"past.{v}.conv", TensorProto.BFLOAT16, ["batch_size", CONV_TOTAL_CHANNELS, 3])
        )
        graph_outputs.append(
            helper.make_tensor_value_info(
                f"present.{v}.conv", TensorProto.BFLOAT16, ["batch_size", CONV_TOTAL_CHANNELS, 3]
            )
        )
        graph_outputs.append(
            helper.make_tensor_value_info(
                f"state_update.{v}.conv_value",
                TensorProto.BFLOAT16,
                ["batch_size", STATE_UPDATE_CAPACITY, CONV_TOTAL_CHANNELS],
            )
        )

    used_inits = {inp for n in nodes for inp in n.input if inp}
    known_names = {vi.name for vi in graph_inputs} | {o for n in nodes for o in n.output if o} | set(inits)
    missing_names = used_inits - known_names
    if missing_names:
        raise RuntimeError(f"Unbound ONNX tensor inputs in target graph: {sorted(missing_names)}")
    kept_inits = [tp for k, tp in inits.items() if k in used_inits]

    graph = helper.make_graph(nodes, "inkling2_loop_gguf", graph_inputs, graph_outputs, kept_inits)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
    )
    onnx.save(model, str(out_dir / out_filename))

    shared_inits = {
        "model.embed_tokens.weight": inits["model.embed_tokens.weight"],
        "lm_head.gguf_weight": inits["lm_head.gguf_weight"],
    }
    info = {
        "hidden_size": hidden,
        "head_dim": head_dim,
        "num_heads": n_heads,
        "num_kv_heads": n_kv_heads,
        "padded_vocab": padded_vocab,
        "unpadded_vocab": unpadded_vocab,
        "sliding_window": swa_win,
        "context_length": context_len,
        "eps": eps,
        "softcap": softcap,
        "emb_ggml_type": int(emb_ti["ggml_type"]),
        "emb_n_bytes": int(emb_ti["n_bytes"]),
        "lm_ggml_type": int(lm_ti["ggml_type"]),
        "emb_ti": emb_ti,
    }
    return shared_inits, swa_visits, info


def validate_dspark_shortlist_request(dspark_gguf: Path, shortlist_vocab: int, tokenizer_dir: Path) -> None:
    if shortlist_vocab < 0 or shortlist_vocab % 64:
        raise ValueError("dspark_shortlist_vocab must be 0 or a positive multiple of 64")
    if shortlist_vocab:
        with MmapGgufReader(dspark_gguf) as reader:
            unpadded_vocab = int(reader.metadata["dflash.vocab_size_unpadded"])
        if shortlist_vocab >= unpadded_vocab:
            raise ValueError(f"dspark_shortlist_vocab ({shortlist_vocab}) must be smaller than {unpadded_vocab}")
        build_dspark_shortlist_vocab_map(tokenizer_dir, unpadded_vocab, shortlist_vocab)


def build_dspark_shortlist_vocab_map(
    tokenizer_dir: Path,
    unpadded_vocab: int = 200058,
    shortlist_size: int = 65536,
) -> np.ndarray:
    """Select ascending token IDs including all special tokens and prioritizing SuperBPE stage heads."""
    if shortlist_size <= 0 or shortlist_size >= unpadded_vocab:
        raise ValueError(f"shortlist_size ({shortlist_size}) must satisfy 0 < shortlist_size < {unpadded_vocab}")
    if shortlist_size % 64 != 0:
        raise ValueError(f"shortlist_size ({shortlist_size}) must be a multiple of 64")
    tok_json = tokenizer_dir / "tokenizer.json"
    id_to_str: dict[int, str] = {}
    special_ids: set[int] = set(range(max(0, unpadded_vocab - 64), unpadded_vocab))
    if tok_json.is_file():
        doc = json.loads(tok_json.read_text(encoding="utf-8"))
        for s_tok, tid in (doc.get("model", {}).get("vocab") or {}).items():
            if isinstance(tid, int) and 0 <= tid < unpadded_vocab:
                id_to_str[tid] = s_tok
        for added in doc.get("added_tokens") or []:
            tid = added.get("id")
            if isinstance(tid, int) and 0 <= tid < unpadded_vocab:
                special_ids.add(tid)
    if len(special_ids) > shortlist_size:
        raise ValueError(f"shortlist_size ({shortlist_size}) cannot include all {len(special_ids)} special token IDs")

    # Inkling-2-Mini's 200K SuperBPE vocabulary has multi-stage merge resets at 0, 30K, 68K, 145K, 149.86K (leading
    # whitespace SuperBPE), and 196.97K (leading whitespace + punctuation). For smaller custom vocabularies, detect
    # stage resets where a single-character token follows a sustained run of multi-character merges.
    import bisect

    if unpadded_vocab >= 200000:
        stage_starts = (0, 30000, 68000, 145000, 149858, 196970)
    else:
        stage_list = [0]
        run_multi = 0
        for tid in range(1, unpadded_vocab):
            s = id_to_str.get(tid, "")
            s_stripped = s.lstrip(" \u0120")
            if len(s_stripped) <= 1 and run_multi >= 16:
                stage_list.append(tid)
                run_multi = 0
            elif len(s_stripped) >= 2:
                run_multi += 1
        stage_starts = tuple(stage_list)
    head_guard = min(512, max(16, shortlist_size // 64))

    def _priority(tid: int) -> tuple[int, float, int]:
        if tid in special_ids:
            return (0, float(tid), tid)
        if tid < head_guard:
            return (1, float(tid), tid)
        s = id_to_str.get(tid, "")
        st = stage_starts[bisect.bisect_right(stage_starts, tid) - 1]
        local_rank = tid - st
        is_ascii = s.isascii()
        in_super = tid >= 145000 or s.startswith((" ", "\u0120"))
        score = local_rank * (0.55 if in_super else 1.0) + len(s) * 400.0 + (0.0 if is_ascii else 3500.0)
        return (2, score, tid)

    ranked = sorted(range(unpadded_vocab), key=_priority)[:shortlist_size]
    return np.sort(np.asarray(ranked, dtype=np.int32))


def build_dspark_onnx(
    target_gr: MmapGgufReader,
    dspark_gr: MmapGgufReader,
    dspark_filename: str,
    shared_inits: dict[str, TensorProto],
    target_info: dict[str, Any],
    out_dir: Path,
    device: torch.device,
    *,
    cpu_embed: bool = False,
    rope_max_positions: int = 262400,
    top_k: int = 16,
    shortlist_vocab: int = 0,
) -> dict[str, Any]:
    """Build `dspark.onnx` + `dspark.onnx.data` sharing target embedding and (unless shortlisted) LM head."""
    dmeta = dspark_gr.metadata
    hidden = int(dmeta["dflash.embedding_length"])
    n_layers = int(dmeta["dflash.block_count"])  # 3
    n_heads = int(dmeta["dflash.attention.head_count"])  # 24
    n_kv = int(dmeta["dflash.attention.head_count_kv"])  # 8
    head_dim = int(dmeta["dflash.attention.key_length"])  # 128
    inter = int(dmeta["dflash.feed_forward_length"])  # 9216
    block_sz = int(dmeta["dflash.block_size"])  # 8
    n_spec = block_sz - 1  # 7
    rank = int(dmeta["dflash.dspark.markov_rank"])  # 256
    eps = float(dmeta["dflash.attention.layer_norm_rms_epsilon"])
    swa_win = int(dmeta["dflash.attention.sliding_window"])  # 1024
    swa_pat = [bool(x) for x in dmeta["dflash.attention.sliding_window_pattern"]]
    rope_theta = float(dmeta["dflash.rope.freq_base"])
    softcap = float(dmeta["dflash.final_logit_softcapping"])
    padded_vocab = int(dmeta["dflash.vocab_size"])
    unpadded_vocab = int(dmeta["dflash.vocab_size_unpadded"])
    use_shortlist = shortlist_vocab != 0
    eff_vocab = shortlist_vocab if use_shortlist else unpadded_vocab
    vocab_map = build_dspark_shortlist_vocab_map(out_dir, unpadded_vocab, shortlist_vocab) if use_shortlist else None

    blob = ExternalBlobWriter(out_dir, "dspark.onnx.data")
    inits: dict[str, TensorProto] = {
        "model.embed_tokens.weight": shared_inits["model.embed_tokens.weight"],
    }
    lm_weight_name = "lm_head.gguf_weight"
    if not use_shortlist:
        inits[lm_weight_name] = shared_inits["lm_head.gguf_weight"]

    def reg_dspark_gguf(onnx_name: str, gguf_name: str) -> dict[str, Any]:
        ti = dspark_gr.tensors[gguf_name]
        inits[onnx_name] = make_ext_init(
            onnx_name,
            dspark_filename,
            ti["data_offset"],
            ti["n_bytes"],
            TensorProto.UINT8,
            ti["onnx_u8_shape"],
        )
        return ti

    # RoPE cos/sin caches [rope_max_positions, head_dim / 2] BF16
    inv_freq = 1.0 / (rope_theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    pos = np.arange(rope_max_positions, dtype=np.float64)[:, None]
    freqs = pos * inv_freq[None, :]
    inits["dspark.cos_cache"] = blob.write_bf16(np.cos(freqs).astype(np.float32), "dspark.cos_cache")
    inits["dspark.sin_cache"] = blob.write_bf16(np.sin(freqs).astype(np.float32), "dspark.sin_cache")

    # Target embed_norm + DSpark mask_embd & fuse_alpha [4, 4]
    emb_norm = target_gr.dequant("token_embd_norm.weight", device).cpu().numpy()
    inits["dspark.embed_norm.weight"] = blob.write_bf16(emb_norm, "dspark.embed_norm.weight")
    mask_emb = dspark_gr.dequant("mask_embd.weight", device).cpu().numpy().reshape(1, 1, hidden)
    inits["dspark.mask_embd"] = blob.write_bf16(mask_emb, "dspark.mask_embd")

    fuse_w = dspark_gr.dequant("dspark_fuse.weight", device).float()  # [4, 4]
    fuse_alpha = torch.softmax(fuse_w, dim=-1).cpu().numpy().astype(np.float32)  # [4, 4]
    inits["dspark.fuse_alpha_4x4"] = blob.write_f32(fuse_alpha, "dspark.fuse_alpha_4x4")

    dflare_norms_4 = np.stack(
        [
            *[dspark_gr.dequant(f"blk.{i}.dflare_norm.weight", device).cpu().numpy() for i in range(n_layers)],
            dspark_gr.dequant("dspark_norm.weight", device).cpu().numpy(),
        ],
        axis=0,
    ).astype(np.float32)
    inits["dspark.dflare_norms_4"] = blob.write_f32(dflare_norms_4, "dspark.dflare_norms_4")

    inits["dspark.output_norm.weight"] = blob.write_bf16(
        dspark_gr.dequant("output_norm.weight", device).cpu().numpy(), "dspark.output_norm.weight"
    )

    # Markov weights: markov_w1 (direct BF16 from dspark GGUF!), rnn_proj split into ctx [4608, 768] + state_prev [768, 512]
    mw1_ti = dspark_gr.tensors["markov_w1.weight"]
    inits["dspark.markov_w1"] = make_ext_init(
        "dspark.markov_w1",
        dspark_filename,
        mw1_ti["data_offset"],
        mw1_ti["n_bytes"],
        TensorProto.BFLOAT16,
        [padded_vocab, rank],
    )

    joint_w = dspark_gr.dequant("joint_proj.weight", device).float()  # [768, 5120]
    joint_b = dspark_gr.dequant("joint_proj.bias", device).float()  # [768]
    rnn_sp = joint_w[:, : 2 * rank].cpu().numpy()  # [768, 512]
    rnn_ctx_t = joint_w[:, 2 * rank :].T.contiguous().cpu().numpy()  # [4608, 768]
    inits["dspark.rnn_w_state_prev"] = blob.write_f32(rnn_sp, "dspark.rnn_w_state_prev")
    inits["dspark.rnn_w_ctx_t"] = blob.write_f32(rnn_ctx_t, "dspark.rnn_w_ctx_t")
    inits["dspark.rnn_bias"] = blob.write_f32(joint_b.cpu().numpy().reshape(1, 1, 3 * rank), "dspark.rnn_bias")

    # Fold `output.weight[:unpadded_vocab] @ dspark_hidden_out` on GPU in chunks and store as Q8_0 (54.4 MB)!
    hout_w = dspark_gr.dequant("dspark_hidden_out.weight", device, torch.float32)  # [2304, 256]
    hout_b = dspark_gr.dequant("dspark_hidden_out.bias", device, torch.float32)  # [2304]
    out_ti = target_gr.tensors["output.weight"]
    out_rb = out_ti["row_bytes"]
    out_off0 = out_ti["data_offset"]
    fold_q8_chunks: list[bytes] = []
    fold_bias_chunks: list[np.ndarray] = []
    chunk_v = 16384
    for v0 in range(0, unpadded_vocab, chunk_v):
        v1 = min(v0 + chunk_v, unpadded_vocab)
        raw_o = target_gr._mm[out_off0 + v0 * out_rb : out_off0 + v1 * out_rb]
        w_chunk = dequant_gguf_bytes_torch(raw_o, out_ti["ggml_type"], (v1 - v0, hidden), device, torch.float32)
        fw_chunk = (w_chunk @ hout_w).cpu().numpy()  # [v1-v0, 256]
        fb_chunk = (w_chunk @ hout_b).cpu().numpy()  # [v1-v0]
        fold_q8_chunks.append(quantize_f32_to_q8_0_bytes(fw_chunk))
        fold_bias_chunks.append(fb_chunk.astype(np.float32))
        del w_chunk

    fold_row_bytes = (rank // 32) * 34  # 272
    fold_q8_all = np.frombuffer(b"".join(fold_q8_chunks), dtype=np.uint8).reshape(unpadded_vocab, fold_row_bytes)
    fold_bias_all = np.concatenate(fold_bias_chunks, axis=0)
    if use_shortlist:
        assert vocab_map is not None
        lm_weight_name = "dspark.lm_head.shortlist_weight"
        lm_short_chunks = [
            bytes(target_gr._mm[out_off0 + int(vid) * out_rb : out_off0 + (int(vid) + 1) * out_rb])
            for vid in vocab_map
        ]
        inits[lm_weight_name] = blob.write_raw(
            b"".join(lm_short_chunks), TensorProto.UINT8, [eff_vocab, out_rb], lm_weight_name
        )
        fold_q8_bytes = np.ascontiguousarray(fold_q8_all[vocab_map]).tobytes()
        fold_bias_sel = np.ascontiguousarray(fold_bias_all[vocab_map])
        inits["dspark.vocab_map"] = blob.write_raw(
            vocab_map.tobytes(), TensorProto.INT32, [eff_vocab], "dspark.vocab_map"
        )
    else:
        fold_q8_bytes = fold_q8_all.tobytes()
        fold_bias_sel = fold_bias_all
    inits["dspark.fold_weight.q8"] = blob.write_raw(
        fold_q8_bytes, TensorProto.UINT8, [eff_vocab, fold_row_bytes], "dspark.fold_weight.q8"
    )
    inits["dspark.fold_bias"] = blob.write_f32(fold_bias_sel, "dspark.fold_bias")

    # Per-layer norms & projections
    for i in range(n_layers):
        bp = f"blk.{i}"
        for nkey in ("attn_norm", "ffn_norm", "attn_q_norm", "attn_k_norm", "attn_k_ctx_norm"):
            inits[f"dspark.{bp}.{nkey}"] = blob.write_bf16(
                dspark_gr.dequant(f"{bp}.{nkey}.weight", device).cpu().numpy(), f"dspark.{bp}.{nkey}"
            )
        for pkey in (
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_k_ctx",
            "attn_v_ctx",
            "attn_output",
            "ffn_gate",
            "ffn_up",
            "ffn_down",
        ):
            reg_dspark_gguf(f"dspark.{bp}.{pkey}", f"{bp}.{pkey}.weight")

    blob.close()

    # Inline constants
    inits["const.ax1"] = numpy_helper.from_array(np.array([1], dtype=np.int64), "const.ax1")
    inits["const.blk_3d"] = numpy_helper.from_array(np.array([-1, block_sz, hidden], dtype=np.int64), "const.blk_3d")
    inits["const.flat_h"] = numpy_helper.from_array(np.array([-1, hidden], dtype=np.int64), "const.flat_h")
    slot_mask = np.array([[[True]] + [[False]] * (block_sz - 1)], dtype=bool)  # [1, 8, 1]
    inits["const.slot0_mask"] = numpy_helper.from_array(slot_mask, "const.slot0_mask")
    inits["const.q_3d"] = numpy_helper.from_array(np.array([-1, n_heads, head_dim], dtype=np.int64), "const.q_3d")
    inits["const.q_2d"] = numpy_helper.from_array(np.array([-1, n_heads * head_dim], dtype=np.int64), "const.q_2d")
    inits["const.k_3d"] = numpy_helper.from_array(np.array([-1, n_kv, head_dim], dtype=np.int64), "const.k_3d")
    inits["const.k_2d"] = numpy_helper.from_array(np.array([-1, n_kv * head_dim], dtype=np.int64), "const.k_2d")
    inits["const.s1"] = numpy_helper.from_array(np.array([1], dtype=np.int64), "const.s1")
    inits["const.s8"] = numpy_helper.from_array(np.array([block_sz], dtype=np.int64), "const.s8")
    inits["const.frnn_3d"] = numpy_helper.from_array(np.array([-1, 1, hidden], dtype=np.int64), "const.frnn_3d")
    inits["const.tile_7"] = numpy_helper.from_array(np.array([1, n_spec, 1], dtype=np.int64), "const.tile_7")
    inits["const.flat_ctx_in"] = numpy_helper.from_array(np.array([-1, 2 * hidden], dtype=np.int64), "const.flat_ctx_in")
    inits["const.ctx_proj_3d"] = numpy_helper.from_array(
        np.array([-1, n_spec, 3 * rank], dtype=np.int64), "const.ctx_proj_3d"
    )

    nodes: list[onnx.NodeProto] = []

    def emit_dspark_mmp(a_t: str, bp_idx: int, pkey: str, out_t: str, tag: str, act: str = "none") -> None:
        ti = dspark_gr.tensors[f"blk.{bp_idx}.{pkey}.weight"]
        kwargs: dict[str, Any] = {
            "K": int(ti["dims"][0]),
            "N": int(ti["dims"][1]),
            "packed_type": int(ti["ggml_type"]),
            "activation_type": act,
        }
        nodes.append(
            helper.make_node(
                "MatMulPacked",
                [a_t, f"dspark.blk.{bp_idx}.{pkey}"],
                [out_t],
                name=f"/dspark/l{bp_idx}/{tag}/MatMulPacked",
                domain="com.microsoft",
                **kwargs,
            )
        )

    # Split aux_hidden_states [num_ctx, 9216] -> 4x [num_ctx, 2304] and fuse all 4 DFlare mixes + RMSNorms in 1 kernel!
    nodes.append(
        helper.make_node(
            "Split",
            ["aux_hidden_states"],
            ["aux.t0", "aux.t1", "aux.t2", "aux.t3"],
            name="/dspark/aux_split",
            axis=-1,
            num_outputs=4,
        )
    )
    nodes.append(
        helper.make_node(
            "InklingAttnRes",
            ["dspark.fuse_alpha_4x4", "dspark.dflare_norms_4", "aux.t0", "aux.t1", "aux.t2", "aux.t3"],
            ["/dspark/l0/ctx", "/dspark/l1/ctx", "/dspark/l2/ctx", "/dspark/markov_ctx_all"],
            name="/dspark/dflare_all_mix",
            domain="com.microsoft",
            eps=eps,
            static_weights=1,
        )
    )

    # Embed block: CPU `inputs_embeds` or GPU `GatherPacked(input_ids)` -> RMSNorm(embed_norm) -> Where(slot==0, emb, mask_embd)
    if cpu_embed:
        dspark_emb_src = "inputs_embeds"
    else:
        dspark_emb_src = "blk.emb_raw"
        nodes.append(
            helper.make_node(
                "GatherPacked",
                ["model.embed_tokens.weight", "input_ids"],
                [dspark_emb_src],
                name="/dspark/embed/GatherPacked",
                domain="com.microsoft",
                K=hidden,
                packed_type=target_info["emb_ggml_type"],
                output_dtype=int(TensorProto.BFLOAT16),
            )
        )
    nodes.append(
        helper.make_node(
            "SimplifiedLayerNormalization",
            [dspark_emb_src, "dspark.embed_norm.weight"],
            ["blk.emb_norm"],
            name="/dspark/embed/RMSNorm",
            axis=-1,
            epsilon=target_info["eps"],
            stash_type=1,
        )
    )
    nodes.append(
        helper.make_node("Reshape", ["blk.emb_norm", "const.blk_3d"], ["blk.emb_3d"], name="/dspark/embed/Reshape3D")
    )
    nodes.append(
        helper.make_node(
            "Where", ["const.slot0_mask", "blk.emb_3d", "dspark.mask_embd"], ["blk.in_3d"], name="/dspark/embed/WhereMask"
        )
    )
    nodes.append(helper.make_node("Reshape", ["blk.in_3d", "const.flat_h"], ["blk.h0"], name="/dspark/embed/Reshape2D"))

    hidden_cur = "blk.h0"
    residual_cur: str | None = None

    for i in range(n_layers):
        lp = f"/dspark/l{i}"
        ctx_i = f"{lp}/ctx"

        k_ctx_raw, v_ctx = f"{lp}/k_ctx_raw", f"{lp}/v_ctx"
        emit_dspark_mmp(ctx_i, i, "attn_k_ctx", k_ctx_raw, "k_ctx")
        emit_dspark_mmp(ctx_i, i, "attn_v_ctx", v_ctx, "v_ctx")
        nodes.append(
            helper.make_node("Reshape", [k_ctx_raw, "const.k_3d"], [f"{lp}/k_ctx_3d"], name=f"{lp}/k_ctx_r3d")
        )
        nodes.append(
            helper.make_node(
                "SimplifiedLayerNormalization",
                [f"{lp}/k_ctx_3d", f"dspark.blk.{i}.attn_k_ctx_norm"],
                [f"{lp}/k_ctx_n3d"],
                name=f"{lp}/k_ctx_norm",
                axis=-1,
                epsilon=eps,
                stash_type=1,
            )
        )
        nodes.append(
            helper.make_node("Reshape", [f"{lp}/k_ctx_n3d", "const.k_2d"], [f"{lp}/k_ctx"], name=f"{lp}/k_ctx_r2d")
        )

        if residual_cur is None:
            residual_cur = hidden_cur
            x_norm = f"{lp}/x_norm"
            nodes.append(
                helper.make_node(
                    "SimplifiedLayerNormalization",
                    [hidden_cur, f"dspark.blk.{i}.attn_norm"],
                    [x_norm],
                    name=f"{lp}/in_norm",
                    axis=-1,
                    epsilon=eps,
                    stash_type=1,
                )
            )
        else:
            x_norm = f"{lp}/x_norm"
            res_next = f"{lp}/res_in"
            nodes.append(
                helper.make_node(
                    "SkipSimplifiedLayerNormalization",
                    [residual_cur, hidden_cur, f"dspark.blk.{i}.attn_norm"],
                    [x_norm, "", "", res_next],
                    name=f"{lp}/in_skip_norm",
                    domain="com.microsoft",
                    epsilon=eps,
                )
            )
            residual_cur = res_next

        q_raw, k_b_raw, v_b = f"{lp}/q_raw", f"{lp}/k_b_raw", f"{lp}/v_b"
        emit_dspark_mmp(x_norm, i, "attn_q", q_raw, "q")
        emit_dspark_mmp(x_norm, i, "attn_k", k_b_raw, "k")
        emit_dspark_mmp(x_norm, i, "attn_v", v_b, "v")

        nodes.append(helper.make_node("Reshape", [q_raw, "const.q_3d"], [f"{lp}/q_3d"], name=f"{lp}/q_r3d"))
        nodes.append(
            helper.make_node(
                "SimplifiedLayerNormalization",
                [f"{lp}/q_3d", f"dspark.blk.{i}.attn_q_norm"],
                [f"{lp}/q_n3d"],
                name=f"{lp}/q_norm",
                axis=-1,
                epsilon=eps,
                stash_type=1,
            )
        )
        nodes.append(helper.make_node("Reshape", [f"{lp}/q_n3d", "const.q_2d"], [f"{lp}/q_b"], name=f"{lp}/q_r2d"))

        nodes.append(helper.make_node("Reshape", [k_b_raw, "const.k_3d"], [f"{lp}/kb_3d"], name=f"{lp}/kb_r3d"))
        nodes.append(
            helper.make_node(
                "SimplifiedLayerNormalization",
                [f"{lp}/kb_3d", f"dspark.blk.{i}.attn_k_norm"],
                [f"{lp}/kb_n3d"],
                name=f"{lp}/kb_norm",
                axis=-1,
                epsilon=eps,
                stash_type=1,
            )
        )
        nodes.append(helper.make_node("Reshape", [f"{lp}/kb_n3d", "const.k_2d"], [f"{lp}/k_b"], name=f"{lp}/kb_r2d"))

        nodes.append(
            helper.make_node("Concat", [f"{lp}/k_b", f"{lp}/k_ctx"], [f"{lp}/k_cat"], name=f"{lp}/k_cat", axis=0)
        )
        nodes.append(helper.make_node("Concat", [v_b, v_ctx], [f"{lp}/v_cat"], name=f"{lp}/v_cat", axis=0))

        nodes.append(
            helper.make_node("Gather", [f"{lp}/q_b", "q_row_map"], [f"{lp}/q_all"], name=f"{lp}/q_gather", axis=0)
        )
        nodes.append(
            helper.make_node("Gather", [f"{lp}/k_cat", "qkv_row_map"], [f"{lp}/k_all"], name=f"{lp}/k_gather", axis=0)
        )
        nodes.append(
            helper.make_node("Gather", [f"{lp}/v_cat", "qkv_row_map"], [f"{lp}/v_all"], name=f"{lp}/v_gather", axis=0)
        )

        nodes.append(
            helper.make_node(
                "PagedAttention",
                [
                    f"{lp}/q_all",
                    f"{lp}/k_all",
                    f"{lp}/v_all",
                    f"past_key_values.{i}.key",
                    f"past_key_values.{i}.value",
                    "cumulative_sequence_lengths",
                    "past_sequence_lengths",
                    "block_table",
                    "dspark.cos_cache",
                    "dspark.sin_cache",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "attention_metadata",
                ],
                [f"{lp}/attn_all", f"present.{i}.key", f"present.{i}.value"],
                name=f"{lp}/PagedAttention",
                domain="com.microsoft",
                num_heads=n_heads,
                kv_num_heads=n_kv,
                local_window_size=(swa_win + block_sz) if swa_pat[i] else -1,
                is_causal=0,
                do_rotary=1,
                rotary_interleaved=0,
                qk_norm_epsilon=eps,
            )
        )
        nodes.append(
            helper.make_node(
                "Gather", [f"{lp}/attn_all", "block_row_index"], [f"{lp}/attn_blk"], name=f"{lp}/out_gather", axis=0
            )
        )
        emit_dspark_mmp(f"{lp}/attn_blk", i, "attn_output", f"{lp}/attn_o", "o")

        y_mlp = f"{lp}/y_mlp"
        res_post = f"{lp}/res_post"
        nodes.append(
            helper.make_node(
                "SkipSimplifiedLayerNormalization",
                [residual_cur, f"{lp}/attn_o", f"dspark.blk.{i}.ffn_norm"],
                [y_mlp, "", "", res_post],
                name=f"{lp}/post_skip_norm",
                domain="com.microsoft",
                epsilon=eps,
            )
        )
        residual_cur = res_post

        gate_silu, up_val, prod_val, mlp_out = f"{lp}/gate_silu", f"{lp}/up", f"{lp}/prod", f"{lp}/mlp_out"
        emit_dspark_mmp(y_mlp, i, "ffn_gate", gate_silu, "ffn_gate", act="silu")
        emit_dspark_mmp(y_mlp, i, "ffn_up", up_val, "ffn_up")
        nodes.append(helper.make_node("Mul", [gate_silu, up_val], [prod_val], name=f"{lp}/SwiGLU_Mul"))
        emit_dspark_mmp(prod_val, i, "ffn_down", mlp_out, "ffn_down")
        hidden_cur = mlp_out

    assert residual_cur is not None
    nodes.append(
        helper.make_node(
            "SkipSimplifiedLayerNormalization",
            [residual_cur, hidden_cur, "dspark.output_norm.weight"],
            ["dspark.final_8", "", "", ""],
            name="/dspark/final_norm",
            domain="com.microsoft",
            epsilon=eps,
        )
    )

    # Slice slots 1..7 from [B, 8, D] -> head_hidden [B*7, D]
    nodes.append(
        helper.make_node("Reshape", ["dspark.final_8", "const.blk_3d"], ["dspark.final_3d"], name="/dspark/final_r3d")
    )
    nodes.append(
        helper.make_node(
            "Slice",
            ["dspark.final_3d", "const.s1", "const.s8", "const.ax1"],
            ["dspark.head_3d"],
            name="/dspark/slice_slots_1_7",
        )
    )
    nodes.append(
        helper.make_node("Reshape", ["dspark.head_3d", "const.flat_h"], ["dspark.head_2d"], name="/dspark/head_r2d")
    )

    # Base logits via Tensor-Core MatMulPacked LM head: [B*7, eff_vocab] BF16
    nodes.append(
        helper.make_node(
            "MatMulPacked",
            ["dspark.head_2d", lm_weight_name],
            ["dspark.base_logits"],
            name="/dspark/lm_head/MatMulPacked",
            domain="com.microsoft",
            K=hidden,
            N=eff_vocab,
            packed_type=target_info["lm_ggml_type"],
            activation_type="none",
        )
    )

    # f_rnn from markov_ctx_all[anchor_row_index] -> [B, D] -> expand [B, 7, D] -> concat [head_3d, f_rnn_3d] -> ctx_proj [B, 7, 768]
    nodes.append(
        helper.make_node(
            "Gather",
            ["/dspark/markov_ctx_all", "anchor_row_index"],
            ["dspark.f_rnn"],
            name="/dspark/gather_anchor_frnn",
            axis=0,
        )
    )
    nodes.append(
        helper.make_node("Reshape", ["dspark.f_rnn", "const.frnn_3d"], ["dspark.f_rnn_3d"], name="/dspark/frnn_r3d")
    )
    nodes.append(
        helper.make_node("Tile", ["dspark.f_rnn_3d", "const.tile_7"], ["dspark.f_rnn_tiled"], name="/dspark/frnn_tile")
    )
    nodes.append(
        helper.make_node(
            "Concat", ["dspark.head_3d", "dspark.f_rnn_tiled"], ["dspark.ctx_in_3d"], name="/dspark/ctx_cat", axis=-1
        )
    )
    nodes.append(
        helper.make_node(
            "Reshape", ["dspark.ctx_in_3d", "const.flat_ctx_in"], ["dspark.ctx_in_bf16"], name="/dspark/ctx_r2d"
        )
    )
    nodes.append(
        helper.make_node(
            "Cast", ["dspark.ctx_in_bf16"], ["dspark.ctx_in_f32"], name="/dspark/ctx_cast", to=TensorProto.FLOAT
        )
    )
    nodes.append(
        helper.make_node(
            "MatMul", ["dspark.ctx_in_f32", "dspark.rnn_w_ctx_t"], ["dspark.ctx_mm_2d"], name="/dspark/ctx_mm"
        )
    )
    nodes.append(
        helper.make_node(
            "Reshape", ["dspark.ctx_mm_2d", "const.ctx_proj_3d"], ["dspark.ctx_mm_3d"], name="/dspark/ctx_proj_r3d"
        )
    )
    nodes.append(
        helper.make_node("Add", ["dspark.ctx_mm_3d", "dspark.rnn_bias"], ["dspark.ctx_proj"], name="/dspark/ctx_add_b")
    )

    # Recurrent Markov head -> draft_candidate_ids [B, 7, top_k] + draft_scores [B, 7, top_k, top_k]
    markov_inputs = [
        "dspark.base_logits",
        "dspark.ctx_proj",
        "input_ids",
        "dspark.markov_w1",
        "dspark.rnn_w_state_prev",
        "dspark.fold_weight.q8",
        "dspark.fold_bias",
    ]
    if use_shortlist:
        markov_inputs.append("dspark.vocab_map")
    nodes.append(
        helper.make_node(
            "InklingMarkovHead",
            markov_inputs,
            ["draft_candidate_ids", "draft_scores"],
            name="/dspark/InklingMarkovHead",
            domain="com.microsoft",
            block_size=block_sz,
            num_draft_tokens=n_spec,
            top_k=top_k,
            markov_rank=rank,
            unpadded_vocab_size=eff_vocab,
            fold_packed_type=8,
            softcap=softcap,
        )
    )

    graph_inputs = [
        helper.make_tensor_value_info("aux_hidden_states", TensorProto.BFLOAT16, ["num_ctx", 4 * hidden]),
        helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["num_block"]),
    ]
    if cpu_embed:
        graph_inputs.append(helper.make_tensor_value_info("inputs_embeds", TensorProto.BFLOAT16, ["num_block", hidden]))
    graph_inputs.extend(
        [
            helper.make_tensor_value_info("anchor_row_index", TensorProto.INT32, ["batch_size"]),
            helper.make_tensor_value_info("q_row_map", TensorProto.INT32, ["num_tokens"]),
            helper.make_tensor_value_info("qkv_row_map", TensorProto.INT32, ["num_tokens"]),
            helper.make_tensor_value_info("block_row_index", TensorProto.INT32, ["num_block"]),
            helper.make_tensor_value_info("cumulative_sequence_lengths", TensorProto.INT32, ["batch_size_plus_1"]),
            helper.make_tensor_value_info("past_sequence_lengths", TensorProto.INT32, ["batch_size"]),
            helper.make_tensor_value_info("block_table", TensorProto.INT32, ["batch_size", "max_blocks"]),
            helper.make_tensor_value_info("attention_metadata", TensorProto.INT32, [3]),
        ]
    )
    graph_outputs = [
        helper.make_tensor_value_info("draft_candidate_ids", TensorProto.INT32, ["batch_size", n_spec, top_k]),
        helper.make_tensor_value_info("draft_scores", TensorProto.FLOAT, ["batch_size", n_spec, top_k, top_k]),
    ]
    for i in range(n_layers):
        graph_inputs.append(
            helper.make_tensor_value_info(
                f"past_key_values.{i}.key", TensorProto.BFLOAT16, ["num_blocks", PAGED_BLOCK_SIZE, n_kv, head_dim]
            )
        )
        graph_inputs.append(
            helper.make_tensor_value_info(
                f"past_key_values.{i}.value", TensorProto.BFLOAT16, ["num_blocks", PAGED_BLOCK_SIZE, n_kv, head_dim]
            )
        )
        graph_outputs.append(
            helper.make_tensor_value_info(
                f"present.{i}.key", TensorProto.BFLOAT16, ["num_blocks", PAGED_BLOCK_SIZE, n_kv, head_dim]
            )
        )
        graph_outputs.append(
            helper.make_tensor_value_info(
                f"present.{i}.value", TensorProto.BFLOAT16, ["num_blocks", PAGED_BLOCK_SIZE, n_kv, head_dim]
            )
        )

    used_inits = {inp for n in nodes for inp in n.input if inp}
    known_names = {vi.name for vi in graph_inputs} | {o for n in nodes for o in n.output if o} | set(inits)
    missing_names = used_inits - known_names
    if missing_names:
        raise RuntimeError(f"Unbound ONNX tensor inputs in dspark graph: {sorted(missing_names)}")
    kept_inits = [tp for k, tp in inits.items() if k in used_inits]

    value_infos = [
        helper.make_tensor_value_info("dspark.base_logits", TensorProto.BFLOAT16, ["num_spec_rows", eff_vocab]),
    ]
    graph = helper.make_graph(
        nodes, "dspark_inkling2_gguf", graph_inputs, graph_outputs, kept_inits, value_info=value_infos
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
    )
    onnx.save(model, str(out_dir / "dspark.onnx"))

    return {
        "num_layers": n_layers,
        "num_kv_heads": n_kv,
        "head_dim": head_dim,
        "block_size": block_sz,
        "num_draft_tokens": n_spec,
        "selector_top_k": top_k,
        "shares_lm_head": not use_shortlist,
        "shortlist_vocab": eff_vocab if use_shortlist else 0,
    }


def make_runtime_profiles(
    *,
    is_iq4_xs: bool,
    blocks_12g: int = 0,
    label_12g: str = "64k",
    blocks_16g: int,
    label_16g: str,
    blocks_24g: int,
    label_24g: str,
    blocks_32g: int = 1410,
    offload_12g_opts: dict[str, str] | None = None,
    offload_16g_opts: dict[str, str] | None = None,
    offload_24g_opts: dict[str, str] | None = None,
    offload_32g_opts: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    profiles: list[dict[str, Any]] = []
    eff_16g_opts = offload_16g_opts if offload_16g_opts is not None else offload_24g_opts

    def low_vram_options(options: dict[str, str]) -> dict[str, str]:
        # IQ4_XS hybrid CPU decode was validated with capture; other low-VRAM paths remain conservative.
        hybrid_iq4 = is_iq4_xs and options.get("session.moe.offload.cpu_execution") == "auto"
        return dict(options) if hybrid_iq4 else {**options, "ep.cuda.enable_cuda_graph": "0"}

    # The base config enables CUDA graphs (cuda enable_cuda_graph=1), so profiles set ep.cuda.enable_cuda_graph only to
    # turn them off: a profile "1" would override a user's explicit enable_cuda_graph=0.
    dec_12g = (
        {"model": {"decoder": {"session_options": low_vram_options(offload_12g_opts)}}}
        if offload_12g_opts
        else {}
    )
    dec_16g = (
        {"model": {"decoder": {"session_options": low_vram_options(eff_16g_opts)}}}
        if eff_16g_opts
        else {}
    )
    dec_24g = {"model": {"decoder": {"session_options": dict(offload_24g_opts)}}} if offload_24g_opts else {}
    dec_32g = {"model": {"decoder": {"session_options": dict(offload_32g_opts)}}} if offload_32g_opts else {}
    # A >= 46 GB GPU with less free memory runs like the 32 GB profile: offloaded only if that profile offloads.
    fallback_48g_opts = offload_32g_opts or offload_24g_opts
    dec_48g_fallback = (
        {"model": {"decoder": {"session_options": dict(fallback_48g_opts)}}} if fallback_48g_opts else {}
    )
    # On >= 46 GB discrete or integrated GPUs (e.g. RTX PRO 6000 / RTX Spark), all 3,072 MoE experts plus full
    # 256K INT8 KV fit inside device memory (< 23 GiB total), so disabling MoE offload eliminates slab staging
    # at session creation and removes expert_to_slot indirection.
    dec_48g = {"model": {"decoder": {"session_options": {"session.moe.offload.mode": "disabled"}}}}
    if blocks_12g > 0:
        profiles.append(
            {
                "id": f"gpu-12g-{label_12g}",
                "eligibility": {
                    "is_integrated": False,
                    "minimum_total_device_memory_bytes": 11_000_000_000,
                    "maximum_total_device_memory_bytes": 14_999_999_999,
                },
                "overlay": {
                    **dec_12g,
                    "engine": {
                        "dynamic_batching": {
                            "num_blocks": blocks_12g,
                            "max_batch_size": 1,
                            "max_scheduled_tokens": 2048,
                        }
                    },
                    "search": {"chunk_size": 2048},
                    "speculative": {"max_draft_tokens": 3},
                },
            }
        )
    if blocks_16g > 0:
        profiles.append(
            {
                "id": f"gpu-16g-{label_16g}",
                "eligibility": {
                    "is_integrated": False,
                    "minimum_total_device_memory_bytes": 15_000_000_000,
                    "maximum_total_device_memory_bytes": 23_999_999_999,
                },
                "overlay": {
                    **dec_16g,
                    "engine": {
                        "dynamic_batching": {
                            "num_blocks": blocks_16g,
                            "max_batch_size": 1,
                            "max_scheduled_tokens": 2048,
                        }
                    },
                    "search": {"chunk_size": 2048},
                    "speculative": {"max_draft_tokens": 4},
                },
            }
        )
    profiles.extend(
        [
            {
                "id": f"gpu-24g-{label_24g}",
                "eligibility": {
                    "is_integrated": False,
                    "minimum_total_device_memory_bytes": 24_000_000_000,
                    "maximum_total_device_memory_bytes": 31_999_999_999,
                },
                "overlay": {
                    **dec_24g,
                    "engine": {
                        "dynamic_batching": {
                            "num_blocks": blocks_24g,
                            "max_batch_size": 1,
                            "max_scheduled_tokens": 2048,
                        }
                    },
                    "search": {"chunk_size": 2048},
                },
            },
            {
                "id": f"gpu-32g-{label_24g}",
                "eligibility": {
                    "is_integrated": False,
                    "minimum_total_device_memory_bytes": 32_000_000_000,
                    "maximum_total_device_memory_bytes": 45_999_999_999,
                },
                "overlay": {
                    **dec_32g,
                    "engine": {
                        "dynamic_batching": {
                            "num_blocks": blocks_32g,
                            "max_batch_size": 1,
                            "max_scheduled_tokens": 2048,
                        }
                    },
                    "search": {"chunk_size": 2048},
                },
            },
            {
                "id": f"gpu-48g-offload-{label_24g}",
                "eligibility": {
                    "is_integrated": False,
                    "minimum_total_device_memory_bytes": 46_000_000_000,
                    "maximum_free_device_memory_bytes": 45_999_999_999,
                },
                "overlay": {
                    **dec_48g_fallback,
                    "engine": {
                        "dynamic_batching": {
                            "num_blocks": blocks_32g,
                            "max_batch_size": 1,
                            "max_scheduled_tokens": 2048,
                        }
                    },
                    "search": {"chunk_size": 2048},
                },
            },
            {
                "id": f"gpu-48g-{label_24g}",
                "eligibility": {
                    "is_integrated": False,
                    "minimum_total_device_memory_bytes": 46_000_000_000,
                    "minimum_free_device_memory_bytes": 46_000_000_000,
                },
                "overlay": {
                    **dec_48g,
                    "engine": {
                        "dynamic_batching": {
                            "num_blocks": blocks_32g,
                            "max_batch_size": 1,
                            "max_scheduled_tokens": 4096,
                        }
                    },
                    "search": {"chunk_size": 4096},
                },
            },
            {
                "id": f"integrated-gpu-24g-{label_24g}",
                "eligibility": {
                    "is_integrated": True,
                    "minimum_total_device_memory_bytes": 1,
                    "minimum_free_device_memory_bytes": 24_000_000_000,
                    "maximum_free_device_memory_bytes": 31_999_999_999,
                },
                "overlay": {
                    **dec_24g,
                    "engine": {
                        "dynamic_batching": {
                            "num_blocks": blocks_24g,
                            "max_batch_size": 1,
                            "max_scheduled_tokens": 2048,
                        }
                    },
                    "search": {"chunk_size": 2048},
                },
            },
            {
                "id": f"integrated-gpu-32g-{label_24g}",
                "eligibility": {
                    "is_integrated": True,
                    "minimum_total_device_memory_bytes": 1,
                    "minimum_free_device_memory_bytes": 32_000_000_000,
                    "maximum_free_device_memory_bytes": 45_999_999_999,
                },
                "overlay": {
                    **dec_32g,
                    "engine": {
                        "dynamic_batching": {
                            "num_blocks": blocks_32g,
                            "max_batch_size": 1,
                            "max_scheduled_tokens": 2048,
                        }
                    },
                    "search": {"chunk_size": 2048},
                },
            },
            {
                "id": f"integrated-gpu-48g-{label_24g}",
                "eligibility": {
                    "is_integrated": True,
                    "minimum_total_device_memory_bytes": 1,
                    "minimum_free_device_memory_bytes": 46_000_000_000,
                },
                "overlay": {
                    **dec_48g,
                    "engine": {
                        "dynamic_batching": {
                            "num_blocks": blocks_32g,
                            "max_batch_size": 1,
                            "max_scheduled_tokens": 4096,
                        }
                    },
                    "search": {"chunk_size": 4096},
                },
            },
        ]
    )
    return profiles


def make_genai_config(
    shared_inits: dict[str, TensorProto],
    swa_visits: list[int],
    target_info: dict[str, Any],
    dspark_info: dict[str, Any],
    *,
    variant_name: str = "IQ4_XS",
    target_gguf_bytes: int = 0,
    cpu_embed: bool = False,
    use_int8_kv: bool = False,
    max_context_length: int = 262144,
    default_num_blocks: int = 180,
) -> dict[str, Any]:
    shared_list = []
    if not cpu_embed:
        shared_list.append(_shared_init_descriptor(shared_inits["model.embed_tokens.weight"]))
    if dspark_info.get("shares_lm_head", True):
        shared_list.append(_shared_init_descriptor(shared_inits["lm_head.gguf_weight"]))
    all_48 = list(range(48))
    cuda_provider_opts = {
        "enable_cuda_graph": "1",
        "arena_extend_strategy": "kSameAsRequested",
    }
    is_iq4_xs = ("IQ4_XS" in variant_name.upper()) or (0 < target_gguf_bytes <= 13_800_000_000)
    gpu_gguf_bytes = target_gguf_bytes - (int(target_info.get("emb_n_bytes", 0)) if cpu_embed else 0)
    offload_12g_opts: dict[str, str] | None = None
    offload_16g_opts: dict[str, str] | None = None
    offload_24g_opts: dict[str, str] | None = None
    offload_32g_opts: dict[str, str] | None = None
    blocks_12g, label_12g = 0, "64k"
    if use_int8_kv and max_context_length >= 262144:
        # With INT8 per-channel target KV (4.0 MiB/block) + INT8 per-channel DSpark KV (1.5 MiB/block)
        # + demand-paged 2 MiB VMM KV pools & elastic MoE tail eviction:
        #   num_blocks = 1410 -> 1,025 target blocks -> FULL 262,144 (256K) context across ALL UD variants!
        blocks_24g, label_24g = 1410, "256k"
        blocks_32g = 1410
        blocks_16g, label_16g = 705, "128k"
        blocks_12g, label_12g = 355, "64k"
        reclaim_24g = 6_979_321_856 if gpu_gguf_bytes >= 14_500_000_000 else 6_442_450_944
        offload_12g_opts = {
            "session.moe.offload.mode": "required",
            "session.moe.offload.placement": "adaptive",
            "session.moe.offload.cpu_execution": "auto",
            "session.moe.offload.device_expert_bytes": "auto",
            "session.moe.offload.reserve_device_bytes": "2348810240",
            "session.moe.offload.device_working_bytes": "335544320",
            "session.moe.offload.pinned_bytes": "201326592",
            "session.moe.offload.elastic_reclaim_bytes": "1610612736",
        }
        offload_16g_opts = {
            "session.moe.offload.mode": "required",
            "session.moe.offload.placement": "adaptive",
            "session.moe.offload.cpu_execution": "auto",
            "session.moe.offload.device_expert_bytes": "auto",
            "session.moe.offload.reserve_device_bytes": "1610612736",
            "session.moe.offload.device_working_bytes": "402653184",
            "session.moe.offload.pinned_bytes": "201326592",
            "session.moe.offload.elastic_reclaim_bytes": "3087007744",
        }
        offload_24g_opts = {
            "session.moe.offload.mode": "required",
            "session.moe.offload.placement": "static",
            "session.moe.offload.cpu_execution": "auto",
            "session.moe.offload.device_expert_bytes": "auto",
            "session.moe.offload.device_working_bytes": "1006632960",
            "session.moe.offload.pinned_bytes": "536870912",
            "session.moe.offload.reserve_device_bytes": "3758096384",
            "session.moe.offload.elastic_reclaim_bytes": str(reclaim_24g),
        }
        offload_32g_opts = {
            **offload_24g_opts,
            "session.moe.offload.elastic_reclaim_bytes": "4294967296",
        }
    elif use_int8_kv:
        blocks_24g, label_24g = 705, "128k"
        blocks_32g = 705
        blocks_16g, label_16g = 705, "128k"
        blocks_12g, label_12g = 355, "64k"
        offload_12g_opts = {
            "session.moe.offload.mode": "required",
            "session.moe.offload.placement": "adaptive",
            "session.moe.offload.cpu_execution": "auto",
            "session.moe.offload.device_expert_bytes": "auto",
            "session.moe.offload.reserve_device_bytes": "2348810240",
            "session.moe.offload.device_working_bytes": "335544320",
            "session.moe.offload.pinned_bytes": "201326592",
            "session.moe.offload.elastic_reclaim_bytes": "1610612736",
        }
        offload_16g_opts = {
            "session.moe.offload.mode": "required",
            "session.moe.offload.placement": "adaptive",
            "session.moe.offload.cpu_execution": "auto",
            "session.moe.offload.device_expert_bytes": "auto",
            "session.moe.offload.reserve_device_bytes": "1610612736",
            "session.moe.offload.device_working_bytes": "402653184",
            "session.moe.offload.pinned_bytes": "201326592",
            "session.moe.offload.elastic_reclaim_bytes": "3087007744",
        }
    else:
        blocks_24g = 442 if is_iq4_xs else 354
        label_24g = "80k" if is_iq4_xs else "64k"
        blocks_32g = 705
        blocks_16g = 48 if is_iq4_xs else 0
        label_16g = "8k"

    decoder_inputs = {
        "input_ids": "input_ids",
        "position_ids": "position_ids",
        "block_table": "block_table",
        "block_table_windowed": "block_table_windowed",
        "cumulative_sequence_lengths": "cumulative_sequence_lengths",
        "past_sequence_lengths": "past_sequence_lengths",
        "attention_metadata": "attention_metadata",
        "logits_indices": "logits_indices",
        "past_key_names": "past_key_values.%d.key",
        "past_value_names": "past_key_values.%d.value",
        "past_conv_names": "past.%d.conv",
        "state_update_capture_count": "state_update_capture_count",
        "state_update_active": "",
    }
    if cpu_embed:
        decoder_inputs["inputs_embeds"] = "inputs_embeds"

    dspark_inputs = {
        "aux_hidden_states": "aux_hidden_states",
        "input_ids": "input_ids",
        "anchor_row_index": "anchor_row_index",
        "q_row_map": "q_row_map",
        "qkv_row_map": "qkv_row_map",
        "block_row_index": "block_row_index",
        "cumulative_sequence_lengths": "cumulative_sequence_lengths",
        "past_sequence_lengths": "past_sequence_lengths",
        "block_table": "block_table",
        "attention_metadata": "attention_metadata",
        "past_key_names": "past_key_values.%d.key",
        "past_value_names": "past_key_values.%d.value",
    }
    if cpu_embed:
        dspark_inputs["inputs_embeds"] = "inputs_embeds"

    model_sec: dict[str, Any] = {
        "type": "inkling2_loop_text",
        "vocab_size": target_info["unpadded_vocab"],
        "eos_token_id": 200006,
        "pad_token_id": 199999,
        "context_length": max_context_length,
    }
    if cpu_embed:
        model_sec["embedding"] = {
            "filename": "embedding.onnx",
            "session_options": {"intra_op_num_threads": 1},
            "inputs": {"input_ids": "input_ids"},
            "outputs": {"inputs_embeds": "inputs_embeds"},
            "prefault": True,
        }
    model_sec["decoder"] = {
        "filename": "model.onnx",
        "head_size": target_info["head_dim"],
        "hidden_size": target_info["hidden_size"],
        "num_attention_heads": target_info["num_heads"],
        "num_key_value_heads": target_info["num_kv_heads"],
        "num_hidden_layers": 48,
        "state_update_capacity": STATE_UPDATE_CAPACITY,
        "session_options": {
            "log_id": "onnxruntime-genai",
            "session.use_device_allocator_for_initializers": "1",
            "session.use_external_initializer_file_buffers_directly": "1",
            "ep.cuda.enable_gemm_auto_tune": "1",
            **(offload_24g_opts or {}),
            "provider_options": [{"cuda": dict(cuda_provider_opts)}],
        },
        "sliding_window": {
            "window_size": target_info["sliding_window"],
            "pad_value": 0,
            "alignment": "right",
            "slide_key_value_cache": True,
            "slide_inputs": True,
            "layers": swa_visits,
        },
        "inputs": decoder_inputs,
        "outputs": {
            "logits": "logits",
            "present_key_names": "present.%d.key",
            "present_value_names": "present.%d.value",
            "present_conv_names": "present.%d.conv",
            "state_update_conv_value_names": "state_update.%d.conv_value",
            "aux_hidden_states": "aux_hidden_states",
        },
        "state_groups": [
            {"kind": "paged_kv", "layer_ids": all_48},
            {
                "kind": "fixed_conv",
                "layer_ids": all_48,
                "state_update": {"capacity": STATE_UPDATE_CAPACITY},
            },
        ],
        "shared_initializers": shared_list,
    }
    model_sec["dflash2"] = {
        "filename": "dspark.onnx",
        "session_options": {
            "session.use_device_allocator_for_initializers": "1",
            "session.use_external_initializer_file_buffers_directly": "1",
            "ep.cuda.enable_gemm_auto_tune": "1",
            "provider_options": [{"cuda": dict(cuda_provider_opts)}],
        },
        "num_hidden_layers": dspark_info["num_layers"],
        "num_key_value_heads": dspark_info["num_kv_heads"],
        "head_size": dspark_info["head_dim"],
        "block_size": dspark_info["block_size"],
        "num_draft_tokens": dspark_info["num_draft_tokens"],
        "selector_top_k": dspark_info["selector_top_k"],
        "mask_token_id": 0,
        "sliding_window": 0,
        "main_aux_hidden_states": "aux_hidden_states",
        "inputs": dspark_inputs,
        "outputs": {
            "candidate_ids": "draft_candidate_ids",
            "scores": "draft_scores",
            "present_key_names": "present.%d.key",
            "present_value_names": "present.%d.value",
        },
        "aux_hidden_state_layers": [5, 23, 41, 48],
        "shared_initializers": shared_list,
    }
    return {
        "model": model_sec,
        "search": {
            "diversity_penalty": 0.0,
            "do_sample": False,
            "early_stopping": True,
            "length_penalty": 1.0,
            "max_length": max_context_length,
            "min_length": 0,
            "no_repeat_ngram_size": 0,
            "num_beams": 1,
            "num_return_sequences": 1,
            "past_present_share_buffer": True,
            "repetition_penalty": 1.0,
            "temperature": 1.0,
            "top_k": 0,
            "top_p": 1.0,
            "chunk_size": 2048,
        },
        "engine": {
            "dynamic_batching": {
                "block_size": PAGED_BLOCK_SIZE,
                "max_batch_size": 1,
                "num_blocks": blocks_24g if use_int8_kv else default_num_blocks,
                "max_scheduled_tokens": 2048,
                "prefix_caching": False,
            }
        },
        "speculative": {
            "max_draft_tokens": 7,
        },
        "runtime_profiles": make_runtime_profiles(
            is_iq4_xs="IQ4_XS" in variant_name.upper(),
            blocks_12g=blocks_12g,
            label_12g=label_12g,
            blocks_16g=blocks_16g,
            label_16g=label_16g,
            blocks_24g=blocks_24g,
            label_24g=label_24g,
            blocks_32g=blocks_32g,
            offload_12g_opts=offload_12g_opts,
            offload_16g_opts=offload_16g_opts,
            offload_24g_opts=offload_24g_opts,
            offload_32g_opts=offload_32g_opts,
        ),
    }


def export_variant(
    variant_name: str,
    target_gguf: Path,
    dspark_gguf: Path,
    hf_dir: Path,
    out_dir: Path,
    *,
    cpu_embed: bool = False,
    int8_kv: bool = False,
    kv_scales_json: Path | None = None,
    dspark_kv_scales_json: Path | None = None,
    calib_method: str = "mse",
    calib_num_seqs: int = 8,
    calib_seq_len: int = 2048,
    ort_lib_dir: str = "",
    plugin_dll: str = "",
    rope_max_positions: int = 262400,
    default_num_blocks: int = 180,
    top_k: int = 16,
    dspark_shortlist_vocab: int = 0,
) -> Path:
    if torch is None:
        raise RuntimeError("PyTorch is required to export a GGUF package")
    validate_dspark_shortlist_request(dspark_gguf, dspark_shortlist_vocab, hf_dir)
    t0 = time.perf_counter()
    ort_lib_dir = ort_lib_dir or os.environ.get("ORT_LIB_DIR", "")
    plugin_dll = plugin_dll or os.environ.get("ORT_CUDA_PLUGIN_PATH", "")
    target_gguf = target_gguf.resolve()
    dspark_gguf = dspark_gguf.resolve()
    hf_dir = hf_dir.resolve()
    out_dir = out_dir.resolve()

    if out_dir in (target_gguf.parent, dspark_gguf.parent, hf_dir):
        raise ValueError(f"Output directory {out_dir} overlaps an input directory")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    target_dst_name = target_gguf.name[:-5] if target_gguf.name.endswith("_file") else target_gguf.name
    dspark_dst_name = dspark_gguf.name
    link_or_copy_file(target_gguf, out_dir / target_dst_name)
    link_or_copy_file(dspark_gguf, out_dir / dspark_dst_name)

    for asset in ("chat_template.jinja", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src = hf_dir / asset
        if src.is_file():
            if asset == "chat_template.jinja":
                # Strip trailing dict comma and Python-only `| float` filter for minja compatibility
                txt = (
                    src.read_text(encoding="utf-8")
                    .replace('else "function"),\n        }', 'else "function")\n        }')
                    .replace("eff | float", "eff")
                )
                (out_dir / asset).write_text(txt, encoding="utf-8")
            else:
                shutil.copy2(src, out_dir / asset)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    kv_scales: dict[str, Any] | None = None
    scales_dst = out_dir / "kv_scales_int8_per_channel.json"
    if int8_kv and kv_scales_json is not None and kv_scales_json.is_file():
        shutil.copy2(kv_scales_json, scales_dst)
        kv_scales = json.loads(scales_dst.read_text(encoding="utf-8"))

    target_gr = MmapGgufReader(target_gguf)
    dspark_gr = MmapGgufReader(dspark_gguf)
    try:
        shared_inits, swa_visits, target_info = build_target_onnx(
            target_gr,
            target_dst_name,
            out_dir,
            device,
            cpu_embed=cpu_embed,
            kv_scales=kv_scales if (int8_kv and kv_scales is not None) else None,
        )
        if cpu_embed:
            build_cpu_embedding_onnx(
                target_info["emb_ti"],
                target_dst_name,
                int(target_info["hidden_size"]),
                out_dir,
            )
        dspark_info = build_dspark_onnx(
            target_gr,
            dspark_gr,
            dspark_dst_name,
            shared_inits,
            target_info,
            out_dir,
            device,
            cpu_embed=cpu_embed,
            rope_max_positions=rope_max_positions,
            top_k=top_k,
            shortlist_vocab=dspark_shortlist_vocab,
        )

        if int8_kv and kv_scales is None:
            init_cfg = make_genai_config(
                shared_inits,
                swa_visits,
                target_info,
                dspark_info,
                variant_name=variant_name,
                target_gguf_bytes=target_gguf.stat().st_size,
                cpu_embed=cpu_embed,
                use_int8_kv=False,
                max_context_length=rope_max_positions,
                default_num_blocks=default_num_blocks,
            )
            (out_dir / "genai_config.json").write_text(json.dumps(init_cfg, indent=2) + "\n", encoding="utf-8")
            torch.cuda.empty_cache()
            print(
                f"[{variant_name}] Calibrating INT8 per-channel KV scales ({calib_method}, {calib_num_seqs}x{calib_seq_len})...",
                flush=True,
            )
            genai_py = _THIS_DIR.parents[2] / "src" / "python" / "py"
            if genai_py.is_dir() and str(genai_py) not in sys.path:
                sys.path.insert(0, str(genai_py))
            cand_dirs = [ort_lib_dir]
            if plugin_dll:
                cand_dirs.append(str(Path(plugin_dll).resolve().parent))
            for dll_dir in cand_dirs:
                if dll_dir and os.path.isdir(dll_dir) and hasattr(os, "add_dll_directory"):
                    _DLL_HANDLES.append(os.add_dll_directory(dll_dir))
            if plugin_dll and os.path.isfile(plugin_dll):
                os.environ["ORT_CUDA_PLUGIN_PATH"] = plugin_dll
            from models.quantization.kv_cache_calibration import calibrate_kv_scales  # type: ignore[import-not-found]

            calibrate_kv_scales(
                model_path=str(out_dir / "model.onnx"),
                tokenizer_path=str(hf_dir),
                out_json=str(scales_dst),
                quant_type="int8_per_channel",
                method=calib_method,
                target_seq=calib_seq_len,
                num_seqs=calib_num_seqs,
                k_rotary_envelope=False,
            )
            kv_scales = json.loads(scales_dst.read_text(encoding="utf-8"))
            shared_inits, swa_visits, target_info = build_target_onnx(
                target_gr,
                target_dst_name,
                out_dir,
                device,
                cpu_embed=cpu_embed,
                kv_scales=kv_scales,
                reuse_small_weights=True,
            )
    finally:
        dspark_gr.close()
        target_gr.close()

    small_meta_file = out_dir / "gguf_small_weights_meta.json"
    if small_meta_file.exists():
        small_meta_file.unlink()

    genai_cfg = make_genai_config(
        shared_inits,
        swa_visits,
        target_info,
        dspark_info,
        variant_name=variant_name,
        target_gguf_bytes=target_gguf.stat().st_size,
        cpu_embed=cpu_embed,
        use_int8_kv=int8_kv,
        max_context_length=min(rope_max_positions, 262144),
        default_num_blocks=default_num_blocks,
    )
    (out_dir / "genai_config.json").write_text(json.dumps(genai_cfg, indent=2) + "\n", encoding="utf-8")

    if int8_kv:
        from dspark_kv_calibration import apply_int8_kv_to_dspark_package, calibrate_dspark_kv_scales  # noqa: PLC0415

        dspark_scales_path = out_dir / "dspark_kv_scales_int8_per_channel.json"
        if dspark_kv_scales_json is not None and dspark_kv_scales_json.is_file():
            shutil.copy2(dspark_kv_scales_json, dspark_scales_path)
            dspark_scales = json.loads(dspark_scales_path.read_text(encoding="utf-8"))
        else:
            dspark_scales = calibrate_dspark_kv_scales(
                out_dir,
                out_json=dspark_scales_path,
                method=calib_method,
                num_seqs=calib_num_seqs,
                target_seq=calib_seq_len,
                ort_lib_dir=ort_lib_dir,
                plugin_dll=plugin_dll,
            )
        is_256k = rope_max_positions >= 262144
        apply_int8_kv_to_dspark_package(
            out_dir,
            dspark_scales,
            num_blocks_24g=1410 if is_256k else 705,
            label_24g="256k" if is_256k else "128k",
        )

    manifest = {
        "variant": variant_name,
        "target_gguf": target_dst_name,
        "dspark_gguf": dspark_dst_name,
        "hf_source": str(hf_dir),
        "cpu_embedding": cpu_embed,
        "kv_cache_scheme": "int8_per_channel" if int8_kv else "bf16",
        "dspark_kv_cache_scheme": "int8_per_channel" if int8_kv else "bf16",
        "swa_visits_count": len(swa_visits),
        "full_visits_count": 48 - len(swa_visits),
        "small_weights_bytes": (out_dir / "gguf_small_weights.data").stat().st_size,
        "dspark_data_bytes": (out_dir / "dspark.onnx.data").stat().st_size,
    }
    (out_dir / "package_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    elapsed = time.perf_counter() - t0
    print(f"[{variant_name}] Exported ONNX package to {out_dir} in {elapsed:.2f}s: {json.dumps(manifest)}")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf-dir", type=Path, required=True, help="Directory containing Inkling-2-Mini GGUF files")
    parser.add_argument("--hf-dir", type=Path, required=True, help="Directory containing Inkling-2-Mini HF tokenizer/config assets")
    parser.add_argument("--dspark-gguf", type=Path, help="Optional explicit DSpark GGUF path")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["IQ4_XS", "Q4_K_M"],
        help="Quantization variants to convert (e.g. UD-IQ2_XXS UD-IQ3_XXS UD-IQ4_XS UD-Q3_K_XL UD-Q4_K_M)",
    )
    parser.add_argument("--out-root", type=Path, required=True, help="Root output directory for exported ONNX packages")
    parser.add_argument("--out-name-template", default="", help="Optional output folder template using {var}, e.g. Inkling-2-Mini-{var}-ONNX-INT8KV")
    parser.add_argument("--cpu-embed", action="store_true", help="Export standalone CPU GatherPacked embedding.onnx")
    parser.add_argument("--int8-kv", action="store_true", help="Enable per-channel INT8 KV cache")
    parser.add_argument("--kv-scales-json", type=Path, default=None, help="Optional pre-calibrated kv_scales_int8_per_channel.json")
    parser.add_argument("--dspark-kv-scales-json", type=Path, default=None, help="Optional pre-calibrated dspark_kv_scales_int8_per_channel.json")
    parser.add_argument("--ort-lib-dir", default=os.environ.get("ORT_LIB_DIR", ""))
    parser.add_argument("--plugin", default=os.environ.get("ORT_CUDA_PLUGIN_PATH", ""))
    parser.add_argument("--calib-method", default="mse")
    parser.add_argument("--calib-num-seqs", type=int, default=8)
    parser.add_argument("--calib-seq-len", type=int, default=2048)
    parser.add_argument("--rope-max-positions", type=int, default=262400)
    parser.add_argument("--num-blocks", type=int, default=180)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument(
        "--dspark-shortlist-vocab",
        type=int,
        default=0,
        help="SuperBPE shortlist size: 0 for full vocabulary, otherwise a multiple of 64 that fits all special tokens.",
    )
    args = parser.parse_args()

    dspark_path = args.dspark_gguf or (args.gguf_dir / "dspark-Inkling-2-Mini-Q8_0.gguf")
    if not dspark_path.is_file():
        raise FileNotFoundError(f"DSpark GGUF not found: {dspark_path}")

    for var in args.variants:
        clean_var = var[len("Inkling-2-Mini-") :] if var.startswith("Inkling-2-Mini-") else var
        cands = [
            args.gguf_dir / f"Inkling-2-Mini-{clean_var}.gguf",
            args.gguf_dir / f"Inkling-2-Mini-UD-{clean_var}.gguf",
            args.gguf_dir / f"{var}.gguf",
        ]
        cand = next((p for p in cands if p.is_file()), None)
        if cand is None:
            raise FileNotFoundError(f"Target GGUF for variant {var!r} not found under {args.gguf_dir}")
        if args.out_name_template:
            folder_name = args.out_name_template.format(var=clean_var)
        elif args.int8_kv:
            folder_name = f"Inkling-2-Mini-ONNX-{clean_var}-INT8KV"
        else:
            folder_name = f"Inkling-2-Mini-ONNX-{clean_var}"
        out_dir = args.out_root / folder_name
        export_variant(
            clean_var,
            cand,
            dspark_path,
            args.hf_dir,
            out_dir,
            cpu_embed=args.cpu_embed,
            int8_kv=args.int8_kv,
            kv_scales_json=args.kv_scales_json,
            dspark_kv_scales_json=args.dspark_kv_scales_json,
            calib_method=args.calib_method,
            calib_num_seqs=args.calib_num_seqs,
            calib_seq_len=args.calib_seq_len,
            ort_lib_dir=args.ort_lib_dir,
            plugin_dll=args.plugin,
            rope_max_positions=args.rope_max_positions,
            default_num_blocks=args.num_blocks,
            top_k=args.top_k,
            dspark_shortlist_vocab=args.dspark_shortlist_vocab,
        )


if __name__ == "__main__":
    main()
