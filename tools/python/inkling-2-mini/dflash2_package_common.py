#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Shared Inkling-2-Mini DFlash 2 ONNX exporter and 256K runtime-profile configuration helpers."""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper
from safetensors import safe_open

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from build_package_gguf import (  # noqa: E402
    PAGED_BLOCK_SIZE,
    STATE_UPDATE_CAPACITY,
    TARGET_AUX_TAP_LAYER_IDS,
    ExternalBlobWriter,
)
from build_package_int4 import (  # noqa: E402
    prepack_int4_mixed_gemm_gpu,
    quantize_int4_block32_mse_gpu,
)

TRELLIS_DESC = [1, 128, 1, 1, 128, 1, 0]
DEFAULT_CONTEXT_LEN = 262144
DEFAULT_ROPE_MAX_POS = 262400
DEFAULT_NUM_BLOCKS_256K = 1410


def validate_rope_max_positions(rope_max_positions: int) -> None:
    if rope_max_positions < DEFAULT_ROPE_MAX_POS:
        raise ValueError(
            f"rope_max_positions must be at least {DEFAULT_ROPE_MAX_POS} for the fixed 256K package "
            "and its DFlash 2 draft-query RoPE allowance."
        )


def exl3_type(rate: float, experts: bool = False) -> int:
    """ORT packed_type for an EXL3 rate (MoEPacked supports 1..6, 2.5, 3.5; MatMulPacked also 7..8)."""
    if rate in (2.5, 3.5):
        return 120 + int(rate)
    if float(rate).is_integer() and 1 <= rate <= (6 if experts else 8):
        return 110 + int(rate)
    raise ValueError(f"Unsupported EXL3 {'expert ' if experts else ''}bitrate {rate}")


def validate_target_layer_ids(target_layer_ids: list[int]) -> None:
    """The target emits `aux_hidden_states` for a fixed ordered tap list; the drafter must consume exactly it.

    A drafter with a different ordered list of the same length would pass the aux width check while
    reading every tap from the wrong layer.
    """
    if list(target_layer_ids) != list(TARGET_AUX_TAP_LAYER_IDS):
        raise ValueError(
            f"DFlash 2 target_layer_ids {list(target_layer_ids)} do not match the ordered taps the target "
            f"emits in aux_hidden_states {list(TARGET_AUX_TAP_LAYER_IDS)}"
        )


def build_dflash2_onnx(
    dflash2_dir: Path,
    base_inits: dict[str, TensorProto],
    exl3_proj_info: dict[str, tuple[float, int, int]] | None,
    embed_norm_f32: np.ndarray,
    unpadded_vocab: int,
    out_dir: Path,
    device: torch.device,
    *,
    rope_max_positions: int = DEFAULT_ROPE_MAX_POS,
    quant_mode: str = "int4",
    apply_embed_norm: bool = False,
    gguf_lm_head: tuple[TensorProto, int] | None = None,
) -> dict[str, Any]:
    """Build `dflash2.onnx` + `dflash2.onnx.data` for Inkling-2-Mini-DFlash2 sharing EXL3 or GGUF `lm_head`."""
    validate_rope_max_positions(rope_max_positions)
    t0 = time.perf_counter()
    dcfg = json.loads((dflash2_dir / "config.json").read_text(encoding="utf-8"))
    dfl = dcfg["dflash_config"]

    hidden = int(dcfg["hidden_size"])
    num_layers = int(dcfg["num_hidden_layers"])
    num_heads = int(dcfg["num_attention_heads"])
    num_kv_heads = int(dcfg["num_key_value_heads"])
    head_dim = int(dcfg["head_dim"])
    inter_size = int(dcfg["intermediate_size"])
    rms_eps = float(dcfg["rms_norm_eps"])
    rope_theta = float(dcfg["rope_parameters"]["rope_theta"])
    sliding_window = int(dcfg["sliding_window"]) if dcfg.get("use_sliding_window") else -1
    is_causal = 1 if bool(dcfg.get("is_causal", False)) else 0

    block_size = int(dfl["block_size"])
    n_spec = block_size - 1
    taps = int(dfl["conv_kernel_size"])
    if taps != 2:
        raise ValueError(f"Expected conv_kernel_size=2, got {taps}")
    group_size = int(dfl["conv_group_size"])
    num_groups = hidden // group_size
    selector_rank = int(dfl["selector_rank"])
    top_k = int(dfl["selector_top_k"])
    mask_token_id = int(dfl["mask_token_id"])
    if not (0 <= mask_token_id < unpadded_vocab):
        raise ValueError(f"mask_token_id ({mask_token_id}) must be in [0, {unpadded_vocab})")
    target_layer_ids = [int(x) for x in dfl["target_layer_ids"]]
    validate_target_layer_ids(target_layer_ids)
    aux_hidden_size = hidden * len(target_layer_ids)
    softcap = float(dfl.get("final_logit_softcapping", 0.0))
    softcap_mode = str(dfl.get("selector_softcap_mode", "before_correction"))
    if softcap_mode not in ("before_correction", "after_correction"):
        raise ValueError(f"Unsupported selector_softcap_mode: {softcap_mode}")

    weights: dict[str, torch.Tensor] = {}
    for shard in sorted(dflash2_dir.glob("*.safetensors")):
        with safe_open(str(shard), framework="pt") as f:
            for k in f.keys():  # noqa: SIM118
                weights[k] = f.get_tensor(k)

    blob = ExternalBlobWriter(out_dir, "dflash2.onnx.data")
    if gguf_lm_head is not None:
        inits: dict[str, TensorProto] = {gguf_lm_head[0].name: gguf_lm_head[0]}
    else:
        inits = {
            "lm_head.trellis": base_inits["lm_head.trellis"],
            "lm_head.suh": base_inits["lm_head.suh"],
            "lm_head.svh": base_inits["lm_head.svh"],
        }
    nodes: list[onnx.NodeProto] = []
    const_cache: dict[tuple[Any, ...], str] = {}

    def const_i64(vals: Any) -> str:
        arr = np.asarray(vals, dtype=np.int64)
        key = ("i64", arr.shape, arr.tobytes())
        if key not in const_cache:
            name = f"dflash2.const.{len(const_cache)}"
            inits[name] = numpy_helper.from_array(arr, name)
            const_cache[key] = name
        return const_cache[key]

    def const_f32(vals: Any) -> str:
        arr = np.asarray(vals, dtype=np.float32)
        key = ("f32", arr.shape, arr.tobytes())
        if key not in const_cache:
            name = f"dflash2.const.{len(const_cache)}"
            inits[name] = numpy_helper.from_array(arr, name)
            const_cache[key] = name
        return const_cache[key]

    def write_bf16(name: str, tensor: torch.Tensor) -> str:
        arr_f32 = tensor.detach().float().cpu().numpy()
        inits[name] = blob.write_bf16(arr_f32, name)
        return name

    def emit_linear(name: str, x: str, w_out_in: torch.Tensor, *, quantize: bool = True) -> str:
        out_f, in_f = int(w_out_in.shape[0]), int(w_out_in.shape[1])
        out = f"{name}/output_0"
        if quantize and quant_mode == "int4" and out_f % 64 == 0 and in_f % 32 == 0:
            qw, sc_bf16 = quantize_int4_block32_mse_gpu(w_out_in.to(device=device, dtype=torch.float32))
            packed = prepack_int4_mixed_gemm_gpu(qw).cpu().numpy().reshape(out_f, in_f // 32, 16)
            sc_u16 = sc_bf16.view(torch.uint16).cpu().numpy()
            w_pfx = name.lstrip("/").replace("/", ".")
            q_name = f"{w_pfx}.weight_Q4"
            s_name = f"{w_pfx}.weight_scales"
            inits[q_name] = blob.write_raw(packed.tobytes(), TensorProto.UINT8, list(packed.shape), q_name)
            inits[s_name] = blob.write_raw(sc_u16.tobytes(), TensorProto.BFLOAT16, list(sc_u16.shape), s_name)
            nodes.append(
                helper.make_node(
                    "MatMulNBits",
                    [x, q_name, s_name],
                    [out],
                    name=name,
                    domain="com.microsoft",
                    bits=4,
                    block_size=32,
                    K=in_f,
                    N=out_f,
                    weight_prepacked=1,
                )
            )
        else:
            w_name = name.lstrip("/").replace("/", ".") + ".weight"
            write_bf16(w_name, w_out_in.T.contiguous())
            nodes.append(helper.make_node("MatMul", [x, w_name], [out], name=name))
        return out

    def emit_rms_norm(name: str, x: str, w_t: torch.Tensor) -> str:
        w_name = name.lstrip("/").replace("/", ".") + ".weight"
        write_bf16(w_name, w_t)
        out = f"{name}/output_0"
        nodes.append(
            helper.make_node(
                "SimplifiedLayerNormalization",
                [x, w_name],
                [out],
                name=name,
                axis=-1,
                epsilon=rms_eps,
                stash_type=1,
            )
        )
        return out

    def emit_skip_rms_norm(
        name: str, root: str, skip: str, w_t: torch.Tensor, *, want_sum: bool = True
    ) -> tuple[str, str | None]:
        w_name = name.lstrip("/").replace("/", ".") + ".weight"
        write_bf16(w_name, w_t)
        out = f"{name}/output_0"
        sum_out = f"{name}/output_3"
        outs = [out, "", "", sum_out] if want_sum else [out]
        nodes.append(
            helper.make_node(
                "SkipSimplifiedLayerNormalization",
                [root, skip, w_name],
                outs,
                name=name,
                domain="com.microsoft",
                epsilon=rms_eps,
            )
        )
        return out, (sum_out if want_sum else None)

    # RoPE cos/sin caches [rope_max_positions, head_dim // 2] BF16
    inv_freq = 1.0 / (rope_theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    pos = np.arange(rope_max_positions, dtype=np.float64)[:, None]
    freqs = pos * inv_freq[None, :]
    inits["dflash2.cos_cache"] = blob.write_bf16(np.cos(freqs).astype(np.float32), "dflash2.cos_cache")
    inits["dflash2.sin_cache"] = blob.write_bf16(np.sin(freqs).astype(np.float32), "dflash2.sin_cache")

    # Context path: aux_hidden_states [num_ctx, 9216] -> fc -> hidden_norm
    ctx = emit_linear("/dflash2/fc/MatMul", "aux_hidden_states", weights["fc.weight"], quantize=True)
    ctx_n = emit_rms_norm("/dflash2/hidden_norm", ctx, weights["hidden_norm.weight"])

    # Query embedding input (optionally apply target embed_norm)
    if apply_embed_norm:
        inits["dflash2.embed_norm.weight"] = blob.write_bf16(embed_norm_f32, "dflash2.embed_norm.weight")
        emb = "/dflash2/embed_norm/output_0"
        nodes.append(
            helper.make_node(
                "SimplifiedLayerNormalization",
                ["inputs_embeds", "dflash2.embed_norm.weight"],
                [emb],
                name="/dflash2/embed_norm",
                axis=-1,
                epsilon=rms_eps,
                stash_type=1,
            )
        )
    else:
        emb = "inputs_embeds"

    # Block shift mask & varlen conv offsets (exact match to DFlash2Builder._block_shift_mask)
    nodes.append(
        helper.make_node("Shape", [emb], ["/dflash2/conv_mask/Shape/output_0"], name="/dflash2/conv_mask/Shape")
    )
    nodes.append(
        helper.make_node(
            "Gather",
            ["/dflash2/conv_mask/Shape/output_0", const_i64(0)],
            ["/dflash2/conv_mask/Gather/output_0"],
            name="/dflash2/conv_mask/Gather",
        )
    )
    rows_scalar = "/dflash2/conv_mask/Gather/output_0"
    nodes.append(
        helper.make_node(
            "Range",
            [const_i64(0), rows_scalar, const_i64(1)],
            ["/dflash2/conv_mask/Range/output_0"],
            name="/dflash2/conv_mask/Range",
        )
    )
    nodes.append(
        helper.make_node(
            "Mod",
            ["/dflash2/conv_mask/Range/output_0", const_i64(block_size)],
            ["/dflash2/conv_mask/Mod/output_0"],
            name="/dflash2/conv_mask/Mod",
        )
    )
    nodes.append(
        helper.make_node(
            "Greater",
            ["/dflash2/conv_mask/Mod/output_0", const_i64(0)],
            ["/dflash2/conv_mask/Greater/output_0"],
            name="/dflash2/conv_mask/Greater",
        )
    )
    nodes.append(
        helper.make_node(
            "Cast",
            ["/dflash2/conv_mask/Greater/output_0"],
            ["/dflash2/conv_mask/Cast/output_0"],
            name="/dflash2/conv_mask/Cast",
            to=int(TensorProto.BFLOAT16),
        )
    )
    shift_mask = "/dflash2/conv_mask/Reshape/output_0"
    nodes.append(
        helper.make_node(
            "Reshape",
            ["/dflash2/conv_mask/Cast/output_0", const_i64([-1, 1])],
            [shift_mask],
            name="/dflash2/conv_mask/Reshape",
        )
    )

    starts = "/dflash2/conv_offsets/Range/output_0"
    nodes.append(
        helper.make_node(
            "Range", [const_i64(0), rows_scalar, const_i64(block_size)], [starts], name="/dflash2/conv_offsets/Range"
        )
    )
    nodes.append(
        helper.make_node(
            "Add", [rows_scalar, const_i64(1)], ["/dflash2/conv_offsets/End/output_0"], name="/dflash2/conv_offsets/End"
        )
    )
    nodes.append(
        helper.make_node(
            "Range",
            [const_i64(0), "/dflash2/conv_offsets/End/output_0", const_i64(1)],
            ["/dflash2/conv_offsets/BoundaryRange/output_0"],
            name="/dflash2/conv_offsets/BoundaryRange",
        )
    )
    nodes.append(
        helper.make_node(
            "Slice",
            [
                "/dflash2/conv_offsets/BoundaryRange/output_0",
                const_i64([-1]),
                const_i64([np.iinfo(np.int64).max]),
                const_i64([0]),
            ],
            ["/dflash2/conv_offsets/last/output_0"],
            name="/dflash2/conv_offsets/last",
        )
    )
    nodes.append(
        helper.make_node(
            "Concat",
            [starts, "/dflash2/conv_offsets/last/output_0"],
            ["/dflash2/conv_offsets/Concat/output_0"],
            name="/dflash2/conv_offsets/Concat",
            axis=0,
        )
    )
    conv_offsets = "/dflash2/conv_offsets/Cast/output_0"
    nodes.append(
        helper.make_node(
            "Cast",
            ["/dflash2/conv_offsets/Concat/output_0"],
            [conv_offsets],
            name="/dflash2/conv_offsets/Cast",
            to=int(TensorProto.INT32),
        )
    )
    nodes.append(
        helper.make_node(
            "Sub", [starts, const_i64(1)], ["/dflash2/conv_seed/Sub/output_0"], name="/dflash2/conv_seed/Sub"
        )
    )
    conv_seed_idx = "/dflash2/conv_seed/Max/output_0"
    nodes.append(
        helper.make_node(
            "Max", ["/dflash2/conv_seed/Sub/output_0", const_i64(0)], [conv_seed_idx], name="/dflash2/conv_seed/Max"
        )
    )

    def emit_dyn_conv_deltas(prefix: str, x: str, kp_w: torch.Tensor) -> str:
        proj = emit_linear(f"{prefix}/kernel_projection/MatMul", x, kp_w, quantize=False)
        flat = f"{prefix}/kernel_projection/Reshape/output_0"
        nodes.append(
            helper.make_node(
                "Reshape",
                [proj, const_i64([-1, 2 * taps, num_groups])],
                [flat],
                name=f"{prefix}/kernel_projection/Reshape",
            )
        )
        return flat

    def emit_varlen_grouped_conv(prefix: str, x: str, delta_flat: str, delta_offset: int, base_k: torch.Tensor) -> str:
        w_name = f"{prefix.lstrip('/').replace('/', '.')}.base_kernel"
        # base_k: [taps=2, hidden] -> flip(0).T.unsqueeze(1) = [hidden, 1, 2]
        write_bf16(w_name, base_k.reshape(taps, hidden).flip(0).T.unsqueeze(1).contiguous())
        seed = f"{prefix}/state/Gather/output_0"
        nodes.append(helper.make_node("Gather", [x, conv_seed_idx], [seed], name=f"{prefix}/state/Gather", axis=0))
        state = f"{prefix}/state/Unsqueeze/output_0"
        nodes.append(helper.make_node("Unsqueeze", [seed, const_i64([2])], [state], name=f"{prefix}/state/Unsqueeze"))
        out = f"{prefix}/VarlenCausalConvWithState/output_0"
        final_st = f"{prefix}/VarlenCausalConvWithState/output_1"
        nodes.append(
            helper.make_node(
                "VarlenCausalConvWithState",
                [x, w_name, conv_offsets, "", state, "", delta_flat, shift_mask],
                [out, final_st],
                name=f"{prefix}/VarlenCausalConvWithState",
                domain="com.microsoft",
                activation="none",
                group_size=group_size,
                delta_offset=delta_offset,
            )
        )
        return out

    # 5 DFlash 2 transformer layers
    hidden_t, residual = emb, None
    for i in range(num_layers):
        p = f"/dflash2/layers.{i}"
        if residual is None:
            x = emit_rms_norm(f"{p}/input_layernorm", hidden_t, weights[f"layers.{i}.input_layernorm.weight"])
            residual = hidden_t
        else:
            x, residual = emit_skip_rms_norm(
                f"{p}/input_layernorm", residual, hidden_t, weights[f"layers.{i}.input_layernorm.weight"]
            )

        attn_delta = emit_dyn_conv_deltas(
            f"{p}/attention_conv", x, weights[f"layers.{i}.attention_conv.kernel_projection.weight"]
        )
        x = emit_varlen_grouped_conv(
            f"{p}/attention_conv/prepare", x, attn_delta, 0, weights[f"layers.{i}.attention_conv.base_kernel"][0]
        )

        # Packed QKV across [x; ctx_n] -> Gather(qkv_row_map) -> PagedAttention -> Gather(block_row_index) -> o_proj
        qkv_rows = f"{p}/attn/qkv_rows/Concat/output_0"
        nodes.append(helper.make_node("Concat", [x, ctx_n], [qkv_rows], name=f"{p}/attn/qkv_rows/Concat", axis=0))
        qkv_w = torch.cat(
            [weights[f"layers.{i}.self_attn.{proj}.weight"] for proj in ("q_proj", "k_proj", "v_proj")], dim=0
        )
        qkv = emit_linear(f"{p}/attn/qkv_proj/MatMul", qkv_rows, qkv_w, quantize=True)
        qkv_packed = f"{p}/attn/qkv_gather/output_0"
        nodes.append(
            helper.make_node("Gather", [qkv, "qkv_row_map"], [qkv_packed], name=f"{p}/attn/qkv_gather", axis=0)
        )

        q_norm = write_bf16(
            f"dflash2.layers.{i}.self_attn.q_norm.weight", weights[f"layers.{i}.self_attn.q_norm.weight"]
        )
        k_norm = write_bf16(
            f"dflash2.layers.{i}.self_attn.k_norm.weight", weights[f"layers.{i}.self_attn.k_norm.weight"]
        )
        attn_out = f"{p}/attn/PagedAttention/output_0"
        nodes.append(
            helper.make_node(
                "PagedAttention",
                [
                    qkv_packed,
                    "",
                    "",
                    f"past_key_values.{i}.key",
                    f"past_key_values.{i}.value",
                    "cumulative_sequence_lengths",
                    "past_sequence_lengths",
                    "block_table",
                    "dflash2.cos_cache",
                    "dflash2.sin_cache",
                    "",
                    "",
                    q_norm,
                    k_norm,
                    "",
                    "",
                    "attention_metadata",
                ],
                [attn_out, f"present.{i}.key", f"present.{i}.value"],
                name=f"{p}/attn/PagedAttention",
                domain="com.microsoft",
                num_heads=num_heads,
                kv_num_heads=num_kv_heads,
                local_window_size=sliding_window,
                is_causal=is_causal,
                do_rotary=1,
                rotary_interleaved=0,
                qk_norm_epsilon=rms_eps,
            )
        )
        block_out = f"{p}/attn/out_gather/output_0"
        nodes.append(
            helper.make_node("Gather", [attn_out, "block_row_index"], [block_out], name=f"{p}/attn/out_gather", axis=0)
        )
        attn_proj = emit_linear(
            f"{p}/attn/o_proj/MatMul", block_out, weights[f"layers.{i}.self_attn.o_proj.weight"], quantize=True
        )
        attn_proj = emit_varlen_grouped_conv(
            f"{p}/attention_conv/finish",
            attn_proj,
            attn_delta,
            taps,
            weights[f"layers.{i}.attention_conv.base_kernel"][1],
        )

        y, residual = emit_skip_rms_norm(
            f"{p}/post_attention_layernorm", residual, attn_proj, weights[f"layers.{i}.post_attention_layernorm.weight"]
        )

        mlp_delta = emit_dyn_conv_deltas(f"{p}/mlp_conv", y, weights[f"layers.{i}.mlp_conv.kernel_projection.weight"])
        y = emit_varlen_grouped_conv(
            f"{p}/mlp_conv/prepare", y, mlp_delta, 0, weights[f"layers.{i}.mlp_conv.base_kernel"][0]
        )
        gu_w = torch.cat(
            (weights[f"layers.{i}.mlp.gate_proj.weight"], weights[f"layers.{i}.mlp.up_proj.weight"]), dim=0
        )
        gu = emit_linear(f"{p}/mlp/gate_up_proj/MatMul", y, gu_w, quantize=True)
        gate_t, up_t = f"{p}/mlp/gate/output_0", f"{p}/mlp/up/output_0"
        nodes.append(
            helper.make_node(
                "Split",
                [gu, const_i64([inter_size, inter_size])],
                [gate_t, up_t],
                name=f"{p}/mlp/gate_up_proj/Split",
                axis=-1,
            )
        )
        sig_t = f"{p}/mlp/act/Sigmoid/output_0"
        silu_t = f"{p}/mlp/act/Mul/output_0"
        prod_t = f"{p}/mlp/act/MulUp/output_0"
        nodes.append(helper.make_node("Sigmoid", [gate_t], [sig_t], name=f"{p}/mlp/act/Sigmoid"))
        nodes.append(helper.make_node("Mul", [gate_t, sig_t], [silu_t], name=f"{p}/mlp/act/Mul"))
        nodes.append(helper.make_node("Mul", [silu_t, up_t], [prod_t], name=f"{p}/mlp/act/MulUp"))
        m_out = emit_linear(
            f"{p}/mlp/down_proj/MatMul", prod_t, weights[f"layers.{i}.mlp.down_proj.weight"], quantize=True
        )
        hidden_t = emit_varlen_grouped_conv(
            f"{p}/mlp_conv/finish", m_out, mlp_delta, taps, weights[f"layers.{i}.mlp_conv.base_kernel"][1]
        )

    assert residual is not None
    final, _ = emit_skip_rms_norm("/dflash2/norm", residual, hidden_t, weights["norm.weight"], want_sum=False)

    # Candidate selection + Inkling after_correction softcap
    h3 = "/dflash2/select/Reshape/output_0"
    nodes.append(
        helper.make_node("Reshape", [final, const_i64([-1, block_size, hidden])], [h3], name="/dflash2/select/Reshape")
    )
    sl = "/dflash2/select/Slice/output_0"
    nodes.append(
        helper.make_node(
            "Slice", [h3, const_i64([1]), const_i64([block_size]), const_i64([1])], [sl], name="/dflash2/select/Slice"
        )
    )
    hsel = "/dflash2/select/Flatten/output_0"
    nodes.append(helper.make_node("Reshape", [sl, const_i64([-1, hidden])], [hsel], name="/dflash2/select/Flatten"))

    # Shared LM head (EXL3 5-bpw or GGUF MatMulPacked; softcap before_correction only if configured)
    if gguf_lm_head is not None:
        lm_tp, lm_ggml_type = gguf_lm_head
        lm_kwargs: dict[str, Any] = {
            "K": hidden,
            "N": unpadded_vocab,
            "packed_type": int(lm_ggml_type),
            "activation_type": "softcap" if (softcap > 0.0 and softcap_mode == "before_correction") else "none",
            "output_dtype": int(TensorProto.FLOAT),
        }
        if softcap > 0.0 and softcap_mode == "before_correction":
            lm_kwargs["softcap"] = softcap
        logits_valid = "/dflash2/lm_head/MatMulPacked/output_0"
        nodes.append(
            helper.make_node(
                "MatMulPacked",
                [hsel, lm_tp.name],
                [logits_valid],
                name="/dflash2/lm_head/MatMulPacked",
                domain="com.microsoft",
                **lm_kwargs,
            )
        )
    else:
        assert exl3_proj_info is not None
        lm_rate, lm_k, lm_n = exl3_proj_info["lm_head"]
        lm_kwargs = {
            "K": lm_k,
            "N": lm_n,
            "packed_type": exl3_type(lm_rate),
            "trellis_desc": TRELLIS_DESC,
            "activation_type": "softcap" if (softcap > 0.0 and softcap_mode == "before_correction") else "none",
            "output_dtype": int(TensorProto.FLOAT),
        }
        if softcap > 0.0 and softcap_mode == "before_correction":
            lm_kwargs["softcap"] = softcap
        logits_pad = "/dflash2/lm_head/MatMulPacked/output_0"
        nodes.append(
            helper.make_node(
                "MatMulPacked",
                [hsel, "lm_head.trellis", "", "lm_head.suh", "lm_head.svh"],
                [logits_pad],
                name="/dflash2/lm_head/MatMulPacked",
                domain="com.microsoft",
                **lm_kwargs,
            )
        )
        logits_valid = "/dflash2/lm_head/Slice/output_0"
        nodes.append(
            helper.make_node(
                "Slice",
                [logits_pad, const_i64([0]), const_i64([unpadded_vocab]), const_i64([1])],
                [logits_valid],
                name="/dflash2/lm_head/Slice",
            )
        )

    vals, idx = "/dflash2/topk/values", "/dflash2/topk/indices"
    nodes.append(
        helper.make_node(
            "TopK",
            [logits_valid, const_i64([top_k])],
            [vals, idx],
            name="/dflash2/topk/TopK",
            axis=-1,
            largest=1,
            sorted=1,
        )
    )
    cand = "/dflash2/topk/cand/output_0"
    unary_logits = "/dflash2/topk/unary/output_0"
    nodes.append(helper.make_node("Reshape", [idx, const_i64([-1, n_spec, top_k])], [cand], name="/dflash2/topk/cand"))
    nodes.append(
        helper.make_node("Reshape", [vals, const_i64([-1, n_spec, top_k])], [unary_logits], name="/dflash2/topk/unary")
    )

    hp = emit_linear(
        "/dflash2/selector/hidden_projection/MatMul",
        hsel,
        weights["candidate_selector.hidden_projection.weight"],
        quantize=False,
    )
    hp3 = "/dflash2/selector/hp/output_0"
    nodes.append(
        helper.make_node("Reshape", [hp, const_i64([-1, n_spec, 1, selector_rank])], [hp3], name="/dflash2/selector/hp")
    )

    ids2 = "/dflash2/selector/ids/output_0"
    nodes.append(
        helper.make_node("Reshape", ["input_ids", const_i64([-1, block_size])], [ids2], name="/dflash2/selector/ids")
    )
    anchor = "/dflash2/selector/anchor/output_0"
    nodes.append(
        helper.make_node(
            "Slice", [ids2, const_i64([0]), const_i64([1]), const_i64([1])], [anchor], name="/dflash2/selector/anchor"
        )
    )
    anchor3 = "/dflash2/selector/anchor3/output_0"
    nodes.append(
        helper.make_node("Reshape", [anchor, const_i64([-1, 1, 1])], [anchor3], name="/dflash2/selector/anchor3")
    )
    anchor_tiled = "/dflash2/selector/anchor_tile/output_0"
    nodes.append(
        helper.make_node(
            "Tile", [anchor3, const_i64([1, 1, top_k])], [anchor_tiled], name="/dflash2/selector/anchor_tile"
        )
    )
    prev_tail = "/dflash2/selector/prev_tail/output_0"
    nodes.append(
        helper.make_node(
            "Slice",
            [cand, const_i64([0]), const_i64([n_spec - 1]), const_i64([1])],
            [prev_tail],
            name="/dflash2/selector/prev_tail",
        )
    )
    prev = "/dflash2/selector/prev/output_0"
    nodes.append(helper.make_node("Concat", [anchor_tiled, prev_tail], [prev], name="/dflash2/selector/prev", axis=1))

    pred_cb = write_bf16(
        "dflash2.candidate_selector.predecessor_codebook", weights["candidate_selector.predecessor_codebook"]
    )
    succ_cb = write_bf16(
        "dflash2.candidate_selector.successor_codebook", weights["candidate_selector.successor_codebook"]
    )
    pred = "/dflash2/selector/pred_gather/output_0"
    succ = "/dflash2/selector/succ_gather/output_0"
    nodes.append(helper.make_node("Gather", [pred_cb, prev], [pred], name="/dflash2/selector/pred_gather", axis=0))
    nodes.append(helper.make_node("Gather", [succ_cb, cand], [succ], name="/dflash2/selector/succ_gather", axis=0))
    pw = "/dflash2/selector/pw/output_0"
    nodes.append(helper.make_node("Mul", [pred, hp3], [pw], name="/dflash2/selector/pw"))
    succ_t = "/dflash2/selector/succ_t/output_0"
    nodes.append(helper.make_node("Transpose", [succ], [succ_t], name="/dflash2/selector/succ_t", perm=[0, 1, 3, 2]))
    pair = "/dflash2/selector/pair/output_0"
    nodes.append(helper.make_node("MatMul", [pw, succ_t], [pair], name="/dflash2/selector/pair"))
    pair32 = "/dflash2/selector/pair_cast/output_0"
    nodes.append(
        helper.make_node("Cast", [pair], [pair32], name="/dflash2/selector/pair_cast", to=int(TensorProto.FLOAT))
    )
    unary4 = "/dflash2/selector/unary4/output_0"
    nodes.append(
        helper.make_node(
            "Reshape", [unary_logits, const_i64([-1, n_spec, 1, top_k])], [unary4], name="/dflash2/selector/unary4"
        )
    )

    if softcap > 0.0 and softcap_mode == "after_correction":
        raw_scores = "/dflash2/selector/raw_scores/output_0"
        scaled = "/dflash2/selector/softcap_div/output_0"
        tanhed = "/dflash2/selector/softcap_tanh/output_0"
        nodes.append(helper.make_node("Add", [pair32, unary4], [raw_scores], name="/dflash2/selector/raw_scores"))
        nodes.append(
            helper.make_node(
                "Mul", [raw_scores, const_f32([1.0 / softcap])], [scaled], name="/dflash2/selector/softcap_div"
            )
        )
        nodes.append(helper.make_node("Tanh", [scaled], [tanhed], name="/dflash2/selector/softcap_tanh"))
        nodes.append(
            helper.make_node("Mul", [tanhed, const_f32([softcap])], ["draft_scores"], name="/dflash2/selector/scores")
        )
    else:
        nodes.append(helper.make_node("Add", [pair32, unary4], ["draft_scores"], name="/dflash2/selector/scores"))

    nodes.append(
        helper.make_node(
            "Cast", [cand], ["draft_candidate_ids"], name="/dflash2/selector/cand_cast", to=int(TensorProto.INT32)
        )
    )
    blob.close()

    graph_inputs = [
        helper.make_tensor_value_info("aux_hidden_states", TensorProto.BFLOAT16, ["num_ctx", aux_hidden_size]),
        helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["num_block"]),
        helper.make_tensor_value_info("qkv_row_map", TensorProto.INT32, ["num_tokens"]),
        helper.make_tensor_value_info("block_row_index", TensorProto.INT32, ["num_block"]),
        helper.make_tensor_value_info("cumulative_sequence_lengths", TensorProto.INT32, ["batch_size_plus_1"]),
        helper.make_tensor_value_info("past_sequence_lengths", TensorProto.INT32, ["batch_size"]),
        helper.make_tensor_value_info("block_table", TensorProto.INT32, ["batch_size", "max_num_blocks"]),
        helper.make_tensor_value_info("inputs_embeds", TensorProto.BFLOAT16, ["num_block", hidden]),
        helper.make_tensor_value_info("attention_metadata", TensorProto.INT32, [3]),
    ]
    graph_outputs = [
        helper.make_tensor_value_info("draft_candidate_ids", TensorProto.INT32, ["batch_size", n_spec, top_k]),
        helper.make_tensor_value_info("draft_scores", TensorProto.FLOAT, ["batch_size", n_spec, top_k, top_k]),
    ]
    for i in range(num_layers):
        for suffix in ("key", "value"):
            graph_inputs.append(
                helper.make_tensor_value_info(
                    f"past_key_values.{i}.{suffix}",
                    TensorProto.BFLOAT16,
                    ["num_blocks", PAGED_BLOCK_SIZE, num_kv_heads, head_dim],
                )
            )
            graph_outputs.append(
                helper.make_tensor_value_info(
                    f"present.{i}.{suffix}",
                    TensorProto.BFLOAT16,
                    ["num_blocks", PAGED_BLOCK_SIZE, num_kv_heads, head_dim],
                )
            )

    graph = helper.make_graph(nodes, "inkling2_dflash2", graph_inputs, graph_outputs, list(inits.values()))
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
    )
    onnx.save(model, str(out_dir / "dflash2.onnx"))
    data_mb = (out_dir / "dflash2.onnx.data").stat().st_size / (1024 * 1024)
    print(
        f"  [DFlash2] Saved dflash2.onnx + dflash2.onnx.data ({data_mb:.1f} MiB, quant={quant_mode}, "
        f"embed_norm={apply_embed_norm}, softcap={softcap}@{softcap_mode}) in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )
    return {
        "num_hidden_layers": num_layers,
        "num_key_value_heads": num_kv_heads,
        "head_size": head_dim,
        "block_size": block_size,
        "num_draft_tokens": n_spec,
        "selector_top_k": top_k,
        "mask_token_id": mask_token_id,
        "sliding_window": sliding_window,
        "target_layer_ids": target_layer_ids,
        "quant_mode": quant_mode,
        "apply_embed_norm": apply_embed_norm,
    }


def build_runtime_profiles(expert_bytes_total: int, *, low_vram_cuda_graph: bool = False) -> list[dict[str, Any]]:
    """Build hardware-adaptive runtime profiles supporting up to 256K (`num_blocks = 1410`):
    - Limited VRAM (up to 24 GB discrete, up to 32 GB integrated free): INT8 KV (`model_int8kv.onnx`) +
      elastic MoE offload so full 256K fits cleanly without WDDM spill or OOM. The smallest discrete and integrated
      profiles also catch smaller devices, which would otherwise fall back to the FP16, fully resident base config.
    - Plentiful VRAM (32+ GB discrete, 32+ GB integrated free): FP16 KV (`model.onnx`), pure GPU
      without MoE offload.
    The base config enables CUDA graphs; the 12g/16g offload profiles turn them off unless `low_vram_cuda_graph`
    (only IQ4_XS hybrid CPU decode was validated under capture).
    """
    # Scale elastic reclaim with expert footprint (EXL3 3.10 ~8.6 GiB, EXL3 3.60 ~10 GiB, GGUF Q3/IQ4 ~11.4-13.1 GiB, Q4_K_M ~13.8 GiB)
    if expert_bytes_total > 13.4 * (1024**3):
        reclaim_24g = "6979321856"
    elif expert_bytes_total > 10 * (1024**3):
        reclaim_24g = "6442450944"
    else:
        reclaim_24g = "5368709120"
    reclaim_16g = "4294967296"
    reclaim_12g = "2147483648"

    def offload_opts(
        placement: str, reserve: str, working: str, pinned: str, reclaim: str, *, low_vram: bool = False
    ) -> dict[str, str]:
        opts = {
            "session.moe.offload.mode": "required",
            "session.moe.offload.placement": placement,
            "session.moe.offload.cpu_execution": "auto",
            "session.moe.offload.device_expert_bytes": "auto",
            "session.moe.offload.device_working_bytes": working,
            "session.moe.offload.pinned_bytes": pinned,
            "session.moe.offload.reserve_device_bytes": reserve,
            "session.moe.offload.elastic_reclaim_bytes": reclaim,
        }
        if low_vram and not low_vram_cuda_graph:
            opts["ep.cuda.enable_cuda_graph"] = "0"
        return opts

    return [
        {
            "id": "gpu-12g-256k-int8kv-offload",
            "eligibility": {
                "is_integrated": False,
                "minimum_total_device_memory_bytes": 1,
                "maximum_total_device_memory_bytes": 14999999999,
            },
            "overlay": {
                "model": {
                    "decoder": {
                        "filename": "model_int8kv.onnx",
                        "session_options": offload_opts(
                            "adaptive", "2348810240", "335544320", "201326592", reclaim_12g, low_vram=True
                        ),
                    }
                },
                "engine": {
                    "dynamic_batching": {
                        "num_blocks": DEFAULT_NUM_BLOCKS_256K,
                        "max_batch_size": 1,
                        "max_scheduled_tokens": 2048,
                    }
                },
                "search": {"chunk_size": 2048},
                "speculative": {"max_draft_tokens": 4},
            },
        },
        {
            "id": "gpu-16g-256k-int8kv-offload",
            "eligibility": {
                "is_integrated": False,
                "minimum_total_device_memory_bytes": 15000000000,
                "maximum_total_device_memory_bytes": 23622320127,
            },
            "overlay": {
                "model": {
                    "decoder": {
                        "filename": "model_int8kv.onnx",
                        "session_options": offload_opts(
                            "static", "2684354560", "402653184", "268435456", reclaim_16g, low_vram=True
                        ),
                    }
                },
                "engine": {
                    "dynamic_batching": {
                        "num_blocks": DEFAULT_NUM_BLOCKS_256K,
                        "max_batch_size": 1,
                        "max_scheduled_tokens": 2048,
                    }
                },
                "search": {"chunk_size": 2048},
            },
        },
        {
            "id": "gpu-24g-256k-int8kv-offload",
            "eligibility": {
                "is_integrated": False,
                "minimum_total_device_memory_bytes": 23622320128,
                "maximum_total_device_memory_bytes": 32212254719,
            },
            "overlay": {
                "model": {
                    "decoder": {
                        "filename": "model_int8kv.onnx",
                        "session_options": offload_opts("static", "3489660928", "536870912", "536870912", reclaim_24g),
                    }
                },
                "engine": {
                    "dynamic_batching": {
                        "num_blocks": DEFAULT_NUM_BLOCKS_256K,
                        "max_batch_size": 1,
                        "max_scheduled_tokens": 2048,
                    }
                },
                "search": {"chunk_size": 2048},
            },
        },
        {
            "id": "gpu-32g-256k-fp16kv",
            "eligibility": {
                "is_integrated": False,
                "minimum_total_device_memory_bytes": 32212254720,
                "maximum_total_device_memory_bytes": 48318382079,
            },
            "overlay": {
                "model": {"decoder": {"filename": "model.onnx"}},
                "engine": {
                    "dynamic_batching": {
                        "num_blocks": DEFAULT_NUM_BLOCKS_256K,
                        "max_batch_size": 1,
                        "max_scheduled_tokens": 2048,
                    }
                },
                "search": {"chunk_size": 2048},
            },
        },
        {
            "id": "gpu-48g-plus-256k-fp16kv",
            "eligibility": {
                "is_integrated": False,
                "minimum_total_device_memory_bytes": 48318382080,
            },
            "overlay": {
                "model": {"decoder": {"filename": "model.onnx"}},
                "engine": {
                    "dynamic_batching": {
                        "num_blocks": DEFAULT_NUM_BLOCKS_256K,
                        "max_batch_size": 1,
                        "max_scheduled_tokens": 4096,
                    }
                },
                "search": {"chunk_size": 4096},
            },
        },
        {
            "id": "integrated-gpu-16g-to-24g-256k-int8kv-offload",
            "eligibility": {
                "is_integrated": True,
                "minimum_total_device_memory_bytes": 1,
                "minimum_free_device_memory_bytes": 1,
                "maximum_free_device_memory_bytes": 25769803775,
            },
            "overlay": {
                "model": {
                    "decoder": {
                        "filename": "model_int8kv.onnx",
                        "session_options": offload_opts(
                            "static", "2684354560", "402653184", "268435456", reclaim_16g, low_vram=True
                        ),
                    }
                },
                "engine": {
                    "dynamic_batching": {
                        "num_blocks": DEFAULT_NUM_BLOCKS_256K,
                        "max_batch_size": 1,
                        "max_scheduled_tokens": 2048,
                    }
                },
                "search": {"chunk_size": 2048},
            },
        },
        {
            "id": "integrated-gpu-24g-to-32g-256k-int8kv-offload",
            "eligibility": {
                "is_integrated": True,
                "minimum_total_device_memory_bytes": 1,
                "minimum_free_device_memory_bytes": 25769803776,
                "maximum_free_device_memory_bytes": 34359738367,
            },
            "overlay": {
                "model": {
                    "decoder": {
                        "filename": "model_int8kv.onnx",
                        "session_options": offload_opts("static", "3489660928", "536870912", "536870912", reclaim_24g),
                    }
                },
                "engine": {
                    "dynamic_batching": {
                        "num_blocks": DEFAULT_NUM_BLOCKS_256K,
                        "max_batch_size": 1,
                        "max_scheduled_tokens": 2048,
                    }
                },
                "search": {"chunk_size": 2048},
            },
        },
        {
            "id": "integrated-gpu-32g-plus-256k-fp16kv",
            "eligibility": {
                "is_integrated": True,
                "minimum_total_device_memory_bytes": 1,
                "minimum_free_device_memory_bytes": 34359738368,
            },
            "overlay": {
                "model": {"decoder": {"filename": "model.onnx"}},
                "engine": {
                    "dynamic_batching": {
                        "num_blocks": DEFAULT_NUM_BLOCKS_256K,
                        "max_batch_size": 1,
                        "max_scheduled_tokens": 2048,
                    }
                },
                "search": {"chunk_size": 2048},
            },
        },
    ]


def write_genai_config(
    out_dir: Path,
    tcfg: dict[str, Any],
    swa_visits: list[int],
    dflash2_info: dict[str, Any],
    shared_lm_inits: list[dict[str, Any]],
    expert_bytes_total: int,
    *,
    eos_token_id: int = 200006,
    pad_token_id: int = 199999,
    low_vram_cuda_graph: bool = False,
) -> None:
    unpadded_vocab = int(tcfg["unpadded_vocab_size"])
    hidden = int(tcfg["hidden_size"])
    head_dim = int(tcfg["head_dim"])
    n_heads = int(tcfg["num_attention_heads"])
    n_kv_heads = int(tcfg["num_key_value_heads"])
    swa_win = int(tcfg["sliding_window_size"])

    all_48 = list(range(48))
    cfg = {
        "model": {
            "type": "inkling2_loop_text",
            "vocab_size": unpadded_vocab,
            "eos_token_id": eos_token_id,
            "pad_token_id": pad_token_id,
            "context_length": DEFAULT_CONTEXT_LEN,
            "embedding": {
                "filename": "embedding.onnx",
                "session_options": {"intra_op_num_threads": 1},
                "inputs": {"input_ids": "input_ids"},
                "outputs": {"inputs_embeds": "inputs_embeds"},
                "prefault": True,
            },
            "decoder": {
                "filename": "model.onnx",
                "head_size": head_dim,
                "hidden_size": hidden,
                "num_attention_heads": n_heads,
                "num_key_value_heads": n_kv_heads,
                "num_hidden_layers": 48,
                "state_update_capacity": STATE_UPDATE_CAPACITY,
                "session_options": {
                    "log_id": "onnxruntime-genai",
                    "session.use_device_allocator_for_initializers": "1",
                    "session.use_external_initializer_file_buffers_directly": "1",
                    "ep.cuda.enable_gemm_auto_tune": "1",
                    "provider_options": [
                        {
                            "cuda": {
                                "enable_cuda_graph": "1",
                                "arena_extend_strategy": "kSameAsRequested",
                            }
                        }
                    ],
                },
                "sliding_window": {
                    "window_size": swa_win,
                    "pad_value": 0,
                    "alignment": "right",
                    "slide_key_value_cache": True,
                    "slide_inputs": True,
                    "layers": swa_visits,
                },
                "inputs": {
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
                    "inputs_embeds": "inputs_embeds",
                },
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
                    {"kind": "fixed_conv", "layer_ids": all_48, "state_update": {"capacity": STATE_UPDATE_CAPACITY}},
                ],
                "shared_initializers": shared_lm_inits,
            },
            "dflash2": {
                "filename": "dflash2.onnx",
                "session_options": {
                    "ep.cuda.fpa_intb_gemm": "0",
                    "session.use_device_allocator_for_initializers": "1",
                    "session.use_external_initializer_file_buffers_directly": "1",
                    "ep.cuda.matmul_nbits_m_chunk_size": "512",
                    "ep.cuda.enable_gemm_auto_tune": "1",
                    "provider_options": [
                        {
                            "cuda": {
                                "enable_cuda_graph": "1",
                                "arena_extend_strategy": "kSameAsRequested",
                            }
                        }
                    ],
                },
                "num_hidden_layers": dflash2_info["num_hidden_layers"],
                "num_key_value_heads": dflash2_info["num_key_value_heads"],
                "head_size": dflash2_info["head_size"],
                "block_size": dflash2_info["block_size"],
                "num_draft_tokens": dflash2_info["num_draft_tokens"],
                "selector_top_k": dflash2_info["selector_top_k"],
                "mask_token_id": dflash2_info["mask_token_id"],
                "sliding_window": dflash2_info["sliding_window"],
                "main_aux_hidden_states": "aux_hidden_states",
                "inputs": {
                    "aux_hidden_states": "aux_hidden_states",
                    "input_ids": "input_ids",
                    "qkv_row_map": "qkv_row_map",
                    "block_row_index": "block_row_index",
                    "cumulative_sequence_lengths": "cumulative_sequence_lengths",
                    "past_sequence_lengths": "past_sequence_lengths",
                    "block_table": "block_table",
                    "attention_metadata": "attention_metadata",
                    "past_key_names": "past_key_values.%d.key",
                    "past_value_names": "past_key_values.%d.value",
                    "inputs_embeds": "inputs_embeds",
                },
                "outputs": {
                    "candidate_ids": "draft_candidate_ids",
                    "scores": "draft_scores",
                    "present_key_names": "present.%d.key",
                    "present_value_names": "present.%d.value",
                },
                "aux_hidden_state_layers": dflash2_info["target_layer_ids"],
                "shared_initializers": shared_lm_inits,
            },
        },
        "search": {
            "diversity_penalty": 0.0,
            "do_sample": False,
            "early_stopping": True,
            "length_penalty": 1.0,
            "max_length": DEFAULT_CONTEXT_LEN,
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
                "num_blocks": DEFAULT_NUM_BLOCKS_256K,
                "max_scheduled_tokens": 2048,
                "prefix_caching": False,
            }
        },
        "speculative": {"max_draft_tokens": dflash2_info["num_draft_tokens"]},
        "runtime_profiles": build_runtime_profiles(expert_bytes_total, low_vram_cuda_graph=low_vram_cuda_graph),
    }
    (out_dir / "genai_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def copy_kv_scales(src: Path, out_dir: Path) -> None:
    """Copy the INT8 KV scales into the package unless `src` already is the packaged copy (a re-export)."""
    dst = out_dir / "kv_scales_int8_per_channel.json"
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)
