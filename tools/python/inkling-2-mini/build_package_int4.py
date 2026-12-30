#!/usr/bin/env python3
"""Export an Inkling-2-Mini target model to ONNX Runtime GenAI with prepacked INT4 MatMulNBits, INT4 QMoE, CPU split embedding, and calibrated INT8 per-channel KV cache.

Follows recipe `Qwen-Qwen3.8-27B_cuda_q4_int8kv_cpu_embed_dflash2_int4.json`:
  - `embedding.onnx`: CPU Gather (`prefault: true`) freeing GPU embedding VRAM.
  - `model.onnx`: prepacked INT4 `MatMulNBits` (`block_size=32, weight_prepacked=1`, fused QKVRG),
    prepacked INT4 `QMoE` (`block_size=32, weights_prepacked=1, swiglu_fusion=1, activation_type="situ", routing_type="sigmoid"`),
    shared prepacked INT4 `lm_head`, and calibrated `INT8` per-channel KV cache (`kv_scales_int8_per_channel.json`).

KV-scale reuse requires identical weight provenance, tokenizer assets, and requested calibration
method, sequence length, and sequence count, including with --reuse-kv-scales.
GPTQ weight reuse also requires matching tokenizer and chat-template inputs. The prior package
remains untouched until the staged export has been calibrated and validated.
"""

from __future__ import annotations

import argparse
import hashlib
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_package_gguf import (
    CONV_TOTAL_CHANNELS,
    PAGED_BLOCK_SIZE,
    STATE_UPDATE_CAPACITY,
    TARGET_AUX_TAP_VISITS,
    ExternalBlobWriter,
    check_output_dir,
    f32_to_bf16_u16,
    make_ext_init,
    replace_package_dir,
)
from pytorch_ref import _E2M1_LUT, _E4M3_LUT, SafetensorsMmap
from validate_and_bench import setup_windows_dlls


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


# Bump whenever the prepacked weight layout written to `model.onnx.data` changes.
INT4_WEIGHT_PACKING: dict[str, Any] = {
    "version": 1,
    "dense": "int4_block32_signed_scale_fpA_intB_prepacked",
    "lm_head_row_multiple": 64,
}
WEIGHTS_PROVENANCE_FILE = "_int4_weights_provenance.json"
WEIGHTS_INDEX_FILE = "_int4_target_inits.json"
KV_SCALES_PROVENANCE_FILE = "_kv_scales_provenance.json"
TOKENIZER_ASSETS = (
    "chat_template.jinja", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
)
INT4_VARIANTS = {f"{q}_QMoE_INT4_MatMulNBits_INT8KV_CpuEmbed" for q in ("INT4", "NVFP4")}
INT4_OUTPUT_FILES = {
    "model.onnx", "model.onnx.data", "embedding.onnx", "embedding.onnx.data", "genai_config.json",
    "package_manifest.json", "generation_config.json", "kv_scales_int8_per_channel.json", *TOKENIZER_ASSETS,
    WEIGHTS_PROVENANCE_FILE, WEIGHTS_INDEX_FILE, KV_SCALES_PROVENANCE_FILE,
}


def _is_replaceable_int4_package(path: Path) -> bool:
    if any(entry.name not in INT4_OUTPUT_FILES or entry.is_symlink() or not entry.is_file()
           for entry in path.iterdir()):
        return False
    try:
        manifest = json.loads((path / "package_manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(manifest, dict) and any(manifest.get("variant") == variant for variant in INT4_VARIANTS)


def checkpoint_fingerprint(hf_dir: Path) -> str | None:
    """SHA-256 over the checkpoint config and every safetensors shard, or None when no weights are present."""
    weight_files = sorted(hf_dir.glob("*.safetensors"))
    if not weight_files:
        return None
    digest = hashlib.sha256()
    for path in [hf_dir / "config.json", hf_dir / "hf_quant_config.json", *weight_files]:
        if not path.is_file():
            continue
        digest.update(path.name.encode("utf-8") + b"\0" + str(path.stat().st_size).encode("ascii") + b"\0")
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(64 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


def weights_provenance(
    fingerprint: str | None, *, moe_quant: str, quant_method: str, gptq_seqs: int, gptq_seq_len: int,
    gptq_tokenizer_hash: str | None = None,
) -> dict[str, Any]:
    """Everything that determines the bytes of prepacked target weights and their scales."""
    return {
        "checkpoint_fingerprint": fingerprint,
        "moe_quant": moe_quant,
        # NVFP4 experts keep the checkpoint's native block scales; INT4 experts derive them here.
        "moe_scale_source": "checkpoint_nvfp4" if moe_quant == "nvfp4" else quant_method,
        "weight_quant_method": quant_method,
        "gptq": {
            "seqs": gptq_seqs,
            "seq_len": gptq_seq_len,
            "tokenizer_fingerprint": gptq_tokenizer_hash,
        } if quant_method == "gptq" else None,
        "packing": INT4_WEIGHT_PACKING,
    }


def read_provenance(package_dir: Path, filename: str, manifest_key: str) -> dict[str, Any] | None:
    path = package_dir / filename
    try:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        manifest = package_dir / "package_manifest.json"
        if manifest.is_file():
            return json.loads(manifest.read_text(encoding="utf-8")).get(manifest_key)
    except (OSError, ValueError):
        return None
    return None


def reusable_weights_provenance(package_dir: Path | None, expected: dict[str, Any]) -> dict[str, Any] | None:
    """Returns the provenance of `package_dir`'s prepacked weights when they match `expected`, else None.

    Artifacts without recorded provenance are never reused. Without checkpoint weights to fingerprint,
    the other provenance fields are compared and the cached checkpoint fingerprint is kept.
    """
    if package_dir is None:
        return None
    if expected["gptq"] is not None and not expected["gptq"].get("tokenizer_fingerprint"):
        return None
    cached = read_provenance(package_dir, WEIGHTS_PROVENANCE_FILE, "weights_provenance")
    if not isinstance(cached, dict) or not cached.get("checkpoint_fingerprint"):
        return None
    if expected["checkpoint_fingerprint"] is None:
        expected = {**expected, "checkpoint_fingerprint": cached["checkpoint_fingerprint"]}
    return cached if cached == expected else None


def normalized_chat_template(path: Path) -> str:
    return (
        path.read_text(encoding="utf-8")
        .replace('else "function"),\n        }', 'else "function")\n        }')
        .replace("eff | float", "eff")
    )


def tokenizer_fingerprint(tokenizer_dir: Path) -> str:
    digest = hashlib.sha256()
    for name in TOKENIZER_ASSETS:
        path = tokenizer_dir / name
        digest.update(name.encode("utf-8") + b"\0")
        if not path.is_file():
            digest.update(b"<missing>")
        elif name == "chat_template.jinja":
            digest.update(normalized_chat_template(path).encode("utf-8"))
        else:
            digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def kv_scales_provenance(
    weights: dict[str, Any], *, calib_method: str, calib_seq_len: int, calib_num_seqs: int,
    tokenizer_hash: str | None = None,
) -> dict[str, Any]:
    return {
        "weights": weights,
        "quant_type": "int8_per_channel",
        "tokenizer_fingerprint": tokenizer_hash,
        "calibration": {"method": calib_method, "seq_len": calib_seq_len, "num_seqs": calib_num_seqs},
    }


def write_provenance(package_dir: Path, filename: str, provenance: dict[str, Any]) -> None:
    (package_dir / filename).write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def link_or_copy(src: Path, dst: Path) -> None:
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def read_weight_index(package_dir: Path) -> list[dict[str, Any]]:
    index = package_dir / WEIGHTS_INDEX_FILE
    if index.is_file():
        return json.loads(index.read_text(encoding="utf-8"))
    graph = onnx.load(str(package_dir / "model.onnx"), load_external_data=False).graph
    return [_shared_init_descriptor(tp) for tp in graph.initializer if tp.data_location == TensorProto.EXTERNAL]


def cache_has_weights(path: Path) -> bool:
    return (path / "model.onnx.data").is_file() and (
        (path / WEIGHTS_INDEX_FILE).is_file() or (path / "model.onnx").is_file()
    )


def reuse_target_weights(source: Path, staging: Path, provenance: dict[str, Any]) -> dict[str, TensorProto]:
    inits = {}
    for desc in read_weight_index(source):
        name = desc["name"]
        shape = list(desc["shape"])
        if name.endswith((".kv_conv_w", ".attn_post_conv_w", ".ffn_post_conv_w")) and len(shape) == 2:
            shape = [shape[0], 1, shape[1]]
        inits[name] = make_ext_init(
            name, desc["data_file"], int(desc["offset"]), int(desc["length"]), int(desc["data_type"]), shape
        )
    if source.resolve() != staging.resolve():
        link_or_copy(source / "model.onnx.data", staging / "model.onnx.data")
    # Keep the offsets from the same source as the blob, including when derived from its graph.
    write_target_weight_metadata(staging, inits, provenance)
    return inits


def write_target_weight_metadata(
    staging: Path, inits: dict[str, TensorProto], provenance: dict[str, Any],
) -> None:
    (staging / WEIGHTS_INDEX_FILE).write_text(
        json.dumps([_shared_init_descriptor(tp) for tp in inits.values()]), encoding="utf-8"
    )
    write_provenance(staging, WEIGHTS_PROVENANCE_FILE, provenance)


def quantize_int4_block32_mse_gpu(w_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """GPU MSE-optimal symmetric 4-bit block_size=32 quantizer matching ORT signed-scale blockwise storage.

    Args:
        w_f32: 2D `[N, K]` or 3D `[E, N, K]` float32 tensor on CUDA with `K % 32 == 0`.
    Returns:
        `(qweight_u8 [..., N, K // 2], scales_bf16 [..., N, K // 32])` on CUDA.
    """
    orig_ndim = w_f32.ndim
    if orig_ndim == 2:
        w_f32 = w_f32.unsqueeze(0)
    e_dim, n_dim, k_dim = w_f32.shape
    assert k_dim % 32 == 0
    nb = k_dim // 32
    blocked = w_f32.reshape(e_dim, n_dim, nb, 32)

    eps = torch.finfo(torch.float32).eps
    abs_b = blocked.abs()
    amax = abs_b.amax(dim=-1)  # [E, N, nb]
    argmax = abs_b.argmax(dim=-1, keepdim=True)
    signed_max = torch.gather(blocked, -1, argmax).squeeze(-1)

    # Candidate 0: exact MLAS signed scale (maps argmax|w| to qmin = -8)
    s_mlas = torch.where(signed_max.abs() < eps, torch.full_like(signed_max, eps), signed_max / -8.0).to(torch.bfloat16)
    s_f = s_mlas.float().unsqueeze(-1)
    q_cand = torch.clamp(torch.round(blocked / torch.where(s_f.abs() < eps, torch.full_like(s_f, eps), s_f)), -8.0, 7.0)
    best_err = ((q_cand * s_f - blocked) ** 2).mean(dim=-1)
    best_s = s_mlas

    # Sweep 20 positive scale candidates around amax / 7.5 in actual BF16 precision to minimize MSE
    base_pos = torch.clamp(amax / 7.5, min=eps)
    for ratio in np.linspace(0.68, 1.12, 20, dtype=np.float32):
        sc_bf = (base_pos * float(ratio)).to(torch.bfloat16)
        sc_f = torch.clamp(sc_bf.float(), min=eps).unsqueeze(-1)
        q_r = torch.clamp(torch.round(blocked / sc_f), -8.0, 7.0)
        err_r = ((q_r * sc_f - blocked) ** 2).mean(dim=-1)
        better = err_r < best_err
        best_err = torch.where(better, err_r, best_err)
        best_s = torch.where(better, sc_bf, best_s)

    s_final = best_s.float().unsqueeze(-1)
    s_safe = torch.where(s_final.abs() < eps, torch.full_like(s_final, eps), s_final)
    q_int = torch.clamp(torch.round(blocked / s_safe), -8.0, 7.0).to(torch.int16) + 8
    q_u8 = q_int.to(torch.uint8).reshape(e_dim, n_dim, k_dim)
    packed_u8 = (q_u8[:, :, 0::2] & 0x0F) | ((q_u8[:, :, 1::2] & 0x0F) << 4)

    if orig_ndim == 2:
        return packed_u8.squeeze(0).contiguous(), best_s.squeeze(0).contiguous()
    return packed_u8.contiguous(), best_s.contiguous()


def prepack_int4_mixed_gemm_gpu(q_u8: torch.Tensor) -> torch.Tensor:
    """Batched GPU port of `_pack_weights_for_cuda_mixed_gemm(..., bits=4, force_arch=80)`.

    Args:
        q_u8: 2D `[N, K // 2]` or 3D `[E, N, K // 2]` uint8 raw ORT INT4 storage on CUDA.
    Returns:
        3D `[E, K, N // 2]` (or 2D `[K, N // 2]`) uint8 in SM80 CUTLASS `fpA_intB` layout on CUDA.
    """
    from onnxruntime_genai.models.quantization.cuda_quantizer import _preprocess_weights_for_mixed_gemm_torch

    orig_ndim = q_u8.ndim
    if orig_ndim == 2:
        q_u8 = q_u8.unsqueeze(0)
    e_dim, n_dim, half_k = q_u8.shape
    k_dim = half_k * 2

    unpacked = torch.empty((e_dim, n_dim, k_dim), dtype=torch.int16, device=q_u8.device)
    unpacked[:, :, 0::2] = (q_u8 & 0x0F).to(torch.int16)
    unpacked[:, :, 1::2] = ((q_u8 >> 4) & 0x0F).to(torch.int16)
    signed_t = (unpacked - 8).transpose(1, 2).contiguous()  # [E, K, N]
    packed_t = ((signed_t[:, :, 0::2] & 0x0F) | ((signed_t[:, :, 1::2] & 0x0F) << 4)).to(torch.uint8).view(torch.int8)
    out = _preprocess_weights_for_mixed_gemm_torch(packed_t.contiguous(), 4, 80).view(torch.uint8)
    if orig_ndim == 2:
        return out.squeeze(0).contiguous()
    return out.contiguous()


def verify_gpu_prepacker_once(device: torch.device) -> None:
    from onnxruntime_genai.models.quantization.cuda_quantizer import CudaQuantizer

    rng = np.random.default_rng(0)
    q_sample = rng.integers(0, 256, size=(128, 64), dtype=np.uint8)
    ref = CudaQuantizer.prepack_matmulnbits_weight(q_sample.reshape(128, 4, 16), 128, 128, 4, 80)
    got = prepack_int4_mixed_gemm_gpu(torch.from_numpy(q_sample).to(device)).cpu().numpy().reshape(128, 4, 16)
    if not np.array_equal(ref, got):
        raise RuntimeError("GPU INT4 mixed-GEMM prepacker diverged from CudaQuantizer reference!")


def dequant_all_hf_experts_layer(
    st: SafetensorsMmap,
    prefix: str,
    proj: str,
    is_nvfp4: bool,
    device: torch.device,
    e4m3_lut: torch.Tensor,
    e2m1_lut: torch.Tensor,
) -> torch.Tensor:
    """Dequantize all 128 experts `[128, rows, cols]` of one projection (`w13` or `w2`) to FP32 on GPU."""
    info_w = st.header[f"{prefix}.{proj}_weight"]
    info_s = st.header[f"{prefix}.{proj}_weight_scale"]
    n_exp, rows, packed_cols = info_w["shape"]
    _, s_rows, s_cols = info_s["shape"]
    assert s_rows == rows

    w_off0, w_off1 = info_w["data_offsets"]
    s_off0, s_off1 = info_s["data_offsets"]
    w_u8 = torch.from_numpy(np.frombuffer(st._mm[st.data_start + w_off0 : st.data_start + w_off1], dtype=np.uint8).copy()).to(device).reshape(n_exp, rows, packed_cols)
    s_u8 = torch.from_numpy(np.frombuffer(st._mm[st.data_start + s_off0 : st.data_start + s_off1], dtype=np.uint8).copy()).to(device).reshape(n_exp, rows, s_cols)

    if is_nvfp4:
        blk_scale = e4m3_lut[s_u8.long()]
        lo = e2m1_lut[(w_u8 & 0x0F).long()]
        hi = e2m1_lut[(w_u8 >> 4).long()]
        vals = torch.stack([lo, hi], dim=-1).reshape(n_exp, rows, s_cols, 16) * blk_scale.unsqueeze(-1)
        amax = st.tensor(f"{prefix}.{proj}_weight_amax", device=device).float().reshape(n_exp, 1, 1)
        denom = st.tensor(f"{prefix}.{proj}_weight_outer_scale_denominator", device=device)[0].float()
        return vals.reshape(n_exp, rows, -1) * (amax / denom)

    vals = e4m3_lut[w_u8.long()].reshape(n_exp, rows, s_cols, 32)
    blk_scale = torch.ldexp(torch.ones_like(s_u8, dtype=torch.float32), s_u8.to(torch.int32) - 127)
    return (vals * blk_scale.unsqueeze(-1)).reshape(n_exp, rows, -1)


def build_cpu_embedding_onnx(st: SafetensorsMmap, out_dir: Path) -> None:
    """Build `embedding.onnx` + `embedding.onnx.data` (`Gather` BF16 on CPU with `prefault: true`)."""
    emb_info = st.header["model.llm.embed.weight"]
    vocab, hidden = [int(x) for x in emb_info["shape"]]
    off0, off1 = emb_info["data_offsets"]
    raw_bytes = bytes(st._mm[st.data_start + off0 : st.data_start + off1])

    blob = ExternalBlobWriter(out_dir, "embedding.onnx.data")
    emb_init = blob.write_raw(raw_bytes, TensorProto.BFLOAT16, [vocab, hidden], "model.embed_tokens.weight")
    blob.close()

    node = helper.make_node(
        "Gather",
        ["model.embed_tokens.weight", "input_ids"],
        ["inputs_embeds"],
        name="/model/embed_tokens/Gather",
        axis=0,
    )
    graph = helper.make_graph(
        [node],
        "inkling2_cpu_embedding",
        [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["num_tokens"])],
        [helper.make_tensor_value_info("inputs_embeds", TensorProto.BFLOAT16, ["num_tokens", hidden])],
        [emb_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    onnx.save(model, str(out_dir / "embedding.onnx"))


DEFAULT_INKLING2_TEXT_CONFIG: dict[str, Any] = {
    "rms_norm_eps": 1e-6,
    "local_layer_ids": [i for i in range(24) if i not in (5, 11, 17, 23)],
    "n_layers_per_attn_res_block": 6,
    "sliding_window_size": 1024,
    "qk_l2_clip_threshold": 22.627416610717773,
    "rel_l2_clip_threshold": 8.0,
    "log_scaling_n_floor": 8192.0,
    "log_scaling_alpha": 0.1,
    "num_experts_per_tok": 8,
    "route_scale": 8.0,
    "mlp_gate_softcap": 4.0,
    "mlp_up_softcap": 25.0,
    "final_logit_softcapping": 30.0,
    "vocab_size": 201024,
    "unpadded_vocab_size": 200058,
    "hidden_size": 2304,
    "head_dim": 128,
    "num_attention_heads": 24,
    "num_key_value_heads": 8,
    "d_rel": 16,
    "rel_extent": 1024,
    "intermediate_size": 1536,
    "n_routed_experts": 128,
    "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3},
}


def build_target_int4_onnx(
    hf_dir: Path,
    st: SafetensorsMmap | None,
    out_dir: Path,
    device: torch.device,
    *,
    kv_scales: dict[str, Any] | None = None,
    cached_weights_dir: Path | None = None,
    moe_quant: str = "int4",
    quant_method: str = "gptq",
    gptq_seqs: int = 64,
    gptq_seq_len: int = 256,
    provenance: dict[str, Any] | None = None,
    gptq_tokenizer_dir: Path | None = None,
) -> tuple[dict[str, TensorProto], list[int], dict[str, Any]]:
    """Build `model.onnx` + `model.onnx.data` using prepacked INT4 `MatMulNBits`, `MatMulPacked`, `VarlenCausalConvWithState`, `PagedAttention`, `QMoE`, and optional INT8 KV.

    `gptq_tokenizer_dir` holds the tokenizer and chat template used for GPTQ calibration (defaults to `hf_dir`).
    """
    cfg_path = hf_dir / "config.json"
    tcfg = json.loads(cfg_path.read_text(encoding="utf-8"))["text_config"] if cfg_path.is_file() else dict(DEFAULT_INKLING2_TEXT_CONFIG)
    qcfg_path = hf_dir / "hf_quant_config.json"
    quant_cfg = json.loads(qcfg_path.read_text(encoding="utf-8")) if qcfg_path.is_file() else {"model": {"parameter_groups": []}}

    nvfp4_layers: set[int] = set()
    for grp in quant_cfg["model"]["parameter_groups"]:
        if grp.get("weight_transform") == "nvfp4_nearest":
            for tname in grp.get("tensors", []):
                if ".layers." in tname:
                    nvfp4_layers.add(int(tname.split(".layers.")[1].split(".")[0]))

    eps = float(tcfg["rms_norm_eps"])
    local_ids = set(tcfg["local_layer_ids"])
    is_swa_24 = [i in local_ids for i in range(24)]
    block_sz = int(tcfg["n_layers_per_attn_res_block"])
    swa_win = int(tcfg["sliding_window_size"])
    qk_clip = float(tcfg["qk_l2_clip_threshold"])
    rel_clip = float(tcfg["rel_l2_clip_threshold"])
    n_floor = float(tcfg["log_scaling_n_floor"])
    alpha = float(tcfg["log_scaling_alpha"])
    topk = int(tcfg["num_experts_per_tok"])
    route_scale = float(tcfg["route_scale"])
    situ_beta = float(tcfg["mlp_gate_softcap"])
    situ_lb = float(tcfg["mlp_up_softcap"])
    softcap = float(tcfg["final_logit_softcapping"])
    padded_vocab = int(tcfg["vocab_size"])
    unpadded_vocab = int(tcfg["unpadded_vocab_size"])
    # Pad LM head rows from 200058 -> 200064 (multiple of 64 required by fpA_intB INT4 MatMulNBits)
    lm_padded_vocab = ((unpadded_vocab + 63) // 64) * 64
    hidden = int(tcfg["hidden_size"])
    head_dim = int(tcfg["head_dim"])
    n_heads = int(tcfg["num_attention_heads"])
    n_kv_heads = int(tcfg["num_key_value_heads"])
    inter_size = int(tcfg["intermediate_size"])
    n_experts = int(tcfg["n_routed_experts"])
    loop_cfg = tcfg["loop_config"]
    core_start, core_end, n_passes = int(loop_cfg["core_start"]), int(loop_cfg["core_end"]), int(loop_cfg["num_passes"])

    inits: dict[str, TensorProto] = {}

    # Reuse already-quantized `model.onnx.data` + descriptor manifest (or existing `model.onnx` external
    # initializers) only when its recorded provenance -- checkpoint fingerprint, quantization, packing,
    # and scale source -- matches this export.
    if provenance is None:
        provenance = weights_provenance(
            checkpoint_fingerprint(hf_dir),
            moe_quant=moe_quant,
            quant_method=quant_method,
            gptq_seqs=gptq_seqs,
            gptq_seq_len=gptq_seq_len,
            gptq_tokenizer_hash=(
                tokenizer_fingerprint(gptq_tokenizer_dir or hf_dir) if quant_method == "gptq" else None
            ),
        )
    reused_provenance = reusable_weights_provenance(cached_weights_dir, provenance)
    if cached_weights_dir is not None and reused_provenance is not None and cache_has_weights(cached_weights_dir):
        inits = reuse_target_weights(cached_weights_dir, out_dir, reused_provenance)
    else:
        assert st is not None, "SafetensorsMmap `st` is required when `cached_weights_dir` has no prepacked model.onnx.data"
        e4m3_lut = torch.from_numpy(_E4M3_LUT).to(device=device)
        e2m1_lut = torch.from_numpy(_E2M1_LUT).to(device=device)
        blob = ExternalBlobWriter(out_dir, "model.onnx.data")

        def reg_f32(name: str, arr: np.ndarray) -> str:
            inits[name] = blob.write_f32(arr, name)
            return name

        def reg_bf16(name: str, arr_f32: np.ndarray) -> str:
            inits[name] = blob.write_bf16(arr_f32, name)
            return name

        def reg_bf16_as_u8(name: str, arr_f32: np.ndarray) -> str:
            u16 = f32_to_bf16_u16(arr_f32)
            inits[name] = blob.write_raw(u16.tobytes(), TensorProto.UINT8, [int(u16.shape[0]), int(u16.shape[1]) * 2], name)
            return name

        def reg_mnb_packed(prefix_name: str, packed_gpu: torch.Tensor, sc_bf16_gpu: torch.Tensor) -> None:
            n_r = int(sc_bf16_gpu.shape[0])
            n_blk = int(sc_bf16_gpu.shape[1])
            packed = packed_gpu.cpu().numpy().reshape(n_r, n_blk, 16)
            sc_u16 = sc_bf16_gpu.view(torch.uint16).cpu().numpy()
            inits[f"{prefix_name}.weight_Q4"] = blob.write_raw(packed.tobytes(), TensorProto.UINT8, list(packed.shape), f"{prefix_name}.weight_Q4")
            inits[f"{prefix_name}.weight_scales"] = blob.write_raw(sc_u16.tobytes(), TensorProto.BFLOAT16, list(sc_u16.shape), f"{prefix_name}.weight_scales")

        def reg_mnb_q4(prefix_name: str, w_f32_gpu: torch.Tensor) -> None:
            n_r, k_c = w_f32_gpu.shape
            assert n_r % 64 == 0 and k_c % 32 == 0, f"Invalid MatMulNBits shape {(n_r, k_c)} for {prefix_name}"
            qw, sc_bf16 = quantize_int4_block32_mse_gpu(w_f32_gpu)
            reg_mnb_packed(prefix_name, prepack_int4_mixed_gemm_gpu(qw), sc_bf16)

        def reg_moe_packed(ip_idx: int, pw1_gpu: torch.Tensor, s1_gpu: torch.Tensor, pw2_gpu: torch.Tensor, s2_gpu: torch.Tensor) -> None:
            pw1 = pw1_gpu.cpu().numpy()
            sc1_u16 = s1_gpu.view(torch.uint16).cpu().numpy()
            inits[f"phys.{ip_idx}.moe.fc1_w"] = blob.write_raw(pw1.tobytes(), TensorProto.UINT8, list(pw1.shape), f"phys.{ip_idx}.moe.fc1_w")
            inits[f"phys.{ip_idx}.moe.fc1_s"] = blob.write_raw(sc1_u16.tobytes(), TensorProto.BFLOAT16, list(sc1_u16.shape), f"phys.{ip_idx}.moe.fc1_s")
            pw2 = pw2_gpu.cpu().numpy()
            sc2_u16 = s2_gpu.view(torch.uint16).cpu().numpy()
            inits[f"phys.{ip_idx}.moe.fc2_w"] = blob.write_raw(pw2.tobytes(), TensorProto.UINT8, list(pw2.shape), f"phys.{ip_idx}.moe.fc2_w")
            inits[f"phys.{ip_idx}.moe.fc2_s"] = blob.write_raw(sc2_u16.tobytes(), TensorProto.BFLOAT16, list(sc2_u16.shape), f"phys.{ip_idx}.moe.fc2_s")

        def reg_moe_nvfp4(
            ip_idx: int,
            pw1_gpu: torch.Tensor | None,
            ps1_gpu: torch.Tensor | None,
            pg1_gpu: torch.Tensor | None,
            pw2_gpu: torch.Tensor | None,
            ps2_gpu: torch.Tensor | None,
            pg2_gpu: torch.Tensor | None,
        ) -> None:
            ep_pfx = f"model.llm.layers.{ip_idx}.mlp.experts"
            if pw1_gpu is None:
                # Stream raw native HF NVFP4 bytes directly from safetensors!
                def _raw_hf(key: str) -> tuple[bytes, list[int]]:
                    inf = st.header[key]
                    o0, o1 = inf["data_offsets"]
                    return bytes(st._mm[st.data_start + o0 : st.data_start + o1]), [int(x) for x in inf["shape"]]

                w1_b, w1_sh = _raw_hf(f"{ep_pfx}.w13_weight")
                s1_b, s1_sh = _raw_hf(f"{ep_pfx}.w13_weight_scale")
                w2_b, w2_sh = _raw_hf(f"{ep_pfx}.w2_weight")
                s2_b, s2_sh = _raw_hf(f"{ep_pfx}.w2_weight_scale")
                g1_np = (
                    st.tensor(f"{ep_pfx}.w13_weight_amax", device).float()
                    / st.tensor(f"{ep_pfx}.w13_weight_outer_scale_denominator", device)[0].float()
                ).cpu().numpy().astype(np.float32)
                g2_np = (
                    st.tensor(f"{ep_pfx}.w2_weight_amax", device).float()
                    / st.tensor(f"{ep_pfx}.w2_weight_outer_scale_denominator", device)[0].float()
                ).cpu().numpy().astype(np.float32)
            else:
                assert ps1_gpu is not None and pg1_gpu is not None and pw2_gpu is not None and ps2_gpu is not None and pg2_gpu is not None
                w1_np = pw1_gpu.cpu().numpy()
                s1_np = ps1_gpu.cpu().numpy()
                w2_np = pw2_gpu.cpu().numpy()
                s2_np = ps2_gpu.cpu().numpy()
                w1_b, w1_sh = w1_np.tobytes(), list(w1_np.shape)
                s1_b, s1_sh = s1_np.tobytes(), list(s1_np.shape)
                w2_b, w2_sh = w2_np.tobytes(), list(w2_np.shape)
                s2_b, s2_sh = s2_np.tobytes(), list(s2_np.shape)
                g1_np = pg1_gpu.float().cpu().numpy().astype(np.float32)
                g2_np = pg2_gpu.float().cpu().numpy().astype(np.float32)

            inits[f"phys.{ip_idx}.moe.fc1_w"] = blob.write_raw(w1_b, TensorProto.UINT8, w1_sh, f"phys.{ip_idx}.moe.fc1_w")
            inits[f"phys.{ip_idx}.moe.fc1_s"] = blob.write_raw(s1_b, TensorProto.FLOAT8E4M3FN, s1_sh, f"phys.{ip_idx}.moe.fc1_s")
            inits[f"phys.{ip_idx}.moe.fc1_g"] = blob.write_f32(g1_np, f"phys.{ip_idx}.moe.fc1_g")
            inits[f"phys.{ip_idx}.moe.fc2_w"] = blob.write_raw(w2_b, TensorProto.UINT8, w2_sh, f"phys.{ip_idx}.moe.fc2_w")
            inits[f"phys.{ip_idx}.moe.fc2_s"] = blob.write_raw(s2_b, TensorProto.FLOAT8E4M3FN, s2_sh, f"phys.{ip_idx}.moe.fc2_s")
            inits[f"phys.{ip_idx}.moe.fc2_g"] = blob.write_f32(g2_np, f"phys.{ip_idx}.moe.fc2_g")

        cp_q = st.tensor("model.llm.middle_cycle_cross_pass_queries", device).float().cpu().numpy()
        cp_kv = st.tensor("model.llm.middle_cycle_cross_pass_kv_queries", device).float().cpu().numpy()

        def reg_layer_misc(ip_idx: int) -> None:
            lp = f"model.llm.layers.{ip_idx}"
            is_swa = is_swa_24[ip_idx]
            reg_bf16_as_u8(f"phys.{ip_idx}.wsink", st.tensor(f"{lp}.attn.attn_sink_proj.weight", device).float().cpu().numpy())
            reg_bf16_as_u8(f"phys.{ip_idx}.router_w", st.tensor(f"{lp}.mlp.gate.weight", device).float().cpu().numpy())
            reg_f32(f"phys.{ip_idx}.router_bias", st.tensor(f"{lp}.mlp.gate.bias", device).float().cpu().numpy())

            in_core = core_start <= ip_idx < core_end
            if ip_idx > 0:
                aq = st.tensor(f"model.llm.attn_res.attn_queries.{ip_idx - 1}", device).float().cpu().numpy().reshape(-1, hidden)
                reg_f32(f"phys.{ip_idx}.attn_res_q", aq)
            mq = st.tensor(f"model.llm.attn_res.mlp_queries.{ip_idx}", device).float().cpu().numpy().reshape(1, hidden)
            reg_f32(f"phys.{ip_idx}.ffn_res_q", mq)
            ffn_nw = st.tensor(f"{lp}.mlp_norm.weight", device).float().cpu().numpy().reshape(1, hidden)
            reg_f32(f"phys.{ip_idx}.ffn_norm_2d", ffn_nw)
            if in_core:
                reg_f32(f"phys.{ip_idx}.ffn_norm_1d", ffn_nw.reshape(hidden))

            if is_swa:
                anw = st.tensor(f"{lp}.attn_norm.weight", device).float().cpu().numpy()
                if ip_idx == 0:
                    reg_bf16(f"phys.{ip_idx}.attn_norm_bf16", anw.reshape(hidden))
                else:
                    reg_f32(f"phys.{ip_idx}.attn_norm_2d", anw.reshape(1, hidden))
                if in_core:
                    reg_f32(f"phys.{ip_idx}.attn_norm_1d", anw.reshape(hidden))
                kw = st.tensor(f"{lp}.attn.k_sconv.weight", device).float().squeeze(1).cpu().numpy()
                vw = st.tensor(f"{lp}.attn.v_sconv.weight", device).float().squeeze(1).cpu().numpy()
            else:
                qn = st.tensor(f"{lp}.q_input_norm.weight", device).float().cpu().numpy().reshape(hidden)
                kn = st.tensor(f"{lp}.k_input_norm.weight", device).float().cpu().numpy().reshape(hidden)
                vn = st.tensor(f"{lp}.v_input_norm.weight", device).float().cpu().numpy().reshape(hidden)
                reg_f32(f"phys.{ip_idx}.qkv_norm_2d", np.stack([qn, kn, vn], axis=0))
                if in_core:
                    reg_f32(f"phys.{ip_idx}.q_norm_1d", qn)
                    reg_f32(f"phys.{ip_idx}.k_norm_1d", kn)
                    reg_f32(f"phys.{ip_idx}.v_norm_1d", vn)
                kw = st.tensor(f"{lp}.attn.k_sconv.static_w", device).float().flip(0).T.contiguous().cpu().numpy()
                vw = st.tensor(f"{lp}.attn.v_sconv.static_w", device).float().flip(0).T.contiguous().cpu().numpy()
                reg_bf16_as_u8(f"phys.{ip_idx}.k_conv_proj", st.tensor(f"{lp}.attn.k_sconv.weight_proj", device).float().cpu().numpy())
                reg_bf16_as_u8(f"phys.{ip_idx}.v_conv_proj", st.tensor(f"{lp}.attn.v_sconv.weight_proj", device).float().cpu().numpy())

            reg_f32(f"phys.{ip_idx}.kv_conv_w", np.concatenate([kw, vw], axis=0).reshape(-1, 1, 4))
            reg_f32(f"phys.{ip_idx}.attn_post_conv_w", st.tensor(f"{lp}.attn_sconv.weight", device).float().cpu().numpy().reshape(-1, 1, 4))
            reg_f32(f"phys.{ip_idx}.ffn_post_conv_w", st.tensor(f"{lp}.mlp_sconv.weight", device).float().cpu().numpy().reshape(-1, 1, 4))
            reg_f32(f"phys.{ip_idx}.q_clip_scale", st.tensor(f"{lp}.attn.q_l2_clip.scale", device).float().cpu().numpy())
            reg_f32(f"phys.{ip_idx}.r_clip_scale", st.tensor(f"{lp}.attn.rel_l2_clip.scale", device).float().cpu().numpy())
            reg_f32(f"phys.{ip_idx}.rel_bias", st.tensor(f"{lp}.attn.rel_logits_proj.proj", device).float().cpu().numpy())

            if core_start <= ip_idx < core_end:
                ci = ip_idx - core_start
                mq4 = np.stack([cp_q[2 * ci], cp_kv[2 * ci], cp_kv[2 * ci + 1], cp_q[2 * ci + 1]], axis=0)
                reg_f32(f"phys.{ip_idx}.loop_msg_q", mq4)
                for c_idx, cn in enumerate(("attn", "k", "v", "mlp")):
                    wd = st.tensor(f"{lp}.controllers.{cn}.down_weight", device).float().cpu().numpy().T
                    wg = st.tensor(f"{lp}.controllers.{cn}.gain_weight", device).float().cpu().numpy().T
                    wf = st.tensor(f"{lp}.controllers.{cn}.forget_weight", device).float().cpu().numpy().T
                    reg_bf16(f"phys.{ip_idx}.ctrl.{c_idx}.w_down", wd)
                    reg_bf16(f"phys.{ip_idx}.ctrl.{c_idx}.w_gf", np.concatenate([wg, wf], axis=1))

        reg_bf16("model.embed_norm.weight", st.tensor("model.llm.embed_norm.weight", device).float().cpu().numpy())
        reg_f32("model.output_res_query.weight", st.tensor("model.llm.attn_res.output_query", device).float().cpu().numpy().reshape(1, hidden))
        reg_f32("model.output_norm.weight", st.tensor("model.llm.norm.weight", device).float().cpu().numpy().reshape(1, hidden))

        if quant_method == "gptq":
            from gptq_quantizer import run_sequential_gptq_target_export

            run_sequential_gptq_target_export(
                hf_dir=hf_dir,
                st=st,
                device=device,
                dequant_all_hf_experts_fn=dequant_all_hf_experts_layer,
                prepack_int4_fn=prepack_int4_mixed_gemm_gpu,
                reg_mnb_packed_fn=reg_mnb_packed,
                reg_moe_packed_fn=reg_moe_packed,
                reg_layer_misc_fn=reg_layer_misc,
                reg_moe_nvfp4_fn=reg_moe_nvfp4,
                moe_quant=moe_quant,
                n_seqs=gptq_seqs,
                seq_len=gptq_seq_len,
                tokenizer_dir=gptq_tokenizer_dir,
            )
        else:
            unembed_full = st.tensor("model.llm.unembed.weight", device=device).float()[:unpadded_vocab]
            if lm_padded_vocab > unpadded_vocab:
                pad_z = torch.zeros((lm_padded_vocab - unpadded_vocab, hidden), dtype=torch.float32, device=device)
                unembed_full = torch.cat([unembed_full, pad_z], dim=0)
            reg_mnb_q4("lm_head.MatMul", unembed_full)
            del unembed_full
            torch.cuda.empty_cache()

            for ip in range(24):
                t_l = time.perf_counter()
                lp = f"model.llm.layers.{ip}"
                is_swa = is_swa_24[ip]

                wq = st.tensor(f"{lp}.attn.wq_du.weight", device).float()
                wk = st.tensor(f"{lp}.attn.wk_dv.weight", device).float()
                wv = st.tensor(f"{lp}.attn.wv_dv.weight", device).float()
                wr = st.tensor(f"{lp}.attn.wr_du.weight", device).float()
                wgate = st.tensor(f"{lp}.attn.gate_attn.weight", device).float()
                wo = st.tensor(f"{lp}.attn.wo_ud.weight", device).float()

                if is_swa and not (core_start <= ip < core_end):
                    reg_mnb_q4(f"phys.{ip}.qkvrg", torch.cat([wq, wk, wv, wr, wgate], dim=0))
                else:
                    reg_mnb_q4(f"phys.{ip}.qrg", torch.cat([wq, wr, wgate], dim=0))
                    reg_mnb_q4(f"phys.{ip}.wk", wk)
                    reg_mnb_q4(f"phys.{ip}.wv", wv)
                reg_mnb_q4(f"phys.{ip}.wo", wo)
                del wq, wk, wv, wr, wgate, wo

                is_nvfp4 = ip in nvfp4_layers
                ep_pfx = f"{lp}.mlp.experts"
                if moe_quant == "nvfp4":
                    if is_nvfp4:
                        reg_moe_nvfp4(ip, None, None, None, None, None, None)
                    else:
                        from gptq_quantizer import gptq_quantize_nvfp4_shared_h_gpu

                        eye_h1 = torch.eye(hidden, dtype=torch.float64)
                        eye_h2 = torch.eye(inter_size, dtype=torch.float64)
                        w13_f = dequant_all_hf_experts_layer(st, ep_pfx, "w13", is_nvfp4, device, e4m3_lut, e2m1_lut)
                        pw1, ps1, pg1 = gptq_quantize_nvfp4_shared_h_gpu(w13_f, eye_h1, e4m3_lut, damp_pct=1.0)
                        del w13_f
                        w2_f = dequant_all_hf_experts_layer(st, ep_pfx, "w2", is_nvfp4, device, e4m3_lut, e2m1_lut)
                        pw2, ps2, pg2 = gptq_quantize_nvfp4_shared_h_gpu(w2_f, eye_h2, e4m3_lut, damp_pct=1.0)
                        del w2_f
                        reg_moe_nvfp4(ip, pw1, ps1, pg1, pw2, ps2, pg2)
                        del pw1, ps1, pg1, pw2, ps2, pg2
                else:
                    w13_f = dequant_all_hf_experts_layer(st, ep_pfx, "w13", is_nvfp4, device, e4m3_lut, e2m1_lut)
                    qw1, sc1 = quantize_int4_block32_mse_gpu(w13_f)
                    pw1 = prepack_int4_mixed_gemm_gpu(qw1)
                    del w13_f, qw1

                    w2_f = dequant_all_hf_experts_layer(st, ep_pfx, "w2", is_nvfp4, device, e4m3_lut, e2m1_lut)
                    qw2, sc2 = quantize_int4_block32_mse_gpu(w2_f)
                    pw2 = prepack_int4_mixed_gemm_gpu(qw2)
                    del w2_f, qw2

                    reg_moe_packed(ip, pw1, sc1, pw2, sc2)
                    del pw1, sc1, pw2, sc2
                reg_layer_misc(ip)
                print(f"  [Target {moe_quant.upper()}] Quantized & prepacked physical layer {ip:2d}/23 in {time.perf_counter() - t_l:.2f}s", flush=True)

        blob.close()
        write_target_weight_metadata(out_dir, inits, provenance)

    # Inline constants
    inits["const.split_swa"] = numpy_helper.from_array(np.array([3072, 2048, 384, 3072], dtype=np.int64), "const.split_swa")
    inits["const.split_full"] = numpy_helper.from_array(np.array([3072, 384, 3072], dtype=np.int64), "const.split_full")
    inits["const.dyn_3d_shape"] = numpy_helper.from_array(np.array([-1, 16, 4], dtype=np.int64), "const.dyn_3d_shape")
    inits["const.slice_0"] = numpy_helper.from_array(np.array([0], dtype=np.int64), "const.slice_0")
    inits["const.slice_vocab"] = numpy_helper.from_array(np.array([unpadded_vocab], dtype=np.int64), "const.slice_vocab")
    inits["const.axis_1"] = numpy_helper.from_array(np.array([1], dtype=np.int64), "const.axis_1")
    inits["const.softcap"] = numpy_helper.from_array(np.array([softcap], dtype=np.float32), "const.softcap")
    inits["const.inv_softcap"] = numpy_helper.from_array(np.array([1.0 / softcap], dtype=np.float32), "const.inv_softcap")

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

    # 0. Inputs come directly from CPU `embedding.onnx` (`inputs_embeds`) -> RMSNorm
    nodes.append(
        helper.make_node(
            "SimplifiedLayerNormalization",
            ["inputs_embeds", "model.embed_norm.weight"],
            ["embed.normed"],
            name="/embed/RMSNorm",
            axis=-1,
            epsilon=eps,
            stash_type=1,
        )
    )

    aux_taps: list[str] = []

    def emit_mnb(act: str, pfx: str, k_in: int, n_out: int, out_name: str, node_name: str) -> None:
        nodes.append(
            helper.make_node(
                "MatMulNBits",
                [act, f"{pfx}.weight_Q4", f"{pfx}.weight_scales"],
                [out_name],
                name=node_name,
                domain="com.microsoft",
                K=k_in,
                N=n_out,
                bits=4,
                block_size=32,
                weight_prepacked=1,
            )
        )

    def emit_bf16_proj(act: str, w_name: str, k_in: int, n_out: int, out_name: str, node_name: str, out_dtype: int = TensorProto.BFLOAT16) -> None:
        kwargs: dict[str, Any] = {
            "K": k_in,
            "N": n_out,
            "packed_type": 30,
            "activation_type": "none",
        }
        if int(out_dtype) != int(TensorProto.BFLOAT16):
            kwargs["output_dtype"] = int(out_dtype)
        nodes.append(
            helper.make_node(
                "MatMulPacked",
                [act, w_name],
                [out_name],
                name=node_name,
                domain="com.microsoft",
                **kwargs,
            )
        )

    def emit_visit(ip: int, visit: int, cur_in: str, blocks: list[str], msgs: list[str] | None) -> str:
        if visit in TARGET_AUX_TAP_VISITS:
            aux_taps.append(cur_in)

        vp = f"/v{visit}_p{ip}"
        is_swa = is_swa_24[ip]
        if is_swa:
            swa_visits.append(visit)
        inp_sa = cur_in

        # 1. AttnRes + optional LoopControl + input RMSNorm
        if ip == 0:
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
                        "AttentionResidual",
                        [f"phys.{ip}.attn_res_q", f"phys.{ip}.attn_norm_2d", *blocks, cur_in],
                        [f"{vp}/in_qkv"],
                        name=f"{vp}/attn_res",
                        domain="com.microsoft",
                        epsilon=eps,
                        output_norm_epsilon=eps,
                    )
                )
                in_q = in_k = in_v = f"{vp}/in_qkv"
            else:
                in_q, in_k, in_v = f"{vp}/in_q", f"{vp}/in_k", f"{vp}/in_v"
                nodes.append(
                    helper.make_node(
                        "AttentionResidual",
                        [f"phys.{ip}.attn_res_q", f"phys.{ip}.qkv_norm_2d", *blocks, cur_in],
                        [in_q, in_k, in_v],
                        name=f"{vp}/attn_res",
                        domain="com.microsoft",
                        epsilon=eps,
                        output_norm_epsilon=eps,
                    )
                )
        else:
            if is_swa:
                mix0 = f"{vp}/mix_qkv"
                nodes.append(
                    helper.make_node(
                        "AttentionResidual",
                        [f"phys.{ip}.attn_res_q", "", *blocks, cur_in],
                        [mix0],
                        name=f"{vp}/attn_res",
                        domain="com.microsoft",
                        epsilon=eps,
                        output_norm_epsilon=eps,
                    )
                )
                raw_ins = [mix0, mix0, mix0]
                norm_names = [f"phys.{ip}.attn_norm_1d"] * 3
            else:
                raw_ins = [f"{vp}/mix_q", f"{vp}/mix_k", f"{vp}/mix_v"]
                nodes.append(
                    helper.make_node(
                        "AttentionResidual",
                        [f"phys.{ip}.attn_res_q", "", *blocks, cur_in],
                        raw_ins,
                        name=f"{vp}/attn_res",
                        domain="com.microsoft",
                        epsilon=eps,
                        output_norm_epsilon=eps,
                    )
                )
                norm_names = [f"phys.{ip}.q_norm_1d", f"phys.{ip}.k_norm_1d", f"phys.{ip}.v_norm_1d"]

            ctrl_outs = [f"{vp}/in_q", f"{vp}/in_k", f"{vp}/in_v"]
            for j in range(3):
                nodes.append(
                    helper.make_node(
                        "GatedLowRankUpdate",
                        [raw_ins[j], msgs[j], f"phys.{ip}.ctrl.{j}.w_down", f"phys.{ip}.ctrl.{j}.w_gf", norm_names[j]],
                        [ctrl_outs[j]],
                        name=f"{vp}/ctrl_{j}",
                        domain="com.microsoft",
                        epsilon=eps,
                        output_norm_epsilon=eps,
                    )
                )
            in_q, in_k, in_v = ctrl_outs

        # 2. Prepacked INT4 MatMulNBits Q/K/V/R/Gate projections + exact BF16 Sink (+ dynamic conv taps on full-attn)
        q_raw, kv_cat, r_raw, gate_raw, sink_raw = (
            f"{vp}/q_raw",
            f"{vp}/kv_raw_cat",
            f"{vp}/r_raw",
            f"{vp}/gate_raw",
            f"{vp}/sink_raw",
        )
        dyn_arg = ""
        num_dyn = 0
        is_core = core_start <= ip < core_end
        if is_swa and not is_core:
            qkvrg = f"{vp}/qkvrg_packed"
            emit_mnb(in_q, f"phys.{ip}.qkvrg", hidden, 8576, qkvrg, f"{vp}/qkvrg/MatMul_Q4")
            nodes.append(
                helper.make_node("Split", [qkvrg, "const.split_swa"], [q_raw, kv_cat, r_raw, gate_raw], name=f"{vp}/qkvrg/Split", axis=-1)
            )
        else:
            qrg = f"{vp}/qrg_packed"
            k_raw, v_raw = f"{vp}/k_raw", f"{vp}/v_raw"
            emit_mnb(in_q, f"phys.{ip}.qrg", hidden, 6528, qrg, f"{vp}/qrg/MatMul_Q4")
            nodes.append(
                helper.make_node("Split", [qrg, "const.split_full"], [q_raw, r_raw, gate_raw], name=f"{vp}/qrg/Split", axis=-1)
            )
            emit_mnb(in_k, f"phys.{ip}.wk", hidden, 1024, k_raw, f"{vp}/wk/MatMul_Q4")
            emit_mnb(in_v, f"phys.{ip}.wv", hidden, 1024, v_raw, f"{vp}/wv/MatMul_Q4")
            nodes.append(helper.make_node("Concat", [k_raw, v_raw], [kv_cat], name=f"{vp}/kv_cat", axis=-1))

            if not is_swa:
                kd_2d, vd_2d, kvd_2d, kvd_3d = f"{vp}/kd_2d", f"{vp}/vd_2d", f"{vp}/kvd_2d", f"{vp}/kvd_3d"
                emit_bf16_proj(in_k, f"phys.{ip}.k_conv_proj", hidden, 32, kd_2d, f"{vp}/kd_mm")
                emit_bf16_proj(in_v, f"phys.{ip}.v_conv_proj", hidden, 32, vd_2d, f"{vp}/vd_mm")
                nodes.append(helper.make_node("Concat", [kd_2d, vd_2d], [kvd_2d], name=f"{vp}/kvd_cat", axis=-1))
                nodes.append(helper.make_node("Reshape", [kvd_2d, "const.dyn_3d_shape"], [kvd_3d], name=f"{vp}/kvd_reshape"))
                dyn_arg = kvd_3d
                num_dyn = 16

        emit_bf16_proj(in_q, f"phys.{ip}.wsink", hidden, n_heads, sink_raw, f"{vp}/wsink_mm")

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

        # 4. Extended PagedAttention (packed KV, 2D head_sink, inline rel_query/rel_pos_table, output_gate, Q/K/R L2-clip, V-RMSNorm)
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
                k_quant_type="PER_CHANNEL" if use_int8_kv else "NONE",
                v_quant_type="PER_CHANNEL" if use_int8_kv else "NONE",
                qk_clip=qk_clip,
                rel_clip=rel_clip,
                v_rms_norm=1,
                v_rms_norm_epsilon=eps,
                log_scale_floor=0.0 if is_swa else n_floor,
                log_scale_alpha=0.0 if is_swa else alpha,
            )
        )

        # 5. Prepacked INT4 MatMulNBits `wo` + attn_post VarlenCausalConvWithState
        attn_proj = f"{vp}/attn_proj"
        emit_mnb(attn_val, f"phys.{ip}.wo", n_heads * head_dim, hidden, attn_proj, f"{vp}/wo/MatMul_Q4")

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

        # 6. MLP AttnRes + optional LoopControl + FP32 Router + Prepacked INT4 QMoE + ffn_post_conv commit
        if msgs is None:
            cur_m = f"{vp}/cur_m"
            nodes.append(
                helper.make_node(
                    "AttentionResidual",
                    [f"phys.{ip}.ffn_res_q", f"phys.{ip}.ffn_norm_2d", *blocks, cur_mid],
                    [cur_m],
                    name=f"{vp}/ffn_res",
                    domain="com.microsoft",
                    epsilon=eps,
                    output_norm_epsilon=eps,
                )
            )
        else:
            mix_m, cur_m = f"{vp}/mix_m", f"{vp}/cur_m"
            nodes.append(
                helper.make_node(
                    "AttentionResidual",
                    [f"phys.{ip}.ffn_res_q", "", *blocks, cur_mid],
                    [mix_m],
                    name=f"{vp}/ffn_res",
                    domain="com.microsoft",
                    epsilon=eps,
                    output_norm_epsilon=eps,
                )
            )
            nodes.append(
                helper.make_node(
                    "GatedLowRankUpdate",
                    [mix_m, msgs[3], f"phys.{ip}.ctrl.3.w_down", f"phys.{ip}.ctrl.3.w_gf", f"phys.{ip}.ffn_norm_1d"],
                    [cur_m],
                    name=f"{vp}/ctrl_3",
                    domain="com.microsoft",
                    epsilon=eps,
                    output_norm_epsilon=eps,
                )
            )

        router_logits = f"{vp}/router_logits"
        emit_bf16_proj(cur_m, f"phys.{ip}.router_w", hidden, n_experts, router_logits, f"{vp}/router_mm", out_dtype=TensorProto.FLOAT)

        moe_out = f"{vp}/moe_out"
        qmoe_inputs = [
            cur_m,
            router_logits,
            f"phys.{ip}.moe.fc1_w",
            f"phys.{ip}.moe.fc1_s",
            "",
            f"phys.{ip}.moe.fc2_w",
            f"phys.{ip}.moe.fc2_s",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            f"phys.{ip}.router_bias",
        ]
        if moe_quant == "nvfp4":
            qmoe_inputs.extend([f"phys.{ip}.moe.fc1_g", f"phys.{ip}.moe.fc2_g"])
        nodes.append(
            helper.make_node(
                "QMoE",
                qmoe_inputs,
                [moe_out],
                name=f"{vp}/QMoE",
                domain="com.microsoft",
                k=topk,
                normalize_routing_weights=1,
                routed_scaling_factor=route_scale,
                routing_type="sigmoid",
                activation_type="situ",
                activation_alpha=situ_beta,
                activation_beta=situ_lb,
                swiglu_fusion=1,
                expert_weight_bits=4,
                block_size=16 if moe_quant == "nvfp4" else 32,
                weights_prepacked=1,
                quant_type="nvfp4" if moe_quant == "nvfp4" else "int",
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
                    cur_mid,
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
                        "AttentionResidual",
                        [f"phys.{ip}.loop_msg_q", "", *bank, bank_out],
                        msgs_4,
                        name=f"/loop_p{p_idx}_ip{ip}/msg_mix",
                        domain="com.microsoft",
                        epsilon=eps,
                        output_norm_epsilon=eps,
                    )
                )
            cur = emit_visit(ip, visit_idx, cur, blocks_list, msgs_4)
            visit_idx += 1

    for ip in range(core_end, 24):
        cur = emit_visit(ip, visit_idx, cur, blocks_list, None)
        visit_idx += 1

    assert visit_idx == 48

    # Final AttnRes + RMSNorm + aux_hidden_states
    nodes.append(
        helper.make_node(
            "AttentionResidual",
            ["model.output_res_query.weight", "model.output_norm.weight", *blocks_list, cur],
            ["final.hidden"],
            name="/output/attn_res_norm",
            domain="com.microsoft",
            epsilon=eps,
            output_norm_epsilon=eps,
        )
    )
    aux_taps.append("final.hidden")
    nodes.append(helper.make_node("Concat", aux_taps, ["aux_hidden_states"], name="/output/aux_concat", axis=-1))

    # Selected LM head via shared prepacked INT4 MatMulNBits [200064, 2304] -> Slice [:200058] -> FP32 tanh softcap
    nodes.append(helper.make_node("Gather", ["final.hidden", "logits_indices"], ["final.selected"], name="/lm_head/Gather", axis=0))
    emit_mnb("final.selected", "lm_head.MatMul", hidden, lm_padded_vocab, "lm_head.raw_bf16", "/lm_head/MatMul_Q4")
    nodes.append(
        helper.make_node(
            "Slice",
            ["lm_head.raw_bf16", "const.slice_0", "const.slice_vocab", "const.axis_1"],
            ["lm_head.unpadded_bf16"],
            name="/lm_head/SliceUnpadded",
        )
    )
    nodes.append(helper.make_node("Cast", ["lm_head.unpadded_bf16"], ["lm_head.f32"], name="/lm_head/CastF32", to=TensorProto.FLOAT))
    nodes.append(helper.make_node("Mul", ["lm_head.f32", "const.inv_softcap"], ["lm_head.scaled"], name="/lm_head/MulInvSoftcap"))
    nodes.append(helper.make_node("Tanh", ["lm_head.scaled"], ["lm_head.tanh"], name="/lm_head/Tanh"))
    nodes.append(helper.make_node("Mul", ["lm_head.tanh", "const.softcap"], ["logits"], name="/lm_head/MulSoftcap"))

    kv_elem_type = TensorProto.INT8 if use_int8_kv else TensorProto.BFLOAT16
    graph_inputs = [
        helper.make_tensor_value_info("inputs_embeds", TensorProto.BFLOAT16, ["num_tokens", hidden]),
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
    for v in range(48):
        graph_inputs.append(
            helper.make_tensor_value_info(f"past_key_values.{v}.key", kv_elem_type, ["num_blocks", PAGED_BLOCK_SIZE, n_kv_heads, head_dim])
        )
        graph_inputs.append(
            helper.make_tensor_value_info(f"past_key_values.{v}.value", kv_elem_type, ["num_blocks", PAGED_BLOCK_SIZE, n_kv_heads, head_dim])
        )
        graph_outputs.append(
            helper.make_tensor_value_info(f"present.{v}.key", kv_elem_type, ["num_blocks", PAGED_BLOCK_SIZE, n_kv_heads, head_dim])
        )
        graph_outputs.append(
            helper.make_tensor_value_info(f"present.{v}.value", kv_elem_type, ["num_blocks", PAGED_BLOCK_SIZE, n_kv_heads, head_dim])
        )
    for v in range(48):
        graph_inputs.append(
            helper.make_tensor_value_info(f"past.{v}.conv", TensorProto.BFLOAT16, ["batch_size", CONV_TOTAL_CHANNELS, 3])
        )
        graph_outputs.append(
            helper.make_tensor_value_info(f"present.{v}.conv", TensorProto.BFLOAT16, ["batch_size", CONV_TOTAL_CHANNELS, 3])
        )
        graph_outputs.append(
            helper.make_tensor_value_info(
                f"state_update.{v}.conv_value", TensorProto.BFLOAT16, ["batch_size", STATE_UPDATE_CAPACITY, CONV_TOTAL_CHANNELS]
            )
        )

    used_inits = {inp for n in nodes for inp in n.input if inp}
    known_names = {vi.name for vi in graph_inputs} | {o for n in nodes for o in n.output if o} | set(inits)
    missing_names = used_inits - known_names
    if missing_names:
        raise RuntimeError(f"Unbound ONNX tensor inputs in INT4 target graph: {sorted(missing_names)}")
    kept_inits = [tp for k, tp in inits.items() if k in used_inits]

    graph = helper.make_graph(nodes, "inkling2_loop_int4", graph_inputs, graph_outputs, kept_inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)])
    onnx.save(model, str(out_dir / "model.onnx"))

    shared_inits = {
        "lm_head.MatMul.weight_Q4": inits["lm_head.MatMul.weight_Q4"],
        "lm_head.MatMul.weight_scales": inits["lm_head.MatMul.weight_scales"],
    }
    info = {
        "hidden_size": hidden,
        "head_dim": head_dim,
        "num_heads": n_heads,
        "num_kv_heads": n_kv_heads,
        "padded_vocab": padded_vocab,
        "unpadded_vocab": unpadded_vocab,
        "lm_padded_vocab": lm_padded_vocab,
        "sliding_window": swa_win,
        "eps": eps,
        "softcap": softcap,
    }
    return shared_inits, swa_visits, info




def make_int4_runtime_profiles(use_int8_kv: bool, max_context_length: int = 262144) -> list[dict[str, Any]]:
    # With INT8 per-channel target KV (4.0 MiB/block) + INT8 per-channel DSpark KV (1.5 MiB/block):
    #   target_blocks = floor((4.0 * num_blocks - 1.605) / 5.5)
    #   num_blocks = 1410 -> 1,025 target blocks -> FULL 262,144 (256K) max context with MoE offload!
    is_256k = max_context_length >= 262144
    blocks_256k = (1410 if is_256k else 705) if use_int8_kv else 705
    cap_label = "256k" if (use_int8_kv and is_256k) else "128k"
    # The base config enables CUDA graphs (cuda enable_cuda_graph=1), so profiles set ep.cuda.enable_cuda_graph only to
    # turn them off (12g/16g adaptive offload): a profile "1" would override a user's explicit enable_cuda_graph=0.
    offload_req_24g = {
        "session.moe.offload.mode": "required",
        "session.moe.offload.placement": "static",
        "session.moe.offload.cpu_execution": "auto",
        "session.moe.offload.device_expert_bytes": "auto",
        "session.moe.offload.device_working_bytes": "1006632960",
        "session.moe.offload.pinned_bytes": "536870912",
        "session.moe.offload.reserve_device_bytes": "3758096384",
        "session.moe.offload.elastic_reclaim_bytes": "6442450944",
    }
    offload_auto_32g = {
        "session.moe.offload.mode": "required",
        "session.moe.offload.placement": "static",
        "session.moe.offload.cpu_execution": "auto",
        "session.moe.offload.device_expert_bytes": "auto",
        "session.moe.offload.device_working_bytes": "1006632960",
        "session.moe.offload.pinned_bytes": "536870912",
        "session.moe.offload.reserve_device_bytes": "3758096384",
        "session.moe.offload.elastic_reclaim_bytes": "4294967296",
    }
    pure_gpu_48g = {
        "session.moe.offload.mode": "disabled",
    }
    return [
        {
            "id": "gpu-12g-64k" if use_int8_kv else "gpu-12g-16k",
            "eligibility": {
                "is_integrated": False,
                "minimum_total_device_memory_bytes": 11_000_000_000,
                "maximum_total_device_memory_bytes": 14_999_999_999,
            },
            "overlay": {
                "model": {
                    "decoder": {
                        "session_options": {
                            "session.moe.offload.mode": "required",
                            "session.moe.offload.placement": "adaptive",
                            "session.moe.offload.cpu_execution": "auto",
                            "session.moe.offload.device_expert_bytes": "auto",
                            "session.moe.offload.reserve_device_bytes": "2348810240",
                            "session.moe.offload.device_working_bytes": "335544320",
                            "session.moe.offload.pinned_bytes": "201326592",
                            "session.moe.offload.elastic_reclaim_bytes": "1610612736",
                            "ep.cuda.enable_cuda_graph": "0",
                        }
                    }
                },
                "engine": {"dynamic_batching": {"num_blocks": 355 if use_int8_kv else 90, "max_batch_size": 1, "max_scheduled_tokens": 2048}},
                "search": {"chunk_size": 2048},
                "speculative": {"max_draft_tokens": 3},
            },
        },
        {
            "id": "gpu-16g-128k" if use_int8_kv else "gpu-16g-32k",
            "eligibility": {
                "is_integrated": False,
                "minimum_total_device_memory_bytes": 15_000_000_000,
                "maximum_total_device_memory_bytes": 23_999_999_999,
            },
            "overlay": {
                "model": {
                    "decoder": {
                        "session_options": {
                            "session.moe.offload.mode": "required",
                            "session.moe.offload.placement": "adaptive",
                            "session.moe.offload.cpu_execution": "auto",
                            "session.moe.offload.device_expert_bytes": "auto",
                            "session.moe.offload.reserve_device_bytes": "1610612736",
                            "session.moe.offload.device_working_bytes": "402653184",
                            "session.moe.offload.pinned_bytes": "201326592",
                            "session.moe.offload.elastic_reclaim_bytes": "3087007744",
                            "ep.cuda.enable_cuda_graph": "0",
                        }
                    }
                },
                "engine": {"dynamic_batching": {"num_blocks": 705 if use_int8_kv else 190, "max_batch_size": 1, "max_scheduled_tokens": 2048}},
                "search": {"chunk_size": 2048},
                "speculative": {"max_draft_tokens": 4},
            },
        },
        {
            "id": f"gpu-24g-{cap_label}" if use_int8_kv else "gpu-24g-64k",
            "eligibility": {
                "is_integrated": False,
                "minimum_total_device_memory_bytes": 24_000_000_000,
                "maximum_total_device_memory_bytes": 31_999_999_999,
            },
            "overlay": {
                "model": {"decoder": {"session_options": dict(offload_req_24g)}},
                "engine": {"dynamic_batching": {"num_blocks": blocks_256k if use_int8_kv else 442, "max_batch_size": 1, "max_scheduled_tokens": 2048}},
                "search": {"chunk_size": 2048},
            },
        },
        {
            "id": f"gpu-32g-{cap_label}",
            "eligibility": {
                "is_integrated": False,
                "minimum_total_device_memory_bytes": 32_000_000_000,
                "maximum_total_device_memory_bytes": 45_999_999_999,
            },
            "overlay": {
                "model": {"decoder": {"session_options": dict(offload_auto_32g)}},
                "engine": {"dynamic_batching": {"num_blocks": blocks_256k, "max_batch_size": 1, "max_scheduled_tokens": 2048}},
                "search": {"chunk_size": 2048},
            },
        },
        {
            "id": f"gpu-48g-offload-{cap_label}",
            "eligibility": {
                "is_integrated": False,
                "minimum_total_device_memory_bytes": 46_000_000_000,
                "maximum_free_device_memory_bytes": 45_999_999_999,
            },
            "overlay": {
                "model": {"decoder": {"session_options": dict(offload_auto_32g)}},
                "engine": {"dynamic_batching": {"num_blocks": blocks_256k, "max_batch_size": 1, "max_scheduled_tokens": 2048}},
                "search": {"chunk_size": 2048},
            },
        },
        {
            "id": f"gpu-48g-{cap_label}",
            "eligibility": {
                "is_integrated": False,
                "minimum_total_device_memory_bytes": 46_000_000_000,
                "minimum_free_device_memory_bytes": 46_000_000_000,
            },
            "overlay": {
                "model": {"decoder": {"session_options": dict(pure_gpu_48g)}},
                "engine": {"dynamic_batching": {"num_blocks": blocks_256k, "max_batch_size": 1, "max_scheduled_tokens": 4096}},
                "search": {"chunk_size": 4096},
            },
        },
        {
            "id": f"integrated-gpu-24g-{cap_label}" if use_int8_kv else "integrated-gpu-24g",
            "eligibility": {
                "is_integrated": True,
                "minimum_total_device_memory_bytes": 1,
                "minimum_free_device_memory_bytes": 24_000_000_000,
                "maximum_free_device_memory_bytes": 31_999_999_999,
            },
            "overlay": {
                "model": {"decoder": {"session_options": dict(offload_req_24g)}},
                "engine": {"dynamic_batching": {"num_blocks": blocks_256k if use_int8_kv else 442, "max_batch_size": 1, "max_scheduled_tokens": 2048}},
                "search": {"chunk_size": 2048},
            },
        },
        {
            "id": f"integrated-gpu-32g-{cap_label}" if use_int8_kv else "integrated-gpu-32g",
            "eligibility": {
                "is_integrated": True,
                "minimum_total_device_memory_bytes": 1,
                "minimum_free_device_memory_bytes": 32_000_000_000,
                "maximum_free_device_memory_bytes": 45_999_999_999,
            },
            "overlay": {
                "model": {"decoder": {"session_options": dict(offload_auto_32g)}},
                "engine": {"dynamic_batching": {"num_blocks": blocks_256k, "max_batch_size": 1, "max_scheduled_tokens": 2048}},
                "search": {"chunk_size": 2048},
            },
        },
        {
            "id": f"integrated-gpu-48g-{cap_label}" if use_int8_kv else "integrated-gpu-48g",
            "eligibility": {
                "is_integrated": True,
                "minimum_total_device_memory_bytes": 1,
                "minimum_free_device_memory_bytes": 46_000_000_000,
            },
            "overlay": {
                "model": {"decoder": {"session_options": dict(pure_gpu_48g)}},
                "engine": {"dynamic_batching": {"num_blocks": blocks_256k, "max_batch_size": 1, "max_scheduled_tokens": 4096}},
                "search": {"chunk_size": 4096},
            },
        },
    ]


def make_int4_genai_config(
    swa_visits: list[int],
    target_info: dict[str, Any],
    *,
    use_int8_kv: bool,
    max_context_length: int = 262144,
) -> dict[str, Any]:
    all_48 = list(range(48))
    cuda_opts = {
        "enable_cuda_graph": "1",
        "arena_extend_strategy": "kSameAsRequested",
    }
    return {
        "model": {
            "type": "inkling2_loop_text",
            "vocab_size": target_info["unpadded_vocab"],
            "eos_token_id": 200006,
            "pad_token_id": 199999,
            "context_length": max_context_length,
            "embedding": {
                "filename": "embedding.onnx",
                "session_options": {"intra_op_num_threads": 1},
                "inputs": {"input_ids": "input_ids"},
                "outputs": {"inputs_embeds": "inputs_embeds"},
                "prefault": True,
            },
            "decoder": {
                "filename": "model.onnx",
                "head_size": target_info["head_dim"],
                "hidden_size": target_info["hidden_size"],
                "num_attention_heads": target_info["num_heads"],
                "num_key_value_heads": target_info["num_kv_heads"],
                "num_hidden_layers": 48,
                "state_update_capacity": STATE_UPDATE_CAPACITY,
                "session_options": {
                    "log_id": "onnxruntime-genai",
                    "ep.cuda.fpa_intb_gemm": "1",
                    "ep.cuda.fpa_intb_gemv_wave_aware": "1",
                    "ep.cuda.fpa_intb_gemv_paired_k": "1",
                    "ep.cuda.moe_gemv_tc_min_rows": "8",
                    "ep.cuda.matmul_nbits_m_chunk_size": "2048",
                    "ep.cuda.enable_gemm_auto_tune": "1",
                    "session.use_device_allocator_for_initializers": "1",
                    "session.use_external_initializer_file_buffers_directly": "1",
                    "session.moe.offload.mode": "required",
                    "session.moe.offload.placement": "static",
                    "session.moe.offload.cpu_execution": "auto",
                    "session.moe.offload.device_expert_bytes": "auto",
                    "session.moe.offload.device_working_bytes": "1006632960",
                    "session.moe.offload.pinned_bytes": "536870912",
                    "session.moe.offload.reserve_device_bytes": "3758096384",
                    "session.moe.offload.elastic_reclaim_bytes": "6442450944",
                    "provider_options": [{"cuda": dict(cuda_opts)}],
                },
                "sliding_window": {
                    "window_size": target_info["sliding_window"],
                    "pad_value": 0,
                    "alignment": "right",
                    "slide_key_value_cache": True,
                    "slide_inputs": True,
                    "layers": swa_visits,
                },
                "inputs": {
                    "input_ids": "input_ids",
                    "inputs_embeds": "inputs_embeds",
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
                "shared_initializers": [],
            },
        },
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
                "num_blocks": (1410 if max_context_length >= 262144 else 705) if use_int8_kv else 180,
                "max_scheduled_tokens": 2048,
                "prefix_caching": False,
            }
        },
        "runtime_profiles": make_int4_runtime_profiles(use_int8_kv=use_int8_kv, max_context_length=max_context_length),
    }










def validate_final_package(package_dir: Path, manifest: dict[str, Any]) -> None:
    config = json.loads((package_dir / "genai_config.json").read_text(encoding="utf-8"))
    for required in ("tokenizer.json", WEIGHTS_INDEX_FILE):
        if not (package_dir / required).is_file():
            raise ValueError(f"Staged INT4 package is missing {required}")
    for role, name in (("decoder", "model.onnx"), ("embedding", "embedding.onnx")):
        if config["model"][role]["filename"] != name:
            raise ValueError(f"Staged INT4 config must point {role} at {name}")
        graph = onnx.load(str(package_dir / name), load_external_data=False).graph
        blob_name = f"{name}.data"
        size = (package_dir / blob_name).stat().st_size
        external = [_shared_init_descriptor(tp) for tp in graph.initializer if tp.data_location == TensorProto.EXTERNAL]
        index = read_weight_index(package_dir) if role == "decoder" else external
        by_name = {desc["name"]: desc for desc in index}
        if not external or len(by_name) != len(index) or any(by_name.get(desc["name"]) != desc for desc in external):
            raise ValueError(f"Staged INT4 initializer index does not match {name}")
        for desc in index:
            offset, length = int(desc["offset"]), int(desc["length"])
            if desc["data_file"] != blob_name or offset < 0 or length <= 0 or offset + length > size:
                raise ValueError(f"Staged INT4 initializer {desc['name']} is outside {blob_name}")
        if role == "decoder":
            kv_inputs = [value for value in graph.input if value.name.startswith("past_key_values.")]
            if not kv_inputs or any(value.type.tensor_type.elem_type != TensorProto.INT8 for value in kv_inputs):
                raise ValueError("Staged target model does not have INT8 KV inputs")
    for filename, key in (
        (WEIGHTS_PROVENANCE_FILE, "weights_provenance"),
        (KV_SCALES_PROVENANCE_FILE, "kv_scale_provenance"),
    ):
        if not manifest[key] or read_provenance(package_dir, filename, key) != manifest[key]:
            raise ValueError(f"Staged INT4 package has missing or inconsistent {filename}")


def export_int4_int8kv_package(
    hf_dir: Path,
    out_dir: Path,
    *,
    ort_lib_dir: str,
    plugin_dll: str,
    cached_pkg_dir: Path | None = None,
    reuse_kv_scales: bool = False,
    moe_quant: str = "int4",
    quant_method: str = "gptq",
    gptq_seqs: int = 64,
    gptq_seq_len: int = 256,
    calib_method: str = "mse",
    calib_seq_len: int = 1024,
    calib_num_seqs: int = 24,
    rope_max_positions: int = 262400,
) -> Path:
    if torch is None:
        raise RuntimeError("PyTorch is required to export an INT4 package")
    t0 = time.perf_counter()
    hf_dir = hf_dir.resolve()
    out_dir = out_dir.resolve()
    cached_pkg = cached_pkg_dir.resolve() if cached_pkg_dir else None
    inputs = [hf_dir]
    if cached_pkg is not None and cached_pkg != out_dir:
        inputs.append(cached_pkg)
    check_output_dir(out_dir, inputs, can_replace=_is_replaceable_int4_package)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    # A TemporaryDirectory is created with mode 0o700 and would be published with it; a plain mkdir honors the umask,
    # and a replaced package keeps its previous permissions.
    staging = out_dir.parent / f".{out_dir.name}.staging-{os.getpid()}-{os.urandom(4).hex()}"
    staging.mkdir()
    try:
        if out_dir.is_dir():
            shutil.copymode(out_dir, staging)
        manifest = _export_int4_contents(
            hf_dir, staging, out_dir, cached_pkg,
            ort_lib_dir=ort_lib_dir or os.environ.get("ORT_LIB_DIR", ""),
            plugin_dll=plugin_dll or os.environ.get("ORT_CUDA_PLUGIN_PATH", ""),
            reuse_kv_scales=reuse_kv_scales, moe_quant=moe_quant, quant_method=quant_method,
            gptq_seqs=gptq_seqs, gptq_seq_len=gptq_seq_len, calib_method=calib_method,
            calib_seq_len=calib_seq_len, calib_num_seqs=calib_num_seqs, rope_max_positions=rope_max_positions,
        )
        validate_final_package(staging, manifest)
        (staging / "package_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        replace_package_dir(staging, out_dir, can_replace=_is_replaceable_int4_package)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    print(f"Exported INT4+INT8KV package to {out_dir} in {time.perf_counter() - t0:.2f}s:\n{json.dumps(manifest, indent=2)}", flush=True)
    return out_dir


def _export_int4_contents(
    hf_dir: Path,
    out_dir: Path,
    previous_out: Path,
    cached_pkg: Path | None,
    *,
    ort_lib_dir: str,
    plugin_dll: str,
    reuse_kv_scales: bool,
    moe_quant: str,
    quant_method: str,
    gptq_seqs: int,
    gptq_seq_len: int,
    calib_method: str,
    calib_seq_len: int,
    calib_num_seqs: int,
    rope_max_positions: int,
) -> dict[str, Any]:
    max_context_length = min(rope_max_positions, 262144)
    fingerprint = checkpoint_fingerprint(hf_dir)
    cache_dirs = [cached_pkg, previous_out] if cached_pkg is not None and cached_pkg != previous_out else [previous_out]
    asset_src_dir = next(
        (path for path in (hf_dir, *cache_dirs) if (path / "tokenizer.json").is_file()), hf_dir,
    )
    expected_weights = weights_provenance(
        fingerprint, moe_quant=moe_quant, quant_method=quant_method, gptq_seqs=gptq_seqs, gptq_seq_len=gptq_seq_len,
        gptq_tokenizer_hash=tokenizer_fingerprint(asset_src_dir) if quant_method == "gptq" else None,
    )

    def cached_checkpoint(package_dir: Path) -> str | None:
        recorded = read_provenance(package_dir, WEIGHTS_PROVENANCE_FILE, "weights_provenance")
        return recorded.get("checkpoint_fingerprint") if isinstance(recorded, dict) else None

    for asset in (*TOKENIZER_ASSETS, "generation_config.json"):
        src, dst = asset_src_dir / asset, out_dir / asset
        if src.is_file():
            if asset == "chat_template.jinja":
                dst.write_text(normalized_chat_template(src), encoding="utf-8")
            else:
                shutil.copy2(src, dst)

    weights_src = next(
        (path for path in cache_dirs if cache_has_weights(path) and reusable_weights_provenance(path, expected_weights)),
        None,
    )
    if cached_pkg is not None and weights_src != cached_pkg:
        print(f"Not reusing prepacked weights from {cached_pkg}: artifacts or provenance do not match", flush=True)
    weight_checkpoint = fingerprint or (cached_checkpoint(weights_src) if weights_src else None)
    embedding_src = next(
        (
            path for path in dict.fromkeys([previous_out, *cache_dirs])
            if weight_checkpoint and cached_checkpoint(path) == weight_checkpoint
            and (path / "embedding.onnx").is_file() and (path / "embedding.onnx.data").is_file()
        ),
        None,
    )

    device = torch.device("cuda:0")
    verify_gpu_prepacker_once(device)
    st_file = hf_dir / "model-00001-of-00001.safetensors"
    st = SafetensorsMmap(st_file) if st_file.is_file() else None
    try:
        print(f"=== Step 1/3: Building CPU embedding + BF16-KV INT4 MatMulNBits + {moe_quant.upper()} QMoE baseline ===", flush=True)
        if embedding_src is not None:
            link_or_copy(embedding_src / "embedding.onnx.data", out_dir / "embedding.onnx.data")
            shutil.copy2(embedding_src / "embedding.onnx", out_dir / "embedding.onnx")
        else:
            assert st is not None, "model-00001-of-00001.safetensors required when embedding.onnx is not cached"
            build_cpu_embedding_onnx(st, out_dir)
        _, swa_visits, target_info = build_target_int4_onnx(
            hf_dir,
            st,
            out_dir,
            device,
            kv_scales=None,
            cached_weights_dir=weights_src,
            moe_quant=moe_quant,
            quant_method=quant_method,
            gptq_seqs=gptq_seqs,
            gptq_seq_len=gptq_seq_len,
            provenance=expected_weights,
            gptq_tokenizer_dir=asset_src_dir,
        )
        base_cfg = make_int4_genai_config(
            swa_visits, target_info, use_int8_kv=False, max_context_length=max_context_length
        )
        (out_dir / "genai_config.json").write_text(json.dumps(base_cfg, indent=2) + "\n", encoding="utf-8")
    finally:
        if st is not None:
            st.close()
    torch.cuda.empty_cache()

    weights_now = read_provenance(out_dir, WEIGHTS_PROVENANCE_FILE, "weights_provenance")
    expected_kv = kv_scales_provenance(
        weights_now, calib_method=calib_method, calib_seq_len=calib_seq_len, calib_num_seqs=calib_num_seqs,
        tokenizer_hash=tokenizer_fingerprint(out_dir),
    )
    scales_path = out_dir / "kv_scales_int8_per_channel.json"
    # KV scales are calibrated against specific weights; reuse them only when that provenance matches.
    kv_provenance = None
    scale_sources = [previous_out]
    if reuse_kv_scales and cached_pkg is not None and cached_pkg != previous_out:
        scale_sources.append(cached_pkg)
    for path in scale_sources:
        if (path / scales_path.name).is_file():
            if read_provenance(path, KV_SCALES_PROVENANCE_FILE, "kv_scale_provenance") == expected_kv:
                shutil.copy2(path / scales_path.name, scales_path)
                kv_provenance = expected_kv
                break
            print(f"Not reusing KV scales from {path}: weights, tokenizer, or calibration settings differ", flush=True)
    if kv_provenance is None:
        print(f"=== Step 2/3: Calibrating INT8 per-channel KV scales ({calib_method}, {calib_num_seqs}x{calib_seq_len}) ===", flush=True)
        setup_windows_dlls(ort_lib_dir, plugin_dll)
        if plugin_dll and os.path.isfile(plugin_dll):
            os.environ["ORT_CUDA_PLUGIN_PATH"] = plugin_dll
        from onnxruntime_genai.models.quantization.kv_cache_calibration import calibrate_kv_scales

        calibrate_kv_scales(
            model_path=str(out_dir / "model.onnx"),
            tokenizer_path=str(out_dir),
            out_json=str(scales_path),
            quant_type="int8_per_channel",
            method=calib_method,
            target_seq=calib_seq_len,
            num_seqs=calib_num_seqs,
            k_rotary_envelope=False,
        )
        kv_provenance = expected_kv
    else:
        print(f"=== Step 2/3: Reusing existing {scales_path} ===", flush=True)
    write_provenance(out_dir, KV_SCALES_PROVENANCE_FILE, kv_provenance)

    kv_scales = json.loads(scales_path.read_text(encoding="utf-8"))
    print(f"=== Step 3/3: Emitting final INT4 MatMulNBits + {moe_quant.upper()} QMoE + INT8-KV model.onnx & genai_config.json ===", flush=True)
    _, swa_visits, target_info = build_target_int4_onnx(
        hf_dir,
        None,
        out_dir,
        device,
        kv_scales=kv_scales,
        cached_weights_dir=out_dir,
        moe_quant=moe_quant,
        quant_method=quant_method,
        gptq_seqs=gptq_seqs,
        gptq_seq_len=gptq_seq_len,
        provenance=expected_weights,
        gptq_tokenizer_dir=asset_src_dir,
    )

    final_cfg = make_int4_genai_config(
        swa_visits, target_info, use_int8_kv=True, max_context_length=max_context_length
    )
    (out_dir / "genai_config.json").write_text(json.dumps(final_cfg, indent=2) + "\n", encoding="utf-8")
    return {
        "variant": f"{moe_quant.upper()}_QMoE_INT4_MatMulNBits_INT8KV_CpuEmbed",
        "moe_quant": moe_quant,
        "weight_quant_method": quant_method,
        "hf_source": str(hf_dir),
        "kv_cache_scheme": "int8_per_channel",
        "kv_scale_file": "kv_scales_int8_per_channel.json",
        "kv_calibration_method": calib_method,
        "weights_provenance": weights_now,
        "kv_scale_provenance": kv_provenance,
        "model_data_bytes": (out_dir / "model.onnx.data").stat().st_size,
        "embedding_data_bytes": (out_dir / "embedding.onnx.data").stat().st_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-dir", required=True, help="Path to Inkling-2-Mini HF model directory")
    parser.add_argument("--cached-pkg-dir", default="", help="Optional existing INT4/NVFP4 package dir to reuse prepacked weights from")
    parser.add_argument("--reuse-kv-scales", action="store_true", help="Reuse the cached target KV scale JSON from --cached-pkg-dir")
    parser.add_argument("--out-dir", required=True, help="Output package directory")
    parser.add_argument("--moe-quant", default="nvfp4", choices=["nvfp4", "int4"])
    parser.add_argument("--ort-lib-dir", default=os.environ.get("ORT_LIB_DIR", ""))
    parser.add_argument("--plugin", default=os.environ.get("ORT_CUDA_PLUGIN_PATH", ""))
    parser.add_argument("--quant-method", default="gptq", choices=["gptq", "mse"])
    parser.add_argument("--gptq-seqs", type=int, default=64)
    parser.add_argument("--gptq-seq-len", type=int, default=256)
    parser.add_argument("--calib-method", default="mse", choices=["minmax", "mse", "percentile"])
    parser.add_argument("--calib-seq-len", type=int, default=1024)
    parser.add_argument("--calib-num-seqs", type=int, default=24)
    parser.add_argument("--rope-max-positions", type=int, default=262400)
    args = parser.parse_args()
    export_int4_int8kv_package(
        Path(args.hf_dir),
        Path(args.out_dir),
        ort_lib_dir=args.ort_lib_dir,
        plugin_dll=args.plugin,
        cached_pkg_dir=Path(args.cached_pkg_dir) if args.cached_pkg_dir else None,
        reuse_kv_scales=args.reuse_kv_scales,
        moe_quant=args.moe_quant,
        quant_method=args.quant_method,
        gptq_seqs=args.gptq_seqs,
        gptq_seq_len=args.gptq_seq_len,
        calib_method=args.calib_method,
        calib_seq_len=args.calib_seq_len,
        calib_num_seqs=args.calib_num_seqs,
        rope_max_positions=args.rope_max_positions,
    )


if __name__ == "__main__":
    main()
