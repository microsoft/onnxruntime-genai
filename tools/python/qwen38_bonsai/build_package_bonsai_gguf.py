#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""
Export PrismML Ternary Bonsai 2.5 27B GGUF models (e.g. Ternary-Bonsai-2.5-27B-PTQ1_0.gguf
and Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf) to ONNX Runtime GenAI model packages
(`model.type = "qwen3_5_text"`) for the CUDA plugin EP:

  - Zero-copy packed weight references directly into the hard-linked `.gguf` file:
      * Token embedding (`token_embd.weight`):
          `com.microsoft::GatherPacked` (`packed_type = 143` PTQ1_0) ->
          `com.microsoft::FastWalshHadamard` (`post_scale = signs_5120`, `block_size = 1024`)
      * All 64 trunk layers' ternary projections (GDN `qkv/z/out`, full-attn `q/k/v/o`, MLP `gate/up/down`):
          `com.microsoft::MatMulPacked` (`packed_type = 143` PTQ1_0) with the input Hadamard folded in
          (`input_hadamard_block_size = 1024`, input 5 `input_hadamard_signs = signs_K`); `--no-fuse-hadamard`
          keeps a shared `com.microsoft::FastWalshHadamard` (`pre_scale = signs_K`) node before them instead
      * LM head (`output.weight` or tied `token_embd.weight`):
          `com.microsoft::MatMulPacked` (`packed_type = 143` PTQ1_0) with the same folded input Hadamard
  - Optional 1-layer self-speculative MTP head (`mtp.onnx`) when `qwen35.nextn_predict_layers == 1`:
      * Shares `token_embd.weight` and `output.weight` with `model.onnx`
      * Consumes `blk.64.*` Q4_0 (`packed_type = 2`) projections zero-copy from `.gguf`
  - Small non-packed weights & Hadamard sign vectors (`gguf_small_weights.data`):
      * RMSNorm weights (already include Qwen3.5/3.8 +1 offset in GGUF)
      * GDN `ssm_alpha` and `ssm_beta` unpermuted to HF grouped `[16, 3]` order (stored as F16 `packed_type = 1`
        for fast 1-CTA-per-row GEMV with `output_dtype = FLOAT`)
      * GDN `A_log = log(-ssm_a)` and `dt_bias` unpermuted to HF grouped `[16, 3]` order
      * GDN `conv1d.weight` in matching GGUF channel order
      * Explicit Hadamard +/-1 sign vectors (`prism.hadamard.signs.{width}`)
      * Float32 MRoPE `cos_cache` and `sin_cache` (`[context_length, 32]`)
  - Tokenizer assets (`tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`):
      * Copied from `--tokenizer-dir` when provided, or synthesized directly from the GGUF
        `tokenizer.ggml.*` metadata so standalone GGUF repositories export with zero extra downloads.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen38_flash_next.package_paths import reject_output_overlap

ALIGN_BYTES = 256
PAGED_BLOCK_SIZE = 256

GGML_BLOCK_SPECS: dict[int, tuple[int, int]] = {
    0: (1, 4),  # F32
    1: (1, 2),  # F16
    2: (32, 18),  # Q4_0
    6: (32, 22),  # Q5_0
    8: (32, 34),  # Q8_0
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),  # IQ4_NL
    21: (256, 110),  # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136),  # IQ4_XS
    26: (1, 4),  # I32
    30: (1, 2),  # BF16
    42: (64, 18),  # Q2_0
    143: (128, 28),  # PTQ1_0
}

# Added tokens in Qwen3.5/Qwen3.8 that carry `special: False` in HuggingFace `tokenizer.json`.
_QWEN35_NON_SPECIAL_ADDED_TOKENS = frozenset(
    {
        "<|fim_prefix|>",
        "<|fim_middle|>",
        "<|fim_suffix|>",
        "<|fim_pad|>",
        "<|repo_name|>",
        "<|file_sep|>",
    }
)

_QWEN35_PRETOKENIZER_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| "
    r"?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def align_up(offset: int, align: int = ALIGN_BYTES) -> int:
    return (offset + align - 1) & ~(align - 1)


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = arr.view(np.uint32)
    u16 = ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype(np.uint16)
    return np.where(np.isnan(arr), np.uint16(0x7FC0), u16)


def link_or_copy_file(src: Path, dst: Path, *, force_copy: bool = False) -> None:
    src = src.resolve()
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if force_copy:
        shutil.copy2(src, dst)
        return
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

    def write_f16(self, arr_f32: np.ndarray, name: str) -> TensorProto:
        a = np.ascontiguousarray(arr_f32, dtype=np.float32)
        if not np.all(np.isfinite(a)) or (a.size > 0 and float(np.max(np.abs(a))) > 65504.0):
            raise ValueError(f"Initializer {name} overflows float16 range")
        f16 = a.astype(np.float16)
        return self.write_raw(f16.tobytes(), TensorProto.FLOAT16, f16.shape, name)

    def write_bf16(self, arr_f32: np.ndarray, name: str) -> TensorProto:
        u16 = f32_to_bf16_u16(arr_f32)
        return self.write_raw(u16.tobytes(), TensorProto.BFLOAT16, u16.shape, name)

    def write_typed(self, arr_f32: np.ndarray, io_dtype: int, name: str) -> TensorProto:
        if io_dtype == TensorProto.FLOAT16:
            return self.write_f16(arr_f32, name)
        if io_dtype == TensorProto.BFLOAT16:
            return self.write_bf16(arr_f32, name)
        if io_dtype == TensorProto.FLOAT:
            return self.write_f32(arr_f32, name)
        raise ValueError(f"Unsupported io_dtype={io_dtype}")

    def write_f16_packed_u8(self, arr_2d_f32: np.ndarray, name: str) -> TensorProto:
        """Write a 2D [N, K] float32 matrix as packed F16 UINT8 [N, K * 2] for MatMulPacked(packed_type=1)."""
        a = np.ascontiguousarray(arr_2d_f32, dtype=np.float32)
        if a.ndim != 2:
            raise ValueError(f"Expected 2D matrix for {name}, got shape={a.shape}")
        if not np.all(np.isfinite(a)) or (a.size > 0 and float(np.max(np.abs(a))) > 65504.0):
            raise ValueError(f"Matrix {name} overflows float16 range")
        u8 = a.astype("<f2").view(np.uint8).reshape(a.shape[0], a.shape[1] * 2)
        return self.write_raw(u8.tobytes(), TensorProto.UINT8, u8.shape, name)

    def close(self) -> None:
        self._fh.close()


class BonsaiGgufReader:
    """Zero-dependency streaming reader for PrismML Bonsai / Qwen3.5 GGUF v3 files."""

    def __init__(self, path: Path, *, read_tokenizer: bool = False) -> None:
        self.path = Path(path).resolve()
        self.metadata: dict[str, Any] = {}
        self.tensors: dict[str, dict[str, Any]] = {}
        self.data_start = 0
        self._parse(read_tokenizer=read_tokenizer)

    @staticmethod
    def _read_str(f) -> str:
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", errors="replace")

    @classmethod
    def _read_val(cls, f, vt: int, skip_large: bool = False):
        if vt == 0:
            return struct.unpack("<B", f.read(1))[0]
        if vt == 1:
            return struct.unpack("<b", f.read(1))[0]
        if vt == 2:
            return struct.unpack("<H", f.read(2))[0]
        if vt == 3:
            return struct.unpack("<h", f.read(2))[0]
        if vt == 4:
            return struct.unpack("<I", f.read(4))[0]
        if vt == 5:
            return struct.unpack("<i", f.read(4))[0]
        if vt == 6:
            return struct.unpack("<f", f.read(4))[0]
        if vt == 7:
            return bool(struct.unpack("<B", f.read(1))[0])
        if vt == 8:
            return cls._read_str(f)
        if vt == 9:
            et = struct.unpack("<I", f.read(4))[0]
            cnt = struct.unpack("<Q", f.read(8))[0]
            if skip_large and cnt > 1024:
                if et in (0, 1, 7):
                    f.seek(cnt, 1)
                elif et in (2, 3):
                    f.seek(cnt * 2, 1)
                elif et in (4, 5, 6):
                    f.seek(cnt * 4, 1)
                elif et in (10, 11, 12):
                    f.seek(cnt * 8, 1)
                elif et == 8:
                    for _ in range(cnt):
                        cls._read_str(f)
                else:
                    for _ in range(cnt):
                        cls._read_val(f, et, skip_large=True)
                return None
            if et == 5:
                return list(struct.unpack(f"<{cnt}i", f.read(4 * cnt)))
            if et == 4:
                return list(struct.unpack(f"<{cnt}I", f.read(4 * cnt)))
            if et == 6:
                return list(struct.unpack(f"<{cnt}f", f.read(4 * cnt)))
            return [cls._read_val(f, et, skip_large=skip_large) for _ in range(cnt)]
        if vt == 10:
            return struct.unpack("<Q", f.read(8))[0]
        if vt == 11:
            return struct.unpack("<q", f.read(8))[0]
        if vt == 12:
            return struct.unpack("<d", f.read(8))[0]
        raise ValueError(f"Unsupported GGUF value type {vt}")

    @staticmethod
    def _tensor_nbytes(ggml_type: int, dims: list[int]) -> int:
        spec = GGML_BLOCK_SPECS.get(ggml_type)
        if spec is None:
            raise ValueError(f"Unsupported GGUF tensor type {ggml_type}")
        block_elems, block_bytes = spec
        if not dims:
            raise ValueError("Tensor dims must be nonempty")
        if dims[0] % block_elems != 0:
            raise ValueError(f"GGUF dim[0]={dims[0]} not divisible by block_elems={block_elems} (type={ggml_type})")
        n_elem = int(np.prod(dims, dtype=np.int64))
        return (n_elem // block_elems) * block_bytes

    def _parse(self, *, read_tokenizer: bool) -> None:
        file_size = self.path.stat().st_size
        with open(self.path, "rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                raise ValueError(f"{self.path} is not a GGUF file (magic={magic!r})")
            version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
            if version < 2:
                raise ValueError(f"Unsupported GGUF version {version}")
            for _ in range(n_kv):
                k = self._read_str(f)
                vt = struct.unpack("<I", f.read(4))[0]
                skip = (
                    (not read_tokenizer)
                    and k.startswith("tokenizer.ggml.")
                    and k
                    not in (
                        "tokenizer.ggml.bos_token_id",
                        "tokenizer.ggml.eos_token_id",
                        "tokenizer.ggml.padding_token_id",
                        "tokenizer.ggml.pre",
                    )
                )
                v = self._read_val(f, vt, skip_large=skip)
                if v is not None or not skip:
                    self.metadata[k] = v

            alignment = int(self.metadata.get("general.alignment", 32))
            entries = []
            for _ in range(n_tensors):
                name = self._read_str(f)
                nd = struct.unpack("<I", f.read(4))[0]
                dims = [int(d) for d in struct.unpack(f"<{nd}Q", f.read(8 * nd))]
                ggml_type = int(struct.unpack("<I", f.read(4))[0])
                rel_off = int(struct.unpack("<Q", f.read(8))[0])
                entries.append((name, dims, ggml_type, rel_off))

            pos = f.tell()
            self.data_start = (pos + alignment - 1) & ~(alignment - 1)
            for name, dims, ggml_type, rel_off in entries:
                n_bytes = self._tensor_nbytes(ggml_type, dims)
                abs_off = self.data_start + rel_off
                if abs_off + n_bytes > file_size:
                    raise ValueError(f"Tensor {name} extends past EOF ({abs_off + n_bytes} > {file_size})")
                self.tensors[name] = {
                    "name": name,
                    "dims": dims,  # GGML order: [K, N]
                    "c_shape": tuple(reversed(dims)),  # C order: [N, K]
                    "ggml_type": ggml_type,
                    "data_offset": abs_off,
                    "n_bytes": n_bytes,
                }

    def read_numpy(self, name: str) -> np.ndarray:
        ti = self.tensors[name]
        gt = int(ti["ggml_type"])
        with open(self.path, "rb") as f:
            f.seek(ti["data_offset"])
            raw = f.read(ti["n_bytes"])
        if gt == 0:
            return np.frombuffer(raw, dtype=np.float32).copy().reshape(ti["c_shape"])
        if gt == 1:
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(ti["c_shape"])
        if gt == 30:
            u16 = np.frombuffer(raw, dtype=np.uint16)
            return (u16.astype(np.uint32) << 16).view(np.float32).copy().reshape(ti["c_shape"])
        if gt == 26:
            return np.frombuffer(raw, dtype=np.int32).copy().reshape(ti["c_shape"])
        raise ValueError(f"read_numpy unsupported for ggml_type={gt} ({name})")


def parse_prism_hadamard_contract(meta: dict[str, Any]) -> dict[str, Any]:
    """Parse and validate `prism.hadamard.*` GGUF metadata."""
    version = int(meta.get("prism.hadamard.version", 0))
    if version not in (1, 2):
        raise ValueError(f"Expected prism.hadamard.version in (1, 2), got {version!r}")
    tied_output = bool(meta.get("prism.hadamard.tied_output", False))
    if (version == 2) != tied_output:
        raise ValueError(f"prism.hadamard.version={version} inconsistent with tied_output={tied_output}")

    block_size = int(meta["prism.hadamard.block_size"])
    if block_size <= 0 or block_size > 4096 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"Invalid prism.hadamard.block_size={block_size}; expected power of two in [1, 4096]")
    transform = str(meta["prism.hadamard.transform"])
    if transform != "normalized-sylvester-walsh-hadamard":
        raise ValueError(f"Unsupported prism.hadamard.transform={transform!r}")
    axis = str(meta["prism.hadamard.axis"])
    if axis != "input-last-dimension":
        raise ValueError(f"Unsupported prism.hadamard.axis={axis!r}")

    sign_mode = str(meta["prism.hadamard.sign_mode"])
    if sign_mode not in ("identity", "explicit"):
        raise ValueError(f"Unsupported prism.hadamard.sign_mode={sign_mode!r}")

    signs_by_width: dict[int, np.ndarray] = {}
    if sign_mode == "explicit":
        sign_widths = [int(w) for w in meta.get("prism.hadamard.sign_widths", [])]
        sign_values = [int(v) for v in meta.get("prism.hadamard.sign_values", [])]
        if not sign_widths:
            raise ValueError("prism.hadamard.sign_mode=='explicit' requires non-empty sign_widths")
        off = 0
        for width in sign_widths:
            if width <= 0 or (width % block_size) != 0 or off + width > len(sign_values):
                raise ValueError(f"Invalid prism.hadamard sign width {width} (block_size={block_size})")
            if width in signs_by_width:
                raise ValueError(f"Duplicate prism.hadamard sign width {width}")
            arr = np.asarray(sign_values[off : off + width], dtype=np.int32)
            if not np.all((arr == 1) | (arr == -1)):
                raise ValueError(f"prism.hadamard sign values for width {width} must be +/-1")
            signs_by_width[width] = arr.astype(np.float32)
            off += width
        if off != len(sign_values):
            raise ValueError(f"prism.hadamard.sign_values length mismatch ({off} != {len(sign_values)})")

    weight_names = {str(x) for x in meta.get("prism.hadamard.weight_names", [])}
    if not weight_names:
        raise ValueError("prism.hadamard.weight_names is empty")
    inverse_names = {str(x) for x in meta.get("prism.hadamard.inverse_weight_names", [])}
    if weight_names & inverse_names:
        raise ValueError(f"Overlapping weight_names and inverse_weight_names: {weight_names & inverse_names}")
    if tied_output:
        if "token_embd.weight" not in inverse_names:
            raise ValueError("prism.hadamard.tied_output requires 'token_embd.weight' in inverse_weight_names")
        weight_names.add("output.weight")

    gdn_v_grouped = bool(meta.get("prism.hadamard.gdn_v_grouped", False))
    return {
        "version": version,
        "tied_output": tied_output,
        "block_size": block_size,
        "sign_mode": sign_mode,
        "signs_by_width": signs_by_width,
        "weight_names": weight_names,
        "inverse_names": inverse_names,
        "gdn_v_grouped": gdn_v_grouped,
    }


def make_v_head_perms(num_k_heads: int, num_v_heads: int, head_dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (v_perm, inv_v_perm) mapping between HF grouped [nk, nv/nk, hd] and GGUF tiled [nv/nk, nk, hd]."""
    g = num_v_heads // num_k_heads
    v_perm = (
        np.arange(num_v_heads * head_dim, dtype=np.int32)
        .reshape(num_k_heads, g, head_dim)
        .transpose(1, 0, 2)
        .reshape(-1)
    )
    inv_v_perm = np.argsort(v_perm).astype(np.int32)
    return v_perm, inv_v_perm


def fuse_input_hadamard(nodes: list[onnx.NodeProto], protected: set[str]) -> list[onnx.NodeProto]:
    """Fold FastWalshHadamard nodes whose consumers are all MatMulPacked A inputs into those consumers.

    Each consumer gets `input_hadamard_block_size` and the FWHT pre_scale as input 5 (`input_hadamard_signs`), which ORT
    defines as exactly the separate node's output; the PTQ1_0 CUDA fast path applies it inside its activation quantizer.
    """
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in nodes:
        for name in node.input:
            if name:
                consumers.setdefault(name, []).append(node)

    def foldable(node: onnx.NodeProto) -> bool:
        if node.op_type != "FastWalshHadamard" or node.domain != "com.microsoft" or len(node.input) > 2:
            return False
        out = node.output[0]
        users = consumers.get(out, [])
        return (
            out not in protected
            and bool(users)
            and all(
                u.op_type == "MatMulPacked"
                and len(u.input) == 2
                and u.input[0] == out
                and u.input[1] != out
                and not any(a.name == "input_hadamard_block_size" for a in u.attribute)
                for u in users
            )
        )

    fused: list[onnx.NodeProto] = []
    for node in nodes:
        if not foldable(node):
            fused.append(node)
            continue
        block_size = next(a.i for a in node.attribute if a.name == "block_size")
        signs = node.input[1] if len(node.input) > 1 else ""
        for user in consumers[node.output[0]]:
            user.input[0] = node.input[0]
            if signs:
                user.input.extend([""] * 3 + [signs])
            user.attribute.append(helper.make_attribute("input_hadamard_block_size", block_size))
    return fused


def build_rope_caches(context_length: int, rotary_dim: int, rope_theta: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute float32 MRoPE cos_cache and sin_cache matching PyTorch/HF float32 inv_freq."""
    inv_freq = np.float32(1.0) / (
        np.float32(rope_theta) ** (np.arange(0, rotary_dim, 2, dtype=np.float32) / np.float32(rotary_dim))
    )
    positions = np.arange(context_length, dtype=np.float32)
    freqs = np.outer(positions, inv_freq).astype(np.float32)
    return np.cos(freqs).astype(np.float32), np.sin(freqs).astype(np.float32)


def make_i64_const(name: str, values: list[int]) -> tuple[onnx.NodeProto, str]:
    arr = np.asarray(values, dtype=np.int64)
    tensor = onnx.helper.make_tensor(name, TensorProto.INT64, [len(values)], arr.tobytes(), raw=True)
    node = helper.make_node("Constant", [], [name], name=f"/const/{name}", value=tensor)
    return node, name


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
    gr: BonsaiGgufReader,
    hdmd: dict[str, Any],
    gguf_filename: str,
    hidden: int,
    vocab_size: int,
    io_dtype: int,
    out_dir: Path,
) -> None:
    """Build standalone CPU `embedding.onnx` using GatherPacked + FastWalshHadamard."""
    emb_w = gr.tensors["token_embd.weight"]
    packed_type = int(emb_w["ggml_type"])
    block_elems, block_bytes = GGML_BLOCK_SPECS[packed_type]
    row_bytes = (hidden // block_elems) * block_bytes

    inits: list[TensorProto] = [
        make_ext_init(
            "model.embed_tokens.weight",
            gguf_filename,
            emb_w["data_offset"],
            emb_w["n_bytes"],
            TensorProto.UINT8,
            [vocab_size, row_bytes],
        )
    ]
    nodes: list[onnx.NodeProto] = []
    use_inv = "token_embd.weight" in hdmd["inverse_names"]
    gather_out = "/embed/GatherPacked/output_0" if use_inv else "inputs_embeds"
    nodes.append(
        helper.make_node(
            "GatherPacked",
            ["model.embed_tokens.weight", "input_ids"],
            [gather_out],
            name="/embed/GatherPacked",
            domain="com.microsoft",
            K=hidden,
            packed_type=packed_type,
            output_dtype=int(io_dtype),
        )
    )
    if use_inv:
        fwht_inputs = [gather_out]
        if hdmd["sign_mode"] == "explicit":
            signs = hdmd["signs_by_width"][hidden]
            inits.append(
                helper.make_tensor(
                    f"prism.hadamard.signs.{hidden}",
                    TensorProto.FLOAT,
                    [hidden],
                    signs.tobytes(),
                    raw=True,
                )
            )
            fwht_inputs.extend(["", f"prism.hadamard.signs.{hidden}"])
        nodes.append(
            helper.make_node(
                "FastWalshHadamard",
                fwht_inputs,
                ["inputs_embeds"],
                name="/embed/FastWalshHadamard",
                domain="com.microsoft",
                block_size=int(hdmd["block_size"]),
            )
        )

    graph = helper.make_graph(
        nodes,
        "qwen38_bonsai_cpu_embedding",
        [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["num_tokens"])],
        [helper.make_tensor_value_info("inputs_embeds", int(io_dtype), ["num_tokens", hidden])],
        inits,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
    )
    onnx.save(model, str(out_dir / "embedding.onnx"))


def build_model_onnx(
    gr: BonsaiGgufReader,
    hdmd: dict[str, Any],
    gguf_filename: str,
    out_dir: Path,
    *,
    io_dtype: int = TensorProto.FLOAT16,
    cpu_embed: bool = False,
    include_hidden_states: bool = False,
    dflash2_aux_layers: list[int] | None = None,
    state_update_capacity: int = 0,
    blob: ExternalBlobWriter | None = None,
    fuse_hadamard: bool = True,
) -> dict[str, Any]:
    meta = gr.metadata
    arch = meta["general.architecture"]
    if arch != "qwen35":
        raise ValueError(f"Expected general.architecture == 'qwen35', got {arch!r}")

    total_blocks = int(meta["qwen35.block_count"])
    nextn_layers = int(meta.get("qwen35.nextn_predict_layers", 0))
    num_layers = total_blocks - nextn_layers
    if num_layers <= 0:
        raise ValueError(f"Invalid trunk layer count {num_layers} (block_count={total_blocks}, nextn={nextn_layers})")

    context_length = int(meta["qwen35.context_length"])
    hidden = int(meta["qwen35.embedding_length"])
    inter = int(meta["qwen35.feed_forward_length"])
    num_heads = int(meta["qwen35.attention.head_count"])
    num_kv_heads = int(meta["qwen35.attention.head_count_kv"])
    head_dim = int(meta["qwen35.attention.key_length"])
    rotary_dim = int(meta["qwen35.rope.dimension_count"])
    rope_theta = float(meta["qwen35.rope.freq_base"])
    rope_sections = [int(x) for x in meta["qwen35.rope.dimension_sections"][:3]]
    rms_eps = float(meta["qwen35.attention.layer_norm_rms_epsilon"])
    full_attn_interval = int(meta["qwen35.full_attention_interval"])

    ssm_conv_kernel = int(meta["qwen35.ssm.conv_kernel"])
    ssm_head_dim = int(meta["qwen35.ssm.state_size"])
    ssm_num_k_heads = int(meta["qwen35.ssm.group_count"])
    ssm_num_v_heads = int(meta["qwen35.ssm.time_step_rank"])
    ssm_inner = int(meta["qwen35.ssm.inner_size"])
    ssm_qk_dim = ssm_num_k_heads * ssm_head_dim
    ssm_conv_dim = 2 * ssm_qk_dim + ssm_inner
    ssm_rep = ssm_num_v_heads // ssm_num_k_heads

    recurrent_flags = meta.get("qwen35.attention.recurrent_layers")
    if recurrent_flags is not None:
        is_linear = [bool(x) for x in recurrent_flags[:num_layers]]
    else:
        is_linear = [((i + 1) % full_attn_interval) != 0 for i in range(num_layers)]

    full_attn_layers = [i for i in range(num_layers) if not is_linear[i]]
    linear_layers = [i for i in range(num_layers) if is_linear[i]]

    output_gguf_name = "token_embd.weight" if hdmd["tied_output"] else "output.weight"
    vocab_size = int(gr.tensors[output_gguf_name]["dims"][1])

    _, ivp1 = make_v_head_perms(ssm_num_k_heads, ssm_num_v_heads, 1)

    owns_blob = blob is None
    if blob is None:
        blob = ExternalBlobWriter(out_dir, "gguf_small_weights.data")

    inits: dict[str, TensorProto] = {}
    nodes: list[onnx.NodeProto] = []
    hdmd_block_size = int(hdmd["block_size"])

    def add_init(tp: TensorProto) -> str:
        if tp.name not in inits:
            inits[tp.name] = tp
        return tp.name

    def get_sign_init(width: int) -> str:
        if hdmd["sign_mode"] != "explicit":
            return ""
        name = f"prism.hadamard.signs.{width}"
        if name not in inits:
            if width not in hdmd["signs_by_width"]:
                raise ValueError(f"Missing prism.hadamard sign vector for width {width}")
            add_init(blob.write_f32(hdmd["signs_by_width"][width], name))
        return name

    def reg_gguf_packed(onnx_name: str, gguf_name: str) -> tuple[str, int, int, int]:
        ti = gr.tensors[gguf_name]
        k_dim, n_dim = int(ti["dims"][0]), int(ti["dims"][1])
        gt = int(ti["ggml_type"])
        bel, bbytes = GGML_BLOCK_SPECS[gt]
        rb = (k_dim // bel) * bbytes
        if rb * n_dim != ti["n_bytes"]:
            raise ValueError(f"{gguf_name}: byte size mismatch ({rb * n_dim} != {ti['n_bytes']})")
        init_name = add_init(
            make_ext_init(onnx_name, gguf_filename, ti["data_offset"], ti["n_bytes"], TensorProto.UINT8, [n_dim, rb])
        )
        return init_name, k_dim, n_dim, gt

    # Memoize forward Hadamard transforms on identical activation tensors within a graph.
    rotated_cache: dict[tuple[str, int], str] = {}

    def maybe_rotate_input(x_in: str, gguf_weight_name: str, width: int, scope: str) -> str:
        is_folded = gguf_weight_name in hdmd["weight_names"]
        if not is_folded:
            return x_in
        key = (x_in, width)
        if key in rotated_cache:
            return rotated_cache[key]
        rot_out = f"{scope}/FastWalshHadamard/output_0"
        sign_name = get_sign_init(width)
        fwht_inputs = [x_in, sign_name] if sign_name else [x_in]
        nodes.append(
            helper.make_node(
                "FastWalshHadamard",
                fwht_inputs,
                [rot_out],
                name=f"{scope}/FastWalshHadamard",
                domain="com.microsoft",
                block_size=hdmd_block_size,
            )
        )
        rotated_cache[key] = rot_out
        return rot_out

    def add_gguf_matmul(
        node_name: str,
        x_in: str,
        y_out: str,
        gguf_weight_name: str,
        *,
        onnx_weight_name: str | None = None,
        rot_scope: str | None = None,
        activation_type: str = "none",
        output_dtype: int = 0,
    ) -> None:
        w_onnx = onnx_weight_name or gguf_weight_name
        w_init, k_dim, n_dim, gt = reg_gguf_packed(w_onnx, gguf_weight_name)
        x_mm = maybe_rotate_input(x_in, gguf_weight_name, k_dim, rot_scope or node_name)
        attrs: dict[str, Any] = {"K": k_dim, "N": n_dim, "packed_type": gt}
        if activation_type != "none":
            attrs["activation_type"] = activation_type
        if output_dtype != 0:
            attrs["output_dtype"] = output_dtype
        nodes.append(
            helper.make_node(
                "MatMulPacked",
                [x_mm, w_init],
                [y_out],
                name=node_name,
                domain="com.microsoft",
                **attrs,
            )
        )

    consts: dict[str, str] = {}
    const_defs: list[tuple[str, list[int]]] = [
        ("split_qkv", [ssm_qk_dim, ssm_qk_dim, ssm_inner]),
        ("shape_qk_heads", [0, ssm_num_k_heads, ssm_head_dim]),
        ("shape_v_heads", [0, ssm_num_v_heads, ssm_head_dim]),
        ("shape_gdn_out", [0, ssm_inner]),
        ("shape_q_gate", [0, num_heads, 2 * head_dim]),
        ("split_q_gate", [head_dim, head_dim]),
        ("shape_q_flat", [0, num_heads * head_dim]),
        ("shape_head_256", [0, -1, head_dim]),
        ("shape_k_flat", [-1, num_kv_heads * head_dim]),
        ("shape_q_flat_neg", [-1, num_heads * head_dim]),
        ("axis_0", [0]),
        ("axis_1", [1]),
    ]
    if ssm_rep > 1:
        const_defs.append(("shape_v_tiled_4d", [0, ssm_rep, ssm_num_k_heads, ssm_head_dim]))
        if not hdmd["gdn_v_grouped"]:
            const_defs.append(("shape_v_grouped_4d", [0, ssm_num_k_heads, ssm_rep, ssm_head_dim]))
    for cname, vals in const_defs:
        cnode, cout = make_i64_const(f"/const/{cname}", vals)
        nodes.append(cnode)
        consts[cname] = cout

    cos_arr, sin_arr = build_rope_caches(context_length, rotary_dim, rope_theta)
    cos_name = add_init(blob.write_f32(cos_arr, "cos_cache"))
    sin_name = add_init(blob.write_f32(sin_arr, "sin_cache"))

    graph_inputs: list[onnx.ValueInfoProto] = []
    graph_outputs: list[onnx.ValueInfoProto] = []

    if cpu_embed:
        graph_inputs.append(helper.make_tensor_value_info("inputs_embeds", int(io_dtype), ["num_tokens", hidden]))
        cur_hidden = "inputs_embeds"
    else:
        graph_inputs.append(helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["num_tokens"]))
        emb_init, emb_k, _, emb_gt = reg_gguf_packed("model.embed_tokens.weight", "token_embd.weight")
        use_inv = "token_embd.weight" in hdmd["inverse_names"]
        gather_out = "/model/embed_tokens/GatherPacked/output_0" if use_inv else "inputs_embeds"
        nodes.append(
            helper.make_node(
                "GatherPacked",
                [emb_init, "input_ids"],
                [gather_out],
                name="/model/embed_tokens/GatherPacked",
                domain="com.microsoft",
                K=emb_k,
                packed_type=emb_gt,
                output_dtype=int(io_dtype),
            )
        )
        if use_inv:
            sign_name = get_sign_init(emb_k)
            fwht_inputs = [gather_out, "", sign_name] if sign_name else [gather_out]
            nodes.append(
                helper.make_node(
                    "FastWalshHadamard",
                    fwht_inputs,
                    ["inputs_embeds"],
                    name="/model/embed_tokens/FastWalshHadamard",
                    domain="com.microsoft",
                    block_size=hdmd_block_size,
                )
            )
        cur_hidden = "inputs_embeds"

    graph_inputs.extend(
        [
            helper.make_tensor_value_info("position_ids", TensorProto.INT64, [3, "num_tokens"]),
            helper.make_tensor_value_info("block_table", TensorProto.INT32, ["batch_size", "max_num_blocks"]),
            helper.make_tensor_value_info("cumulative_sequence_lengths", TensorProto.INT32, ["batch_size + 1"]),
            helper.make_tensor_value_info("past_sequence_lengths", TensorProto.INT32, ["batch_size"]),
            helper.make_tensor_value_info("attention_metadata", TensorProto.INT32, [3]),
            helper.make_tensor_value_info("logits_indices", TensorProto.INT32, ["num_logits"]),
        ]
    )
    if state_update_capacity > 0:
        graph_inputs.extend(
            [
                helper.make_tensor_value_info("state_update_capture_count", TensorProto.INT32, ["batch_size"]),
                helper.make_tensor_value_info("state_update_active", TensorProto.INT32, [1]),
            ]
        )

    graph_outputs.append(helper.make_tensor_value_info("logits", int(io_dtype), ["num_logits", vocab_size]))
    if include_hidden_states:
        graph_outputs.append(helper.make_tensor_value_info("hidden_states", int(io_dtype), ["num_tokens", hidden]))
    if dflash2_aux_layers:
        graph_outputs.append(
            helper.make_tensor_value_info(
                "aux_hidden_states", int(io_dtype), ["num_tokens", len(dflash2_aux_layers) * hidden]
            )
        )

    for lyr in full_attn_layers:
        graph_inputs.append(
            helper.make_tensor_value_info(
                f"past_key_values.{lyr}.key", int(io_dtype), ["num_blocks", "block_size", num_kv_heads, head_dim]
            )
        )
        graph_inputs.append(
            helper.make_tensor_value_info(
                f"past_key_values.{lyr}.value", int(io_dtype), ["num_blocks", "block_size", num_kv_heads, head_dim]
            )
        )
        graph_outputs.append(
            helper.make_tensor_value_info(
                f"present.{lyr}.key", int(io_dtype), ["num_blocks", "block_size", num_kv_heads, head_dim]
            )
        )
        graph_outputs.append(
            helper.make_tensor_value_info(
                f"present.{lyr}.value", int(io_dtype), ["num_blocks", "block_size", num_kv_heads, head_dim]
            )
        )

    for lyr in linear_layers:
        graph_inputs.append(
            helper.make_tensor_value_info(
                f"past.{lyr}.conv", int(io_dtype), ["batch_size", ssm_conv_dim, ssm_conv_kernel - 1]
            )
        )
        graph_inputs.append(
            helper.make_tensor_value_info(
                f"past.{lyr}.recurrent", TensorProto.FLOAT, ["batch_size", ssm_num_v_heads, ssm_head_dim, ssm_head_dim]
            )
        )
        graph_outputs.append(
            helper.make_tensor_value_info(
                f"present.{lyr}.conv", int(io_dtype), ["batch_size", ssm_conv_dim, ssm_conv_kernel - 1]
            )
        )
        graph_outputs.append(
            helper.make_tensor_value_info(
                f"present.{lyr}.recurrent",
                TensorProto.FLOAT,
                ["batch_size", ssm_num_v_heads, ssm_head_dim, ssm_head_dim],
            )
        )
        if state_update_capacity > 0:
            graph_outputs.append(
                helper.make_tensor_value_info(
                    f"state_update.{lyr}.conv_value",
                    int(io_dtype),
                    ["batch_size", state_update_capacity, ssm_conv_dim],
                )
            )
            capsule_width = state_update_capacity * (
                ssm_num_v_heads + ssm_num_k_heads * ssm_head_dim + ssm_num_v_heads * ssm_head_dim
            )
            graph_outputs.append(
                helper.make_tensor_value_info(
                    f"state_update.{lyr}.recurrent_capsule",
                    TensorProto.FLOAT,
                    ["batch_size", capsule_width],
                )
            )

    pos_unsqueezed = "/model/position_ids/Unsqueeze/output_0"
    nodes.append(
        helper.make_node(
            "Unsqueeze", ["position_ids", consts["axis_1"]], [pos_unsqueezed], name="/model/position_ids/Unsqueeze"
        )
    )

    prev_residual: str | None = None
    prev_mlp_out: str | None = None

    for lyr in range(num_layers):
        lp = f"/model/layers.{lyr}"
        attn_norm_w = add_init(
            blob.write_typed(
                gr.read_numpy(f"blk.{lyr}.attn_norm.weight"), io_dtype, f"model.layers.{lyr}.input_layernorm.weight"
            )
        )
        norm_out = f"{lp}/input_layernorm/output_0"
        if lyr == 0:
            nodes.append(
                helper.make_node(
                    "SimplifiedLayerNormalization",
                    [cur_hidden, attn_norm_w],
                    [norm_out],
                    name=f"{lp}/input_layernorm/LayerNorm",
                    epsilon=rms_eps,
                    axis=-1,
                    stash_type=1,
                )
            )
            layer_residual = cur_hidden
        else:
            layer_residual = f"{lp}/input_layernorm/output_3"
            nodes.append(
                helper.make_node(
                    "SkipSimplifiedLayerNormalization",
                    [prev_residual, prev_mlp_out, attn_norm_w],
                    [norm_out, "", "", layer_residual],
                    name=f"{lp}/input_layernorm/SkipLayerNorm",
                    domain="com.microsoft",
                    epsilon=rms_eps,
                )
            )

        if is_linear[lyr]:
            qkv_out = f"{lp}/linear_attn/qkv_proj/output_0"
            z_raw = f"{lp}/linear_attn/z_proj/raw_output_0" if ssm_rep > 1 else f"{lp}/linear_attn/z_proj/output_0"
            a_out = f"{lp}/linear_attn/a_proj/output_0"
            b_out = f"{lp}/linear_attn/b_proj/output_0"

            add_gguf_matmul(
                f"{lp}/linear_attn/qkv_proj/MatMulPacked",
                norm_out,
                qkv_out,
                f"blk.{lyr}.attn_qkv.weight",
                rot_scope=f"{lp}/linear_attn/input_rot",
            )
            add_gguf_matmul(
                f"{lp}/linear_attn/z_proj/MatMulPacked",
                norm_out,
                z_raw,
                f"blk.{lyr}.attn_gate.weight",
                rot_scope=f"{lp}/linear_attn/input_rot",
            )

            # Unpermute ssm_alpha and ssm_beta rows [3, 16] -> HF grouped [16, 3], stored as F16 (packed_type=1)
            # to dispatch to CUDA MatMulPackedFewRowGemvKernel with float32 output.
            alpha_hf = gr.read_numpy(f"blk.{lyr}.ssm_alpha.weight")[ivp1]
            beta_hf = gr.read_numpy(f"blk.{lyr}.ssm_beta.weight")[ivp1]
            alpha_init = add_init(
                blob.write_f16_packed_u8(alpha_hf, f"model.layers.{lyr}.linear_attn.a_proj.weight_f16")
            )
            beta_init = add_init(blob.write_f16_packed_u8(beta_hf, f"model.layers.{lyr}.linear_attn.b_proj.weight_f16"))
            a_in = maybe_rotate_input(norm_out, f"blk.{lyr}.ssm_alpha.weight", hidden, f"{lp}/linear_attn/input_rot")
            b_in = maybe_rotate_input(norm_out, f"blk.{lyr}.ssm_beta.weight", hidden, f"{lp}/linear_attn/input_rot")
            nodes.append(
                helper.make_node(
                    "MatMulPacked",
                    [a_in, alpha_init],
                    [a_out],
                    name=f"{lp}/linear_attn/a_proj/MatMulPacked",
                    domain="com.microsoft",
                    K=hidden,
                    N=ssm_num_v_heads,
                    packed_type=1,
                    output_dtype=int(TensorProto.FLOAT),
                )
            )
            nodes.append(
                helper.make_node(
                    "MatMulPacked",
                    [b_in, beta_init],
                    [b_out],
                    name=f"{lp}/linear_attn/b_proj/MatMulPacked",
                    domain="com.microsoft",
                    K=hidden,
                    N=ssm_num_v_heads,
                    packed_type=1,
                    output_dtype=int(TensorProto.FLOAT),
                )
            )

            # Keep ssm_conv1d.weight in GGUF channel order so depthwise causal conv runs directly on zero-copy qkv_out.
            conv_w_gguf = gr.read_numpy(f"blk.{lyr}.ssm_conv1d.weight")
            conv_w_init = add_init(
                blob.write_typed(
                    conv_w_gguf.reshape(ssm_conv_dim, 1, ssm_conv_kernel),
                    io_dtype,
                    f"model.layers.{lyr}.linear_attn.conv1d.weight",
                )
            )
            conv_b_init = add_init(
                blob.write_typed(
                    np.zeros((ssm_conv_dim,), dtype=np.float32),
                    io_dtype,
                    f"model.layers.{lyr}.linear_attn.conv1d.bias",
                )
            )

            conv_out = f"{lp}/linear_attn/VarlenCausalConvWithState/output_0"
            conv_inputs = [qkv_out, conv_w_init, "cumulative_sequence_lengths", conv_b_init, f"past.{lyr}.conv"]
            conv_outputs = [conv_out, f"present.{lyr}.conv"]
            if state_update_capacity > 0:
                conv_inputs.append("state_update_capture_count")
                conv_outputs.append(f"state_update.{lyr}.conv_value")
            nodes.append(
                helper.make_node(
                    "VarlenCausalConvWithState",
                    conv_inputs,
                    conv_outputs,
                    name=f"{lp}/linear_attn/VarlenCausalConvWithState",
                    domain="com.microsoft",
                    activation="silu",
                    state_update_capacity=state_update_capacity,
                )
            )

            q_flat = f"{lp}/linear_attn/split_qkv/q"
            k_flat = f"{lp}/linear_attn/split_qkv/k"
            v_flat = f"{lp}/linear_attn/split_qkv/v"
            nodes.append(
                helper.make_node(
                    "Split",
                    [conv_out, consts["split_qkv"]],
                    [q_flat, k_flat, v_flat],
                    name=f"{lp}/linear_attn/split_qkv",
                    axis=-1,
                )
            )
            q_heads = f"{lp}/linear_attn/q_heads"
            k_heads = f"{lp}/linear_attn/k_heads"
            v_heads = f"{lp}/linear_attn/v_heads"
            nodes.append(
                helper.make_node(
                    "Reshape", [q_flat, consts["shape_qk_heads"]], [q_heads], name=f"{lp}/linear_attn/q_heads/Reshape"
                )
            )
            nodes.append(
                helper.make_node(
                    "Reshape", [k_flat, consts["shape_qk_heads"]], [k_heads], name=f"{lp}/linear_attn/k_heads/Reshape"
                )
            )
            if ssm_rep > 1:
                v_4d = f"{lp}/linear_attn/v_heads/tiled_4d"
                v_4d_t = f"{lp}/linear_attn/v_heads/grouped_4d"
                nodes.append(
                    helper.make_node(
                        "Reshape",
                        [v_flat, consts["shape_v_tiled_4d"]],
                        [v_4d],
                        name=f"{lp}/linear_attn/v_heads/ReshapeTiled",
                    )
                )
                nodes.append(
                    helper.make_node(
                        "Transpose", [v_4d], [v_4d_t], name=f"{lp}/linear_attn/v_heads/Transpose", perm=[0, 2, 1, 3]
                    )
                )
                nodes.append(
                    helper.make_node(
                        "Reshape",
                        [v_4d_t, consts["shape_v_heads"]],
                        [v_heads],
                        name=f"{lp}/linear_attn/v_heads/Reshape",
                    )
                )

                z_4d = f"{lp}/linear_attn/z_proj/tiled_4d"
                z_4d_t = f"{lp}/linear_attn/z_proj/grouped_4d"
                z_out = f"{lp}/linear_attn/z_proj/output_0"
                nodes.append(
                    helper.make_node(
                        "Reshape",
                        [z_raw, consts["shape_v_tiled_4d"]],
                        [z_4d],
                        name=f"{lp}/linear_attn/z_proj/ReshapeTiled",
                    )
                )
                nodes.append(
                    helper.make_node(
                        "Transpose", [z_4d], [z_4d_t], name=f"{lp}/linear_attn/z_proj/Transpose", perm=[0, 2, 1, 3]
                    )
                )
                nodes.append(
                    helper.make_node(
                        "Reshape",
                        [z_4d_t, consts["shape_gdn_out"]],
                        [z_out],
                        name=f"{lp}/linear_attn/z_proj/ReshapeGrouped",
                    )
                )
            else:
                nodes.append(
                    helper.make_node(
                        "Reshape",
                        [v_flat, consts["shape_v_heads"]],
                        [v_heads],
                        name=f"{lp}/linear_attn/v_heads/Reshape",
                    )
                )
                z_out = z_raw

            ssm_a_hf = gr.read_numpy(f"blk.{lyr}.ssm_a")[ivp1]
            a_log_hf = np.log(-ssm_a_hf.astype(np.float64)).astype(np.float32)
            dt_bias_hf = gr.read_numpy(f"blk.{lyr}.ssm_dt.bias")[ivp1].astype(np.float32)
            a_log_init = add_init(blob.write_f32(a_log_hf, f"model.layers.{lyr}.linear_attn.A_log"))
            dt_bias_init = add_init(blob.write_f32(dt_bias_hf, f"model.layers.{lyr}.linear_attn.dt_bias"))

            gdn_out = f"{lp}/linear_attn/GatedDeltaNet/output_0"
            gdn_inputs = [
                q_heads,
                k_heads,
                v_heads,
                "cumulative_sequence_lengths",
                a_out,
                b_out,
                f"past.{lyr}.recurrent",
                a_log_init,
                dt_bias_init,
            ]
            gdn_outputs = [gdn_out, f"present.{lyr}.recurrent"]
            if state_update_capacity > 0:
                gdn_inputs.extend(["state_update_capture_count", "state_update_active"])
                gdn_outputs.append(f"state_update.{lyr}.recurrent_capsule")
            nodes.append(
                helper.make_node(
                    "GatedDeltaNet",
                    gdn_inputs,
                    gdn_outputs,
                    name=f"{lp}/linear_attn/GatedDeltaNet",
                    domain="com.microsoft",
                    update_rule="gated_delta",
                    scale=0.0,
                    gate_activation="qwen",
                    beta_activation="sigmoid",
                    qk_l2_norm=1,
                    chunk_size=64,
                    state_update_capacity=state_update_capacity,
                )
            )
            gdn_flat = f"{lp}/linear_attn/gdn_out/Reshape/output_0"
            nodes.append(
                helper.make_node(
                    "Reshape", [gdn_out, consts["shape_gdn_out"]], [gdn_flat], name=f"{lp}/linear_attn/gdn_out/Reshape"
                )
            )

            ssm_norm_init = add_init(
                blob.write_typed(
                    gr.read_numpy(f"blk.{lyr}.ssm_norm.weight"), io_dtype, f"model.layers.{lyr}.linear_attn.norm.weight"
                )
            )
            gated_norm_out = f"{lp}/linear_attn/GatedRMSNorm/output_0"
            nodes.append(
                helper.make_node(
                    "GatedRMSNorm",
                    [gdn_flat, ssm_norm_init, z_out],
                    [gated_norm_out],
                    name=f"{lp}/linear_attn/GatedRMSNorm",
                    domain="com.microsoft",
                    epsilon=rms_eps,
                )
            )

            out_proj_in = gated_norm_out
            if ssm_rep > 1 and not hdmd["gdn_v_grouped"]:
                # Non-gdn_v_grouped checkpoints store ssm_out in GGUF tiled V-head order.
                gn_4d = f"{lp}/linear_attn/out_proj/grouped_4d"
                gn_4d_t = f"{lp}/linear_attn/out_proj/tiled_4d"
                out_proj_in = f"{lp}/linear_attn/out_proj/tiled_flat"
                nodes.append(
                    helper.make_node(
                        "Reshape",
                        [gated_norm_out, consts["shape_v_grouped_4d"]],
                        [gn_4d],
                        name=f"{lp}/linear_attn/out_proj/ReshapeGrouped",
                    )
                )
                nodes.append(
                    helper.make_node(
                        "Transpose", [gn_4d], [gn_4d_t], name=f"{lp}/linear_attn/out_proj/Transpose", perm=[0, 2, 1, 3]
                    )
                )
                nodes.append(
                    helper.make_node(
                        "Reshape",
                        [gn_4d_t, consts["shape_gdn_out"]],
                        [out_proj_in],
                        name=f"{lp}/linear_attn/out_proj/ReshapeTiled",
                    )
                )

            attn_out = f"{lp}/linear_attn/out_proj/output_0"
            add_gguf_matmul(
                f"{lp}/linear_attn/out_proj/MatMulPacked",
                out_proj_in,
                attn_out,
                f"blk.{lyr}.ssm_out.weight",
                rot_scope=f"{lp}/linear_attn/out_proj",
            )
        else:
            q_proj_out = f"{lp}/attn/q_proj/output_0"
            k_proj_out = f"{lp}/attn/k_proj/output_0"
            v_proj_out = f"{lp}/attn/v_proj/output_0"
            add_gguf_matmul(
                f"{lp}/attn/q_proj/MatMulPacked",
                norm_out,
                q_proj_out,
                f"blk.{lyr}.attn_q.weight",
                rot_scope=f"{lp}/attn/input_rot",
            )
            add_gguf_matmul(
                f"{lp}/attn/k_proj/MatMulPacked",
                norm_out,
                k_proj_out,
                f"blk.{lyr}.attn_k.weight",
                rot_scope=f"{lp}/attn/input_rot",
            )
            add_gguf_matmul(
                f"{lp}/attn/v_proj/MatMulPacked",
                norm_out,
                v_proj_out,
                f"blk.{lyr}.attn_v.weight",
                rot_scope=f"{lp}/attn/input_rot",
            )

            q_gate_3d = f"{lp}/attn/q_gate/Reshape/output_0"
            nodes.append(
                helper.make_node(
                    "Reshape", [q_proj_out, consts["shape_q_gate"]], [q_gate_3d], name=f"{lp}/attn/q_gate/Reshape"
                )
            )
            q_split = f"{lp}/attn/q_gate/Split/q"
            gate_split = f"{lp}/attn/q_gate/Split/gate"
            nodes.append(
                helper.make_node(
                    "Split",
                    [q_gate_3d, consts["split_q_gate"]],
                    [q_split, gate_split],
                    name=f"{lp}/attn/q_gate/Split",
                    axis=-1,
                )
            )
            q_2d = f"{lp}/attn/q_proj/Reshape/output_0"
            gate_2d = f"{lp}/attn/gate/Reshape/output_0"
            nodes.append(
                helper.make_node("Reshape", [q_split, consts["shape_q_flat"]], [q_2d], name=f"{lp}/attn/q_proj/Reshape")
            )
            nodes.append(
                helper.make_node(
                    "Reshape", [gate_split, consts["shape_q_flat"]], [gate_2d], name=f"{lp}/attn/gate/Reshape"
                )
            )

            q_norm_w = add_init(
                blob.write_typed(
                    gr.read_numpy(f"blk.{lyr}.attn_q_norm.weight"), io_dtype, f"model.layers.{lyr}.attn.q_norm.weight"
                )
            )
            k_norm_w = add_init(
                blob.write_typed(
                    gr.read_numpy(f"blk.{lyr}.attn_k_norm.weight"), io_dtype, f"model.layers.{lyr}.attn.k_norm.weight"
                )
            )

            q_norm_in = f"{lp}/attn/q_norm/in"
            q_norm_out = f"{lp}/attn/q_norm/out"
            q_norm_flat = f"{lp}/attn/q_norm/flat"
            nodes.append(
                helper.make_node(
                    "Reshape", [q_2d, consts["shape_head_256"]], [q_norm_in], name=f"{lp}/attn/q_norm/Reshape_1"
                )
            )
            nodes.append(
                helper.make_node(
                    "SimplifiedLayerNormalization",
                    [q_norm_in, q_norm_w],
                    [q_norm_out],
                    name=f"{lp}/attn/q_norm/LayerNorm",
                    epsilon=rms_eps,
                    axis=-1,
                    stash_type=1,
                )
            )
            nodes.append(
                helper.make_node(
                    "Reshape",
                    [q_norm_out, consts["shape_q_flat_neg"]],
                    [q_norm_flat],
                    name=f"{lp}/attn/q_norm/Reshape_2",
                )
            )

            k_norm_in = f"{lp}/attn/k_norm/in"
            k_norm_out = f"{lp}/attn/k_norm/out"
            k_norm_flat = f"{lp}/attn/k_norm/flat"
            nodes.append(
                helper.make_node(
                    "Reshape", [k_proj_out, consts["shape_head_256"]], [k_norm_in], name=f"{lp}/attn/k_norm/Reshape_1"
                )
            )
            nodes.append(
                helper.make_node(
                    "SimplifiedLayerNormalization",
                    [k_norm_in, k_norm_w],
                    [k_norm_out],
                    name=f"{lp}/attn/k_norm/LayerNorm",
                    epsilon=rms_eps,
                    axis=-1,
                    stash_type=1,
                )
            )
            nodes.append(
                helper.make_node(
                    "Reshape", [k_norm_out, consts["shape_k_flat"]], [k_norm_flat], name=f"{lp}/attn/k_norm/Reshape_2"
                )
            )

            q_f32 = f"{lp}/attn/q_rotary/f32"
            q_r3_in = f"{lp}/attn/q_rotary/r3_in"
            q_r3_out = f"{lp}/attn/q_rotary/r3_out"
            q_sq = f"{lp}/attn/q_rotary/sq"
            q_rot = f"{lp}/attn/q_rotary/output_0"
            nodes.append(
                helper.make_node(
                    "Cast", [q_norm_flat], [q_f32], name=f"{lp}/attn/q_rotary/Cast_in", to=int(TensorProto.FLOAT)
                )
            )
            nodes.append(
                helper.make_node(
                    "Unsqueeze", [q_f32, consts["axis_0"]], [q_r3_in], name=f"{lp}/attn/q_rotary/Unsqueeze"
                )
            )
            nodes.append(
                helper.make_node(
                    "MRotaryEmbedding",
                    [q_r3_in, pos_unsqueezed, cos_name, sin_name],
                    [q_r3_out],
                    name=f"{lp}/attn/q_rotary/MRotaryEmbedding",
                    domain="com.microsoft",
                    interleaved=0,
                    rotary_embedding_dim=rotary_dim,
                    num_heads=num_heads,
                    mrope_section=rope_sections,
                    mrope_layout=1,
                    is_packed_batching=1,
                )
            )
            nodes.append(
                helper.make_node("Squeeze", [q_r3_out, consts["axis_0"]], [q_sq], name=f"{lp}/attn/q_rotary/Squeeze")
            )
            nodes.append(
                helper.make_node("Cast", [q_sq], [q_rot], name=f"{lp}/attn/q_rotary/Cast_out", to=int(io_dtype))
            )

            k_f32 = f"{lp}/attn/k_rotary/f32"
            k_r3_in = f"{lp}/attn/k_rotary/r3_in"
            k_r3_out = f"{lp}/attn/k_rotary/r3_out"
            k_sq = f"{lp}/attn/k_rotary/sq"
            k_rot = f"{lp}/attn/k_rotary/output_0"
            nodes.append(
                helper.make_node(
                    "Cast", [k_norm_flat], [k_f32], name=f"{lp}/attn/k_rotary/Cast_in", to=int(TensorProto.FLOAT)
                )
            )
            nodes.append(
                helper.make_node(
                    "Unsqueeze", [k_f32, consts["axis_0"]], [k_r3_in], name=f"{lp}/attn/k_rotary/Unsqueeze"
                )
            )
            nodes.append(
                helper.make_node(
                    "MRotaryEmbedding",
                    [k_r3_in, pos_unsqueezed, cos_name, sin_name],
                    [k_r3_out],
                    name=f"{lp}/attn/k_rotary/MRotaryEmbedding",
                    domain="com.microsoft",
                    interleaved=0,
                    rotary_embedding_dim=rotary_dim,
                    num_heads=num_kv_heads,
                    mrope_section=rope_sections,
                    mrope_layout=1,
                    is_packed_batching=1,
                )
            )
            nodes.append(
                helper.make_node("Squeeze", [k_r3_out, consts["axis_0"]], [k_sq], name=f"{lp}/attn/k_rotary/Squeeze")
            )
            nodes.append(
                helper.make_node("Cast", [k_sq], [k_rot], name=f"{lp}/attn/k_rotary/Cast_out", to=int(io_dtype))
            )

            pa_out = f"{lp}/attn/PagedAttention/output_0"
            nodes.append(
                helper.make_node(
                    "PagedAttention",
                    [
                        q_rot,
                        k_rot,
                        v_proj_out,
                        f"past_key_values.{lyr}.key",
                        f"past_key_values.{lyr}.value",
                        "cumulative_sequence_lengths",
                        "past_sequence_lengths",
                        "block_table",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "attention_metadata",
                    ],
                    [pa_out, f"present.{lyr}.key", f"present.{lyr}.value"],
                    name=f"{lp}/attn/PagedAttention",
                    domain="com.microsoft",
                    num_heads=num_heads,
                    kv_num_heads=num_kv_heads,
                    scale=float(1.0 / math.sqrt(head_dim)),
                    local_window_size=-1,
                    softcap=0.0,
                    do_rotary=0,
                    rotary_interleaved=0,
                )
            )

            gate_sig = f"{lp}/attn/gate/Sigmoid/output_0"
            attn_gated = f"{lp}/attn/gate/Mul/output_0"
            nodes.append(helper.make_node("Sigmoid", [gate_2d], [gate_sig], name=f"{lp}/attn/gate/Sigmoid"))
            nodes.append(helper.make_node("Mul", [pa_out, gate_sig], [attn_gated], name=f"{lp}/attn/gate/Mul"))

            attn_out = f"{lp}/attn/o_proj/output_0"
            add_gguf_matmul(
                f"{lp}/attn/o_proj/MatMulPacked",
                attn_gated,
                attn_out,
                f"blk.{lyr}.attn_output.weight",
                rot_scope=f"{lp}/attn/o_proj",
            )

        res_for_mlp = layer_residual
        attn_for_mlp = attn_out
        if lyr == num_layers - 1 and not include_hidden_states:
            res_for_mlp = "/model/selected_rows/root_input/output_0"
            attn_for_mlp = "/model/selected_rows/skip_input/output_0"
            nodes.append(
                helper.make_node(
                    "Gather",
                    [layer_residual, "logits_indices"],
                    [res_for_mlp],
                    name="/model/selected_rows/root_input/Gather",
                    axis=0,
                )
            )
            nodes.append(
                helper.make_node(
                    "Gather",
                    [attn_out, "logits_indices"],
                    [attn_for_mlp],
                    name="/model/selected_rows/skip_input/Gather",
                    axis=0,
                )
            )

        post_norm_w = add_init(
            blob.write_typed(
                gr.read_numpy(f"blk.{lyr}.post_attention_norm.weight"),
                io_dtype,
                f"model.layers.{lyr}.post_attention_layernorm.weight",
            )
        )
        post_norm_out = f"{lp}/post_attention_layernorm/output_0"
        post_residual = f"{lp}/post_attention_layernorm/output_3"
        nodes.append(
            helper.make_node(
                "SkipSimplifiedLayerNormalization",
                [res_for_mlp, attn_for_mlp, post_norm_w],
                [post_norm_out, "", "", post_residual],
                name=f"{lp}/post_attention_layernorm/SkipLayerNorm",
                domain="com.microsoft",
                epsilon=rms_eps,
            )
        )

        gate_silu = f"{lp}/mlp/gate_proj/silu_output_0"
        up_out = f"{lp}/mlp/up_proj/output_0"
        mlp_mid = f"{lp}/mlp/Mul/output_0"
        mlp_out = f"{lp}/mlp/down_proj/output_0"

        add_gguf_matmul(
            f"{lp}/mlp/gate_proj/MatMulPacked",
            post_norm_out,
            gate_silu,
            f"blk.{lyr}.ffn_gate.weight",
            rot_scope=f"{lp}/mlp/input_rot",
            activation_type="silu",
        )
        add_gguf_matmul(
            f"{lp}/mlp/up_proj/MatMulPacked",
            post_norm_out,
            up_out,
            f"blk.{lyr}.ffn_up.weight",
            rot_scope=f"{lp}/mlp/input_rot",
        )
        nodes.append(helper.make_node("Mul", [gate_silu, up_out], [mlp_mid], name=f"{lp}/mlp/Mul"))
        add_gguf_matmul(
            f"{lp}/mlp/down_proj/MatMulPacked",
            mlp_mid,
            mlp_out,
            f"blk.{lyr}.ffn_down.weight",
            rot_scope=f"{lp}/mlp/down_proj",
        )

        prev_residual = post_residual
        prev_mlp_out = mlp_out

    final_norm_w = add_init(blob.write_typed(gr.read_numpy("output_norm.weight"), io_dtype, "model.norm.weight"))
    final_norm_out = "hidden_states" if include_hidden_states else "/model/norm/output_0"
    nodes.append(
        helper.make_node(
            "SkipSimplifiedLayerNormalization",
            [prev_residual, prev_mlp_out, final_norm_w],
            [final_norm_out],
            name="/model/norm/SkipLayerNorm",
            domain="com.microsoft",
            epsilon=rms_eps,
        )
    )

    lm_in = final_norm_out
    if include_hidden_states:
        lm_in = "/model/selected_hidden_states/Gather/output_0"
        nodes.append(
            helper.make_node(
                "Gather",
                [final_norm_out, "logits_indices"],
                [lm_in],
                name="/model/selected_hidden_states/Gather",
                axis=0,
            )
        )

    lm_onnx_name = "model.embed_tokens.weight" if hdmd["tied_output"] else "output.weight"
    w_lm, lm_k, lm_n, lm_gt = reg_gguf_packed(lm_onnx_name, output_gguf_name)
    lm_mm_in = maybe_rotate_input(lm_in, "output.weight", lm_k, "/lm_head")
    nodes.append(
        helper.make_node(
            "MatMulPacked",
            [lm_mm_in, w_lm],
            ["logits"],
            name="/lm_head/MatMulPacked",
            domain="com.microsoft",
            K=lm_k,
            N=lm_n,
            packed_type=lm_gt,
        )
    )

    if dflash2_aux_layers:
        aux_taps = [f"/model/layers.{al}/input_layernorm/output_3" for al in dflash2_aux_layers]
        nodes.append(
            helper.make_node("Concat", aux_taps, ["aux_hidden_states"], name="/model/aux_hidden_states/Concat", axis=-1)
        )

    if owns_blob:
        blob.close()

    if fuse_hadamard:
        nodes = fuse_input_hadamard(nodes, {o.name for o in graph_outputs})
    graph = helper.make_graph(
        nodes,
        "qwen38_27b_bonsai_ptq1",
        graph_inputs,
        graph_outputs,
        list(inits.values()),
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
    )
    onnx.save(model, str(out_dir / "model.onnx"))

    if cpu_embed:
        build_cpu_embedding_onnx(gr, hdmd, gguf_filename, hidden, vocab_size, io_dtype, out_dir)

    return {
        "num_layers": num_layers,
        "nextn_layers": nextn_layers,
        "context_length": context_length,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_size": head_dim,
        "vocab_size": vocab_size,
        "full_attn_layers": full_attn_layers,
        "linear_layers": linear_layers,
        "ssm_num_k_heads": ssm_num_k_heads,
        "small_weights_bytes": blob.pos,
        "gguf_bytes": gr.path.stat().st_size,
        "inits": inits,
        "io_dtype": int(io_dtype),
        "state_update_capacity": state_update_capacity,
    }


def build_mtp_onnx(
    gr: BonsaiGgufReader,
    hdmd: dict[str, Any],
    gguf_filename: str,
    out_dir: Path,
    target_inits: dict[str, TensorProto],
    blob: ExternalBlobWriter,
    *,
    io_dtype: int,
    fuse_hadamard: bool = True,
) -> dict[str, Any]:
    """Build 1-layer paged-attention self-speculative `mtp.onnx` from GGUF NextN block `blk.{n_trunk}.*`."""
    meta = gr.metadata
    total_blocks = int(meta["qwen35.block_count"])
    nextn_layers = int(meta.get("qwen35.nextn_predict_layers", 0))
    if nextn_layers != 1:
        raise ValueError(f"MTP export requires qwen35.nextn_predict_layers == 1, got {nextn_layers}")
    mtp_bid = total_blocks - 1

    context_length = int(meta["qwen35.context_length"])
    hidden = int(meta["qwen35.embedding_length"])
    num_heads = int(meta["qwen35.attention.head_count"])
    num_kv_heads = int(meta["qwen35.attention.head_count_kv"])
    head_dim = int(meta["qwen35.attention.key_length"])
    rotary_dim = int(meta["qwen35.rope.dimension_count"])
    rope_theta = float(meta["qwen35.rope.freq_base"])
    rope_sections = [int(x) for x in meta["qwen35.rope.dimension_sections"][:3]]
    rms_eps = float(meta["qwen35.attention.layer_norm_rms_epsilon"])
    hdmd_block_size = int(hdmd["block_size"])

    output_gguf_name = "token_embd.weight" if hdmd["tied_output"] else "output.weight"
    vocab_size = int(gr.tensors[output_gguf_name]["dims"][1])

    inits: dict[str, TensorProto] = {}
    shared_descriptors: list[dict[str, Any]] = []
    nodes: list[onnx.NodeProto] = []

    def add_init(tp: TensorProto) -> str:
        if tp.name not in inits:
            inits[tp.name] = tp
        return tp.name

    def share_target_init(name: str) -> str:
        if name not in inits:
            tp = TensorProto()
            tp.CopyFrom(target_inits[name])
            inits[name] = tp
            shared_descriptors.append(_shared_init_descriptor(tp))
        return name

    def get_sign_init(width: int) -> str:
        if hdmd["sign_mode"] != "explicit":
            return ""
        name = f"prism.hadamard.signs.{width}"
        if name in target_inits:
            return share_target_init(name)
        if name not in inits:
            add_init(blob.write_f32(hdmd["signs_by_width"][width], name))
        return name

    def reg_gguf_packed(onnx_name: str, gguf_name: str) -> tuple[str, int, int, int]:
        ti = gr.tensors[gguf_name]
        k_dim, n_dim = int(ti["dims"][0]), int(ti["dims"][1])
        gt = int(ti["ggml_type"])
        bel, bbytes = GGML_BLOCK_SPECS[gt]
        rb = (k_dim // bel) * bbytes
        init_name = add_init(
            make_ext_init(onnx_name, gguf_filename, ti["data_offset"], ti["n_bytes"], TensorProto.UINT8, [n_dim, rb])
        )
        return init_name, k_dim, n_dim, gt

    rotated_cache: dict[tuple[str, int], str] = {}

    def maybe_rotate_input(x_in: str, gguf_weight_name: str, width: int, scope: str) -> str:
        if gguf_weight_name not in hdmd["weight_names"]:
            return x_in
        key = (x_in, width)
        if key in rotated_cache:
            return rotated_cache[key]
        rot_out = f"{scope}/FastWalshHadamard/output_0"
        sign_name = get_sign_init(width)
        fwht_inputs = [x_in, sign_name] if sign_name else [x_in]
        nodes.append(
            helper.make_node(
                "FastWalshHadamard",
                fwht_inputs,
                [rot_out],
                name=f"{scope}/FastWalshHadamard",
                domain="com.microsoft",
                block_size=hdmd_block_size,
            )
        )
        rotated_cache[key] = rot_out
        return rot_out

    def add_mtp_matmul(
        node_name: str,
        x_in: str,
        y_out: str,
        gguf_weight_name: str,
        *,
        rot_scope: str | None = None,
        activation_type: str = "none",
    ) -> None:
        w_init, k_dim, n_dim, gt = reg_gguf_packed(gguf_weight_name, gguf_weight_name)
        x_mm = maybe_rotate_input(x_in, gguf_weight_name, k_dim, rot_scope or node_name)
        attrs: dict[str, Any] = {"K": k_dim, "N": n_dim, "packed_type": gt}
        if activation_type != "none":
            attrs["activation_type"] = activation_type
        nodes.append(
            helper.make_node("MatMulPacked", [x_mm, w_init], [y_out], name=node_name, domain="com.microsoft", **attrs)
        )

    consts: dict[str, str] = {}
    for cname, vals in (
        ("shape_q_gate", [0, num_heads, 2 * head_dim]),
        ("split_q_gate", [head_dim, head_dim]),
        ("shape_q_flat", [0, num_heads * head_dim]),
        ("shape_head_256", [0, -1, head_dim]),
        ("shape_k_flat", [-1, num_kv_heads * head_dim]),
        ("shape_q_flat_neg", [-1, num_heads * head_dim]),
        ("axis_0", [0]),
        ("axis_1", [1]),
    ):
        cnode, cout = make_i64_const(f"/mtp/const/{cname}", vals)
        nodes.append(cnode)
        consts[cname] = cout

    if "cos_cache" in target_inits and "sin_cache" in target_inits:
        cos_name = share_target_init("cos_cache")
        sin_name = share_target_init("sin_cache")
    else:
        cos_arr, sin_arr = build_rope_caches(context_length, rotary_dim, rope_theta)
        cos_name = add_init(blob.write_f32(cos_arr, "mtp.cos_cache"))
        sin_name = add_init(blob.write_f32(sin_arr, "mtp.sin_cache"))

    # 1. Token embedding lookup (shared with target when GPU inline embedding, else registered directly).
    if "model.embed_tokens.weight" in target_inits:
        emb_init = share_target_init("model.embed_tokens.weight")
        emb_gt = int(gr.tensors["token_embd.weight"]["ggml_type"])
    else:
        emb_init, _, _, emb_gt = reg_gguf_packed("model.embed_tokens.weight", "token_embd.weight")

    use_inv = "token_embd.weight" in hdmd["inverse_names"]
    gather_out = "/model/mtp/embed_tokens/GatherPacked/output_0" if use_inv else "/model/mtp/embed_tokens/output_0"
    nodes.append(
        helper.make_node(
            "GatherPacked",
            [emb_init, "input_ids"],
            [gather_out],
            name="/model/mtp/embed_tokens/GatherPacked",
            domain="com.microsoft",
            K=hidden,
            packed_type=emb_gt,
            output_dtype=int(io_dtype),
        )
    )
    if use_inv:
        sign_name = get_sign_init(hidden)
        fwht_inputs = [gather_out, "", sign_name] if sign_name else [gather_out]
        tok_embd = "/model/mtp/embed_tokens/output_0"
        nodes.append(
            helper.make_node(
                "FastWalshHadamard",
                fwht_inputs,
                [tok_embd],
                name="/model/mtp/embed_tokens/FastWalshHadamard",
                domain="com.microsoft",
                block_size=hdmd_block_size,
            )
        )
    else:
        tok_embd = gather_out

    # 2. Pre-FC RMSNorms on embedding and hidden_states -> Concat([e_norm, h_norm]) -> eh_proj.
    enorm_w = add_init(
        blob.write_typed(
            gr.read_numpy(f"blk.{mtp_bid}.nextn.enorm.weight"), io_dtype, "mtp.pre_fc_norm_embedding.weight"
        )
    )
    hnorm_w = add_init(
        blob.write_typed(gr.read_numpy(f"blk.{mtp_bid}.nextn.hnorm.weight"), io_dtype, "mtp.pre_fc_norm_hidden.weight")
    )
    e_norm = "/model/mtp/pre_fc_norm_embedding/output_0"
    h_norm = "/model/mtp/pre_fc_norm_hidden/output_0"
    nodes.append(
        helper.make_node(
            "SimplifiedLayerNormalization",
            [tok_embd, enorm_w],
            [e_norm],
            name="/model/mtp/pre_fc_norm_embedding/LayerNorm",
            epsilon=rms_eps,
            axis=-1,
            stash_type=1,
        )
    )
    nodes.append(
        helper.make_node(
            "SimplifiedLayerNormalization",
            ["hidden_states", hnorm_w],
            [h_norm],
            name="/model/mtp/pre_fc_norm_hidden/LayerNorm",
            epsilon=rms_eps,
            axis=-1,
            stash_type=1,
        )
    )
    eh_cat = "/model/mtp/fc/Concat/output_0"
    projected = "/model/mtp/fc/MatMulPacked/output_0"
    nodes.append(helper.make_node("Concat", [e_norm, h_norm], [eh_cat], name="/model/mtp/fc/Concat", axis=-1))
    add_mtp_matmul("/model/mtp/fc/MatMulPacked", eh_cat, projected, f"blk.{mtp_bid}.nextn.eh_proj.weight")

    # 3. Single full-attention Qwen3.5 block (`layer 0` of mtp.onnx).
    lp = "/model/layers.0"
    pos_unsqueezed = "/mtp/position_ids/Unsqueeze/output_0"
    nodes.append(
        helper.make_node(
            "Unsqueeze", ["position_ids", consts["axis_1"]], [pos_unsqueezed], name="/mtp/position_ids/Unsqueeze"
        )
    )
    attn_norm_w = add_init(
        blob.write_typed(
            gr.read_numpy(f"blk.{mtp_bid}.attn_norm.weight"), io_dtype, "mtp.layers.0.input_layernorm.weight"
        )
    )
    norm_out = f"{lp}/input_layernorm/output_0"
    nodes.append(
        helper.make_node(
            "SimplifiedLayerNormalization",
            [projected, attn_norm_w],
            [norm_out],
            name=f"{lp}/input_layernorm/LayerNorm",
            epsilon=rms_eps,
            axis=-1,
            stash_type=1,
        )
    )

    q_proj_out = f"{lp}/attn/q_proj/output_0"
    k_proj_out = f"{lp}/attn/k_proj/output_0"
    v_proj_out = f"{lp}/attn/v_proj/output_0"
    add_mtp_matmul(
        f"{lp}/attn/q_proj/MatMulPacked",
        norm_out,
        q_proj_out,
        f"blk.{mtp_bid}.attn_q.weight",
        rot_scope=f"{lp}/attn/input_rot",
    )
    add_mtp_matmul(
        f"{lp}/attn/k_proj/MatMulPacked",
        norm_out,
        k_proj_out,
        f"blk.{mtp_bid}.attn_k.weight",
        rot_scope=f"{lp}/attn/input_rot",
    )
    add_mtp_matmul(
        f"{lp}/attn/v_proj/MatMulPacked",
        norm_out,
        v_proj_out,
        f"blk.{mtp_bid}.attn_v.weight",
        rot_scope=f"{lp}/attn/input_rot",
    )

    q_gate_3d = f"{lp}/attn/q_gate/Reshape/output_0"
    q_split = f"{lp}/attn/q_gate/Split/q"
    gate_split = f"{lp}/attn/q_gate/Split/gate"
    q_2d = f"{lp}/attn/q_proj/Reshape/output_0"
    gate_2d = f"{lp}/attn/gate/Reshape/output_0"
    nodes.append(
        helper.make_node("Reshape", [q_proj_out, consts["shape_q_gate"]], [q_gate_3d], name=f"{lp}/attn/q_gate/Reshape")
    )
    nodes.append(
        helper.make_node(
            "Split", [q_gate_3d, consts["split_q_gate"]], [q_split, gate_split], name=f"{lp}/attn/q_gate/Split", axis=-1
        )
    )
    nodes.append(
        helper.make_node("Reshape", [q_split, consts["shape_q_flat"]], [q_2d], name=f"{lp}/attn/q_proj/Reshape")
    )
    nodes.append(
        helper.make_node("Reshape", [gate_split, consts["shape_q_flat"]], [gate_2d], name=f"{lp}/attn/gate/Reshape")
    )

    q_norm_w = add_init(
        blob.write_typed(
            gr.read_numpy(f"blk.{mtp_bid}.attn_q_norm.weight"), io_dtype, "mtp.layers.0.attn.q_norm.weight"
        )
    )
    k_norm_w = add_init(
        blob.write_typed(
            gr.read_numpy(f"blk.{mtp_bid}.attn_k_norm.weight"), io_dtype, "mtp.layers.0.attn.k_norm.weight"
        )
    )

    q_norm_in, q_norm_out, q_norm_flat = f"{lp}/attn/q_norm/in", f"{lp}/attn/q_norm/out", f"{lp}/attn/q_norm/flat"
    nodes.append(
        helper.make_node("Reshape", [q_2d, consts["shape_head_256"]], [q_norm_in], name=f"{lp}/attn/q_norm/Reshape_1")
    )
    nodes.append(
        helper.make_node(
            "SimplifiedLayerNormalization",
            [q_norm_in, q_norm_w],
            [q_norm_out],
            name=f"{lp}/attn/q_norm/LayerNorm",
            epsilon=rms_eps,
            axis=-1,
            stash_type=1,
        )
    )
    nodes.append(
        helper.make_node(
            "Reshape", [q_norm_out, consts["shape_q_flat_neg"]], [q_norm_flat], name=f"{lp}/attn/q_norm/Reshape_2"
        )
    )

    k_norm_in, k_norm_out, k_norm_flat = f"{lp}/attn/k_norm/in", f"{lp}/attn/k_norm/out", f"{lp}/attn/k_norm/flat"
    nodes.append(
        helper.make_node(
            "Reshape", [k_proj_out, consts["shape_head_256"]], [k_norm_in], name=f"{lp}/attn/k_norm/Reshape_1"
        )
    )
    nodes.append(
        helper.make_node(
            "SimplifiedLayerNormalization",
            [k_norm_in, k_norm_w],
            [k_norm_out],
            name=f"{lp}/attn/k_norm/LayerNorm",
            epsilon=rms_eps,
            axis=-1,
            stash_type=1,
        )
    )
    nodes.append(
        helper.make_node(
            "Reshape", [k_norm_out, consts["shape_k_flat"]], [k_norm_flat], name=f"{lp}/attn/k_norm/Reshape_2"
        )
    )

    for tag, src_flat, n_h, rot_out in (
        ("q_rotary", q_norm_flat, num_heads, f"{lp}/attn/q_rotary/output_0"),
        ("k_rotary", k_norm_flat, num_kv_heads, f"{lp}/attn/k_rotary/output_0"),
    ):
        f32_n, r3_in, r3_out, sq_n = (
            f"{lp}/attn/{tag}/f32",
            f"{lp}/attn/{tag}/r3_in",
            f"{lp}/attn/{tag}/r3_out",
            f"{lp}/attn/{tag}/sq",
        )
        nodes.append(
            helper.make_node("Cast", [src_flat], [f32_n], name=f"{lp}/attn/{tag}/Cast_in", to=int(TensorProto.FLOAT))
        )
        nodes.append(
            helper.make_node("Unsqueeze", [f32_n, consts["axis_0"]], [r3_in], name=f"{lp}/attn/{tag}/Unsqueeze")
        )
        nodes.append(
            helper.make_node(
                "MRotaryEmbedding",
                [r3_in, pos_unsqueezed, cos_name, sin_name],
                [r3_out],
                name=f"{lp}/attn/{tag}/MRotaryEmbedding",
                domain="com.microsoft",
                interleaved=0,
                rotary_embedding_dim=rotary_dim,
                num_heads=n_h,
                mrope_section=rope_sections,
                mrope_layout=1,
                is_packed_batching=1,
            )
        )
        nodes.append(helper.make_node("Squeeze", [r3_out, consts["axis_0"]], [sq_n], name=f"{lp}/attn/{tag}/Squeeze"))
        nodes.append(helper.make_node("Cast", [sq_n], [rot_out], name=f"{lp}/attn/{tag}/Cast_out", to=int(io_dtype)))

    pa_out = f"{lp}/attn/PagedAttention/output_0"
    nodes.append(
        helper.make_node(
            "PagedAttention",
            [
                f"{lp}/attn/q_rotary/output_0",
                f"{lp}/attn/k_rotary/output_0",
                v_proj_out,
                "past_key_values.0.key",
                "past_key_values.0.value",
                "cumulative_sequence_lengths",
                "past_sequence_lengths",
                "block_table",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "attention_metadata",
            ],
            [pa_out, "present.0.key", "present.0.value"],
            name=f"{lp}/attn/PagedAttention",
            domain="com.microsoft",
            num_heads=num_heads,
            kv_num_heads=num_kv_heads,
            scale=float(1.0 / math.sqrt(head_dim)),
            local_window_size=-1,
            softcap=0.0,
            do_rotary=0,
            rotary_interleaved=0,
        )
    )
    gate_sig = f"{lp}/attn/gate/Sigmoid/output_0"
    attn_gated = f"{lp}/attn/gate/Mul/output_0"
    attn_out = f"{lp}/attn/o_proj/output_0"
    nodes.append(helper.make_node("Sigmoid", [gate_2d], [gate_sig], name=f"{lp}/attn/gate/Sigmoid"))
    nodes.append(helper.make_node("Mul", [pa_out, gate_sig], [attn_gated], name=f"{lp}/attn/gate/Mul"))
    add_mtp_matmul(
        f"{lp}/attn/o_proj/MatMulPacked",
        attn_gated,
        attn_out,
        f"blk.{mtp_bid}.attn_output.weight",
        rot_scope=f"{lp}/attn/o_proj",
    )

    post_norm_w = add_init(
        blob.write_typed(
            gr.read_numpy(f"blk.{mtp_bid}.post_attention_norm.weight"),
            io_dtype,
            "mtp.layers.0.post_attention_layernorm.weight",
        )
    )
    post_norm_out = f"{lp}/post_attention_layernorm/output_0"
    post_residual = f"{lp}/post_attention_layernorm/output_3"
    nodes.append(
        helper.make_node(
            "SkipSimplifiedLayerNormalization",
            [projected, attn_out, post_norm_w],
            [post_norm_out, "", "", post_residual],
            name=f"{lp}/post_attention_layernorm/SkipLayerNorm",
            domain="com.microsoft",
            epsilon=rms_eps,
        )
    )

    gate_silu = f"{lp}/mlp/gate_proj/silu_output_0"
    up_out = f"{lp}/mlp/up_proj/output_0"
    mlp_mid = f"{lp}/mlp/Mul/output_0"
    mlp_out = f"{lp}/mlp/down_proj/output_0"
    add_mtp_matmul(
        f"{lp}/mlp/gate_proj/MatMulPacked",
        post_norm_out,
        gate_silu,
        f"blk.{mtp_bid}.ffn_gate.weight",
        rot_scope=f"{lp}/mlp/input_rot",
        activation_type="silu",
    )
    add_mtp_matmul(
        f"{lp}/mlp/up_proj/MatMulPacked",
        post_norm_out,
        up_out,
        f"blk.{mtp_bid}.ffn_up.weight",
        rot_scope=f"{lp}/mlp/input_rot",
    )
    nodes.append(helper.make_node("Mul", [gate_silu, up_out], [mlp_mid], name=f"{lp}/mlp/Mul"))
    add_mtp_matmul(
        f"{lp}/mlp/down_proj/MatMulPacked",
        mlp_mid,
        mlp_out,
        f"blk.{mtp_bid}.ffn_down.weight",
        rot_scope=f"{lp}/mlp/down_proj",
    )

    head_norm_gguf = f"blk.{mtp_bid}.nextn.shared_head_norm.weight"
    head_norm_arr = gr.read_numpy(head_norm_gguf if head_norm_gguf in gr.tensors else "output_norm.weight")
    head_norm_w = add_init(blob.write_typed(head_norm_arr, io_dtype, "mtp.shared_head_norm.weight"))
    nodes.append(
        helper.make_node(
            "SkipSimplifiedLayerNormalization",
            [post_residual, mlp_out, head_norm_w],
            ["hidden_states_out"],
            name="/mtp/norm/SkipLayerNorm",
            domain="com.microsoft",
            epsilon=rms_eps,
        )
    )

    lm_onnx_name = "model.embed_tokens.weight" if hdmd["tied_output"] else "output.weight"
    w_lm = share_target_init(lm_onnx_name)
    lm_gt = int(gr.tensors[output_gguf_name]["ggml_type"])
    lm_in = "/mtp/selected_hidden_states/Gather/output_0"
    nodes.append(
        helper.make_node(
            "Gather",
            ["hidden_states_out", "logits_indices"],
            [lm_in],
            name="/mtp/selected_hidden_states/Gather",
            axis=0,
        )
    )
    lm_mm_in = maybe_rotate_input(lm_in, "output.weight", hidden, "/mtp/lm_head")
    nodes.append(
        helper.make_node(
            "MatMulPacked",
            [lm_mm_in, w_lm],
            ["logits"],
            name="/mtp/lm_head/MatMulPacked",
            domain="com.microsoft",
            K=hidden,
            N=vocab_size,
            packed_type=lm_gt,
        )
    )

    mtp_inputs = [
        helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["num_tokens"]),
        helper.make_tensor_value_info("hidden_states", int(io_dtype), ["num_tokens", hidden]),
        helper.make_tensor_value_info("position_ids", TensorProto.INT64, [3, "num_tokens"]),
        helper.make_tensor_value_info("block_table", TensorProto.INT32, ["batch_size", "max_num_blocks"]),
        helper.make_tensor_value_info("cumulative_sequence_lengths", TensorProto.INT32, ["batch_size + 1"]),
        helper.make_tensor_value_info("past_sequence_lengths", TensorProto.INT32, ["batch_size"]),
        helper.make_tensor_value_info("attention_metadata", TensorProto.INT32, [3]),
        helper.make_tensor_value_info("logits_indices", TensorProto.INT32, ["num_logits"]),
        helper.make_tensor_value_info(
            "past_key_values.0.key", int(io_dtype), ["num_blocks", "block_size", num_kv_heads, head_dim]
        ),
        helper.make_tensor_value_info(
            "past_key_values.0.value", int(io_dtype), ["num_blocks", "block_size", num_kv_heads, head_dim]
        ),
    ]
    mtp_outputs = [
        helper.make_tensor_value_info("logits", int(io_dtype), ["num_logits", vocab_size]),
        helper.make_tensor_value_info("hidden_states_out", int(io_dtype), ["num_tokens", hidden]),
        helper.make_tensor_value_info(
            "present.0.key", int(io_dtype), ["num_blocks", "block_size", num_kv_heads, head_dim]
        ),
        helper.make_tensor_value_info(
            "present.0.value", int(io_dtype), ["num_blocks", "block_size", num_kv_heads, head_dim]
        ),
    ]

    if fuse_hadamard:
        nodes = fuse_input_hadamard(nodes, {o.name for o in mtp_outputs})
    graph = helper.make_graph(nodes, "qwen38_27b_bonsai_mtp", mtp_inputs, mtp_outputs, list(inits.values()))
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
    )
    onnx.save(model, str(out_dir / "mtp.onnx"))

    return {
        "shared_descriptors": shared_descriptors,
        "mtp_config": {
            "enabled": True,
            "filename": "mtp.onnx",
            "num_hidden_layers": 1,
            "num_key_value_heads": num_kv_heads,
            "head_size": head_dim,
            "main_hidden_states": "hidden_states",
            "session_options": {
                "session.use_device_allocator_for_initializers": "1",
                "provider_options": [
                    {
                        "cuda": {
                            "enable_cuda_graph": "1",
                        }
                    }
                ],
            },
            "inputs": {
                "input_ids": "input_ids",
                "hidden_states": "hidden_states",
                "position_ids": "position_ids",
                "logits_indices": "logits_indices",
                "past_key_names": "past_key_values.%d.key",
                "past_value_names": "past_key_values.%d.value",
            },
            "outputs": {
                "logits": "logits",
                "hidden_states": "hidden_states_out",
                "present_key_names": "present.%d.key",
                "present_value_names": "present.%d.value",
            },
            "shared_initializers": shared_descriptors,
        },
    }


def synthesize_tokenizer_assets_from_gguf(gr: BonsaiGgufReader, out_dir: Path) -> None:
    """Reconstruct HF `tokenizer.json`, `tokenizer_config.json`, and `chat_template.jinja` from GGUF metadata."""
    meta = gr.metadata
    tokens = meta.get("tokenizer.ggml.tokens")
    merges = meta.get("tokenizer.ggml.merges")
    ttypes = meta.get("tokenizer.ggml.token_type")
    if not tokens or not merges or not ttypes:
        raise FileNotFoundError(
            "GGUF does not contain full tokenizer.ggml.{tokens,merges,token_type}; pass --tokenizer-dir"
        )

    bpe_vocab: dict[str, int] = {}
    added_tokens: list[dict[str, Any]] = []
    for idx, (tok, ttype) in enumerate(zip(tokens, ttypes, strict=True)):
        if int(ttype) == 1:
            bpe_vocab[str(tok)] = idx
        elif int(ttype) in (3, 4):
            tok_str = str(tok)
            added_tokens.append(
                {
                    "id": idx,
                    "content": tok_str,
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": False,
                    "special": tok_str not in _QWEN35_NON_SPECIAL_ADDED_TOKENS,
                }
            )

    merges_out = [m.split(" ", 1) if isinstance(m, str) else list(m) for m in merges]
    tokenizer_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": _QWEN35_PRETOKENIZER_REGEX},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": True,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": True,
            "use_regex": True,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": bpe_vocab,
            "merges": merges_out,
        },
    }
    with open(out_dir / "tokenizer.json", "w", encoding="utf-8") as f:
        json.dump(tokenizer_json, f, ensure_ascii=False, indent=2)

    chat_template = str(meta.get("tokenizer.chat_template", ""))
    eos_id = int(meta.get("tokenizer.ggml.eos_token_id", 248046))
    pad_id = int(meta.get("tokenizer.ggml.padding_token_id", 248044))
    eos_str = str(tokens[eos_id]) if 0 <= eos_id < len(tokens) else "<|im_end|>"
    pad_str = str(tokens[pad_id]) if 0 <= pad_id < len(tokens) else "<|endoftext|>"
    tokenizer_config = {
        "add_prefix_space": False,
        "backend": "tokenizers",
        "bos_token": None,
        "clean_up_tokenization_spaces": False,
        "eos_token": eos_str,
        "errors": "replace",
        "model_max_length": int(meta.get("qwen35.context_length", 262144)),
        "pad_token": pad_str,
        "split_special_tokens": False,
        "tokenizer_class": "Qwen2Tokenizer",
        "unk_token": None,
    }
    if chat_template:
        tokenizer_config["chat_template"] = chat_template
        (out_dir / "chat_template.jinja").write_text(chat_template, encoding="utf-8")
    with open(out_dir / "tokenizer_config.json", "w", encoding="utf-8") as f:
        json.dump(tokenizer_config, f, ensure_ascii=False, indent=2)


def copy_or_synthesize_tokenizer_assets(tokenizer_dir: Path | None, gr: BonsaiGgufReader, out_dir: Path) -> None:
    if tokenizer_dir is not None:
        for fname in ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja"):
            src = tokenizer_dir / fname
            if src.exists():
                shutil.copy2(src, out_dir / fname)
        ct_dst = out_dir / "chat_template.jinja"
        if not ct_dst.exists() and "tokenizer.chat_template" in gr.metadata:
            ct_dst.write_text(str(gr.metadata["tokenizer.chat_template"]), encoding="utf-8")
        missing = [f for f in ("tokenizer.json", "tokenizer_config.json") if not (out_dir / f).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing tokenizer assets {missing} in {tokenizer_dir}")
        return
    synthesize_tokenizer_assets_from_gguf(gr, out_dir)


def write_genai_config(
    out_dir: Path,
    info: dict[str, Any],
    *,
    cpu_embed: bool,
    num_blocks: int,
    mtp_info: dict[str, Any] | None = None,
    max_draft_tokens: int = 3,
) -> None:
    decoder_inputs: dict[str, Any] = {
        "position_ids": "position_ids",
        "block_table": "block_table",
        "cumulative_sequence_lengths": "cumulative_sequence_lengths",
        "past_sequence_lengths": "past_sequence_lengths",
        "attention_metadata": "attention_metadata",
        "logits_indices": "logits_indices",
        "past_key_names": "past_key_values.%d.key",
        "past_value_names": "past_key_values.%d.value",
        "past_conv_names": "past.%d.conv",
        "past_recurrent_names": "past.%d.recurrent",
    }
    if cpu_embed:
        decoder_inputs["inputs_embeds"] = "inputs_embeds"
    else:
        decoder_inputs["input_ids"] = "input_ids"

    cap = int(info.get("state_update_capacity", 0))
    decoder_outputs: dict[str, Any] = {
        "logits": "logits",
        "present_key_names": "present.%d.key",
        "present_value_names": "present.%d.value",
        "present_conv_names": "present.%d.conv",
        "present_recurrent_names": "present.%d.recurrent",
    }
    if mtp_info is not None:
        decoder_outputs["hidden_states"] = "hidden_states"

    fixed_conv_group: dict[str, Any] = {"kind": "fixed_conv", "layer_ids": info["linear_layers"]}
    fixed_rec_group: dict[str, Any] = {"kind": "fixed_recurrent", "layer_ids": info["linear_layers"]}

    if cap > 0:
        decoder_inputs["state_update_capture_count"] = "state_update_capture_count"
        decoder_inputs["state_update_active"] = "state_update_active"
        decoder_outputs["state_update_conv_value_names"] = "state_update.%d.conv_value"
        decoder_outputs["state_update_recurrent_capsule_names"] = "state_update.%d.recurrent_capsule"
        fixed_conv_group["state_update"] = {"capacity": cap}
        fixed_rec_group["state_update"] = {"capacity": cap, "key_head_count": info["ssm_num_k_heads"]}

    decoder_cfg: dict[str, Any] = {
        "filename": "model.onnx",
        "head_size": info["head_size"],
        "hidden_size": info["hidden_size"],
        "num_attention_heads": info["num_attention_heads"],
        "num_hidden_layers": info["num_layers"],
        "num_key_value_heads": info["num_key_value_heads"],
        "session_options": {
            "log_id": "onnxruntime-genai",
            "session.use_device_allocator_for_initializers": "1",
            "provider_options": [
                {
                    "cuda": {
                        "enable_cuda_graph": "1",
                    }
                }
            ],
        },
        "inputs": decoder_inputs,
        "outputs": decoder_outputs,
        "state_groups": [
            {"kind": "paged_kv", "layer_ids": info["full_attn_layers"]},
            fixed_conv_group,
            fixed_rec_group,
        ],
    }
    if cap > 0:
        decoder_cfg["state_update_capacity"] = cap
    if mtp_info is not None:
        decoder_cfg["shared_initializers"] = mtp_info["shared_descriptors"]

    has_mtp = mtp_info is not None
    blocks_12g = 48 if has_mtp else 64
    blocks_16g = 192 if has_mtp else 256
    blocks_24g = 448 if has_mtp else 512

    dynamic_batching: dict[str, Any] = {
        "block_size": PAGED_BLOCK_SIZE,
        "max_batch_size": 1,
        "num_blocks": num_blocks,
        "max_scheduled_tokens": 512,
    }
    if has_mtp:
        dynamic_batching["prefix_caching"] = False

    cfg: dict[str, Any] = {
        "model": {
            "bos_token_id": 248044,
            "eos_token_id": [248046, 248044],
            "pad_token_id": 248044,
            "bot_token_id": 248058,
            "eot_token_id": 248059,
            "bor_token_id": 248068,
            "eor_token_id": 248069,
            "context_length": info["context_length"],
            "type": "qwen3_5_text",
            "vocab_size": info["vocab_size"],
            "decoder": decoder_cfg,
        },
        "search": {
            "diversity_penalty": 0.0,
            "do_sample": False,
            "early_stopping": True,
            "length_penalty": 1.0,
            "max_length": info["context_length"],
            "min_length": 0,
            "no_repeat_ngram_size": 0,
            "num_beams": 1,
            "num_return_sequences": 1,
            "past_present_share_buffer": True,
            "repetition_penalty": 1.0,
            "temperature": 1.0,
            "top_k": 20,
            "top_p": 0.95,
            "chunk_size": 512,
        },
        "engine": {"dynamic_batching": dynamic_batching},
        "runtime_profiles": [
            {
                "id": "12-to-less-than-16-gib",
                "eligibility": {
                    "minimum_total_device_memory_bytes": 11811160064,
                    "maximum_total_device_memory_bytes": 15999999999,
                    "is_integrated": False,
                },
                "overlay": {
                    "engine": {
                        "dynamic_batching": {
                            "num_blocks": blocks_12g,
                            "max_batch_size": 1,
                            "max_scheduled_tokens": 512,
                        }
                    },
                    "search": {"chunk_size": 512},
                },
            },
            {
                "id": "16-to-less-than-22-gib",
                "eligibility": {
                    "minimum_total_device_memory_bytes": 16000000000,
                    "maximum_total_device_memory_bytes": 23622320127,
                    "is_integrated": False,
                },
                "overlay": {
                    "engine": {
                        "dynamic_batching": {
                            "num_blocks": blocks_16g,
                            "max_batch_size": 1,
                            "max_scheduled_tokens": 512,
                        }
                    },
                    "search": {"chunk_size": 512},
                },
            },
            {
                "id": "22-to-less-than-30-gib",
                "eligibility": {
                    "minimum_total_device_memory_bytes": 23622320128,
                    "maximum_total_device_memory_bytes": 32212254719,
                    "is_integrated": False,
                },
                "overlay": {
                    "engine": {
                        "dynamic_batching": {
                            "num_blocks": blocks_24g,
                            "max_batch_size": 1,
                            "max_scheduled_tokens": 1024,
                        }
                    },
                    "search": {"chunk_size": 1024},
                },
            },
            {
                "id": "30-gib-or-more",
                "eligibility": {
                    "minimum_total_device_memory_bytes": 32212254720,
                    "is_integrated": False,
                },
                "overlay": {
                    "engine": {
                        "dynamic_batching": {
                            "num_blocks": 1030,
                            "max_batch_size": 1,
                            "max_scheduled_tokens": 1024,
                        }
                    },
                    "search": {"chunk_size": 1024},
                },
            },
        ],
    }

    if mtp_info is not None:
        cfg["model"]["mtp"] = mtp_info["mtp_config"]
        # The Engine clamps the per-step draft width to the decoder's state_update_capacity, which
        # export_package() sizes from this same value, so the requested width is emitted unchanged.
        cfg["speculative"] = {"max_draft_tokens": int(max_draft_tokens)}

    if cpu_embed:
        cfg["model"]["embedding"] = {
            "filename": "embedding.onnx",
            "session_options": {"intra_op_num_threads": 1},
            "inputs": {"input_ids": "input_ids"},
            "outputs": {"inputs_embeds": "inputs_embeds"},
            "prefault": True,
        }

    with open(out_dir / "genai_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=4)


def export_package(
    gguf_path: Path,
    out_dir: Path,
    *,
    tokenizer_dir: Path | None = None,
    dtype: str = "fp16",
    cpu_embed: bool = False,
    exclude_mtp: bool = False,
    max_draft_tokens: int = 3,
    num_blocks: int | None = None,
    copy_gguf: bool = False,
    fuse_hadamard: bool = True,
) -> dict[str, Any]:
    gguf_path = gguf_path.resolve()
    out_dir = out_dir.resolve()
    tok_dir = tokenizer_dir.resolve() if tokenizer_dir is not None else None
    inputs = {"--gguf": gguf_path, "--tokenizer-dir": tok_dir}
    reject_output_overlap(out_dir, inputs)
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory {out_dir}")

    io_dtype = TensorProto.FLOAT16 if dtype == "fp16" else TensorProto.BFLOAT16
    staging = out_dir.with_name(out_dir.name + ".partial")
    reject_output_overlap(staging, inputs)
    if staging.exists():
        shutil.rmtree(staging)

    try:
        staging.mkdir(parents=True)
        gr = BonsaiGgufReader(gguf_path, read_tokenizer=(tok_dir is None))
        hdmd = parse_prism_hadamard_contract(gr.metadata)

        has_mtp = int(gr.metadata.get("qwen35.nextn_predict_layers", 0)) == 1 and not exclude_mtp
        state_update_cap = int(max_draft_tokens) if has_mtp else 0
        eff_blocks = num_blocks if num_blocks is not None else (192 if has_mtp else 256)

        gguf_filename = gguf_path.name
        link_or_copy_file(gguf_path, staging / gguf_filename, force_copy=copy_gguf)

        blob = ExternalBlobWriter(staging, "gguf_small_weights.data")
        try:
            info = build_model_onnx(
                gr,
                hdmd,
                gguf_filename,
                staging,
                io_dtype=io_dtype,
                cpu_embed=cpu_embed,
                include_hidden_states=has_mtp,
                state_update_capacity=state_update_cap,
                blob=blob,
                fuse_hadamard=fuse_hadamard,
            )
            mtp_info: dict[str, Any] | None = None
            if has_mtp:
                mtp_info = build_mtp_onnx(
                    gr,
                    hdmd,
                    gguf_filename,
                    staging,
                    info["inits"],
                    blob,
                    io_dtype=io_dtype,
                    fuse_hadamard=fuse_hadamard,
                )
            info["small_weights_bytes"] = blob.pos
        finally:
            blob.close()

        write_genai_config(
            staging,
            info,
            cpu_embed=cpu_embed,
            num_blocks=eff_blocks,
            mtp_info=mtp_info,
            max_draft_tokens=max_draft_tokens,
        )
        copy_or_synthesize_tokenizer_assets(tok_dir, gr, staging)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    staging.rename(out_dir)
    info.pop("inits", None)
    info["output_dir"] = str(out_dir)
    info["mtp_enabled"] = has_mtp
    return info


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build ONNX Runtime GenAI package from a PrismML Ternary-Bonsai-2.5-27B PTQ1_0 GGUF."
    )
    parser.add_argument("--gguf", required=True, type=Path, help="Path to Ternary-Bonsai-2.5-27B-PTQ1_0*.gguf")
    parser.add_argument("--output", required=True, type=Path, help="Output model package directory (must not exist)")
    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=None,
        help="Optional directory with tokenizer.json & tokenizer_config.json (synthesized from GGUF when omitted)",
    )
    parser.add_argument(
        "--dtype",
        choices=("fp16", "bf16"),
        default="fp16",
        help="Activation and KV cache precision (default: fp16, matching PTQ1_0 FP16 block scales)",
    )
    parser.add_argument(
        "--cpu-embed",
        action="store_true",
        help="Offload GatherPacked + FastWalshHadamard token embedding to standalone CPU embedding.onnx",
    )
    parser.add_argument(
        "--exclude-mtp",
        action="store_true",
        help="Skip building mtp.onnx even when qwen35.nextn_predict_layers == 1 in the GGUF",
    )
    parser.add_argument(
        "--max-draft-tokens",
        type=int,
        default=3,
        help="MTP draft width and GDN state_update_capacity when MTP is exported (default: 3)",
    )
    parser.add_argument(
        "--num-blocks",
        type=int,
        default=None,
        help="Default engine.dynamic_batching.num_blocks (default: 256 target-only, 192 with MTP)",
    )
    parser.add_argument(
        "--copy-gguf",
        action="store_true",
        help="Copy instead of hard-linking the source .gguf into the output directory",
    )
    parser.add_argument(
        "--no-fuse-hadamard",
        action="store_true",
        help="Keep standalone FastWalshHadamard nodes instead of folding them into MatMulPacked input_hadamard_*",
    )
    args = parser.parse_args()
    if args.num_blocks is not None and args.num_blocks <= 0:
        parser.error("--num-blocks must be positive")
    if not 1 <= args.max_draft_tokens <= 7:
        parser.error("--max-draft-tokens must be in 1..7")

    t0 = time.perf_counter()
    info = export_package(
        args.gguf,
        args.output,
        tokenizer_dir=args.tokenizer_dir,
        dtype=args.dtype,
        cpu_embed=args.cpu_embed,
        exclude_mtp=args.exclude_mtp,
        max_draft_tokens=args.max_draft_tokens,
        num_blocks=args.num_blocks,
        copy_gguf=args.copy_gguf,
        fuse_hadamard=not args.no_fuse_hadamard,
    )
    elapsed = time.perf_counter() - t0
    print(
        f"Done in {elapsed:.1f}s: {info['output_dir']}\n"
        f"  GGUF:          {info['gguf_bytes'] / (1024**3):.2f} GiB (zero-copy)\n"
        f"  Small weights: {info['small_weights_bytes'] / (1024**2):.1f} MiB\n"
        f"  Precision:     {args.dtype.upper()}\n"
        f"  MTP head:      {'mtp.onnx (enabled)' if info['mtp_enabled'] else 'disabled'}\n"
        f"  Layers:        {info['num_layers']} ({len(info['linear_layers'])} GDN + {len(info['full_attn_layers'])} full attn)\n"
        f"  Embedding:     {'CPU (embedding.onnx)' if args.cpu_embed else 'GPU (inline GatherPacked + FastWalshHadamard)'}"
    )


if __name__ == "__main__":
    main()
