# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Checkpoint, ONNX initializer, context-tier and file helpers shared by `build_package.py` and `precision_options.py`.

This module imports neither script, so both can use it without an import cycle.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath, PureWindowsPath

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper
from package_config import normalize_qwen4_graph_section
from rope import ContextCapacity

ALIGN = 4096

CONTEXT_TIERS: dict[str, tuple[int, int]] = {
    "2k": (2312, 2312 // 4 + 1),
    "8k": (8456, 8456 // 4 + 1),
    "16k": (16648, 16648 // 4 + 1),
    "32k": (33032, 33032 // 4 + 1),
    "64k": (65800, 65800 // 4 + 1),
    "128k": (131080, 131080 // 4 + 1),
    "256k": (262152, 262152 // 4 + 1),
}
SRC_KV_CAPS = {33028, 33032, 131080, 133128, 262152}
SRC_STATE_CAPS = {8257, 8259, 32771, 33283, 65539}


def align_up(val: int, align: int = ALIGN) -> int:
    return (val + align - 1) // align * align


FINGERPRINT_THREADS = 16


def file_sha256(path: Path) -> str:
    """Return the SHA-256 of the complete contents of `path`.

    Always read the file: writes through an already-dirty writable mmap can change its contents without changing its stat
    metadata, so a stat-based digest cache cannot safely validate mutable checkpoints.
    """
    h = hashlib.sha256()
    buf = bytearray(4 << 20)
    view = memoryview(buf)
    with open(path, "rb", buffering=0) as f:
        while n := f.readinto(buf):
            h.update(view[:n])
    return h.hexdigest()


class HFCheckpointReader:
    """Unified safetensors reader supporting single-file (`model.safetensors`), sharded (`model.safetensors.index.json`),
    `model.layers.*` <-> `model.language_model.layers.*` name resolution, and `BF16` / `F32` / `I64` / `F8_E4M3` weights.
    """

    def __init__(self, hf_dir: Path, *, require_checkpoint: bool = False) -> None:
        self.hf_dir = Path(hf_dir)
        self.ckpt_dir = self.hf_dir.resolve() if self.hf_dir.exists() else self.hf_dir
        self._header_cache: dict[str, tuple[int, dict]] = {}
        idx_path = self.hf_dir / "model.safetensors.index.json"
        single_path = self.hf_dir / "model.safetensors"
        if idx_path.is_file():
            self.weight_map: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        elif single_path.is_file():
            base_off, hdr = self._get_header("model.safetensors")
            _ = base_off
            self.weight_map = {k: "model.safetensors" for k in hdr if k != "__metadata__"}
        elif require_checkpoint:
            raise FileNotFoundError(
                f"Neither model.safetensors.index.json nor model.safetensors found in {self.ckpt_dir}"
            )
        else:
            self.weight_map = {}

    def _get_header(self, filename: str) -> tuple[int, dict]:
        if filename not in self._header_cache:
            path = self.hf_dir / filename
            with open(path, "rb") as f:
                hdr_len = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            self._header_cache[filename] = (8 + hdr_len, hdr)
        return self._header_cache[filename]

    @staticmethod
    def _candidate_names(name: str) -> list[str]:
        candidates = [name]
        if name.startswith("model.language_model."):
            suffix = name[len("model.language_model.") :]
            candidates.extend((f"model.{suffix}", suffix))
        elif name.startswith("model."):
            suffix = name[len("model.") :]
            candidates.extend((f"model.language_model.{suffix}", suffix))
        else:
            candidates.extend((f"model.{name}", f"model.language_model.{name}"))
        if not name.endswith(".weight"):
            for base in list(candidates):
                candidates.append(f"{base}.weight")
        return candidates

    def _resolve_key(self, name: str) -> str:
        for cand in self._candidate_names(name):
            if cand in self.weight_map:
                return cand
        raise KeyError(f"Weight {name!r} not found in {self.hf_dir}")

    def read_raw_tensor(self, name: str) -> tuple[str, list[int], bytes]:
        key = self._resolve_key(name)
        shard = self.weight_map[key]
        base_off, hdr = self._get_header(shard)
        info = hdr[key]
        start, end = info["data_offsets"]
        with open(self.hf_dir / shard, "rb") as f:
            f.seek(base_off + start)
            raw = f.read(end - start)
        return info["dtype"], info["shape"], raw

    def read_tensor(self, name: str, device: str | torch.device = "cpu") -> torch.Tensor:
        try:
            key = self._resolve_key(name)
        except KeyError:
            scale_key = None
            for cand in self._candidate_names(name):
                if f"{cand}_scale_inv" in self.weight_map and cand in self.weight_map:
                    scale_key = cand
                    break
            if scale_key is None:
                raise
            key = scale_key

        scale_key = f"{key}_scale_inv"
        if scale_key in self.weight_map:
            dtype_w, shape_w, raw_w = self.read_raw_tensor(key)
            if dtype_w != "F8_E4M3":
                raise ValueError(f"Expected F8_E4M3 for {key}, got {dtype_w}")
            dtype_s, shape_s, raw_s = self.read_raw_tensor(scale_key)
            if dtype_s not in {"BF16", "F32"}:
                raise ValueError(f"Unsupported safetensors dtype {dtype_s!r} for {scale_key}")
            if (
                len(shape_w) not in (2, 3)
                or len(shape_s) != len(shape_w)
                or any(dim == 0 for dim in (*shape_w, *shape_s))
                or (len(shape_w) == 3 and shape_s[0] not in (1, shape_w[0]))
                or any(size % blocks for size, blocks in zip(shape_w[-2:], shape_s[-2:], strict=True))
            ):
                raise ValueError(f"Incompatible FP8 weight/scale geometry for {key}: {shape_w} and {shape_s}")
            w_u8 = torch.from_numpy(np.frombuffer(raw_w, dtype=np.uint8).copy()).reshape(shape_w).to(device)
            w_f32 = w_u8.view(torch.float8_e4m3fn).float()
            s_dtype = np.float32 if dtype_s == "F32" else np.uint16
            s_arr = np.frombuffer(raw_s, dtype=s_dtype).copy()
            if dtype_s == "BF16":
                s_f32 = torch.from_numpy(s_arr).view(torch.bfloat16).reshape(shape_s).to(device).float()
            else:
                s_f32 = torch.from_numpy(s_arr).reshape(shape_s).to(device).float()
            if w_f32.dim() == 2:
                rows, cols = w_f32.shape
                sn, sk = s_f32.shape
                s_exp = s_f32.repeat_interleave(rows // sn, dim=0).repeat_interleave(cols // sk, dim=1)
                return (w_f32 * s_exp).to(torch.bfloat16)
            _, rows, cols = w_f32.shape
            _, sn, sk = s_f32.shape
            s_exp = s_f32.repeat_interleave(rows // sn, dim=1).repeat_interleave(cols // sk, dim=2)
            return (w_f32 * s_exp).to(torch.bfloat16)

        dtype_str, shape, raw = self.read_raw_tensor(key)
        if dtype_str == "BF16":
            arr = np.frombuffer(raw, dtype=np.uint16).copy()
            t = torch.from_numpy(arr).view(torch.bfloat16).reshape(shape)
        elif dtype_str == "F32":
            arr = np.frombuffer(raw, dtype=np.float32).copy()
            t = torch.from_numpy(arr).reshape(shape)
        elif dtype_str == "I64":
            arr = np.frombuffer(raw, dtype=np.int64).copy()
            t = torch.from_numpy(arr).reshape(shape)
        elif dtype_str == "F8_E4M3":
            raise ValueError(f"F8_E4M3 tensor {key} has no indexed {scale_key}")
        else:
            raise ValueError(f"Unsupported safetensors dtype {dtype_str!r} for {key}")
        return t.to(device=device, non_blocking=False) if str(device) != "cpu" else t

    def read_bf16_tensor(self, name: str, device: str | torch.device = "cpu") -> torch.Tensor:
        t = self.read_tensor(name, device=device)
        if t.dtype != torch.bfloat16:
            raise ValueError(f"Expected BF16 for {name}, got {t.dtype}")
        return t

    def checkpoint_fingerprint(self) -> str:
        """Return a SHA-256 of the weight map and the complete contents of every shard.

        Weight banks are reused only while their recorded fingerprint matches, so every byte is hashed: a change anywhere
        in a shard must produce a new fingerprint. The shards are hashed in parallel.
        """
        h = hashlib.sha256()
        for item_k, item_v in sorted(self.weight_map.items()):
            h.update(f"{item_k}:{item_v}\n".encode())
        shards = [shard for shard in sorted(set(self.weight_map.values())) if (self.hf_dir / shard).is_file()]
        with ThreadPoolExecutor(max_workers=max(1, min(FINGERPRINT_THREADS, len(shards)))) as ex:
            digests = list(ex.map(file_sha256, [self.hf_dir / shard for shard in shards]))
        for shard, digest in zip(shards, digests, strict=True):
            h.update(f"{shard}:{digest}\n".encode())
        return h.hexdigest()


class CheckpointTensorLoader(HFCheckpointReader):
    """Memory-mapped reader for single-file (`model.safetensors`) or sharded (`model.safetensors.index.json`) checkpoints."""

    def __init__(self, ckpt_dir: Path) -> None:
        super().__init__(ckpt_dir, require_checkpoint=True)


def checkpoint_fingerprint(hf_dir: Path | None) -> str | None:
    if hf_dir is None or not Path(hf_dir).is_dir():
        return None
    reader = HFCheckpointReader(Path(hf_dir))
    if not reader.weight_map:
        return None
    return reader.checkpoint_fingerprint()


def set_ext_data(tensor: TensorProto, location: str, offset: int, length: int, dtype: int, dims: list[int]) -> None:
    tensor.data_type = dtype
    del tensor.dims[:]
    tensor.dims.extend(dims)
    tensor.ClearField("raw_data")
    del tensor.external_data[:]
    tensor.data_location = TensorProto.EXTERNAL
    for k, v in (("location", location), ("offset", str(offset)), ("length", str(length))):
        e = tensor.external_data.add()
        e.key, e.value = k, v


def make_ext_init(name: str, location: str, offset: int, length: int, dtype: int, dims: list[int]) -> TensorProto:
    t = TensorProto()
    t.name = name
    set_ext_data(t, location, offset, length, dtype, dims)
    return t


def set_inline_f32(tensor: TensorProto, arr: np.ndarray) -> None:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    tensor.data_type = TensorProto.FLOAT
    del tensor.dims[:]
    tensor.dims.extend(arr.shape)
    del tensor.external_data[:]
    tensor.data_location = TensorProto.DEFAULT
    tensor.raw_data = arr.tobytes()


class AlignedBlobWriter:
    """Writes raw tensors to a new external data file, each at a `ALIGN`-byte aligned offset."""

    def __init__(self, out_dir: Path, filename: str) -> None:
        self.filename = filename
        self.path = out_dir / filename
        self.path.write_bytes(b"")
        self.pos = 0

    def write_raw(self, raw: bytes, dtype: int, dims: list[int]) -> tuple[str, int, int, int, list[int]]:
        off = align_up(self.pos)
        with open(self.path, "ab") as fh:
            fh.write(b"\x00" * (off - self.pos))
            fh.write(raw)
        self.pos = off + len(raw)
        return self.filename, off, len(raw), dtype, list(dims)


GGML_TYPE_INFO: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
    41: ("Q1_0", 128, 18),
    42: ("Q2_0", 64, 18),
}

DEFAULT_PLE_VOCAB: tuple[int, ...] = (
    20000003,
    20000023,
    20000033,
    20000047,
    20000059,
    20000063,
    20000069,
    20000077,
    20000081,
    20000093,
    20000107,
    20000147,
    20000153,
    20000159,
    20000161,
    20000171,
)
DEFAULT_PLE_OFFSETS: tuple[int, ...] = (
    0,
    20000003,
    40000026,
    60000059,
    80000106,
    100000165,
    120000228,
    140000297,
    160000374,
    180000455,
    200000548,
    220000655,
    240000802,
    260000955,
    280001114,
    300001275,
)
DEFAULT_PLE_MULT: tuple[int, ...] = (23703573157769, 20109073645365, 8052911324071, 0)
DEFAULT_PLE_ROWS_PER_SHARD = 2500012


def parse_gguf_header_stream(path: Path, *, validate_bounds: bool = True) -> tuple[dict[str, object], list[dict], int]:
    """Stream-parse a GGUF v2/v3 header of arbitrary size and optionally validate tensor byte ranges against file size."""
    path = Path(path).expanduser()
    with open(path, "rb") as f:
        file_size = os.fstat(f.fileno()).st_size

        def read_exact(size: int) -> bytes:
            buf = f.read(size)
            if len(buf) != size:
                raise ValueError(f"Truncated GGUF header in {path}")
            return buf

        def skip_exact(size: int) -> None:
            if size < 0 or f.tell() + size > file_size:
                raise ValueError(f"Truncated GGUF metadata in {path}")
            if size > 0:
                f.seek(size, os.SEEK_CUR)

        def read(fmt: str):
            return struct.unpack(fmt, read_exact(struct.calcsize(fmt)))

        def read_str(*, skip_only: bool = False) -> str:
            (n,) = read("<Q")
            if skip_only:
                skip_exact(n)
                return ""
            return read_exact(n).decode("utf-8", errors="replace")

        scalar_formats = {
            0: "<B",
            1: "<b",
            2: "<H",
            3: "<h",
            4: "<I",
            5: "<i",
            6: "<f",
            7: "<B",
            10: "<Q",
            11: "<q",
            12: "<d",
        }

        def read_value(vtype: int, *, skip_only: bool = False) -> object:
            if vtype in scalar_formats:
                fmt = scalar_formats[vtype]
                if skip_only:
                    skip_exact(struct.calcsize(fmt))
                    return None
                return read(fmt)[0]
            if vtype == 8:
                return read_str(skip_only=skip_only)
            if vtype == 9:
                atype, alen = read("<IQ")
                if atype in scalar_formats:
                    skip_exact(alen * struct.calcsize(scalar_formats[atype]))
                else:
                    for _ in range(alen):
                        read_value(atype, skip_only=True)
                return f"arr[{alen}]"
            raise ValueError(f"Unknown GGUF value type {vtype} in {path}")

        magic, version, n_tensors, n_kv = read("<4sIQQ")
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {path}")

        kvs: dict[str, object] = {}
        for _ in range(n_kv):
            key = read_str()
            (vtype,) = read("<I")
            kvs[key] = read_value(vtype)

        tensors: list[dict] = []
        for _ in range(n_tensors):
            name = read_str()
            (n_dims,) = read("<I")
            dims = [read("<Q")[0] for _ in range(n_dims)]
            ggml_type, rel_offset = read("<IQ")
            tensors.append({"name": name, "dims": dims, "ggml_type": ggml_type, "rel_offset": rel_offset})

        alignment = int(kvs.get("general.alignment", 32))
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError(f"Invalid GGUF alignment {alignment} in {path}")
        data_offset = align_up(f.tell(), alignment)

    if validate_bounds and tensors and data_offset > file_size:
        raise ValueError(
            f"Truncated GGUF file {path}: tensor data section starts at byte {data_offset}, past file size {file_size}"
        )

    for t in tensors:
        t["data_offset"] = data_offset + t["rel_offset"]
        type_info = GGML_TYPE_INFO.get(t["ggml_type"])
        if type_info is None:
            if validate_bounds:
                raise ValueError(f"Unsupported GGUF tensor type {t['ggml_type']} for {t['name']} in {path}")
            continue
        if not t["dims"] or any(int(d) <= 0 for d in t["dims"]):
            raise ValueError(f"Invalid GGUF tensor dimensions {t['dims']} for {t['name']} in {path}")
        tname, blck_elems, blck_bytes = type_info
        d0 = int(t["dims"][0])
        if d0 % blck_elems != 0:
            raise ValueError(f"{t['name']} in {path}: d0={d0} is not divisible by block size {blck_elems}")
        row_bytes = (d0 // blck_elems) * blck_bytes
        c_dims = [int(d) for d in reversed(t["dims"][1:])]
        n_rows = 1
        for d in c_dims:
            n_rows *= d
        n_bytes = n_rows * row_bytes
        t["type_name"] = tname
        t["row_bytes"] = row_bytes
        t["n_bytes"] = n_bytes
        t["onnx_u8_shape"] = [*c_dims, row_bytes] if c_dims else [row_bytes]
        if validate_bounds and t["data_offset"] + n_bytes > file_size:
            raise ValueError(
                f"Truncated GGUF tensor {t['name']} in {path}: declared range "
                f"[{t['data_offset']}, {t['data_offset'] + n_bytes}) exceeds file size {file_size}"
            )
    return kvs, tensors, data_offset


def read_gguf_tensor_infos(path: Path, *, validate_bounds: bool = False) -> tuple[list[dict], int]:
    """Return the tensor infos (`name`, `dims`, `ggml_type`, absolute `data_offset`) of the GGUF file `path` and its data offset."""
    _kvs, tensors, data_offset = parse_gguf_header_stream(path, validate_bounds=validate_bounds)
    return tensors, data_offset


def read_ple_table_spec(ple_table_path: Path | None = None) -> dict[str, object]:
    """Read PLE table geometry (`head_dim`, `vocab`, `offset`, `total_rows`, etc.) or return the Qwen3.8 default."""
    spec: dict[str, object] = {
        "n_heads": 16,
        "head_dim": 160,
        "heads_per_ngram": 8,
        "eos": 248044,
        "mult": list(DEFAULT_PLE_MULT),
        "vocab": list(DEFAULT_PLE_VOCAB),
        "offset": list(DEFAULT_PLE_OFFSETS),
    }
    shard_rows_sum = 0
    if ple_table_path is not None and Path(ple_table_path).is_file():
        lines = Path(ple_table_path).read_text(encoding="utf-8").splitlines()
        if not lines or lines[0].strip() not in ("qwen4_ple_table 1", "qwen38_ple_table 1"):
            raise ValueError(f"Unsupported PLE table header in {ple_table_path}")
        for raw_line in lines[1:]:
            parts = raw_line.split()
            if not parts:
                continue
            key = parts[0]
            if key in ("n_heads", "head_dim", "heads_per_ngram", "eos"):
                spec[key] = int(parts[1])
            elif key in ("mult", "vocab", "offset"):
                spec[key] = [int(x) for x in parts[1:]]
            elif key == "shard" and len(parts) >= 4:
                shard_rows_sum += int(parts[3])
    head_dim = int(spec["head_dim"])
    if head_dim <= 0 or head_dim % 32 != 0:
        raise ValueError(f"GGUF PLE table requires head_dim to be a positive multiple of 32, got {head_dim}")
    vocab = [int(x) for x in spec["vocab"]]  # type: ignore[union-attr]
    offset = [int(x) for x in spec["offset"]]  # type: ignore[union-attr]
    if not vocab or len(vocab) != len(offset):
        raise ValueError("Invalid PLE vocab/offset metadata")
    unpadded_rows = max(o + v for o, v in zip(offset, vocab, strict=True))
    spec["total_rows"] = unpadded_rows
    spec["padded_rows"] = max(unpadded_rows, shard_rows_sum, ((unpadded_rows + 127) // 128) * 128)
    return spec


def validate_engram_gguf(
    engram_gguf: Path,
    ple_spec: dict[str, object],
    *,
    expected_kind: str | None = None,
) -> tuple[str, str, int, int]:
    """Validate an engram GGUF's tensor name, quantization type, shape, and byte bounds."""
    engram_path = Path(engram_gguf).expanduser()
    if not engram_path.is_file():
        raise FileNotFoundError(f"Missing engram GGUF: {engram_path}")
    _kvs, engram_ts, _data_offset = parse_gguf_header_stream(engram_path, validate_bounds=True)
    if len(engram_ts) != 1 or engram_ts[0]["name"] != "per_layer_token_embd.weight":
        raise ValueError(
            f"{engram_path} must hold only per_layer_token_embd.weight, got {[t['name'] for t in engram_ts]}"
        )
    t0 = engram_ts[0]
    head_dim = int(ple_spec["head_dim"])
    total_rows = int(ple_spec["total_rows"])
    padded_rows = int(ple_spec.get("padded_rows", ((total_rows + 127) // 128) * 128))
    actual_dims = [int(d) for d in t0["dims"]]
    allowed_row_counts = {total_rows, padded_rows}
    if len(actual_dims) != 2 or actual_dims[0] != head_dim or actual_dims[1] not in allowed_row_counts:
        raise ValueError(
            f"Invalid engram tensor shape in {engram_path}: expected [{head_dim}, {total_rows}] "
            f"(or 128-aligned [{head_dim}, {padded_rows}]), got {t0['dims']}"
        )
    eff_rows = actual_dims[1]
    ggml_type = int(t0["ggml_type"])
    if ggml_type == 20:
        engram_dst_name = "Qwen3.8-Flash-Next-engram-IQ4_NL.gguf"
        ple_format = "iq4_nl"
        ple_row_bytes = (head_dim // 32) * 18
    elif ggml_type == 8:
        engram_dst_name = "Qwen3.8-Flash-Next-engram-Q8_0.gguf"
        ple_format = "q8_0"
        ple_row_bytes = (head_dim // 32) * 34
    else:
        raise ValueError(f"Unsupported engram GGUF tensor type {ggml_type} in {engram_path}")
    if expected_kind in ("iq4_nl", "q8_0") and ple_format != expected_kind:
        raise ValueError(f"Engram GGUF {engram_path} has format {ple_format}, but {expected_kind} was requested")
    # The tensor may start past the data section start (rel_offset > 0), so use its own absolute offset.
    engram_tensor_offset = int(t0["data_offset"])
    required_end = engram_tensor_offset + eff_rows * ple_row_bytes
    actual_size = engram_path.stat().st_size
    if required_end > actual_size:
        raise ValueError(
            f"Truncated engram GGUF {engram_path}: required {required_end} bytes for {eff_rows} rows, got {actual_size}"
        )
    ple_spec["eff_rows"] = eff_rows
    return engram_dst_name, ple_format, ple_row_bytes, engram_tensor_offset


def format_gguf_ple_table_lines(
    engram_dst_name: str,
    ple_format: str,
    engram_tensor_offset: int,
    ple_row_bytes: int,
    ple_spec: dict[str, object] | None = None,
) -> list[str]:
    """Format `qwen4_ple_table 1` lines pointing at `engram_dst_name`.

    `engram_tensor_offset` is the absolute file offset of the engram tensor's first row.
    """
    spec = read_ple_table_spec() if ple_spec is None else ple_spec
    mult_str = " ".join(str(x) for x in spec["mult"])  # type: ignore[union-attr]
    vocab_str = " ".join(str(x) for x in spec["vocab"])  # type: ignore[union-attr]
    offset_str = " ".join(str(x) for x in spec["offset"])  # type: ignore[union-attr]
    ple_lines = [
        "qwen4_ple_table 1",
        f"n_heads {spec['n_heads']}",
        f"head_dim {spec['head_dim']}",
        f"heads_per_ngram {spec['heads_per_ngram']}",
        f"eos {spec['eos']}",
        f"format {ple_format}",
        f"mult {mult_str}",
        f"vocab {vocab_str}",
        f"offset {offset_str}",
    ]
    total_ple_rows = int(spec.get("eff_rows", spec["total_rows"]))
    rows_per_shard = max(1, min(DEFAULT_PLE_ROWS_PER_SHARD, (total_ple_rows + 127) // 128))
    if total_ple_rows == DEFAULT_PLE_OFFSETS[-1] + DEFAULT_PLE_VOCAB[-1]:
        rows_per_shard = DEFAULT_PLE_ROWS_PER_SHARD
    cur_row = 0
    for _s_idx in range(128):
        r_cnt = min(rows_per_shard, total_ple_rows - cur_row)
        if r_cnt <= 0:
            break
        byte_off = engram_tensor_offset + cur_row * ple_row_bytes
        ple_lines.append(f"shard {engram_dst_name} {byte_off} {r_cnt}")
        cur_row += r_cnt
    if cur_row < total_ple_rows:
        byte_off = engram_tensor_offset + cur_row * ple_row_bytes
        ple_lines.append(f"shard {engram_dst_name} {byte_off} {total_ple_rows - cur_row}")
    return ple_lines


# Linux copies file ranges in the kernel. Windows has no os.sendfile, and the macOS one only writes to sockets.
USE_SENDFILE = sys.platform.startswith("linux") and hasattr(os, "sendfile")
COPY_CHUNK_BYTES = 64 << 20


def write_all(out_fd: int, data: bytes) -> None:
    """Writes all of `data` to the file descriptor `out_fd`; os.write may write only part of it."""
    view = memoryview(data)
    while view:
        written = os.write(out_fd, view)
        if written <= 0:
            raise RuntimeError(f"os.write returned {written} with {len(view)} bytes left to write")
        view = view[written:]


def append_file_range(out_fd: int, src_path: Path, offset: int, length: int) -> None:
    """Appends `length` bytes of `src_path` starting at `offset` to the file descriptor `out_fd`.

    Uses os.sendfile where it writes to regular files (no user-space copy) and a bounded buffer elsewhere.
    """
    with open(src_path, "rb") as src:
        pos, remaining = offset, length
        if not USE_SENDFILE:
            src.seek(offset)
        while remaining > 0:
            if USE_SENDFILE:
                copied = os.sendfile(out_fd, src.fileno(), pos, min(remaining, 1 << 30))
            else:
                chunk = src.read(min(remaining, COPY_CHUNK_BYTES))
                write_all(out_fd, chunk)
                copied = len(chunk)
            if copied <= 0:
                raise RuntimeError(
                    f"{src_path} ends at byte {pos}, {remaining} bytes short of the range [{offset}, {offset + length})"
                )
            pos += copied
            remaining -= copied


def replace_file(path: Path, write: Callable[[Path], None]) -> None:
    """Write `path` through a temporary file that then replaces it.

    Package files may be hard links into the `--base-pkg` package. Writing them in place would modify that package as well.
    """
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def write_text_replacing(path: Path, text: str) -> None:
    replace_file(path, lambda tmp: tmp.write_text(text))


def save_model_replacing(model: onnx.ModelProto, path: Path) -> None:
    replace_file(path, lambda tmp: onnx.save(model, str(tmp)))


def ensure_unified_dynamic_cache_model(
    model: onnx.ModelProto,
    max_total_sequence_length: int | None = None,
    indexer_state_capacity_attr: int | None = None,
) -> onnx.ModelProto:
    """Convert `model` in place into a unified dynamic-capacity graph with symbolic `kv_capacity` / `state_capacity`."""
    explicit_capacity = max_total_sequence_length is not None
    if max_total_sequence_length is None:
        existing = next((t for t in model.graph.initializer if t.name == "contrib_const_dsa_total_seq"), None)
        max_total_sequence_length = int(numpy_helper.to_array(existing)[0]) if existing else 262152
    if explicit_capacity and indexer_state_capacity_attr is None:
        indexer_state_capacity_attr = max_total_sequence_length // 4 + 1
    for idx, t in enumerate(model.graph.initializer):
        if t.name == "contrib_const_dsa_total_seq":
            model.graph.initializer[idx].CopyFrom(
                numpy_helper.from_array(
                    np.array([max_total_sequence_length], dtype=np.int32), name="contrib_const_dsa_total_seq"
                )
            )
    for vi in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info):
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
            dims = vi.type.tensor_type.shape.dim
            if vi.name in ("past_position_ids", "present_position_ids") and len(dims) == 2:
                dims[1].ClearField("dim_value")
                dims[1].dim_param = "kv_capacity"
            elif vi.name.endswith((".key", ".value")) and len(dims) == 4:
                dims[2].ClearField("dim_value")
                dims[2].dim_param = "kv_capacity"
            elif vi.name.endswith(".index_key") and len(dims) == 3:
                dims[1].ClearField("dim_value")
                dims[1].dim_param = "state_capacity"
    for n in model.graph.node:
        if n.op_type == "PackedSparseAttentionIndexer":
            for a in n.attribute:
                if a.type == onnx.AttributeProto.INT and a.name == "state_capacity":
                    if indexer_state_capacity_attr is not None:
                        a.i = indexer_state_capacity_attr
    set_capacity_metadata(model, max_total_sequence_length, "unified")
    return model


def build_context_tier_model(src_model: onnx.ModelProto, kv_capacity: int, state_capacity: int) -> onnx.ModelProto:
    """Create a fixed-capacity context-tier copy (`model_2k.onnx`, `model_8k.onnx`, `model_64k.onnx`, `model_128k.onnx`)."""
    m_tier = onnx.ModelProto()
    m_tier.CopyFrom(src_model)
    for idx, t in enumerate(m_tier.graph.initializer):
        if t.name == "contrib_const_dsa_total_seq":
            m_tier.graph.initializer[idx].CopyFrom(
                numpy_helper.from_array(np.array([kv_capacity], dtype=np.int32), name="contrib_const_dsa_total_seq")
            )
    for vi in list(m_tier.graph.input) + list(m_tier.graph.output) + list(m_tier.graph.value_info):
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
            dims = vi.type.tensor_type.shape.dim
            if vi.name in ("past_position_ids", "present_position_ids") and len(dims) == 2:
                dims[1].ClearField("dim_param")
                dims[1].dim_value = kv_capacity
            elif vi.name.endswith((".key", ".value")) and len(dims) == 4:
                dims[2].ClearField("dim_param")
                dims[2].dim_value = kv_capacity
            elif vi.name.endswith(".index_key") and len(dims) == 3:
                dims[1].ClearField("dim_param")
                dims[1].dim_value = state_capacity
            else:
                for d in dims:
                    if d.HasField("dim_value"):
                        if d.dim_value in SRC_KV_CAPS:
                            d.dim_value = kv_capacity
                        elif d.dim_value in SRC_STATE_CAPS:
                            d.dim_value = state_capacity
    for n in m_tier.graph.node:
        for a in n.attribute:
            if (
                n.op_type == "PackedSparseAttentionIndexer"
                and a.type == onnx.AttributeProto.INT
                and a.name == "state_capacity"
            ):
                a.i = state_capacity
    set_capacity_metadata(m_tier, kv_capacity, "fixed")
    return m_tier


def set_capacity_metadata(model: onnx.ModelProto, kv_capacity: int, layout: str) -> None:
    props = {p.key: p.value for p in model.metadata_props}
    props["experiment.fixed_kv_capacity"] = str(kv_capacity)
    pos_key = "qwen4.position_config" if "qwen4.position_config" in props else ("qwen38.position_config" if "qwen38.position_config" in props else None)
    if pos_key is not None:
        positions = json.loads(props.pop(pos_key))
        if positions["capacity"] is not None:
            capacity = ContextCapacity(kv_capacity - 8, layout)
            if min(positions["target_rows"], positions["draft_rows"]) < capacity.positional_rows:
                raise ValueError("Requested graph capacity exceeds positional coverage")
            positions["capacity"] = capacity.to_dict()
        props["qwen4.position_config"] = json.dumps(positions, sort_keys=True)
    helper.set_model_props(model, props)


QWEN4_TARGET_BLOCKS_32K = 129
QWEN4_TARGET_BLOCKS_64K = 257
QWEN4_TARGET_BLOCKS_128K = 512
QWEN4_TARGET_BLOCKS_256K = 1024


def qwen4_dflash2_aux_blocks(max_batch_size: int = 1) -> int:
    """Reserved DFlash2 auxiliary blocks `ceil(((B + 1) * 47,185,920 + 122,880 * B) / 7,864,320) = 6B + 7` for `1 <= B <= 64`."""
    if max_batch_size < 1:
        raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size}")
    aux_bytes = (max_batch_size + 1) * 47_185_920 + 122_880 * max_batch_size
    return (aux_bytes + 7_864_320 - 1) // 7_864_320


def qwen4_num_blocks(target_blocks_per_slot: int, max_batch_size: int = 1) -> int:
    """Closed-form `num_blocks(B, L_ctx) = B * ceil(L_ctx / 256) + aux_blocks(B)`."""
    return max_batch_size * target_blocks_per_slot + qwen4_dflash2_aux_blocks(max_batch_size)


GGUF_DFLASH2_RESERVED_BLOCKS = qwen4_dflash2_aux_blocks(1)  # 13
GGUF_MIN_NUM_BLOCKS_32K = 128 + GGUF_DFLASH2_RESERVED_BLOCKS  # 141
GGUF_NUM_BLOCKS_32K = qwen4_num_blocks(QWEN4_TARGET_BLOCKS_32K, 1)  # 142
GGUF_MIN_NUM_BLOCKS_64K = 256 + GGUF_DFLASH2_RESERVED_BLOCKS  # 269
GGUF_NUM_BLOCKS_64K = qwen4_num_blocks(QWEN4_TARGET_BLOCKS_64K, 1)  # 270
GGUF_MIN_NUM_BLOCKS_128K = 512 + GGUF_DFLASH2_RESERVED_BLOCKS  # 525
GGUF_NUM_BLOCKS_128K = qwen4_num_blocks(QWEN4_TARGET_BLOCKS_128K, 1)  # 525
GGUF_MIN_NUM_BLOCKS_256K = 1024 + GGUF_DFLASH2_RESERVED_BLOCKS  # 1037
GGUF_NUM_BLOCKS_256K = qwen4_num_blocks(QWEN4_TARGET_BLOCKS_256K, 1)  # 1037
GGUF_NUM_BLOCKS_256K_B2 = qwen4_num_blocks(QWEN4_TARGET_BLOCKS_256K, 2)  # 2067
GGUF_NUM_BLOCKS_256K_B4 = qwen4_num_blocks(QWEN4_TARGET_BLOCKS_256K, 4)  # 4127
GGUF_NUM_BLOCKS_256K_B8 = qwen4_num_blocks(QWEN4_TARGET_BLOCKS_256K, 8)  # 8247

GGUF_EXPERT_PROFILE_NAME = "expert-profile.bin"
# Bytes that a 16-bit KV cache adds per position over the INT8 one: 12 QSA layers x K and V x 2 heads x 256 channels.
GGUF_FP16_KV_EXTRA_BYTES_PER_TOKEN = 12_288

# `consumer-gpu-32g`: discrete GPUs with more than 25 GiB and at most 34 GiB of device memory (RTX 5090) and at least
# 60 GiB of host memory keep the hottest MoEPacked experts on the device and run the others on the CPU. The budgets were
# measured on an RTX 5090 with 64 GB of host memory.
GGUF_CONSUMER_32G_MIN_TOTAL_DEVICE_MEMORY_BYTES = (25 << 30) + 1
GGUF_CONSUMER_32G_MAX_TOTAL_DEVICE_MEMORY_BYTES = 34 << 30
GGUF_CONSUMER_32G_MIN_EFFECTIVE_HOST_MEMORY_BYTES = 60 << 30
GGUF_CONSUMER_32G_DEVICE_EXPERT_BYTES = 14_495_514_624  # 13.5 GiB
# Device memory kept free after the target session loads, for an INT8 KV cache. A 16-bit KV cache adds its extra bytes
# for all 262,144 positions (3 GiB).
GGUF_CONSUMER_32G_RESERVE_DEVICE_BYTES = 4 << 30

# Opt-in CUDA EP decode kernels that the MoE offload profiles enable for the target model. Each one changes results
# slightly and falls back to the default kernel where its hardware or shape conditions do not hold.
GGUF_OFFLOAD_DECODE_SESSION_OPTIONS: dict[str, str] = {
    # MoEPacked experts that run on the CPU take Q8_0 activations, which also lets prefill run them on the CPU.
    "ep.cuda.moe_packed_cpu_q8_dot": "1",
    # HyperConnectionLowRankMix weights as INT8 with one FP16 scale per 32 rows (568 MiB less device memory).
    "ep.cuda.hyper_connection_hc8": "1",
    # INT8 shared-expert columns in RouterGateUpProj, used by its fused kernel on sm_90 and newer.
    "ep.cuda.router_gate_up_shexp_q8": "1",
    # Thread-block cluster GEMV for 16-bit MatMuls with a constant weight and at most 8 rows (sm_90 and newer).
    "ep.cuda.small_m_cluster_gemv": "1",
}
# MoEPacked expert offload settings of the MoE offload profiles, measured on an RTX 5090 desktop. They decide where and
# when experts move and how the CPU expert pool runs; they approximate nothing.
GGUF_OFFLOAD_RUNTIME_SESSION_OPTIONS: dict[str, str] = {
    # A CPU expert that three to eight rows route to decodes its weights once for all of them.
    "ep.cuda.moe_packed_cpu_wide_rows": "1",
    # Promotions can move hot experts into slots that other layers lend, with the layers' spare host slots pooled.
    "ep.cuda.moe_packed_cross_layer": "1",
    "ep.cuda.moe_packed_slot_policy": "pooled",
    # Up to 32 expert promotions per decode step, 4 per layer (defaults 16 and 2).
    "ep.cuda.moe_packed_promo_max": "32",
    "ep.cuda.moe_packed_promo_per_layer": "4",
    # Reads in the host expert pages ahead of decode, so the CPU experts do not page-fault.
    "ep.cuda.moe_packed_host_vmm_prefault": "1",
    # Idle CPU expert workers spin 10 ms (default 2 ms) and stay awake between decode cycles.
    "ep.cuda.moe_packed_cpu_spin_us": "10000",
    # Prefetches the next dense weights into L2 while the GPU waits for the CPU experts.
    "ep.cuda.moe_packed_l2_prefetch": "1",
    # The CPU expert threads run at THREAD_PRIORITY_HIGHEST on Windows (default normal), so other threads do not preempt
    # them on their cores: decode rounds took 9% less time in an A/B on the RTX 5090 desktop.
    "ep.cuda.moe_packed_cpu_thread_priority": "highest",
}
# The acceptance feedback of the verify rows (`model.qwen4_graph.verify_active_rows_margin`); only applies with MoE
# offload, where every verify row adds cold experts.
GGUF_VERIFY_ACTIVE_ROWS_MARGIN = 1
# Runtime profiles only overlay the target decoder's session options, so the drafter's opt-in kernels go to
# `model.dflash2.session_options`. They change the drafts only, never the verified tokens.
GGUF_DRAFTER_SESSION_OPTIONS: dict[str, str] = {
    "ep.cuda.small_m_cluster_gemv": "1",
    # BF16/INT4 MatMulNBits short GEMM for up to 16 rows (sm_12x).
    "ep.cuda.fpa_intb_short_gemm": "1",
}


def compute_gguf_model_weight_stats(model: onnx.ModelProto) -> dict[str, int]:
    """Compute referenced external weight byte totals (`gguf_bytes`, `non_gguf_bytes`, `moe_bytes`) for `model`."""
    used_inputs = {inp for n in model.graph.node for inp in n.input if inp}
    inits_by_name = {t.name: t for t in model.graph.initializer if t.name in used_inputs}

    moe_slices: set[tuple[str, int, int]] = set()
    for n in model.graph.node:
        if n.op_type == "MoEPacked":
            for wi in n.input[2:5]:
                t = inits_by_name.get(wi)
                if t is not None and t.data_location == TensorProto.EXTERNAL:
                    ext = {e.key: e.value for e in t.external_data}
                    moe_slices.add((ext["location"], int(ext.get("offset", 0)), int(ext["length"])))

    gguf_slices: set[tuple[str, int, int]] = set()
    non_gguf_slices: set[tuple[str, int, int]] = set()
    for t in inits_by_name.values():
        if t.data_location != TensorProto.EXTERNAL:
            continue
        ext = {e.key: e.value for e in t.external_data}
        loc = ext.get("location", "")
        if not loc or loc in ("dflash2.onnx.data", "embedding.onnx.data"):
            continue
        key = (loc, int(ext.get("offset", 0)), int(ext["length"]))
        if loc.endswith(".gguf"):
            gguf_slices.add(key)
        else:
            non_gguf_slices.add(key)

    return {
        "gguf_bytes": sum(ln for _loc, _off, ln in gguf_slices),
        "non_gguf_bytes": sum(ln for _loc, _off, ln in non_gguf_slices),
        "moe_bytes": sum(ln for _loc, _off, ln in moe_slices),
    }


def estimate_gguf_peak_vram_and_thresholds(
    total_weight_bytes: int,
    moe_bytes: int = 0,
    *,
    kv_cache_dtype: str = "int8",
    prefill_chunk_32k: int = 4096,
    prefill_chunk_long: int = 8192,
) -> dict:
    """Estimate peak GPU VRAM (`cudaMemGetInfo` used bytes) and `runtime_profiles` VRAM thresholds for GGUF packages.

    Calibrated against empirical H200 measurements across all three GGUF variants (INT8 KV cache), and adjusted
    for final KV cache element width (`fp16`/`bf16` adds 12,288 bytes/token across 12 QSA layers, ~3.00 GiB at 256K)
    and configured prefill chunk sizes.
    """
    kv_extra_per_token = (
        GGUF_FP16_KV_EXTRA_BYTES_PER_TOKEN if kv_cache_dtype in ("fp16", "bf16", "float16", "bfloat16") else 0
    )
    chunk_32k_extra = max(0, ((prefill_chunk_32k - 4096) * 2_190_000_000) // 4096)
    chunk_long_extra = max(0, ((prefill_chunk_long - 8192) * 2_190_000_000) // 4096)

    peak_32k_bytes = total_weight_bytes + 6_160_000_000 + 33_032 * kv_extra_per_token + chunk_32k_extra
    peak_32k_c8192_bytes = total_weight_bytes + 8_350_000_000 + 33_032 * kv_extra_per_token
    peak_64k_bytes = total_weight_bytes + 6_535_000_000 + 65_800 * kv_extra_per_token + chunk_long_extra
    peak_128k_bytes = total_weight_bytes + 7_720_000_000 + 131_080 * kv_extra_per_token + chunk_long_extra
    peak_256k_bytes = total_weight_bytes + 10_610_000_000 + 262_152 * kv_extra_per_token + chunk_long_extra

    gb = 1_000_000_000
    min_vram_32k = ((peak_32k_bytes + 2 * gb + gb - 1) // gb) * gb
    min_vram_64k = max(min_vram_32k + gb, ((peak_64k_bytes + 2 * gb + gb - 1) // gb) * gb)
    min_vram_128k = max(min_vram_64k + gb, ((peak_128k_bytes + 2 * gb + gb - 1) // gb) * gb)
    min_vram_256k = max(min_vram_128k + 3 * gb, ((peak_256k_bytes + 2_500_000_000 + gb - 1) // gb) * gb)

    return {
        "total_weight_bytes": total_weight_bytes,
        "total_weight_gib": round(total_weight_bytes / 2**30, 3),
        "total_weight_gb": round(total_weight_bytes / 1e9, 3),
        "moe_bytes": moe_bytes,
        "moe_gib": round(moe_bytes / 2**30, 3),
        "kv_cache_dtype": kv_cache_dtype,
        "prefill_chunk_32k": prefill_chunk_32k,
        "prefill_chunk_long": prefill_chunk_long,
        "min_num_blocks_32k": GGUF_MIN_NUM_BLOCKS_32K,
        "min_num_blocks_64k": GGUF_MIN_NUM_BLOCKS_64K,
        "min_num_blocks_128k": GGUF_MIN_NUM_BLOCKS_128K,
        "min_num_blocks_256k": GGUF_MIN_NUM_BLOCKS_256K,
        "num_blocks_32k": GGUF_NUM_BLOCKS_32K,
        "num_blocks_64k": GGUF_NUM_BLOCKS_64K,
        "num_blocks_128k": GGUF_NUM_BLOCKS_128K,
        "num_blocks_256k": GGUF_NUM_BLOCKS_256K,
        "peak_32k_bytes": peak_32k_bytes,
        "peak_32k_gib": round(peak_32k_bytes / 2**30, 3),
        "peak_32k_gb": round(peak_32k_bytes / 1e9, 3),
        "peak_32k_c8192_bytes": peak_32k_c8192_bytes,
        "peak_32k_c8192_gib": round(peak_32k_c8192_bytes / 2**30, 3),
        "peak_32k_c8192_gb": round(peak_32k_c8192_bytes / 1e9, 3),
        "peak_64k_bytes": peak_64k_bytes,
        "peak_64k_gib": round(peak_64k_bytes / 2**30, 3),
        "peak_64k_gb": round(peak_64k_bytes / 1e9, 3),
        "peak_128k_bytes": peak_128k_bytes,
        "peak_128k_gib": round(peak_128k_bytes / 2**30, 3),
        "peak_128k_gb": round(peak_128k_bytes / 1e9, 3),
        "peak_256k_bytes": peak_256k_bytes,
        "peak_256k_gib": round(peak_256k_bytes / 2**30, 3),
        "peak_256k_gb": round(peak_256k_bytes / 1e9, 3),
        "min_vram_32k_bytes": min_vram_32k,
        "min_vram_64k_bytes": min_vram_64k,
        "min_vram_128k_bytes": min_vram_128k,
        "min_vram_256k_bytes": min_vram_256k,
    }


def set_runtime_profiles_popularity_file(profiles: list[dict] | None, popularity_file: str | None) -> None:
    key = "session.moe.offload.popularity_file"
    for profile in profiles or []:
        options = profile.get("overlay", {}).get("model", {}).get("decoder", {}).get("session_options")
        if not isinstance(options, dict) or (key not in options and options.get("session.moe.offload.mode") != "required"):
            continue
        if popularity_file:
            options[key] = popularity_file
        else:
            options.pop(key, None)


def existing_popularity_file(pkg_dir: Path, config: dict, default: str = "expert-profile.bin") -> str | None:
    """Find an existing package-relative popularity file without making an optional asset mandatory."""
    key = "session.moe.offload.popularity_file"
    decoders = [config.get("model", {}).get("decoder", {})] + [
        p.get("overlay", {}).get("model", {}).get("decoder", {}) for p in config.get("runtime_profiles", [])
    ]
    candidates = [d.get("session_options", {}).get(key) for d in decoders] + [default]
    root = pkg_dir.resolve()
    for candidate in candidates:
        if not candidate:
            continue
        name = package_relative_name(candidate, key)
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"{key} must resolve inside {root}")
        if path.is_file():
            return name
    return None


def default_gguf_runtime_profiles(
    total_weight_bytes: int,
    decoder_filename: str | None = "model.onnx",
    *,
    kv_cache_dtype: str = "int8",
    prefill_chunk_32k: int = 4096,
    prefill_chunk_long: int = 8192,
    popularity_file: str | None = GGUF_EXPERT_PROFILE_NAME,
    offload_decoder_filename: str | None = None,
    clean_package: bool = False,
) -> list[dict]:
    """Hardware-matched monotonic `runtime_profiles` sizing `num_blocks` (`256K B = 1..8`, plus `32K`/`64K`/`128K` when `clean_package` is False) and consumer offload tiers.

    `popularity_file` names the package's expert popularity profile, or None when it has none.
    `offload_decoder_filename` names the decoder the offload tiers load; full-VRAM tiers keep `decoder_filename`.
    """
    vram_info = estimate_gguf_peak_vram_and_thresholds(
        total_weight_bytes,
        kv_cache_dtype=kv_cache_dtype,
        prefill_chunk_32k=prefill_chunk_32k,
        prefill_chunk_long=prefill_chunk_long,
    )
    min_32k = vram_info["min_vram_32k_bytes"]
    min_64k = vram_info["min_vram_64k_bytes"]
    min_128k = vram_info["min_vram_128k_bytes"]
    min_256k = vram_info["min_vram_256k_bytes"]

    gb = 1_000_000_000
    is_fp16_kv = kv_cache_dtype in ("fp16", "bf16", "float16", "bfloat16")
    slot_256k_gb = (8 if is_fp16_kv else 5) * gb
    t_256k_b2 = min_256k + (12 if is_fp16_kv else 8) * gb
    t_256k_b4 = t_256k_b2 + 2 * slot_256k_gb
    t_256k_b8 = t_256k_b4 + 4 * slot_256k_gb

    def make_overlay(
        num_blocks: int,
        max_scheduled: int,
        *,
        max_batch_size: int = 1,
        chunk_size: int | None = None,
        session_options: dict[str, str] | None = None,
        decoder_override: str | None = None,
    ) -> dict:
        dec_ov: dict[str, object] = {"session_options": {"session.moe.offload.mode": "disabled"}}
        dec_ov["session_options"].update(session_options or {})
        if decoder_override or decoder_filename:
            dec_ov["filename"] = decoder_override or decoder_filename
        ov: dict[str, object] = {
            "model": {"decoder": dec_ov},
            "engine": {
                "dynamic_batching": {
                    "num_blocks": num_blocks,
                    "max_batch_size": max_batch_size,
                    "max_scheduled_tokens": max_scheduled,
                }
            },
        }
        if chunk_size is not None:
            ov["search"] = {"chunk_size": chunk_size}
        return ov

    eff_offload_decoder = offload_decoder_filename or decoder_filename or "model.onnx"

    def make_offload_overlay(
        device_expert_bytes: str,
        max_scheduled: int,
        *,
        host_expert_bytes: str | None = None,
        chunk_size: int | None = None,
        disable_snapshots: bool = False,
    ) -> dict:
        sopts: dict[str, str] = {
            "session.moe.offload.mode": "required",
            "session.moe.offload.placement": "adaptive",
            "session.moe.offload.cpu_execution": "auto",
            "session.moe.offload.device_expert_bytes": device_expert_bytes,
            "ep.cuda.moe_packed_cpu_q8_dot": "1",
        }
        if popularity_file:
            sopts["session.moe.offload.popularity_file"] = popularity_file
        if host_expert_bytes is not None:
            sopts["session.moe.offload.host_expert_bytes"] = host_expert_bytes
        db: dict[str, object] = {
            "num_blocks": GGUF_NUM_BLOCKS_32K,
            "max_batch_size": 1,
            "max_scheduled_tokens": max_scheduled,
        }
        if disable_snapshots:
            db["max_snapshots"] = 0
        ov: dict[str, object] = {
            "model": {"decoder": {"filename": eff_offload_decoder, "session_options": sopts}},
            "engine": {"dynamic_batching": db},
        }
        if chunk_size is not None:
            ov["search"] = {"chunk_size": chunk_size}
        return ov

    profiles: list[dict] = []
    consumer_specs = (
        (
            "consumer-gpu-16g",
            15032385536,
            21474836479,
            {"minimum_effective_host_memory_bytes": 64424509440},
            make_offload_overlay("10039486054", 4096, chunk_size=4096, disable_snapshots=True),
        ),
        (
            "consumer-gpu-16g-host-48g",
            15032385536,
            21474836479,
            {"maximum_effective_host_memory_bytes": 64424509439},
            make_offload_overlay(
                "10039486054", 4096, host_expert_bytes="17179869184", chunk_size=4096, disable_snapshots=True
            ),
        ),
        (
            "consumer-gpu-24g",
            21474836480,
            26843545600,
            {"minimum_effective_host_memory_bytes": 64424509440},
            make_offload_overlay("11408506880", prefill_chunk_long),
        ),
        (
            "consumer-gpu-24g-host-64g",
            21474836480,
            26843545600,
            {"maximum_effective_host_memory_bytes": 64424509439},
            make_offload_overlay("11408506880", prefill_chunk_long, host_expert_bytes="17179869184"),
        ),
    )
    offload_ceiling = min_256k if clean_package else min_32k
    for prof_id, lo_vram, hi_vram, host_bounds, ov in consumer_specs:
        capped_hi = min(hi_vram, offload_ceiling - 1)
        if lo_vram <= capped_hi:
            elig: dict[str, object] = {
                "minimum_total_device_memory_bytes": lo_vram,
                "maximum_total_device_memory_bytes": capped_hi,
                "is_integrated": False,
            }
            elig.update(host_bounds)
            profiles.append({"id": prof_id, "eligibility": elig, "overlay": ov})

    # A GPU that holds the model at 32K uses gpu-32k instead.
    consumer_max_total = min(GGUF_CONSUMER_32G_MAX_TOTAL_DEVICE_MEMORY_BYTES, min_32k - 1)
    if consumer_max_total >= GGUF_CONSUMER_32G_MIN_TOTAL_DEVICE_MEMORY_BYTES:
        reserve_device_bytes = GGUF_CONSUMER_32G_RESERVE_DEVICE_BYTES
        if not offload_decoder_filename and kv_cache_dtype in ("fp16", "bf16"):
            reserve_device_bytes += 262_144 * GGUF_FP16_KV_EXTRA_BYTES_PER_TOKEN
        offload_options = {
            "session.moe.offload.mode": "required",
            "session.moe.offload.placement": "adaptive",
            "session.moe.offload.cpu_execution": "auto",
            "session.moe.offload.device_expert_bytes": str(GGUF_CONSUMER_32G_DEVICE_EXPERT_BYTES),
            "session.moe.offload.reserve_device_bytes": str(reserve_device_bytes),
        }
        if popularity_file:
            offload_options["session.moe.offload.popularity_file"] = popularity_file
        offload_options.update(GGUF_OFFLOAD_DECODE_SESSION_OPTIONS)
        offload_options.update(GGUF_OFFLOAD_RUNTIME_SESSION_OPTIONS)
        profiles.append(
            {
                "id": "consumer-gpu-32g",
                "eligibility": {
                    "minimum_total_device_memory_bytes": GGUF_CONSUMER_32G_MIN_TOTAL_DEVICE_MEMORY_BYTES,
                    "maximum_total_device_memory_bytes": consumer_max_total,
                    "minimum_effective_host_memory_bytes": GGUF_CONSUMER_32G_MIN_EFFECTIVE_HOST_MEMORY_BYTES,
                    "is_integrated": False,
                },
                "overlay": make_overlay(
                    GGUF_NUM_BLOCKS_256K,
                    prefill_chunk_long,
                    session_options=offload_options,
                    decoder_override=offload_decoder_filename,
                ),
            }
        )

    lower_tier_specs: list[tuple[str, int, int, dict]] = []
    if not clean_package:
        lower_tier_specs.extend(
            [
                (
                    "32k",
                    min_32k,
                    min_64k - 1,
                    make_overlay(GGUF_NUM_BLOCKS_32K, prefill_chunk_32k, chunk_size=prefill_chunk_32k),
                ),
                ("64k", min_64k, min_128k - 1, make_overlay(GGUF_NUM_BLOCKS_64K, prefill_chunk_long)),
                ("128k", min_128k, min_256k - 1, make_overlay(GGUF_NUM_BLOCKS_128K, prefill_chunk_long)),
            ]
        )

    tier_specs: list[tuple[str, int, int | None, dict]] = [
        *lower_tier_specs,
        ("256k", min_256k, t_256k_b2 - 1, make_overlay(GGUF_NUM_BLOCKS_256K, prefill_chunk_long)),
        (
            "256k-b2",
            t_256k_b2,
            t_256k_b4 - 1,
            make_overlay(GGUF_NUM_BLOCKS_256K_B2, prefill_chunk_long, max_batch_size=2),
        ),
        (
            "256k-b4",
            t_256k_b4,
            t_256k_b8 - 1,
            make_overlay(GGUF_NUM_BLOCKS_256K_B4, prefill_chunk_long, max_batch_size=4),
        ),
        ("256k-b8", t_256k_b8, None, make_overlay(GGUF_NUM_BLOCKS_256K_B8, prefill_chunk_long, max_batch_size=8)),
    ]

    discrete_profiles: list[dict] = []
    integrated_profiles: list[dict] = []
    for suffix, lo_mem, hi_mem, ov in tier_specs:
        elig_disc: dict[str, object] = {
            "minimum_total_device_memory_bytes": lo_mem,
            "is_integrated": False,
        }
        elig_int: dict[str, object] = {
            "minimum_total_device_memory_bytes": lo_mem,
            "minimum_free_device_memory_bytes": lo_mem,
            "is_integrated": True,
        }
        if hi_mem is not None:
            elig_disc["maximum_total_device_memory_bytes"] = hi_mem
            elig_int["maximum_free_device_memory_bytes"] = hi_mem
        discrete_profiles.append({"id": f"gpu-{suffix}", "eligibility": elig_disc, "overlay": ov})
        integrated_profiles.append({"id": f"integrated-gpu-{suffix}", "eligibility": elig_int, "overlay": ov})

    return [
        *profiles,
        *discrete_profiles,
        # Unified-memory GPUs report host RAM as total device memory, so their tiers are gated on free device memory.
        # The engine requires minimum_total_device_memory_bytes on every profile; free memory never exceeds total memory.
        *integrated_profiles,
    ]


def estimate_qmoe_peak_vram_and_thresholds(
    x_int4: int,
    y_int3: int,
    z_int2: int,
    *,
    bs4: int = 32,
    bs3: int = 64,
    bs2: int = 64,
    hidden_size: int = 2560,
    inter_size: int = 640,
    num_experts: int = 512,
) -> dict:
    """Estimate peak GPU VRAM (`cudaMemGetInfo` used bytes) and `runtime_profiles` VRAM thresholds for QMoE packages."""
    elements_per_layer = num_experts * (2 * inter_size * hidden_size + hidden_size * inter_size)
    l4_b = elements_per_layer * 4 // 8 + (elements_per_layer // bs4) * 2
    l3_b = elements_per_layer * 3 // 8 + (elements_per_layer // bs3) * 2
    l2_b = elements_per_layer * 2 // 8 + (elements_per_layer // bs2) * 2
    qmoe_bytes = x_int4 * l4_b + y_int3 * l3_b + z_int2 * l2_b

    overhead_128k = 14_220_000_000 if y_int3 > 0 else 13_037_000_000
    if y_int3 > 0 and z_int2 > 0:
        overhead_256k = 16_045_000_000
    elif y_int3 > 0:
        overhead_256k = 17_260_000_000
    else:
        overhead_256k = 15_698_000_000

    peak_128k_bytes = qmoe_bytes + overhead_128k
    peak_256k_bytes = qmoe_bytes + overhead_256k

    gb = 1_000_000_000
    min_vram_128k = ((peak_128k_bytes + 2 * gb + gb - 1) // gb) * gb
    min_vram_256k = max(min_vram_128k + 4 * gb, ((peak_256k_bytes + 2_500_000_000 + gb - 1) // gb) * gb)

    return {
        "qmoe_bytes": qmoe_bytes,
        "qmoe_gib": round(qmoe_bytes / 2**30, 3),
        "peak_128k_bytes": peak_128k_bytes,
        "peak_128k_gib": round(peak_128k_bytes / 2**30, 3),
        "peak_128k_gb": round(peak_128k_bytes / 1e9, 3),
        "peak_256k_bytes": peak_256k_bytes,
        "peak_256k_gib": round(peak_256k_bytes / 2**30, 3),
        "peak_256k_gb": round(peak_256k_bytes / 1e9, 3),
        "min_vram_128k_bytes": min_vram_128k,
        "min_vram_256k_bytes": min_vram_256k,
        "num_blocks_32k": GGUF_NUM_BLOCKS_32K,
        "num_blocks_128k": GGUF_NUM_BLOCKS_128K,
        "num_blocks_256k": GGUF_NUM_BLOCKS_256K,
        "num_blocks_256k_b2": GGUF_NUM_BLOCKS_256K_B2,
        "num_blocks_256k_b4": GGUF_NUM_BLOCKS_256K_B4,
        "num_blocks_256k_b8": GGUF_NUM_BLOCKS_256K_B8,
    }


def default_qmoe_runtime_profiles(
    decoder_filename: str | None = "model.onnx",
    *,
    x_int4: int = 48,
    y_int3: int = 0,
    z_int2: int = 0,
    bs4: int = 32,
    bs3: int = 64,
    bs2: int = 64,
    num_experts: int = 512,
    hidden_size: int = 2560,
    inter_size: int = 640,
    reserved_blocks: int | None = None,
    reserved_blocks_by_batch: dict[int, int] | None = None,
    kv_cache_dtype: str = "int8",
    offload_decoder_filename: str | None = None,
    popularity_file: str | None = "expert-profile.bin",
    clean_package: bool = False,
) -> list[dict]:
    """Hardware-matched monotonic `runtime_profiles` sizing `num_blocks` (`256K B = 1..8`, plus `128K` when `clean_package` is False) and consumer offload tiers."""
    vram_info = estimate_qmoe_peak_vram_and_thresholds(
        x_int4,
        y_int3,
        z_int2,
        bs4=bs4,
        bs3=bs3,
        bs2=bs2,
        num_experts=num_experts,
        hidden_size=hidden_size,
        inter_size=inter_size,
    )
    res_b1 = GGUF_NUM_BLOCKS_32K - 129 if reserved_blocks is None else int(reserved_blocks)
    nb_128k = 512 + res_b1
    nb_256k = 1024 + res_b1
    reservations = reserved_blocks_by_batch or {b: qwen4_dflash2_aux_blocks(b) for b in (1, 2, 4, 8)}
    min_128k = vram_info["min_vram_128k_bytes"]
    min_256k = vram_info["min_vram_256k_bytes"]
    weight_delta = min_128k - 57_000_000_000
    is_fp16_kv = kv_cache_dtype in ("fp16", "bf16", "float16", "bfloat16")
    if is_fp16_kv:
        t_128k = max(1_000_000_000, 65_500_000_000 + weight_delta)
        t_256k = max(t_128k + 1_000_000_000, 73_000_000_000 + weight_delta)
        t_256k_b2 = max(t_256k + 1_000_000_000, 76_000_000_000 + weight_delta)
        t_256k_b4 = max(t_256k_b2 + 1_000_000_000, 93_000_000_000 + weight_delta)
        t_256k_b8 = max(t_256k_b4 + 1_000_000_000, 128_000_000_000 + weight_delta)
    else:
        t_128k = max(1_000_000_000, min_128k)
        t_256k = max(t_128k + 1_000_000_000, min_256k)
        t_256k_b2 = max(t_256k + 1_000_000_000, 68_000_000_000 + weight_delta)
        t_256k_b4 = max(t_256k_b2 + 1_000_000_000, 80_000_000_000 + weight_delta)
        t_256k_b8 = max(t_256k_b4 + 1_000_000_000, 104_000_000_000 + weight_delta)

    eff_offload_decoder = offload_decoder_filename or decoder_filename or "model.onnx"

    def make_gpu_overlay(num_blocks: int, max_batch_size: int) -> dict:
        dec_ov: dict[str, object] = {"session_options": {"session.moe.offload.mode": "disabled"}}
        if decoder_filename:
            dec_ov["filename"] = decoder_filename
        return {
            "model": {"decoder": dec_ov},
            "engine": {
                "dynamic_batching": {
                    "num_blocks": num_blocks,
                    "max_batch_size": max_batch_size,
                    "max_scheduled_tokens": 8192,
                }
            },
        }

    consumer_profiles = [
        {
            "id": "consumer-gpu-16g",
            "eligibility": {
                "minimum_total_device_memory_bytes": 15032385536,
                "maximum_total_device_memory_bytes": 21474836479,
                "minimum_effective_host_memory_bytes": 64424509440,
                "is_integrated": False,
            },
            "overlay": {
                "model": {
                    "decoder": {
                        "filename": eff_offload_decoder,
                        "session_options": {
                            "session.moe.offload.mode": "required",
                            "session.moe.offload.placement": "adaptive",
                            "session.moe.offload.cpu_execution": "auto",
                            "session.moe.offload.device_expert_bytes": "10351538176",
                            "session.moe.offload.popularity_file": popularity_file,
                        },
                    }
                },
                "search": {
                    "chunk_size": 4096,
                },
                "engine": {
                    "dynamic_batching": {
                        "num_blocks": GGUF_NUM_BLOCKS_32K,
                        "max_batch_size": 1,
                        "max_scheduled_tokens": 4096,
                        "max_snapshots": 0,
                    }
                },
            },
        },
        {
            "id": "consumer-gpu-16g-host-48g",
            "eligibility": {
                "minimum_total_device_memory_bytes": 15032385536,
                "maximum_total_device_memory_bytes": 21474836479,
                "maximum_effective_host_memory_bytes": 64424509439,
                "is_integrated": False,
            },
            "overlay": {
                "model": {
                    "decoder": {
                        "filename": eff_offload_decoder,
                        "session_options": {
                            "session.moe.offload.mode": "required",
                            "session.moe.offload.placement": "adaptive",
                            "session.moe.offload.cpu_execution": "auto",
                            "session.moe.offload.device_expert_bytes": "10351538176",
                            "session.moe.offload.host_expert_bytes": "17179869184",
                            "session.moe.offload.popularity_file": popularity_file,
                        },
                    }
                },
                "search": {
                    "chunk_size": 4096,
                },
                "engine": {
                    "dynamic_batching": {
                        "num_blocks": GGUF_NUM_BLOCKS_32K,
                        "max_batch_size": 1,
                        "max_scheduled_tokens": 4096,
                        "max_snapshots": 0,
                    }
                },
            },
        },
        {
            "id": "consumer-gpu-24g",
            "eligibility": {
                "minimum_total_device_memory_bytes": 21474836480,
                "maximum_total_device_memory_bytes": 26843545600,
                "minimum_effective_host_memory_bytes": 68719476736,
                "is_integrated": False,
            },
            "overlay": {
                "model": {
                    "decoder": {
                        "filename": eff_offload_decoder,
                        "session_options": {
                            "session.moe.offload.mode": "required",
                            "session.moe.offload.placement": "adaptive",
                            "session.moe.offload.cpu_execution": "auto",
                            "session.moe.offload.device_expert_bytes": "10351538176",
                            "session.moe.offload.popularity_file": popularity_file,
                        },
                    }
                },
                "engine": {
                    "dynamic_batching": {
                        "num_blocks": GGUF_NUM_BLOCKS_32K,
                        "max_batch_size": 1,
                        "max_scheduled_tokens": 8192,
                    }
                },
            },
        },
        {
            "id": "consumer-gpu-24g-host-64g",
            "eligibility": {
                "minimum_total_device_memory_bytes": 21474836480,
                "maximum_total_device_memory_bytes": 26843545600,
                "maximum_effective_host_memory_bytes": 68719476735,
                "is_integrated": False,
            },
            "overlay": {
                "model": {
                    "decoder": {
                        "filename": eff_offload_decoder,
                        "session_options": {
                            "session.moe.offload.mode": "required",
                            "session.moe.offload.placement": "adaptive",
                            "session.moe.offload.cpu_execution": "auto",
                            "session.moe.offload.device_expert_bytes": "10351538176",
                            "session.moe.offload.host_expert_bytes": "17179869184",
                            "session.moe.offload.popularity_file": popularity_file,
                        },
                    }
                },
                "engine": {
                    "dynamic_batching": {
                        "num_blocks": GGUF_NUM_BLOCKS_32K,
                        "max_batch_size": 1,
                        "max_scheduled_tokens": 8192,
                    }
                },
            },
        },
    ]
    if clean_package:
        consumer_profiles.extend(
            [
                {
                    "id": "consumer-gpu-32g",
                    "eligibility": {
                        "minimum_total_device_memory_bytes": 26843545601,
                        "maximum_total_device_memory_bytes": 36507222016,
                        "minimum_effective_host_memory_bytes": 68719476736,
                        "is_integrated": False,
                    },
                    "overlay": {
                        "model": {
                            "decoder": {
                                "filename": eff_offload_decoder,
                                "session_options": {
                                    "session.moe.offload.mode": "required",
                                    "session.moe.offload.placement": "adaptive",
                                    "session.moe.offload.cpu_execution": "auto",
                                    "session.moe.offload.device_expert_bytes": "19229035520",
                                    "session.moe.offload.popularity_file": popularity_file,
                                },
                            }
                        },
                        "engine": {
                            "dynamic_batching": {
                                "num_blocks": GGUF_NUM_BLOCKS_32K,
                                "max_batch_size": 1,
                                "max_scheduled_tokens": 8192,
                            }
                        },
                    },
                },
                {
                    "id": "consumer-gpu-32g-host-64g",
                    "eligibility": {
                        "minimum_total_device_memory_bytes": 26843545601,
                        "maximum_total_device_memory_bytes": 36507222016,
                        "maximum_effective_host_memory_bytes": 68719476735,
                        "is_integrated": False,
                    },
                    "overlay": {
                        "model": {
                            "decoder": {
                                "filename": eff_offload_decoder,
                                "session_options": {
                                    "session.moe.offload.mode": "required",
                                    "session.moe.offload.placement": "adaptive",
                                    "session.moe.offload.cpu_execution": "auto",
                                    "session.moe.offload.device_expert_bytes": "19229035520",
                                    "session.moe.offload.host_expert_bytes": "17179869184",
                                    "session.moe.offload.popularity_file": popularity_file,
                                },
                            }
                        },
                        "engine": {
                            "dynamic_batching": {
                                "num_blocks": GGUF_NUM_BLOCKS_32K,
                                "max_batch_size": 1,
                                "max_scheduled_tokens": 8192,
                            }
                        },
                    },
                },
            ]
        )
    else:
        consumer_profiles.extend(
            [
                {
                    "id": "consumer-gpu-30g-ram-48g-32k",
                    "eligibility": {
                        "minimum_total_device_memory_bytes": 26843545601,
                        "maximum_total_device_memory_bytes": 32212254720,
                        "maximum_effective_host_memory_bytes": 68719476735,
                        "is_integrated": False,
                    },
                    "overlay": {
                        "model": {
                            "decoder": {
                                "filename": eff_offload_decoder,
                                "session_options": {
                                    "session.moe.offload.mode": "required",
                                    "session.moe.offload.placement": "adaptive",
                                    "session.moe.offload.cpu_execution": "auto",
                                    "session.moe.offload.device_expert_bytes": "18289511424",
                                    "session.moe.offload.host_expert_bytes": "41339060224",
                                    "session.moe.offload.popularity_file": popularity_file,
                                },
                            }
                        },
                        "engine": {
                            "dynamic_batching": {
                                "num_blocks": GGUF_NUM_BLOCKS_32K,
                                "max_batch_size": 1,
                                "max_scheduled_tokens": 8192,
                            }
                        },
                    },
                },
                {
                    "id": "consumer-gpu-30g-ram-48g-32k-full",
                    "eligibility": {
                        "minimum_total_device_memory_bytes": 1,
                        "maximum_total_device_memory_bytes": 2,
                        "is_integrated": False,
                    },
                    "overlay": {
                        "model": {
                            "decoder": {
                                "filename": eff_offload_decoder,
                                "session_options": {
                                    "session.moe.offload.mode": "required",
                                    "session.moe.offload.placement": "adaptive",
                                    "session.moe.offload.cpu_execution": "auto",
                                    "session.moe.offload.device_expert_bytes": "20132659200",
                                    "session.moe.offload.host_expert_bytes": "45097156608",
                                    "session.moe.offload.popularity_file": popularity_file,
                                },
                            }
                        },
                        "engine": {
                            "dynamic_batching": {
                                "num_blocks": GGUF_NUM_BLOCKS_32K,
                                "max_batch_size": 1,
                                "max_scheduled_tokens": 8192,
                            }
                        },
                    },
                },
                {
                    "id": "consumer-gpu-32g",
                    "eligibility": {
                        "minimum_total_device_memory_bytes": 26843545601,
                        "maximum_total_device_memory_bytes": 36507222016,
                        "minimum_effective_host_memory_bytes": 68719476736,
                        "is_integrated": False,
                    },
                    "overlay": {
                        "model": {
                            "decoder": {
                                "filename": eff_offload_decoder,
                                "session_options": {
                                    "session.moe.offload.mode": "required",
                                    "session.moe.offload.placement": "adaptive",
                                    "session.moe.offload.cpu_execution": "auto",
                                    "session.moe.offload.device_expert_bytes": "19229035520",
                                    "session.moe.offload.popularity_file": popularity_file,
                                },
                            }
                        },
                        "engine": {
                            "dynamic_batching": {
                                "num_blocks": GGUF_NUM_BLOCKS_32K,
                                "max_batch_size": 1,
                                "max_scheduled_tokens": 8192,
                            }
                        },
                    },
                },
            ]
        )

    offload_ceiling = t_256k if clean_package else t_128k
    capped_consumer_profiles: list[dict] = []
    for prof in consumer_profiles:
        elig = prof["eligibility"]
        lo_vram = int(elig["minimum_total_device_memory_bytes"])
        capped_hi = min(int(elig["maximum_total_device_memory_bytes"]), offload_ceiling - 1)
        if lo_vram <= capped_hi:
            elig["maximum_total_device_memory_bytes"] = capped_hi
            capped_consumer_profiles.append(prof)

    tier_specs: list[tuple[str, int, int | None, dict]] = []
    if not clean_package:
        tier_specs.append(("128k", t_128k, t_256k - 1, make_gpu_overlay(nb_128k, 1)))
    tier_specs.extend(
        [
            ("256k", t_256k, t_256k_b2 - 1, make_gpu_overlay(nb_256k, 1)),
            ("256k-b2", t_256k_b2, t_256k_b4 - 1, make_gpu_overlay(2048 + reservations[2], 2)),
            ("256k-b4", t_256k_b4, t_256k_b8 - 1, make_gpu_overlay(4096 + reservations[4], 4)),
            ("256k-b8", t_256k_b8, None, make_gpu_overlay(8192 + reservations[8], 8)),
        ]
    )

    discrete_profiles: list[dict] = []
    integrated_profiles: list[dict] = []
    for suffix, lo_mem, hi_mem, ov in tier_specs:
        elig_disc: dict[str, object] = {
            "minimum_total_device_memory_bytes": lo_mem,
            "is_integrated": False,
        }
        elig_int: dict[str, object] = {
            "minimum_total_device_memory_bytes": lo_mem,
            "minimum_free_device_memory_bytes": lo_mem,
            "is_integrated": True,
        }
        if hi_mem is not None:
            elig_disc["maximum_total_device_memory_bytes"] = hi_mem
            elig_int["maximum_free_device_memory_bytes"] = hi_mem
        discrete_profiles.append({"id": f"gpu-{suffix}", "eligibility": elig_disc, "overlay": ov})
        integrated_profiles.append({"id": f"integrated-gpu-{suffix}", "eligibility": elig_int, "overlay": ov})

    result = [
        *capped_consumer_profiles,
        *discrete_profiles,
        *integrated_profiles,
    ]
    for profile in result:
        overlay = profile["overlay"]
        if profile["id"].startswith("consumer-"):
            overlay["engine"]["dynamic_batching"]["num_blocks"] = 129 + res_b1
        if not popularity_file:
            overlay["model"]["decoder"]["session_options"].pop("session.moe.offload.popularity_file", None)
    return result


def load_runtime_profiles_from_json(path: Path) -> list[dict]:
    """Load `runtime_profiles` from a JSON file.

    Accepts either a JSON object containing a `"runtime_profiles"` list (such as a `genai_config.json` or a
    dedicated wrapper JSON file) or a top-level JSON list of runtime profile objects.
    """
    src = Path(path).expanduser()
    if not src.is_file():
        raise FileNotFoundError(f"Runtime profiles JSON file not found: {src}")
    data = json.loads(src.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        if "runtime_profiles" not in data:
            raise ValueError(f"Runtime profiles JSON {src} is missing top-level 'runtime_profiles' key")
        profiles = data["runtime_profiles"]
    elif isinstance(data, list):
        profiles = data
    else:
        raise ValueError(f"Runtime profiles JSON {src} must be a JSON object or array, got {type(data).__name__}")
    if not isinstance(profiles, list):
        raise ValueError(f"'runtime_profiles' in {src} must be a JSON array, got {type(profiles).__name__}")
    seen_ids: set[str] = set()
    validated: list[dict] = []
    for idx, entry in enumerate(profiles):
        if not isinstance(entry, dict):
            raise ValueError(f"runtime_profiles[{idx}] in {src} must be a JSON object")
        prof_id = entry.get("id")
        if not isinstance(prof_id, str) or not prof_id.strip():
            raise ValueError(f"runtime_profiles[{idx}] in {src} is missing a non-empty string 'id'")
        if prof_id in seen_ids:
            raise ValueError(f"Duplicate runtime profile id {prof_id!r} in {src}")
        seen_ids.add(prof_id)
        elig = entry.get("eligibility")
        if not isinstance(elig, dict) or "minimum_total_device_memory_bytes" not in elig:
            raise ValueError(
                f"runtime_profiles[{idx}] ({prof_id!r}) in {src} must have an 'eligibility' object with "
                "'minimum_total_device_memory_bytes'"
            )
        if not isinstance(entry.get("overlay"), dict):
            raise ValueError(f"runtime_profiles[{idx}] ({prof_id!r}) in {src} must have an 'overlay' object")
        validated.append(json.loads(json.dumps(entry)))
    return validated


CLEAN_PACKAGE_REMOVABLE_DIRS: tuple[str, ...] = ("provider",)
CLEAN_PACKAGE_REMOVABLE_FILES: tuple[str, ...] = (
    "bank_metadata.json",
    "qmoe_bank_metadata.json",
    "package_manifest.json",
    "generation_config.json",
)
CLEAN_PACKAGE_REMOVABLE_SUFFIXES: tuple[str, ...] = (".tsv", ".lock")


def is_clean_package_removable_file(filename: str) -> bool:
    """Return True if `filename` is an optional build/cache/lock/HF-generation artifact excluded from clean packages."""
    return filename in CLEAN_PACKAGE_REMOVABLE_FILES or filename.endswith(CLEAN_PACKAGE_REMOVABLE_SUFFIXES)


def apply_clean_package_config(config: dict, *, tactic_cache_dir: Path | None = None) -> dict:
    """Normalize `genai_config.json` `config` in place for a clean runtime-only model package.

    - Clears `model.qwen4_graph.plane_library` to `""` so `qwen4_graph` uses the plane compiled into
      `onnxruntime-genai-cuda` rather than referencing `provider/libqwen4_plane.so`.
    - Sets `ep.cuda.gemm_tactic_cache_to_model = "0"` across `decoder` and `dflash2` sessions so running inference
      does not write `.matmulnbits_fpa_intb.tsv` or `.tsv.lock` sidecar files into the model package directory.
    """
    model_sec = config.setdefault("model", {})
    normalize_qwen4_graph_section(model_sec)
    qwen = model_sec.get("qwen4_graph")
    if isinstance(qwen, dict):
        qwen["plane_library"] = ""

    resolved_cache_dir = str(tactic_cache_dir.resolve()) if tactic_cache_dir is not None else None
    for section in ("decoder", "dflash2"):
        sec = model_sec.get(section)
        if isinstance(sec, dict):
            opts = sec.setdefault("session_options", {})
            opts["ep.cuda.gemm_tactic_cache_to_model"] = "0"
            if resolved_cache_dir is not None:
                opts["ep.cuda.gemm_tactic_cache_dir"] = resolved_cache_dir
    return config


def resolve_runtime_profile_graphs(config: dict, graph_names: set[str]) -> None:
    """Resolve the bundled optional INT8-KV decoder to the base graph when that variant was not emitted."""
    base = config.get("model", {}).get("decoder", {}).get("filename", "model.onnx")
    if "model_int8kv.onnx" not in graph_names and base in graph_names:
        for profile in config.get("runtime_profiles", []):
            decoder = profile.get("overlay", {}).get("model", {}).get("decoder", {})
            if decoder.get("filename") == "model_int8kv.onnx":
                decoder["filename"] = base


def iter_model_tensors(model: onnx.ModelProto):
    """Yield every `TensorProto` of `model`: graph initializers, the values and indices of sparse initializers, and the
    tensors held by node attributes (`Constant` values and the like), descending into every subgraph and function body."""

    def sparse_parts(sparse: onnx.SparseTensorProto):
        yield sparse.values
        yield sparse.indices

    def node_tensors(nodes):
        for node in nodes:
            for attr in node.attribute:
                if attr.HasField("t"):
                    yield attr.t
                yield from attr.tensors
                if attr.HasField("sparse_tensor"):
                    yield from sparse_parts(attr.sparse_tensor)
                for sparse in attr.sparse_tensors:
                    yield from sparse_parts(sparse)
                if attr.HasField("g"):
                    yield from graph_tensors(attr.g)
                for sub in attr.graphs:
                    yield from graph_tensors(sub)

    def graph_tensors(graph: onnx.GraphProto):
        yield from graph.initializer
        for sparse in graph.sparse_initializer:
            yield from sparse_parts(sparse)
        yield from node_tensors(graph.node)

    yield from graph_tensors(model.graph)
    for function in model.functions:
        yield from node_tensors(function.node)


def package_relative_name(name: str, label: str) -> str:
    """Return `name` as a normalized package-relative POSIX path, refusing empty, absolute, drive-qualified or `..` names,
    which could name a file outside the package folder (or, joined to another root, the source file itself)."""
    text = str(name)
    posix = text.replace("\\", "/")
    parts = PurePosixPath(posix).parts
    if not posix or posix.startswith("/") or PureWindowsPath(text).drive or ".." in parts:
        raise ValueError(f"{label} ({name!r}) must be a package-relative path without '..'")
    normalized = PurePosixPath(posix).as_posix()
    if normalized in ("", "."):
        raise ValueError(f"{label} ({name!r}) must name a file inside the package")
    return normalized


def resolve_inside_root(root: Path, rel_path: str, label: str) -> Path:
    root = Path(root).resolve()
    candidate = (root / rel_path).resolve()
    if candidate == root or not candidate.is_relative_to(root):
        raise ValueError(f"{label} ({rel_path!r}) must resolve inside {root}")
    return candidate


_EXTERNAL_TENSOR_ITEMSIZE: dict[int, int] = {
    TensorProto.UINT8: 1,
    TensorProto.INT8: 1,
    TensorProto.BOOL: 1,
    TensorProto.FLOAT8E4M3FN: 1,
    TensorProto.FLOAT8E4M3FNUZ: 1,
    TensorProto.FLOAT8E5M2: 1,
    TensorProto.FLOAT8E5M2FNUZ: 1,
    TensorProto.UINT16: 2,
    TensorProto.INT16: 2,
    TensorProto.FLOAT16: 2,
    TensorProto.BFLOAT16: 2,
    TensorProto.INT32: 4,
    TensorProto.UINT32: 4,
    TensorProto.FLOAT: 4,
    TensorProto.INT64: 8,
    TensorProto.UINT64: 8,
    TensorProto.DOUBLE: 8,
    TensorProto.COMPLEX64: 8,
    TensorProto.COMPLEX128: 16,
}


def model_external_data_files(model: onnx.ModelProto, graph_rel: str) -> dict[str, int | None]:
    """Map each external data file of `model` (stored at package-relative `graph_rel`) to the end of the furthest byte
    range its tensors reference, or `None` when a tensor reads to the end of the file. External locations are resolved
    relative to the graph's own folder, as ONNX Runtime does, and every tensor of the model is visited."""
    graph_dir = PurePosixPath(package_relative_name(graph_rel, "ONNX graph")).parent
    files: dict[str, int | None] = {}
    for tensor in iter_model_tensors(model):
        if tensor.data_location != TensorProto.EXTERNAL:
            continue
        ext = {e.key: e.value for e in tensor.external_data}
        location = ext.get("location", "")
        if not location:
            raise ValueError(f"External tensor {tensor.name!r} of {graph_rel} has no location")
        label = f"external data of {tensor.name!r} in {graph_rel}"
        rel = package_relative_name((graph_dir / package_relative_name(location, label)).as_posix(), label)
        offset = int(ext.get("offset", 0))
        if offset < 0:
            raise ValueError(f"External tensor {tensor.name!r} in {graph_rel} has negative offset {offset}")
        if "length" in ext:
            length = int(ext["length"])
            if length < 0:
                raise ValueError(f"External tensor {tensor.name!r} in {graph_rel} has negative length {length}")
            end = offset + length
        else:
            end = None
        prev = files.get(rel, 0)
        files[rel] = None if prev is None or end is None else max(prev, end)
    return files


def validate_model_external_data(root: Path, model: onnx.ModelProto, graph_rel: str) -> dict[str, int | None]:
    """Verify every external tensor file of `model` resolves inside `root`, exists, and covers all tensor ranges."""
    root = Path(root).resolve()
    files = model_external_data_files(model, graph_rel)
    sizes: dict[str, int] = {}
    for rel, end in files.items():
        path = resolve_inside_root(root, rel, f"external data file {rel!r} of {graph_rel}")
        if not path.is_file():
            raise FileNotFoundError(f"Missing external data file in {root}: {rel}")
        size = path.stat().st_size
        sizes[rel] = size
        if end is not None and end > size:
            raise ValueError(f"External data range for {graph_rel} exceeds {rel} ({end} > {size} bytes)")
    graph_dir = PurePosixPath(package_relative_name(graph_rel, "ONNX graph")).parent
    for tensor in iter_model_tensors(model):
        if tensor.data_location != TensorProto.EXTERNAL:
            continue
        ext = {e.key: e.value for e in tensor.external_data}
        rel = package_relative_name(
            (graph_dir / package_relative_name(ext["location"], tensor.name)).as_posix(), tensor.name
        )
        offset = int(ext.get("offset", 0))
        size = sizes[rel]
        if any(d < 0 for d in tensor.dims):
            raise ValueError(f"External tensor {tensor.name!r} in {graph_rel} has negative dimension")
        itemsize = _EXTERNAL_TENSOR_ITEMSIZE.get(tensor.data_type)
        required = int(np.prod(tensor.dims)) * itemsize if itemsize is not None else 0
        if "length" in ext:
            length = int(ext["length"])
            if itemsize is not None and required > length:
                raise ValueError(
                    f"External tensor {tensor.name!r} in {graph_rel} needs {required} bytes but length is {length}"
                )
        elif offset + required > size:
            raise ValueError(
                f"External tensor {tensor.name!r} in {graph_rel} exceeds {rel} ({offset + required} > {size} bytes)"
            )
        if offset > size:
            raise ValueError(f"External tensor {tensor.name!r} in {graph_rel} starts past end of {rel}")
    return files


def finalize_clean_package_dir(pkg_dir: Path, *, tactic_cache_dir: Path | None = None) -> list[str]:
    """Remove optional build/cache/lock/provider artifacts from `pkg_dir` and normalize `genai_config.json`."""
    removed: list[str] = []
    for dname in CLEAN_PACKAGE_REMOVABLE_DIRS:
        dp = pkg_dir / dname
        if dp.is_symlink() or dp.is_file():
            dp.unlink()
            removed.append(dname)
        elif dp.is_dir():
            shutil.rmtree(dp)
            removed.append(f"{dname}/")

    for entry in sorted(pkg_dir.iterdir()):
        if (entry.is_file() or entry.is_symlink()) and is_clean_package_removable_file(entry.name):
            entry.unlink()
            removed.append(entry.name)

    cfg_path = pkg_dir / "genai_config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        apply_clean_package_config(cfg, tactic_cache_dir=tactic_cache_dir)
        write_text_replacing(cfg_path, json.dumps(cfg, indent=2) + "\n")

    # Clean up unreferenced position_tables.data and any unreferenced bank_metadata tail on model.onnx.data. Every graph
    # of the package counts, in subfolders too, with its external data resolved relative to the graph.
    onnx_files = sorted(p for p in pkg_dir.rglob("*.onnx") if p.is_file())
    if onnx_files:
        referenced_files: set[str] = set()
        max_model_data_end: int | None = 0
        for onnx_p in onnx_files:
            m_proto = onnx.load(str(onnx_p), load_external_data=False)
            for loc, end in model_external_data_files(m_proto, onnx_p.relative_to(pkg_dir).as_posix()).items():
                referenced_files.add(loc)
                if loc == "model.onnx.data" and max_model_data_end is not None:
                    max_model_data_end = None if end is None else max(max_model_data_end, end)
        wp_path = pkg_dir / "weights_pool.txt"
        if wp_path.is_file():
            for ln in wp_path.read_text(encoding="utf-8").splitlines():
                parts = ln.split()
                if len(parts) >= 8 and parts[0] == "pool":
                    referenced_files.add(parts[-1])
                    if parts[-1] == "model.onnx.data" and max_model_data_end is not None:
                        max_model_data_end = max(max_model_data_end, int(parts[3]) + int(parts[4]))
        pos_tbl = pkg_dir / "position_tables.data"
        if (pos_tbl.is_file() or pos_tbl.is_symlink()) and "position_tables.data" not in referenced_files:
            pos_tbl.unlink()
            removed.append("position_tables.data")
        model_data_p = pkg_dir / "model.onnx.data"
        if max_model_data_end and model_data_p.is_file() and not model_data_p.is_symlink():
            st = model_data_p.stat()
            aligned_end = ((max_model_data_end + 4095) // 4096) * 4096
            if st.st_nlink == 1 and st.st_size > aligned_end:
                os.truncate(model_data_p, aligned_end)

    return sorted(removed)
