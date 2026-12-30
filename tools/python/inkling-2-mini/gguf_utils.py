#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""GGUF header parser and CPU/CUDA tensor dequantization helpers for Inkling-2-Mini."""

from __future__ import annotations

import mmap
import struct
from pathlib import Path
from typing import Any

import numpy as np
try:
    import torch
except ModuleNotFoundError as exc:  # allows non-PyTorch package/config helpers on ARM64
    if exc.name != "torch":
        raise
    torch = None  # type: ignore[assignment]

# (type_name, block_elems, block_bytes)
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
    41: ("Q1_0", 128, 18),
    42: ("Q2_0", 64, 18),
}

KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)

KVALUES_MXFP4 = np.array(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
    dtype=np.float32,
)


def _ue4m3_table() -> np.ndarray:
    codes = np.arange(256, dtype=np.int32)
    exp = (codes >> 3) & 0xF
    man = (codes & 0x7).astype(np.float32)
    raw = np.where(exp == 0, np.ldexp(man, -9), np.ldexp(1.0 + man / 8.0, exp - 7))
    out = (raw * 0.5).astype(np.float32)
    out[0] = 0.0
    out[0x7F] = 0.0
    out[128:] = out[:128]  # unsigned E4M3 masks bit 7 in ggml_ue4m3_to_fp32 except 0/0x7F
    return out


UE4M3_TABLE = _ue4m3_table()


def parse_gguf_file(path: str | Path, *, max_array_len: int = 128) -> tuple[dict[str, Any], dict[str, dict[str, Any]], int]:
    """Stream-parse a GGUF v2/v3 header and return (metadata, tensors_by_name, data_start)."""
    path = Path(path)
    file_size = path.stat().st_size
    with open(path, "rb") as f:
        magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF" or version not in (2, 3):
            raise ValueError(f"Unsupported GGUF header in {path}: magic={magic!r}, version={version}")

        def read_str() -> str:
            ln = struct.unpack("<Q", f.read(8))[0]
            return f.read(ln).decode("utf-8")

        scalar_fmt = {
            0: "<B",
            1: "<b",
            2: "<H",
            3: "<h",
            4: "<I",
            5: "<i",
            6: "<f",
            7: "<?",
            10: "<Q",
            11: "<q",
            12: "<d",
        }

        def read_val(vtype: int) -> Any:
            if vtype == 8:
                return read_str()
            if vtype == 9:
                atype, alen = struct.unpack("<IQ", f.read(12))
                if alen > max_array_len:
                    if atype in scalar_fmt:
                        f.seek(struct.calcsize(scalar_fmt[atype]) * alen, 1)
                    else:
                        for _ in range(alen):
                            read_val(atype)
                    return f"<array[{alen}]>"
                return [read_val(atype) for _ in range(alen)]
            fmt = scalar_fmt[vtype]
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

        metadata: dict[str, Any] = {}
        for _ in range(n_kv):
            key = read_str()
            vtype = struct.unpack("<I", f.read(4))[0]
            metadata[key] = read_val(vtype)

        alignment = int(metadata.get("general.alignment", 32))
        raw_tensors: list[dict[str, Any]] = []
        for _ in range(n_tensors):
            name = read_str()
            ndims = struct.unpack("<I", f.read(4))[0]
            dims = [int(struct.unpack("<Q", f.read(8))[0]) for _ in range(ndims)]
            ggml_type = int(struct.unpack("<I", f.read(4))[0])
            rel_offset = int(struct.unpack("<Q", f.read(8))[0])
            raw_tensors.append(
                {
                    "name": name,
                    "dims": dims,
                    "ggml_type": ggml_type,
                    "rel_offset": rel_offset,
                }
            )

        pos = f.tell()
        data_start = ((pos + alignment - 1) // alignment) * alignment

    tensors: dict[str, dict[str, Any]] = {}
    for t in raw_tensors:
        gt = t["ggml_type"]
        if gt not in GGML_TYPES:
            raise ValueError(f"Unknown ggml_type={gt} for tensor {t['name']} in {path}")
        tname, blk_elems, blk_bytes = GGML_TYPES[gt]
        dims = t["dims"]
        c_shape = tuple(int(d) for d in reversed(dims))
        cols = dims[0]
        if cols % blk_elems != 0:
            raise ValueError(f"Tensor {t['name']} dim0={cols} not divisible by block_elems={blk_elems}")
        row_bytes = (cols // blk_elems) * blk_bytes
        outer = int(np.prod(dims[1:], dtype=np.int64)) if len(dims) > 1 else 1
        n_bytes = outer * row_bytes
        data_offset = data_start + t["rel_offset"]
        if data_offset + n_bytes > file_size:
            raise ValueError(f"Tensor {t['name']} exceeds file size in {path}")
        onnx_u8_shape = [*c_shape[:-1], row_bytes] if len(c_shape) >= 2 else [row_bytes]
        tensors[t["name"]] = {
            **t,
            "type_name": tname,
            "c_shape": c_shape,
            "row_bytes": row_bytes,
            "n_bytes": n_bytes,
            "data_offset": data_offset,
            "onnx_u8_shape": onnx_u8_shape,
            "path": path,
        }
    return metadata, tensors, data_start


def _unpack_scale_min_k4(scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack 12-byte K-quant scale/min block [N, 12] uint8 -> (sc [N, 8], m [N, 8]) float32."""
    sc_lo = (scales[:, 0:4] & 63).to(torch.int32)
    m_lo = (scales[:, 4:8] & 63).to(torch.int32)
    sc_hi = ((scales[:, 8:12] & 0xF) | ((scales[:, 0:4] >> 6) << 4)).to(torch.int32)
    m_hi = ((scales[:, 8:12] >> 4) | ((scales[:, 4:8] >> 6) << 4)).to(torch.int32)
    sc = torch.cat([sc_lo, sc_hi], dim=1).to(torch.float32)
    m = torch.cat([m_lo, m_hi], dim=1).to(torch.float32)
    return sc, m


def dequant_gguf_bytes_torch(
    raw: bytes | memoryview | np.ndarray,
    ggml_type: int,
    c_shape: tuple[int, ...],
    device: torch.device | str = "cpu",
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Dequantize raw GGUF tensor bytes into `c_shape` on `device` (exact GGML layout)."""
    if torch is None:
        raise RuntimeError("PyTorch is required for GGUF tensor dequantization")
    if out_dtype is None:
        out_dtype = torch.float32
    cols = c_shape[-1] if len(c_shape) > 0 else 1
    rows = int(np.prod(c_shape[:-1], dtype=np.int64)) if len(c_shape) > 1 else 1
    arr_u8 = np.frombuffer(raw, dtype=np.uint8)
    t_u8 = torch.from_numpy(arr_u8.copy()).to(device=device)

    if ggml_type == 0:  # F32
        out = t_u8.view(torch.float32).reshape(c_shape)
        return out.to(out_dtype)
    if ggml_type == 1:  # F16
        out = t_u8.view(torch.float16).reshape(c_shape)
        return out.to(out_dtype)
    if ggml_type == 30:  # BF16
        out = t_u8.view(torch.bfloat16).reshape(c_shape)
        return out.to(out_dtype)

    if ggml_type == 8:  # Q8_0: 32 elems, 34 bytes (fp16 d + 32 int8)
        n_blk = rows * (cols // 32)
        blk = t_u8.reshape(n_blk, 34)
        d = blk[:, 0:2].contiguous().view(torch.float16).to(torch.float32)  # [n_blk, 1]
        qs = blk[:, 2:34].view(torch.int8).to(torch.float32)  # [n_blk, 32]
        return (d * qs).to(out_dtype).reshape(c_shape)

    if ggml_type == 6:  # Q5_0: 32 elems, 22 bytes (fp16 d + 4B qh + 16B qs)
        n_blk = rows * (cols // 32)
        blk = t_u8.reshape(n_blk, 22)
        d = blk[:, 0:2].contiguous().view(torch.float16).to(torch.float32)  # [n_blk, 1]
        qh_u32 = blk[:, 2:6].contiguous().view(torch.int32)  # [n_blk, 1]
        qs = blk[:, 6:22]  # [n_blk, 16]
        j = torch.arange(16, device=t_u8.device, dtype=torch.int32)[None, :]
        qh_lo = ((qh_u32 >> j) & 1) << 4
        qh_hi = ((qh_u32 >> (j + 16)) & 1) << 4
        q_lo = ((qs & 0xF).to(torch.int32) | qh_lo) - 16
        q_hi = ((qs >> 4).to(torch.int32) | qh_hi) - 16
        vals = torch.cat([q_lo, q_hi], dim=1).to(torch.float32) * d
        return vals.to(out_dtype).reshape(c_shape)

    if ggml_type == 20:  # IQ4_NL: 32 elems, 18 bytes (fp16 d + 16B qs)
        n_blk = rows * (cols // 32)
        blk = t_u8.reshape(n_blk, 18)
        d = blk[:, 0:2].contiguous().view(torch.float16).to(torch.float32)
        qs = blk[:, 2:18]
        lut = torch.from_numpy(KVALUES_IQ4NL).to(device=t_u8.device)
        lo = lut[(qs & 0xF).long()]
        hi = lut[(qs >> 4).long()]
        vals = torch.cat([lo, hi], dim=1) * d
        return vals.to(out_dtype).reshape(c_shape)

    if ggml_type == 23:  # IQ4_XS: 256 elems, 136 bytes (fp16 d + uint16 scales_h + 4B scales_l + 128B qs)
        n_blk = rows * (cols // 256)
        blk = t_u8.reshape(n_blk, 136)
        d = blk[:, 0:2].contiguous().view(torch.float16).to(torch.float32)  # [n_blk, 1]
        scales_h = blk[:, 2:4].contiguous().view(torch.uint16).to(torch.int32)  # [n_blk, 1]
        scales_l = blk[:, 4:8]  # [n_blk, 4]
        lut = torch.from_numpy(KVALUES_IQ4NL).to(device=t_u8.device)
        qs = blk[:, 8:136].reshape(n_blk, 8, 16)
        parts = []
        for ib in range(8):
            sc_l = (scales_l[:, ib // 2] >> (4 * (ib & 1))) & 0xF
            sc_h = (scales_h[:, 0] >> (2 * ib)) & 0x3
            ls = (sc_l.to(torch.int32) | (sc_h << 4)) - 32
            dl = d[:, 0:1] * ls.to(torch.float32)[:, None]
            q_ib = qs[:, ib, :]
            vals_ib = torch.cat([lut[(q_ib & 0xF).long()], lut[(q_ib >> 4).long()],], dim=1) * dl
            parts.append(vals_ib)
        return torch.cat(parts, dim=1).to(out_dtype).reshape(c_shape)

    if ggml_type == 12:  # Q4_K: 256 elems, 144 bytes (fp16 d + fp16 dmin + 12B scales + 128B qs)
        n_blk = rows * (cols // 256)
        blk = t_u8.reshape(n_blk, 144)
        dall = blk[:, 0:2].contiguous().view(torch.float16).to(torch.float32)
        dmin = blk[:, 2:4].contiguous().view(torch.float16).to(torch.float32)
        sc, m = _unpack_scale_min_k4(blk[:, 4:16])  # [n_blk, 8]
        qs = blk[:, 16:144].reshape(n_blk, 4, 32)
        parts = []
        for grp in range(4):
            d1 = (dall * sc[:, 2 * grp : 2 * grp + 1])
            m1 = (dmin * m[:, 2 * grp : 2 * grp + 1])
            d2 = (dall * sc[:, 2 * grp + 1 : 2 * grp + 2])
            m2 = (dmin * m[:, 2 * grp + 1 : 2 * grp + 2])
            q = qs[:, grp, :]
            v1 = (q & 0xF).to(torch.float32) * d1 - m1
            v2 = (q >> 4).to(torch.float32) * d2 - m2
            parts.extend([v1, v2])
        return torch.cat(parts, dim=1).to(out_dtype).reshape(c_shape)

    if ggml_type == 13:  # Q5_K: 256 elems, 176 bytes (fp16 d + fp16 dmin + 12B scales + 32B qh + 128B qs)
        n_blk = rows * (cols // 256)
        blk = t_u8.reshape(n_blk, 176)
        dall = blk[:, 0:2].contiguous().view(torch.float16).to(torch.float32)
        dmin = blk[:, 2:4].contiguous().view(torch.float16).to(torch.float32)
        sc, m = _unpack_scale_min_k4(blk[:, 4:16])
        qh = blk[:, 16:48]  # [n_blk, 32]
        qs = blk[:, 48:176].reshape(n_blk, 4, 32)
        parts = []
        for ib in range(8):
            d_sub = dall * sc[:, ib : ib + 1]
            m_sub = dmin * m[:, ib : ib + 1]
            ql = (qs[:, ib // 2, :] >> (4 * (ib & 1))) & 0xF
            qh_bit = ((qh >> ib) & 1) << 4
            q5 = (ql | qh_bit).to(torch.float32)
            parts.append(q5 * d_sub - m_sub)
        return torch.cat(parts, dim=1).to(out_dtype).reshape(c_shape)

    if ggml_type == 14:  # Q6_K: 256 elems, 210 bytes (128B ql + 64B qh + 16B sc + fp16 d)
        n_blk = rows * (cols // 256)
        blk = t_u8.reshape(n_blk, 210)
        ql = blk[:, 0:128].reshape(n_blk, 2, 64)
        qh = blk[:, 128:192].reshape(n_blk, 2, 32)
        sc = blk[:, 192:208].view(torch.int8).to(torch.float32).reshape(n_blk, 2, 8)
        d = blk[:, 208:210].contiguous().view(torch.float16).to(torch.float32)  # [n_blk, 1]
        parts = []
        for n in range(2):
            ql0 = ql[:, n, 0:32]
            ql1 = ql[:, n, 32:64]
            qhn = qh[:, n, 0:32]
            q1 = ((ql0 & 0xF) | (((qhn >> 0) & 3) << 4)).to(torch.int32) - 32
            q2 = ((ql1 & 0xF) | (((qhn >> 2) & 3) << 4)).to(torch.int32) - 32
            q3 = ((ql0 >> 4) | (((qhn >> 4) & 3) << 4)).to(torch.int32) - 32
            q4 = ((ql1 >> 4) | (((qhn >> 6) & 3) << 4)).to(torch.int32) - 32
            for q_sub, sc_base in ((q1, 0), (q2, 2), (q3, 4), (q4, 6)):
                dl_lo = d * sc[:, n, sc_base : sc_base + 1]
                dl_hi = d * sc[:, n, sc_base + 1 : sc_base + 2]
                v = torch.cat(
                    [q_sub[:, 0:16].to(torch.float32) * dl_lo, q_sub[:, 16:32].to(torch.float32) * dl_hi],
                    dim=1,
                )
                parts.append(v)
        return torch.cat(parts, dim=1).to(out_dtype).reshape(c_shape)

    if ggml_type == 40:  # NVFP4: 64 elems, 36 bytes (4B ue4m3 scales + 32B nibbles in 4x8B groups)
        n_blk = rows * (cols // 64)
        blk = t_u8.reshape(n_blk, 36)
        ue_lut = torch.from_numpy(UE4M3_TABLE).to(device=t_u8.device)
        fp4_lut = torch.from_numpy(KVALUES_MXFP4).to(device=t_u8.device)
        d = ue_lut[blk[:, 0:4].long()]  # [n_blk, 4]
        qs = blk[:, 4:36].reshape(n_blk, 4, 8)
        lo = fp4_lut[(qs & 0xF).long()]  # [n_blk, 4, 8]
        hi = fp4_lut[(qs >> 4).long()]  # [n_blk, 4, 8]
        vals = torch.cat([lo, hi], dim=2) * d[:, :, None]  # [n_blk, 4, 16]
        return vals.to(out_dtype).reshape(c_shape)

    raise ValueError(f"Unsupported ggml_type={ggml_type} in dequant_gguf_bytes_torch")


class MmapGgufReader:
    """Zero-copy mmap reader over a GGUF file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.metadata, self.tensors, self.data_start = parse_gguf_file(self.path)
        self._fh = open(self.path, "rb")  # noqa: SIM115
        try:
            self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        except Exception:
            self._fh.close()
            raise

    def __enter__(self) -> MmapGgufReader:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._mm.close()
        self._fh.close()

    def raw_slice(self, name: str) -> bytes:
        ti = self.tensors[name]
        off = ti["data_offset"]
        return self._mm[off : off + ti["n_bytes"]]

    def dequant(
        self,
        name: str,
        device: torch.device | str = "cpu",
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        ti = self.tensors[name]
        return dequant_gguf_bytes_torch(
            self.raw_slice(name),
            ti["ggml_type"],
            ti["c_shape"],
            device=device,
            out_dtype=out_dtype,
        )
