#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""
Export Inkling-2-Mini EXL3 checkpoints (`sc_3.10bpw`, `sc_3.60bpw`, etc.) with DFlash 2
speculative drafter (`Inkling-2-Mini-DFlash2`) to an ONNX Runtime GenAI model package:

  - Dual target KV graphs sharing all external weights:
      * `model.onnx`: FP16 KV cache (`FLOAT16` `PagedAttention` relative-bias path)
      * `model_int8kv.onnx`: calibrated per-channel INT8 KV cache (`INT8` `PagedAttention`)
    Both target graphs:
      * Unroll 24 physical layers across 48 visits (prelude 0..5, 3 core passes over 6..17, coda 18..23)
      * Read 7-bpw EXL3 attention projections (`wq_du`, `wk_dv`, `wv_dv`, `wr_du`, `gate_attn`, `wo_ud`)
        and 5-bpw EXL3 `unembed` (`lm_head`) directly from hardlinked safetensors shards
      * Read small dense F16 projections (`attn_sink_proj`, `k/v_sconv.weight_proj`, `mlp.gate`)
        directly from safetensors shards via `MatMulPacked` (`packed_type=1`)
      * Repack routed MoE experts (3.0 bpw or 3.5 bpw EXL3) into contiguous `MoEPacked` slabs in
        `exl3_experts.data`, shared across looped visits (`SharedMoEPackedPrimaryRegistry`) and
        eligible for elastic VMM offload up to 256K (`262,144`) context
      * Emit `aux_hidden_states` `[num_tokens, 9216]` tapped at visits `[5, 23, 41]` + final norm `48`

  - Standalone `embedding.onnx` + `embedding.onnx.data` (`Gather` BF16 `[201024, 2304]`):
      * Starts on CPU (`prefault: true`) and is automatically promoted to CUDA by GenAI when
        sufficient GPU memory remains after Engine cache allocation (`>= 3 GiB` free), staying on CPU
        when GPU memory is limited.

  - DFlash 2 drafter (`dflash2.onnx` + `dflash2.onnx.data`):
      * 5-layer sliding-window-2048 block-diffusion drafter (`block_size=8`, `num_draft_tokens=7`,
        `selector_top_k=16`, `mask_token_id=200056`, 2-tap grouped `VarlenCausalConvWithState`)
      * RoPE cache sized to `262,400` positions for full 256K context support
      * Shares the target's 5-bpw EXL3 `lm_head` (`lm_head.trellis`, `lm_head.suh`, `lm_head.svh`)
        via `shared_initializers`
      * Slices candidate logits to `valid_vocab_size = 200058` and applies Inkling's
        `selector_softcap_mode = "after_correction"` (`30.0 * tanh(scores / 30.0)`).

  - `genai_config.json`:
      * Base config: FP16 KV (`model.onnx`), 256K (`262,144`) context (`num_blocks = 1410`)
      * `runtime_profiles`: selects INT8 KV (`model_int8kv.onnx`) and enables elastic MoE offload
        when GPU memory is limited, and FP16 KV (`model.onnx`) when GPU memory is plentiful.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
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
    CONV_TOTAL_CHANNELS,
    PAGED_BLOCK_SIZE,
    STATE_UPDATE_CAPACITY,
    ExternalBlobWriter,
    _shared_init_descriptor,
    align_up,
    link_or_copy_file,
    make_ext_init,
)
from build_package_int4 import (  # noqa: E402
    prepack_int4_mixed_gemm_gpu,
    quantize_int4_block32_mse_gpu,
)
from pytorch_ref import SafetensorsMmap  # noqa: E402

MUL1 = 0x83DCD12D
TRELLIS_DESC = [1, 128, 1, 1, 128, 1, 0]
DTYPES = {
    "F32": (TensorProto.FLOAT, np.dtype("<f4")),
    "F16": (TensorProto.FLOAT16, np.dtype("<f2")),
    "BF16": (TensorProto.BFLOAT16, np.dtype("<u2")),
    "I16": (TensorProto.INT16, np.dtype("<i2")),
    "I32": (TensorProto.INT32, np.dtype("<i4")),
    "U8": (TensorProto.UINT8, np.dtype("<u1")),
}
EXPERT_BLOB = "exl3_experts.data"
SMALL_BLOB = "exl3_small_weights.data"
SMALL_META = "exl3_small_weights_meta.json"
EXPERT_META = "exl3_experts_meta.json"
DEFAULT_CONTEXT_LEN = 262144
DEFAULT_ROPE_MAX_POS = 262400
DEFAULT_NUM_BLOCKS_256K = 1410


def exl3_type(rate: float, experts: bool = False) -> int:
    """ORT packed_type for an EXL3 rate (MoEPacked supports 1..6, 2.5, 3.5; MatMulPacked also 7..8)."""
    if rate in (2.5, 3.5):
        return 120 + int(rate)
    if float(rate).is_integer() and 1 <= rate <= (6 if experts else 8):
        return 110 + int(rate)
    raise ValueError(f"Unsupported EXL3 {'expert ' if experts else ''}bitrate {rate}")


def moe_slab_row_bytes(rate: float, k: int, n: int) -> int:
    """Bytes per output row of an EXL3 MoEPacked slab: trellis, fp16 suh[k] and svh[n], 16-byte aligned."""
    base = int(k * rate / 8)
    side = -(-(2 * k + 2 * n) // n)
    while (n * (base + side)) % 16:
        side += 1
    return base + side


class Exl3Checkpoint:
    """Memory-mapped safetensors reader for an EXL3 sharded checkpoint."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory.resolve()
        self.config = json.loads((self.directory / "config.json").read_text(encoding="utf-8"))
        self.quant = json.loads((self.directory / "quantization_config.json").read_text(encoding="utf-8"))
        index = json.loads((self.directory / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        self.shards = sorted(set(index.values()))
        self.tensors: dict[str, dict[str, Any]] = {}
        for filename in self.shards:
            if Path(filename).name != filename:
                raise ValueError(f"Invalid shard filename {filename}")
            path = self.directory / filename
            size = path.stat().st_size
            with path.open("rb") as f:
                header_len = struct.unpack("<Q", f.read(8))[0]
                if header_len > min(size - 8, 64 * 1024 * 1024):
                    raise ValueError(f"Invalid safetensors header length in {path}")
                header = json.loads(f.read(header_len))
            for name, entry in header.items():
                if name == "__metadata__":
                    continue
                if entry["dtype"] not in DTYPES:
                    raise ValueError(f"{name}: unsupported dtype {entry['dtype']}")
                begin, end = entry["data_offsets"]
                length = math.prod(entry["shape"]) * DTYPES[entry["dtype"]][1].itemsize
                if begin < 0 or end - begin != length or end + 8 + header_len > size:
                    raise ValueError(f"{name}: invalid safetensors offsets or size")
                if index.get(name) != filename:
                    raise ValueError(f"{name}: inconsistent safetensors index")
                self.tensors[name] = {
                    **entry,
                    "filename": filename,
                    "offset": begin + 8 + header_len,
                    "length": length,
                }
        if set(self.tensors) != set(index):
            raise ValueError("Safetensors index names tensors not present in shards")
        self._maps: dict[str, np.memmap] = {}

    def raw(self, name: str) -> np.ndarray:
        t = self.tensors[name]
        if t["filename"] not in self._maps:
            self._maps[t["filename"]] = np.memmap(self.directory / t["filename"], dtype=np.uint8, mode="r")
        return self._maps[t["filename"]][t["offset"] : t["offset"] + t["length"]]

    def read_f32(self, name: str) -> np.ndarray:
        t = self.tensors[name]
        a = np.frombuffer(bytes(self.raw(name)), dtype=DTYPES[t["dtype"]][1]).reshape(t["shape"])
        if t["dtype"] == "BF16":
            return (a.astype(np.uint32) << 16).view(np.float32)
        if t["dtype"] in ("F16", "F32"):
            return a.astype(np.float32)
        raise ValueError(f"{name}: expected floating tensor, got {t['dtype']}")

    def read_i32(self, name: str) -> int:
        t = self.tensors[name]
        a = np.frombuffer(bytes(self.raw(name)), dtype=DTYPES[t["dtype"]][1]).reshape(t["shape"])
        return int(a.item())

    def external(self, source: str, name: str, dtype: int, shape: list[int]) -> TensorProto:
        t = self.tensors[source]
        return make_ext_init(name, t["filename"], t["offset"], t["length"], dtype, shape)

    def exl3_meta(self, source: str) -> tuple[float, int, int]:
        q = self.quant["tensor_storage"].get(source, {})
        if q.get("quant_format") != "exl3":
            raise ValueError(f"{source}: not an EXL3 tensor")
        rate = float(q["bits_per_weight"])
        t = self.tensors[source + ".trellis"]
        kt, nt, width = t["shape"]
        if t["dtype"] != "I16" or width != int(16 * rate):
            raise ValueError(f"{source}: invalid trellis shape/dtype {t['shape']} {t['dtype']}")
        if q.get("mul1_multiplier") != MUL1 or (self.read_i32(source + ".mul1") & 0xFFFFFFFF) != MUL1:
            raise ValueError(f"{source}: unsupported mul1 multiplier")
        k, n = kt * 16, nt * 16
        for suffix, size in ((".suh", k), (".svh", n)):
            s = self.tensors[source + suffix]
            if s["dtype"] != "F16" or s["shape"] != [size]:
                raise ValueError(f"{source + suffix}: expected F16[{size}], got {s['dtype']}{s['shape']}")
        return rate, k, n

    def close(self) -> None:
        self._maps.clear()


def _dequant_exl3_ngram_embed(cp: Exl3Checkpoint, hidden: int, device: torch.device) -> np.ndarray:
    """Dequantize `model.llm.embed.{trellis, signs}` to BF16 uint16 `[vocab, hidden]`."""
    tr_raw = cp.tensors["model.llm.embed.trellis"]
    vocab, row_words = [int(x) for x in tr_raw["shape"]]
    sg = torch.from_numpy(cp.read_f32("model.llm.embed.signs")).to(device)  # [groups, 256]
    groups, group_dim = int(sg.shape[0]), int(sg.shape[1])
    k_bits = (row_words // groups - 1) // 16
    assert row_words == groups * (1 + 16 * k_bits) and groups * group_dim >= hidden

    s = torch.arange(65536, dtype=torch.int64, device=device)
    prod = (s * MUL1) & 0xFFFFFFFF
    bsum = (prod & 255) + ((prod >> 8) & 255) + ((prod >> 16) & 255) + ((prod >> 24) & 255)
    k_inv = float(np.array(0x1EEE, dtype=np.uint16).view(np.float16))
    k_bias = float(np.array(0xC931, dtype=np.uint16).view(np.float16))
    cb = ((1024 + bsum).float() * k_inv + k_bias).to(torch.float16).float()

    def hadamard_256(x: torch.Tensor) -> torch.Tensor:
        y = x.reshape(-1, 256)
        h = 1
        while h < 256:
            y = y.view(-1, 256 // (2 * h), 2, h)
            y = torch.stack((y[:, :, 0] + y[:, :, 1], y[:, :, 0] - y[:, :, 1]), dim=2)
            h *= 2
        return y.reshape(-1, 256) * (256.0**-0.5)

    out_u16 = np.empty((vocab, hidden), dtype=np.uint16)
    tr_mm = np.frombuffer(cp.raw("model.llm.embed.trellis"), dtype=np.int16).reshape(vocab, row_words)
    bit = torch.arange(group_dim, device=device) * k_bits
    words = group_dim * k_bits // 16
    chunk = 4096
    for v0 in range(0, vocab, chunk):
        v1 = min(v0 + chunk, vocab)
        n = v1 - v0
        packed = torch.from_numpy(np.ascontiguousarray(tr_mm[v0:v1])).to(device).view(n * groups, -1)
        scales = packed[:, 0].contiguous().view(torch.float16).float().unsqueeze(1)
        stream = packed[:, 1:].contiguous().view(torch.uint16).to(torch.int64)
        window = stream[:, bit >> 4] | (stream[:, ((bit >> 4) + 1) % words] << 16)
        symbols = (window >> (bit & 15)) & ((1 << k_bits) - 1)
        states = torch.zeros_like(symbols)
        for j in range((15 + k_bits) // k_bits):
            states |= torch.roll(symbols, j, dims=1) << (j * k_bits)
        vals = hadamard_256(cb[states & 0xFFFF] * scales) * sg.repeat(n, 1)
        vals_bf16 = vals.view(n, groups * group_dim)[:, :hidden].to(torch.bfloat16)
        out_u16[v0:v1] = vals_bf16.view(torch.uint16).cpu().numpy()
    return out_u16


def build_embedding_onnx(
    cp: Exl3Checkpoint,
    base_hf_dir: Path | None,
    out_dir: Path,
    hidden: int,
    device: torch.device,
) -> dict[str, Any]:
    """Build standalone `embedding.onnx` + `embedding.onnx.data` (`Gather` BF16)."""
    t0 = time.perf_counter()
    if base_hf_dir is not None and (base_hf_dir / "model-00001-of-00001.safetensors").is_file():
        st = SafetensorsMmap(base_hf_dir / "model-00001-of-00001.safetensors")
        try:
            emb_info = st.header["model.llm.embed.weight"]
            vocab, emb_h = [int(x) for x in emb_info["shape"]]
            assert emb_h == hidden and emb_info["dtype"] == "BF16"
            o0, o1 = emb_info["data_offsets"]
            raw_bytes = bytes(st._mm[st.data_start + o0 : st.data_start + o1])
            source_desc = "base_hf_bf16"
        finally:
            st.close()
    else:
        arr_u16 = _dequant_exl3_ngram_embed(cp, hidden, device)
        vocab = int(arr_u16.shape[0])
        raw_bytes = arr_u16.tobytes()
        source_desc = "exl3_ngram_dequant_bf16"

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
        "inkling2_embedding",
        [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["num_tokens"])],
        [helper.make_tensor_value_info("inputs_embeds", TensorProto.BFLOAT16, ["num_tokens", hidden])],
        [emb_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    onnx.save(model, str(out_dir / "embedding.onnx"))
    print(
        f"  [Embedding] Built embedding.onnx ({source_desc}, [{vocab}, {hidden}] BF16) in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )
    return {"vocab": vocab, "hidden": hidden, "source": source_desc}


def write_or_load_expert_banks(
    cp: Exl3Checkpoint,
    out_dir: Path,
    num_layers: int,
    num_experts: int,
    *,
    skip_experts: bool = False,
) -> dict[int, dict[str, Any]]:
    """Repack 24 physical layers x 128 experts x {gate, up, down} into `exl3_experts.data`."""
    meta_path = out_dir / EXPERT_META
    blob_path = out_dir / EXPERT_BLOB
    if skip_experts and meta_path.is_file() and blob_path.is_file():
        saved = json.loads(meta_path.read_text(encoding="utf-8"))
        banks: dict[int, dict[str, Any]] = {}
        for ip_str, info in saved.items():
            ip = int(ip_str)
            banks[ip] = {}
            for proj in ("gate", "up", "down"):
                d = info[proj]
                banks[ip][proj] = make_ext_init(
                    d["name"], d["data_file"], int(d["offset"]), int(d["length"]), int(d["data_type"]), list(d["shape"])
                )
                banks[ip][f"{proj}_type"] = int(info[f"{proj}_type"])
        print(f"  [Experts] Reused existing {EXPERT_BLOB} ({blob_path.stat().st_size / 2**30:.2f} GiB)", flush=True)
        return banks

    banks = {}
    meta_dump: dict[str, Any] = {}
    pos = 0
    t0 = time.perf_counter()
    with blob_path.open("wb") as fh:
        for ip in range(num_layers):
            bank: dict[str, Any] = {}
            meta_entry: dict[str, Any] = {}
            for proj in ("gate", "up", "down"):
                rates: set[float] = set()
                shape: tuple[int, int] | None = None
                for e in range(num_experts):
                    rate, k, n = cp.exl3_meta(f"model.llm.layers.{ip}.mlp.experts.{e}.{proj}_proj")
                    rates.add(rate)
                    shape = (k, n)
                if len(rates) != 1 or shape is None:
                    raise ValueError(f"Layer {ip} {proj}: mixed expert bitrates {sorted(rates)}")
                rate = rates.pop()
                ptype = exl3_type(rate, experts=True)
                k, n = shape
                row_bytes = moe_slab_row_bytes(rate, k, n)
                trellis_bytes = n * int(k * rate / 8)
                slab = np.zeros((num_experts, n * row_bytes), dtype=np.uint8)
                for e in range(num_experts):
                    src = f"model.llm.layers.{ip}.mlp.experts.{e}.{proj}_proj"
                    slab[e, :trellis_bytes] = cp.raw(src + ".trellis")
                    slab[e, trellis_bytes : trellis_bytes + 2 * k] = cp.raw(src + ".suh")
                    slab[e, trellis_bytes + 2 * k : trellis_bytes + 2 * k + 2 * n] = cp.raw(src + ".svh")
                aligned = align_up(pos)
                if aligned > pos:
                    fh.write(b"\x00" * (aligned - pos))
                fh.write(slab.tobytes())
                pos = aligned + slab.nbytes
                tp = make_ext_init(
                    f"phys.{ip}.moe_{proj}",
                    EXPERT_BLOB,
                    aligned,
                    slab.nbytes,
                    TensorProto.UINT8,
                    [num_experts, n, row_bytes],
                )
                bank[proj] = tp
                bank[f"{proj}_type"] = ptype
                meta_entry[proj] = _shared_init_descriptor(tp)
                meta_entry[f"{proj}_type"] = ptype
            if bank["gate_type"] != bank["up_type"]:
                raise ValueError(f"Layer {ip}: gate_type != up_type")
            banks[ip] = bank
            meta_dump[str(ip)] = meta_entry
            print(
                f"  [Experts] phys layer {ip:2d}/{num_layers - 1}: type={bank['gate_type']}, "
                f"{pos / 2**30:.2f} GiB written ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )
    meta_path.write_text(json.dumps(meta_dump, indent=2) + "\n", encoding="utf-8")
    return banks


def write_or_load_small_weights(
    cp: Exl3Checkpoint,
    out_dir: Path,
    tcfg: dict[str, Any],
    *,
    skip_small_weights: bool = False,
) -> tuple[dict[str, TensorProto], dict[str, tuple[float, int, int]]]:
    """Write `exl3_small_weights.data` and build external initializers for all non-expert target weights."""
    hidden = int(tcfg["hidden_size"])
    num_layers = int(tcfg["num_hidden_layers"])
    local_ids = set(tcfg["local_layer_ids"])
    loop_cfg = tcfg["loop_config"]
    core_start, core_end = int(loop_cfg["core_start"]), int(loop_cfg["core_end"])

    inits: dict[str, TensorProto] = {}
    exl3_proj_info: dict[str, tuple[float, int, int]] = {}

    # Register direct safetensors weights (EXL3 trellis + F16 small matrices)
    def reg_exl3_trellis(onnx_pfx: str, src_pfx: str) -> tuple[float, int, int]:
        rate, k, n = cp.exl3_meta(src_pfx)
        inits[f"{onnx_pfx}.trellis"] = cp.external(
            src_pfx + ".trellis", f"{onnx_pfx}.trellis", TensorProto.UINT8, [n, int(k * rate / 8)]
        )
        exl3_proj_info[onnx_pfx] = (rate, k, n)
        return rate, k, n

    def reg_f16_mat(onnx_name: str, src_key: str) -> None:
        t = cp.tensors[src_key]
        if t["dtype"] != "F16" or len(t["shape"]) != 2:
            raise ValueError(f"{src_key}: expected F16 2D matrix, got {t['dtype']} {t['shape']}")
        n, k = t["shape"]
        inits[onnx_name] = cp.external(src_key, onnx_name, TensorProto.UINT8, [n, k * 2])

    reg_exl3_trellis("lm_head", "model.llm.unembed")
    for ip in range(num_layers):
        lp = f"model.llm.layers.{ip}"
        is_swa = ip in local_ids
        for short, hf_proj in (
            ("wq", "wq_du"),
            ("wk", "wk_dv"),
            ("wv", "wv_dv"),
            ("wr", "wr_du"),
            ("wgate", "gate_attn"),
            ("wo", "wo_ud"),
        ):
            reg_exl3_trellis(f"phys.{ip}.{short}", f"{lp}.attn.{hf_proj}")
        reg_f16_mat(f"phys.{ip}.wsink", f"{lp}.attn.attn_sink_proj.weight")
        reg_f16_mat(f"phys.{ip}.router_w", f"{lp}.mlp.gate.weight")
        if not is_swa:
            reg_f16_mat(f"phys.{ip}.k_conv_proj", f"{lp}.attn.k_sconv.weight_proj")
            reg_f16_mat(f"phys.{ip}.v_conv_proj", f"{lp}.attn.v_sconv.weight_proj")

    meta_path = out_dir / SMALL_META
    blob_path = out_dir / SMALL_BLOB
    if skip_small_weights and meta_path.is_file() and blob_path.is_file():
        for desc in json.loads(meta_path.read_text(encoding="utf-8")):
            inits[desc["name"]] = make_ext_init(
                desc["name"],
                desc["data_file"],
                int(desc["offset"]),
                int(desc["length"]),
                int(desc["data_type"]),
                list(desc["shape"]),
            )
        print(f"  [SmallWeights] Reused existing {SMALL_BLOB} ({blob_path.stat().st_size / 2**20:.1f} MiB)", flush=True)
        return inits, exl3_proj_info

    t0 = time.perf_counter()
    blob = ExternalBlobWriter(out_dir, SMALL_BLOB)
    small_descs: list[dict[str, Any]] = []

    def reg_f32(onnx_name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        if not np.isfinite(a).all():
            raise ValueError(f"{onnx_name}: non-finite values")
        tp = blob.write_f32(a, onnx_name)
        inits[onnx_name] = tp
        small_descs.append(_shared_init_descriptor(tp))

    def reg_bf16(onnx_name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        if not np.isfinite(a).all():
            raise ValueError(f"{onnx_name}: non-finite values")
        tp = blob.write_bf16(a, onnx_name)
        inits[onnx_name] = tp
        small_descs.append(_shared_init_descriptor(tp))

    # EXL3 suh/svh (F32) for lm_head + attention projections
    reg_f32("lm_head.suh", cp.read_f32("model.llm.unembed.suh"))
    reg_f32("lm_head.svh", cp.read_f32("model.llm.unembed.svh"))

    reg_bf16("model.embed_norm.weight", cp.read_f32("model.llm.embed_norm.weight"))
    reg_f32("model.output_res_query.weight", cp.read_f32("model.llm.attn_res.output_query").reshape(1, hidden))
    reg_f32("model.output_norm.weight", cp.read_f32("model.llm.norm.weight").reshape(1, hidden))

    cp_q = cp.read_f32("model.llm.middle_cycle_cross_pass_queries")
    cp_kv = cp.read_f32("model.llm.middle_cycle_cross_pass_kv_queries")

    for ip in range(num_layers):
        lp = f"model.llm.layers.{ip}"
        is_swa = ip in local_ids
        in_core = core_start <= ip < core_end

        for short, hf_proj in (
            ("wq", "wq_du"),
            ("wk", "wk_dv"),
            ("wv", "wv_dv"),
            ("wr", "wr_du"),
            ("wgate", "gate_attn"),
            ("wo", "wo_ud"),
        ):
            reg_f32(f"phys.{ip}.{short}.suh", cp.read_f32(f"{lp}.attn.{hf_proj}.suh"))
            reg_f32(f"phys.{ip}.{short}.svh", cp.read_f32(f"{lp}.attn.{hf_proj}.svh"))

        reg_f32(f"phys.{ip}.router_bias", cp.read_f32(f"{lp}.mlp.gate.bias"))

        if ip > 0:
            aq = cp.read_f32(f"model.llm.attn_res.attn_queries.{ip - 1}").reshape(-1, hidden)
            reg_f32(f"phys.{ip}.attn_res_q", aq)
        mq = cp.read_f32(f"model.llm.attn_res.mlp_queries.{ip}").reshape(1, hidden)
        reg_f32(f"phys.{ip}.ffn_res_q", mq)
        ffn_nw = cp.read_f32(f"{lp}.mlp_norm.weight").reshape(1, hidden)
        reg_f32(f"phys.{ip}.ffn_norm_2d", ffn_nw)
        if in_core:
            reg_f32(f"phys.{ip}.ffn_norm_1d", ffn_nw.reshape(hidden))

        if is_swa:
            anw = cp.read_f32(f"{lp}.attn_norm.weight")
            if ip == 0:
                reg_bf16(f"phys.{ip}.attn_norm_bf16", anw.reshape(hidden))
            else:
                reg_f32(f"phys.{ip}.attn_norm_2d", anw.reshape(1, hidden))
            if in_core:
                reg_f32(f"phys.{ip}.attn_norm_1d", anw.reshape(hidden))
            kw = cp.read_f32(f"{lp}.attn.k_sconv.weight").reshape(-1, 4)
            vw = cp.read_f32(f"{lp}.attn.v_sconv.weight").reshape(-1, 4)
        else:
            qn = cp.read_f32(f"{lp}.q_input_norm.weight").reshape(hidden)
            kn = cp.read_f32(f"{lp}.k_input_norm.weight").reshape(hidden)
            vn = cp.read_f32(f"{lp}.v_input_norm.weight").reshape(hidden)
            reg_f32(f"phys.{ip}.qkv_norm_2d", np.stack([qn, kn, vn], axis=0))
            if in_core:
                reg_f32(f"phys.{ip}.q_norm_1d", qn)
                reg_f32(f"phys.{ip}.k_norm_1d", kn)
                reg_f32(f"phys.{ip}.v_norm_1d", vn)
            # static_w in HF/EXL3 is [4, 1024] newest-to-oldest -> flip(0).T = [1024, 4] oldest-to-newest
            kw = np.ascontiguousarray(cp.read_f32(f"{lp}.attn.k_sconv.static_w")[::-1, :].T)
            vw = np.ascontiguousarray(cp.read_f32(f"{lp}.attn.v_sconv.static_w")[::-1, :].T)

        reg_f32(f"phys.{ip}.kv_conv_w", np.concatenate([kw, vw], axis=0).reshape(-1, 1, 4))
        reg_f32(f"phys.{ip}.attn_post_conv_w", cp.read_f32(f"{lp}.attn_sconv.weight").reshape(-1, 1, 4))
        reg_f32(f"phys.{ip}.ffn_post_conv_w", cp.read_f32(f"{lp}.mlp_sconv.weight").reshape(-1, 1, 4))
        reg_f32(f"phys.{ip}.q_clip_scale", cp.read_f32(f"{lp}.attn.q_l2_clip.scale"))
        reg_f32(f"phys.{ip}.r_clip_scale", cp.read_f32(f"{lp}.attn.rel_l2_clip.scale"))
        reg_f32(f"phys.{ip}.rel_bias", cp.read_f32(f"{lp}.attn.rel_logits_proj.proj"))

        if in_core:
            ci = ip - core_start
            mq4 = np.stack([cp_q[2 * ci], cp_kv[2 * ci], cp_kv[2 * ci + 1], cp_q[2 * ci + 1]], axis=0)
            reg_f32(f"phys.{ip}.loop_msg_q", mq4)
            for c_idx, cn in enumerate(("attn", "k", "v", "mlp")):
                wd = cp.read_f32(f"{lp}.controllers.{cn}.down_weight").T
                wg = cp.read_f32(f"{lp}.controllers.{cn}.gain_weight").T
                wf = cp.read_f32(f"{lp}.controllers.{cn}.forget_weight").T
                reg_bf16(f"phys.{ip}.ctrl.{c_idx}.w_down", wd)
                reg_bf16(f"phys.{ip}.ctrl.{c_idx}.w_gf", np.concatenate([wg, wf], axis=1))

    blob.close()
    meta_path.write_text(json.dumps(small_descs, indent=2) + "\n", encoding="utf-8")
    print(
        f"  [SmallWeights] Wrote {SMALL_BLOB} ({blob_path.stat().st_size / 2**20:.1f} MiB) in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )
    return inits, exl3_proj_info


def build_target_onnx(
    tcfg: dict[str, Any],
    base_inits: dict[str, TensorProto],
    exl3_proj_info: dict[str, tuple[float, int, int]],
    expert_banks: dict[int, dict[str, Any]],
    out_path: Path,
    *,
    kv_mode: str,
    kv_scales: dict[str, Any] | None = None,
) -> list[int]:
    """Emit target ONNX graph (`kv_mode` in {'fp16', 'bf16', 'int8'}) sharing external weights."""
    assert kv_mode in ("fp16", "bf16", "int8")
    use_int8_kv = kv_mode == "int8"
    if use_int8_kv and kv_scales is None:
        raise ValueError("INT8 KV target requires kv_scales")

    eps = float(tcfg["rms_norm_eps"])
    local_ids = set(tcfg["local_layer_ids"])
    num_layers = int(tcfg["num_hidden_layers"])
    is_swa_24 = [i in local_ids for i in range(num_layers)]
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
    unpadded_vocab = int(tcfg["unpadded_vocab_size"])
    hidden = int(tcfg["hidden_size"])
    head_dim = int(tcfg["head_dim"])
    n_heads = int(tcfg["num_attention_heads"])
    n_kv_heads = int(tcfg["num_key_value_heads"])
    n_experts = int(tcfg["n_routed_experts"])
    loop_cfg = tcfg["loop_config"]
    core_start, core_end, n_passes = int(loop_cfg["core_start"]), int(loop_cfg["core_end"]), int(loop_cfg["num_passes"])

    inits: dict[str, TensorProto] = dict(base_inits)
    for bank in expert_banks.values():
        for proj in ("gate", "up", "down"):
            tp = bank[proj]
            inits[tp.name] = tp

    inits["const.dyn_3d_shape"] = numpy_helper.from_array(np.array([-1, 16, 4], dtype=np.int64), "const.dyn_3d_shape")
    inits["const.slice_0"] = numpy_helper.from_array(np.array([0], dtype=np.int64), "const.slice_0")
    inits["const.slice_vocab"] = numpy_helper.from_array(
        np.array([unpadded_vocab], dtype=np.int64), "const.slice_vocab"
    )
    inits["const.axis_1"] = numpy_helper.from_array(np.array([1], dtype=np.int64), "const.axis_1")

    if use_int8_kv:
        assert kv_scales is not None
        ks_list = kv_scales["scales"]["k_scales"]
        vs_list = kv_scales["scales"]["v_scales"]
        if len(ks_list) != 48 or len(vs_list) != 48:
            raise ValueError(f"Expected 48 visit KV scale entries, got {len(ks_list)} / {len(vs_list)}")
        for v in range(48):
            ks_arr = np.asarray(ks_list[v], dtype=np.float32).reshape(n_kv_heads, 1, head_dim)
            vs_arr = np.asarray(vs_list[v], dtype=np.float32).reshape(n_kv_heads, 1, head_dim)
            inits[f"visit.{v}.k_scale"] = numpy_helper.from_array(ks_arr, f"visit.{v}.k_scale")
            inits[f"visit.{v}.v_scale"] = numpy_helper.from_array(vs_arr, f"visit.{v}.v_scale")

    nodes: list[onnx.NodeProto] = []
    swa_visits: list[int] = []
    aux_taps: list[str] = []

    def emit_exl3_mm(
        act: str,
        onnx_pfx: str,
        out_name: str,
        node_name: str,
        *,
        softcap_val: float = 0.0,
        out_dtype: int = 0,
    ) -> None:
        rate, k_in, n_out = exl3_proj_info[onnx_pfx]
        kwargs: dict[str, Any] = {
            "K": k_in,
            "N": n_out,
            "packed_type": exl3_type(rate),
            "trellis_desc": TRELLIS_DESC,
            "activation_type": "softcap" if softcap_val > 0.0 else "none",
        }
        if softcap_val > 0.0:
            kwargs["softcap"] = float(softcap_val)
        if out_dtype != 0:
            kwargs["output_dtype"] = int(out_dtype)
        nodes.append(
            helper.make_node(
                "MatMulPacked",
                [act, f"{onnx_pfx}.trellis", "", f"{onnx_pfx}.suh", f"{onnx_pfx}.svh"],
                [out_name],
                name=node_name,
                domain="com.microsoft",
                **kwargs,
            )
        )

    def emit_f16_mm(
        act: str,
        w_name: str,
        k_in: int,
        n_out: int,
        out_name: str,
        node_name: str,
        *,
        out_dtype: int = 0,
    ) -> None:
        kwargs: dict[str, Any] = {
            "K": k_in,
            "N": n_out,
            "packed_type": 1,  # kGgmlTypeF16
            "activation_type": "none",
        }
        if out_dtype != 0:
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

    # 0. Input embeddings from standalone `embedding.onnx` -> embed_norm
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

    def emit_visit(ip: int, visit: int, cur_in: str, blocks: list[str], msgs: list[str] | None) -> str:
        if visit in (5, 23, 41):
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
                        [raw_ins[j], msgs[j], f"phys.{ip}.ctrl.{j}.w_down", f"phys.{ip}.ctrl.{j}.w_gf", norm_names[j]],
                        [ctrl_outs[j]],
                        name=f"{vp}/ctrl_{j}",
                        domain="com.microsoft",
                        eps=eps,
                    )
                )
            in_q, in_k, in_v = ctrl_outs

        # 2. EXL3 attention projections + F16 sink & dynamic conv tap projections
        q_raw, k_raw, v_raw, kv_cat, r_raw, gate_raw, sink_raw = (
            f"{vp}/q_raw",
            f"{vp}/k_raw",
            f"{vp}/v_raw",
            f"{vp}/kv_raw_cat",
            f"{vp}/r_raw",
            f"{vp}/gate_raw",
            f"{vp}/sink_raw",
        )
        emit_exl3_mm(in_q, f"phys.{ip}.wq", q_raw, f"{vp}/wq/MatMulPacked")
        emit_exl3_mm(in_k, f"phys.{ip}.wk", k_raw, f"{vp}/wk/MatMulPacked")
        emit_exl3_mm(in_v, f"phys.{ip}.wv", v_raw, f"{vp}/wv/MatMulPacked")
        nodes.append(helper.make_node("Concat", [k_raw, v_raw], [kv_cat], name=f"{vp}/kv_cat", axis=-1))
        emit_exl3_mm(in_q, f"phys.{ip}.wr", r_raw, f"{vp}/wr/MatMulPacked")
        emit_exl3_mm(in_q, f"phys.{ip}.wgate", gate_raw, f"{vp}/wgate/MatMulPacked")
        emit_f16_mm(in_q, f"phys.{ip}.wsink", hidden, n_heads, sink_raw, f"{vp}/wsink_mm")

        dyn_arg = ""
        num_dyn = 0
        if not is_swa:
            kd_2d, vd_2d, kvd_2d, kvd_3d = f"{vp}/kd_2d", f"{vp}/vd_2d", f"{vp}/kvd_2d", f"{vp}/kvd_3d"
            emit_f16_mm(in_k, f"phys.{ip}.k_conv_proj", hidden, 32, kd_2d, f"{vp}/kd_mm")
            emit_f16_mm(in_v, f"phys.{ip}.v_conv_proj", hidden, 32, vd_2d, f"{vp}/vd_mm")
            nodes.append(helper.make_node("Concat", [kd_2d, vd_2d], [kvd_2d], name=f"{vp}/kvd_cat", axis=-1))
            nodes.append(
                helper.make_node("Reshape", [kvd_2d, "const.dyn_3d_shape"], [kvd_3d], name=f"{vp}/kvd_reshape")
            )
            dyn_arg = kvd_3d
            num_dyn = 16

        # 3. Fused KV VarlenCausalConvWithState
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

        # 4. Relative-bias PagedAttention (FP16 / BF16 / INT8 KV)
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

        # 5. Output projection + attn_post VarlenCausalConvWithState
        attn_proj = f"{vp}/attn_proj"
        emit_exl3_mm(attn_val, f"phys.{ip}.wo", attn_proj, f"{vp}/wo/MatMulPacked")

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

        # 6. MLP AttnRes + optional LoopControl + EXL3 MoEPacked (SITU + sigmoid) + ffn_post_sconv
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
                    [mix_m, msgs[3], f"phys.{ip}.ctrl.3.w_down", f"phys.{ip}.ctrl.3.w_gf", f"phys.{ip}.ffn_norm_1d"],
                    [cur_m],
                    name=f"{vp}/ctrl_3",
                    domain="com.microsoft",
                    eps=eps,
                )
            )

        router_logits = f"{vp}/router_logits"
        emit_f16_mm(
            cur_m,
            f"phys.{ip}.router_w",
            hidden,
            n_experts,
            router_logits,
            f"{vp}/router_mm",
            out_dtype=int(TensorProto.FLOAT),
        )

        bank = expert_banks[ip]
        moe_out = f"{vp}/moe_out"
        nodes.append(
            helper.make_node(
                "MoEPacked",
                [
                    cur_m,
                    router_logits,
                    bank["gate"].name,
                    bank["up"].name,
                    bank["down"].name,
                    "",
                    "",
                    "",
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
                gate_type=int(bank["gate_type"]),
                up_type=int(bank["up_type"]),
                down_type=int(bank["down_type"]),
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

    # Unroll 48 visits
    cur = "embed.normed"
    blocks_list: list[str] = []
    visit_idx = 0
    for ip in range(core_start):
        cur = emit_visit(ip, visit_idx, cur, blocks_list, None)
        visit_idx += 1

    prelude = cur
    prelude_blocks = list(blocks_list)
    for p_idx in range(n_passes):
        bank_states: list[str] = []
        bank_out: str | None = None
        if p_idx > 0:
            bank_states = list(blocks_list[len(prelude_blocks) + 1 :])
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
                        [f"phys.{ip}.loop_msg_q", "", *bank_states, bank_out],
                        msgs_4,
                        name=f"/loop_p{p_idx}_ip{ip}/msg_mix",
                        domain="com.microsoft",
                        eps=eps,
                    )
                )
            cur = emit_visit(ip, visit_idx, cur, blocks_list, msgs_4)
            visit_idx += 1

    for ip in range(core_end, num_layers):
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

    # Selected LM head (5-bpw EXL3 padded to 201088) with fused tanh softcap -> Slice to unpadded 200058
    nodes.append(
        helper.make_node(
            "Gather", ["final.hidden", "logits_indices"], ["final.selected"], name="/lm_head/Gather", axis=0
        )
    )
    emit_exl3_mm(
        "final.selected",
        "lm_head",
        "logits.padded",
        "/lm_head/MatMulPacked",
        softcap_val=softcap,
        out_dtype=int(TensorProto.FLOAT),
    )
    nodes.append(
        helper.make_node(
            "Slice",
            ["logits.padded", "const.slice_0", "const.slice_vocab", "const.axis_1"],
            ["logits"],
            name="/lm_head/Slice",
        )
    )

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
    kv_elem_type = {
        "fp16": TensorProto.FLOAT16,
        "bf16": TensorProto.BFLOAT16,
        "int8": TensorProto.INT8,
    }[kv_mode]
    for v in range(48):
        for suffix in ("key", "value"):
            graph_inputs.append(
                helper.make_tensor_value_info(
                    f"past_key_values.{v}.{suffix}",
                    kv_elem_type,
                    ["num_blocks", PAGED_BLOCK_SIZE, n_kv_heads, head_dim],
                )
            )
            graph_outputs.append(
                helper.make_tensor_value_info(
                    f"present.{v}.{suffix}", kv_elem_type, ["num_blocks", PAGED_BLOCK_SIZE, n_kv_heads, head_dim]
                )
            )
    for v in range(48):
        graph_inputs.append(
            helper.make_tensor_value_info(
                f"past.{v}.conv", TensorProto.BFLOAT16, ["batch_size", CONV_TOTAL_CHANNELS, 3]
            )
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
    known = {vi.name for vi in graph_inputs} | {o for n in nodes for o in n.output if o} | set(inits)
    missing = used_inits - known
    if missing:
        raise RuntimeError(f"Unbound ONNX tensor inputs in {out_path.name}: {sorted(missing)}")
    kept_inits = [tp for k, tp in inits.items() if k in used_inits]

    graph = helper.make_graph(nodes, f"inkling2_loop_exl3_{kv_mode}kv", graph_inputs, graph_outputs, kept_inits)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
    )
    onnx.save(model, str(out_path))
    print(f"  [Target] Saved {out_path.name} (kv={kv_mode}, {len(nodes)} nodes, {len(kept_inits)} inits)", flush=True)
    return swa_visits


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
    target_layer_ids = [int(x) for x in dfl["target_layer_ids"]]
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
    (only IQ4_XS hybrid CPU decode was validated under capture), as the GGUF DSpark exporter does.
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Inkling-2-Mini EXL3 + DFlash2 ONNX Runtime GenAI package")
    parser.add_argument("--exl3-dir", type=Path, required=True, help="Downloaded EXL3 checkpoint directory")
    parser.add_argument("--dflash2-dir", type=Path, required=True, help="Downloaded Inkling-2-Mini-DFlash2 directory")
    parser.add_argument(
        "--base-hf-dir", type=Path, default=None, help="Optional base HF Inkling-2-Mini dir for lossless BF16 embedding"
    )
    parser.add_argument("--output", type=Path, required=True, help="Destination ONNX package directory")
    parser.add_argument(
        "--kv-scales",
        type=Path,
        required=True,
        help="Path to kv_scales_int8_per_channel.json (the low-VRAM runtime profiles select model_int8kv.onnx)",
    )
    parser.add_argument(
        "--expert-profile", type=Path, default=None, help="Optional expert-profile.bin for elastic offload priors"
    )
    parser.add_argument(
        "--dflash2-quant", choices=("int4", "none"), default="int4", help="Quantization for DFlash2 body weights"
    )
    parser.add_argument(
        "--dflash2-embed-norm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply target embed_norm to DFlash2 inputs_embeds (default: True, required for Inkling-2-Mini-DFlash2)",
    )
    parser.add_argument(
        "--rope-max-positions", type=int, default=DEFAULT_ROPE_MAX_POS, help="DFlash2 RoPE cache length"
    )
    parser.add_argument("--skip-experts", action="store_true", help="Reuse existing exl3_experts.data in --output")
    parser.add_argument(
        "--skip-small-weights", action="store_true", help="Reuse existing exl3_small_weights.data in --output"
    )
    parser.add_argument("--skip-embed", action="store_true", help="Reuse existing embedding.onnx in --output")
    args = parser.parse_args()

    t_start = time.perf_counter()
    out_dir = args.output.resolve()
    input_dirs = {args.exl3_dir.resolve(), args.dflash2_dir.resolve()}
    if args.base_hf_dir is not None:
        input_dirs.add(args.base_hf_dir.resolve())
    if out_dir in input_dirs:
        raise ValueError(f"Output directory {out_dir} overlaps an input directory")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cp = Exl3Checkpoint(args.exl3_dir)
    try:
        tcfg = cp.config["text_config"]
        qc = cp.config["quantization_config"]
        if qc.get("quant_method") != "exl3" or qc.get("codebook") != "mul1":
            raise ValueError(f"Expected EXL3 mul1 checkpoint, got {qc}")

        print(f"=== Exporting Inkling-2-Mini EXL3 ({qc.get('bits')} bpw) + DFlash2 -> {out_dir} ===", flush=True)

        # 1. Hardlink safetensors shards
        for sh in cp.shards:
            link_or_copy_file(cp.directory / sh, out_dir / sh)

        # 2. Standalone embedding.onnx
        if args.skip_embed and (out_dir / "embedding.onnx").is_file() and (out_dir / "embedding.onnx.data").is_file():
            emb_meta = {"source": "reused"}
            print("  [Embedding] Reused existing embedding.onnx + embedding.onnx.data", flush=True)
        else:
            emb_meta = build_embedding_onnx(cp, args.base_hf_dir, out_dir, int(tcfg["hidden_size"]), device)

        # 3. Repack MoE expert slabs
        expert_banks = write_or_load_expert_banks(
            cp,
            out_dir,
            int(tcfg["num_hidden_layers"]),
            int(tcfg["n_routed_experts"]),
            skip_experts=args.skip_experts,
        )
        expert_bytes_total = (out_dir / EXPERT_BLOB).stat().st_size

        # 4. Small weights + EXL3 suh/svh + direct safetensors initializers
        base_inits, exl3_proj_info = write_or_load_small_weights(
            cp, out_dir, tcfg, skip_small_weights=args.skip_small_weights
        )

        # 5. Build FP16-KV target (`model.onnx`)
        swa_visits = build_target_onnx(
            tcfg,
            base_inits,
            exl3_proj_info,
            expert_banks,
            out_dir / "model.onnx",
            kv_mode="fp16",
        )

        # 6. Build INT8-KV target (`model_int8kv.onnx`) selected by the low-VRAM runtime profiles
        kv_scales_obj = json.loads(args.kv_scales.read_text(encoding="utf-8"))
        copy_kv_scales(args.kv_scales, out_dir)
        build_target_onnx(
            tcfg,
            base_inits,
            exl3_proj_info,
            expert_banks,
            out_dir / "model_int8kv.onnx",
            kv_mode="int8",
            kv_scales=kv_scales_obj,
        )

        # 7. Build DFlash 2 drafter (`dflash2.onnx`)
        embed_norm_f32 = cp.read_f32("model.llm.embed_norm.weight")
        dflash2_info = build_dflash2_onnx(
            args.dflash2_dir.resolve(),
            base_inits,
            exl3_proj_info,
            embed_norm_f32,
            int(tcfg["unpadded_vocab_size"]),
            out_dir,
            device,
            rope_max_positions=args.rope_max_positions,
            quant_mode=args.dflash2_quant,
            apply_embed_norm=args.dflash2_embed_norm,
        )

        # 8. Copy tokenizer, chat template, and optional expert-profile.bin
        asset_src = args.base_hf_dir if (args.base_hf_dir is not None and args.base_hf_dir.is_dir()) else cp.directory
        for fname in (
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "chat_template.jinja",
            "generation_config.json",
        ):
            src_f = asset_src / fname
            if not src_f.is_file():
                src_f = cp.directory / fname
            if src_f.is_file():
                if fname == "chat_template.jinja":
                    # Make Inkling's chat_template.jinja compatible with GenAI's minja template parser
                    tpl = src_f.read_text(encoding="utf-8")
                    tpl = tpl.replace("{%- set num = eff | float -%}", "{%- set num = eff -%}")
                    tpl = tpl.replace(
                        '"type": (tool.type if tool.type is defined and tool.type else "function"),',
                        '"type": (tool.type if tool.type is defined and tool.type else "function")',
                    )
                    (out_dir / fname).write_text(tpl, encoding="utf-8")
                else:
                    shutil.copy2(src_f, out_dir / fname)
        if args.expert_profile is not None and args.expert_profile.is_file():
            shutil.copy2(args.expert_profile, out_dir / "expert-profile.bin")

        # 9. Write genai_config.json & package_manifest.json
        shared_lm_inits = [
            _shared_init_descriptor(base_inits["lm_head.trellis"]),
            _shared_init_descriptor(base_inits["lm_head.suh"]),
            _shared_init_descriptor(base_inits["lm_head.svh"]),
        ]
        write_genai_config(
            out_dir,
            tcfg,
            swa_visits,
            dflash2_info,
            shared_lm_inits,
            expert_bytes_total,
            eos_token_id=int(cp.config.get("eos_token_id", 200006)),
        )
        manifest = {
            "format": "inkling2_exl3_dflash2",
            "bits": qc.get("bits"),
            "exl3_dir": str(cp.directory),
            "dflash2_dir": str(args.dflash2_dir.resolve()),
            "embedding": emb_meta,
            "expert_bytes": expert_bytes_total,
            "expert_gate_type": int(expert_banks[0]["gate_type"]),
            "has_fp16_kv": True,
            "has_int8_kv": True,
            "dflash2": dflash2_info,
        }
        (out_dir / "package_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"=== Export complete in {time.perf_counter() - t_start:.1f}s: {out_dir} ===", flush=True)
    finally:
        cp.close()


if __name__ == "__main__":
    main()
