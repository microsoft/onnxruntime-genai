#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Export a native EXL3 Qwen3.8-Flash-Next checkpoint (for example turboderp/Qwen3.8-Flash-Next-exl3) to an
ONNX Runtime GenAI `qwen38_flash_graph` package with the DFlash2 drafter.

A finished GGUF package of `build_package_gguf.py` is the template. It supplies the graph topology, the DFlash2 drafter
weights, the engram PLE table, the RoPE and indexer caches, and the runtime configuration. Every target model weight is
replaced from the EXL3 checkpoint:

  - Routed experts: `MoEPacked` with EXL3 type IDs. Each expert's trellis, `suh`, and `svh` are repacked into one
    contiguous slab (see `docs/PackedWeightFormats.md` in ONNX Runtime) in `exl3_experts.data`.
  - Dense projections and the LM head: EXL3 `MatMulPacked` that read the trellis directly from the linked safetensors
    shards, with `float32(suh)` and `float32(svh)` in `exl3_small_weights.data`. The PLE key and value projections are
    F16 in the checkpoint and use F16 `MatMulPacked`.
  - Token embedding: BF16 `GatherPacked` reading the safetensors shard in place.
  - Small weights (hyper-connections, router, shared expert, GDN gates and convolutions, norms): from the EXL3 F16/BF16
    tensors. The shared expert and the indexer projection are 6 bpw EXL3 tensors and are decoded to dense weights.

The checkpoint stores GDN value heads in HF order, so the GGUF V-head transposes around the GDN projections are
removed. Every regenerated small weight is compared against the template value to catch layout mistakes.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
if str(_THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR.parent))

from build_package import align_up, link_file, make_ext_init
from package_io import compute_gguf_model_weight_stats, default_gguf_runtime_profiles
from package_paths import reject_output_overlap
from qwen38_flash_next.build_package_gguf import (
    SmallWeightBlobWriter,
    _format_pool_entry,
    _read_base_tensor,
    f32_to_bf16_u16,
)

MUL1 = 0x83DCD12D
DTYPES = {
    "F32": (TensorProto.FLOAT, np.dtype("<f4")),
    "F16": (TensorProto.FLOAT16, np.dtype("<f2")),
    "BF16": (TensorProto.BFLOAT16, np.dtype("<u2")),
    "I16": (TensorProto.INT16, np.dtype("<i2")),
    "I32": (TensorProto.INT32, np.dtype("<i4")),
}
TRELLIS_DESC = [1, 128, 1, 1, 128, 1, 0]
COPIED_ASSETS = (
    "chat_template.jinja",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "expert-profile.bin",
    "ple_table.txt",
)
LINKED_ASSETS = ("attn_consts.data", "dflash2.onnx.data")
SMALL_BLOB = "exl3_small_weights.data"
EXPERT_BLOB = "exl3_experts.data"
TEXT = "model.language_model."


def exl3_type(rate: float, experts: bool = False) -> int:
    """ORT packed_type of an EXL3 rate; MoEPacked experts take 1..6, 2.5 and 3.5, dense weights also 7 and 8."""
    if rate in (2.5, 3.5):
        return 120 + int(rate)
    if float(rate).is_integer() and 1 <= rate <= (6 if experts else 8):
        return 110 + int(rate)
    raise ValueError(f"Unsupported EXL3 {'expert ' if experts else ''}bitrate {rate}")


def moe_slab_row_bytes(rate: float, k: int, n: int) -> int:
    """Bytes per output row of an EXL3 MoEPacked slab: trellis, fp16 suh[k] and svh[n], padded to 16 bytes."""
    base = int(k * rate / 8)
    side = -(-(2 * k + 2 * n) // n)
    while (n * (base + side)) % 16:
        side += 1
    return base + side


def fwht_blocks(x: np.ndarray, block: int = 128) -> np.ndarray:
    """Normalized Sylvester Hadamard over consecutive blocks of the last axis."""
    shape = x.shape
    y = x.astype(np.float32, copy=True).reshape(-1, block)
    h = 1
    while h < block:
        y = y.reshape(-1, block // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        h *= 2
    return (y.reshape(-1, block) * np.float32(block**-0.5)).reshape(shape)


def decode_exl3_trellis(codes: np.ndarray, rate: float, k: int, n: int) -> np.ndarray:
    """Decode native EXL3 mul1 trellis words ([k/16, n/16, 16*rate] int16) into the rotated-domain matrix [k, n]."""
    words = np.ascontiguousarray(codes).view(np.uint32).reshape(-1, int(8 * rate))
    ring = np.unpackbits(words.astype(">u4").view(np.uint8).reshape(len(words), -1), axis=1)
    steps = np.full(256, int(rate), dtype=np.int64)
    if rate % 1:
        steps[1::2] += 1
    ends = np.cumsum(steps)
    positions = (ends[:, None] - 16 + np.arange(16)) % int(256 * rate)
    weights = (1 << np.arange(15, -1, -1)).astype(np.uint32)
    state = np.zeros((len(words), 256), dtype=np.uint32)
    for bit in range(16):
        state += ring[:, positions[:, bit]].astype(np.uint32) * weights[bit]
    product = (state.astype(np.uint64) * np.uint64(MUL1)) & np.uint64(0xFFFFFFFF)
    byte_sum = sum((product >> np.uint64(s)) & np.uint64(255) for s in (0, 8, 16, 24))
    inv = float(np.array(0x1EEE, dtype=np.uint16).view(np.float16))
    bias = float(np.array(0xC931, dtype=np.uint16).view(np.float16))
    values = ((1024 + byte_sum).astype(np.float64) * inv + bias).astype(np.float16).astype(np.float32)
    p = np.arange(256)
    lane, j = p // 8, p % 8
    col = (lane % 4) * 2 + (j & 1) + 8 * ((j >> 1) & 1)
    row = lane // 4 + 8 * ((j >> 2) & 1)
    tiles = np.empty_like(values)
    tiles[:, col * 16 + row] = values
    return tiles.reshape(k // 16, n // 16, 16, 16).transpose(0, 2, 1, 3).reshape(k, n)


class Exl3Checkpoint:
    """Safetensors header index of an EXL3 checkpoint; reads tensors without loading whole shards."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        self.quant = json.loads((directory / "quantization_config.json").read_text(encoding="utf-8"))
        index = json.loads((directory / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        self.shards = sorted(set(index.values()))
        self.tensors: dict[str, dict[str, Any]] = {}
        for filename in self.shards:
            if Path(filename).name != filename:
                raise ValueError(f"Invalid shard filename {filename}")
            path = directory / filename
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
                self.tensors[name] = {**entry, "filename": filename, "offset": begin + 8 + header_len, "length": length}
        if set(self.tensors) != set(index):
            raise ValueError("Safetensors index names tensors that the shards do not contain")
        self._maps: dict[str, np.memmap] = {}

    def raw(self, name: str) -> np.ndarray:
        t = self.tensors[name]
        if t["filename"] not in self._maps:
            self._maps[t["filename"]] = np.memmap(self.directory / t["filename"], dtype=np.uint8, mode="r")
        return self._maps[t["filename"]][t["offset"] : t["offset"] + t["length"]]

    def read(self, name: str) -> np.ndarray:
        """Tensor as float32 (F16/BF16/F32) or its integer dtype."""
        t = self.tensors[name]
        a = np.frombuffer(bytes(self.raw(name)), dtype=DTYPES[t["dtype"]][1]).reshape(t["shape"])
        if t["dtype"] == "BF16":
            return (a.astype(np.uint32) << 16).view(np.float32)
        if t["dtype"] in ("F16", "F32"):
            return a.astype(np.float32)
        return a

    def external(self, source: str, name: str, dtype: int, shape: list[int]) -> TensorProto:
        t = self.tensors[source]
        return make_ext_init(name, t["filename"], t["offset"], t["length"], dtype, shape)

    def exl3(self, source: str) -> tuple[float, int, int]:
        """Validated (rate, k, n) of an EXL3 linear tensor group."""
        q = self.quant["tensor_storage"].get(source, {})
        if q.get("quant_format") != "exl3":
            raise ValueError(f"{source}: not an EXL3 tensor")
        rate = float(q["bits_per_weight"])
        t = self.tensors[source + ".trellis"]
        kt, nt, width = t["shape"]
        if t["dtype"] != "I16" or width != int(16 * rate):
            raise ValueError(f"{source}: invalid trellis shape or dtype")
        if q.get("mul1_multiplier") != MUL1 or (int(self.read(source + ".mul1")) & 0xFFFFFFFF) != MUL1:
            raise ValueError(f"{source}: unsupported mul1 multiplier")
        k, n = kt * 16, nt * 16
        for suffix, size in ((".suh", k), (".svh", n)):
            s = self.tensors[source + suffix]
            if s["dtype"] != "F16" or s["shape"] != [size]:
                raise ValueError(f"{source + suffix}: expected F16[{size}]")
        return rate, k, n

    def dequant(self, source: str) -> np.ndarray:
        """Effective dense matrix W [k, n] of an EXL3 linear (y = x @ W)."""
        rate, k, n = self.exl3(source)
        w = decode_exl3_trellis(np.asarray(self.raw(source + ".trellis")), rate, k, n)
        suh = self.read(source + ".suh")
        svh = self.read(source + ".svh")
        left_w = suh[:, None] * fwht_blocks(w.T).T
        return fwht_blocks(left_w) * svh[None, :]


def validate_checkpoint(cp: Exl3Checkpoint) -> None:
    tc = cp.config.get("text_config", cp.config)
    expected = {
        "hidden_size": 2560, "num_hidden_layers": 48, "num_experts": 512, "num_experts_per_tok": 10,
        "moe_intermediate_size": 640, "shared_expert_intermediate_size": 640, "vocab_size": 248320,
        "full_attention_interval": 4, "linear_num_key_heads": 16, "linear_num_value_heads": 48,
        "linear_key_head_dim": 128, "linear_value_head_dim": 128, "head_dim": 256, "hc_count": 4, "hc_lowrank": 320,
    }
    for key, value in expected.items():
        if tc.get(key) != value:
            raise ValueError(f"Unsupported checkpoint {key}={tc.get(key)}, expected {value}")
    qc = cp.config.get("quantization_config", {})
    if qc.get("quant_method") != "exl3" or qc.get("codebook") != "mul1":
        raise ValueError("This exporter supports EXL3 mul1 checkpoints only")


class SmallWeights:
    """Regenerates template small weights from the checkpoint and checks them against the template values."""

    def __init__(self, cp: Exl3Checkpoint, base_pkg: Path) -> None:
        self.cp = cp
        self.base_pkg = base_pkg
        self.merged_lid = {1: 0, **{lid * 2 + 2: lid for lid in range(1, 48)}}
        self.errors: dict[str, float] = {}
        self._dense: dict[str, np.ndarray] = {}

    def _hf(self, name: str) -> np.ndarray:
        return self.cp.read(TEXT + name).astype(np.float32)

    def _lin(self, name: str) -> np.ndarray:
        if name not in self._dense:
            self._dense[name] = self.cp.dequant(TEXT + name)
        return self._dense[name]

    def value(self, name: str) -> np.ndarray | None:
        """float32 value of template initializer `name`, or None when it is not a checkpoint weight."""
        m = re.match(r"^merged_proj\.(\d+)\.weight_t$", name)
        if m:
            lid = self.merged_lid[int(m.group(1))]
            p = f"layers.{lid}.mlp."
            return np.concatenate(
                [self._hf(p + "gate.weight").T, self._lin(p + "shared_expert.gate_proj"),
                 self._lin(p + "shared_expert.up_proj")], axis=1)
        m = re.match(r"^model\.layers\.(\d+)\.(.+)$", name)
        if m:
            lid, rest = int(m.group(1)), m.group(2)
            p = f"layers.{lid}."
            m_hc = re.match(r"^(attn|mlp)_hyper_connection\.(input_mix_weight_down|input_mix_weight_up|block_inject_weight)"
                            r"\.weight_t(\..*)?$", rest)
            if m_hc:
                return self._hf(f"{p}{m_hc.group(1)}_hyper_connection.{m_hc.group(2)}.weight").T
            if rest in ("linear_attn.alpha.weight_t.f32", "linear_attn.beta.weight_t.f32",
                        "self_attn.indexer_qk.weight_t.f32"):
                rest = rest.removesuffix(".f32")
            table = {
                "mlp.shared_expert.down_proj.weight_t": lambda: self._lin(p + "mlp.shared_expert.down_proj"),
                "mlp.shared_expert_gate.weight_t": lambda: self._hf(p + "mlp.shared_expert_gate.weight").reshape(-1, 1),
                "linear_attn.conv1d.weight": lambda: self._hf(p + "linear_attn.conv1d.weight"),
                "linear_attn.norm.weight": lambda: self._hf(p + "linear_attn.norm.weight"),
                "linear_attn.alpha.weight_t": lambda: self._hf(p + "linear_attn.in_proj_a.weight").T,
                "linear_attn.beta.weight_t": lambda: self._hf(p + "linear_attn.in_proj_b.weight").T,
                "self_attn.indexer_qk.weight_t": lambda: self._lin(p + "self_attn.indexer.index_qk_proj"),
                "ple.conv1d.weight": lambda: self._hf(p + "ple.conv1d.weight"),
                "linear_attn.A_log.f32": lambda: self._hf(p + "linear_attn.A_log"),
                "linear_attn.dt_bias.f32": lambda: self._hf(p + "linear_attn.dt_bias"),
            }
            if rest in table:
                return table[rest]()
            return None
        m = re.match(r"^model\.hyper_connection_mixer\.(input_mix_weight_down|input_mix_weight_up)\.weight_t\..*$", name)
        if m:
            return self._hf(f"hyper_connection_mixer.{m.group(1)}.weight").T
        # Folded RMSNorm scales hold 1 + weight.
        m = re.match(r"^v_model\.layers\.(\d+)\.(attn_hyper_connection\.hc_norm|mlp_hyper_connection\.hc_norm|"
                     r"self_attn\.q_norm|self_attn\.k_norm|self_attn\.indexer\.q_layernorm|self_attn\.indexer\.k_layernorm|"
                     r"ple\.norm_key|ple\.norm_query|ple\.norm_conv)\.Add_\d+\.folded(\.bf16)?$", name)
        if m:
            return self._hf(f"layers.{m.group(1)}.{m.group(2)}.weight") + np.float32(1)
        if re.match(r"^v_model\.hyper_connection_mixer\.hc_norm\.Add_\d+\.folded$", name):
            return self._hf("hyper_connection_mixer.hc_norm.weight") + np.float32(1)
        return None

    def check(self, name: str, new: np.ndarray, template: TensorProto) -> np.ndarray:
        if tuple(new.shape) != tuple(template.dims):
            new = new.reshape(tuple(template.dims)) if new.size == math.prod(template.dims) else new
        if tuple(new.shape) != tuple(template.dims):
            raise ValueError(f"{name}: checkpoint shape {new.shape} does not match template {list(template.dims)}")
        raw, dtype, dims = _read_base_tensor(self.base_pkg, template)
        if dtype == TensorProto.BFLOAT16:
            old = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif dtype == TensorProto.FLOAT:
            old = np.frombuffer(raw, dtype=np.float32)
        else:
            raise ValueError(f"{name}: unexpected template dtype {dtype}")
        rel = float(np.linalg.norm(new.ravel() - old) / max(np.linalg.norm(old), 1e-12))
        key = re.sub(r"\d+", "N", name)
        self.errors[key] = max(self.errors.get(key, 0.0), rel)
        # Lossless HF weights differ from the template only by rounding; 6 bpw EXL3 tensors by quantization noise.
        if rel > 0.1:
            raise ValueError(f"{name}: relative difference {rel:.3g} from the template suggests a layout mismatch")
        return new


class GraphRewriter:
    """Replaces GGUF weights of the template graphs with EXL3 weights."""

    def __init__(self, cp: Exl3Checkpoint, small: SmallWeightBlobWriter) -> None:
        self.cp = cp
        self.small = small
        self.side: dict[str, TensorProto] = {}
        self.counts: dict[str, int] = {}

    def _side_f32(self, source: str) -> TensorProto:
        name = source + ".f32"
        if name not in self.side:
            a = self.cp.read(source).astype(np.float32)
            if not np.isfinite(a).all():
                raise ValueError(f"{source}: non-finite values")
            loc, off, ln, dt, dims = self.small.write_raw(a.tobytes(), TensorProto.FLOAT, list(a.shape))
            self.side[name] = make_ext_init(name, loc, off, ln, dt, dims)
        return self.side[name]

    def linear(self, node: onnx.NodeProto, source: str, inits: dict[str, TensorProto]) -> onnx.NodeProto:
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute
                 if a.name not in ("K", "N", "packed_type", "trellis_desc")}
        k_t = next(helper.get_attribute_value(a) for a in node.attribute if a.name == "K")
        n_t = next(helper.get_attribute_value(a) for a in node.attribute if a.name == "N")
        q = self.cp.quant["tensor_storage"].get(source, {})
        if q.get("quant_format") == "exl3":
            rate, k, n = self.cp.exl3(source)
            pt = exl3_type(rate)
            w = self.cp.external(source + ".trellis", source + ".trellis", TensorProto.UINT8, [n, int(k * rate / 8)])
            suh, svh = self._side_f32(source + ".suh"), self._side_f32(source + ".svh")
            for t in (w, suh, svh):
                inits[t.name] = t
            inputs = [node.input[0], w.name, "", suh.name, svh.name]
            attrs["trellis_desc"] = TRELLIS_DESC
            kind = f"exl3_{rate:g}"
        else:
            t = self.cp.tensors[source + ".weight"]
            if t["dtype"] not in ("F16", "BF16") or len(t["shape"]) != 2:
                raise ValueError(f"{source}: expected a dense F16/BF16 matrix")
            n, k = t["shape"]
            pt = 1 if t["dtype"] == "F16" else 30
            w = self.cp.external(source + ".weight", source + ".weight", TensorProto.UINT8, [n, 2 * k])
            inits[w.name] = w
            inputs = [node.input[0], w.name]
            kind = t["dtype"].lower()
        if (k, n) != (k_t, n_t):
            raise ValueError(f"{source}: [{k}, {n}] does not match the template projection [{k_t}, {n_t}]")
        self.counts[kind] = self.counts.get(kind, 0) + 1
        return helper.make_node("MatMulPacked", inputs, list(node.output), name=node.name, domain="com.microsoft",
                                K=k, N=n, packed_type=pt, **attrs)

    def embedding(self, node: onnx.NodeProto, inits: dict[str, TensorProto]) -> onnx.NodeProto:
        source = TEXT + "embed_tokens.weight"
        t = self.cp.tensors[source]
        if t["dtype"] != "BF16" or t["shape"] != [248320, 2560]:
            raise ValueError("Expected a dense BF16 [248320, 2560] embedding")
        w = self.cp.external(source, "model.embed_tokens.weight", TensorProto.UINT8, [248320, 2560 * 2])
        inits[w.name] = w
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute if a.name not in ("K", "packed_type")}
        return helper.make_node("GatherPacked", [w.name, node.input[1]], list(node.output), name=node.name,
                                domain="com.microsoft", K=2560, packed_type=30, **attrs)

    def rewrite(self, model: onnx.ModelProto, *, target: bool, experts: dict[int, dict[str, Any]] | None = None,
                small_values: SmallWeights | None = None) -> dict[str, TensorProto]:
        graph = model.graph
        old_inits = {t.name: t for t in graph.initializer}
        inits: dict[str, TensorProto] = {}
        # GGUF V-head reorder of the GDN in_proj_qkv output and of the GDN output (before in_proj_z gating).
        qkv_suffixes = ("/qkv/SplitQKV", "/qkv/ReshapeV5D", "/qkv/TransposeVHeads", "/qkv/ReshapeVFlat", "/qkv/ConcatQKV")
        new_nodes = []
        dropped = 0
        for node in graph.node:
            if target and (node.name.endswith(qkv_suffixes) or (
                    "/linear_attn/" in node.name and node.name.endswith(("/Reshape4D", "/TransposeVHeads")))):
                dropped += 1
                continue
            if target and node.op_type == "Reshape" and node.input[0].endswith(".transpose_3_16_128"):
                node.input[0] = node.input[0][: -len(".transpose_3_16_128")]
                new_nodes.append(node)
                continue
            if node.op_type == "GatherPacked" and node.input[0] == "model.embed_tokens.weight":
                new_nodes.append(self.embedding(node, inits))
                continue
            if node.op_type == "MatMulPacked" and node.input[1] in old_inits:
                source = self._linear_source(node.input[1])
                new = self.linear(node, source, inits)
                if new.output[0].endswith(".gguf_raw"):
                    new.output[0] = new.output[0][: -len(".gguf_raw")]
                new_nodes.append(new)
                continue
            if node.op_type == "MoEPacked":
                m = re.match(r"^model\.layers\.(\d+)\.mlp\.gate_experts_weights$", node.input[2])
                if m is None or experts is None:
                    raise ValueError(f"Unexpected MoEPacked weights {node.input[2]}")
                bank = experts[int(m.group(1))]
                for slot, proj in ((2, "gate"), (3, "up"), (4, "down")):
                    t = bank[proj]
                    inits[t.name] = t
                    node.input[slot] = t.name
                for attr in node.attribute:
                    if attr.name in ("gate_type", "up_type") and "gate_type" in bank:
                        attr.i = bank["gate_type"]
                    elif attr.name == "down_type" and "down_type" in bank:
                        attr.i = bank["down_type"]
                self.counts["MoEPacked"] = self.counts.get("MoEPacked", 0) + 1
                new_nodes.append(node)
                continue
            new_nodes.append(node)

        if target:
            num_gdn = sum(1 for n in new_nodes if n.op_type == "GatedDeltaNet" or n.name.endswith("/GatedDeltaNet"))
            self.counts["gdn_reorder_nodes_removed"] = dropped
            if dropped % 7 or (num_gdn and dropped != 7 * num_gdn):
                raise ValueError(f"Removed {dropped} GDN V-head reorder nodes for {num_gdn} GDN layers")
        used = {name for node in new_nodes for name in node.input if name}
        for name, t in old_inits.items():
            if name not in used or name in inits:
                continue
            ext = {e.key: e.value for e in t.external_data}
            loc = ext.get("location")
            value = small_values.value(name) if (target and small_values is not None) else None
            if value is not None:
                value = small_values.check(name, value, t)
                if loc is None:
                    t = TensorProto()
                    t.CopyFrom(old_inits[name])
                    del t.external_data[:]
                    t.data_location = TensorProto.DEFAULT
                    if t.data_type == TensorProto.BFLOAT16:
                        t.raw_data = f32_to_bf16_u16(value).tobytes()
                    elif t.data_type == TensorProto.FLOAT:
                        t.raw_data = np.ascontiguousarray(value, dtype=np.float32).tobytes()
                    else:
                        raise ValueError(f"{name}: unexpected inline dtype {t.data_type}")
                    inits[name] = t
                else:
                    if t.data_type == TensorProto.BFLOAT16:
                        out = self.small.write_bf16(value)
                    elif t.data_type == TensorProto.FLOAT:
                        a = np.ascontiguousarray(value, dtype=np.float32)
                        out = self.small.write_raw(a.tobytes(), TensorProto.FLOAT, list(a.shape))
                    else:
                        raise ValueError(f"{name}: unexpected external dtype {t.data_type}")
                    inits[name] = make_ext_init(name, *out)
                continue
            if loc is not None and loc.endswith(".gguf"):
                raise ValueError(f"GGUF initializer {name} is still referenced")
            if loc == "gguf_small_weights.data" and name not in (
                "model.rotary_emb.cos_cache", "model.rotary_emb.sin_cache"
            ):
                raise ValueError(f"Template small weight {name} has no checkpoint mapping")
            inits[name] = t
        del graph.node[:]
        graph.node.extend(new_nodes)
        del graph.initializer[:]
        graph.initializer.extend(inits.values())
        return inits

    @staticmethod
    def _linear_source(gguf_name: str) -> str:
        if gguf_name == "lm_head.gguf_weight":
            return "lm_head"
        m = re.match(r"^model\.layers\.(\d+)\.(linear_attn|self_attn|ple)\.(\w+)\.gguf_weight$", gguf_name)
        if m is None:
            raise ValueError(f"Unrecognized packed projection {gguf_name}")
        lid, block, proj = m.groups()
        proj = {
            ("linear_attn", "qkv"): "in_proj_qkv", ("linear_attn", "gate"): "in_proj_z",
            ("linear_attn", "out_proj"): "out_proj", ("self_attn", "q"): "q_proj", ("self_attn", "k"): "k_proj",
            ("self_attn", "v"): "v_proj", ("self_attn", "o_proj"): "o_proj", ("ple", "key_proj"): "key_proj",
            ("ple", "value_proj"): "value_proj",
        }[(block, proj)]
        return f"{TEXT}layers.{lid}.{block}.{proj}"


def write_expert_banks(cp: Exl3Checkpoint, out_dir: Path) -> dict[int, dict[str, Any]]:
    """Repack every routed expert into MoEPacked EXL3 slabs [E, N, row_bytes] in `exl3_experts.data`."""
    tc = cp.config.get("text_config", cp.config)
    num_experts = int(tc["num_experts"])
    banks: dict[int, dict[str, Any]] = {}
    path = out_dir / EXPERT_BLOB
    pos = 0
    t0 = time.time()
    with path.open("wb") as fh:
        for lid in range(int(tc["num_hidden_layers"])):
            bank: dict[str, Any] = {}
            for proj in ("gate", "up", "down"):
                rates = set()
                shape = None
                for e in range(num_experts):
                    rate, k, n = cp.exl3(f"{TEXT}layers.{lid}.mlp.experts.{e}.{proj}_proj")
                    rates.add(rate)
                    shape = (k, n)
                if len(rates) != 1:
                    raise ValueError(f"Layer {lid} {proj}: mixed expert bitrates {sorted(rates)}")
                rate = rates.pop()
                ptype = exl3_type(rate, experts=True)
                k, n = shape
                row_bytes = moe_slab_row_bytes(rate, k, n)
                trellis_bytes = n * int(k * rate / 8)
                slab = np.zeros((num_experts, n * row_bytes), dtype=np.uint8)
                for e in range(num_experts):
                    src = f"{TEXT}layers.{lid}.mlp.experts.{e}.{proj}_proj"
                    slab[e, :trellis_bytes] = cp.raw(src + ".trellis")
                    slab[e, trellis_bytes : trellis_bytes + 2 * k] = cp.raw(src + ".suh")
                    slab[e, trellis_bytes + 2 * k : trellis_bytes + 2 * k + 2 * n] = cp.raw(src + ".svh")
                aligned = align_up(pos)
                if aligned > pos:
                    fh.write(b"\x00" * (aligned - pos))
                fh.write(slab.tobytes())
                pos = aligned + slab.nbytes
                name = f"model.layers.{lid}.mlp.{proj}_experts_weights"
                bank[proj] = make_ext_init(name, EXPERT_BLOB, aligned, slab.nbytes, TensorProto.UINT8,
                                           [num_experts, n, row_bytes])
                bank[f"{proj}_type"] = ptype
            if bank["gate_type"] != bank["up_type"]:
                raise ValueError(f"Layer {lid}: gate and up bitrates differ")
            banks[lid] = bank
            print(f"  experts layer {lid}: gate/up type {bank['gate_type']}, down type {bank['down_type']}, "
                  f"{pos / 2**30:.1f} GiB written, {time.time() - t0:.0f}s", flush=True)
    return banks


def validate_graph(model: onnx.ModelProto, name: str) -> None:
    """Reject dangling node inputs (for example, after a node removal) at export time instead of at session creation."""
    known = {i.name for i in model.graph.input} | {t.name for t in model.graph.initializer} | {""}
    for node in model.graph.node:
        for inp in node.input:
            if inp not in known:
                raise ValueError(f"{name}: input {inp} of node {node.name} is not produced before it")
        known.update(node.output)
    missing = [o.name for o in model.graph.output if o.name not in known]
    if missing:
        raise ValueError(f"{name}: graph outputs {missing} are not produced")


def rewrite_pool(base_pkg: Path, out_dir: Path, embed: TensorProto, lm_head: TensorProto) -> None:
    lines = (base_pkg / "weights_pool.txt").read_text().splitlines()
    out = []
    for line in lines:
        parts = line.split()
        if parts[:2] == ["pool", "4"]:
            line = _format_pool_entry(4, embed)
        elif parts[:2] == ["pool", "5"]:
            line = _format_pool_entry(5, lm_head)
        elif parts[:1] == ["session"] and parts[2] == "lm_head.gguf_weight":
            line = f"session {parts[1]} {lm_head.name} {parts[3]}"
        out.append(line)
    (out_dir / "weights_pool.txt").write_text("\n".join(out) + "\n")


def apply_sampling_defaults(config: dict[str, Any], source: Path) -> None:
    """Copies the checkpoint's sampling defaults into the genai_config search section.

    Parameters that generation_config.json omits take the Hugging Face GenerationConfig defaults rather than the
    template's greedy values (top_k=1).
    """
    gen = json.loads((source / "generation_config.json").read_text())
    if not gen.get("do_sample", False):
        raise ValueError(f"{source / 'generation_config.json'} does not enable sampling")
    search = config.setdefault("search", {})
    search["do_sample"] = True
    for key, default in (("temperature", 1.0), ("top_k", 50), ("top_p", 1.0)):
        search[key] = gen.get(key, default)


def validate_template_assets(model: onnx.ModelProto, base_pkg: Path) -> None:
    """Rejects templates this exporter cannot rewrite, before the output directory is replaced."""
    if any(node.op_type == "GatedDeltaNetMixer" for node in model.graph.node):
        raise ValueError("Templates with fused GatedDeltaNetMixer layers (--gdn-mixer) are unsupported; "
                         "use a template built without --gdn-mixer")
    missing = [name for name in LINKED_ASSETS if not (base_pkg / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {', '.join(missing)} in --base-pkg {base_pkg}; templates built with "
                                "--consolidate-data-files are unsupported")


def validate_template_projections(model: onnx.ModelProto) -> None:
    fp16_qsa = re.compile(
        r"^model\.layers\.\d+\.self_attn\.(?:v\.rc5_deq|kv\.weight_t|qkv\.weight_t|o_proj\.weight_t)\.fp16$"
    )
    for node in model.graph.node:
        if node.op_type == "MatMul" and len(node.input) > 1 and fp16_qsa.fullmatch(node.input[1]):
            raise ValueError(f"FP16 QSA template projection {node.input[1]} is unsupported; use --qsa-qkv-dtype default")


def build(source: Path, base_pkg: Path, out_dir: Path, *, skip_experts: bool = False,
          sampling: bool = False) -> dict[str, Any]:
    t0 = time.time()
    out_dir = reject_output_overlap(out_dir, {"--exl3-dir": source, "--base-pkg": base_pkg})
    cp = Exl3Checkpoint(source)
    validate_checkpoint(cp)
    for required in ("model.onnx", "dflash2.onnx", "embedding.onnx", "weights_pool.txt", "genai_config.json"):
        if not (base_pkg / required).is_file():
            raise FileNotFoundError(f"Missing {required} in --base-pkg {base_pkg}")
    ple = (base_pkg / "ple_table.txt").read_text().split()
    engram = next((p for p in ple if p.endswith((".gguf", ".gguf_file"))), None)
    if engram is None or not (base_pkg / engram).is_file():
        raise FileNotFoundError("The template ple_table.txt must name an engram GGUF inside --base-pkg")

    config = json.loads((base_pkg / "genai_config.json").read_text())
    model_sec = config["model"]
    if "eos_token_id" not in model_sec:
        model_sec["eos_token_id"] = cp.config.get("text_config", cp.config)["eos_token_id"]
    if sampling:
        apply_sampling_defaults(config, source)
    target = onnx.load(str(base_pkg / "model.onnx"), load_external_data=False)
    validate_template_projections(target)
    validate_template_assets(target, base_pkg)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    for shard in cp.shards:
        link_file(source / shard, out_dir / shard)
    link_file(base_pkg / engram, out_dir / engram)
    for name in LINKED_ASSETS:
        link_file(base_pkg / name, out_dir / name)
    for name in COPIED_ASSETS:
        if (base_pkg / name).is_file():
            shutil.copy2(base_pkg / name, out_dir / name)

    experts = None
    if not skip_experts:
        print("Repacking routed experts", flush=True)
        experts = write_expert_banks(cp, out_dir)

    small = SmallWeightBlobWriter(out_dir, SMALL_BLOB)
    rewriter = GraphRewriter(cp, small)
    values = SmallWeights(cp, base_pkg)
    try:
        if skip_experts:
            # Debug mode: keep the template's GGUF expert banks so the rest of the export can be checked quickly.
            experts = {}
            by_name = {t.name: t for t in target.graph.initializer}
            for node in target.graph.node:
                if node.op_type == "MoEPacked":
                    lid = int(re.match(r"^model\.layers\.(\d+)\.", node.input[2]).group(1))
                    experts[lid] = {p: by_name[node.input[i]] for i, p in ((2, "gate"), (3, "up"), (4, "down"))}
                    for p in ("gate", "up", "down"):
                        loc = {e.key: e.value for e in experts[lid][p].external_data}["location"]
                        if not (out_dir / loc).exists():
                            link_file(base_pkg / loc, out_dir / loc)
        target_inits = rewriter.rewrite(target, target=True, experts=experts, small_values=values)
        if any(e.key == "location" and e.value == "gguf_small_weights.data"
               for t in target_inits.values() for e in t.external_data):
            link_file(base_pkg / "gguf_small_weights.data", out_dir / "gguf_small_weights.data")
        print(f"Target projections: {rewriter.counts}", flush=True)
        draft = onnx.load(str(base_pkg / "dflash2.onnx"), load_external_data=False)
        draft_inits = rewriter.rewrite(draft, target=False)
        embedding = onnx.load(str(base_pkg / "embedding.onnx"), load_external_data=False)
        rewriter.rewrite(embedding, target=False)
    finally:
        small.close()
    for key, rel in sorted(values.errors.items()):
        print(f"  small weight {key}: max relative difference from template {rel:.2e}")

    for model, name in ((target, "model.onnx"), (draft, "dflash2.onnx"), (embedding, "embedding.onnx")):
        validate_graph(model, name)
    for model, name in ((target, "model.onnx"), (draft, "dflash2.onnx"), (embedding, "embedding.onnx")):
        onnx.save(model, str(out_dir / name))
    embed, head = target_inits["model.embed_tokens.weight"], target_inits["lm_head.trellis"]
    for name in ("model.embed_tokens.weight", "lm_head.trellis"):
        if draft_inits[name].SerializeToString() != target_inits[name].SerializeToString():
            raise ValueError(f"Target and drafter disagree on shared initializer {name}")
    rewrite_pool(base_pkg, out_dir, embed, head)

    stats = compute_gguf_model_weight_stats(target)
    total_weight_bytes = stats["gguf_bytes"] + stats["non_gguf_bytes"]
    kv = next((vi for vi in target.graph.input if re.match(r"^past_key_values\.\d+\.key$", vi.name)), None)
    kv_elem = kv.type.tensor_type.elem_type if kv is not None else TensorProto.INT8
    kv_dtype = {TensorProto.FLOAT16: "fp16", TensorProto.BFLOAT16: "bf16"}.get(kv_elem, "int8")
    prefill_chunk = int(model_sec.get("qwen38_graph", {}).get("prefill", {}).get("chunk", 8192) or 8192)
    if "runtime_profiles" in config:
        config["runtime_profiles"] = default_gguf_runtime_profiles(
            total_weight_bytes, model_sec.get("decoder", {}).get("filename", "model.onnx"), kv_cache_dtype=kv_dtype,
            prefill_chunk_long=prefill_chunk,
            popularity_file="expert-profile.bin" if (out_dir / "expert-profile.bin").is_file() else None)
    (out_dir / "genai_config.json").write_text(json.dumps(config, indent=2) + "\n")

    manifest = {
        "variant": out_dir.name,
        "source_exl3_dir": str(source),
        "template_package": str(base_pkg),
        "exl3_shards": cp.shards,
        "engram_gguf": engram,
        "projections": rewriter.counts,
        "weight_bytes": {**stats, "total": total_weight_bytes},
        "small_weight_max_relative_difference": values.errors,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "package_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Built {out_dir} in {manifest['elapsed_seconds']}s; weights {total_weight_bytes / 2**30:.2f} GiB "
          f"(experts {stats['moe_bytes'] / 2**30:.2f} GiB)")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exl3-dir", type=Path, required=True, help="EXL3 checkpoint directory")
    ap.add_argument("--base-pkg", type=Path, required=True,
                    help="Finished Qwen3.8-Flash-Next GGUF package of build_package_gguf.py used as the template")
    ap.add_argument("--output", type=Path, required=True, help="Output package directory (replaced)")
    ap.add_argument("--keep-gguf-experts", action="store_true",
                    help="Debug: keep the template's GGUF routed experts instead of repacking the EXL3 experts")
    ap.add_argument("--sampling", action="store_true",
                    help="Use the checkpoint's generation_config.json sampling defaults instead of greedy search")
    args = ap.parse_args(argv)
    build(args.exl3_dir.expanduser().resolve(), args.base_pkg.expanduser().resolve(), args.output.expanduser(),
          skip_experts=args.keep_gguf_experts, sampling=args.sampling)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
