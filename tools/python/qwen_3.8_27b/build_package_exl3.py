#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Export native EXL3 weights using a compatible Qwen3.8-27B NariQ ONNX graph template.

The template supplies only graph topology and runtime configuration. Every target
weight is replaced from the EXL3 checkpoint; no NariQ weight data is retained.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen4.package_paths import reject_output_overlap

ALIGN_BYTES = 256
TEMPLATE_README = "tools/python/qwen_3.8_27b/README.md"


def _align_up(offset: int, align: int = ALIGN_BYTES) -> int:
    return (offset + align - 1) & ~(align - 1)


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = arr.view(np.uint32)
    u16 = ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype(np.uint16)
    return np.where(np.isnan(arr), np.uint16(0x7FC0), u16)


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
        pad = _align_up(self.pos) - self.pos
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
        u16 = _f32_to_bf16_u16(arr_f32)
        return self.write_raw(u16.tobytes(), TensorProto.BFLOAT16, u16.shape, name)

    def write_i32(self, arr: np.ndarray, name: str) -> TensorProto:
        a = np.ascontiguousarray(arr, dtype=np.int32)
        return self.write_raw(a.tobytes(), TensorProto.INT32, a.shape, name)

    def close(self) -> None:
        self._fh.close()


def build_rope_caches(context_length: int, rotary_dim: int, rope_theta: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute float32 MRoPE cos_cache and sin_cache matching PyTorch/HF float32 inv_freq."""
    inv_freq = np.float32(1.0) / (
        np.float32(rope_theta) ** (np.arange(0, rotary_dim, 2, dtype=np.float32) / np.float32(rotary_dim))
    )
    positions = np.arange(context_length, dtype=np.float32)
    freqs = np.outer(positions, inv_freq).astype(np.float32)
    return np.cos(freqs).astype(np.float32), np.sin(freqs).astype(np.float32)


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

DTYPES = {
    "F32": (TensorProto.FLOAT, np.dtype("<f4")),
    "F16": (TensorProto.FLOAT16, np.dtype("<f2")),
    "BF16": (TensorProto.BFLOAT16, np.dtype("<u2")),
    "I16": (TensorProto.INT16, np.dtype("<i2")),
    "I32": (TensorProto.INT32, np.dtype("<i4")),
}
PROJECTIONS = {
    "attn_qkv": "linear_attn.in_proj_qkv",
    "attn_gate": "linear_attn.in_proj_z",
    "ssm_alpha": "linear_attn.in_proj_a",
    "ssm_beta": "linear_attn.in_proj_b",
    "ssm_out": "linear_attn.out_proj",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
}


def packed_type(rate: float) -> int:
    if rate in (2.5, 3.5):
        return 120 + int(rate)
    if rate.is_integer() and 1 <= rate <= 8:
        return 110 + int(rate)
    raise ValueError(f"Unsupported EXL3 bitrate {rate}; expected 1..8, 2.5, or 3.5")


class Checkpoint:
    """Read safetensors headers and reference tensor bytes without loading model shards."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        self.quant = json.loads((directory / "quantization_config.json").read_text(encoding="utf-8"))
        index = json.loads((directory / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        self.tensors: dict[str, dict[str, Any]] = {}
        for filename in sorted(set(index.values())):
            if Path(filename).name != filename:
                raise ValueError(f"Invalid shard filename {filename}")
            path = directory / filename
            with path.open("rb") as f:
                header_len = struct.unpack("<Q", f.read(8))[0]
                if header_len > min(path.stat().st_size - 8, 64 * 1024 * 1024):
                    raise ValueError(f"Invalid safetensors header length in {path}")
                header = json.loads(f.read(header_len))
            for name, entry in header.items():
                if name == "__metadata__":
                    continue
                if entry["dtype"] not in DTYPES:
                    raise ValueError(f"{name}: unsupported dtype {entry['dtype']}")
                begin, end = entry["data_offsets"]
                size = math.prod(entry["shape"]) * DTYPES[entry["dtype"]][1].itemsize
                if begin < 0 or end - begin != size or end + 8 + header_len > path.stat().st_size:
                    raise ValueError(f"{name}: invalid safetensors offsets or size")
                if index.get(name) != filename or name in self.tensors:
                    raise ValueError(f"{name}: inconsistent safetensors index")
                self.tensors[name] = {
                    **entry, "filename": filename, "offset": begin + 8 + header_len, "length": size,
                }
        if set(self.tensors) != set(index):
            raise ValueError("Safetensors index contains missing tensors")

    def read(self, name: str) -> np.ndarray:
        t = self.tensors[name]
        with (self.directory / t["filename"]).open("rb") as f:
            f.seek(t["offset"])
            raw = f.read(t["length"])
        if len(raw) != t["length"]:
            raise ValueError(f"{name}: unexpected EOF")
        a = np.frombuffer(raw, dtype=DTYPES[t["dtype"]][1]).reshape(t["shape"])
        if t["dtype"] == "BF16":
            return (a.astype(np.uint32) << 16).view(np.float32)
        return a

    def external(self, source: str, name: str, dtype: int | None = None,
                 shape: list[int] | None = None) -> TensorProto:
        t = self.tensors[source]
        return make_ext_init(name, t["filename"], t["offset"], t["length"],
                             dtype if dtype is not None else DTYPES[t["dtype"]][0],
                             shape if shape is not None else t["shape"])


def validate_template(cp: Checkpoint, cfg: dict[str, Any]) -> None:
    tc = cp.config["text_config"]
    decoder = cfg["model"]["decoder"]
    checks = {
        "num_hidden_layers": 64, "hidden_size": 5120, "head_dim": 256,
        "num_attention_heads": 24, "num_key_value_heads": 4, "intermediate_size": 17408,
        "vocab_size": 248320, "linear_num_key_heads": 16, "linear_num_value_heads": 48,
        "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
        "rms_norm_eps": 1e-6, "full_attention_interval": 4,
    }
    for name, expected in checks.items():
        if tc.get(name) != expected:
            raise ValueError(f"Unsupported checkpoint {name}={tc.get(name)}, expected {expected}")
    for name in ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads"):
        if decoder[name] != tc[name]:
            raise ValueError(f"Template {name} does not match checkpoint")
    if cfg["model"]["type"] != "qwen3_5_text" or cfg["model"]["vocab_size"] != tc["vocab_size"]:
        raise ValueError("Template model architecture or vocabulary does not match checkpoint")
    if cfg["model"]["context_length"] != tc["max_position_embeddings"]:
        raise ValueError("Template context length does not match checkpoint")
    expected_layers = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(64)]
    if tc["layer_types"] != expected_layers or tc.get("hidden_act") != "silu" or tc.get("tie_word_embeddings"):
        raise ValueError("Unsupported layer topology, activation, or tied embeddings")
    if cp.quant.get("quant_method") != "exl3" or cp.quant.get("codebook") != "mul1":
        raise ValueError("This exporter supports EXL3 mul1 checkpoints only")
    if cfg["model"].get("embedding"):
        raise ValueError("Use a template with inline GPU embedding")


def validate_onnx(path: Path) -> None:
    # ORT defines RMSNorm in the standard domain, but upstream ONNX does not.
    if not onnx.defs.has("SimplifiedLayerNormalization", 1, ""):
        s = onnx.defs.OpSchema
        floats = ["tensor(float16)", "tensor(float)", "tensor(double)", "tensor(bfloat16)"]
        onnx.defs.register_schema(s(
            "SimplifiedLayerNormalization", "", 1, "ORT standard-domain RMSNorm",
            inputs=[s.FormalParameter("X", "T"), s.FormalParameter("scale", "V")],
            outputs=[s.FormalParameter("Y", "V"),
                     s.FormalParameter("inv_std_var", "U", param_option=s.FormalParameterOption.Optional)],
            type_constraints=[("T", floats, ""), ("V", floats, ""),
                              ("U", ["tensor(float)", "tensor(double)"], "")],
            attributes=[s.Attribute(name, helper.make_attribute(name, value))
                        for name, value in (("axis", -1), ("epsilon", 1e-5), ("stash_type", 1))],
        ))
    onnx.checker.check_model(str(path))


def rewrite_graph(model: onnx.ModelProto, cp: Checkpoint, blob: ExternalBlobWriter,
                  *, draft: bool, cpu_embed: bool = False) -> tuple[dict[str, TensorProto], Counter]:
    original_inits = {t.name: t for t in model.graph.initializer}
    inits: dict[str, TensorProto] = {}
    rates: Counter = Counter()

    def register(t: TensorProto) -> str:
        if t.name not in inits:
            inits[t.name] = t
        return t.name

    def linear(source: str, x: str, y: str, name: str, attrs: dict[str, Any]) -> onnx.NodeProto:
        q = cp.quant["tensor_storage"][source]
        if q.get("quant_format") == "exl3":
            rate = float(q["bits_per_weight"])
            pt = packed_type(rate)
            t = cp.tensors[source + ".trellis"]
            ktiles, ntiles, width = t["shape"]
            k, n = ktiles * 16, ntiles * 16
            if t["dtype"] != "I16" or width != int(16 * rate):
                raise ValueError(f"{source}: invalid trellis shape or dtype")
            if q.get("mul1_multiplier") != 0x83DCD12D or (int(cp.read(source + ".mul1")) & 0xFFFFFFFF) != 0x83DCD12D:
                raise ValueError(f"{source}: unsupported mul1 multiplier")
            inputs = [x, register(cp.external(source + ".trellis", source + ".trellis",
                                             TensorProto.UINT8, [n, int(k * rate / 8)])), ""]
            for suffix, size in ((".suh", k), (".svh", n)):
                a = cp.read(source + suffix)
                if a.dtype != np.dtype("<f2") or a.shape != (size,) or not np.isfinite(a).all():
                    raise ValueError(f"{source + suffix}: invalid sign/scale tensor")
                inputs.append(register(blob.write_f32(a, source + suffix)))
            attrs["trellis_desc"] = [1, 128, 1, 1, 128, 1, 0]
        else:
            t = cp.tensors[source + ".weight"]
            if t["dtype"] not in ("F16", "BF16", "F32") or len(t["shape"]) != 2:
                raise ValueError(f"{source}: expected dense F16/BF16/F32 matrix")
            n, k = t["shape"]
            pt = {"F32": 0, "F16": 1, "BF16": 30}[t["dtype"]]
            inputs = [x, register(cp.external(source + ".weight", source + ".weight",
                                             TensorProto.UINT8, [n, k * DTYPES[t["dtype"]][1].itemsize]))]
            rate = 16 if t["dtype"] in ("F16", "BF16") else 32
        if ("K" in attrs and attrs["K"] != k) or ("N" in attrs and attrs["N"] != n):
            raise ValueError(f"{source}: projection dimensions do not match template")
        attrs.update(K=k, N=n, packed_type=pt)
        rates[rate] += 1
        return helper.make_node("MatMulPacked", inputs, [y], name=name, domain="com.microsoft", **attrs)

    lm_head_nodes = [n for n in model.graph.node if "/lm_head/" in n.name]
    head_mats = [n for n in lm_head_nodes if n.op_type == "MatMulPacked"]
    if not head_mats:
        found = sorted({n.op_type for n in lm_head_nodes}) or ["none"]
        raise ValueError(
            f"{'dflash2.onnx' if draft else 'model.onnx'}: the template LM head has no MatMulPacked node "
            f"(found {', '.join(found)}). Packages from the shared model builder (MatMul/MatMulNBits LM head) cannot "
            f"serve as templates; see 'Template requirements' in {TEMPLATE_README}"
        )
    if any(n.input[0] != head_mats[0].input[0] for n in head_mats):
        raise ValueError("Expected Qwen3.8-27B single or banded LM-head template")
    head_x = head_mats[0].input[0]
    # LM-head nodes that produce head_x (for example /lm_head/selected_hidden_states/Gather) are kept; only the
    # projection and vocabulary reassembly after them is replaced.
    producers = {out: n for n in lm_head_nodes for out in n.output}
    selection: set[int] = set()
    pending = [head_x]
    while pending:
        producer = producers.get(pending.pop())
        if producer is not None and id(producer) not in selection:
            selection.add(id(producer))
            pending.extend(producer.input)
    head_nodes = [n for n in lm_head_nodes if id(n) not in selection]
    if any(n.op_type == "MatMulPacked" for n in lm_head_nodes if id(n) in selection) or (
        head_nodes[-1].op_type != "Gather"
        and not (len(head_nodes) == 1 and head_nodes[0].op_type == "MatMulPacked")
    ):
        raise ValueError("Expected Qwen3.8-27B single or banded LM-head template")
    head_y = head_nodes[-1].output[0]
    head_dtypes = {
        next((helper.get_attribute_value(a) for a in n.attribute if a.name == "output_dtype"), None)
        for n in head_mats
    }
    if len(head_dtypes) != 1:
        raise ValueError("LM-head bands disagree on output_dtype")
    head_attrs = {} if None in head_dtypes else {"output_dtype": head_dtypes.pop()}
    head_ids = {id(n) for n in head_nodes}
    fused_mlp_gates = set()
    projection_outputs = {node.output[0] for node in model.graph.node if node.op_type == "MatMulPacked"}
    for node in model.graph.node:
        if node.domain == "com.microsoft" and node.op_type == "TrellisSwiGLURht":
            if len(node.input) != 5 or len(node.output) != 1 or node.input[0] not in projection_outputs:
                raise ValueError(f"{node.name}: invalid fused MLP inputs or outputs")
            fused_mlp_gates.add(node.input[0])
    new_nodes = []
    emitted_head = False
    for node in model.graph.node:
        if id(node) in head_ids:
            if not emitted_head:
                new_nodes.append(linear("lm_head", head_x, head_y,
                                        "/dflash2/lm_head/MatMulPacked" if draft else "/lm_head/MatMulPacked",
                                        dict(head_attrs)))
                emitted_head = True
            continue
        if node.op_type == "GatherPacked" and "embed_tokens" in node.name:
            source = "model.language_model.embed_tokens.weight"
            t = cp.tensors[source]
            if t["dtype"] != "BF16" or t["shape"] != [248320, 5120]:
                raise ValueError("Expected dense BF16 embedding")
            if cpu_embed:
                if node.output[0] != "inputs_embeds":
                    new_nodes.append(helper.make_node("Identity", ["inputs_embeds"], list(node.output), name=node.name))
                continue
            new_nodes.append(helper.make_node(
                "GatherPacked", [register(cp.external(source, "model.embed_tokens.weight",
                                                     TensorProto.UINT8, [248320, 5120 * 2])), node.input[1]],
                list(node.output), name=node.name, domain="com.microsoft",
                K=5120, packed_type=30, output_dtype=TensorProto.BFLOAT16))
            continue
        if node.op_type == "MatMulPacked":
            weight_name = node.input[1]
            parts = weight_name.split(".")
            if len(parts) == 4 and parts[0] == "blk" and parts[2] in PROJECTIONS:
                source = f"model.language_model.layers.{parts[1]}.{PROJECTIONS[parts[2]]}"
            elif weight_name.startswith("model.language_model.layers.") and weight_name.endswith(
                (".trellis", ".weight")
            ):
                source = weight_name.rsplit(".", 1)[0]
            else:
                raise ValueError(f"Unrecognized projection {weight_name}")
            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute
                     if a.name in ("K", "N", "output_dtype", "activation_type", "softcap")}
            if node.output[0] in fused_mlp_gates:
                if attrs.get("activation_type", b"none") not in (b"none", "none"):
                    raise ValueError(f"{node.name}: fused MLP gate already has an activation")
                attrs["activation_type"] = "silu"
            new_nodes.append(linear(source, node.input[0], node.output[0], node.name, attrs))
            continue
        if node.domain == "com.microsoft" and node.op_type == "TrellisSwiGLURht":
            new_nodes.append(helper.make_node("Mul", [node.input[0], node.input[1]], list(node.output),
                                              name=node.name.replace("TrellisSwiGLURht", "Mul")))
            continue
        new_nodes.append(node)

    needed = {name for node in new_nodes for name in node.input if name}
    tc = cp.config["text_config"]
    rope = tc["rope_parameters"]
    rotary_dim = int(tc["head_dim"] * rope["partial_rotary_factor"])
    caches = None
    for name, t in original_inits.items():
        if name not in needed or name in inits:
            continue
        if draft:
            if t.data_location == TensorProto.EXTERNAL:
                ext = {e.key: e.value for e in t.external_data}
                if ext["location"] != "dflash2.onnx.data":
                    raise ValueError(f"Unexpected remaining draft initializer {name}")
            inits[name] = t
        elif name in ("cos_cache", "sin_cache"):
            if caches is None:
                caches = build_rope_caches(tc["max_position_embeddings"], rotary_dim, rope["rope_theta"])
            register(blob.write_f32(caches[0 if name == "cos_cache" else 1], name))
        elif name.endswith(".linear_attn.conv1d.bias"):
            register(blob.write_bf16(np.zeros(t.dims, dtype=np.float32), name))
        elif name.startswith("model.layers.") or name == "model.norm.weight":
            source = name.replace("model.", "model.language_model.", 1).replace(".attn.", ".self_attn.")
            a = cp.read(source).astype(np.float32)
            if a.shape != tuple(t.dims):
                raise ValueError(f"{source}: shape does not match template {list(t.dims)}")
            if name.endswith((".input_layernorm.weight", ".post_attention_layernorm.weight",
                              ".attn.q_norm.weight", ".attn.k_norm.weight")) or name == "model.norm.weight":
                a = a + np.float32(1)
            if t.data_type == TensorProto.BFLOAT16:
                register(blob.write_bf16(a, name))
            elif t.data_type == TensorProto.FLOAT:
                register(blob.write_f32(a, name))
            else:
                raise ValueError(f"Unexpected target initializer dtype {name}")
        else:
            raise ValueError(f"Unexpected remaining target initializer {name}")
    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    del model.graph.initializer[:]
    model.graph.initializer.extend(inits.values())
    del model.graph.value_info[:]
    if cpu_embed:
        if not draft:
            kept = [vi for vi in model.graph.input if vi.name != "input_ids"]
            del model.graph.input[:]
            model.graph.input.extend(kept)
        model.graph.input.append(helper.make_tensor_value_info(
            "inputs_embeds", TensorProto.BFLOAT16, ["num_tokens", 5120]))
    model.graph.name = "qwen38_exl3_dflash2" if draft else "qwen38_exl3_target"
    return inits, rates


def apply_num_blocks(cfg: dict[str, Any], num_blocks: int) -> None:
    """Replace the template's per-GPU KV block tiers with one block count for every runtime profile."""
    cfg["engine"]["dynamic_batching"]["num_blocks"] = num_blocks
    for profile in cfg.get("runtime_profiles", []):
        batching = profile.get("overlay", {}).get("engine", {}).get("dynamic_batching")
        if batching is not None and "num_blocks" in batching:
            batching["num_blocks"] = num_blocks


def build(source: Path, template: Path, output: Path, *, target_only: bool, num_blocks: int | None = None,
          cpu_embed: bool = False) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite package {output}")
    staging = output.with_name(output.name + ".partial")
    reject_output_overlap(staging, {"--model": source, "--template-dir": template})
    if staging.exists():
        shutil.rmtree(staging)
    try:
        info = _build(source, template, staging, target_only=target_only, num_blocks=num_blocks,
                      cpu_embed=cpu_embed)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    staging.rename(output)
    info["output"] = str(output)
    (output / "exl3_export.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def _build(source: Path, template: Path, output: Path, *, target_only: bool, num_blocks: int | None,
           cpu_embed: bool) -> dict[str, Any]:
    cp = Checkpoint(source)
    cfg = json.loads((template / "genai_config.json").read_text(encoding="utf-8"))
    validate_template(cp, cfg)
    if not target_only and not cfg["model"].get("dflash2"):
        raise ValueError("Combined export requires a template containing DFlash2")
    model = onnx.load(template / "model.onnx", load_external_data=False)
    output.mkdir(parents=True)
    blob = ExternalBlobWriter(output, "exl3_small_weights.data")
    try:
        target_inits, rates = rewrite_graph(model, cp, blob, draft=False, cpu_embed=cpu_embed)
        onnx.save(model, output / "model.onnx")
        if target_only:
            cfg["model"].pop("dflash2", None)
            cfg["model"]["decoder"].pop("shared_initializers", None)
            cfg.pop("speculative", None)
        else:
            draft = onnx.load(template / "dflash2.onnx", load_external_data=False)
            rewrite_graph(draft, cp, blob, draft=True, cpu_embed=cpu_embed)
            # Reuse the exact target descriptors so the engine shares device allocations.
            shared = []
            for t in draft.graph.initializer:
                if t.name in target_inits:
                    t.CopyFrom(target_inits[t.name])
                    shared.append(_shared_init_descriptor(t))
            cfg["model"]["decoder"]["shared_initializers"] = shared
            cfg["model"]["dflash2"]["shared_initializers"] = shared
            if cpu_embed:
                cfg["model"]["dflash2"]["inputs"]["inputs_embeds"] = "inputs_embeds"
            onnx.save(draft, output / "dflash2.onnx")
            shutil.copy2(template / "dflash2.onnx.data", output / "dflash2.onnx.data")
    finally:
        blob.close()
    used_files = {e.value for t in model.graph.initializer for e in t.external_data if e.key == "location"}
    if cpu_embed:
        emb_init = cp.external("model.language_model.embed_tokens.weight", "model.embed_tokens.weight",
                               TensorProto.UINT8, [248320, 5120 * 2])
        embedding = helper.make_model(helper.make_graph(
            [helper.make_node("GatherPacked", ["model.embed_tokens.weight", "input_ids"], ["inputs_embeds"],
                              domain="com.microsoft", K=5120, packed_type=30, output_dtype=TensorProto.BFLOAT16)],
            "exl3_cpu_embedding",
            [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["num_tokens"])],
            [helper.make_tensor_value_info("inputs_embeds", TensorProto.BFLOAT16, ["num_tokens", 5120])],
            [emb_init]), opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)])
        onnx.save(embedding, output / "embedding.onnx")
        used_files.update(e.value for e in emb_init.external_data if e.key == "location")
        cfg["model"]["decoder"]["inputs"].pop("input_ids", None)
        cfg["model"]["decoder"]["inputs"]["inputs_embeds"] = "inputs_embeds"
        cfg["model"]["embedding"] = {
            "filename": "embedding.onnx", "session_options": {"intra_op_num_threads": 1},
            "inputs": {"input_ids": "input_ids"}, "outputs": {"inputs_embeds": "inputs_embeds"}, "prefault": True,
        }
    for filename in sorted(used_files - {blob.filename}):
        shutil.copy2(source / filename, output / filename)
    copy_checkpoint_tokenizer_assets(source, output)
    shutil.copy2(source / "config.json", output / "config.json")
    if num_blocks is not None:
        apply_num_blocks(cfg, num_blocks)
    (output / "genai_config.json").write_text(json.dumps(cfg, indent=4), encoding="utf-8")
    for filename in ("model.onnx",) if target_only else ("model.onnx", "dflash2.onnx"):
        validate_onnx(output / filename)
    if cpu_embed:
        validate_onnx(output / "embedding.onnx")
    info = {"source": str(source), "template": str(template), "output": str(output),
            "bits": cp.quant["bits"], "projection_rates": dict(rates), "small_weights_bytes": blob.pos,
            "target_only": target_only, "cpu_embed": cpu_embed, "num_blocks": num_blocks,
            "source_weight_files": sorted(used_files - {blob.filename}),
            "source_quantization": cp.config["quantization_config"]}
    return info


def copy_checkpoint_tokenizer_assets(source: Path, output: Path) -> None:
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy2(source / name, output / name)
    for name in ("generation_config.json", "chat_template.jinja"):
        if (source / name).is_file():
            shutil.copy2(source / name, output / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--template-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--target-only", action="store_true")
    parser.add_argument("--cpu-embed", action="store_true", help="Offload the dense BF16 embedding to CPU")
    parser.add_argument("--num-blocks", type=int, default=None,
                        help="KV cache blocks for every runtime profile (default: keep the template's per-GPU tiers)")
    args = parser.parse_args()
    if args.num_blocks is not None and args.num_blocks <= 0:
        parser.error("--num-blocks must be positive")
    start = time.perf_counter()
    info = build(args.model.resolve(), args.template_dir.resolve(), args.output.resolve(),
                 target_only=args.target_only, num_blocks=args.num_blocks, cpu_embed=args.cpu_embed)
    print(json.dumps(info, indent=2))
    print(f"Export and ONNX validation completed in {time.perf_counter() - start:.2f}s")


if __name__ == "__main__":
    main()
