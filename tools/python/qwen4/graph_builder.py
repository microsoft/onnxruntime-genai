# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Procedural ONNX graph and weight builder for Qwen3.8-Flash-Next RC5 (`qwen4_graph`) + DFlash2.

Constructs `embedding.onnx`, `dflash2.onnx`, `model.onnx` (plus context-tier variants up to 256K),
and all external `.data` / `ple/` weight files directly from the two Hugging Face checkpoints
(`Qwen3.8-Flash-Next` and `Qwen3.8-Flash-Next-DFlash2`) with zero dependency on any pre-exported
`.onnx` model.
"""

from __future__ import annotations

import base64
import dataclasses
import json
import math
import posixpath
import re
import struct
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper
from package_io import CheckpointTensorLoader, write_text_replacing
from rope import DEFAULT_ROPE, DRAFT_NAMES, TARGET_NAMES, RopeConfig, dflash_rope, target_rope
from tree_package import INT4_LM_HEAD, INT8_LM_HEAD, TREE_INPUT, TREE_POSITIONS

MODEL_BUILDER_DIR = Path(__file__).resolve().parents[3] / "src" / "python" / "py" / "models"
if str(MODEL_BUILDER_DIR) not in sys.path:
    sys.path.append(str(MODEL_BUILDER_DIR))
from quantization.quant_config import kv_cache_calibration_factor  # noqa: E402

ALIGN = 4096
PLE_INT8_SCALE = 0.000703105776
STRP_MAGIC = 0x50525453

DEFAULT_KV_SCALE_FILE = Path(__file__).with_name("kv_scales_int8_per_channel.json")


def _arch_to_dict(spec) -> dict:
    out = {}
    for f in dataclasses.fields(spec):
        val = getattr(spec, f.name)
        out[f.name] = list(val) if isinstance(val, tuple) else val
    return out


def _arch_from_dict(cls, data: dict):
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name in data:
            val = data[f.name]
            kwargs[f.name] = tuple(int(x) for x in val) if isinstance(val, (list, tuple)) else val
    return cls(**kwargs)


@dataclass(frozen=True)
class TargetArchSpec:
    vocab_size: int = 248320
    hidden_size: int = 2560
    num_hidden_layers: int = 48
    num_attention_heads: int = 24
    num_key_value_heads: int = 2
    head_dim: int = 256
    full_attention_interval: int = 4
    hc_count: int = 4
    hc_lowrank: int = 256
    linear_conv_kernel_dim: int = 4
    linear_num_key_heads: int = 16
    linear_key_head_dim: int = 128
    linear_num_value_heads: int = 48
    linear_value_head_dim: int = 128
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_compress_ratio: int = 4
    indexer_budget: int = 2048
    num_experts: int = 512
    num_experts_per_tok: int = 10
    moe_intermediate_size: int = 640
    shared_expert_intermediate_size: int = 640
    ple_layer_id: int = 1
    ple_embed_dim: int = 2560
    ple_n_heads: int = 16
    ple_head_dim: int = 160
    ple_heads_per_ngram: int = 8
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    eos_token_id: int = 248044
    bos_token_id: int = 248044
    dflash_tap_layers: tuple[int, ...] = (5, 15, 25, 35, 45)
    linear_bits: int = 8

    @property
    def hc_dim(self) -> int:
        return self.hc_count * self.hidden_size

    @property
    def gdn_qkv_dim(self) -> int:
        return (
            2 * self.linear_num_key_heads * self.linear_key_head_dim
            + self.linear_num_value_heads * self.linear_value_head_dim
        )

    @property
    def gdn_z_dim(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim

    @property
    def gdn_in_proj_dim(self) -> int:
        return self.gdn_qkv_dim + self.gdn_z_dim + 2 * self.linear_num_value_heads

    @property
    def gdn_capsule_per_transition(self) -> int:
        return (
            self.linear_num_value_heads
            + self.linear_num_key_heads * self.linear_key_head_dim
            + self.linear_num_value_heads * self.linear_value_head_dim
        )

    @property
    def qsa_q_gate_dim(self) -> int:
        return self.num_attention_heads * self.head_dim * 2

    @property
    def qsa_kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def qsa_attn_dim(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def indexer_qk_dim(self) -> int:
        return (self.indexer_n_heads + self.indexer_kv_heads) * self.indexer_head_dim

    @property
    def qsa_in_proj_dim(self) -> int:
        return self.indexer_qk_dim + self.qsa_q_gate_dim + 2 * self.qsa_kv_dim

    @property
    def ple_conv_state_length(self) -> int:
        return (self.ple_conv_kernel_size - 1) * self.ngram_size

    @property
    def full_attention_layers(self) -> tuple[int, ...]:
        step = self.full_attention_interval
        return tuple(range(step - 1, self.num_hidden_layers, step))

    @property
    def aux_hidden_size(self) -> int:
        return len(self.dflash_tap_layers) * self.hidden_size

    @property
    def is_qwen4_default(self) -> bool:
        return (
            self.num_hidden_layers == 48
            and self.hidden_size == 2560
            and self.num_experts == 512
            and self.num_attention_heads == 24
            and self.linear_num_value_heads == 48
        )

    def to_dict(self) -> dict:
        return _arch_to_dict(self)

    @classmethod
    def from_dict(cls, data: dict) -> TargetArchSpec:
        return _arch_from_dict(cls, data)

    @classmethod
    def from_hf_dir(
        cls, hf_dir: Path | None, dflash_dir: Path | None = None, *, linear_bits: int = 8
    ) -> TargetArchSpec:
        if hf_dir is None or not (Path(hf_dir) / "config.json").is_file():
            return cls(linear_bits=linear_bits)
        raw = json.loads((Path(hf_dir) / "config.json").read_text(encoding="utf-8"))
        tc = raw.get("text_config", raw)
        ple_ids = tc.get("ple_layer_ids") or [2]
        ple_layer_id = int(ple_ids[0]) - 1
        ngram_size = int(tc.get("ngram_size", 3))
        heads_per_ngram = int(tc.get("heads_per_ngram", 8))
        ple_n_heads = (ngram_size - 1) * heads_per_ngram
        hidden_size = int(tc.get("hidden_size", 2560))
        ple_embed_dim = int(tc.get("ple_embed_dim", hidden_size))
        ple_head_dim = ple_embed_dim // ple_n_heads
        tap_layers: tuple[int, ...] = (5, 15, 25, 35, 45)
        if dflash_dir is not None and (Path(dflash_dir) / "config.json").is_file():
            dcfg = json.loads((Path(dflash_dir) / "config.json").read_text(encoding="utf-8"))
            tids = dcfg.get("dflash_config", {}).get("target_layer_ids")
            if tids:
                tap_layers = tuple(int(x) for x in tids)
        eos_raw = tc.get("eos_token_id", 248044)
        eos_id = int(eos_raw[0]) if isinstance(eos_raw, list) else int(eos_raw)
        bos_raw = tc.get("bos_token_id", eos_id)
        bos_id = int(bos_raw) if bos_raw is not None else eos_id
        return cls(
            vocab_size=int(tc.get("vocab_size", 248320)),
            hidden_size=hidden_size,
            num_hidden_layers=int(tc.get("num_hidden_layers", 48)),
            num_attention_heads=int(tc.get("num_attention_heads", 24)),
            num_key_value_heads=int(tc.get("num_key_value_heads", 2)),
            head_dim=int(tc.get("head_dim", 256)),
            full_attention_interval=int(tc.get("full_attention_interval", 4)),
            hc_count=int(tc.get("hc_count", 4)),
            hc_lowrank=int(tc.get("hc_lowrank", 256)),
            linear_conv_kernel_dim=int(tc.get("linear_conv_kernel_dim", 4)),
            linear_num_key_heads=int(tc.get("linear_num_key_heads", 16)),
            linear_key_head_dim=int(tc.get("linear_key_head_dim", 128)),
            linear_num_value_heads=int(tc.get("linear_num_value_heads", 48)),
            linear_value_head_dim=int(tc.get("linear_value_head_dim", 128)),
            indexer_n_heads=int(tc.get("indexer_n_heads", 4)),
            indexer_kv_heads=int(tc.get("indexer_kv_heads", 1)),
            indexer_head_dim=int(tc.get("indexer_head_dim", 128)),
            indexer_compress_ratio=int(tc.get("indexer_compress_ratio", 4)),
            indexer_budget=int(tc.get("indexer_budget", 2048)),
            num_experts=int(tc.get("num_experts", 512)),
            num_experts_per_tok=int(tc.get("num_experts_per_tok", 10)),
            moe_intermediate_size=int(tc.get("moe_intermediate_size", 640)),
            shared_expert_intermediate_size=int(tc.get("shared_expert_intermediate_size", 640)),
            ple_layer_id=ple_layer_id,
            ple_embed_dim=ple_embed_dim,
            ple_n_heads=ple_n_heads,
            ple_head_dim=ple_head_dim,
            ple_heads_per_ngram=heads_per_ngram,
            ple_conv_kernel_size=int(tc.get("ple_conv_kernel_size", 4)),
            ngram_size=ngram_size,
            eos_token_id=eos_id,
            bos_token_id=bos_id,
            dflash_tap_layers=tap_layers,
            linear_bits=linear_bits,
        )


@dataclass(frozen=True)
class DFlashArchSpec:
    vocab_size: int = 248320
    hidden_size: int = 2560
    intermediate_size: int = 7680
    num_hidden_layers: int = 5
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    conv_group_size: int = 16
    block_size: int = 8
    num_draft_tokens: int = 7
    selector_rank: int = 256
    selector_top_k: int = 16
    sliding_window: int = 2048
    mask_token_id: int = 248077
    rope_theta: float = 10000.0
    is_causal: bool = False
    target_layer_ids: tuple[int, ...] = (5, 15, 25, 35, 45)

    @property
    def num_conv_groups(self) -> int:
        return self.hidden_size // self.conv_group_size

    @property
    def aux_hidden_size(self) -> int:
        return len(self.target_layer_ids) * self.hidden_size

    @property
    def q_dim(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def qkv_dim(self) -> int:
        return self.q_dim + 2 * self.kv_dim

    def to_dict(self) -> dict:
        return _arch_to_dict(self)

    @classmethod
    def from_dict(cls, data: dict) -> DFlashArchSpec:
        return _arch_from_dict(cls, data)

    @classmethod
    def from_hf_dir(cls, dflash_dir: Path | None) -> DFlashArchSpec:
        if dflash_dir is None or not (Path(dflash_dir) / "config.json").is_file():
            return cls()
        cfg = json.loads((Path(dflash_dir) / "config.json").read_text(encoding="utf-8"))
        dfl_cfg = cfg.get("dflash_config", {})
        block_size = int(dfl_cfg.get("block_size", cfg.get("block_size", 8)))
        tids = dfl_cfg.get("target_layer_ids")
        rope_params = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
        rope_theta = float(rope_params.get("rope_theta", cfg.get("rope_theta", 10000.0)))
        return cls(
            vocab_size=int(cfg.get("vocab_size", 248320)),
            hidden_size=int(cfg.get("hidden_size", 2560)),
            intermediate_size=int(cfg.get("intermediate_size", 7680)),
            num_hidden_layers=int(cfg.get("num_hidden_layers", 5)),
            num_attention_heads=int(cfg.get("num_attention_heads", 32)),
            num_key_value_heads=int(cfg.get("num_key_value_heads", 8)),
            head_dim=int(cfg.get("head_dim", 128)),
            conv_group_size=int(dfl_cfg.get("conv_group_size", 16)),
            block_size=block_size,
            num_draft_tokens=block_size - 1,
            selector_rank=int(dfl_cfg.get("selector_rank", 256)),
            selector_top_k=int(dfl_cfg.get("selector_top_k", 16)),
            sliding_window=int(cfg.get("sliding_window", 2048)),
            mask_token_id=int(dfl_cfg.get("mask_token_id", 248077)),
            rope_theta=rope_theta,
            is_causal=bool(cfg.get("is_causal", False)),
            target_layer_ids=tuple(int(x) for x in tids) if tids else (5, 15, 25, 35, 45),
        )


DEFAULT_TARGET_ARCH = TargetArchSpec()
DEFAULT_DFLASH_ARCH = DFlashArchSpec()


def align_up(val: int, align: int = ALIGN) -> int:
    return (val + align - 1) // align * align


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


def make_bf16_tensor(name: str, u16_arr: np.ndarray, dims: list[int]) -> TensorProto:
    t = TensorProto()
    t.name = name
    t.data_type = TensorProto.BFLOAT16
    t.dims.extend(dims)
    t.raw_data = np.ascontiguousarray(u16_arr, dtype=np.uint16).tobytes()
    return t


def load_calibrated_kv_scales(
    kv_scale_file: Path | None = None, arch: TargetArchSpec = DEFAULT_TARGET_ARCH
) -> dict[str, np.ndarray]:
    """Return `{'node_GuardedDSA_{4..}_{k,v}_scale': float32[qsa_kv_dim]}` from `kv_scale_file` (or `DEFAULT_KV_SCALE_FILE`).

    The embedded `DEFAULT_KV_SCALE_FILE` is calibrated for Qwen3.8 only; other targets must supply their own calibrated
    INT8 per-channel scales, since unit scales would silently truncate the INT8 K/V cache.
    """
    qsa_layers = arch.full_attention_layers
    if kv_scale_file is None and not arch.is_qwen4_default:
        raise ValueError(
            "The target graph stores its sparse-attention K/V cache as INT8, and the embedded calibrated scales only "
            "cover Qwen3.8-Flash-Next. Pass --kv-scale-file with calibrated per-channel INT8 K/V scales for this "
            f"architecture (layer_ids {list(qsa_layers)}, {arch.qsa_kv_dim} channels per layer)."
        )
    scale_path = DEFAULT_KV_SCALE_FILE if kv_scale_file is None else Path(kv_scale_file)
    data = json.loads(scale_path.read_text(encoding="utf-8"))
    factor = kv_cache_calibration_factor(data.get("qmax"), "int8_per_channel")
    layer_ids = []
    for x in data["layer_ids"]:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not float(x).is_integer():
            raise ValueError(f"KV scale file {scale_path} has non-integral layer id {x!r}")
        layer_ids.append(int(x))
    duplicates = sorted({lid for lid in layer_ids if layer_ids.count(lid) > 1})
    if duplicates:
        raise ValueError(f"KV scale file {scale_path} lists layer ids {duplicates} more than once")
    k_map = {lid: np.asarray(s, dtype=np.float32) for lid, s in zip(layer_ids, data["scales"]["k_scales"], strict=True)}
    v_map = {lid: np.asarray(s, dtype=np.float32) for lid, s in zip(layer_ids, data["scales"]["v_scales"], strict=True)}
    missing = [lid for lid in qsa_layers if lid not in k_map or lid not in v_map]
    if missing:
        raise ValueError(f"KV scale file {scale_path} has no scales for full-attention layers {missing}")
    out = {}
    for idx, lid in enumerate(qsa_layers, start=4):
        for kind, source in (("k", k_map[lid]), ("v", v_map[lid])):
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                arr = (source.astype(np.float64) * factor).astype(np.float32)
            if arr.shape != (arch.qsa_kv_dim,):
                raise ValueError(
                    f"KV scale file {scale_path} layer {lid} {kind}_scales has shape {arr.shape}; "
                    f"expected ({arch.qsa_kv_dim},)"
                )
            if not (np.isfinite(arr).all() and (arr > 0).all()):
                raise ValueError(
                    f"KV scale file {scale_path} layer {lid} {kind}_scales must be finite and strictly positive"
                )
            out[f"node_GuardedDSA_{idx}_{kind}_scale"] = arr
    return out


class BinaryBlobWriter:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.rel_name = path.name
        self.fh = open(path, "wb")  # noqa: SIM115
        self.pos = 0

    def write_aligned(self, raw: bytes, dtype: int, dims: list[int], align: int = ALIGN) -> dict:
        aligned = align_up(self.pos, align) if align > 1 else self.pos
        if aligned > self.pos:
            self.fh.write(b"\x00" * (aligned - self.pos))
            self.pos = aligned
        off = self.pos
        self.fh.write(raw)
        self.pos += len(raw)
        return {
            "location": self.rel_name,
            "offset": off,
            "length": len(raw),
            "dtype": dtype,
            "dims": list(dims),
        }

    def close(self) -> None:
        self.fh.close()


def layer_base_node_id(layer_idx: int) -> int:
    """Return the canonical ONNX node-ID base for `layer_idx` in `0..47`."""
    base = 87
    for i in range(1, layer_idx + 1):
        if i == 1:
            base += 149
        else:
            base += 147 if ((i - 1) % 4 == 3) else 109
    return base


def build_embedding_model_proto(vocab_size: int = 248320, hidden_size: int = 2560) -> onnx.ModelProto:
    """Procedurally construct `embedding.onnx` (per-row INT8 Gather + FP32 scale dequant -> BF16)."""
    i8_bytes = vocab_size * hidden_size
    s_bytes = vocab_size * 4
    inits = [
        make_ext_init(
            "model.embed_tokens.weight", "embedding.onnx.data", 0, i8_bytes, TensorProto.INT8, [vocab_size, hidden_size]
        ),
        make_ext_init(
            "model.embed_tokens.scales", "embedding.onnx.data", i8_bytes, s_bytes, TensorProto.FLOAT, [vocab_size, 1]
        ),
    ]
    nodes = [
        helper.make_node(
            "Gather", ["model.embed_tokens.weight", "input_ids"], ["embed_i8"], name="Gather_weight", axis=0
        ),
        helper.make_node("Cast", ["embed_i8"], ["embed_f32"], name="Cast_weight_f32", to=TensorProto.FLOAT),
        helper.make_node(
            "Gather", ["model.embed_tokens.scales", "input_ids"], ["scale_f32"], name="Gather_scale", axis=0
        ),
        helper.make_node("Mul", ["embed_f32", "scale_f32"], ["out_f32"], name="Mul_dequant"),
        helper.make_node("Cast", ["out_f32"], ["inputs_embeds"], name="Cast_out_bf16", to=TensorProto.BFLOAT16),
    ]
    graph = helper.make_graph(
        nodes,
        "int8_embedding_graph",
        [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["num_tokens"])],
        [helper.make_tensor_value_info("inputs_embeds", TensorProto.BFLOAT16, ["num_tokens", hidden_size])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model


def build_dflash2_model_proto(
    tensor_locations: dict[str, dict],
    base_kernels_u16: dict[str, np.ndarray],
    *,
    block_size: int = 8,
    num_draft_tokens: int = 7,
    selector_top_k: int = 16,
    sliding_window: int = 2048,
    dflash_arch: DFlashArchSpec = DEFAULT_DFLASH_ARCH,
    selector_depth_scales: tuple[np.ndarray, np.ndarray] | None = None,
) -> onnx.ModelProto:
    """Procedurally construct the `dflash2.onnx` block-diffusion speculative drafter graph.

    `selector_depth_scales`, the unary and pair scales of a UBTree selector per draft depth, weighs the two terms of
    `draft_scores`; DFlash2 adds them unscaled. The drafter scores with its own INT4 LM head (`INT4_LM_HEAD`) when
    `tensor_locations` has one, otherwise with the target's INT8 LM head.
    """
    eps = 9.999999974752427e-07
    h_dim = dflash_arch.hidden_size
    inter_dim = dflash_arch.intermediate_size
    n_layers = dflash_arch.num_hidden_layers
    n_heads = dflash_arch.num_attention_heads
    n_kv_heads = dflash_arch.num_key_value_heads
    head_dim = dflash_arch.head_dim
    conv_g = dflash_arch.conv_group_size
    n_groups = dflash_arch.num_conv_groups
    aux_dim = dflash_arch.aux_hidden_size
    q_dim = dflash_arch.q_dim
    qkv_dim = dflash_arch.qkv_dim
    sel_rank = dflash_arch.selector_rank
    vocab_size = dflash_arch.vocab_size

    shape_4d_name = f"dflash2.shape_m1_4_{n_groups}_1"
    shape_3d_name = f"dflash2.shape_m1_4_{h_dim}"
    shape_2d_name = f"dflash2.shape_m1_{h_dim}"
    zero_row_name = f"dflash2.zero_row_1x{h_dim}"
    int4_lm_head = INT4_LM_HEAD[0] in tensor_locations

    pair_scores, unary_scores = "/dflash2/selector/pair_cast/output_0", "/dflash2/selector/unary4/output_0"
    depth_scale_nodes: list[onnx.NodeProto] = []
    depth_scale_inits: list[TensorProto] = []
    if selector_depth_scales is not None:
        for term, scores, scales in zip(
            ("unary", "pair"), (unary_scores, pair_scores), selector_depth_scales, strict=True
        ):
            values = np.asarray(scales, dtype=np.float32)
            if values.shape != (num_draft_tokens,):
                raise ValueError(f"The selector needs {num_draft_tokens} {term} depth scales, got {values.shape}")
            name = f"/dflash2/selector/{term}_scale"
            depth_scale_inits.append(
                numpy_helper.from_array(values.reshape(1, -1, 1, 1), f"dflash2.selector.{term}_scale")
            )
            depth_scale_nodes.append(
                helper.make_node("Mul", [scores, f"dflash2.selector.{term}_scale"], [f"{name}/output_0"], name=name)
            )
        unary_scores, pair_scores = (node.output[0] for node in depth_scale_nodes)

    def make_const(name: str, arr) -> onnx.NodeProto:
        return helper.make_node(
            "Constant",
            [],
            [name],
            name=f"{name}/Constant",
            value=numpy_helper.from_array(np.asarray(arr, dtype=np.int64), name=name),
        )

    nodes: list[onnx.NodeProto] = [
        helper.make_node(
            "Cast",
            ["aux_hidden_states"],
            ["/dflash2/aux/Cast/output_0"],
            name="/dflash2/aux/Cast",
            to=TensorProto.BFLOAT16,
        ),
        helper.make_node(
            "MatMulNBits",
            ["/dflash2/aux/Cast/output_0", "dflash2.fc.MatMul.weight.qweight", "dflash2.fc.MatMul.weight.scales"],
            ["/dflash2/fc/MatMul/output_0"],
            name="/dflash2/fc/MatMul",
            domain="com.microsoft",
            K=aux_dim,
            N=h_dim,
            accuracy_level=0,
            bits=4,
            block_size=32,
            weight_prepacked=1,
        ),
        helper.make_node(
            "SimplifiedLayerNormalization",
            ["/dflash2/fc/MatMul/output_0", "dflash2.hidden_norm.weight"],
            ["/dflash2/hidden_norm/output_0"],
            name="/dflash2/hidden_norm",
            axis=-1,
            epsilon=eps,
            stash_type=1,
        ),
        helper.make_node(
            "Gather",
            ["model.embed_tokens.weight", "input_ids"],
            ["/dflash2/embed_tokens/Gather_i8/output_0"],
            name="/dflash2/embed_tokens/Gather_i8",
            axis=0,
        ),
        helper.make_node(
            "Gather",
            ["model.embed_tokens.weight.row_scales", "input_ids"],
            ["/dflash2/embed_tokens/Gather_scale/output_0"],
            name="/dflash2/embed_tokens/Gather_scale",
            axis=0,
        ),
        helper.make_node(
            "Cast",
            ["/dflash2/embed_tokens/Gather_i8/output_0"],
            ["/dflash2/embed_tokens/Cast_f32/output_0"],
            name="/dflash2/embed_tokens/Cast_f32",
            to=TensorProto.FLOAT,
        ),
        helper.make_node(
            "Mul",
            ["/dflash2/embed_tokens/Cast_f32/output_0", "/dflash2/embed_tokens/Gather_scale/output_0"],
            ["/dflash2/embed_tokens/Mul_dequant/output_0"],
            name="/dflash2/embed_tokens/Mul_dequant",
        ),
        helper.make_node(
            "Cast",
            ["/dflash2/embed_tokens/Mul_dequant/output_0"],
            ["/dflash2/embed_tokens/Cast/output_0"],
            name="/dflash2/embed_tokens/Cast",
            to=TensorProto.BFLOAT16,
        ),
        make_const("dflash2.const.0", 0),
        make_const("dflash2.const.1", 1),
        make_const("dflash2.const.2", block_size),
        make_const("dflash2.const.3", [-1, 1]),
    ]

    def emit_conv_prepare(lid: int, kind: str, norm_out: str) -> tuple[str, str, str]:
        pfx = f"/dflash2/layers.{lid}/{kind}"
        mm_out = f"{pfx}/kernel_projection/MatMul/output_0"
        r4d = f"{pfx}/kernel_projection/Reshape4D_out"
        add4d = f"{pfx}/kernel_projection/AddAll_out"
        masked4d = f"{pfx}/kernel_projection/MaskTap1_out"
        r3d = f"{pfx}/kernel_projection/Reshape3D_out"
        s0, s1, s2, s3 = [f"{pfx}/kernel_projection/SplitAll_{k}" for k in range(4)]
        c_p0 = f"{pfx}/prepare/coef0/Reshape/output_0"
        c_p1 = f"{pfx}/prepare/coef1/Reshape/output_0"
        c_f0 = f"{pfx}/finish/coef0/Reshape/output_0"
        c_f1 = f"{pfx}/finish/coef1/Reshape/output_0"
        nodes.extend(
            [
                helper.make_node(
                    "MatMul",
                    [norm_out, f"dflash2.layers.{lid}.{kind}.kernel_projection.MatMul.weight"],
                    [mm_out],
                    name=f"{pfx}/kernel_projection/MatMul",
                ),
                helper.make_node("Reshape", [mm_out, shape_4d_name], [r4d], name=f"{pfx}/kernel_projection/Reshape4D"),
                helper.make_node(
                    "Add",
                    [f"{pfx}/base_kernel_all_1x4x{n_groups}x{conv_g}", r4d],
                    [add4d],
                    name=f"{pfx}/kernel_projection/AddAll",
                ),
                helper.make_node(
                    "Mul",
                    [add4d, "dflash2.conv_tap_mask_1x8x4x1x1"],
                    [masked4d],
                    name=f"{pfx}/kernel_projection/MaskTap1",
                ),
                helper.make_node(
                    "Reshape", [masked4d, shape_3d_name], [r3d], name=f"{pfx}/kernel_projection/Reshape3D"
                ),
                helper.make_node(
                    "Split",
                    [r3d, "dflash2.split_4x1"],
                    [s0, s1, s2, s3],
                    name=f"{pfx}/kernel_projection/SplitAll",
                    axis=1,
                ),
                helper.make_node("Reshape", [s0, shape_2d_name], [c_p0], name=f"{pfx}/prepare/coef0/Reshape2D"),
                helper.make_node("Reshape", [s1, shape_2d_name], [c_p1], name=f"{pfx}/prepare/coef1/Reshape2D"),
                helper.make_node("Reshape", [s2, shape_2d_name], [c_f0], name=f"{pfx}/finish/coef0/Reshape2D"),
                helper.make_node("Reshape", [s3, shape_2d_name], [c_f1], name=f"{pfx}/finish/coef1/Reshape2D"),
            ]
        )
        if lid == 0 and kind == "attention_conv":
            nodes.extend(
                [
                    make_const("dflash2.const.4", [-1, 4, n_groups]),
                    make_const("dflash2.const.5", [-1, n_groups, 1]),
                    make_const("dflash2.const.6", [-1, h_dim]),
                ]
            )
        nodes.append(
            helper.make_node(
                "Mul", [norm_out, c_p0], [f"{pfx}/prepare/term0/Mul/output_0"], name=f"{pfx}/prepare/term0/Mul"
            )
        )
        if lid == 0 and kind == "attention_conv":
            nodes.extend(
                [
                    make_const("dflash2.const.7", [0]),
                    make_const("dflash2.const.8", [1]),
                    make_const("dflash2.const.9", [-1]),
                ]
            )
        nodes.extend(
            [
                helper.make_node(
                    "Slice",
                    [norm_out, "dflash2.const.7", "dflash2.const.9", "dflash2.const.7"],
                    [f"{pfx}/prepare/shift1/Slice/output_0"],
                    name=f"{pfx}/prepare/shift1/Slice",
                ),
                helper.make_node(
                    "Concat",
                    [zero_row_name, f"{pfx}/prepare/shift1/Slice/output_0"],
                    [f"{pfx}/prepare/shift1/Concat/output_0"],
                    name=f"{pfx}/prepare/shift1/Concat",
                    axis=0,
                ),
                helper.make_node(
                    "Mul",
                    [f"{pfx}/prepare/shift1/Concat/output_0", c_p1],
                    [f"{pfx}/prepare/term1/Mul/output_0"],
                    name=f"{pfx}/prepare/term1/Mul",
                ),
                helper.make_node(
                    "Add",
                    [f"{pfx}/prepare/term0/Mul/output_0", f"{pfx}/prepare/term1/Mul/output_0"],
                    [f"{pfx}/prepare/sum1/Add/output_0"],
                    name=f"{pfx}/prepare/sum1/Add",
                ),
            ]
        )
        return f"{pfx}/prepare/sum1/Add/output_0", c_f0, c_f1

    def emit_conv_finish(lid: int, kind: str, body_out: str, c_f0: str, c_f1: str) -> str:
        pfx = f"/dflash2/layers.{lid}/{kind}"
        nodes.extend(
            [
                helper.make_node(
                    "Mul", [body_out, c_f0], [f"{pfx}/finish/term0/Mul/output_0"], name=f"{pfx}/finish/term0/Mul"
                ),
                helper.make_node(
                    "Slice",
                    [body_out, "dflash2.const.7", "dflash2.const.9", "dflash2.const.7"],
                    [f"{pfx}/finish/shift1/Slice/output_0"],
                    name=f"{pfx}/finish/shift1/Slice",
                ),
                helper.make_node(
                    "Concat",
                    [zero_row_name, f"{pfx}/finish/shift1/Slice/output_0"],
                    [f"{pfx}/finish/shift1/Concat/output_0"],
                    name=f"{pfx}/finish/shift1/Concat",
                    axis=0,
                ),
                helper.make_node(
                    "Mul",
                    [f"{pfx}/finish/shift1/Concat/output_0", c_f1],
                    [f"{pfx}/finish/term1/Mul/output_0"],
                    name=f"{pfx}/finish/term1/Mul",
                ),
                helper.make_node(
                    "Add",
                    [f"{pfx}/finish/term0/Mul/output_0", f"{pfx}/finish/term1/Mul/output_0"],
                    [f"{pfx}/finish/sum1/Add/output_0"],
                    name=f"{pfx}/finish/sum1/Add",
                ),
            ]
        )
        return f"{pfx}/finish/sum1/Add/output_0"

    prev_res = "/dflash2/embed_tokens/Cast/output_0"
    prev_mlp_sum = ""
    for lid in range(n_layers):
        in_norm = f"/dflash2/layers.{lid}/input_layernorm/output_0"
        if lid == 0:
            nodes.append(
                helper.make_node(
                    "SimplifiedLayerNormalization",
                    [prev_res, "dflash2.layers.0.input_layernorm.weight"],
                    [in_norm],
                    name="/dflash2/layers.0/input_layernorm",
                    axis=-1,
                    epsilon=eps,
                    stash_type=1,
                )
            )
            attn_res_base = prev_res
        else:
            attn_res_base = f"/dflash2/layers.{lid}/input_layernorm/output_3"
            nodes.append(
                helper.make_node(
                    "SkipSimplifiedLayerNormalization",
                    [prev_res, prev_mlp_sum, f"dflash2.layers.{lid}.input_layernorm.weight"],
                    [in_norm, "", "", attn_res_base],
                    name=f"/dflash2/layers.{lid}/input_layernorm",
                    domain="com.microsoft",
                    epsilon=eps,
                )
            )

        prep_attn, cf0, cf1 = emit_conv_prepare(lid, "attention_conv", in_norm)
        nodes.extend(
            [
                helper.make_node(
                    "Concat",
                    [prep_attn, "/dflash2/hidden_norm/output_0"],
                    [f"/dflash2/layers.{lid}/attn/qkv_rows/Concat/output_0"],
                    name=f"/dflash2/layers.{lid}/attn/qkv_rows/Concat",
                    axis=0,
                ),
                helper.make_node(
                    "MatMulNBits",
                    [
                        f"/dflash2/layers.{lid}/attn/qkv_rows/Concat/output_0",
                        f"dflash2.layers.{lid}.attn.qkv_proj.MatMul.weight.qweight",
                        f"dflash2.layers.{lid}.attn.qkv_proj.MatMul.weight.scales",
                    ],
                    [f"/dflash2/layers.{lid}/attn/qkv_proj/MatMul/output_0"],
                    name=f"/dflash2/layers.{lid}/attn/qkv_proj/MatMul",
                    domain="com.microsoft",
                    K=h_dim,
                    N=qkv_dim,
                    accuracy_level=0,
                    bits=4,
                    block_size=32,
                    weight_prepacked=1,
                ),
                helper.make_node(
                    "Gather",
                    [f"/dflash2/layers.{lid}/attn/qkv_proj/MatMul/output_0", "qkv_row_map"],
                    [f"/dflash2/layers.{lid}/attn/qkv_gather/output_0"],
                    name=f"/dflash2/layers.{lid}/attn/qkv_gather",
                ),
                helper.make_node(
                    "PagedAttention",
                    [
                        f"/dflash2/layers.{lid}/attn/qkv_gather/output_0",
                        "",
                        "",
                        f"past_key_values.{lid}.key",
                        f"past_key_values.{lid}.value",
                        "cumulative_sequence_lengths",
                        "past_sequence_lengths",
                        "block_table",
                        "dflash2.cos_cache",
                        "dflash2.sin_cache",
                        "",
                        "",
                        f"dflash2.layers.{lid}.self_attn.q_norm.weight",
                        f"dflash2.layers.{lid}.self_attn.k_norm.weight",
                        "",
                        "",
                        "attention_metadata",
                    ],
                    [
                        f"/dflash2/layers.{lid}/attn/PagedAttention/output_0",
                        f"present.{lid}.key",
                        f"present.{lid}.value",
                    ],
                    name=f"/dflash2/layers.{lid}/attn/PagedAttention",
                    domain="com.microsoft",
                    num_heads=n_heads,
                    kv_num_heads=n_kv_heads,
                    local_window_size=sliding_window,
                    is_causal=1 if dflash_arch.is_causal else 0,
                    do_rotary=1,
                    rotary_interleaved=0,
                    qk_norm_epsilon=eps,
                ),
                helper.make_node(
                    "Gather",
                    [f"/dflash2/layers.{lid}/attn/PagedAttention/output_0", "block_row_index"],
                    [f"/dflash2/layers.{lid}/attn/out_gather/output_0"],
                    name=f"/dflash2/layers.{lid}/attn/out_gather",
                ),
                helper.make_node(
                    "MatMulNBits",
                    [
                        f"/dflash2/layers.{lid}/attn/out_gather/output_0",
                        f"dflash2.layers.{lid}.attn.o_proj.MatMul.weight.qweight",
                        f"dflash2.layers.{lid}.attn.o_proj.MatMul.weight.scales",
                    ],
                    [f"/dflash2/layers.{lid}/attn/o_proj/MatMul/output_0"],
                    name=f"/dflash2/layers.{lid}/attn/o_proj/MatMul",
                    domain="com.microsoft",
                    K=q_dim,
                    N=h_dim,
                    accuracy_level=0,
                    bits=4,
                    block_size=32,
                    weight_prepacked=1,
                ),
            ]
        )
        attn_sum = emit_conv_finish(
            lid, "attention_conv", f"/dflash2/layers.{lid}/attn/o_proj/MatMul/output_0", cf0, cf1
        )
        post_norm = f"/dflash2/layers.{lid}/post_attention_layernorm/output_0"
        post_res = f"/dflash2/layers.{lid}/post_attention_layernorm/output_3"
        nodes.append(
            helper.make_node(
                "SkipSimplifiedLayerNormalization",
                [attn_res_base, attn_sum, f"dflash2.layers.{lid}.post_attention_layernorm.weight"],
                [post_norm, "", "", post_res],
                name=f"/dflash2/layers.{lid}/post_attention_layernorm",
                domain="com.microsoft",
                epsilon=eps,
            )
        )

        prep_mlp, m_cf0, m_cf1 = emit_conv_prepare(lid, "mlp_conv", post_norm)
        nodes.append(
            helper.make_node(
                "MatMulNBits",
                [
                    prep_mlp,
                    f"dflash2.layers.{lid}.mlp.gate_up_proj.MatMul.weight.qweight",
                    f"dflash2.layers.{lid}.mlp.gate_up_proj.MatMul.weight.scales",
                ],
                [f"/dflash2/layers.{lid}/mlp/gate_up_proj/MatMul/output_0"],
                name=f"/dflash2/layers.{lid}/mlp/gate_up_proj/MatMul",
                domain="com.microsoft",
                K=h_dim,
                N=2 * inter_dim,
                accuracy_level=0,
                bits=4,
                block_size=32,
                weight_prepacked=1,
            )
        )
        if lid == 0:
            nodes.append(make_const("dflash2.const.10", [inter_dim, inter_dim]))
        nodes.extend(
            [
                helper.make_node(
                    "SwiGLU",
                    [f"/dflash2/layers.{lid}/mlp/gate_up_proj/MatMul/output_0"],
                    [f"/dflash2/layers.{lid}/mlp/act/MulUp/output_0"],
                    name=f"/dflash2/layers.{lid}/mlp/act/SwiGLU",
                    domain="com.microsoft",
                ),
                helper.make_node(
                    "MatMulNBits",
                    [
                        f"/dflash2/layers.{lid}/mlp/act/MulUp/output_0",
                        f"dflash2.layers.{lid}.mlp.down_proj.MatMul.weight.qweight",
                        f"dflash2.layers.{lid}.mlp.down_proj.MatMul.weight.scales",
                    ],
                    [f"/dflash2/layers.{lid}/mlp/down_proj/MatMul/output_0"],
                    name=f"/dflash2/layers.{lid}/mlp/down_proj/MatMul",
                    domain="com.microsoft",
                    K=inter_dim,
                    N=h_dim,
                    accuracy_level=0,
                    bits=4,
                    block_size=32,
                    weight_prepacked=1,
                ),
            ]
        )
        prev_mlp_sum = emit_conv_finish(
            lid, "mlp_conv", f"/dflash2/layers.{lid}/mlp/down_proj/MatMul/output_0", m_cf0, m_cf1
        )
        prev_res = post_res

    nodes.extend(
        [
            helper.make_node(
                "SkipSimplifiedLayerNormalization",
                [prev_res, prev_mlp_sum, "dflash2.norm.weight"],
                ["/dflash2/norm/output_0"],
                name="/dflash2/norm",
                domain="com.microsoft",
                epsilon=eps,
            ),
            make_const("dflash2.const.11", [-1, block_size, h_dim]),
            helper.make_node(
                "Reshape",
                ["/dflash2/norm/output_0", "dflash2.const.11"],
                ["/dflash2/select/Reshape/output_0"],
                name="/dflash2/select/Reshape",
            ),
            make_const("dflash2.const.12", [block_size]),
            helper.make_node(
                "Slice",
                ["/dflash2/select/Reshape/output_0", "dflash2.const.8", "dflash2.const.12", "dflash2.const.8"],
                ["/dflash2/select/Slice/output_0"],
                name="/dflash2/select/Slice",
            ),
            helper.make_node(
                "Reshape",
                ["/dflash2/select/Slice/output_0", "dflash2.const.6"],
                ["/dflash2/select/Flatten/output_0"],
                name="/dflash2/select/Flatten",
            ),
            helper.make_node(
                "MatMulNBits",
                ["/dflash2/select/Flatten/output_0", *(INT4_LM_HEAD if int4_lm_head else INT8_LM_HEAD)],
                ["/lm_head/MatMul/output_0"],
                name="/lm_head/MatMul",
                domain="com.microsoft",
                K=h_dim,
                N=vocab_size,
                accuracy_level=0,
                bits=4 if int4_lm_head else 8,
                block_size=32,
                weight_prepacked=1,
            ),
            helper.make_node(
                "Cast",
                ["/lm_head/MatMul/output_0"],
                ["/dflash2/topk/Cast/output_0"],
                name="/dflash2/topk/Cast",
                to=TensorProto.FLOAT,
            ),
            make_const("dflash2.const.13", [selector_top_k]),
            helper.make_node(
                "TopK",
                ["/dflash2/topk/Cast/output_0", "dflash2.const.13"],
                ["/dflash2/topk/values", "/dflash2/topk/indices"],
                name="/dflash2/topk/TopK",
                axis=-1,
                largest=1,
                sorted=1,
            ),
            make_const("dflash2.const.14", [-1, num_draft_tokens, selector_top_k]),
            helper.make_node(
                "Reshape",
                ["/dflash2/topk/indices", "dflash2.const.14"],
                ["/dflash2/topk/cand/output_0"],
                name="/dflash2/topk/cand",
            ),
            helper.make_node(
                "Reshape",
                ["/dflash2/topk/values", "dflash2.const.14"],
                ["/dflash2/topk/unary/output_0"],
                name="/dflash2/topk/unary",
            ),
            helper.make_node(
                "MatMul",
                ["/dflash2/select/Flatten/output_0", "dflash2.selector.hidden_projection.MatMul.weight"],
                ["/dflash2/selector/hidden_projection/MatMul/output_0"],
                name="/dflash2/selector/hidden_projection/MatMul",
            ),
            make_const("dflash2.const.15", [-1, num_draft_tokens, 1, sel_rank]),
            helper.make_node(
                "Reshape",
                ["/dflash2/selector/hidden_projection/MatMul/output_0", "dflash2.const.15"],
                ["/dflash2/selector/hp/output_0"],
                name="/dflash2/selector/hp",
            ),
            make_const("dflash2.const.16", [-1, block_size]),
            helper.make_node(
                "Reshape",
                ["input_ids", "dflash2.const.16"],
                ["/dflash2/selector/ids/output_0"],
                name="/dflash2/selector/ids",
            ),
            helper.make_node(
                "Slice",
                ["/dflash2/selector/ids/output_0", "dflash2.const.7", "dflash2.const.8", "dflash2.const.8"],
                ["/dflash2/selector/anchor/output_0"],
                name="/dflash2/selector/anchor",
            ),
            make_const("dflash2.const.17", [-1, 1, 1]),
            helper.make_node(
                "Reshape",
                ["/dflash2/selector/anchor/output_0", "dflash2.const.17"],
                ["/dflash2/selector/anchor3/output_0"],
                name="/dflash2/selector/anchor3",
            ),
            make_const("dflash2.const.18", [1, 1, selector_top_k]),
            helper.make_node(
                "Tile",
                ["/dflash2/selector/anchor3/output_0", "dflash2.const.18"],
                ["/dflash2/selector/anchor_tile/output_0"],
                name="/dflash2/selector/anchor_tile",
            ),
            make_const("dflash2.const.19", [num_draft_tokens - 1]),
            helper.make_node(
                "Slice",
                ["/dflash2/topk/cand/output_0", "dflash2.const.7", "dflash2.const.19", "dflash2.const.8"],
                ["/dflash2/selector/prev_tail/output_0"],
                name="/dflash2/selector/prev_tail",
            ),
            helper.make_node(
                "Concat",
                ["/dflash2/selector/anchor_tile/output_0", "/dflash2/selector/prev_tail/output_0"],
                ["/dflash2/selector/prev/output_0"],
                name="/dflash2/selector/prev",
                axis=1,
            ),
            helper.make_node(
                "Gather",
                ["dflash2.candidate_selector.predecessor_codebook", "/dflash2/selector/prev/output_0"],
                ["/dflash2/selector/pred_gather/output_0"],
                name="/dflash2/selector/pred_gather",
            ),
            helper.make_node(
                "Gather",
                ["dflash2.candidate_selector.successor_codebook", "/dflash2/topk/cand/output_0"],
                ["/dflash2/selector/succ_gather/output_0"],
                name="/dflash2/selector/succ_gather",
            ),
            helper.make_node(
                "Mul",
                ["/dflash2/selector/pred_gather/output_0", "/dflash2/selector/hp/output_0"],
                ["/dflash2/selector/pw/output_0"],
                name="/dflash2/selector/pw",
            ),
            helper.make_node(
                "Transpose",
                ["/dflash2/selector/succ_gather/output_0"],
                ["/dflash2/selector/succ_t/output_0"],
                name="/dflash2/selector/succ_t",
                perm=[0, 1, 3, 2],
            ),
            helper.make_node(
                "MatMul",
                ["/dflash2/selector/pw/output_0", "/dflash2/selector/succ_t/output_0"],
                ["/dflash2/selector/pair/output_0"],
                name="/dflash2/selector/pair",
            ),
            helper.make_node(
                "Cast",
                ["/dflash2/selector/pair/output_0"],
                ["/dflash2/selector/pair_cast/output_0"],
                name="/dflash2/selector/pair_cast",
                to=TensorProto.FLOAT,
            ),
            make_const("dflash2.const.20", [-1, num_draft_tokens, 1, selector_top_k]),
            helper.make_node(
                "Reshape",
                ["/dflash2/topk/unary/output_0", "dflash2.const.20"],
                ["/dflash2/selector/unary4/output_0"],
                name="/dflash2/selector/unary4",
            ),
            *depth_scale_nodes,
            helper.make_node(
                "Add",
                [pair_scores, unary_scores],
                ["draft_scores"],
                name="/dflash2/selector/scores",
            ),
            helper.make_node(
                "Cast",
                ["/dflash2/topk/cand/output_0"],
                ["draft_candidate_ids"],
                name="/dflash2/selector/cand_cast",
                to=TensorProto.INT32,
            ),
        ]
    )

    inputs = [
        helper.make_tensor_value_info("aux_hidden_states", TensorProto.BFLOAT16, ["num_ctx", aux_dim]),
        helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["num_block"]),
        helper.make_tensor_value_info("qkv_row_map", TensorProto.INT32, ["num_tokens"]),
        helper.make_tensor_value_info("block_row_index", TensorProto.INT32, ["num_block"]),
        helper.make_tensor_value_info("cumulative_sequence_lengths", TensorProto.INT32, ["batch_size + 1"]),
        helper.make_tensor_value_info("past_sequence_lengths", TensorProto.INT32, ["batch_size"]),
        helper.make_tensor_value_info("block_table", TensorProto.INT32, ["batch_size", "max_num_blocks"]),
        helper.make_tensor_value_info("attention_metadata", TensorProto.INT32, [3]),
    ]
    for lid in range(n_layers):
        inputs.append(
            helper.make_tensor_value_info(
                f"past_key_values.{lid}.key", TensorProto.BFLOAT16, ["num_blocks", 128, n_kv_heads, head_dim]
            )
        )
        inputs.append(
            helper.make_tensor_value_info(
                f"past_key_values.{lid}.value", TensorProto.BFLOAT16, ["num_blocks", 128, n_kv_heads, head_dim]
            )
        )

    outputs = [
        helper.make_tensor_value_info(
            "draft_candidate_ids", TensorProto.INT32, ["batch_size", num_draft_tokens, selector_top_k]
        ),
        helper.make_tensor_value_info(
            "draft_scores", TensorProto.FLOAT, ["batch_size", num_draft_tokens, selector_top_k, selector_top_k]
        ),
    ]
    for lid in range(n_layers):
        outputs.append(
            helper.make_tensor_value_info(
                f"present.{lid}.key", TensorProto.BFLOAT16, ["num_blocks", 128, n_kv_heads, head_dim]
            )
        )
        outputs.append(
            helper.make_tensor_value_info(
                f"present.{lid}.value", TensorProto.BFLOAT16, ["num_blocks", 128, n_kv_heads, head_dim]
            )
        )

    mask_f32 = np.ones((1, block_size, 4, 1, 1), dtype=np.float32)
    mask_f32[0, 0, 1, 0, 0] = 0.0
    mask_f32[0, 0, 3, 0, 0] = 0.0
    mask_u16 = torch.from_numpy(mask_f32).to(torch.bfloat16).view(torch.uint16).numpy()

    ext_names = sorted(
        k for k in tensor_locations if k.startswith(("dflash2.", "/dflash2/", "lm_head.", "model.embed_tokens."))
    )
    inits: list[TensorProto] = []
    for name in ext_names:
        if name == "dflash2.conv_mask_f32":
            inits.append(
                numpy_helper.from_array(
                    np.array([[0.0], [1.0], [1.0], [1.0]], dtype=np.float32), name="dflash2.conv_mask_f32"
                )
            )
            continue
        meta = tensor_locations[name]
        inits.append(make_ext_init(name, meta["location"], meta["offset"], meta["length"], meta["dtype"], meta["dims"]))
    if "dflash2.conv_mask_f32" not in tensor_locations:
        inits.append(
            numpy_helper.from_array(
                np.array([[0.0], [1.0], [1.0], [1.0]], dtype=np.float32), name="dflash2.conv_mask_f32"
            )
        )

    inits.extend(
        [
            make_bf16_tensor(zero_row_name, np.zeros((1, h_dim), dtype=np.uint16), [1, h_dim]),
            numpy_helper.from_array(
                np.array([-1, block_size, 4, n_groups, 1], dtype=np.int64), name=shape_4d_name
            ),
            numpy_helper.from_array(np.array([-1, 4, h_dim], dtype=np.int64), name=shape_3d_name),
            numpy_helper.from_array(np.array([-1, h_dim], dtype=np.int64), name=shape_2d_name),
            numpy_helper.from_array(np.array([1, 1, 1, 1], dtype=np.int64), name="dflash2.split_4x1"),
            *depth_scale_inits,
        ]
    )
    for lid in range(n_layers):
        for kind in ("attention_conv", "mlp_conv"):
            bname = f"/dflash2/layers.{lid}/{kind}/base_kernel_all_1x4x{n_groups}x{conv_g}"
            inits.append(make_bf16_tensor(bname, base_kernels_u16[bname], [1, 1, 4, n_groups, conv_g]))
    inits.append(make_bf16_tensor("dflash2.conv_tap_mask_1x8x4x1x1", mask_u16, [1, block_size, 4, 1, 1]))

    graph = helper.make_graph(nodes, "dflash2_graph", inputs, outputs, initializer=inits)
    model = helper.make_model(
        graph,
        producer_name="onnxruntime-genai",
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
    )
    model.ir_version = 10
    return model


def build_target_model_proto(
    tensor_locations: dict[str, dict],
    embedded_weights: dict[str, TensorProto],
    kv_scales: dict[str, np.ndarray] | None = None,
    *,
    kv_capacity: int | str = "kv_capacity",
    state_capacity: int | str = "state_capacity",
    max_total_sequence_length: int = 262152,
    indexer_state_capacity_attr: int = 8259,
    verify_rows: int = 8,
    state_update_capacity: int = 7,
    tree_verify: bool = False,
    arch: TargetArchSpec = DEFAULT_TARGET_ARCH,
    dflash_arch: DFlashArchSpec | None = None,
) -> onnx.ModelProto:
    """Procedurally construct the unified Qwen3.8/Qwen4 RC5 `model.onnx` target graph.

    With `tree_verify` the graph verifies token trees of `verify_rows` rows: every GatedDeltaNet, CausalConvWithState and
    QSA PackedSparseAttentionIndexer takes the row parents (`tree_parent_ids`, -2 for the rows of a linear run), and all
    `verify_rows` rows are captured, since a tree can accept a path that ends at its last row.

    By default, cache capacity dimensions (`kv_capacity` and `state_capacity`) are symbolic and
    `contrib_const_dsa_total_seq` is set to `max_total_sequence_length` (`262152`), allowing a single
    unified `model.onnx` to serve 32K (`num_blocks=142`), 128K (`num_blocks=525`), and 256K (`num_blocks=1037`).
    """
    if kv_scales is None:
        kv_scales = load_calibrated_kv_scales(arch=arch)
    if tree_verify:
        state_update_capacity = verify_rows
    tree_parents = [TREE_INPUT] if tree_verify else []
    eff_indexer_state_cap = int(state_capacity) if isinstance(state_capacity, int) else int(indexer_state_capacity_attr)
    eff_dsa_total_seq = int(kv_capacity) if isinstance(kv_capacity, int) else int(max_total_sequence_length)

    h_dim = arch.hidden_size
    hc_count = arch.hc_count
    hc_dim = arch.hc_dim
    n_layers = arch.num_hidden_layers
    full_attn_interval = arch.full_attention_interval
    gdn_qkv_dim = arch.gdn_qkv_dim
    gdn_z_dim = arch.gdn_z_dim
    gdn_hv = arch.linear_num_value_heads
    gdn_dv = arch.linear_value_head_dim
    gdn_dk = arch.linear_key_head_dim
    gdn_in_proj_dim = arch.gdn_in_proj_dim
    gdn_conv_len = arch.linear_conv_kernel_dim
    gdn_capsule_per_t = arch.gdn_capsule_per_transition
    qsa_hq = arch.num_attention_heads
    qsa_hkv = arch.num_key_value_heads
    qsa_dh = arch.head_dim
    qsa_q_gate_dim = arch.qsa_q_gate_dim
    qsa_kv_dim = arch.qsa_kv_dim
    qsa_attn_dim = arch.qsa_attn_dim
    qsa_in_proj_dim = arch.qsa_in_proj_dim
    idx_qk_dim = arch.indexer_qk_dim
    idx_head_dim = arch.indexer_head_dim
    idx_scale = float(1.0 / math.sqrt(idx_head_dim))
    qsa_scale = float(1.0 / math.sqrt(qsa_dh))
    ple_scale_sqrt_h = float(math.sqrt(h_dim))
    ple_layer = arch.ple_layer_id
    ple_embed_dim = arch.ple_embed_dim
    ple_conv_state_len = arch.ple_conv_state_length
    n_experts = arch.num_experts
    top_k = arch.num_experts_per_tok
    sh_inter = arch.shared_expert_intermediate_size
    lin_bits = arch.linear_bits
    qsa_layers = arch.full_attention_layers
    tap_layers = arch.dflash_tap_layers
    if dflash_arch is not None and dflash_arch.is_causal and any(lid >= n_layers - 1 for lid in tap_layers):
        raise ValueError("Causal DFlash2 auxiliary taps require a next target layer; the final layer is unsupported")
    aux_dim = arch.aux_hidden_size
    vocab_size = arch.vocab_size

    nodes: list[onnx.NodeProto] = [
        helper.make_node(
            "Add",
            ["committed_length", "sequence_length_minus_one"],
            ["capture.seqlens_k"],
            name="capture/Add_seqlens_k",
        ),
        helper.make_node(
            "Concat",
            ["inputs_embeds"] * hc_count,
            ["v_model.Concat_8"],
            name="model/Concat_node_8",
            axis=-1,
        ),
        helper.make_node("Identity", ["past_position_ids"], ["present_position_ids"], name="node_Identity_16"),
    ]
    if tree_verify:
        # The indexer takes one position per row of the packed batch.
        nodes.append(
            helper.make_node(
                "Reshape",
                ["position_ids", "const_axis_neg1"],
                [TREE_POSITIONS],
                name="tree/FlattenPositionIds",
            )
        )

    base = 87
    prev_streams = "v_model.Concat_8"
    prev_mlp_add = ""
    prev_mlp_mul = ""
    prev_post_mix_id = 0
    dsa_idx = 4

    for i in range(n_layers):
        if i == 1:
            base += 149
        elif i > 1:
            base += 147 if ((i - 1) % full_attn_interval == full_attn_interval - 1) else 109

        sg_base = 0 if i == 0 else (5 + 4 * (i - 1))
        mp_base = 0 if i == 0 else (3 + 2 * (i - 1))

        if i == ple_layer:
            nodes.extend(
                [
                    helper.make_node(
                        "Concat",
                        [f"past_key_values.{ple_layer}.ple_context", "input_ids"],
                        [f"v_model.layers.{ple_layer}.ple.ple_embedding.Concat_195"],
                        name=f"model/layers.{ple_layer}/ple/ple_embedding/Concat_node_195",
                        axis=1,
                    ),
                    helper.make_node(
                        "Slice",
                        [
                            f"v_model.layers.{ple_layer}.ple.ple_embedding.Concat_195",
                            "const_1d_0",
                            "const_1d_1",
                            "const_1d_3",
                        ],
                        [f"present.{ple_layer}.ple_context"],
                        name=f"model/layers.{ple_layer}/ple/ple_embedding/Slice_node_196",
                    ),
                    helper.make_node(
                        "MatMulNBits",
                        [
                            f"ple_embeddings.{ple_layer}",
                            "merged_proj.2.weight_t.qweight",
                            "merged_proj.2.weight_t.scales",
                        ],
                        ["skinny_gemm/4.0/merged_out"],
                        name="skinny_gemm/4.0/MatMulNBits",
                        domain="com.microsoft",
                        K=ple_embed_dim,
                        N=hc_dim + h_dim,
                        accuracy_level=0,
                        bits=lin_bits,
                        block_size=32,
                        weight_prepacked=1,
                    ),
                    helper.make_node(
                        "Split",
                        ["skinny_gemm/4.0/merged_out", "skinny_gemm/4.0/split_lengths"],
                        [
                            f"v_model.layers.{ple_layer}.ple.key_proj.MatMul_198",
                            f"v_model.layers.{ple_layer}.ple.value_proj.MatMul_208",
                        ],
                        name="skinny_gemm/4.0/Split",
                        axis=-1,
                    ),
                    helper.make_node(
                        "BranchwiseRMSNorm",
                        [
                            f"v_model.layers.{ple_layer}.ple.key_proj.MatMul_198",
                            f"v_model.layers.{ple_layer}.ple.norm_key.Add_200.folded",
                        ],
                        [f"v_model.layers.{ple_layer}.ple.norm_key.BranchwiseRMSNorm_201"],
                        name=f"model/layers.{ple_layer}/ple/norm_key/BranchwiseRMSNorm_node_201",
                        domain="com.microsoft",
                        epsilon=1e-6,
                        num_branches=hc_count,
                    ),
                    helper.make_node(
                        "Reshape",
                        [f"v_model.layers.{ple_layer}.ple.norm_key.BranchwiseRMSNorm_201", "const_1d_19"],
                        [f"v_model.layers.{ple_layer}.ple.Reshape_202"],
                        name=f"model/layers.{ple_layer}/ple/Reshape_node_202",
                    ),
                    helper.make_node(
                        "BranchwiseRMSNorm",
                        [
                            "v_model.layers.0.HyperConnectionPostMix_194",
                            f"v_model.layers.{ple_layer}.ple.norm_query.Add_204.folded",
                        ],
                        [f"v_model.layers.{ple_layer}.ple.norm_query.BranchwiseRMSNorm_205"],
                        name=f"model/layers.{ple_layer}/ple/norm_query/BranchwiseRMSNorm_node_205",
                        domain="com.microsoft",
                        epsilon=1e-6,
                        num_branches=hc_count,
                    ),
                    helper.make_node(
                        "Reshape",
                        [f"v_model.layers.{ple_layer}.ple.norm_query.BranchwiseRMSNorm_205", "const_1d_19"],
                        [f"v_model.layers.{ple_layer}.ple.Reshape_206"],
                        name=f"model/layers.{ple_layer}/ple/Reshape_node_206",
                    ),
                    helper.make_node(
                        "Mul",
                        [
                            f"v_model.layers.{ple_layer}.ple.Reshape_202",
                            f"v_model.layers.{ple_layer}.ple.Reshape_206",
                        ],
                        [f"v_model.layers.{ple_layer}.ple.Mul_209"],
                        name=f"model/layers.{ple_layer}/ple/Mul_node_209",
                    ),
                    helper.make_node(
                        "ReduceSum",
                        [f"v_model.layers.{ple_layer}.ple.Mul_209", "const_1d_11"],
                        [f"v_model.layers.{ple_layer}.ple.ReduceSum_210"],
                        name=f"model/layers.{ple_layer}/ple/ReduceSum_node_210",
                        keepdims=1,
                    ),
                    helper.make_node(
                        "CastLike",
                        ["const_50.59644256269407_f32", f"v_model.layers.{ple_layer}.ple.ReduceSum_210"],
                        [f"v_model.layers.{ple_layer}.ple.CastLike_211"],
                        name=f"model/layers.{ple_layer}/ple/CastLike_node_211",
                    ),
                    helper.make_node(
                        "Div",
                        [
                            f"v_model.layers.{ple_layer}.ple.ReduceSum_210",
                            f"v_model.layers.{ple_layer}.ple.CastLike_211",
                        ],
                        [f"v_model.layers.{ple_layer}.ple.Div_212"],
                        name=f"model/layers.{ple_layer}/ple/Div_node_212",
                    ),
                    helper.make_node(
                        "Sign",
                        [f"v_model.layers.{ple_layer}.ple.Div_212"],
                        [f"v_model.layers.{ple_layer}.ple.Sign_213"],
                        name=f"model/layers.{ple_layer}/ple/Sign_node_213",
                    ),
                    helper.make_node(
                        "Abs",
                        [f"v_model.layers.{ple_layer}.ple.Div_212"],
                        [f"v_model.layers.{ple_layer}.ple.Abs_214"],
                        name=f"model/layers.{ple_layer}/ple/Abs_node_214",
                    ),
                    helper.make_node(
                        "CastLike",
                        ["const_1e-06_f32", f"v_model.layers.{ple_layer}.ple.Div_212"],
                        [f"v_model.layers.{ple_layer}.ple.CastLike_215"],
                        name=f"model/layers.{ple_layer}/ple/CastLike_node_215",
                    ),
                    helper.make_node(
                        "Max",
                        [f"v_model.layers.{ple_layer}.ple.Abs_214", f"v_model.layers.{ple_layer}.ple.CastLike_215"],
                        [f"v_model.layers.{ple_layer}.ple.Max_216"],
                        name=f"model/layers.{ple_layer}/ple/Max_node_216",
                    ),
                    helper.make_node(
                        "Sqrt",
                        [f"v_model.layers.{ple_layer}.ple.Max_216"],
                        [f"v_model.layers.{ple_layer}.ple.Sqrt_217"],
                        name=f"model/layers.{ple_layer}/ple/Sqrt_node_217",
                    ),
                    helper.make_node(
                        "Mul",
                        [f"v_model.layers.{ple_layer}.ple.Sign_213", f"v_model.layers.{ple_layer}.ple.Sqrt_217"],
                        [f"v_model.layers.{ple_layer}.ple.Mul_218"],
                        name=f"model/layers.{ple_layer}/ple/Mul_node_218",
                    ),
                    helper.make_node(
                        "Sigmoid",
                        [f"v_model.layers.{ple_layer}.ple.Mul_218"],
                        [f"v_model.layers.{ple_layer}.ple.Sigmoid_219"],
                        name=f"model/layers.{ple_layer}/ple/Sigmoid_node_219",
                    ),
                    helper.make_node(
                        "Unsqueeze",
                        [f"v_model.layers.{ple_layer}.ple.value_proj.MatMul_208", "const_1d_0"],
                        [f"v_model.layers.{ple_layer}.ple.Unsqueeze_220"],
                        name=f"model/layers.{ple_layer}/ple/Unsqueeze_node_220",
                    ),
                    helper.make_node(
                        "Mul",
                        [
                            f"v_model.layers.{ple_layer}.ple.Sigmoid_219",
                            f"v_model.layers.{ple_layer}.ple.Unsqueeze_220",
                        ],
                        [f"v_model.layers.{ple_layer}.ple.Mul_221"],
                        name=f"model/layers.{ple_layer}/ple/Mul_node_221",
                    ),
                    helper.make_node(
                        "Reshape",
                        [f"v_model.layers.{ple_layer}.ple.Mul_221", "const_1d_21"],
                        [f"v_model.layers.{ple_layer}.ple.Reshape_222"],
                        name=f"model/layers.{ple_layer}/ple/Reshape_node_222",
                    ),
                    helper.make_node(
                        "BranchwiseRMSNorm",
                        [
                            f"v_model.layers.{ple_layer}.ple.Reshape_222",
                            f"v_model.layers.{ple_layer}.ple.norm_conv.Add_224.folded",
                        ],
                        [f"v_model.layers.{ple_layer}.ple.norm_conv.BranchwiseRMSNorm_225"],
                        name=f"model/layers.{ple_layer}/ple/norm_conv/BranchwiseRMSNorm_node_225",
                        domain="com.microsoft",
                        epsilon=1e-6,
                        num_branches=hc_count,
                    ),
                    helper.make_node(
                        "CausalConvWithState",
                        [
                            f"v_model.layers.{ple_layer}.ple.norm_conv.BranchwiseRMSNorm_225",
                            f"model.layers.{ple_layer}.ple.conv1d.weight",
                            "",
                            f"past_key_values.{ple_layer}.ple_conv_state",
                            *tree_parents,
                        ],
                        [
                            f"v_model.layers.{ple_layer}.ple.conv1d.CausalConvWithState_231_0",
                            f"present.{ple_layer}.ple_conv_state",
                            f"state_update.{ple_layer}.ple_conv_value",
                        ],
                        name=f"model/layers.{ple_layer}/ple/conv1d/CausalConvWithState_node_231",
                        domain="com.microsoft",
                        activation="silu",
                        channels_last=1,
                        dilation=arch.ngram_size,
                        input_channel_offset=0,
                        input_channels=hc_dim,
                        ndim=1,
                        state_channels_last=0,
                        state_length=ple_conv_state_len,
                        state_update_capacity=state_update_capacity,
                    ),
                    helper.make_node(
                        "Add",
                        [
                            f"v_model.layers.{ple_layer}.ple.Reshape_222",
                            f"v_model.layers.{ple_layer}.ple.conv1d.CausalConvWithState_231_0",
                        ],
                        [f"v_model.layers.{ple_layer}.ple.Add_233"],
                        name=f"model/layers.{ple_layer}/ple/Add_node_233",
                    ),
                    helper.make_node(
                        "Add",
                        ["v_model.layers.0.HyperConnectionPostMix_194", f"v_model.layers.{ple_layer}.ple.Add_233"],
                        [f"v_model.layers.{ple_layer}.Add_234"],
                        name=f"model/layers.{ple_layer}/Add_node_234",
                    ),
                ]
            )
            prev_streams = f"v_model.layers.{ple_layer}.Add_234"

        attn_pre = f"v_model.layers.{i}.attn_hyper_connection.HyperConnectionPreMix_{base + 8}"
        attn_mul = f"v_model.layers.{i}.attn_hyper_connection.Mul_{base + 15}"
        hc_in = [
            prev_streams,
            f"v_model.layers.{i}.attn_hyper_connection.hc_norm.Add_{base}.folded",
            f"model.layers.{i}.attn_hyper_connection.input_mix_weight_down.weight_t.hc_tiled_down.untiled_bf16",
            f"model.layers.{i}.attn_hyper_connection.input_mix_weight_up.weight_t.hc_tiled_up.untiled_bf16",
            f"model.layers.{i}.attn_hyper_connection.block_inject_weight.weight_t",
        ]
        if i in (0, 1):
            nodes.append(
                helper.make_node(
                    "HyperConnectionLowRankMix",
                    hc_in,
                    [attn_pre, attn_mul],
                    name=f"model/layers.{i}/attn_hyper_connection/HcBlock/BranchwiseRMSNorm/HyperConnectionLowRankMix",
                    domain="com.microsoft",
                    epsilon=1e-6,
                    gate_div=float(hc_count),
                    gate_mul=2.0,
                    num_branches=hc_count,
                    reduction_scale=1.0 / float(hc_count),
                    silu_alpha=1.0 / float(hc_count),
                )
            )
            cur_streams = prev_streams
        else:
            cur_streams = f"v_model.layers.{i - 1}.HyperConnectionPostMix_{prev_post_mix_id}"
            nodes.append(
                helper.make_node(
                    "HyperConnectionLowRankMix",
                    [*hc_in, prev_mlp_add, prev_mlp_mul],
                    [attn_pre, attn_mul, cur_streams],
                    name=f"model/layers.{i}/attn_hyper_connection/HcPostBlock/BranchwiseRMSNorm/HyperConnectionLowRankMix",
                    domain="com.microsoft",
                    epsilon=1e-6,
                    gate_div=float(hc_count),
                    gate_mul=2.0,
                    num_branches=hc_count,
                    reduction_scale=1.0 / float(hc_count),
                    silu_alpha=1.0 / float(hc_count),
                )
            )

        if i % full_attn_interval != full_attn_interval - 1:
            z_out = f"v_model.layers.{i}.linear_attn.in_proj_z.MatMul_{base + 22}"
            gdn_n = base + 52
            out_proj_out = f"v_model.layers.{i}.linear_attn.out_proj.MatMul_{base + 62}"
            nodes.extend(
                [
                    helper.make_node(
                        "MatMulNBits",
                        [attn_pre, f"merged_proj.{mp_base}.weight_t.qweight", f"merged_proj.{mp_base}.weight_t.scales"],
                        [f"merged_proj.{mp_base}.out"],
                        name=f"skinny_gemm/{sg_base}.0/MatMulNBits",
                        domain="com.microsoft",
                        K=h_dim,
                        N=gdn_in_proj_dim,
                        accuracy_level=0,
                        bits=lin_bits,
                        block_size=32,
                        weight_prepacked=1,
                    ),
                    helper.make_node(
                        "Split",
                        [f"merged_proj.{mp_base}.out", "contrib_const_split_gdn"],
                        [
                            f"merged_proj.{mp_base}.out.qkv_{gdn_qkv_dim}",
                            z_out,
                            f"merged_proj.{mp_base}.out.a_{gdn_hv}",
                            f"merged_proj.{mp_base}.out.b_{gdn_hv}",
                        ],
                        name=f"skinny_gemm/{sg_base}.0/MatMulNBits/SplitGdn",
                        axis=-1,
                    ),
                    helper.make_node(
                        "CausalConvWithState",
                        [
                            f"merged_proj.{mp_base}.out.qkv_{gdn_qkv_dim}",
                            f"model.layers.{i}.linear_attn.conv1d.weight",
                            "",
                            f"past_key_values.{i}.conv_state",
                            *tree_parents,
                        ],
                        [
                            f"model/layers.{i}/linear_attn/GatedDeltaNet_node_{gdn_n}/GdnProjPrep/conv_qkv_out",
                            f"present.{i}.conv_state",
                            f"state_update.{i}.conv_value",
                        ],
                        name=f"model/layers.{i}/linear_attn/GatedDeltaNet_node_{gdn_n}/GdnProjPrep/CausalConvWithState",
                        domain="com.microsoft",
                        activation="silu",
                        channels_last=1,
                        dilation=1,
                        input_channel_offset=0,
                        input_channels=gdn_qkv_dim,
                        ndim=1,
                        state_channels_last=0,
                        state_length=gdn_conv_len,
                        state_update_capacity=state_update_capacity,
                    ),
                    helper.make_node(
                        "GatedDeltaNet",
                        [
                            f"model/layers.{i}/linear_attn/GatedDeltaNet_node_{gdn_n}/GdnProjPrep/conv_qkv_out",
                            "",
                            "",
                            "",
                            f"merged_proj.{mp_base}.out.b_{gdn_hv}",
                            f"merged_proj.{mp_base}.out.a_{gdn_hv}",
                            f"past_key_values.{i}.recurrent_state",
                            f"model.layers.{i}.linear_attn.A_log.f32",
                            f"model.layers.{i}.linear_attn.dt_bias.f32",
                            "state_update_capture_count",
                            *(["", "", "", *tree_parents] if tree_verify else []),
                        ],
                        [
                            f"v_model.layers.{i}.linear_attn.GatedDeltaNet_{gdn_n}_0",
                            f"present.{i}.recurrent_state",
                            f"state_update.{i}.recurrent_capsule",
                        ],
                        name=f"model/layers.{i}/linear_attn/GatedDeltaNet_node_{gdn_n}",
                        domain="com.microsoft",
                        beta_activation="sigmoid",
                        gate_activation="softplus",
                        qk_l2_norm=1,
                        scale=0.0,
                        update_rule="gated_delta",
                        state_update_capacity=state_update_capacity,
                    ),
                    helper.make_node(
                        "Reshape",
                        [f"v_model.layers.{i}.linear_attn.GatedDeltaNet_{gdn_n}_0", "const_1d_17"],
                        [f"v_model.layers.{i}.linear_attn.Reshape_{base + 54}"],
                        name=f"model/layers.{i}/linear_attn/Reshape_node_{base + 54}",
                    ),
                    helper.make_node(
                        "Reshape",
                        [z_out, "const_1d_17"],
                        [f"v_model.layers.{i}.linear_attn.Reshape_{base + 55}"],
                        name=f"model/layers.{i}/linear_attn/Reshape_node_{base + 55}",
                    ),
                    helper.make_node(
                        "GatedRMSNorm",
                        [
                            f"v_model.layers.{i}.linear_attn.Reshape_{base + 54}",
                            f"model.layers.{i}.linear_attn.norm.weight",
                            f"v_model.layers.{i}.linear_attn.Reshape_{base + 55}",
                        ],
                        [f"v_model.layers.{i}.linear_attn.norm.GatedRMSNorm_{base + 56}"],
                        name=f"model/layers.{i}/linear_attn/norm/GatedRMSNorm_node_{base + 56}",
                        domain="com.microsoft",
                        epsilon=1e-6,
                        activation="sigmoid",
                    ),
                    helper.make_node(
                        "Shape",
                        [attn_pre],
                        [f"v_model.layers.{i}.linear_attn.Shape_{base + 57}"],
                        name=f"model/layers.{i}/linear_attn/Shape_node_{base + 57}",
                        end=2,
                        start=0,
                    ),
                    helper.make_node(
                        "Concat",
                        [
                            f"v_model.layers.{i}.linear_attn.Shape_{base + 57}",
                            "v_model.layers.0.linear_attn.CastLike_145",
                        ],
                        [f"v_model.layers.{i}.linear_attn.Concat_{base + 59}"],
                        name=f"model/layers.{i}/linear_attn/Concat_node_{base + 59}",
                        axis=0,
                    ),
                    helper.make_node(
                        "Reshape",
                        [
                            f"v_model.layers.{i}.linear_attn.norm.GatedRMSNorm_{base + 56}",
                            f"v_model.layers.{i}.linear_attn.Concat_{base + 59}",
                        ],
                        [f"v_model.layers.{i}.linear_attn.Reshape_{base + 60}"],
                        name=f"model/layers.{i}/linear_attn/Reshape_node_{base + 60}",
                    ),
                    helper.make_node(
                        "MatMulNBits",
                        [
                            f"v_model.layers.{i}.linear_attn.Reshape_{base + 60}",
                            f"model.layers.{i}.linear_attn.out_proj.weight_t.qweight",
                            f"model.layers.{i}.linear_attn.out_proj.weight_t.scales",
                        ],
                        [out_proj_out],
                        name=f"skinny_gemm/{sg_base + 1}.0/MatMulNBits",
                        domain="com.microsoft",
                        K=gdn_z_dim,
                        N=h_dim,
                        accuracy_level=0,
                        bits=lin_bits,
                        block_size=32,
                        weight_prepacked=1,
                    ),
                ]
            )
            mlp_off = 65
        else:
            iqk_out = f"v_model.layers.{i}.self_attn.indexer.index_qk_proj.MatMul_{base + 22}"
            v_out = f"v_model.layers.{i}.self_attn.v_proj.MatMul_{base + 76}"
            out_proj_out = f"v_model.layers.{i}.self_attn.o_proj.MatMul_{base + 100}"
            val_idx = 21 + dsa_idx
            nodes.extend(
                [
                    helper.make_node(
                        "MatMulNBits",
                        [attn_pre, f"merged_proj.{mp_base}.weight_t.qweight", f"merged_proj.{mp_base}.weight_t.scales"],
                        [f"merged_proj.{mp_base}.out"],
                        name=f"skinny_gemm/{sg_base}.0/MatMulNBits",
                        domain="com.microsoft",
                        K=h_dim,
                        N=qsa_in_proj_dim,
                        accuracy_level=0,
                        bits=lin_bits,
                        block_size=32,
                        weight_prepacked=1,
                    ),
                    helper.make_node(
                        "Split",
                        [f"merged_proj.{mp_base}.out", "contrib_const_split_qsa"],
                        [
                            iqk_out,
                            f"merged_proj.{mp_base}.out.q_gate_{qsa_q_gate_dim}",
                            f"merged_proj.{mp_base}.out.k_{qsa_kv_dim}",
                            v_out,
                        ],
                        name=f"skinny_gemm/{sg_base}.0/MatMulNBits/SplitQsa",
                        axis=-1,
                    ),
                    helper.make_node(
                        "Reshape",
                        [f"merged_proj.{mp_base}.out.q_gate_{qsa_q_gate_dim}", "contrib_const_q_4d"],
                        [f"node_GuardedDSA_{dsa_idx}/QsaProjPrep/q_4d"],
                        name=f"node_GuardedDSA_{dsa_idx}/QsaProjPrep/ReshapeQ4D",
                    ),
                    helper.make_node(
                        "Split",
                        [f"node_GuardedDSA_{dsa_idx}/QsaProjPrep/q_4d", "const_split_256_256"],
                        [
                            f"node_GuardedDSA_{dsa_idx}/QsaProjPrep/q_4d/q_only_4d",
                            f"node_GuardedDSA_{dsa_idx}/QsaProjPrep/q_4d/gate_only_4d",
                        ],
                        name=f"node_GuardedDSA_{dsa_idx}/QsaProjPrep/ReshapeQ4D/SplitQGate",
                        axis=-1,
                    ),
                    helper.make_node(
                        "Reshape",
                        [f"node_GuardedDSA_{dsa_idx}/QsaProjPrep/q_4d/q_only_4d", "const_attn_6144_shape"],
                        [f"node_GuardedDSA_{dsa_idx}/QsaProjPrep/q_only_3d"],
                        name=f"node_GuardedDSA_{dsa_idx}/QsaProjPrep/ReshapeQ3D",
                    ),
                    helper.make_node(
                        "Reshape",
                        [f"node_GuardedDSA_{dsa_idx}/QsaProjPrep/q_4d/gate_only_4d", "const_attn_6144_shape"],
                        [f"node_GuardedDSA_{dsa_idx}/SigmoidGateMul/gate_3d"],
                        name=f"node_GuardedDSA_{dsa_idx}/SigmoidGateMul/ReshapeGate3D",
                    ),
                    helper.make_node(
                        "Reshape",
                        [iqk_out, "capture.indexer_qk_shape"],
                        [f"capture.{i}.indexer_qk_flat"],
                        name=f"capture/{i}/Reshape_indexer_qk",
                    ),
                    helper.make_node(
                        "PackedSparseAttentionIndexer",
                        [
                            f"capture.{i}.indexer_qk_flat",
                            "",
                            f"v_model.layers.{i}.self_attn.indexer.q_layernorm.Add_{base + 25}.folded.bf16",
                            f"v_model.layers.{i}.self_attn.indexer.k_layernorm.Add_{base + 29}.folded.bf16",
                            "capture.indexer_cos_cache.folded",
                            "capture.indexer_sin_cache.folded",
                            "cumulative_sequence_lengths",
                            "committed_length",
                            "",
                            "",
                            "",
                            TREE_POSITIONS if tree_verify else "",
                            f"past_key_values.{i}.index_key",
                            f"past_key_values.{i}.index_buffer",
                            "",
                            f"past_key_values.{i}.index_lengths",
                            "state_update_capture_count",
                            *(["", "", "", "", "", *tree_parents] if tree_verify else []),
                        ],
                        [
                            f"v_model.layers.{i}.self_attn.indexer.SparseAttentionIndexer_{base + 33}_0",
                            f"capture.{i}.selected_counts",
                            f"present.{i}.index_key",
                            f"present.{i}.index_buffer",
                            "",
                            f"present.{i}.index_lengths",
                            f"state_update.{i}.indexer_value",
                            "",
                            f"validation.qsa.{i}",
                        ],
                        name=f"model/layers.{i}/self_attn/indexer/PackedQSAIndexer_node_{base + 33}",
                        domain="com.microsoft",
                        compress_ratio=arch.indexer_compress_ratio,
                        epsilon=1e-6,
                        policy_mode="qsa",
                        scale=idx_scale,
                        state_capacity=eff_indexer_state_cap,
                        token_budget=arch.indexer_budget,
                        state_update_capacity=state_update_capacity,
                    ),
                    helper.make_node(
                        "DynamicSparseAttention",
                        [
                            f"node_GuardedDSA_{dsa_idx}/QsaProjPrep/q_only_3d",
                            f"merged_proj.{mp_base}.out.k_{qsa_kv_dim}",
                            v_out,
                            f"past_key_values.{i}.key",
                            f"past_key_values.{i}.value",
                            "",
                            "",
                            f"v_model.layers.{i}.self_attn.indexer.SparseAttentionIndexer_{base + 33}_0",
                            f"capture.{i}.selected_counts",
                            "capture.seqlens_k",
                            "contrib_const_dsa_total_seq",
                            "model.rotary_emb.cos_cache",
                            "model.rotary_emb.sin_cache",
                            "position_ids",
                            f"v_model.layers.{i}.self_attn.q_norm.Add_{base + 47}.folded",
                            f"v_model.layers.{i}.self_attn.k_norm.Add_{base + 61}.folded",
                            "",
                            "committed_length",
                            f"node_GuardedDSA_{dsa_idx}_k_scale",
                            f"node_GuardedDSA_{dsa_idx}_v_scale",
                            f"node_GuardedDSA_{dsa_idx}/SigmoidGateMul/gate_3d",
                        ],
                        [
                            f"v_model.layers.{i}.self_attn.Mul_{base + 98}",
                            f"present.{i}.key",
                            f"present.{i}.value",
                            f"validation.{val_idx}.present.{i}.key",
                        ],
                        name=f"node_GuardedDSA_{dsa_idx}",
                        domain="com.microsoft",
                        do_rotary=1,
                        kv_num_heads=qsa_hkv,
                        num_heads=qsa_hq,
                        qk_norm_epsilon=1e-6,
                        scale=qsa_scale,
                    ),
                    helper.make_node(
                        "MatMulNBits",
                        [
                            f"v_model.layers.{i}.self_attn.Mul_{base + 98}",
                            f"model.layers.{i}.self_attn.o_proj.weight_t.qweight",
                            f"model.layers.{i}.self_attn.o_proj.weight_t.scales",
                        ],
                        [out_proj_out],
                        name=f"skinny_gemm/{sg_base + 1}.0/MatMulNBits",
                        domain="com.microsoft",
                        K=qsa_attn_dim,
                        N=h_dim,
                        accuracy_level=0,
                        bits=lin_bits,
                        block_size=32,
                        weight_prepacked=1,
                    ),
                ]
            )
            dsa_idx += 1
            mlp_off = 103

        mb = base + mlp_off
        mlp_pre = f"v_model.layers.{i}.mlp_hyper_connection.HyperConnectionPreMix_{mb + 8}"
        mlp_mul = f"v_model.layers.{i}.mlp_hyper_connection.Mul_{mb + 15}"
        attn_post = f"v_model.layers.{i}.HyperConnectionPostMix_{mb - 2}"
        mlp_add = f"v_model.layers.{i}.mlp.Add_{mb + 41}"
        nodes.extend(
            [
                helper.make_node(
                    "HyperConnectionLowRankMix",
                    [
                        cur_streams,
                        f"v_model.layers.{i}.mlp_hyper_connection.hc_norm.Add_{mb}.folded",
                        f"model.layers.{i}.mlp_hyper_connection.input_mix_weight_down.weight_t.hc_tiled_down.untiled_bf16",
                        f"model.layers.{i}.mlp_hyper_connection.input_mix_weight_up.weight_t.hc_tiled_up.untiled_bf16",
                        f"model.layers.{i}.mlp_hyper_connection.block_inject_weight.weight_t",
                        out_proj_out,
                        attn_mul,
                    ],
                    [mlp_pre, mlp_mul, attn_post],
                    name=f"model/layers.{i}/mlp_hyper_connection/HcPostBlock/BranchwiseRMSNorm/HyperConnectionLowRankMix",
                    domain="com.microsoft",
                    epsilon=1e-6,
                    gate_div=float(hc_count),
                    gate_mul=2.0,
                    num_branches=hc_count,
                    reduction_scale=1.0 / float(hc_count),
                    silu_alpha=1.0 / float(hc_count),
                ),
                helper.make_node(
                    "RouterGateUpProj",
                    [mlp_pre, f"merged_proj.{mp_base + 1}.weight_t"],
                    [
                        f"skinny_gemm/{sg_base + 2}.0/SplitRouterSwishMul/router_3d",
                        f"skinny_gemm/{sg_base + 2}.0/swish_{sh_inter}",
                    ],
                    name=f"skinny_gemm/{sg_base + 2}.0/RouterGateUpProj",
                    domain="com.microsoft",
                    activation="swiglu",
                    activation_alpha=1.0,
                    activation_beta=0.0,
                    limit=0.0,
                    router_size=n_experts,
                ),
                helper.make_node(
                    "Reshape",
                    [f"skinny_gemm/{sg_base + 2}.0/SplitRouterSwishMul/router_3d", "contrib_const_router_2d_shape"],
                    [f"v_model.layers.{i}.mlp.gate.MatMul_{mb + 17}"],
                    name=f"skinny_gemm/{sg_base + 2}.0/SplitRouterSwishMul/ReshapeRouter2D",
                ),
                helper.make_node(
                    "QMoE",
                    [
                        mlp_pre,
                        f"v_model.layers.{i}.mlp.gate.MatMul_{mb + 17}",
                        f"model.layers.{i}.mlp.fc1_experts_weights",
                        f"model.layers.{i}.mlp.fc1_scales",
                        "",
                        f"model.layers.{i}.mlp.fc2_experts_weights",
                        f"model.layers.{i}.mlp.fc2_scales",
                    ],
                    [f"v_model.layers.{i}.mlp.QMoE_{mb + 28}"],
                    name=f"model/layers.{i}/mlp/QMoE_node_{mb + 28}",
                    domain="com.microsoft",
                    activation_type="swiglu",
                    block_size=32,
                    expert_weight_bits=4,
                    k=top_k,
                    normalize_routing_weights=1,
                    swiglu_fusion=1,
                    weights_prepacked=1,
                ),
                helper.make_node(
                    "MatMul",
                    [
                        f"skinny_gemm/{sg_base + 2}.0/swish_{sh_inter}",
                        f"model.layers.{i}.mlp.shared_expert.down_proj.weight_t",
                    ],
                    [f"model/layers.{i}/mlp/Add_node_{mb + 41}/fused/shared_down/shared_down_out"],
                    name=f"model/layers.{i}/mlp/Add_node_{mb + 41}/fused/shared_down/MatMulBf16",
                ),
                helper.make_node(
                    "GatedAdd",
                    [
                        f"v_model.layers.{i}.mlp.QMoE_{mb + 28}",
                        f"model/layers.{i}/mlp/Add_node_{mb + 41}/fused/shared_down/shared_down_out",
                        mlp_pre,
                        f"model.layers.{i}.mlp.shared_expert_gate.weight_t",
                    ],
                    [mlp_add],
                    name=f"model/layers.{i}/mlp/Add_node_{mb + 41}/fused/shared_down/SharedGateMulAdd/ProjectedSigmoidGateMul/GatedAdd",
                    domain="com.microsoft",
                ),
            ]
        )

        if i == 0:
            pfx0 = "model/layers.0/HyperConnectionPostMix_node_194"
            nodes.extend(
                [
                    helper.make_node(
                        "Reshape",
                        [attn_post, "const_hc_4d_shape"],
                        [f"{pfx0}/streams_4d"],
                        name=f"{pfx0}/ReshapeStreams4D",
                    ),
                    helper.make_node(
                        "Unsqueeze", [mlp_mul, "const_axis_neg1"], [f"{pfx0}/gate_4d"], name=f"{pfx0}/UnsqueezeGate"
                    ),
                    helper.make_node(
                        "Unsqueeze", [mlp_add, "const_axis_neg2"], [f"{pfx0}/block_4d"], name=f"{pfx0}/UnsqueezeBlock"
                    ),
                    helper.make_node(
                        "Mul", [f"{pfx0}/gate_4d", f"{pfx0}/block_4d"], [f"{pfx0}/prod_4d"], name=f"{pfx0}/MulGate"
                    ),
                    helper.make_node(
                        "Add", [f"{pfx0}/streams_4d", f"{pfx0}/prod_4d"], [f"{pfx0}/add_4d"], name=f"{pfx0}/AddStreams"
                    ),
                    helper.make_node(
                        "Reshape",
                        [f"{pfx0}/add_4d", "const_hc_3d_shape"],
                        ["v_model.layers.0.HyperConnectionPostMix_194"],
                        name=f"{pfx0}/ReshapeOut3D",
                    ),
                ]
            )
        prev_streams = attn_post
        prev_mlp_add = mlp_add
        prev_mlp_mul = mlp_mul
        prev_post_mix_id = mb + 42

    pfx_f = "model/hyper_connection_mixer/HcPostBlock/HyperConnectionPostMix"
    val_ins = [f"validation.{25 + k}.present.{lid}.key" for k, lid in enumerate(qsa_layers)] + [
        f"validation.qsa.{lid}" for lid in qsa_layers
    ]
    nodes.extend(
        [
            helper.make_node(
                "Reshape",
                [prev_streams, "const_hc_4d_shape"],
                [f"{pfx_f}/streams_4d"],
                name=f"{pfx_f}/ReshapeStreams4D",
            ),
            helper.make_node(
                "Unsqueeze", [prev_mlp_mul, "const_axis_neg1"], [f"{pfx_f}/gate_4d"], name=f"{pfx_f}/UnsqueezeGate"
            ),
            helper.make_node(
                "Unsqueeze", [prev_mlp_add, "const_axis_neg2"], [f"{pfx_f}/block_4d"], name=f"{pfx_f}/UnsqueezeBlock"
            ),
            helper.make_node(
                "Mul", [f"{pfx_f}/gate_4d", f"{pfx_f}/block_4d"], [f"{pfx_f}/prod_4d"], name=f"{pfx_f}/MulGate"
            ),
            helper.make_node(
                "Add", [f"{pfx_f}/streams_4d", f"{pfx_f}/prod_4d"], [f"{pfx_f}/add_4d"], name=f"{pfx_f}/AddStreams"
            ),
            helper.make_node(
                "Reshape", [f"{pfx_f}/add_4d", "const_hc_3d_shape"], ["hidden_states"], name=f"{pfx_f}/ReshapeOut3D"
            ),
            helper.make_node(
                "Slice",
                ["hidden_states", "dflash_slice_neg4", "const_1d_1", "const_1d_3"],
                ["hidden_states.last2"],
                name="model/hyper_connection_mixer/Slice_last2",
            ),
            helper.make_node(
                "HyperConnectionLowRankMix",
                [
                    "hidden_states.last2",
                    "v_model.hyper_connection_mixer.hc_norm.Add_5815.folded",
                    "model.hyper_connection_mixer.input_mix_weight_down.weight_t.hc_tiled_down.untiled_bf16",
                    "model.hyper_connection_mixer.input_mix_weight_up.weight_t.hc_tiled_up.untiled_bf16",
                    "model.layers.0.attn_hyper_connection.block_inject_weight.weight_t",
                ],
                [
                    "v_model.hyper_connection_mixer.HyperConnectionPreMix_5823",
                    "model/hyper_connection_mixer/HcPostBlock/BranchwiseRMSNorm.dummy_gate",
                ],
                name="model/hyper_connection_mixer/HcPostBlock/BranchwiseRMSNorm/HyperConnectionLowRankMix",
                domain="com.microsoft",
                epsilon=1e-6,
                gate_div=float(hc_count),
                gate_mul=2.0,
                num_branches=hc_count,
                reduction_scale=1.0 / float(hc_count),
                silu_alpha=1.0 / float(hc_count),
            ),
            helper.make_node(
                "MatMulNBits",
                [
                    "v_model.hyper_connection_mixer.HyperConnectionPreMix_5823",
                    "lm_head.weight_t.qweight",
                    "lm_head.weight_t.scales",
                ],
                ["logits"],
                name="lm_head/MatMul_node_5826/SkinnyGemm/MatMulNBits",
                domain="com.microsoft",
                K=h_dim,
                N=vocab_size,
                accuracy_level=0,
                bits=8,
                block_size=32,
                weight_prepacked=1,
            ),
            helper.make_node("Concat", val_ins, ["validation.aggregate"], name="validation/aggregate", axis=0),
            helper.make_node(
                "ArgMax", ["logits"], ["next_tokens"], name="argmax_rows", axis=-1, keepdims=0, select_last_index=0
            ),
            helper.make_node(
                "SpeculativePrefixCommit",
                [
                    "next_tokens",
                    "input_ids",
                    "validation.aggregate",
                    "fold.ctl",
                    "fold.ctx_commit",
                    "fold.ctx_a",
                    "fold.ptrs",
                ],
                ["fold.tail_done", "fold.ctl_out", "fold.ctx_commit_out"],
                name="fold/SpeculativePrefixCommit",
                domain="com.microsoft",
                head_rows=verify_rows,
                use_active_verify_rows=1,
            ),
        ]
    )
    use_next_layer_premix = dflash_arch is not None and dflash_arch.is_causal
    if use_next_layer_premix:
        tap_tensors = [
            next(
                n.output[0]
                for n in nodes
                if n.name
                == f"model/layers.{tap_lid + 1}/attn_hyper_connection/HcPostBlock/BranchwiseRMSNorm/HyperConnectionLowRankMix"
            )
            for tap_lid in tap_layers
        ]
    else:
        for tap_lid in tap_layers:
            if tap_lid == n_layers - 1:
                post_t = "hidden_states"
            else:
                post_t = next(
                    n.output[2]
                    for n in nodes
                    if n.name
                    == f"model/layers.{tap_lid + 1}/attn_hyper_connection/HcPostBlock/BranchwiseRMSNorm/HyperConnectionLowRankMix"
                )
            nodes.extend(
                [
                    helper.make_node(
                        "Reshape",
                        [post_t, "dflash_aux_reshape_4d"],
                        [f"dflash_aux_layer_{tap_lid}_4d"],
                        name=f"dflash_aux/layer_{tap_lid}/Reshape",
                    ),
                    helper.make_node(
                        "ReduceMean",
                        [f"dflash_aux_layer_{tap_lid}_4d", "dflash_aux_reduce_axis"],
                        [f"dflash_aux_layer_{tap_lid}_mean"],
                        name=f"dflash_aux/layer_{tap_lid}/ReduceMean",
                        keepdims=0,
                    ),
                ]
            )
        tap_tensors = [f"dflash_aux_layer_{lid}_mean" for lid in tap_layers]
    nodes.append(
        helper.make_node(
            "Concat",
            tap_tensors,
            ["aux_hidden_states"],
            name="dflash_aux/Concat",
            axis=-1,
        )
    )

    inputs = [
        helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch", "sequence_length"]),
        helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["batch", "sequence_length"]),
        helper.make_tensor_value_info("position_ids", TensorProto.INT64, ["batch", "sequence_length"]),
        helper.make_tensor_value_info("past_position_ids", TensorProto.INT64, ["batch", kv_capacity]),
    ]
    for i in range(n_layers):
        if i % full_attn_interval != full_attn_interval - 1:
            inputs.append(
                helper.make_tensor_value_info(
                    f"past_key_values.{i}.conv_state", TensorProto.BFLOAT16, ["batch", gdn_qkv_dim, gdn_conv_len]
                )
            )
            inputs.append(
                helper.make_tensor_value_info(
                    f"past_key_values.{i}.recurrent_state", TensorProto.FLOAT, ["batch", gdn_hv, gdn_dv, gdn_dk]
                )
            )
            if i == ple_layer:
                inputs.extend(
                    [
                        helper.make_tensor_value_info(
                            f"ple_embeddings.{ple_layer}",
                            TensorProto.BFLOAT16,
                            ["batch", "sequence_length", ple_embed_dim],
                        ),
                        helper.make_tensor_value_info(
                            f"past_key_values.{ple_layer}.ple_conv_state",
                            TensorProto.BFLOAT16,
                            ["batch", hc_dim, ple_conv_state_len],
                        ),
                        helper.make_tensor_value_info(
                            f"past_key_values.{ple_layer}.ple_context", TensorProto.INT64, ["batch", arch.ngram_size - 1]
                        ),
                    ]
                )
        else:
            inputs.extend(
                [
                    helper.make_tensor_value_info(
                        f"past_key_values.{i}.key", TensorProto.INT8, ["batch", qsa_hkv, kv_capacity, qsa_dh]
                    ),
                    helper.make_tensor_value_info(
                        f"past_key_values.{i}.value", TensorProto.INT8, ["batch", qsa_hkv, kv_capacity, qsa_dh]
                    ),
                    helper.make_tensor_value_info(
                        f"past_key_values.{i}.index_key",
                        TensorProto.FLOAT,
                        ["batch", state_capacity, idx_head_dim],
                    ),
                ]
            )
    inputs.extend(
        [
            helper.make_tensor_value_info("committed_length", TensorProto.INT32, ["batch"]),
            helper.make_tensor_value_info("sequence_length_minus_one", TensorProto.INT32, ["seq_minus_one_len"]),
            helper.make_tensor_value_info("cumulative_sequence_lengths", TensorProto.INT32, ["batch_plus_one"]),
        ]
    )
    for i in qsa_layers:
        inputs.append(
            helper.make_tensor_value_info(
                f"past_key_values.{i}.index_buffer", TensorProto.BFLOAT16, ["batch", 7, idx_head_dim]
            )
        )
        inputs.append(
            helper.make_tensor_value_info(f"past_key_values.{i}.index_lengths", TensorProto.INT32, ["batch", 2])
        )
    inputs.extend(
        [
            helper.make_tensor_value_info("fold.ctl", TensorProto.INT64, ["fold_ctl_len"]),
            helper.make_tensor_value_info("fold.ctx_commit", TensorProto.INT64, ["fold_ctx_commit_len"]),
            helper.make_tensor_value_info("fold.ctx_a", TensorProto.INT64, ["fold_ctx_a_len"]),
            helper.make_tensor_value_info("fold.ptrs", TensorProto.INT64, ["fold_ptrs_len"]),
            helper.make_tensor_value_info(
                "inputs_embeds", TensorProto.BFLOAT16, ["batch_size", "sequence_length", h_dim]
            ),
            helper.make_tensor_value_info("state_update_capture_count", TensorProto.INT32, ["batch"]),
        ]
    )
    if tree_verify:
        inputs.append(helper.make_tensor_value_info(TREE_INPUT, TensorProto.INT32, ["total_tokens"]))

    logits_vi = onnx.ValueInfoProto()
    logits_vi.name = "logits"
    logits_vi.type.tensor_type.elem_type = TensorProto.BFLOAT16
    outputs = [
        logits_vi,
        helper.make_tensor_value_info("present_position_ids", TensorProto.INT64, ["batch", kv_capacity]),
        helper.make_tensor_value_info("hidden_states", TensorProto.BFLOAT16, ["batch", "sequence_length", hc_dim]),
    ]
    for i in range(n_layers):
        if i % full_attn_interval != full_attn_interval - 1:
            outputs.append(
                helper.make_tensor_value_info(
                    f"present.{i}.conv_state", TensorProto.BFLOAT16, ["batch", gdn_qkv_dim, gdn_conv_len]
                )
            )
            outputs.append(
                helper.make_tensor_value_info(
                    f"present.{i}.recurrent_state", TensorProto.FLOAT, ["batch", gdn_hv, gdn_dv, gdn_dk]
                )
            )
            if i == ple_layer:
                outputs.append(
                    helper.make_tensor_value_info(
                        f"present.{ple_layer}.ple_conv_state",
                        TensorProto.BFLOAT16,
                        ["batch", hc_dim, ple_conv_state_len],
                    )
                )
                outputs.append(
                    helper.make_tensor_value_info(
                        f"present.{ple_layer}.ple_context", TensorProto.INT64, ["batch", "_d12"]
                    )
                )
        else:
            outputs.extend(
                [
                    helper.make_tensor_value_info(
                        f"present.{i}.key", TensorProto.INT8, ["batch", qsa_hkv, kv_capacity, qsa_dh]
                    ),
                    helper.make_tensor_value_info(
                        f"present.{i}.value", TensorProto.INT8, ["batch", qsa_hkv, kv_capacity, qsa_dh]
                    ),
                    helper.make_tensor_value_info(
                        f"present.{i}.index_key", TensorProto.FLOAT, ["batch", state_capacity, idx_head_dim]
                    ),
                ]
            )
    outputs.append(helper.make_tensor_value_info("validation.aggregate", TensorProto.INT32, ["validation_count"]))
    for i in qsa_layers:
        outputs.append(
            helper.make_tensor_value_info(
                f"present.{i}.index_buffer", TensorProto.BFLOAT16, ["batch", 7, idx_head_dim]
            )
        )
        outputs.append(helper.make_tensor_value_info(f"present.{i}.index_lengths", TensorProto.INT32, ["batch", 2]))
    outputs.extend(
        [
            helper.make_tensor_value_info("next_tokens", TensorProto.INT64, ["batch", "sequence_length"]),
            helper.make_tensor_value_info("fold.tail_done", TensorProto.INT32, ["batch"]),
            helper.make_tensor_value_info("fold.ctl_out", TensorProto.INT64, ["fold_ctl_len"]),
            helper.make_tensor_value_info("fold.ctx_commit_out", TensorProto.INT64, ["fold_ctx_commit_len"]),
        ]
    )
    for i in range(n_layers):
        if i == ple_layer:
            outputs.append(
                helper.make_tensor_value_info(
                    f"state_update.{ple_layer}.ple_conv_value",
                    TensorProto.BFLOAT16,
                    ["batch", state_update_capacity, hc_dim],
                )
            )
        if i % full_attn_interval != full_attn_interval - 1:
            outputs.append(
                helper.make_tensor_value_info(
                    f"state_update.{i}.conv_value",
                    TensorProto.BFLOAT16,
                    ["batch", state_update_capacity, gdn_qkv_dim],
                )
            )
            outputs.append(
                helper.make_tensor_value_info(
                    f"state_update.{i}.recurrent_capsule",
                    TensorProto.FLOAT,
                    ["batch", state_update_capacity * gdn_capsule_per_t],
                )
            )
        else:
            outputs.append(
                helper.make_tensor_value_info(
                    f"state_update.{i}.indexer_value",
                    TensorProto.BFLOAT16,
                    ["batch", state_update_capacity, idx_head_dim],
                )
            )
    outputs.append(
        helper.make_tensor_value_info("aux_hidden_states", TensorProto.BFLOAT16, ["batch", "sequence_length", aux_dim])
    )

    inits: list[TensorProto] = [
        numpy_helper.from_array(np.array([-2], dtype=np.int64), name="const_1d_0"),
        numpy_helper.from_array(np.array([9223372036854775807], dtype=np.int64), name="const_1d_1"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), name="const_1d_3"),
        numpy_helper.from_array(np.array([-1], dtype=np.int64), name="const_1d_11"),
        numpy_helper.from_array(np.array(1e-6, dtype=np.float32), name="const_1e-06_f32"),
        numpy_helper.from_array(np.array([-1, gdn_dv], dtype=np.int64), name="const_1d_17"),
        numpy_helper.from_array(np.array([0, 0, hc_count, h_dim], dtype=np.int64), name="const_1d_19"),
        numpy_helper.from_array(np.array(ple_scale_sqrt_h, dtype=np.float32), name="const_50.59644256269407_f32"),
        numpy_helper.from_array(np.array([0, 0, -1], dtype=np.int64), name="const_1d_21"),
        numpy_helper.from_array(np.array([gdn_z_dim], dtype=np.int64), name="v_model.layers.0.linear_attn.CastLike_145"),
        numpy_helper.from_array(np.array([-1, idx_qk_dim], dtype=np.int64), name="capture.indexer_qk_shape"),
        numpy_helper.from_array(np.array([hc_dim, h_dim], dtype=np.int64), name="skinny_gemm/4.0/split_lengths"),
        numpy_helper.from_array(np.array([0, 0, qsa_hq, 2 * qsa_dh], dtype=np.int64), name="contrib_const_q_4d"),
        numpy_helper.from_array(np.array([eff_dsa_total_seq], dtype=np.int32), name="contrib_const_dsa_total_seq"),
        numpy_helper.from_array(
            np.array([gdn_qkv_dim, gdn_z_dim, gdn_hv, gdn_hv], dtype=np.int64), name="contrib_const_split_gdn"
        ),
        numpy_helper.from_array(
            np.array([idx_qk_dim, qsa_q_gate_dim, qsa_kv_dim, qsa_kv_dim], dtype=np.int64),
            name="contrib_const_split_qsa",
        ),
        numpy_helper.from_array(np.array([-1, n_experts], dtype=np.int64), name="contrib_const_router_2d_shape"),
        numpy_helper.from_array(np.array([-verify_rows], dtype=np.int64), name="dflash_slice_neg4"),
        numpy_helper.from_array(np.array([0, 0, hc_count, h_dim], dtype=np.int64), name="dflash_aux_reshape_4d"),
        numpy_helper.from_array(np.array([-2], dtype=np.int64), name="dflash_aux_reduce_axis"),
        numpy_helper.from_array(np.array([0, 0, hc_count, h_dim], dtype=np.int64), name="const_hc_4d_shape"),
        numpy_helper.from_array(np.array([0, 0, hc_dim], dtype=np.int64), name="const_hc_3d_shape"),
        numpy_helper.from_array(np.array([-1], dtype=np.int64), name="const_axis_neg1"),
        numpy_helper.from_array(np.array([-2], dtype=np.int64), name="const_axis_neg2"),
        numpy_helper.from_array(np.array([qsa_dh, qsa_dh], dtype=np.int64), name="const_split_256_256"),
        numpy_helper.from_array(np.array([0, 0, qsa_attn_dim], dtype=np.int64), name="const_attn_6144_shape"),
        numpy_helper.from_array(np.array([n_experts, 2 * sh_inter], dtype=np.int64), name="const_split_512_1280"),
    ]

    for k_name, arr in sorted(kv_scales.items()):
        inits.append(numpy_helper.from_array(np.asarray(arr, dtype=np.float32), name=k_name))
    for _k_name, t_proto in sorted(embedded_weights.items()):
        t_copy = TensorProto()
        t_copy.CopyFrom(t_proto)
        if t_copy.name.endswith(".bf16") and t_copy.data_type == TensorProto.FLOAT:
            f32_t = torch.from_numpy(np.frombuffer(t_copy.raw_data, dtype=np.float32).copy())
            u16_bytes = f32_t.to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
            t_copy.data_type = TensorProto.BFLOAT16
            t_copy.raw_data = u16_bytes
        inits.append(t_copy)

    used_inputs = {inp for n in nodes for inp in n.input if inp}
    existing_init_names = {t.name for t in inits}
    for name in sorted(used_inputs):
        if name in existing_init_names:
            continue
        if name in tensor_locations:
            meta = tensor_locations[name]
            inits.append(
                make_ext_init(name, meta["location"], meta["offset"], meta["length"], meta["dtype"], meta["dims"])
            )

    graph = helper.make_graph(nodes, "qwen4_exp", inputs, outputs, initializer=inits)
    model = helper.make_model(
        graph,
        producer_name="mobius",
        opset_imports=[helper.make_opsetid("", 24), helper.make_opsetid("com.microsoft", 1)],
    )
    model.ir_version = 11
    fixed_kv_map = {
        **{
            f"past_key_values.{lid}.{sfx}": f"present.{lid}.{sfx}"
            for lid in sorted(qsa_layers, key=str)
            for sfx in ("key", "value")
        },
        "past_position_ids": "present_position_ids",
    }
    meta_props = (
        ("experiment.cuda_graph_device_lengths", "committed_length + sequence_length_minus_one"),
        ("experiment.cuda_graph_index_rotary", "static-expanded-initializer"),
        ("experiment.cuda_graph_index_state_type", "float32"),
        ("experiment.cuda_graph_indexer", "qwen.capture::PackedQSAIndexer;device lengths;compressed state"),
        ("experiment.cuda_graph_ple_empty_branch", "pruned"),
        ("experiment.cuda_graph_sequence_length", "per fixed binding"),
        ("experiment.fixed_kv_capacity", str(eff_dsa_total_seq)),
        ("experiment.fixed_kv_logical_length", "attention_mask.shape[1]"),
        ("experiment.fixed_kv_mapping", json.dumps(fixed_kv_map)),
        ("experiment.host_positions", "1"),
        (
            "experiment.static_execution",
            "fixedKV+index+positions;immutable-recurrent;deferred-status;no-fullcapture",
        ),
        ("experiment.validation_status_names", json.dumps(val_ins)),
        (
            "mobius.cache_abi",
            "qwen4-exp:position_ids;linear=conv_state,recurrent_state[,ple_conv_state,ple_context];qsa=key,value,index_key",
        ),
        (
            "mobius.hidden_states_abi",
            "pre-final-hyper-mixer;unpruned-sequence;row=tokens-consumed;mtp-input=(hidden[t],token[t+1])",
        ),
        ("mobius.logits_abi", "sequence-row-gather:input=logits_indices;axis=1;full-vocabulary"),
        ("mobius.ple_abi", "external-cpu-fp8:scaled-bfloat16;input=ple_embeddings.{zero_based_layer}"),
    )
    for k_prop, v_prop in meta_props:
        prop = model.metadata_props.add()
        prop.key = k_prop
        prop.value = v_prop
    return model


@torch.no_grad()
def build_embedding_from_hf(
    hf_loader: CheckpointTensorLoader, out_dir: Path, vocab_size: int = 248320, hidden_size: int = 2560
) -> dict[str, dict]:
    """Quantize `model.language_model.embed_tokens.weight` to per-row symmetric INT8 in `embedding.onnx.data` and save `embedding.onnx`."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    emb_f32 = hf_loader.read_tensor("model.language_model.embed_tokens.weight", device=dev).float()
    sc = (emb_f32.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-12)
    q_i8 = torch.round(emb_f32 / sc).clamp(-127.0, 127.0).to(torch.int8).cpu().numpy()
    sc_np = sc.to(torch.float32).cpu().numpy()

    i8_bytes = vocab_size * hidden_size
    s_bytes = vocab_size * 4
    data_path = out_dir / "embedding.onnx.data"
    with open(data_path, "wb") as f:
        f.write(q_i8.tobytes())
        f.write(sc_np.tobytes())

    emb_proto = build_embedding_model_proto(vocab_size=vocab_size, hidden_size=hidden_size)
    onnx.save_model(emb_proto, str(out_dir / "embedding.onnx"), save_as_external_data=False)
    return {
        "model.embed_tokens.weight": {
            "location": "embedding.onnx.data",
            "offset": 0,
            "length": i8_bytes,
            "dtype": TensorProto.INT8,
            "dims": [vocab_size, hidden_size],
        },
        "model.embed_tokens.weight.row_scales": {
            "location": "embedding.onnx.data",
            "offset": i8_bytes,
            "length": s_bytes,
            "dtype": TensorProto.FLOAT,
            "dims": [vocab_size, 1],
        },
    }


@torch.no_grad()
def build_ple_int8_from_hf(
    hf_loader: CheckpointTensorLoader,
    out_dir: Path,
    eos_token_id: int = 248044,
    *,
    arch: TargetArchSpec = DEFAULT_TARGET_ARCH,
    ple_scale: float | None = None,
    num_files: int = 1,
    shard_align: int = 65536,
) -> None:
    """Quantize all 128 PLE n-gram shards from `hf_loader` to INT8 `.data` file(s) and write `ple_table.txt`.

    Defaults to a single 64 KiB-aligned `ple_int8.data` file (`num_files=1`, `shard_align=65536`) for optimal
    Windows `MapViewOfFile` / Linux page / NVMe SSD read alignment. Pass `num_files=10` for the legacy
    `ple/ple_int8_00..09.data` layout.
    """
    if not (1 <= num_files <= 128):
        raise ValueError(f"num_files must be between 1 and 128, got {num_files}")
    if num_files > 1:
        (out_dir / "ple").mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ple_layer = arch.ple_layer_id
    ple_pfx = f"model.language_model.layers.{ple_layer}.ple.ple_embedding"

    mults = [int(x) for x in hf_loader.read_tensor(f"{ple_pfx}.layer_multipliers").tolist()]
    if len(mults) == 3:
        mults.append(0)
    vocabs = [int(x) for x in hf_loader.read_tensor(f"{ple_pfx}.ngram_heads_vocab_sizes").tolist()]
    offsets = [int(x) for x in hf_loader.read_tensor(f"{ple_pfx}.ngram_heads_offsets").tolist()]

    first_shard = hf_loader.read_tensor(f"{ple_pfx}.ngram_embedding.shard_0.weight", device=dev)
    head_dim = int(first_shard.shape[1])

    if ple_scale is not None:
        eff_scale = float(ple_scale)
    elif arch.is_qwen4_default and head_dim == 160:
        eff_scale = PLE_INT8_SCALE
    else:
        # Calibrate optimal p99.99 symmetric INT8 scale across 16 evenly spaced shards (~40 dB SNR).
        p9999_vals: list[float] = []
        for s_idx in range(0, 128, 8):
            st = first_shard if s_idx == 0 else hf_loader.read_tensor(
                f"{ple_pfx}.ngram_embedding.shard_{s_idx}.weight", device=dev
            )
            sample = st[:100000].float().abs().flatten()
            p9999_vals.append(float(torch.quantile(sample, 0.9999).item()))
        eff_scale = max(float(np.median(p9999_vals)) / 127.0, 1e-8)

    lines = [
        "qwen4_ple_table 1",
        f"n_heads {len(vocabs)}",
        f"head_dim {head_dim}",
        f"heads_per_ngram {arch.ple_heads_per_ngram}",
        f"eos {eos_token_id}",
        f"scale -{eff_scale:.12f}",
        "mult " + " ".join(str(x) for x in mults),
        "vocab " + " ".join(str(x) for x in vocabs),
        "offset " + " ".join(str(x) for x in offsets),
    ]

    base_count, rem = divmod(128, num_files)
    shards_per_file = [base_count + (1 if idx < rem else 0) for idx in range(num_files)]
    file_idx = 0
    in_file_count = 0
    cur_f = None
    cur_rel = ""
    cur_off = 0
    inv_scale = 1.0 / eff_scale

    try:
        for s in range(128):
            if cur_f is None:
                cur_rel = "ple_int8.data" if num_files == 1 else f"ple/ple_int8_{file_idx:02d}.data"
                cur_f = open(out_dir / cur_rel, "wb")  # noqa: SIM115
                cur_off = 0
                in_file_count = 0
            t = (
                first_shard
                if s == 0
                else hf_loader.read_tensor(f"{ple_pfx}.ngram_embedding.shard_{s}.weight", device=dev)
            )
            rows, _width = int(t.shape[0]), int(t.shape[1])
            q_i8 = torch.round(t.float() * inv_scale).clamp(-127.0, 127.0).to(torch.int8).cpu().numpy()
            raw_bytes = q_i8.tobytes()
            if shard_align > 1:
                pad = (shard_align - (cur_off % shard_align)) % shard_align
                if pad > 0:
                    cur_f.write(b"\x00" * pad)
                    cur_off += pad
            cur_f.write(raw_bytes)
            lines.append(f"shard {cur_rel} {cur_off} {rows}")
            cur_off += len(raw_bytes)
            in_file_count += 1
            if in_file_count == shards_per_file[file_idx]:
                if shard_align > 1:
                    tail_pad = (shard_align - (cur_off % shard_align)) % shard_align
                    if tail_pad > 0:
                        cur_f.write(b"\x00" * tail_pad)
                        cur_off += tail_pad
                cur_f.close()
                cur_f = None
                file_idx += 1
    finally:
        if cur_f is not None:
            cur_f.close()

    (out_dir / "ple_table.txt").write_text("\n".join(lines) + "\n")


@torch.no_grad()
def build_target_non_qmoe_from_hf(
    hf_loader: CheckpointTensorLoader,
    out_dir: Path,
    fast_quant_prepack_fn: Callable,
    max_rotary_rows: int = 262144,
    rope_config: RopeConfig = DEFAULT_ROPE,
    arch: TargetArchSpec = DEFAULT_TARGET_ARCH,
) -> tuple[dict[str, dict], dict[str, TensorProto]]:
    """Build `norm_and_rope.data`, `attn_consts.data`, `contrib_weights.data`, `matmul_int8.data`, `matmul_scales.data`
    and embedded layer norms directly from `hf_loader`.
    """
    tensor_locations: dict[str, dict] = {}
    embedded_weights: dict[str, TensorProto] = {}

    norm_writer = BinaryBlobWriter(out_dir / "norm_and_rope.data")
    attn_writer = BinaryBlobWriter(out_dir / "attn_consts.data")
    contrib_writer = BinaryBlobWriter(out_dir / "contrib_weights.data")
    mm_w_writer = BinaryBlobWriter(out_dir / "matmul_int8.data")
    mm_s_writer = BinaryBlobWriter(out_dir / "matmul_scales.data")

    try:
        cos, sin = target_rope(torch.arange(max_rotary_rows, dtype=torch.float32), rope_config)
        cos32, sin32 = cos.to(torch.bfloat16), sin.to(torch.bfloat16)
        cos64 = torch.cat([cos32, cos32], dim=-1).contiguous()
        sin64 = torch.cat([sin32, sin32], dim=-1).contiguous()

        tensor_locations["model.rotary_emb.cos_cache"] = norm_writer.write_aligned(
            cos32.view(torch.uint16).numpy().tobytes(), TensorProto.BFLOAT16, [max_rotary_rows, 32]
        )
        tensor_locations["model.rotary_emb.sin_cache"] = norm_writer.write_aligned(
            sin32.view(torch.uint16).numpy().tobytes(), TensorProto.BFLOAT16, [max_rotary_rows, 32]
        )
        tensor_locations["capture.indexer_cos_cache.folded"] = attn_writer.write_aligned(
            cos64.view(torch.uint16).numpy().tobytes(), TensorProto.BFLOAT16, [max_rotary_rows, 64]
        )
        tensor_locations["capture.indexer_sin_cache.folded"] = attn_writer.write_aligned(
            sin64.view(torch.uint16).numpy().tobytes(), TensorProto.BFLOAT16, [max_rotary_rows, 64]
        )

        def write_bf16(writer: BinaryBlobWriter, t: torch.Tensor) -> dict:
            t_c = t.to(torch.bfloat16).contiguous().cpu()
            return writer.write_aligned(t_c.view(torch.uint16).numpy().tobytes(), TensorProto.BFLOAT16, list(t_c.shape))

        def write_quant_matmul(name_base: str, w_nk: torch.Tensor, bits: int = 8) -> None:
            qb, qs = fast_quant_prepack_fn(w_nk, bits=bits, block_size=32, is_qmoe=False)
            qw_name = f"{name_base}.qweight"
            qs_name = f"{name_base}.scales"
            tensor_locations[qw_name] = mm_w_writer.write_aligned(
                qb.view(torch.uint8).numpy().tobytes(), TensorProto.UINT8, list(qb.shape)
            )
            tensor_locations[qs_name] = mm_s_writer.write_aligned(
                qs.view(torch.uint16).numpy().tobytes(), TensorProto.BFLOAT16, list(qs.shape)
            )

        lin_bits = arch.linear_bits
        full_attn_interval = arch.full_attention_interval
        ple_layer = arch.ple_layer_id

        for i in range(arch.num_hidden_layers):
            base = layer_base_node_id(i)
            mp_base = 0 if i == 0 else (3 + 2 * (i - 1))
            lpfx = f"model.language_model.layers.{i}"

            if i == ple_layer:
                # PLE norms, conv1d, and merged key_proj + value_proj
                for p_key, oname in (
                    (f"{lpfx}.ple.norm_key.weight", f"v_model.layers.{ple_layer}.ple.norm_key.Add_200.folded"),
                    (f"{lpfx}.ple.norm_query.weight", f"v_model.layers.{ple_layer}.ple.norm_query.Add_204.folded"),
                    (f"{lpfx}.ple.norm_conv.weight", f"v_model.layers.{ple_layer}.ple.norm_conv.Add_224.folded"),
                ):
                    w_n = (1.0 + hf_loader.read_tensor(p_key).float()).to(torch.bfloat16)
                    embedded_weights[oname] = make_bf16_tensor(oname, w_n.view(torch.uint16).numpy(), list(w_n.shape))
                ple_conv = hf_loader.read_tensor(f"{lpfx}.ple.conv1d.weight")
                tensor_locations[f"model.layers.{ple_layer}.ple.conv1d.weight"] = write_bf16(norm_writer, ple_conv)
                ple_kv = torch.cat(
                    [
                        hf_loader.read_tensor(f"{lpfx}.ple.key_proj.weight"),
                        hf_loader.read_tensor(f"{lpfx}.ple.value_proj.weight"),
                    ],
                    dim=0,
                )
                write_quant_matmul("merged_proj.2.weight_t", ple_kv, bits=lin_bits)

            # Attn hyper-connection
            w_hc_a = (1.0 + hf_loader.read_tensor(f"{lpfx}.attn_hyper_connection.hc_norm.weight").float()).to(
                torch.bfloat16
            )
            hc_a_name = f"v_model.layers.{i}.attn_hyper_connection.hc_norm.Add_{base}.folded"
            embedded_weights[hc_a_name] = make_bf16_tensor(
                hc_a_name, w_hc_a.view(torch.uint16).numpy(), list(w_hc_a.shape)
            )

            tensor_locations[
                f"model.layers.{i}.attn_hyper_connection.input_mix_weight_down.weight_t.hc_tiled_down.untiled_bf16"
            ] = write_bf16(
                contrib_writer, hf_loader.read_tensor(f"{lpfx}.attn_hyper_connection.input_mix_weight_down.weight").T
            )
            tensor_locations[
                f"model.layers.{i}.attn_hyper_connection.input_mix_weight_up.weight_t.hc_tiled_up.untiled_bf16"
            ] = write_bf16(
                contrib_writer, hf_loader.read_tensor(f"{lpfx}.attn_hyper_connection.input_mix_weight_up.weight").T
            )
            tensor_locations[f"model.layers.{i}.attn_hyper_connection.block_inject_weight.weight_t"] = write_bf16(
                norm_writer, hf_loader.read_tensor(f"{lpfx}.attn_hyper_connection.block_inject_weight.weight").T
            )

            if i % full_attn_interval != full_attn_interval - 1:
                w_in = torch.cat(
                    [
                        hf_loader.read_tensor(f"{lpfx}.linear_attn.in_proj_qkv.weight"),
                        hf_loader.read_tensor(f"{lpfx}.linear_attn.in_proj_z.weight"),
                        hf_loader.read_tensor(f"{lpfx}.linear_attn.in_proj_b.weight"),
                        hf_loader.read_tensor(f"{lpfx}.linear_attn.in_proj_a.weight"),
                    ],
                    dim=0,
                )
                write_quant_matmul(f"merged_proj.{mp_base}.weight_t", w_in, bits=lin_bits)
                write_quant_matmul(
                    f"model.layers.{i}.linear_attn.out_proj.weight_t",
                    hf_loader.read_tensor(f"{lpfx}.linear_attn.out_proj.weight"),
                    bits=lin_bits,
                )
                tensor_locations[f"model.layers.{i}.linear_attn.conv1d.weight"] = write_bf16(
                    norm_writer, hf_loader.read_tensor(f"{lpfx}.linear_attn.conv1d.weight")
                )
                tensor_locations[f"model.layers.{i}.linear_attn.norm.weight"] = write_bf16(
                    norm_writer, hf_loader.read_tensor(f"{lpfx}.linear_attn.norm.weight")
                )
                a_log = hf_loader.read_tensor(f"{lpfx}.linear_attn.A_log").float().numpy()
                dt_bias = hf_loader.read_tensor(f"{lpfx}.linear_attn.dt_bias").float().numpy()
                embedded_weights[f"model.layers.{i}.linear_attn.A_log.f32"] = numpy_helper.from_array(
                    a_log, name=f"model.layers.{i}.linear_attn.A_log.f32"
                )
                embedded_weights[f"model.layers.{i}.linear_attn.dt_bias.f32"] = numpy_helper.from_array(
                    dt_bias, name=f"model.layers.{i}.linear_attn.dt_bias.f32"
                )
                mlp_off = 65
            else:
                w_qsa = torch.cat(
                    [
                        hf_loader.read_tensor(f"{lpfx}.self_attn.indexer.index_qk_proj.weight"),
                        hf_loader.read_tensor(f"{lpfx}.self_attn.q_proj.weight"),
                        hf_loader.read_tensor(f"{lpfx}.self_attn.k_proj.weight"),
                        hf_loader.read_tensor(f"{lpfx}.self_attn.v_proj.weight"),
                    ],
                    dim=0,
                )
                write_quant_matmul(f"merged_proj.{mp_base}.weight_t", w_qsa, bits=lin_bits)
                write_quant_matmul(
                    f"model.layers.{i}.self_attn.o_proj.weight_t",
                    hf_loader.read_tensor(f"{lpfx}.self_attn.o_proj.weight"),
                    bits=lin_bits,
                )
                iq_n = (1.0 + hf_loader.read_tensor(f"{lpfx}.self_attn.indexer.q_layernorm.weight").float()).to(
                    torch.bfloat16
                )
                ik_n = (1.0 + hf_loader.read_tensor(f"{lpfx}.self_attn.indexer.k_layernorm.weight").float()).to(
                    torch.bfloat16
                )
                iq_name = f"v_model.layers.{i}.self_attn.indexer.q_layernorm.Add_{base + 25}.folded.bf16"
                ik_name = f"v_model.layers.{i}.self_attn.indexer.k_layernorm.Add_{base + 29}.folded.bf16"
                embedded_weights[iq_name] = make_bf16_tensor(iq_name, iq_n.view(torch.uint16).numpy(), list(iq_n.shape))
                embedded_weights[ik_name] = make_bf16_tensor(ik_name, ik_n.view(torch.uint16).numpy(), list(ik_n.shape))

                qn_f32 = (
                    (1.0 + hf_loader.read_tensor(f"{lpfx}.self_attn.q_norm.weight").float()).numpy().astype(np.float32)
                )
                kn_f32 = (
                    (1.0 + hf_loader.read_tensor(f"{lpfx}.self_attn.k_norm.weight").float()).numpy().astype(np.float32)
                )
                qn_name = f"v_model.layers.{i}.self_attn.q_norm.Add_{base + 47}.folded"
                kn_name = f"v_model.layers.{i}.self_attn.k_norm.Add_{base + 61}.folded"
                embedded_weights[qn_name] = numpy_helper.from_array(qn_f32, name=qn_name)
                embedded_weights[kn_name] = numpy_helper.from_array(kn_f32, name=kn_name)
                mlp_off = 103

            mb = base + mlp_off
            w_hc_m = (1.0 + hf_loader.read_tensor(f"{lpfx}.mlp_hyper_connection.hc_norm.weight").float()).to(
                torch.bfloat16
            )
            hc_m_name = f"v_model.layers.{i}.mlp_hyper_connection.hc_norm.Add_{mb}.folded"
            embedded_weights[hc_m_name] = make_bf16_tensor(
                hc_m_name, w_hc_m.view(torch.uint16).numpy(), list(w_hc_m.shape)
            )

            tensor_locations[
                f"model.layers.{i}.mlp_hyper_connection.input_mix_weight_down.weight_t.hc_tiled_down.untiled_bf16"
            ] = write_bf16(
                contrib_writer, hf_loader.read_tensor(f"{lpfx}.mlp_hyper_connection.input_mix_weight_down.weight").T
            )
            tensor_locations[
                f"model.layers.{i}.mlp_hyper_connection.input_mix_weight_up.weight_t.hc_tiled_up.untiled_bf16"
            ] = write_bf16(
                contrib_writer, hf_loader.read_tensor(f"{lpfx}.mlp_hyper_connection.input_mix_weight_up.weight").T
            )
            tensor_locations[f"model.layers.{i}.mlp_hyper_connection.block_inject_weight.weight_t"] = write_bf16(
                norm_writer, hf_loader.read_tensor(f"{lpfx}.mlp_hyper_connection.block_inject_weight.weight").T
            )

            w_rgu = torch.cat(
                [
                    hf_loader.read_tensor(f"{lpfx}.mlp.gate.weight"),
                    hf_loader.read_tensor(f"{lpfx}.mlp.shared_expert.gate_proj.weight"),
                    hf_loader.read_tensor(f"{lpfx}.mlp.shared_expert.up_proj.weight"),
                ],
                dim=0,
            ).T
            tensor_locations[f"merged_proj.{mp_base + 1}.weight_t"] = write_bf16(norm_writer, w_rgu)
            tensor_locations[f"model.layers.{i}.mlp.shared_expert.down_proj.weight_t"] = write_bf16(
                norm_writer, hf_loader.read_tensor(f"{lpfx}.mlp.shared_expert.down_proj.weight").T
            )
            tensor_locations[f"model.layers.{i}.mlp.shared_expert_gate.weight_t"] = write_bf16(
                norm_writer, hf_loader.read_tensor(f"{lpfx}.mlp.shared_expert_gate.weight").T
            )

        # Final hyper-connection mixer & LM head (always INT8 for high precision)
        w_hc_f = (1.0 + hf_loader.read_tensor("model.language_model.hyper_connection_mixer.hc_norm.weight").float()).to(
            torch.bfloat16
        )
        hc_f_name = "v_model.hyper_connection_mixer.hc_norm.Add_5815.folded"
        embedded_weights[hc_f_name] = make_bf16_tensor(hc_f_name, w_hc_f.view(torch.uint16).numpy(), list(w_hc_f.shape))
        tensor_locations["model.hyper_connection_mixer.input_mix_weight_down.weight_t.hc_tiled_down.untiled_bf16"] = (
            write_bf16(
                contrib_writer,
                hf_loader.read_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight").T,
            )
        )
        tensor_locations["model.hyper_connection_mixer.input_mix_weight_up.weight_t.hc_tiled_up.untiled_bf16"] = (
            write_bf16(
                contrib_writer,
                hf_loader.read_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight").T,
            )
        )
        write_quant_matmul("lm_head.weight_t", hf_loader.read_tensor("lm_head.weight"), bits=8)
    finally:
        norm_writer.close()
        attn_writer.close()
        contrib_writer.close()
        mm_w_writer.close()
        mm_s_writer.close()

    return tensor_locations, embedded_weights


@torch.no_grad()
def build_dflash2_from_hf(
    dflash_dir: Path,
    out_dir: Path,
    shared_locations: dict[str, dict],
    fast_quant_prepack_fn: Callable,
    max_position: int = 262148,
    dflash_arch: DFlashArchSpec | None = None,
    *,
    filename: str = "dflash2.onnx",
    int4_lm_head: Mapping[str, tuple[bytes, int, list[int]]] | None = None,
    selector_depth_scales: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, dict]:
    """Quantize and pack `<filename>.data` and save `filename` from `dflash_dir`.

    `int4_lm_head` maps the `INT4_LM_HEAD` tensors to their (bytes, type, dims): the drafter stores that head and needs only
    the embedding of the target in `shared_locations`. Without it the drafter shares the target's INT8 LM head.
    """
    dflash_loader = CheckpointTensorLoader(dflash_dir)
    if dflash_arch is None:
        dflash_arch = DFlashArchSpec.from_hf_dir(dflash_dir)
    cfg = json.loads((dflash_dir / "config.json").read_text())
    block_size = dflash_arch.block_size
    num_draft_tokens = dflash_arch.num_draft_tokens
    selector_top_k = dflash_arch.selector_top_k
    sliding_window = dflash_arch.sliding_window
    rope_theta = dflash_arch.rope_theta
    head_dim = dflash_arch.head_dim
    conv_g = dflash_arch.conv_group_size
    n_groups = dflash_arch.num_conv_groups
    n_layers = dflash_arch.num_hidden_layers
    if (
        head_dim != 128
        or rope_theta <= 1.0
        or cfg.get("rope_parameters", {}).get("rope_type", "default") != "default"
    ):
        raise ValueError(
            f"RC5 DFlash2 requires independent default RoPE with head_dim=128 and theta>1, got head_dim={head_dim}, theta={rope_theta}"
        )

    shared = ["model.embed_tokens.weight", "model.embed_tokens.weight.row_scales"]
    if int4_lm_head is None:
        shared.extend(INT8_LM_HEAD)
    dflash_locations: dict[str, dict] = {name: shared_locations[name] for name in shared}
    writer = BinaryBlobWriter(out_dir / f"{filename}.data")
    base_kernels_u16: dict[str, np.ndarray] = {}

    try:

        def write_int4(name_base: str, w_nk: torch.Tensor) -> None:
            qb, qs = fast_quant_prepack_fn(w_nk.contiguous(), bits=4, block_size=32, is_qmoe=False)
            dflash_locations[f"{name_base}.qweight"] = writer.write_aligned(
                qb.view(torch.uint8).numpy().tobytes(), TensorProto.UINT8, list(qb.shape)
            )
            dflash_locations[f"{name_base}.scales"] = writer.write_aligned(
                qs.view(torch.uint16).numpy().tobytes(), TensorProto.BFLOAT16, list(qs.shape)
            )

        def write_bf16(name: str, t: torch.Tensor, dims: list[int] | None = None) -> None:
            t_c = t.to(torch.bfloat16).contiguous().cpu()
            dflash_locations[name] = writer.write_aligned(
                t_c.view(torch.uint16).numpy().tobytes(), TensorProto.BFLOAT16, dims or list(t_c.shape)
            )

        write_int4("dflash2.fc.MatMul.weight", dflash_loader.read_tensor("fc.weight"))
        for lid in range(n_layers):
            w_qkv = torch.cat(
                [
                    dflash_loader.read_tensor(f"layers.{lid}.self_attn.q_proj.weight"),
                    dflash_loader.read_tensor(f"layers.{lid}.self_attn.k_proj.weight"),
                    dflash_loader.read_tensor(f"layers.{lid}.self_attn.v_proj.weight"),
                ],
                dim=0,
            )
            write_int4(f"dflash2.layers.{lid}.attn.qkv_proj.MatMul.weight", w_qkv)
            write_int4(
                f"dflash2.layers.{lid}.attn.o_proj.MatMul.weight",
                dflash_loader.read_tensor(f"layers.{lid}.self_attn.o_proj.weight"),
            )
            w_gu = torch.cat(
                [
                    dflash_loader.read_tensor(f"layers.{lid}.mlp.gate_proj.weight"),
                    dflash_loader.read_tensor(f"layers.{lid}.mlp.up_proj.weight"),
                ],
                dim=0,
            )
            write_int4(f"dflash2.layers.{lid}.mlp.gate_up_proj.MatMul.weight", w_gu)
            write_int4(
                f"dflash2.layers.{lid}.mlp.down_proj.MatMul.weight",
                dflash_loader.read_tensor(f"layers.{lid}.mlp.down_proj.weight"),
            )

        for lid in range(n_layers):
            for kind in ("attention_conv", "mlp_conv"):
                bk = dflash_loader.read_tensor(f"layers.{lid}.{kind}.base_kernel").to(torch.bfloat16).contiguous()
                pfx = f"/dflash2/layers.{lid}/{kind}"
                write_bf16(f"{pfx}/finish.base_kernel.0", bk[1, 0].unsqueeze(0), [1, n_groups, conv_g])
                write_bf16(f"{pfx}/finish.base_kernel.1", bk[1, 1].unsqueeze(0), [1, n_groups, conv_g])
                write_bf16(f"{pfx}/prepare.base_kernel.0", bk[0, 0].unsqueeze(0), [1, n_groups, conv_g])
                write_bf16(f"{pfx}/prepare.base_kernel.1", bk[0, 1].unsqueeze(0), [1, n_groups, conv_g])
                base_kernels_u16[f"{pfx}/base_kernel_all_1x4x{n_groups}x{conv_g}"] = (
                    bk.reshape(1, 1, 4, n_groups, conv_g).view(torch.uint16).numpy().copy()
                )

        write_bf16(
            "dflash2.candidate_selector.predecessor_codebook",
            dflash_loader.read_tensor("candidate_selector.predecessor_codebook"),
        )
        write_bf16(
            "dflash2.candidate_selector.successor_codebook",
            dflash_loader.read_tensor("candidate_selector.successor_codebook"),
        )

        cos, sin = dflash_rope(np.arange(max_position, dtype=np.float64), head_dim, rope_theta)
        cos_d, sin_d = cos.to(torch.bfloat16), sin.to(torch.bfloat16)
        write_bf16("dflash2.cos_cache", cos_d)
        write_bf16("dflash2.hidden_norm.weight", dflash_loader.read_tensor("hidden_norm.weight"))

        for lid in range(n_layers):
            write_bf16(
                f"dflash2.layers.{lid}.attention_conv.kernel_projection.MatMul.weight",
                dflash_loader.read_tensor(f"layers.{lid}.attention_conv.kernel_projection.weight").T,
            )
            write_bf16(
                f"dflash2.layers.{lid}.input_layernorm.weight",
                dflash_loader.read_tensor(f"layers.{lid}.input_layernorm.weight"),
            )
            write_bf16(
                f"dflash2.layers.{lid}.mlp_conv.kernel_projection.MatMul.weight",
                dflash_loader.read_tensor(f"layers.{lid}.mlp_conv.kernel_projection.weight").T,
            )
            write_bf16(
                f"dflash2.layers.{lid}.post_attention_layernorm.weight",
                dflash_loader.read_tensor(f"layers.{lid}.post_attention_layernorm.weight"),
            )
            write_bf16(
                f"dflash2.layers.{lid}.self_attn.k_norm.weight",
                dflash_loader.read_tensor(f"layers.{lid}.self_attn.k_norm.weight"),
            )
            write_bf16(
                f"dflash2.layers.{lid}.self_attn.q_norm.weight",
                dflash_loader.read_tensor(f"layers.{lid}.self_attn.q_norm.weight"),
            )

        write_bf16("dflash2.norm.weight", dflash_loader.read_tensor("norm.weight"))
        write_bf16(
            "dflash2.selector.hidden_projection.MatMul.weight",
            dflash_loader.read_tensor("candidate_selector.hidden_projection.weight").T,
        )
        write_bf16("dflash2.sin_cache", sin_d)
        if int4_lm_head is not None:
            for name in INT4_LM_HEAD:
                dflash_locations[name] = writer.write_aligned(*int4_lm_head[name])
    finally:
        writer.close()

    dflash_proto = build_dflash2_model_proto(
        dflash_locations,
        base_kernels_u16,
        block_size=block_size,
        num_draft_tokens=num_draft_tokens,
        selector_top_k=selector_top_k,
        sliding_window=sliding_window,
        dflash_arch=dflash_arch,
        selector_depth_scales=selector_depth_scales,
    )
    onnx.save_model(dflash_proto, str(out_dir / filename), save_as_external_data=False)
    return dflash_locations


@torch.no_grad()
def build_expert_profile_from_hf(
    hf_loader: CheckpointTensorLoader,
    out_path: Path,
    layer_kl_weights: list[float] | None = None,
    num_layers: int = 48,
    num_experts: int = 512,
) -> None:
    """Synthesize a layer-balanced STRP v1 `expert-profile.bin` from per-layer router gate norms.

    Experts are ranked descending by router gate L2 norm within each layer and round-robin
    interleaved across layers (breaking cross-layer ties by `layer_kl_weights` descending,
    then layer id ascending). This avoids cross-layer norm scale skew starving late layers
    while preserving exact within-layer expert priority.
    """
    per_layer_ranked: list[list[int]] = []
    for lid in range(num_layers):
        g = hf_loader.read_tensor(f"model.language_model.layers.{lid}.mlp.gate.weight").float()
        row_norms = torch.linalg.vector_norm(g, dim=1).tolist()
        n = min(num_experts, len(row_norms))
        ranked_experts = sorted(range(n), key=lambda eid: (-row_norms[eid], eid))
        per_layer_ranked.append(ranked_experts)

    layer_order = sorted(
        range(num_layers),
        key=lambda lid: (
            -(float(layer_kl_weights[lid]) if layer_kl_weights is not None and lid < len(layer_kl_weights) else 1.0),
            lid,
        ),
    )
    max_rank = max((len(r) for r in per_layer_ranked), default=0)
    ordered_pairs: list[tuple[int, int]] = []
    for rank in range(max_rank):
        for lid in layer_order:
            if rank < len(per_layer_ranked[lid]):
                ordered_pairs.append((lid, per_layer_ranked[lid][rank]))

    n_ranked = len(ordered_pairs)
    header = struct.pack("<6I", STRP_MAGIC, 1, num_layers, num_experts, n_ranked, n_ranked)
    entries = np.zeros((n_ranked, 2), dtype=np.uint16)
    for idx, (lid, eid) in enumerate(ordered_pairs):
        entries[idx, 0] = lid
        entries[idx, 1] = eid
    out_path.write_bytes(header + entries.tobytes())


def write_weights_pool_txt(out_dir: Path, tensor_locations: dict[str, dict]) -> None:
    """Write `weights_pool.txt` mapping the 5 device-pooled initializers across `target` and `dflash2`."""
    pooled_specs = [
        ("model.rotary_emb.cos_cache", ("target",)),
        ("model.rotary_emb.sin_cache", ("target",)),
        ("capture.indexer_cos_cache.folded", ("target",)),
        ("capture.indexer_sin_cache.folded", ("target",)),
        ("lm_head.weight_t.qweight", ("target", "dflash2")),
    ]
    pool_lines = ["qwen4_weights_pool 1"]
    session_lines: list[str] = []
    for pid, (t_name, sessions) in enumerate(pooled_specs):
        meta = tensor_locations[t_name]
        dims_str = " ".join(str(d) for d in meta["dims"])
        pool_lines.append(
            f"pool {pid} {meta['dtype']} {meta['offset']} {meta['length']} {len(meta['dims'])} {dims_str} {meta['location']}"
        )
        for sess in sessions:
            session_lines.append(f"session {sess} {t_name} {pid}")
    (out_dir / "weights_pool.txt").write_text("\n".join(pool_lines + session_lines) + "\n")


def _extract_bank_metadata_from_onnx(
    bank_dir: Path, read_only_dir: Path | None = None
) -> tuple[dict[str, dict], dict[str, TensorProto]]:
    tensor_locations: dict[str, dict] = {}
    embedded_weights: dict[str, TensorProto] = {}

    def resolve(rel: str) -> Path:
        # Files absent from a partially staged `bank_dir` are unchanged, so they are read from `read_only_dir`.
        p = bank_dir / rel
        return read_only_dir / rel if read_only_dir is not None and not p.is_file() else p

    target_filename = "model.onnx"
    config_path = resolve("genai_config.json")
    if config_path.is_file():
        target_filename = (
            json.loads(config_path.read_text()).get("model", {}).get("decoder", {}).get("filename", "model.onnx")
        )
    if not resolve(target_filename).is_file() and resolve("model.onnx").is_file():
        target_filename = "model.onnx"
    target_root = bank_dir if read_only_dir is None or (bank_dir / target_filename).is_file() else read_only_dir
    if not (target_root / target_filename).resolve().is_relative_to(target_root.resolve()):
        raise ValueError("Target graph must be inside the reused package")
    for m_name in ("embedding.onnx", target_filename, "dflash2.onnx"):
        p = resolve(m_name)
        if not p.is_file():
            continue
        m = onnx.load(str(p), load_external_data=False)
        # External-data locations are relative to their graph; the metadata records them relative to the package.
        graph_dir = PurePosixPath(m_name.replace("\\", "/")).parent
        for t in m.graph.initializer:
            ext = {e.key: e.value for e in t.external_data}
            if ext and "location" in ext:
                if ".mlp.fc1_experts_" in t.name or ".mlp.fc2_experts_" in t.name:
                    continue
                location = ext["location"]
                # ONNX Runtime resolves external data inside the graph's own folder, so a location may not leave it.
                in_graph_dir = posixpath.normpath(location.replace("\\", "/"))
                if in_graph_dir == ".." or in_graph_dir.startswith(("../", "/")) or PureWindowsPath(location).drive:
                    raise ValueError(f"{m_name}: external data of {t.name} ({location!r}) leaves the graph's folder")
                if graph_dir != PurePosixPath("."):
                    location = (graph_dir / in_graph_dir).as_posix()
                tensor_locations[t.name] = {
                    "location": location,
                    "offset": int(ext.get("offset", 0)),
                    "length": int(ext.get("length", 0)),
                    "dtype": int(t.data_type),
                    "dims": list(t.dims),
                }
            elif (
                m_name == target_filename
                and ("layers." in t.name or "hyper_connection_mixer" in t.name)
                and t.name != "v_model.layers.0.linear_attn.CastLike_145"
            ):
                t_copy = TensorProto()
                t_copy.CopyFrom(t)
                embedded_weights[t.name] = t_copy
    return tensor_locations, embedded_weights


def load_bank_metadata_from_dir(bank_dir: Path) -> tuple[dict[str, dict], dict[str, TensorProto]]:
    """Load `(tensor_locations, embedded_weights)` from `bank_dir/bank_metadata.json` or existing ONNX headers."""
    meta_json = bank_dir / "bank_metadata.json"
    if meta_json.is_file():
        data = json.loads(meta_json.read_text())
        tensor_locations = data["tensor_locations"]
        embedded_weights: dict[str, TensorProto] = {}
        for name, item in data["embedded_weights"].items():
            t = TensorProto()
            t.name = name
            t.data_type = int(item["dtype"])
            t.dims.extend(item["dims"])
            t.raw_data = base64.b85decode(item["raw_b85"])
            embedded_weights[name] = t
        return tensor_locations, embedded_weights

    return _extract_bank_metadata_from_onnx(bank_dir)


def save_bank_metadata_to_dir(
    out_dir: Path,
    tensor_locations: dict[str, dict],
    embedded_weights: dict[str, TensorProto],
    position_config: dict | None = None,
    checkpoint_fingerprint: str | None = None,
    *,
    target_arch: TargetArchSpec | None = None,
    dflash_arch: DFlashArchSpec | None = None,
    dflash_checkpoint_fingerprint: str | None = None,
) -> None:
    """Save `bank_metadata.json` so subsequent multi-preset builds can reuse binary `.data` banks without parsing ONNX.

    `target_arch` / `dflash_arch` record the architectures the banks were built for, and `linear_bits` the packed
    projection bit width, so reuse can validate the banks without the original checkpoint configs.
    `checkpoint_fingerprint` / `dflash_checkpoint_fingerprint` record the target / drafter checkpoint weights.
    """
    meta_json = out_dir / "bank_metadata.json"
    prev: dict = json.loads(meta_json.read_text()) if meta_json.is_file() else {}
    non_qmoe_locs = {
        k: v
        for k, v in tensor_locations.items()
        if not str(v.get("location", "")).startswith("qmoe_")
        and ".mlp.fc1_experts_" not in k
        and ".mlp.fc2_experts_" not in k
    }
    emb_serialized = {
        name: {
            "dtype": int(t.data_type),
            "dims": list(t.dims),
            "raw_b85": base64.b85encode(t.raw_data).decode("ascii"),
        }
        for name, t in embedded_weights.items()
    }
    metadata: dict = {"tensor_locations": non_qmoe_locs, "embedded_weights": emb_serialized}
    eff_pos = position_config if position_config is not None else prev.get("position_config")
    if eff_pos is not None:
        metadata["position_config"] = eff_pos
    eff_fp = checkpoint_fingerprint if checkpoint_fingerprint is not None else prev.get("checkpoint_fingerprint")
    if eff_fp is not None:
        metadata["checkpoint_fingerprint"] = eff_fp
    eff_dflash_fp = (
        dflash_checkpoint_fingerprint
        if dflash_checkpoint_fingerprint is not None
        else prev.get("dflash_checkpoint_fingerprint")
    )
    if eff_dflash_fp is not None:
        metadata["dflash_checkpoint_fingerprint"] = eff_dflash_fp
    eff_target = target_arch.to_dict() if target_arch is not None else prev.get("target_arch")
    if eff_target is not None:
        metadata["target_arch"] = eff_target
    eff_dflash = dflash_arch.to_dict() if dflash_arch is not None else prev.get("dflash_arch")
    if eff_dflash is not None:
        metadata["dflash_arch"] = eff_dflash
    try:
        eff_bits = infer_projection_bits(non_qmoe_locs)
    except ValueError:
        eff_bits = None
    if eff_bits is None:
        eff_bits = target_arch.linear_bits if target_arch is not None else prev.get("linear_bits")
    if eff_bits is not None:
        metadata["linear_bits"] = int(eff_bits)
    write_text_replacing(meta_json, json.dumps(metadata, indent=2) + "\n")


_PROJECTION_QWEIGHT_RE = re.compile(
    r"^(merged_proj\.\d+|model\.layers\.\d+\.(linear_attn\.out_proj|self_attn\.o_proj))\.weight_t\.qweight$"
)


def infer_projection_bits(tensor_locations: dict[str, dict]) -> int | None:
    """Return the bit width of the packed GDN/QSA/PLE projection banks (`[N, K / 32, 32 * bits / 8]` qweights)."""
    bits = {
        int(meta["dims"][-1]) * 8 // 32
        for name, meta in tensor_locations.items()
        if _PROJECTION_QWEIGHT_RE.match(name) and len(meta.get("dims", ())) == 3
    }
    if len(bits) > 1:
        raise ValueError(f"Projection banks mix bit widths {sorted(bits)}")
    return next(iter(bits), None)


def load_bank_arch_metadata(bank_dir: Path) -> tuple[TargetArchSpec | None, DFlashArchSpec | None, int | None]:
    """Return the `(target_arch, dflash_arch, linear_bits)` recorded in `bank_dir/bank_metadata.json`, if any."""
    meta_json = bank_dir / "bank_metadata.json"
    if not meta_json.is_file():
        return None, None, None
    data = json.loads(meta_json.read_text(encoding="utf-8"))
    target = TargetArchSpec.from_dict(data["target_arch"]) if data.get("target_arch") else None
    dflash = DFlashArchSpec.from_dict(data["dflash_arch"]) if data.get("dflash_arch") else None
    bits = data.get("linear_bits")
    return target, dflash, int(bits) if bits is not None else None


def sync_bank_metadata_from_models(pkg_dir: Path, read_only_dir: Path | None = None) -> None:
    """Re-synchronize `bank_metadata.json` with the current ONNX headers in `pkg_dir` after precision conversion or consolidation.

    When `pkg_dir` stages only the files being rewritten, `read_only_dir` is the package that holds the rest.
    """
    tensor_locations, embedded_weights = _extract_bank_metadata_from_onnx(pkg_dir, read_only_dir)
    meta_json = pkg_dir / "bank_metadata.json"
    if meta_json.is_file():
        prev_locs = json.loads(meta_json.read_text()).get("tensor_locations", {})
        for k, v in prev_locs.items():
            loc = str(v.get("location", ""))
            if k not in tensor_locations and (
                (pkg_dir / loc).is_file() or (read_only_dir is not None and (read_only_dir / loc).is_file())
            ):
                tensor_locations[k] = v
    save_bank_metadata_to_dir(pkg_dir, tensor_locations, embedded_weights)


def recover_profile_arch(pkg_dir: Path, model: onnx.ModelProto) -> tuple[TargetArchSpec, DFlashArchSpec]:
    """Recover the target geometry and drafter settings needed to size runtime profiles, without checkpoint access."""
    arch, dflash_arch, _ = load_bank_arch_metadata(pkg_dir)
    cfg_path = pkg_dir / "genai_config.json"
    model_cfg = json.loads(cfg_path.read_text(encoding="utf-8")).get("model", {}) if cfg_path.is_file() else {}
    if arch is None:
        dec = model_cfg.get("decoder", {})
        fields = {
            key: int(dec[key])
            for key in ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads")
            if key in dec
        }
        if "head_size" in dec:
            fields["head_dim"] = int(dec["head_size"])
        inits = {t.name: t for t in model.graph.initializer}
        for node in model.graph.node:
            if node.op_type == "QMoE" and len(node.input) > 6:
                s1, s2 = inits.get(node.input[3]), inits.get(node.input[6])
                if s1 is not None and s2 is not None and len(s1.dims) == len(s2.dims) == 3:
                    fields.update(
                        num_experts=int(s1.dims[0]),
                        hidden_size=int(s2.dims[1]),
                        moe_intermediate_size=int(s1.dims[1]) // 2,
                    )
                    break
        arch = dataclasses.replace(DEFAULT_TARGET_ARCH, **fields)
    if dflash_arch is None:
        dec = model_cfg.get("dflash2", {})
        fields = {
            key: int(dec[key])
            for key in ("num_hidden_layers", "num_key_value_heads", "block_size", "sliding_window")
            if key in dec
        }
        if "head_size" in dec:
            fields["head_dim"] = int(dec["head_size"])
        dflash_arch = dataclasses.replace(DEFAULT_DFLASH_ARCH, **fields)
    return arch, dflash_arch


def compute_dflash2_reserved_blocks(
    arch: TargetArchSpec | None = None,
    dflash_arch: DFlashArchSpec | None = None,
    *,
    block_size: int = 256,
    max_batch: int = 1,
    dflash2_max_snapshots: int = 1,
) -> int:
    """Mirror C++ ResolveQwen38DflashReservedBlocks for exact architecture-specific target capacities."""
    t_arch = arch or DEFAULT_TARGET_ARCH
    d_arch = dflash_arch or DEFAULT_DFLASH_ARCH
    drafter_page_size = 128
    positions = int(d_arch.sliding_window) + 2 * int(d_arch.block_size)
    ring_blocks = (positions + drafter_page_size - 1) // drafter_page_size + 1
    drafter_bytes_per_block = (
        int(d_arch.num_hidden_layers)
        * 2
        * drafter_page_size
        * int(d_arch.num_key_value_heads)
        * int(d_arch.head_dim)
        * 2
    )
    active_pools = max(1, int(max_batch))
    pools = active_pools + min(max(0, int(dflash2_max_snapshots)), active_pools)
    embed_bytes = active_pools * int(d_arch.block_size) * int(t_arch.hidden_size) * 2 * 3
    aux_bytes = pools * ring_blocks * drafter_bytes_per_block + embed_bytes
    qsa_layers = max(1, int(t_arch.num_hidden_layers) // 4)
    target_bytes_per_token = qsa_layers * (2 * int(t_arch.num_key_value_heads) * int(t_arch.head_dim) * 2 + 128 * 4)
    target_block_bytes = int(block_size) * target_bytes_per_token
    return (aux_bytes + target_block_bytes - 1) // target_block_bytes


def build_reused_position_tables(
    out_dir: Path,
    tensor_locations: dict[str, dict],
    rope: RopeConfig,
    target_rows: int,
    draft_rows: int,
    dflash_rope_theta: float = 10000.0,
) -> None:
    """Construct new positional assets without rewriting or requantizing reused weight banks."""
    writer = BinaryBlobWriter(out_dir / "position_tables.data")
    try:
        cos, sin = target_rope(torch.arange(target_rows, dtype=torch.float32), rope)
        for index, name in enumerate(TARGET_NAMES):
            value = (cos, sin)[index % 2].to(torch.bfloat16)
            if index >= 2:
                value = torch.cat((value, value), dim=-1)
            tensor_locations[name] = writer.write_aligned(
                value.view(torch.uint16).numpy().tobytes(), TensorProto.BFLOAT16, list(value.shape)
            )
        cos, sin = dflash_rope(np.arange(draft_rows, dtype=np.float64), theta=dflash_rope_theta)
        for name, table in zip(DRAFT_NAMES, (cos, sin), strict=True):
            value = table.to(torch.bfloat16)
            tensor_locations[name] = writer.write_aligned(
                value.view(torch.uint16).numpy().tobytes(), TensorProto.BFLOAT16, list(value.shape)
            )
    finally:
        writer.close()
