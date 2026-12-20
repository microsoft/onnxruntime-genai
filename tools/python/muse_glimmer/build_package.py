# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Build an ONNX Runtime GenAI package for Muse Glimmer 1.5 30B (text path).

The decoder runs on the generic GenAI Engine (model type ``decoder``, continuous batching, paged KV cache) with the
ORT CUDA (plugin) EP:

* ``embedding.onnx`` (CPU): Gather over a pre-normalized BF16 table. The checkpoint's embedding is followed by a
  weightless RMSNorm that depends only on the token, so the normalized rows are precomputed exactly as the reference
  computes them (FP32 norm, rounded to BF16).
* ``model.onnx`` takes ``inputs_embeds`` and, for each of the 52 layers:
  centered RMSNorm (weight 1 + w) -> Q/K/V and gate projections -> PagedAttention (fused weightless Q/K RMSNorm,
  q scaled by qk_scale_factor through the softmax scale, RoPE on the 39 sliding-window layers, NoPE on the 13 global
  layers, window 2048 served from a ring of blocks via ``block_table_windowed``) -> attn * sigmoid(gate) -> o_proj ->
  post-attention norm -> residual add -> pre-FFN norm -> SwiGLU MLP -> post-FFN norm -> residual add.
  The LM head unembeds the final norm output in FP16, then applies output_multiplier and the tanh soft cap in FP32.

All linear projections are MatMulNBits (symmetric, block 32) with INT4 or INT8 weights stored in the CUDA SM80
fpA_intB layout (weight_prepacked=1). The KV cache is BF16 or INT8 with calibrated per-channel scales; the global
layers can instead keep a packed per-channel INT4 cache (kv_cache_global). With fused_swiglu, the INT4 gate/up
projection applies the SwiGLU itself (MatMulNBits activation="swiglu").
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper
from safetensors import safe_open
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "src" / "python" / "py" / "models"))

from quant_utils import prepack_sm80, quantize_blockwise, sm80_prepack_supported, swiglu_block4_order  # noqa: E402

MODEL = Path("/data/models/Muse-Glimmer-1.5-30B")
# GenAI's "int4" shorthand means per-(token, head) scales; the static calibrated scales are per channel.
INT4_PER_CHANNEL = {"dtype": "int4", "granularity": "per_channel"}
HIDDEN = 6656
INTER = 19968
HEADS = 32
KV_HEADS = 2
HEAD = 128
LAYERS = 52
VOCAB = 202048
WINDOW = 2048
ROPE_THETA = 500000.0
QK_SCALE = 3.87
RMS_EPS = 1e-5
POST_EPS = 1e-8
OUT_MULT = 0.19611613513818404
SOFTCAP = 20.0
BOS, EOS, PAD = 200000, [200001, 200008], 200018
GLOBAL_LAYERS = [i for i in range(LAYERS) if (LAYERS - 1 - i) % 4 == 0]
LOCAL_LAYERS = [i for i in range(LAYERS) if i not in GLOBAL_LAYERS]
ALIGN = 4096

BF16 = TensorProto.BFLOAT16
F16 = TensorProto.FLOAT16
F32 = TensorProto.FLOAT
I64 = TensorProto.INT64
I32 = TensorProto.INT32
MS = "com.microsoft"

GROUPS = ("attn_qkv", "attn_gate", "attn_o", "mlp_up", "mlp_down")


@dataclass
class Recipe:
    """Weight precisions (bits 4 / 8 / 16) per projection group, with per-layer overrides."""

    attn_qkv: int = 4
    attn_gate: int = 4
    attn_o: int = 4
    mlp_up: int = 4
    mlp_down: int = 4
    lm_head: int = 8
    # "<layer>.<group>" -> bits, e.g. {"0.mlp_down": 8}
    overrides: dict = field(default_factory=dict)
    block_size: int = 32
    prepack: bool = True
    # LM head activation / scale type ("fp16" keeps 8x finer logit steps than BF16) and the logits output type.
    lm_head_dtype: str = "fp16"
    logits_dtype: str = "fp32"
    # With lm_head 4: safetensors of GPTQ head codes ("qweight" [N, K / 2], "scales" [N, K / 32] in the head's
    # activation type) from lm_head_gptq.py; empty quantizes the INT4 head with RTN.
    lm_head_codes: str = ""
    # Directory of gptq.py output: INT4 groups take their codes and BF16 scales from layer_<i>.safetensors.
    int4_weights: str = ""
    kv_cache: str = "bf16"  # "bf16" or "int8" (symmetric per-channel, calibrated kv_scales JSON)
    kv_scales: str = ""
    # "int4": the 13 NoPE global layers keep a packed per-channel INT4 cache (uint8 [.., HEAD / 2], scales from
    # kv_scales_global: kv_calibrate.py --qmax 7 --layers global). Halves their KV (0.87 GiB at 256K) at about +0.008
    # KLD; "" keeps kv_cache for every layer.
    kv_cache_global: str = ""
    kv_scales_global: str = ""
    context_length: int = 262144
    # Fused graph: SandwichNorm for every norm (FP32 1 + w scales; post-norm + residual add + pre-norm in one kernel)
    # and the attention gate as PagedAttention's output_gate. False uses stock (Skip)SimplifiedLayerNormalization
    # (BF16-rounded scales) and separate Sigmoid / Mul nodes.
    fused: bool = True
    # With fused: one MatMulNBits produces Q, K, V and the attention gate ([qkv | gate] rows), which PagedAttention
    # reads as a packed query with the gate after V (output_gate_packed). Needs equal attn_qkv / attn_gate bits.
    packed_gate: bool = True
    # Layers whose output residual stream is emitted as `aux_hidden_states` [num_tokens, len * hidden] (BF16, in this
    # order) for a DFlash 2 drafter: [1, 13, 25, 37, 49] for meta-models/Muse-Glimmer-1.5-30B-assistant.
    aux_layers: list = field(default_factory=list)
    # INT4 gate/up projections apply the SwiGLU in MatMulNBits (activation="swiglu", gate and up rows interleaved in
    # blocks of 4) instead of a separate SwiGLU node; the DFlash 2 drafter follows the target. Needs ORT with the
    # CUDA MatMulNBits activation attribute.
    fused_swiglu: bool = False
    # Draft-tree verification (needs a GenAI runtime with UBTree tree verification): every PagedAttention takes a
    # `tree_parent_ids` input (INT32 [num_tokens], input 23), and with --dflash2 the drafter's lattice is searched for a
    # 15-node tree each round, verified in the same 16 rows as the chain. Edge scores are flattened by 1.5 before the
    # search, and a round verifies only the best 7 nodes unless the full tree is expected to earn its cost (16 rows cost
    # 1.22x 8 rows on H200). SPEED-Bench c1 (greedy, H200): 314 tok/s geomean instead of 297 for the chain.
    tree: bool = False

    def bits(self, layer: int, group: str) -> int:
        return int(self.overrides.get(f"{layer}.{group}", getattr(self, group)))

    def int4_kv(self, layer: int) -> bool:
        return self.kv_cache_global == "int4" and layer not in LOCAL_LAYERS


def logits_type(r: Recipe) -> int:
    return {"fp32": F32, "fp16": F16}[r.logits_dtype]


# ---------------------------------------------------------------------------------------------
# Checkpoint and external data
# ---------------------------------------------------------------------------------------------


class Checkpoint:
    def __init__(self, model_dir: Path):
        self.dir = model_dir
        self.index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
        self._open = {}
        self._safe_open = safe_open

    def get(self, name: str) -> torch.Tensor:
        f = self.index[name]
        if f not in self._open:
            self._open[f] = self._safe_open(str(self.dir / f), framework="pt")
        return self._open[f].get_tensor(name)

    def layer(self, i: int, suffix: str) -> torch.Tensor:
        return self.get(f"model.language_model.layers.{i}.{suffix}")


class QatCheckpoint(Checkpoint):
    """The official quantization-aware-trained checkpoint (meta-models/Muse-Glimmer-1.5-30B-INT4, `fractional_q4`):
    `<module>.weight` of every packed module dequantizes exactly to the trained BF16 weight,
    ((q + offset) * scale) per group of 256 (packed_quant_config.json); other tensors are read as stored."""

    GROUP = 256

    def get(self, name: str) -> torch.Tensor:
        base = name[: -len(".weight")] if name.endswith(".weight") else None
        if base is None or f"{base}.weight_packed" not in self.index:
            return super().get(name)
        packed = super().get(f"{base}.weight_packed")
        scale = super().get(f"{base}.weight_scale").float()
        offset = super().get(f"{base}.weight_offset").float()
        n = packed.shape[0]
        q = torch.stack([packed & 0x0F, packed >> 4], dim=-1).reshape(n, -1).float()
        q = q.view(n, -1, self.GROUP) + offset[..., None]
        return (q * scale[..., None]).view(n, -1).to(torch.bfloat16)


def open_checkpoint(model_dir: Path) -> Checkpoint:
    config = json.loads((model_dir / "config.json").read_text())
    method = (config.get("quantization_config") or {}).get("quant_method")
    if method == "fractional_q4":
        return QatCheckpoint(model_dir)
    if method is not None:
        raise ValueError(f"{model_dir}: unsupported quantization_config.quant_method {method!r}")
    return Checkpoint(model_dir)


def onnx_dtype(t: torch.Tensor) -> int:
    return {
        torch.bfloat16: BF16,
        torch.float32: F32,
        torch.float16: F16,
        torch.uint8: TensorProto.UINT8,
        torch.int8: TensorProto.INT8,
        torch.int32: I32,
        torch.int64: I64,
    }[t.dtype]


def tensor_bytes(t: torch.Tensor) -> bytes:
    t = t.detach().contiguous().cpu()
    if t.dtype == torch.bfloat16:
        t = t.view(torch.int16)
    return t.numpy().tobytes()


def write_new_text(path: Path, text: str):
    """Writes a package file to a fresh inode: package directories may hard-link each other's files."""
    path.unlink(missing_ok=True)
    path.write_text(text)


def copy_new(src: Path, dst: Path):
    dst.unlink(missing_ok=True)
    shutil.copy(src, dst)


class DataWriter:
    def __init__(self, path: Path):
        self.path = path
        path.unlink(missing_ok=True)  # a fresh inode: other packages may hard-link the file being replaced
        self.file = open(path, "wb")  # noqa: SIM115 (held across add() calls, closed by close())
        self.offset = 0

    def add(self, name: str, raw: bytes, dtype: int, dims) -> TensorProto:
        pad = (-self.offset) % ALIGN
        if pad:
            self.file.write(b"\0" * pad)
            self.offset += pad
        self.file.write(raw)
        tensor = TensorProto()
        tensor.name = name
        tensor.data_type = dtype
        tensor.dims.extend(int(d) for d in dims)
        tensor.data_location = TensorProto.EXTERNAL
        for key, value in (("location", self.path.name), ("offset", str(self.offset)), ("length", str(len(raw)))):
            entry = tensor.external_data.add()
            entry.key, entry.value = key, value
        self.offset += len(raw)
        return tensor

    def close(self):
        self.file.close()


class Graph:
    def __init__(self, writer: DataWriter):
        self.writer = writer
        self.nodes, self.initializers, self.inputs, self.outputs = [], [], [], []
        self._ids = {}
        self._consts = {}

    def name(self, prefix: str) -> str:
        n = self._ids.get(prefix, 0)
        self._ids[prefix] = n + 1
        return prefix if n == 0 else f"{prefix}_{n}"

    def op(self, op_type, inputs, name, n_out=1, domain=None, outputs=None, **attrs):
        name = self.name(name)
        outs = outputs if outputs is not None else [f"{name}/output_{i}" for i in range(n_out)]
        self.nodes.append(helper.make_node(op_type, list(inputs), list(outs), name=name, domain=domain, **attrs))
        return outs[0] if (outputs is None and n_out == 1) else outs

    def init(self, name: str, t: torch.Tensor, dtype: int | None = None, dims=None) -> str:
        dtype = onnx_dtype(t) if dtype is None else dtype
        dims = list(t.shape) if dims is None else list(dims)
        raw = tensor_bytes(t)
        if len(raw) <= 256:
            tensor = helper.make_tensor(name, dtype, dims, raw, raw=True)
        else:
            tensor = self.writer.add(name, raw, dtype, dims)
        self.initializers.append(tensor)
        return name

    def const(self, values, dtype=I64) -> str:
        arr = np.asarray(values)
        key = (tuple(arr.reshape(-1).tolist()), arr.shape, dtype)
        if key not in self._consts:
            torch_dtype = {
                I64: torch.int64,
                I32: torch.int32,
                F32: torch.float32,
                BF16: torch.bfloat16,
                F16: torch.float16,
            }[dtype]
            name = f"/const/{len(self._consts)}"
            self.init(name, torch.tensor(arr.tolist(), dtype=torch_dtype).reshape(arr.shape), dtype)
            self._consts[key] = name
        return self._consts[key]

    def input(self, name, dtype, shape):
        self.inputs.append(helper.make_tensor_value_info(name, dtype, shape))
        return name

    def output(self, name, dtype, shape):
        self.outputs.append(helper.make_tensor_value_info(name, dtype, shape))
        return name


def save_model(g: Graph, path: Path, graph_name: str):
    graph = helper.make_graph(g.nodes, graph_name, g.inputs, g.outputs, g.initializers)
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid(MS, 1)],
        producer_name="onnxruntime-genai muse_glimmer builder",
    )
    model.ir_version = 10
    path.unlink(missing_ok=True)  # a fresh inode, like DataWriter
    onnx.save(model, str(path))
    return model


# ---------------------------------------------------------------------------------------------
# Model graph
# ---------------------------------------------------------------------------------------------


class GlimmerBuilder:
    def __init__(self, model_dir: Path, out_dir: Path, recipe: Recipe, max_layers: int | None = None):
        self.ckpt = open_checkpoint(model_dir)
        self.out_dir = out_dir
        self.recipe = recipe
        self.num_layers = max_layers or LAYERS
        self.stats: dict[str, int] = {}
        self.kv_scales = None
        self.writer = DataWriter(out_dir / "model.onnx.data")
        self.g = Graph(self.writer)

    def count(self, key: str, nbytes: int):
        self.stats[key] = self.stats.get(key, 0) + nbytes

    # ---- weights ------------------------------------------------------------------------------

    def int4_codes(self, layer: int, group: str):
        """(packed [N, K/32, 16], scales [N, K/32]) of a GPTQ INT4 group, or None to quantize with RTN."""
        if not self.recipe.int4_weights:
            return None

        if getattr(self, "_codes_layer", None) != layer:
            self._codes = load_file(str(Path(self.recipe.int4_weights) / f"layer_{layer}.safetensors"))
            self._codes_layer = layer
        if f"{group}.qweight" not in self._codes:
            raise ValueError(f"{self.recipe.int4_weights} has no INT4 codes for layer {layer} {group}")
        packed, scales = self._codes[f"{group}.qweight"], self._codes[f"{group}.scales"]
        return packed.reshape(packed.shape[0], -1, 16), scales

    def linear(
        self,
        x: str,
        weight: torch.Tensor,
        bits: int,
        name: str,
        group: str,
        fp16: bool = False,
        codes=None,
        activation: str = "",
    ) -> str:
        """y = x @ weight^T for a checkpoint weight [N, K]; x is BF16 (FP16 if fp16). codes: precomputed INT4.

        activation="swiglu" fuses the SwiGLU of rows already in swiglu_block4_order (INT4 MatMulNBits only).
        """
        g = self.g
        n, k = weight.shape
        if bits == 16:
            dtype = torch.float16 if fp16 else torch.bfloat16
            wt = g.init(f"{name}.weight_t", weight.t().contiguous().to(dtype))
            self.count(group, n * k * 2)
            return g.op("MatMul", [x, wt], f"{name}/MatMul")
        block = self.recipe.block_size
        scale_dtype = torch.float16 if fp16 else torch.bfloat16
        if codes is not None:
            if bits != 4 or block != 32 or codes[0].shape != (n, k // 32, 16) or codes[1].dtype != scale_dtype:
                raise ValueError(
                    f"{name}: GPTQ codes {tuple(codes[0].shape)} / {codes[1].dtype} scales do not fit {bits}-bit "
                    f"[{n}, {k}] with {scale_dtype} activations"
                )
            packed, scales = codes
        else:
            packed, scales = quantize_blockwise(weight, bits, block, scale_dtype)
        attrs = {}
        if self.recipe.prepack and sm80_prepack_supported(n, k, bits, block):
            packed = prepack_sm80(packed, n, k, bits)
            attrs["weight_prepacked"] = 1
        if activation:
            if bits != 4:
                raise ValueError(f"{name}: activation={activation} needs INT4 weights, got {bits}-bit")
            attrs["activation"] = activation
        qw = g.init(f"{name}.qweight", packed)
        sc = g.init(f"{name}.scales", scales.reshape(-1))
        self.count(group, packed.numel() + scales.numel() * scales.element_size())
        return g.op(
            "MatMulNBits",
            [x, qw, sc],
            f"{name}/MatMulNBits",
            domain=MS,
            K=k,
            N=n,
            bits=bits,
            block_size=block,
            accuracy_level=0,
            **attrs,
        )

    # ---- norms --------------------------------------------------------------------------------

    def norm_scale(self, i: int | None, which: str) -> torch.Tensor:
        """FP32 scale of a norm: 1 + w for the centered decoder-layer norms, w for the final norm."""
        if i is None:
            return self.ckpt.get("model.language_model.norm.weight").float()
        return 1.0 + self.ckpt.layer(i, f"{which}.weight").float()

    def rms(self, x: str, scale: torch.Tensor, eps: float, name: str) -> str:
        g = self.g
        if self.recipe.fused:
            sc = g.init(f"{name}.scale", scale.float())
            return g.op("SandwichNorm", [x, "", sc], f"{name}/SandwichNorm", domain=MS, epsilon=eps)
        sc = g.init(f"{name}.scale", scale.to(torch.bfloat16))
        return g.op("SimplifiedLayerNormalization", [x, sc], f"{name}/norm", axis=-1, epsilon=eps, stash_type=1)

    def post_add_pre(
        self,
        update: str,
        residual: str,
        post: torch.Tensor,
        pre: torch.Tensor,
        name: str,
        pre_eps: float = RMS_EPS,
        keep_residual: bool = True,
    ) -> tuple[str, str]:
        """residual += rms(update) * post (eps 1e-8); returns (rms(residual) * pre, residual)."""
        g = self.g
        if self.recipe.fused:
            ps = g.init(f"{name}.post_scale", post.float())
            sc = g.init(f"{name}.scale", pre.float())
            y = f"{name}/SandwichNorm/output_0"
            res = f"{name}/SandwichNorm/residual" if keep_residual else ""
            g.op(
                "SandwichNorm",
                [residual, update, sc, ps],
                f"{name}/SandwichNorm",
                domain=MS,
                epsilon=pre_eps,
                post_epsilon=POST_EPS,
                outputs=[y, res],
            )
            return y, res
        u = self.rms(update, post, POST_EPS, f"{name}/post")
        sc = g.init(f"{name}.scale", pre.to(torch.bfloat16))
        y, res = f"{name}/skip_norm/output_0", f"{name}/skip_norm/sum"
        g.op(
            "SkipSimplifiedLayerNormalization",
            [u, residual, sc],
            f"{name}/skip_norm",
            domain=MS,
            epsilon=pre_eps,
            outputs=[y, "", "", res],
        )
        return y, res

    # ---- attention ----------------------------------------------------------------------------

    def kv_scale_inputs(self, idx: int, name: str) -> tuple[list[str], dict]:
        int4 = self.recipe.int4_kv(idx)
        if self.recipe.kv_cache == "bf16" and not int4:
            return ["", ""], {}
        if self.kv_scales is None:
            self.kv_scales = {}
            for path in (self.recipe.kv_scales, self.recipe.kv_scales_global):
                if not path:
                    continue
                calib = json.loads(Path(path).read_text())
                scales = calib.get("scales", calib)  # GenAI kv_cache_calibration nests them under "scales"
                qmax = float(calib.get("qmax", 128.0))
                for lid, k, v in zip(calib["layer_ids"], scales["k_scales"], scales["v_scales"], strict=False):
                    self.kv_scales[(int(lid), qmax < 16)] = (k, v)
        k, v = self.kv_scales[(idx, int4)]
        ks = self.g.init(f"{name}.k_scale", torch.tensor(k, dtype=torch.float32).reshape(KV_HEADS, 1, HEAD))
        vs = self.g.init(f"{name}.v_scale", torch.tensor(v, dtype=torch.float32).reshape(KV_HEADS, 1, HEAD))
        attrs = {"k_quant_type": "PER_CHANNEL", "v_quant_type": "PER_CHANNEL"}
        if int4:
            attrs |= {"k_cache_dtype": "int4", "v_cache_dtype": "int4"}
        return [ks, vs], attrs

    def attention(self, i: int, x: str) -> str:
        g, r, c = self.g, self.recipe, self.ckpt
        name = f"/model/layers.{i}/attn"
        local = i in LOCAL_LAYERS
        wqkv = torch.cat(
            [
                c.layer(i, "self_attn.q_proj.weight"),
                c.layer(i, "self_attn.k_proj.weight"),
                c.layer(i, "self_attn.v_proj.weight"),
            ]
        )
        wgate = c.layer(i, "self_attn.gate_proj.weight")
        packed_gate = r.fused and r.packed_gate and r.bits(i, "attn_qkv") == r.bits(i, "attn_gate")
        if packed_gate:
            cq, cg = self.codes_for(i, "attn_qkv"), self.codes_for(i, "attn_gate")
            codes = None if cq is None else (torch.cat([cq[0], cg[0]]), torch.cat([cq[1], cg[1]]))
            qkv = self.linear(
                x, torch.cat([wqkv, wgate]), r.bits(i, "attn_qkv"), f"{name}.qkvg_proj", "attn_qkv", codes=codes
            )
            gate_in, gate_attrs = [], {"output_gate_packed": 1}
        else:
            qkv = self.linear(
                x, wqkv, r.bits(i, "attn_qkv"), f"{name}.qkv_proj", "attn_qkv", codes=self.codes_for(i, "attn_qkv")
            )
            gate = self.linear(
                x, wgate, r.bits(i, "attn_gate"), f"{name}.gate_proj", "attn_gate", codes=self.codes_for(i, "attn_gate")
            )
            gate_in = ["", "", gate] if r.fused else []  # rel_query, rel_pos_table, output_gate
            gate_attrs = {}
        ones = self.ones_norm()
        scales, quant = self.kv_scale_inputs(i, name)
        rope = ["/model/rotary/cos", "/model/rotary/sin"] if local else ["", ""]
        attn_inputs = [
            qkv,
            "",
            "",
            f"past_key_values.{i}.key",
            f"past_key_values.{i}.value",
            "cumulative_sequence_lengths",
            "past_sequence_lengths",
            "block_table_windowed" if local else "block_table",
            *rope,
            "",
            "",
            ones,
            ones,
            *scales,
            "attention_metadata",
            *gate_in,
        ]
        if r.tree:
            # Empty optional inputs up to tree_parent_ids, PagedAttention input 23.
            attn_inputs += [""] * (23 - len(attn_inputs)) + ["tree_parent_ids"]
        attn, _, _ = g.op(
            "PagedAttention",
            attn_inputs,
            f"{name}/PagedAttention",
            domain=MS,
            num_heads=HEADS,
            kv_num_heads=KV_HEADS,
            scale=QK_SCALE / math.sqrt(HEAD),
            local_window_size=WINDOW if local else -1,
            do_rotary=int(local),
            rotary_interleaved=0,
            qk_norm_epsilon=RMS_EPS,
            outputs=[f"{name}/attn_out", f"present.{i}.key", f"present.{i}.value"],
            **quant,
            **gate_attrs,
        )
        if not r.fused:
            attn = g.op("Mul", [attn, g.op("Sigmoid", [gate], f"{name}/gate_sigmoid")], f"{name}/gated")
        return self.linear(
            attn,
            c.layer(i, "self_attn.o_proj.weight"),
            r.bits(i, "attn_o"),
            f"{name}.o_proj",
            "attn_o",
            codes=self.codes_for(i, "attn_o"),
        )

    def ones_norm(self) -> str:
        if not hasattr(self, "_ones"):
            self._ones = self.g.init("/model/qk_norm_ones", torch.ones(HEAD, dtype=torch.bfloat16))
        return self._ones

    def rotary_caches(self):
        r = self.recipe
        inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, HEAD, 2, dtype=torch.float64) / HEAD))
        pos = torch.arange(r.context_length, dtype=torch.float64)
        ang = torch.outer(pos, inv_freq)
        self.g.init("/model/rotary/cos", ang.cos().to(torch.bfloat16))
        self.g.init("/model/rotary/sin", ang.sin().to(torch.bfloat16))
        self.count("rotary", 2 * r.context_length * HEAD // 2 * 2)

    def mlp(self, i: int, x: str) -> str:
        g, r, c = self.g, self.recipe, self.ckpt
        name = f"/model/layers.{i}/mlp"
        wgu = torch.cat([c.layer(i, "mlp.gate_proj.weight"), c.layer(i, "mlp.up_proj.weight")])
        bits, codes = r.bits(i, "mlp_up"), self.codes_for(i, "mlp_up")
        if r.fused_swiglu and bits == 4:
            order = swiglu_block4_order(wgu.shape[0])
            if codes is not None:
                codes = (codes[0][order], codes[1][order])
            act = self.linear(x, wgu[order], bits, f"{name}.gate_up_proj", "mlp_up", codes=codes, activation="swiglu")
        else:
            gu = self.linear(x, wgu, bits, f"{name}.gate_up_proj", "mlp_up", codes=codes)
            act = g.op("SwiGLU", [gu], f"{name}/SwiGLU", domain=MS)
        return self.linear(
            act,
            c.layer(i, "mlp.down_proj.weight"),
            r.bits(i, "mlp_down"),
            f"{name}.down_proj",
            "mlp_down",
            codes=self.codes_for(i, "mlp_down"),
        )

    def codes_for(self, i: int, group: str):
        return self.int4_codes(i, group) if self.recipe.bits(i, group) == 4 else None

    # ---- whole model --------------------------------------------------------------------------

    def build(self):
        g, r = self.g, self.recipe
        t0 = time.time()
        g.input("inputs_embeds", BF16, ["num_tokens", HIDDEN])
        g.input("cumulative_sequence_lengths", I32, ["batch_size + 1"])
        g.input("past_sequence_lengths", I32, ["batch_size"])
        g.input("block_table", I32, ["batch_size", "max_num_blocks"])
        g.input("block_table_windowed", I32, ["batch_size", "max_num_blocks"])
        g.input("attention_metadata", I32, [3])
        g.input("logits_indices", I32, ["num_logits"])
        if r.tree:
            g.input("tree_parent_ids", I32, ["num_tokens"])
        for i in range(self.num_layers):
            blocks = "num_blocks_windowed" if i in LOCAL_LAYERS else "num_blocks"
            kv_type, width = (TensorProto.INT8 if r.kv_cache == "int8" else BF16), HEAD
            if r.int4_kv(i):
                kv_type, width = TensorProto.UINT8, HEAD // 2
            for kind in ("key", "value"):
                g.input(f"past_key_values.{i}.{kind}", kv_type, [blocks, "block_size", KV_HEADS, width])
                g.output(f"present.{i}.{kind}", kv_type, [blocks, "block_size", KV_HEADS, width])
        self.rotary_caches()

        residual = "inputs_embeds"
        x = self.rms(residual, self.norm_scale(0, "input_layernorm"), RMS_EPS, "/model/layers.0/input_norm")
        aux = {}
        for i in range(self.num_layers):
            name = f"/model/layers.{i}"
            a = self.attention(i, x)
            x, residual = self.post_add_pre(
                a,
                residual,
                self.norm_scale(i, "post_attention_layernorm"),
                self.norm_scale(i, "pre_feedforward_layernorm"),
                f"{name}/attn_norm",
            )
            m = self.mlp(i, x)
            last = i == self.num_layers - 1
            nxt = self.norm_scale(None, "") if last else self.norm_scale(i + 1, "input_layernorm")
            x, residual = self.post_add_pre(
                m,
                residual,
                self.norm_scale(i, "post_feedforward_layernorm"),
                nxt,
                "/model/final_norm" if last else f"{name}/mlp_norm",
                keep_residual=not last or i in r.aux_layers,
            )
            if i in r.aux_layers:
                aux[i] = residual  # the layer's output residual stream (HF hidden_states[i + 1])
            print(
                f"\rlayer {i:2d} {time.time() - t0:7.1f}s  data {self.writer.offset / 2**30:6.2f} GiB",
                end="",
                flush=True,
            )
        print()
        # LM head over the selected rows only.
        rows = g.op("Gather", [x, "logits_indices"], "/model/logits_rows", axis=0)
        fp16 = r.lm_head_dtype == "fp16"
        if fp16:
            rows = g.op("Cast", [rows], "/model/logits_rows_f16", to=F16)
        codes = None
        if r.lm_head == 4 and r.lm_head_codes:
            # GPTQ head (lm_head_gptq.py): [N, K / 2] codes and FP16 scales, the head's activation type.
            head = load_file(r.lm_head_codes)
            codes = (head["qweight"].reshape(head["qweight"].shape[0], -1, 16), head["scales"])
        raw = self.linear(
            rows, self.ckpt.get("lm_head.weight"), r.lm_head, "lm_head", "lm_head", fp16=fp16, codes=codes
        )
        ldt = logits_type(r)
        if ldt != (F16 if fp16 else BF16):
            raw = g.op("Cast", [raw], "/model/logits_f32" if ldt == F32 else "/model/logits_cast", to=ldt)
        y = g.op("Mul", [raw, g.const(OUT_MULT / SOFTCAP, ldt)], "/model/softcap_scale")
        y = g.op("Tanh", [y], "/model/softcap_tanh")
        g.op("Mul", [y, g.const(SOFTCAP, ldt)], "/model/softcap", outputs=["logits"])
        g.output("logits", ldt, ["num_logits", VOCAB])
        if r.aux_layers:
            if sorted(aux) != sorted(r.aux_layers):
                raise ValueError(f"aux_layers {r.aux_layers} must be decoder layers below {self.num_layers}")
            g.op("Concat", [aux[i] for i in r.aux_layers], "/model/aux_concat", axis=-1, outputs=["aux_hidden_states"])
            g.output("aux_hidden_states", BF16, ["num_tokens", len(r.aux_layers) * HIDDEN])
        save_model(g, self.out_dir / "model.onnx", "muse_glimmer")
        self.writer.close()

    def build_embedding(self):
        """embedding.onnx: CPU Gather over the pre-normalized BF16 table."""
        w = DataWriter(self.out_dir / "embedding.onnx.data")
        g = Graph(w)
        e = self.ckpt.get("model.language_model.embed_tokens.weight").float()
        table = torch.empty(VOCAB, HIDDEN, dtype=torch.bfloat16)
        for s in range(0, VOCAB, 16384):
            rows = e[s : s + 16384]
            table[s : s + 16384] = (rows * torch.pow(rows.pow(2).mean(-1, keepdim=True) + RMS_EPS, -0.5)).to(
                torch.bfloat16
            )
        g.input("input_ids", I64, ["num_tokens"])
        g.init("embed_tokens.normalized", table)
        g.op("Gather", ["embed_tokens.normalized", "input_ids"], "/embedding/Gather", axis=0, outputs=["inputs_embeds"])
        g.output("inputs_embeds", BF16, ["num_tokens", HIDDEN])
        save_model(g, self.out_dir / "embedding.onnx", "muse_glimmer_embedding")
        w.close()
        self.count("embedding_cpu", VOCAB * HIDDEN * 2)


# ---------------------------------------------------------------------------------------------
# Package files
# ---------------------------------------------------------------------------------------------


def write_genai_config(out_dir: Path, recipe: Recipe, args, num_layers: int, dflash2: dict | None = None):
    block = args.block_size
    blocks_per_request = math.ceil(recipe.context_length / block) + 2
    local = [i for i in LOCAL_LAYERS if i < num_layers]
    # Only the global layers draw on the paged pool; the local layers keep a window-sized ring.
    global_row_bytes = HEAD // 2 if recipe.kv_cache_global == "int4" else HEAD * (1 if recipe.kv_cache == "int8" else 2)
    target_bytes_per_block = (num_layers - len(local)) * block * KV_HEADS * global_row_bytes * 2

    # With the drafter, a 256K request on a 30 GiB device needs a 4096-row prefill chunk: the target's auxiliary
    # hidden states, the drafter's context ingest and its INT4 dequantization scratch add about 3.5 GiB of prefill
    # transients to an 8192-row chunk, and GenAI moves the 2.5 GiB embedding onto the GPU whenever 3 GiB is free after
    # load (8192 rows then fail at 30 GiB; 4096 rows peak at 25.3 GiB). Large devices get 8192 back through the
    # runtime profile (32K prefill +6%).
    base_chunk = min(args.max_scheduled_tokens, 4096) if dflash2 else args.max_scheduled_tokens

    def num_blocks(max_batch_size: int, full_context_requests: int) -> int:
        # The paged pool holds `full_context_requests` whole contexts (more, shorter requests share it); the drafter's
        # per-slot rings are carved out of it for every slot.
        blocks = full_context_requests * blocks_per_request
        if dflash2:
            from build_dflash2 import reserved_target_blocks  # noqa: PLC0415

            blocks += reserved_target_blocks(dflash2, max_batch_size, block, target_bytes_per_block, HIDDEN)
        return blocks

    session_options = {
        "log_id": "onnxruntime-genai",
        "session.use_device_allocator_for_initializers": "1",
        # The Engine supplies well-formed block tables and sequence lengths, so skip PagedAttention's device-side
        # sanitization (three kernels per layer).
        "session.paged_attention.skip_input_sanitizer": "1",
        "ep.cuda.fpa_intb_gemm": "1",
        # Persist the fpA_intB GEMM tactics next to model.onnx, so profiling is paid once per package and GPU type.
        "ep.cuda.gemm_tactic_cache_to_model": "1",
        "provider_options": [{"cuda": {"enable_cuda_graph": "1"}}],
    }
    config = {
        "model": {
            "type": "decoder",
            "bos_token_id": BOS,
            "eos_token_id": EOS,
            "pad_token_id": PAD,
            "vocab_size": VOCAB,
            "context_length": recipe.context_length,
            "embedding": {
                "filename": "embedding.onnx",
                "session_options": {"intra_op_num_threads": 1},
                "inputs": {"input_ids": "input_ids"},
                "outputs": {"inputs_embeds": "inputs_embeds"},
                "prefault": True,
            },
            "decoder": {
                "filename": "model.onnx",
                "session_options": session_options,
                "hidden_size": HIDDEN,
                "num_attention_heads": HEADS,
                "num_key_value_heads": KV_HEADS,
                "head_size": HEAD,
                "num_hidden_layers": num_layers,
                "sliding_window": {
                    "window_size": WINDOW,
                    "slide_key_value_cache": False,
                    "slide_inputs": False,
                    "layers": local,
                    "cache_slack": 0,
                },
                "inputs": {
                    "inputs_embeds": "inputs_embeds",
                    "block_table": "block_table",
                    "block_table_windowed": "block_table_windowed",
                    "cumulative_sequence_lengths": "cumulative_sequence_lengths",
                    "past_sequence_lengths": "past_sequence_lengths",
                    "attention_metadata": "attention_metadata",
                    "logits_indices": "logits_indices",
                    "past_key_names": "past_key_values.%d.key",
                    "past_value_names": "past_key_values.%d.value",
                    **({"tree_parent_ids": "tree_parent_ids"} if recipe.tree else {}),
                },
                "outputs": {
                    "logits": "logits",
                    "present_key_names": "present.%d.key",
                    "present_value_names": "present.%d.value",
                },
                "state_groups": [{"kind": "paged_kv", "layer_ids": list(range(num_layers))}],
                **(
                    {
                        "kv_cache": {
                            "format": {"overrides": [{"kind": "full", "k": INT4_PER_CHANNEL, "v": INT4_PER_CHANNEL}]}
                        }
                    }
                    if recipe.kv_cache_global == "int4"
                    else {}
                ),
            },
        },
        "search": {
            "do_sample": False,
            "max_length": recipe.context_length,
            "past_present_share_buffer": True,
            "temperature": 1.0,
            "top_k": 1,
            "top_p": 1.0,
            "chunk_size": base_chunk,
        },
        "engine": {
            "dynamic_batching": {
                "block_size": block,
                "max_batch_size": 1,
                "max_scheduled_tokens": base_chunk,
                "num_blocks": num_blocks(1, 1),
            }
        },
    }
    if dflash2:
        from build_dflash2 import dflash2_config  # noqa: PLC0415

        decoder = config["model"]["decoder"]
        decoder["outputs"]["aux_hidden_states"] = "aux_hidden_states"
        # The drafter reuses the target's INT8 LM head; GenAI loads these initializers once for both sessions.
        decoder["shared_initializers"] = dflash2["shared_initializers"]
        draft_options = {
            k: v for k, v in session_options.items() if k != "session.paged_attention.skip_input_sanitizer"
        }
        config["model"]["dflash2"] = dflash2_config(dflash2, draft_options, tree=recipe.tree)
        config["speculative"] = {"max_draft_tokens": dflash2["num_draft_tokens"]}
    if args.max_batch_size > 1:
        overlay = {
            "engine": {
                "dynamic_batching": {
                    "max_batch_size": args.max_batch_size,
                    "num_blocks": num_blocks(
                        args.max_batch_size, min(args.max_batch_size, args.kv_requests or args.max_batch_size)
                    ),
                }
            }
        }
        if base_chunk != args.max_scheduled_tokens:
            overlay["engine"]["dynamic_batching"]["max_scheduled_tokens"] = args.max_scheduled_tokens
            overlay["search"] = {"chunk_size": args.max_scheduled_tokens}
        config["runtime_profiles"] = [
            {
                "id": "datacenter-gpu-120gb",
                "eligibility": {"minimum_total_device_memory_bytes": 120_000_000_000},
                "overlay": overlay,
            }
        ]
    write_new_text(out_dir / "genai_config.json", json.dumps(config, indent=2))


def write_tokenizer(model_dir: Path, out_dir: Path):
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        copy_new(model_dir / f, out_dir / f)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--recipe", type=str, default="", help="JSON overrides of Recipe fields")
    ap.add_argument("--max-layers", type=int, default=None, help="Debug: only the first N layers")
    # 128 = XQA's page size: decode attention then reads the block table directly (no per-layer page expansion).
    ap.add_argument("--block-size", type=int, default=128)
    # Slots of the large-GPU runtime profile, and how many full-context requests its paged KV pool holds (default: one
    # per slot). More slots than full contexts share the pool, which suits short requests, but the engine reserves only
    # a request's current length and cannot pre-empt: once growing requests fill the pool, every one of them waits
    # for a block and the engine stalls. Keep them equal unless the workload's sessions are known to fit.
    ap.add_argument("--max-batch-size", type=int, default=8)
    ap.add_argument("--kv-requests", type=int, default=None)
    # Prefill chunk: 8192 rows amortize the per-chunk INT4 weight dequantization of the dequant + cuBLAS prefill route
    # (32K prefill +5% over 4096; 16384 gains nothing more) and keep the transient activations small.
    ap.add_argument("--max-scheduled-tokens", type=int, default=8192)
    ap.add_argument(
        "--config-only",
        action="store_true",
        help="Only rewrite genai_config.json (recipe from the package's build_recipe.json)",
    )
    ap.add_argument(
        "--embedding-from",
        type=Path,
        default=None,
        help="Hard-link embedding.onnx(.data) from an existing package instead of rebuilding it",
    )
    ap.add_argument(
        "--dflash2",
        type=Path,
        default=None,
        help="DFlash 2 drafter checkpoint (e.g. /data/models/Muse-Glimmer-1.5-30B-assistant): emit the "
        "target's aux_hidden_states and export dflash2.onnx into the package",
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.config_only:
        saved = json.loads((args.out / "build_recipe.json").read_text())
        recipe = Recipe(**saved["recipe"])
        write_genai_config(args.out, recipe, args, saved.get("max_layers") or LAYERS, saved.get("dflash2"))
        return
    recipe = Recipe(**json.loads(args.recipe)) if args.recipe else Recipe()
    if args.dflash2:
        drafter_cfg = json.loads((args.dflash2 / "config.json").read_text())
        recipe.aux_layers = [int(x) for x in drafter_cfg["dflash_config"]["target_layer_ids"]]
    t0 = time.time()
    b = GlimmerBuilder(args.model, args.out, recipe, args.max_layers)
    b.build()
    if args.embedding_from:
        for f in ("embedding.onnx", "embedding.onnx.data"):
            (args.out / f).unlink(missing_ok=True)
            (args.out / f).hardlink_to(args.embedding_from / f)
        b.count("embedding_cpu", VOCAB * HIDDEN * 2)
    else:
        b.build_embedding()
    saved = {"recipe": asdict(recipe), "bytes": b.stats, "max_layers": args.max_layers}
    write_new_text(args.out / "build_recipe.json", json.dumps(saved, indent=2))
    if args.dflash2:
        from build_dflash2 import build_dflash2  # noqa: PLC0415

        saved["dflash2"] = build_dflash2(args.out, args.dflash2, args.model, args.block_size)
        copy_new(HERE / "build_dflash2.py", args.out / "build_dflash2.py.txt")
        write_new_text(args.out / "build_recipe.json", json.dumps(saved, indent=2))
    write_genai_config(args.out, recipe, args, b.num_layers, saved.get("dflash2"))
    write_tokenizer(args.model, args.out)
    copy_new(Path(__file__), args.out / "build_package.py.txt")
    gpu = sum(v for k, v in b.stats.items() if k != "embedding_cpu")
    for k, v in sorted(b.stats.items()):
        print(f"  {k:14s} {v / 2**30:8.3f} GiB")
    print(f"GPU weights {gpu / 2**30:.3f} GiB; built in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
