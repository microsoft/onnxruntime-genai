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
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import NamedTuple

import torch
from onnx import TensorProto, helper
from onnx_graph import (
    BF16,
    F16,
    F32,
    HERE,
    I32,
    I64,
    MODEL,
    MS,
    RMS_EPS,
    DataWriter,
    Graph,
    Nvfp4Checkpoint,
    copy_new,
    open_checkpoint,
    resolve_block_size,
    save_model,
    write_new_text,
)
from quant_utils import (
    fp4_prepack_supported,
    prepack_fp4,
    prepack_sm80,
    quantize_blockwise,
    short_scales,
    sm80_prepack_supported,
    swiglu_block4_order,
)
from safetensors.torch import load_file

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
POST_EPS = 1e-8
OUT_MULT = 0.19611613513818404
SOFTCAP = 20.0
BOS, EOS, PAD = 200000, [200001, 200008], 200018
GLOBAL_LAYERS = [i for i in range(LAYERS) if (LAYERS - 1 - i) % 4 == 0]
LOCAL_LAYERS = [i for i in range(LAYERS) if i not in GLOBAL_LAYERS]
GROUP_MODULES = {
    "attn_qkv": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "attn_gate": ("self_attn.gate_proj",),
    "attn_o": ("self_attn.o_proj",),
    "mlp_up": ("mlp.gate_proj", "mlp.up_proj"),
    "mlp_down": ("mlp.down_proj",),
}
GROUPS = tuple(GROUP_MODULES)


class Int4Weight(NamedTuple):
    """Rows of an INT4 weight: codes [N, K / 32, 16], two per byte, and scales [N, K / 32]."""

    codes: torch.Tensor
    scales: torch.Tensor


class Fp4Weight(NamedTuple):
    """Rows of an NVFP4 weight: E2M1 codes [N, K / 2], two per byte, E4M3 scales [N, K / 16] and one global scale."""

    codes: torch.Tensor
    scales: torch.Tensor
    global_scale: float


def take_rows(weight: Int4Weight | Fp4Weight | None, order) -> Int4Weight | Fp4Weight | None:
    return weight and weight._replace(codes=weight.codes[order], scales=weight.scales[order])


def cat_rows(parts: list) -> Int4Weight | Fp4Weight | None:
    """The rows of a fused projection; NVFP4 parts must have been quantized with the same global scale."""
    if any(p is None for p in parts):
        return None
    if isinstance(parts[0], Fp4Weight) and len({p.global_scale for p in parts}) != 1:
        raise ValueError("the parts of a fused NVFP4 projection have different global scales")
    return parts[0]._replace(codes=torch.cat([p.codes for p in parts]), scales=torch.cat([p.scales for p in parts]))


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
    # Directory with layer_<i>.safetensors and lm_head.safetensors of NVFP4 weights under the tensor names of an NVFP4
    # checkpoint (<module>.weight, .weight_scale, .weight_scale_2). The 4-bit groups and a 4-bit LM head then are
    # MatMulBlockQuantizedFp4Weight nodes, which need ORT with that operator's activation attribute.
    nvfp4_weights: str = ""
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
    # A UBTree drafter uses the fused ShiftMixTransition and DraftCandidateScores operators instead of separate convolutions,
    # norms and selector nodes. Needs ORT with both.
    fused_drafter: bool = True
    # Draft-tree verification (needs a GenAI runtime with UBTree tree verification): every PagedAttention takes a
    # `tree_parent_ids` input (INT32 [num_tokens], input 23), and with --dflash2 the drafter's lattice is searched for a
    # 15-node tree each round, verified in the same 16 rows as the chain. Edge scores are flattened by 1.5 before the
    # search, and a round verifies only the best 7 nodes unless the full tree is expected to earn its cost (16 rows cost
    # 1.22x 8 rows on H200). SPEED-Bench c1 (greedy, H200): 317 tok/s geomean instead of 303 for the chain. A UBTree
    # drafter (--dflash2 with a bigram_selector checkpoint) always sets it and brings its trained tree settings.
    tree: bool = False
    # Prompt products of the target's INT4 MatMulNBits nodes (from 512 rows) run as FP8 E4M3 GEMMs on SM 9.0
    # (ep.cuda.matmul_nbits_fp8_prefill; other devices ignore it). Only the large-GPU runtime profile turns it on; the
    # base config keeps the INT4 kernels. The drafter's prefill gains nothing from it. Decoding keeps the exact INT4
    # GEMVs. H200: 32K prefill 9.8K -> 13.8K tok/s, SPEED-Bench c1 +9.7% (TTFT -24% to -33% per cell); KLD of rows
    # decoded after an FP8-prefilled prompt +0.0001, MMLU-Pro 200 170 -> 169. Needs ORT with the option.
    fp8_prefill: bool = False
    # With an NVFP4 checkpoint, whose codes and scales are used as stored (the bits above do not apply): JSON of
    # nvfp4_calibrate.py with the input scales of the attention projections. With them, prompts run the attention
    # projections with NVFP4 activations as well (`attention_input_terms` terms per value); the release calibrated the
    # MLP only. Empty keeps BF16 activations there.
    attention_input_scales: str = ""
    attention_input_terms: int = 2
    # Terms of the activations of decode products with NVFP4 weights: each has 3.5 bits, and the error per value is 0.87%
    # with two (about that of an INT8 activation) and 0.1% with three. Two save 0.5 ms of a 16-row step on RTX 5090 at the
    # same KLD (0.0495 instead of 0.0492).
    decode_terms: int = 2
    # Prompts multiply with quantized activations on the FP4 (NVFP4 weights) or INT8 (INT4 weights) tensor cores of SM 12.x:
    # in the base config of an NVFP4 package, whose release calibrated the activations, and in the `consumer-gpu-32gb`
    # profile of an INT4 package. The same configs turn on the INT8 attention of prompts, which needs an INT8 KV cache.
    quantized_prompts: bool = False

    def __post_init__(self):
        if self.kv_cache not in ("bf16", "int8"):
            raise ValueError(f"kv_cache must be 'bf16' or 'int8', got {self.kv_cache!r}")
        if self.kv_cache_global not in ("", "int4"):
            raise ValueError(f"kv_cache_global must be '' or 'int4', got {self.kv_cache_global!r}")
        if self.kv_cache == "int8" and not self.kv_scales:
            raise ValueError("kv_cache 'int8' needs kv_scales (kv_calibrate.py output)")
        if self.nvfp4_weights and (self.int4_weights or self.lm_head_codes):
            raise ValueError("nvfp4_weights excludes int4_weights and lm_head_codes")
        if self.kv_cache_global == "int4" and not self.kv_scales_global:
            raise ValueError("kv_cache_global 'int4' needs kv_scales_global (kv_calibrate.py --qmax 7 --layers global)")

    def bits(self, layer: int, group: str) -> int:
        return int(self.overrides.get(f"{layer}.{group}", getattr(self, group)))

    def int4_kv(self, layer: int) -> bool:
        return self.kv_cache_global == "int4" and layer not in LOCAL_LAYERS


def logits_type(r: Recipe) -> int:
    return {"fp32": F32, "fp16": F16}[r.logits_dtype]


@dataclass
class EngineSettings:
    """The Engine settings of genai_config.json that are not part of the recipe.

    Both builders record them in build_recipe.json ("engine"). A command that starts from an existing package
    (--config-only, build_ubtree_package.py) keeps that package's values, except for the options it is given."""

    # Slots of the large-GPU runtime profile.
    max_batch_size: int = 8
    # How many full-context requests that profile's paged KV pool holds (None: one per slot). More slots than full
    # contexts share the pool, which suits short requests, but the engine reserves only a request's current length and
    # cannot pre-empt: once growing requests fill the pool, every one of them waits for a block and the engine stalls.
    # Keep them equal unless the workload's sessions are known to fit.
    kv_requests: int | None = None
    # Prefill chunk: 8192 rows amortize the per-chunk INT4 weight dequantization of the dequant + cuBLAS prefill route
    # (32K prefill +5% over 4096; 16384 gains nothing more) and keep the transient activations small.
    max_scheduled_tokens: int = 8192
    # Rows a step verifies over all of its requests (model.dflash2.max_verify_rows; 0: no limit). 16 keep the target's
    # projections on the INT4 tensor-core GEMV. A tree budget needs one row more than it has nodes.
    max_verify_rows: int = 16

    def __post_init__(self):
        for name in ("max_batch_size", "kv_requests", "max_scheduled_tokens"):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ValueError(f"{name} must be at least 1, got {value}")
        if self.max_verify_rows < 0:
            raise ValueError(f"max_verify_rows must be at least 0 (no limit), got {self.max_verify_rows}")


def add_engine_arguments(ap: argparse.ArgumentParser) -> None:
    """The options of EngineSettings, None unless given."""
    d = EngineSettings()
    kept = "or the value of the package that is updated"
    ap.add_argument(
        "--max-batch-size",
        type=int,
        help=f"slots of the large-GPU runtime profile (default {d.max_batch_size}, {kept})",
    )
    ap.add_argument(
        "--kv-requests",
        type=int,
        help=f"full-context requests the KV pool of that profile holds (default: one per slot, {kept})",
    )
    ap.add_argument(
        "--max-scheduled-tokens", type=int, help=f"prefill chunk in tokens (default {d.max_scheduled_tokens}, {kept})"
    )
    ap.add_argument(
        "--max-verify-rows",
        type=int,
        help="with a drafter: rows a step verifies over all of its requests, which limits each one to "
        f"rows / requests - 1 drafts; 0: no limit (default {d.max_verify_rows}, {kept})",
    )


def resolve_engine_settings(args, recorded: dict | None = None) -> EngineSettings:
    """The options given in `args` over the `recorded` settings of a package over the defaults."""
    given = {f.name: getattr(args, f.name) for f in fields(EngineSettings)}
    return EngineSettings(**{**(recorded or {}), **{name: value for name, value in given.items() if value is not None}})


# ---------------------------------------------------------------------------------------------
# Model graph
# ---------------------------------------------------------------------------------------------


class GlimmerBuilder:
    def __init__(self, model_dir: Path, out_dir: Path, recipe: Recipe, max_layers: int | None = None):
        self.ckpt = open_checkpoint(model_dir)
        self.nvfp4 = isinstance(self.ckpt, Nvfp4Checkpoint)
        self.attention_scales = (
            json.loads(Path(recipe.attention_input_scales).read_text()) if recipe.attention_input_scales else {}
        )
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
        return Int4Weight(packed.reshape(packed.shape[0], -1, 16), scales)

    def fp4_weight(self, file: str, modules: list[str]) -> Fp4Weight:
        """The rows of `modules` of an NVFP4 weight file, one after the other."""
        if getattr(self, "_fp4_file", None) != file:
            self._fp4 = load_file(str(Path(self.recipe.nvfp4_weights) / file))
            self._fp4_file = file
        t = self._fp4
        return cat_rows(
            [
                Fp4Weight(t[f"{m}.weight"], t[f"{m}.weight_scale"].view(torch.uint8), float(t[f"{m}.weight_scale_2"]))
                for m in modules
            ]
        )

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
        """y = x @ weight^T for a checkpoint weight [N, K]; x is BF16 (FP16 if fp16). codes: precomputed 4-bit weights.

        activation="swiglu" fuses the SwiGLU of rows already in swiglu_block4_order (4-bit weights only).
        """
        g = self.g
        n, k = weight.shape
        if isinstance(codes, Fp4Weight):
            if codes.codes.shape != (n, k // 2) or codes.scales.shape != (n, k // 16):
                raise ValueError(f"{name}: NVFP4 weight {tuple(codes.codes.shape)} does not fit [{n}, {k}]")
            self.count(group, codes.codes.numel() + codes.scales.numel())
            # The decode kernel reads the prepacked order about 20% faster on SM 9.0; it has none for FP16 activations, and it
            # needs scales without a sign.
            prepack = self.recipe.prepack and not fp16 and fp4_prepack_supported(n, k) and not (codes.scales >> 7).any()
            return g.op(
                "MatMulBlockQuantizedFp4Weight",
                [
                    x,
                    g.init(f"{name}.fp4", prepack_fp4(codes.codes) if prepack else codes.codes),
                    g.init(f"{name}.block_scales", codes.scales),
                    g.init(f"{name}.global_scale", torch.tensor(codes.global_scale, dtype=torch.float32)),
                ],
                f"{name}/MatMulFp4",
                domain=MS,
                block_size=16,
                **({"activation": activation} if activation else {}),
                **({"weight_prepacked": 1} if prepack else {}),
            )
        if bits == 16:
            dtype = torch.float16 if fp16 else torch.bfloat16
            wt = g.init(f"{name}.weight_t", weight.t().contiguous().to(dtype))
            self.count(group, n * k * 2)
            return g.op("MatMul", [x, wt], f"{name}/MatMul")
        block = self.recipe.block_size
        scale_dtype = torch.float16 if fp16 else torch.bfloat16
        if codes is not None:
            if bits != 4 or block != 32 or codes.codes.shape != (n, k // 32, 16) or codes.scales.dtype != scale_dtype:
                raise ValueError(
                    f"{name}: GPTQ codes {tuple(codes.codes.shape)} / {codes.scales.dtype} scales do not fit "
                    f"{bits}-bit [{n}, {k}] with {scale_dtype} activations"
                )
            packed, scales = codes.codes, short_scales(codes.scales)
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

    def nvfp4_weights(
        self, modules: list[str], name: str, group: str, input_scale: torch.Tensor | None, swiglu: bool = False
    ) -> list[str]:
        """The weight inputs of a product with the stacked NVFP4 weights of `modules`, bit for bit those of the checkpoint:
        codes, scales, tensor scale and, if given, input scale. swiglu: the modules are the gate and the up projection,
        whose rows are interleaved (swiglu_block4_order)."""
        g = self.g
        codes, scales, tensor_scale = self.ckpt.nvfp4(modules)
        if swiglu:
            order = swiglu_block4_order(codes.shape[0])
            codes, scales = codes[order], scales[order]
        inputs = [g.init(f"{name}.qweight", codes), g.init(f"{name}.scales", scales)]
        inputs.append(g.init(f"{name}.tensor_scale", tensor_scale))
        if input_scale is not None:
            inputs.append(g.init(f"{name}.input_scale", input_scale))
        self.count(group, codes.numel() + scales.numel())
        return inputs

    def linear_nvfp4(
        self,
        x: str,
        modules: list[str],
        name: str,
        group: str,
        input_scale: torch.Tensor | None = None,
        input_terms: int = 1,
    ) -> str:
        """y = x @ W^T for the stacked NVFP4 weights of `modules`."""
        inputs = [x, *self.nvfp4_weights(modules, name, group, input_scale)]
        attrs = {"terms": self.recipe.decode_terms}
        if input_scale is not None:
            attrs["input_terms"] = input_terms
        return self.g.op(
            "MatMulBlockQuantizedFp4Weight",
            inputs,
            f"{name}/MatMulBlockQuantizedFp4Weight",
            domain=MS,
            block_size=Nvfp4Checkpoint.BLOCK,
            **attrs,
        )

    def attention_linear_nvfp4(self, x: str, i: int, projections: list[str], name: str, group: str) -> str:
        scale = self.attention_scales.get(f"{i}.{group}")
        return self.linear_nvfp4(
            x,
            [f"model.language_model.layers.{i}.self_attn.{p}_proj" for p in projections],
            name,
            group,
            None if scale is None else torch.tensor(scale, dtype=torch.float32),
            self.recipe.attention_input_terms,
        )

    def connect_encoded_activations(self):
        """Lets the node before an NVFP4 product, a norm or an attention, write the activation in the encoding that the product
        multiplies with, next to the BF16 values. The product then needs no kernel of its own for it."""
        consumers = {}
        for node in self.g.nodes:
            for x in node.input:
                consumers.setdefault(x, []).append(node)
        encoded_input = {"MatMulBlockQuantizedFp4Weight": 6, "GatedMlpBlockQuantizedFp4Weight": 9}
        slots = {"SandwichNorm": (4, 2), "PagedAttention": (25, 5)}  # encoding_scale input, encoded output

        def put(values, at: int, value: str):
            values.extend([""] * (at - len(values)) + [value])

        for node in self.g.nodes:
            if node.op_type not in slots:
                continue
            users = consumers.get(node.output[0], [])
            if len(users) != 1 or users[0].op_type not in encoded_input or len(users[0].input) < 5:
                continue
            scale_input, encoded_output = slots[node.op_type]
            encoded = f"{node.output[0]}_encoded"
            put(node.input, scale_input, users[0].input[4])
            put(node.output, encoded_output, encoded)
            node.attribute.append(helper.make_attribute("terms", self.recipe.decode_terms))
            put(users[0].input, encoded_input[users[0].op_type], encoded)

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
        if (idx, int4) not in self.kv_scales:
            source = self.recipe.kv_scales_global if int4 else self.recipe.kv_scales
            raise ValueError(f"layer {idx}: no {'INT4' if int4 else 'INT8'} KV scales in {source}")
        k, v = self.kv_scales[(idx, int4)]
        ks = self.g.init(f"{name}.k_scale", torch.tensor(k, dtype=torch.float32).reshape(KV_HEADS, 1, HEAD))
        vs = self.g.init(f"{name}.v_scale", torch.tensor(v, dtype=torch.float32).reshape(KV_HEADS, 1, HEAD))
        attrs = {"k_quant_type": "PER_CHANNEL", "v_quant_type": "PER_CHANNEL"}
        if int4:
            attrs |= {"k_cache_dtype": "int4", "v_cache_dtype": "int4"}
        return [ks, vs], attrs

    def qkv_gate(self, i: int, x: str, name: str) -> tuple[str, list[str], dict]:
        """The Q / K / V projection and the output gate: (packed QKV, PagedAttention's gate inputs, its attributes)."""
        r, c = self.recipe, self.ckpt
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
            codes = cat_rows([self.codes_for(i, "attn_qkv"), self.codes_for(i, "attn_gate")])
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
            # rel_query, rel_pos_table, output_gate; the unfused graph applies the gate itself.
            gate_in = ["", "", gate]
            gate_attrs = {}
        return qkv, gate_in, gate_attrs

    def attention(self, i: int, x: str) -> str:
        g, r, c = self.g, self.recipe, self.ckpt
        name = f"/model/layers.{i}/attn"
        local = i in LOCAL_LAYERS
        if self.nvfp4:
            qkv = self.attention_linear_nvfp4(x, i, ["q", "k", "v", "gate"], f"{name}.qkvg_proj", "attn_qkv")
            gate_in, gate_attrs = [], {"output_gate_packed": 1}
        else:
            qkv, gate_in, gate_attrs = self.qkv_gate(i, x, name)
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
            *(gate_in if r.fused else []),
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
            attn = g.op("Mul", [attn, g.op("Sigmoid", [gate_in[-1]], f"{name}/gate_sigmoid")], f"{name}/gated")
        if self.nvfp4:
            return self.attention_linear_nvfp4(attn, i, ["o"], f"{name}.o_proj", "attn_o")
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
        if self.nvfp4:
            gate, up, down = (f"model.language_model.layers.{i}.mlp.{p}_proj" for p in ("gate", "up", "down"))
            if not torch.equal(c.input_scale(gate), c.input_scale(up)):
                raise ValueError(f"layer {i}: the gate and up projections have different input scales")
            gate_up = self.nvfp4_weights([gate, up], f"{name}.gate_up_proj", "mlp_up", c.input_scale(gate), swiglu=True)
            down = self.nvfp4_weights([down], f"{name}.down_proj", "mlp_down", c.input_scale(down))
            return g.op(
                "GatedMlpBlockQuantizedFp4Weight",
                [x, *gate_up, *down],
                f"{name}/GatedMlpBlockQuantizedFp4Weight",
                domain=MS,
                block_size=Nvfp4Checkpoint.BLOCK,
                input_terms=1,
                terms=r.decode_terms,
            )
        wgu = torch.cat([c.layer(i, "mlp.gate_proj.weight"), c.layer(i, "mlp.up_proj.weight")])
        bits, codes = r.bits(i, "mlp_up"), self.codes_for(i, "mlp_up")
        if r.fused_swiglu and bits == 4:
            order = swiglu_block4_order(wgu.shape[0])
            act = self.linear(
                x,
                wgu[order],
                bits,
                f"{name}.gate_up_proj",
                "mlp_up",
                codes=take_rows(codes, order),
                activation="swiglu",
            )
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

    def codes_for(self, i: int, group: str) -> Int4Weight | Fp4Weight | None:
        if self.recipe.bits(i, group) != 4:
            return None
        if self.recipe.nvfp4_weights:
            layer = f"model.language_model.layers.{i}"
            return self.fp4_weight(f"layer_{i}.safetensors", [f"{layer}.{m}" for m in GROUP_MODULES[group]])
        return self.int4_codes(i, group)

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
            codes = Int4Weight(head["qweight"].reshape(head["qweight"].shape[0], -1, 16), head["scales"])
        elif r.lm_head == 4 and r.nvfp4_weights:
            codes = self.fp4_weight("lm_head.safetensors", ["lm_head"])
        if self.nvfp4:
            raw = self.linear_nvfp4(rows, ["lm_head"], "lm_head", "lm_head")
        else:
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
        if self.nvfp4 and r.fused:
            self.connect_encoded_activations()
        save_model(g, self.out_dir / "model.onnx", "muse_glimmer")
        self.writer.close()

    def build_embedding(self):
        """embedding.onnx: CPU Gather over the pre-normalized BF16 table."""
        w = DataWriter(self.out_dir / "embedding.onnx.data")
        g = Graph(w)
        if self.nvfp4:
            self.nvfp4_embedding(g)
            save_model(g, self.out_dir / "embedding.onnx", "muse_glimmer_embedding")
            w.close()
            return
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

    def nvfp4_embedding(self, g: Graph):
        """The stored codes with FP16 block scales that include the weightless RMSNorm of the token's row. The CPU kernel of
        GatherBlockQuantized has no BF16 output, so a Cast follows."""
        module = "model.language_model.embed_tokens"
        codes, scales, tensor_scale = self.ckpt.nvfp4([module])
        block_scales = torch.empty(scales.shape, dtype=torch.float16)
        stored = scales.view(torch.float8_e4m3fn)
        for s in range(0, VOCAB, 16384):
            rows = slice(s, s + 16384)
            mean_square = self.ckpt.dequantized(module, rows).pow(2).mean(-1, keepdim=True)
            norm = tensor_scale.float() * torch.pow(mean_square + RMS_EPS, -0.5)
            block_scales[rows] = (stored[rows].float() * norm).to(torch.float16)
        g.input("input_ids", I64, ["num_tokens"])
        data = g.init("embed_tokens.qweight", codes, TensorProto.FLOAT4E2M1, [VOCAB, HIDDEN])
        rows = g.op(
            "GatherBlockQuantized",
            [data, "input_ids", g.init("embed_tokens.normalized_scales", block_scales)],
            "/embedding/GatherBlockQuantized",
            domain=MS,
            block_size=Nvfp4Checkpoint.BLOCK,
            gather_axis=0,
            quantize_axis=1,
        )
        g.op("Cast", [rows], "/embedding/Cast", to=BF16, outputs=["inputs_embeds"])
        g.output("inputs_embeds", BF16, ["num_tokens", HIDDEN])
        self.count("embedding", codes.numel() + 2 * scales.numel())


# ---------------------------------------------------------------------------------------------
# Package files
# ---------------------------------------------------------------------------------------------


# INT8 activations for the prompts of INT4 MatMulNBits nodes (SM 12.x; other devices ignore the option).
W8A8_PROMPTS = {"ep.cuda.matmul_nbits_w8a8_prefill": "2"}
# Attention of prompts over an INT8 KV cache on the INT8 tensor cores (SM 12.0; other devices ignore the option).
INT8_ATTENTION_PROMPTS = {"ep.cuda.paged_attention_int8_prefill": "1"}


def paged_pool_blocks(
    recipe: Recipe, block: int, num_layers: int, dflash2: dict | None, max_batch_size: int, full_context_requests: int
) -> int:
    """engine.dynamic_batching.num_blocks: `full_context_requests` whole contexts (more, shorter requests share them),
    plus the drafter's rings, which are carved out of the pool for every slot."""
    blocks = full_context_requests * (math.ceil(recipe.context_length / block) + 2)
    if dflash2:
        from build_dflash2 import reserved_target_blocks  # noqa: PLC0415

        # Only the global layers draw on the paged pool; the local layers keep a window-sized ring.
        row_bytes = HEAD // 2 if recipe.kv_cache_global == "int4" else HEAD * (1 if recipe.kv_cache == "int8" else 2)
        global_layers = sum(i < num_layers for i in GLOBAL_LAYERS)
        bytes_per_block = global_layers * block * KV_HEADS * row_bytes * 2
        blocks += reserved_target_blocks(dflash2, max_batch_size, block, bytes_per_block, HIDDEN)
    return blocks


def recorded_engine_settings(package: Path, saved: dict, block: int) -> dict:
    """The EngineSettings of an existing package: what its build recipe `saved` records or, for a package from before the
    recipe recorded them, what its genai_config.json says."""
    if "engine" in saved:
        return saved["engine"]
    config = json.loads((package / "genai_config.json").read_text())
    batching = dict(config["engine"]["dynamic_batching"])
    for profile in config.get("runtime_profiles", []):
        batching.update(profile["overlay"].get("engine", {}).get("dynamic_batching", {}))
    slots = batching["max_batch_size"]
    recipe, layers = Recipe(**saved["recipe"]), saved.get("max_layers") or LAYERS
    pools = [paged_pool_blocks(recipe, block, layers, saved.get("dflash2"), slots, n) for n in range(1, slots + 1)]
    if batching["num_blocks"] not in pools:
        raise ValueError(
            f"{package}: num_blocks {batching['num_blocks']} is not a pool of whole contexts for {slots} slots, and "
            'build_recipe.json does not record the settings it was built with; add them to it as "engine" '
            f"({', '.join(f.name for f in fields(EngineSettings))})"
        )
    requests = pools.index(batching["num_blocks"]) + 1
    settings = {
        "max_batch_size": slots,
        "kv_requests": None if requests == slots else requests,
        "max_scheduled_tokens": batching["max_scheduled_tokens"],
    }
    rows = config["model"].get("dflash2", {}).get("max_verify_rows")
    return settings if rows is None else {**settings, "max_verify_rows": rows}


def write_genai_config(
    out_dir: Path,
    recipe: Recipe,
    block: int,
    settings: EngineSettings,
    num_layers: int,
    dflash2: dict | None = None,
    nvfp4: bool = False,
):
    local = [i for i in LOCAL_LAYERS if i < num_layers]
    slots, max_scheduled_tokens = settings.max_batch_size, settings.max_scheduled_tokens

    # With the drafter, a 256K request on a 30 GiB device needs a 4096-row prefill chunk: the target's auxiliary
    # hidden states, the drafter's context ingest and its INT4 dequantization scratch add about 3.5 GiB of prefill
    # transients to an 8192-row chunk, and GenAI moves the 2.5 GiB embedding onto the GPU whenever 3 GiB is free after
    # load (8192 rows then fail at 30 GiB; 4096 rows peak at 25.3 GiB). Large devices get 8192 back through the
    # runtime profile (32K prefill +6%).
    base_chunk = min(max_scheduled_tokens, 4096) if dflash2 else max_scheduled_tokens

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
    if recipe.quantized_prompts and nvfp4:
        session_options["ep.cuda.matmul_fp4_w4a4_prefill"] = "1"
        if recipe.kv_cache == "int8":
            session_options.update(INT8_ATTENTION_PROMPTS)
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
                "num_blocks": paged_pool_blocks(recipe, block, num_layers, dflash2, 1, 1),
            }
        },
    }
    if dflash2:
        from build_dflash2 import dflash2_config  # noqa: PLC0415

        decoder = config["model"]["decoder"]
        decoder["outputs"]["aux_hidden_states"] = "aux_hidden_states"
        # The drafter reuses the target's INT8 LM head; GenAI loads these initializers once for both sessions.
        decoder["shared_initializers"] = dflash2["shared_initializers"]
        target_only = {"session.paged_attention.skip_input_sanitizer", *INT8_ATTENTION_PROMPTS}
        draft_options = {k: v for k, v in session_options.items() if k not in target_only}
        if recipe.quantized_prompts and nvfp4:
            draft_options.update(W8A8_PROMPTS)
        config["model"]["dflash2"] = dflash2_config(
            dflash2, draft_options, tree=recipe.tree, max_verify_rows=settings.max_verify_rows
        )
        # A tree verifies up to tree_budget draft nodes per step instead of the num_draft_tokens chain.
        config["speculative"] = {
            "max_draft_tokens": config["model"]["dflash2"].get("tree_budget", dflash2["num_draft_tokens"])
        }
    overlay = {}
    if recipe.fp8_prefill:
        overlay["model"] = {"decoder": {"session_options": {"ep.cuda.matmul_nbits_fp8_prefill": "1"}}}
    if slots > 1:
        contexts = min(slots, settings.kv_requests or slots)
        overlay["engine"] = {
            "dynamic_batching": {
                "max_batch_size": slots,
                "num_blocks": paged_pool_blocks(recipe, block, num_layers, dflash2, slots, contexts),
            }
        }
        if base_chunk != max_scheduled_tokens:
            overlay["engine"]["dynamic_batching"]["max_scheduled_tokens"] = max_scheduled_tokens
            overlay["search"] = {"chunk_size": max_scheduled_tokens}
    profiles = []
    if overlay:
        profiles.append(
            {
                "id": "datacenter-gpu-120gb",
                "eligibility": {"minimum_total_device_memory_bytes": 120_000_000_000},
                "overlay": overlay,
            }
        )
    if recipe.quantized_prompts and not nvfp4:
        prompts = W8A8_PROMPTS | (INT8_ATTENTION_PROMPTS if recipe.kv_cache == "int8" else {})
        model_overlay = {"decoder": {"session_options": prompts}}
        if dflash2:
            from build_dflash2 import CONSUMER_INT4_TREE  # noqa: PLC0415

            model_overlay["dflash2"] = {"session_options": W8A8_PROMPTS, **(CONSUMER_INT4_TREE if recipe.tree else {})}
        profiles.append(
            {
                "id": "consumer-gpu-32gb",
                "eligibility": {
                    "minimum_total_device_memory_bytes": 30_000_000_000,
                    "maximum_total_device_memory_bytes": 36_000_000_000,
                },
                "overlay": {"model": model_overlay},
            }
        )
    if profiles:
        config["runtime_profiles"] = profiles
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
    # --config-only keeps the package's own block size (its drafter cache shapes carry it) and rejects another one.
    ap.add_argument("--block-size", type=int, default=None, help="Engine paged block size (default 128)")
    add_engine_arguments(ap)
    ap.add_argument(
        "--config-only",
        action="store_true",
        help="Only rewrite genai_config.json, from the recipe and the Engine settings of the package's build_recipe.json; "
        "Engine options given here replace the recorded ones",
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
        "target's aux_hidden_states and export dflash2.onnx into the package. A UBTree drafter with the DFlash 2 "
        "backbone (e.g. /data/models/Muse-Glimmer-1.5-30B-UBTree) is exported as ubtree.onnx and implies the tree "
        "recipe",
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.config_only:
        block = resolve_block_size(args.out, args.block_size)
        saved = json.loads((args.out / "build_recipe.json").read_text())
        settings = resolve_engine_settings(args, recorded_engine_settings(args.out, saved, block))
        num_layers = saved.get("max_layers") or LAYERS
        write_genai_config(
            args.out,
            Recipe(**saved["recipe"]),
            block,
            settings,
            num_layers,
            saved.get("dflash2"),
            saved.get("nvfp4", False),
        )
        saved["engine"] = asdict(settings)  # the next --config-only starts from the config just written
        write_new_text(args.out / "build_recipe.json", json.dumps(saved, indent=2))
        return
    recipe = Recipe(**json.loads(args.recipe)) if args.recipe else Recipe()
    settings = resolve_engine_settings(args)
    args.block_size = args.block_size or 128
    if args.dflash2:
        drafter_cfg = json.loads((args.dflash2 / "config.json").read_text())
        recipe.aux_layers = [int(x) for x in drafter_cfg["dflash_config"]["target_layer_ids"]]
        recipe.tree = recipe.tree or "bigram_selector" in drafter_cfg["dflash_config"]
    t0 = time.time()
    b = GlimmerBuilder(args.model, args.out, recipe, args.max_layers)
    nvfp4 = getattr(b, "nvfp4", False)
    b.build()
    if args.embedding_from:
        for f in ("embedding.onnx", "embedding.onnx.data"):
            (args.out / f).unlink(missing_ok=True)
            (args.out / f).hardlink_to(args.embedding_from / f)
        b.count("embedding_cpu", VOCAB * HIDDEN * 2)
    else:
        b.build_embedding()
    saved = {
        "recipe": asdict(recipe),
        "bytes": b.stats,
        "max_layers": args.max_layers,
        "block_size": args.block_size,
        "engine": asdict(settings),
        "nvfp4": nvfp4,
    }
    write_new_text(args.out / "build_recipe.json", json.dumps(saved, indent=2))
    if args.dflash2:
        from build_dflash2 import NVFP4_TREE, build_dflash2  # noqa: PLC0415

        saved["dflash2"] = build_dflash2(args.out, args.dflash2, args.model, args.block_size)
        if nvfp4 and recipe.tree:
            saved["dflash2"]["tree_overrides"] = NVFP4_TREE
            if args.max_verify_rows is None and settings.max_verify_rows > 0:
                settings = EngineSettings(
                    **{
                        **asdict(settings),
                        "max_verify_rows": max(settings.max_verify_rows, NVFP4_TREE["tree_budget"] + 1),
                    }
                )
                saved["engine"] = asdict(settings)
        copy_new(HERE / "build_dflash2.py", args.out / "build_dflash2.py.txt")
        copy_new(HERE / "onnx_graph.py", args.out / "onnx_graph.py.txt")
        write_new_text(args.out / "build_recipe.json", json.dumps(saved, indent=2))
    write_genai_config(args.out, recipe, args.block_size, settings, b.num_layers, saved.get("dflash2"), nvfp4)
    write_tokenizer(args.model, args.out)
    copy_new(Path(__file__), args.out / "build_package.py.txt")
    copy_new(HERE / "onnx_graph.py", args.out / "onnx_graph.py.txt")
    gpu = sum(v for k, v in b.stats.items() if k != "embedding_cpu")
    for k, v in sorted(b.stats.items()):
        print(f"  {k:14s} {v / 2**30:8.3f} GiB")
    print(f"GPU weights {gpu / 2**30:.3f} GiB; built in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
