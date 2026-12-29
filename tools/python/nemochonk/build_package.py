# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# ruff: noqa: N806
"""Build an ONNX Runtime GenAI package for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview).

The exported decoder runs on the generic GenAI Engine (continuous batching, model type ``decoder``) with the ORT
CUDA (plugin) EP. It consumes packed token rows and owns four kinds of state:

* ``paged_kv``: the eight NoPE MQA attention layers (one 256-wide K/V head, PagedAttention block layout);
* ``fixed_conv``: the 32 gated-DeltaProduct (GDP) causal-convolution windows, [batch, 16896, 3];
* ``fixed_recurrent``: the 32 GDP matrices, [batch, 24, 64, 128] FP32;
* ``fixed_indexer``: the eight DSA indexer key caches, [batch, capacity, 128].

Mixers map to ORT contrib ops:

* GDP -> ``VarlenCausalConvWithState`` (SiLU) + ``GatedDeltaNet``. A token's three Householder steps are three
  consecutive recurrence rows: the per-token decay enters the first row only, the query is repeated, and the output of
  the third row is kept. The key/value/beta projection rows are reordered to step-major at export so that this
  expansion is a reshape.
* DSA attention -> ``PackedDsaIndexer`` (top-2048 token selection) + ``SparsePagedAttention`` (selected_only, main).
* Latent MoE -> FP32 router logits + ``QMoE`` (sigmoid routing with score-space bias, top-10, renormalized to 3.16,
  squared ReLU with the tanh soft clamp) on MXFP4 (bit-exact passthrough) or INT4 experts.

The three FP32 residual streams of the wide residual are carried as one [tokens, 3, 3072] FP32 tensor.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "src" / "python" / "py" / "models"))

from pytorch_ref import (  # noqa: E402
    ATTN_DIM,
    ATTN_HEADS,
    GDP_HEADS,
    GDP_KEY,
    GDP_STEPS,
    GDP_VALUE,
    HIDDEN,
    INDEX_DIM,
    INDEX_HEADS,
    INDEX_LN_EPS,
    INDEX_TOP,
    MAX_FORGET,
    NUM_EXPERTS,
    RELU2_CLAMP,
    RMS_EPS,
    ROUTED_SCALE,
    TOP_K,
    Checkpoint,
    dequant_mxfp4,
)
from quant_utils import (  # noqa: E402
    prepack_sm80,
    quantize_blockwise,
    repack_mxfp4_for_qmoe,
    sm80_prepack_supported,
)

VOCAB = 262144
EXPERT_WIDTH = 4096
GDP_QKV = GDP_HEADS * GDP_KEY * (1 + GDP_STEPS) + GDP_HEADS * GDP_VALUE * GDP_STEPS  # 16896
GDP_Z = GDP_HEADS * GDP_VALUE  # 1536
ALIGN = 4096

BF16 = TensorProto.BFLOAT16
F32 = TensorProto.FLOAT
I64 = TensorProto.INT64
I32 = TensorProto.INT32
MS = "com.microsoft"


# ---------------------------------------------------------------------------------------------
# Recipe
# ---------------------------------------------------------------------------------------------


@dataclass
class Recipe:
    """Weight precisions. Bits 16 keeps BF16; 8/4 use symmetric MatMulNBits with `block_size`."""

    gdp_proj_bits: int = 4  # GDP q/k/v/z input projections
    gdp_gate_bits: int = 16  # GDP beta and decay projections
    gdp_out_bits: int = 4  # GDP output projection
    attn_proj_bits: int = 4  # attention q/k/v/o
    indexer_bits: int = 16  # indexer wq_b / wk / weights_proj
    dense_ffn_bits: int = 4  # the four dense squared-ReLU FFNs
    shared_bits: int = 8  # shared experts
    latent_bits: int = 16  # routed_expert_down_proj / routed_expert_up_proj
    lm_head_bits: int = 8
    experts: str = "mxfp4"  # mxfp4 (exact passthrough), int4, cptc or cptc_var (MoEPacked, see cptc_dir)
    block_size: int = 32
    fp8_kv: bool = True  # E4M3 round-trip of attention K/V (the checkpoint's FP8 KV cache)
    gdn_precision: str = "fp32"  # ep.cuda.gated_delta_net_bf16_precision
    indexer_capacity: int = 262144  # positions per request in the indexer key cache
    # Fused decode-friendly graph: WideResidualNorm for every residual write + read, SquaredRelu, GatedGroupRMSNorm and
    # GatedDeltaNet's fused softplus gate. False keeps the reference-shaped elementwise graph.
    fused: bool = True
    # MTP draft depth. > 0 exports mtp.onnx (the checkpoint's MTP head, chained greedy drafts) and makes the target
    # verify-capable: hidden_states output plus compact state_update capture of mtp_depth + 1 tokens per request for
    # every fixed state (convolution windows, GDP recurrences, indexer keys).
    mtp_depth: int = 0
    # Store BF16-activation INT4/INT8 MatMulNBits weights in the CUDA SM80 fpA_intB layout (weight_prepacked=1) so the
    # EP skips runtime prepacking. Projections whose shape the prepacked kernels do not cover stay unprepacked.
    prepack: bool = True
    # LM head activation and logits type: "bf16" unembeds the BF16 readout with prepacked weights (shareable with the
    # MTP head) into BF16 logits; "fp16" casts the readout to FP16 first (FP16 scales and logits, 8x finer logit
    # steps); "fp32" unembeds in FP32 (unprepacked FP32 MatMulNBits, FP32 logits).
    lm_head_dtype: str = "bf16"
    # experts = "cptc" / "cptc_var": MoEPacked CPTC_INT8 (fixed per-layer rates) / CPTC_INT8_VAR (per-expert rates)
    # slabs read from this checkpoint directory (see cptc_nemochonk.py).
    cptc_dir: str = ""
    # MTP head precision. mtp_bits: every MTP linear projection (mtp_linear, attention q/kv/o, shared experts, latent
    # down/up); 0 = the target's per-group bits. mtp_latent_bits / mtp_shared_bits override it for those groups. The
    # MTP router stays FP32 and its indexer follows indexer_bits.
    mtp_bits: int = 0
    mtp_latent_bits: int = 0
    mtp_shared_bits: int = 0
    # MTP expert format: "" = the target's (MXFP4 when the target's are CPTC), or "mxfp4" / "int4".
    mtp_experts: str = ""
    # 0 = the drafts reuse the target's LM head; 4 / 8 = the MTP head has its own INT4 / INT8 unembedding.
    mtp_lm_head_bits: int = 0
    # Target attention KV cache: "bf16" or "int8" (symmetric per-channel, SparsePagedAttention PER_CHANNEL) with the
    # calibrated scales of kv_scales (kv_calibrate.py JSON). The MTP head keeps its BF16 cache.
    kv_cache: str = "bf16"
    kv_scales: str = ""


# Recipe fields that only affect mtp.onnx; --mtp-only may change these and nothing else.
MTP_ONLY_FIELDS = frozenset({"mtp_bits", "mtp_latent_bits", "mtp_shared_bits", "mtp_experts", "mtp_lm_head_bits"})


# ---------------------------------------------------------------------------------------------
# External data + graph helpers
# ---------------------------------------------------------------------------------------------


def logits_type(r: Recipe) -> int:
    return {"fp32": F32, "fp16": TensorProto.FLOAT16, "bf16": BF16}[r.lm_head_dtype]


def onnx_dtype(t: torch.Tensor) -> int:
    return {
        torch.bfloat16: BF16,
        torch.float32: F32,
        torch.float16: TensorProto.FLOAT16,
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


class DataWriter:
    def __init__(self, path: Path):
        self.path = path
        # A fresh inode: other packages may hard-link the file being replaced.
        path.unlink(missing_ok=True)
        self.file = open(path, "wb")  # noqa: SIM115 - closed by finish()  # noqa: SIM115 - closed by finish()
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
        key = (tuple(np.asarray(values).reshape(-1).tolist()), np.asarray(values).shape, dtype)
        if key not in self._consts:
            arr = np.asarray(values)
            torch_dtype = {I64: torch.int64, I32: torch.int32, F32: torch.float32, BF16: torch.bfloat16}[dtype]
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


# ---------------------------------------------------------------------------------------------
# Quantization
# ---------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------------
# Model graph
# ---------------------------------------------------------------------------------------------


def block_layout(pattern: str, max_layers: int | None = None) -> list[tuple[int, str, bool]]:
    """(mixer sublayer index, mixer kind, followed by a routed-MoE sublayer) for each checkpoint block."""
    blocks = []
    i = 0
    while i < len(pattern):
        has_moe = i + 1 < len(pattern) and pattern[i + 1] == "E"
        blocks.append((i, pattern[i], has_moe))
        i += 2 if has_moe else 1
    if max_layers is not None:
        blocks = blocks[:max_layers]
        # The config needs at least one attention layer (KV cache sizing) and one GDP layer (non-empty fixed state
        # groups); a smaller --max-layers truncation is not exportable.
        kinds = {c for _, c, _ in blocks}
        if "*" not in kinds or "M" not in kinds:
            raise ValueError(f"--max-layers {max_layers} must keep at least one attention and one GDP block")
    return blocks


class NemoChonkBuilder:
    def __init__(
        self,
        model_dir: Path,
        out_dir: Path,
        recipe: Recipe,
        max_layers: int | None = None,
        experts_from: Path | None = None,
        mtp_only: bool = False,
    ):
        self.ckpt = Checkpoint(model_dir)
        self.out_dir = out_dir
        self.recipe = recipe
        p = self.ckpt.params
        self.pattern = p["hybrid_layer_pattern"]
        self.blocks = block_layout(self.pattern, max_layers)
        self.gdp_layers = [i for i, c, _ in self.blocks if c == "M"]
        self.attn_layers = [i for i, c, _ in self.blocks if c == "*"]
        self.stats = {}
        self.mtp_stats = {}
        self.kv_scales = None  # layer id -> (k scales, v scales) of an int8 KV cache
        if mtp_only:
            # build_mtp() of an existing package: the target's data files are only read.
            self.writer = self.g = self.expert_writer = None
            self.expert_index, self.pending, self.capture_tokens = {}, None, 0
            self.cu_rows = self.capture_rows = None
            return
        self.writer = DataWriter(out_dir / "model.onnx.data")
        self.g = Graph(self.writer)
        self.pending = None  # deferred residual write, applied by the next read_streams()
        self.cu_rows = None  # cumulative_sequence_lengths * GDP_STEPS, shared by every GDP layer
        # Verify capture: tokens per request whose state transitions the target records (0 = not verify-capable).
        self.capture_tokens = recipe.mtp_depth + 1 if recipe.mtp_depth > 0 else 0
        self.capture_rows = None  # state_update_capture_count * GDP_STEPS (recurrence rows per token)
        if self.capture_tokens and not recipe.fused:
            raise ValueError("mtp_depth requires the fused graph")
        # Expert banks live in their own file so precision variants can hard-link them (--experts-from).
        self.expert_index_path = out_dir / "experts_index.json"
        # CPTC slabs are identified by their checkpoint, not just the format.
        experts_id = recipe.experts
        if recipe.experts in ("cptc", "cptc_var"):
            experts_id += f":{Path(recipe.cptc_dir).resolve()}"
        if experts_from is not None:
            src = Path(experts_from)
            index = json.loads((src / "experts_index.json").read_text())
            if index["experts"] != experts_id:
                raise ValueError(f"{src} holds {index['experts']} experts, recipe wants {experts_id}")
            target = out_dir / "experts.onnx.data"
            if target.exists():
                target.unlink()
            os.link(src / "experts.onnx.data", target)
            self.expert_index = index
            self.expert_writer = None
        else:
            self.expert_index = {"experts": experts_id, "tensors": {}}
            self.expert_writer = DataWriter(out_dir / "experts.onnx.data")

    # ---- weights ------------------------------------------------------------------------------

    def w(self, name: str) -> torch.Tensor:
        return self.ckpt.get(name)

    def count(self, key: str, nbytes: int):
        self.stats[key] = self.stats.get(key, 0) + nbytes

    def linear(
        self, x: str, weight: torch.Tensor, bits: int, name: str, group: str, fp32: bool = False, fp16: bool = False
    ) -> str:
        """y = x @ weight^T for a checkpoint weight [N, K]; x is BF16 unless fp32 / fp16."""
        g = self.g
        n, k = weight.shape
        if bits == 16:
            dtype = torch.float32 if fp32 else (torch.float16 if fp16 else torch.bfloat16)
            wt = g.init(f"{name}.weight_t", weight.t().contiguous().to(dtype))
            self.count(group, n * k * (4 if fp32 else 2))
            return g.op("MatMul", [x, wt], f"{name}/MatMul")
        block = self.recipe.block_size
        scale_dtype = torch.float32 if fp32 else (torch.float16 if fp16 else torch.bfloat16)
        packed, scales = quantize_blockwise(weight, bits, block, scale_dtype)
        attrs = {}
        if self.recipe.prepack and not fp32 and sm80_prepack_supported(n, k, bits, block):
            packed = prepack_sm80(packed, n, k, bits)
            attrs["weight_prepacked"] = 1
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

    # ---- wide residual ------------------------------------------------------------------------

    def read(self, streams: str, factors: torch.Tensor, norm: torch.Tensor, name: str) -> str:
        g = self.g
        f = g.init(f"{name}.read_factors", factors.float().reshape(1, 3))
        z = g.op("MatMul", [f, streams], f"{name}/read")  # [N, 1, D]
        z = g.op("Reshape", [z, g.const([-1, HIDDEN])], f"{name}/read_reshape")
        nw = g.init(f"{name}.norm_weight", norm.float())
        y = g.op("SimplifiedLayerNormalization", [z, nw], f"{name}/norm", axis=-1, epsilon=RMS_EPS, stash_type=1)
        return g.op("Cast", [y], f"{name}/norm_cast", to=BF16)

    def read_streams(
        self, streams: str, reads: list, name: str, out_f32: bool = False, keep_streams: bool = True
    ) -> tuple[str, list[str]]:
        """Apply the pending residual write (if any) and return (streams, [normalized reads]).

        reads: (read factors [3], norm weight [HIDDEN]) pairs that all see the same (updated) streams.
        """
        g = self.g
        if not self.recipe.fused:
            if self.pending is not None:
                upd, upd1, conn, wname = self.pending
                if upd1 is not None:
                    upd = g.op(
                        "Add",
                        [
                            g.op("Cast", [upd], f"{wname}/update0_f32", to=F32),
                            g.op("Cast", [upd1], f"{wname}/update1_f32", to=F32),
                        ],
                        f"{wname}/update",
                    )
                streams = self._write_ops(streams, conn, upd, wname, update_is_f32=upd1 is not None)
                self.pending = None
            ys = [self.read(streams, f, n, f"{name}/{i}" if len(reads) > 1 else name) for i, (f, n) in enumerate(reads)]
            if out_f32:
                ys = [g.op("Cast", [y], f"{name}/read_f32", to=F32) for y in ys]
            return streams, ys
        dtype = torch.float32 if out_f32 else torch.bfloat16
        rw = g.init(f"{name}.read_weights", torch.stack([f.float() for f, _ in reads]))
        nw = g.init(f"{name}.norm_weights", torch.stack([n.to(dtype) for _, n in reads]))
        inputs = [streams, rw, nw]
        out_streams = ""
        if self.pending is not None:
            upd, upd1, conn, wname = self.pending
            inputs += [upd, g.init(f"{wname}.retain", conn[1].float()), g.init(f"{wname}.write", conn[2].float())]
            if upd1 is not None:
                inputs.append(upd1)
            if keep_streams:
                out_streams = f"{name}/streams"
            self.pending = None
        ys = [f"{name}/read_{i}" for i in range(len(reads))]
        g.op(
            "WideResidualNorm",
            inputs,
            f"{name}/WideResidualNorm",
            domain=MS,
            epsilon=RMS_EPS,
            outputs=[out_streams, *ys],
        )
        return (out_streams or streams), ys

    def connection(self, prefix: str):
        g = lambda n: self.w(f"{prefix}.{n}").float()  # noqa: E731
        read = torch.sigmoid(g("reader.read_logit"))
        retain = 1.0 - MAX_FORGET * torch.sigmoid(-g("writer.discount.retention_logit"))
        write = 2.0 * torch.sigmoid(g("writer.write_logit"))
        return read, retain, write

    def write(self, streams: str, conn, update: str, name: str, update_1: str | None = None) -> str:
        """Defer `streams = retain * streams + write * (update + update_1)` into the next read_streams()."""
        assert self.pending is None, "two residual writes without a read in between"
        self.pending = (update, update_1, conn, name)
        return streams

    def _write_ops(self, streams: str, conn, update: str, name: str, update_is_f32: bool = False) -> str:
        g = self.g
        _, retain, write = conn
        u = update if update_is_f32 else g.op("Cast", [update], f"{name}/update_cast", to=F32)
        u = g.op("Unsqueeze", [u, g.const([1])], f"{name}/update_unsqueeze")
        a = g.op("Mul", [streams, g.init(f"{name}.retain", retain.float().reshape(1, 3, 1))], f"{name}/retain")
        b = g.op("Mul", [u, g.init(f"{name}.write", write.float().reshape(1, 3, 1))], f"{name}/write")
        return g.op("Add", [a, b], f"{name}/streams")

    # ---- branches -----------------------------------------------------------------------------

    def relu2(self, x: str, name: str) -> str:
        g = self.g
        if self.recipe.fused:
            return g.op("SquaredRelu", [x], f"{name}/SquaredRelu", domain=MS, clamp=RELU2_CLAMP)
        xf = g.op("Cast", [x], f"{name}/cast_f32", to=F32)
        t = g.op("Mul", [xf, g.const(1.0 / RELU2_CLAMP, F32)], f"{name}/div")
        t = g.op("Tanh", [t], f"{name}/tanh")
        t = g.op("Mul", [t, g.const(RELU2_CLAMP, F32)], f"{name}/mul")
        t = g.op("Relu", [t], f"{name}/relu")
        t = g.op("Mul", [t, t], f"{name}/square")
        return g.op("Cast", [t], f"{name}/cast_bf16", to=BF16)

    def mlp(self, x: str, w1: torch.Tensor, w2: torch.Tensor, bits: int, name: str, group: str) -> str:
        h = self.linear(x, w1, bits, f"{name}.w1", group)
        h = self.relu2(h, f"{name}/act")
        return self.linear(h, w2, bits, f"{name}.w2", group)

    def gdp(self, idx: int, x: str) -> str:
        g, r = self.g, self.recipe
        pre = f"layers.{idx}.attention"
        name = f"/model/layers.{idx}/gdp"
        H, S, DK, DV = GDP_HEADS, GDP_STEPS, GDP_KEY, GDP_VALUE

        def step_major(t: torch.Tensor, width: int) -> torch.Tensor:  # rows [head][step][width] -> [step][head][width]
            return t.reshape(H, S, width, -1).transpose(0, 1).reshape(H * S * width, -1)

        wq, wk, wv = (
            self.w(f"{pre}.wq.weight"),
            step_major(self.w(f"{pre}.wk.weight"), DK),
            step_major(self.w(f"{pre}.wv.weight"), DV),
        )
        wz = self.w(f"{pre}.wo_gate.weight")
        wb = step_major(self.w(f"{pre}.w_beta.weight"), 1)
        wd = self.w(f"{pre}.w_decay.weight")
        main = self.linear(x, torch.cat([wq, wk, wv, wz]), r.gdp_proj_bits, f"{name}.in_proj", "gdp_proj")
        gates = self.linear(x, torch.cat([wb, wd]), r.gdp_gate_bits, f"{name}.gate_proj", "gdp_gate")
        qkv, z = g.op("Split", [main, g.const([GDP_QKV, GDP_Z])], f"{name}/split_z", n_out=2, axis=-1)
        conv = torch.cat(
            [
                self.w(f"{pre}.q_conv1d.weight"),
                step_major(self.w(f"{pre}.k_conv1d.weight"), DK),
                step_major(self.w(f"{pre}.v_conv1d.weight"), DV),
            ]
        ).reshape(GDP_QKV, 1, 4)
        conv_w = g.init(f"{name}.conv_weight", conv.to(torch.bfloat16))
        conv_inputs = [qkv, conv_w, "cumulative_sequence_lengths", "", f"past_conv.{idx}"]
        conv_outputs = [f"{name}/conv/output_0", f"present_conv.{idx}"]
        if self.capture_tokens:
            conv_inputs.append("state_update_capture_count")
            conv_outputs.append(f"state_update.{idx}.conv_value")
        conv_out, *_ = g.op(
            "VarlenCausalConvWithState",
            conv_inputs,
            f"{name}/conv",
            domain=MS,
            activation="silu",
            state_update_capacity=self.capture_tokens,
            outputs=conv_outputs,
        )
        q, k, v = g.op(
            "Split", [conv_out, g.const([H * DK, S * H * DK, S * H * DV])], f"{name}/split_qkv", n_out=3, axis=-1
        )
        # Three recurrence rows per token: step-major keys/values reshape directly; the query repeats.
        k3 = g.op("Reshape", [k, g.const([-1, H, DK])], f"{name}/k_rows")
        v3 = g.op("Reshape", [v, g.const([-1, H, DV])], f"{name}/v_rows")
        q3 = g.op("Reshape", [q, g.const([-1, 1, H * DK])], f"{name}/q_unsqueeze")
        q3 = g.op("Expand", [q3, g.const([1, S, 1])], f"{name}/q_expand")
        q3 = g.op("Reshape", [q3, g.const([-1, H, DK])], f"{name}/q_rows")
        beta, a = g.op("Split", [gates, g.const([S * H, H])], f"{name}/split_gates", n_out=2, axis=-1)
        beta3 = g.op("Reshape", [beta, g.const([-1, H])], f"{name}/beta_rows")
        if self.cu_rows is None:
            self.cu_rows = g.op("Mul", ["cumulative_sequence_lengths", g.const(S, I32)], "/model/gdp_cu_rows")
        cu3 = self.cu_rows
        if r.fused:
            # GatedDeltaNet computes -exp(A_log) * softplus(a + dt_bias) in float32 from the BF16 projection. Substeps
            # 1 and 2 of a token carry a = -inf, i.e. a decay factor of exactly 1.
            a3 = g.op("Unsqueeze", [a, g.const([1])], f"{name}/a_unsqueeze")
            a3 = g.op(
                "Pad",
                [
                    a3,
                    g.const([0, 0, 0, 0, S - 1, 0]),
                    g.init(f"{name}.a_pad", torch.tensor(float("-inf"), dtype=torch.bfloat16)),
                ],
                f"{name}/a_pad",
                mode="constant",
            )
            a3 = g.op("Reshape", [a3, g.const([-1, H])], f"{name}/a_rows")
            gdn_inputs = [
                q3,
                k3,
                v3,
                cu3,
                a3,
                beta3,
                f"past_recurrent.{idx}",
                g.init(f"{name}.A_log", self.w(f"{pre}.decay.A_log").float()),
                g.init(f"{name}.dt_bias", self.w(f"{pre}.decay.dt_bias").float()),
            ]
            gdn_outputs = [f"{name}/GatedDeltaNet/output_0", f"present_recurrent.{idx}"]
            if self.capture_tokens:
                # Each token is S consecutive recurrence rows, so the capture covers S rows per captured token.
                if self.capture_rows is None:
                    self.capture_rows = g.op(
                        "Mul", ["state_update_capture_count", g.const(S, I32)], "/model/gdp_capture_rows"
                    )
                gdn_inputs += [self.capture_rows, "state_update_active"]
                gdn_outputs.append(f"state_update.{idx}.recurrent_capsule")
            o, *_ = g.op(
                "GatedDeltaNet",
                gdn_inputs,
                f"{name}/GatedDeltaNet",
                domain=MS,
                update_rule="gated_delta",
                gate_activation="softplus",
                beta_activation="sigmoid",
                qk_l2_norm=1,
                scale=1.0 / math.sqrt(DK),
                state_update_capacity=S * self.capture_tokens,
                outputs=gdn_outputs,
            )
            o = g.op("Reshape", [o, g.const([-1, S, H * DV])], f"{name}/o_steps")
            o = g.op("Gather", [o, g.const(S - 1)], f"{name}/o_last", axis=1)
            y = g.op(
                "GatedGroupRMSNorm",
                [o, z, g.init(f"{name}.o_norm_weight", self.w(f"{pre}.o_norm.weight"))],
                f"{name}/o_norm",
                domain=MS,
                group_size=DV,
                epsilon=RMS_EPS,
            )
            return self.linear(y, self.w(f"{pre}.wo.weight"), r.gdp_out_bits, f"{name}.out_proj", "gdp_proj")
        beta3 = g.op("Cast", [beta3], f"{name}/beta_f32", to=F32)
        af = g.op("Cast", [a], f"{name}/a_f32", to=F32)
        af = g.op("Add", [af, g.init(f"{name}.dt_bias", self.w(f"{pre}.decay.dt_bias").float())], f"{name}/a_bias")
        sp = g.op("Softplus", [af], f"{name}/softplus")
        neg_a = -torch.exp(self.w(f"{pre}.decay.A_log").float())
        decay = g.op("Mul", [sp, g.init(f"{name}.neg_exp_a_log", neg_a)], f"{name}/decay")
        decay = g.op("Unsqueeze", [decay, g.const([1])], f"{name}/decay_unsqueeze")
        decay = g.op("Pad", [decay, g.const([0, 0, 0, 0, S - 1, 0])], f"{name}/decay_pad", mode="constant")
        decay3 = g.op("Reshape", [decay, g.const([-1, H])], f"{name}/decay_rows")
        o, _ = g.op(
            "GatedDeltaNet",
            [q3, k3, v3, cu3, decay3, beta3, f"past_recurrent.{idx}"],
            f"{name}/GatedDeltaNet",
            domain=MS,
            update_rule="gated_delta",
            gate_activation="none",
            beta_activation="sigmoid",
            qk_l2_norm=1,
            scale=1.0 / math.sqrt(DK),
            outputs=[f"{name}/GatedDeltaNet/output_0", f"present_recurrent.{idx}"],
        )
        o = g.op("Reshape", [o, g.const([-1, S, H * DV])], f"{name}/o_steps")
        o = g.op("Gather", [o, g.const(S - 1)], f"{name}/o_last", axis=1)
        # rms_64(o * silu(z)) * w
        zf = g.op("Cast", [z], f"{name}/z_f32", to=F32)
        gate = g.op("Mul", [zf, g.op("Sigmoid", [zf], f"{name}/z_sigmoid")], f"{name}/z_silu")
        y = g.op("Mul", [g.op("Cast", [o], f"{name}/o_f32", to=F32), gate], f"{name}/gated")
        y = g.op("Reshape", [y, g.const([-1, H, DV])], f"{name}/gated_heads")
        y = g.op(
            "SimplifiedLayerNormalization",
            [y, g.init(f"{name}.ones", torch.ones(DV))],
            f"{name}/o_norm",
            axis=-1,
            epsilon=RMS_EPS,
            stash_type=1,
        )
        y = g.op("Reshape", [y, g.const([-1, GDP_Z])], f"{name}/o_flat")
        y = g.op("Mul", [y, g.init(f"{name}.o_norm_weight", self.w(f"{pre}.o_norm.weight").float())], f"{name}/o_w")
        y = g.op("Cast", [y], f"{name}/o_bf16", to=BF16)
        return self.linear(y, self.w(f"{pre}.wo.weight"), r.gdp_out_bits, f"{name}.out_proj", "gdp_proj")

    def kv_scale_inputs(self, idx: int, name: str) -> tuple[list[str], dict]:
        """(k_scale, v_scale) SparsePagedAttention inputs and quantization attributes of target layer idx."""
        if self.recipe.kv_cache == "bf16":
            return ["", ""], {}
        if self.kv_scales is None:
            calib = json.loads(Path(self.recipe.kv_scales).read_text())
            self.kv_scales = {
                lid: (k, v)
                for lid, k, v in zip(
                    calib["layer_ids"], calib["scales"]["k_scales"], calib["scales"]["v_scales"], strict=False
                )
            }
        k, v = self.kv_scales[idx]
        ks = self.g.init(f"{name}.k_scale", torch.tensor(k, dtype=torch.float32).reshape(1, 1, ATTN_DIM))
        vs = self.g.init(f"{name}.v_scale", torch.tensor(v, dtype=torch.float32).reshape(1, 1, ATTN_DIM))
        return [ks, vs], {"k_quant_type": "PER_CHANNEL", "v_quant_type": "PER_CHANNEL"}

    def attention(
        self,
        idx: int,
        x: str,
        pre: str | None = None,
        name: str | None = None,
        fp8_kv: bool | None = None,
        group: str = "attn_proj",
        capture: int | None = None,
        proj_bits: int | None = None,
        kv_int8: bool | None = None,
    ) -> str:
        """NoPE MQA with DSA selection. `idx` names the paged-KV and indexer state; `pre` is the weight prefix."""
        g, r = self.g, self.recipe
        pre = pre or f"layers.{idx}.attention"
        name = name or f"/model/layers.{idx}/attn"
        fp8_kv = r.fp8_kv if fp8_kv is None else fp8_kv
        proj_bits = proj_bits or r.attn_proj_bits
        qkv = self.linear(
            x,
            torch.cat([self.w(f"{pre}.wq.weight"), self.w(f"{pre}.wk.weight"), self.w(f"{pre}.wv.weight")]),
            proj_bits,
            f"{name}.qkv_proj",
            group,
        )
        q, kv = g.op(
            "Split", [qkv, g.const([ATTN_HEADS * ATTN_DIM, 2 * ATTN_DIM])], f"{name}/split_q", n_out=2, axis=-1
        )
        if fp8_kv:
            kv = g.op("Fp8BlockRoundTrip", [kv], f"{name}/kv_fp8", domain=MS, block_size=128)
        k, v = g.op("Split", [kv, g.const([ATTN_DIM, ATTN_DIM])], f"{name}/split_kv", n_out=2, axis=-1)
        # DSA indexer
        ip = f"{pre}.indexer"
        kw = self.linear(
            x,
            torch.cat([self.w(f"{ip}.wk.weight"), self.w(f"{ip}.weights_proj.weight")]),
            r.indexer_bits,
            f"{name}.indexer_kw",
            "indexer" if group == "attn_proj" else group,
        )
        idx_k, idx_w = g.op("Split", [kw, g.const([INDEX_DIM, INDEX_HEADS])], f"{name}/indexer_split", n_out=2, axis=-1)
        idx_k = g.op(
            "LayerNormalization",
            [
                idx_k,
                g.init(f"{name}.indexer_k_norm_w", self.w(f"{ip}.k_norm.weight")),
                g.init(f"{name}.indexer_k_norm_b", self.w(f"{ip}.k_norm.bias")),
            ],
            f"{name}/indexer_k_norm",
            axis=-1,
            epsilon=INDEX_LN_EPS,
            stash_type=1,
        )
        xn = g.op(
            "LayerNormalization",
            [
                x,
                g.init(f"{name}.indexer_q_norm_w", self.w(f"{ip}.q_input_norm.weight")),
                g.init(f"{name}.indexer_q_norm_b", self.w(f"{ip}.q_input_norm.bias")),
            ],
            f"{name}/indexer_x_norm",
            axis=-1,
            epsilon=INDEX_LN_EPS,
            stash_type=1,
        )
        idx_q = self.linear(
            xn,
            self.w(f"{ip}.wq_b.weight"),
            r.indexer_bits,
            f"{name}.indexer_q",
            "indexer" if group == "attn_proj" else group,
        )
        indexer_inputs = [
            idx_q,
            idx_k,
            idx_w,
            "cumulative_sequence_lengths",
            "past_sequence_lengths",
            f"past.{idx}.indexer_key",
            f"past.{idx}.indexer_kv_buffer",
            f"past.{idx}.indexer_state_lengths",
            "attention_metadata",
        ]
        indexer_outputs = [
            f"{name}/selected_indices",
            f"{name}/selected_counts",
            f"present.{idx}.indexer_key",
            f"present.{idx}.indexer_kv_buffer",
            f"present.{idx}.indexer_state_lengths",
        ]
        capture = self.capture_tokens if capture is None else capture
        if capture:
            indexer_inputs.append("state_update_capture_count")
            indexer_outputs.append(f"state_update.{idx}.indexer_key")
        selected, counts, *_ = g.op(
            "PackedDsaIndexer",
            indexer_inputs,
            f"{name}/PackedDsaIndexer",
            domain=MS,
            index_topk=INDEX_TOP,
            state_capacity=r.indexer_capacity,
            fp8_round=1,
            state_update_capacity=capture,
            outputs=indexer_outputs,
        )
        kv_int8 = r.kv_cache == "int8" if kv_int8 is None else kv_int8
        scales, quant = self.kv_scale_inputs(idx, name) if kv_int8 else (["", ""], {})
        attn, _, _ = g.op(
            "SparsePagedAttention",
            [
                q,
                k,
                v,
                f"past_key_values.{idx}.key",
                f"past_key_values.{idx}.value",
                "cumulative_sequence_lengths",
                "past_sequence_lengths",
                "block_table",
                "",
                selected,
                counts,
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                *scales,
                "attention_metadata",
            ],
            f"{name}/SparsePagedAttention",
            domain=MS,
            num_heads=ATTN_HEADS,
            kv_num_heads=1,
            scale=1.0 / 16.0,
            is_causal=1,
            attention_mode="selected_only",
            selected_kv_source="main",
            do_rotary=0,
            outputs=[f"{name}/attn_out", f"present.{idx}.key", f"present.{idx}.value"],
            **quant,
        )
        return self.linear(attn, self.w(f"{pre}.wo.weight"), proj_bits, f"{name}.o_proj", group)

    def expert_init(self, name: str, make, dtype: int | None = None) -> str:
        """Expert initializer in experts.onnx.data; `make` builds the tensor only when it is not reused."""
        index = self.expert_index["tensors"]
        if self.expert_writer is None:
            e = index[name]
            tensor = TensorProto()
            tensor.name, tensor.data_type = name, e["dtype"]
            tensor.dims.extend(e["dims"])
            tensor.data_location = TensorProto.EXTERNAL
            for key, value in (
                ("location", "experts.onnx.data"),
                ("offset", str(e["offset"])),
                ("length", str(e["length"])),
            ):
                entry = tensor.external_data.add()
                entry.key, entry.value = key, value
        else:
            t = make()
            dtype = onnx_dtype(t) if dtype is None else dtype
            tensor = self.expert_writer.add(name, tensor_bytes(t), dtype, list(t.shape))
            ext = {kv.key: kv.value for kv in tensor.external_data}
            index[name] = {
                "dtype": dtype,
                "dims": list(t.shape),
                "offset": int(ext["offset"]),
                "length": int(ext["length"]),
            }
        self.g.initializers.append(tensor)
        self.count("experts", int(next(kv.value for kv in tensor.external_data if kv.key == "length")))
        return name

    def experts(self, layer: str, name: str, kind: str):
        """QMoE expert initializers of checkpoint layer `layer`: (fc1_w, fc1_s, fc2_w, fc2_s, extra attributes)."""
        g, r = self.g, self.recipe
        pre = f"{layer}.experts"
        get = lambda e, n: self.w(f"{pre}.{e}.{n}")  # noqa: E731
        stack = lambda n: torch.stack([get(e, n) for e in range(NUM_EXPERTS)])  # noqa: E731
        if kind == "mxfp4":
            n1 = self.expert_init(f"{name}.fc1_weight", lambda: repack_mxfp4_for_qmoe(stack("w1.weight")))
            n1s = self.expert_init(f"{name}.fc1_scales", lambda: stack("w1.weight_scale"), TensorProto.FLOAT8E8M0)
            n2 = self.expert_init(f"{name}.fc2_weight", lambda: repack_mxfp4_for_qmoe(stack("w2.weight")))
            n2s = self.expert_init(f"{name}.fc2_scales", lambda: stack("w2.weight_scale"), TensorProto.FLOAT8E8M0)
            ones = torch.ones(NUM_EXPERTS, dtype=torch.float32)
            gs1, gs2 = g.init(f"{name}.fc1_global_scale", ones), g.init(f"{name}.fc2_global_scale", ones)
            return n1, n1s, n2, n2s, gs1, gs2, dict(quant_type="fp4", expert_weight_bits=4, block_size=32)
        if kind == "int4":
            from quantization.cuda_quantizer import _pack_weights_for_cuda_mixed_gemm  # noqa: PLC0415

            def quant(wp, sp):
                e, n, kh = wp.shape
                k = kh * 2
                qs, ss = [], []
                for ei in range(e):
                    dense = dequant_mxfp4(wp[ei].cuda(), sp[ei].cuda(), torch.float32)
                    packed, scales = quantize_blockwise(dense, 4, r.block_size, torch.bfloat16)
                    prepacked = _pack_weights_for_cuda_mixed_gemm(packed.reshape(n, -1).numpy(), n, k, 4, 80)
                    qs.append(torch.from_numpy(np.asarray(prepacked).view(np.uint8).reshape(k, n // 2)))
                    ss.append(scales)
                return torch.stack(qs), torch.stack(ss)

            # Loaded and quantized only when expert_init() writes the bank (not when --experts-from reuses it).
            quantized = {}

            def fc(n: int):
                if n not in quantized:
                    quantized[n] = quant(stack(f"w{n}.weight"), stack(f"w{n}.weight_scale"))
                return quantized[n]

            n1 = self.expert_init(f"{name}.fc1_weight", lambda: fc(1)[0])
            n1s = self.expert_init(f"{name}.fc1_scales", lambda: fc(1)[1])
            n2 = self.expert_init(f"{name}.fc2_weight", lambda: fc(2)[0])
            n2s = self.expert_init(f"{name}.fc2_scales", lambda: fc(2)[1])
            return (
                n1,
                n1s,
                n2,
                n2s,
                "",
                "",
                dict(quant_type="int", expert_weight_bits=4, block_size=r.block_size, weights_prepacked=1),
            )
        raise ValueError(kind)

    def cptc_experts(self, idx: int, name: str):
        """MoEPacked CPTC expert slabs of target block `idx` from `recipe.cptc_dir`: (fc1, fc2, gate_type, down_type)."""
        ckpt = Path(self.recipe.cptc_dir)
        meta = json.loads((ckpt / "allocation.json").read_text())["layers"][str(idx)]
        load = lambda f: torch.from_numpy(np.load(ckpt / meta[f]))  # noqa: E731
        n1 = self.expert_init(f"{name}.fc1_cptc", lambda: load("fc1_file"))
        n2 = self.expert_init(f"{name}.fc2_cptc", lambda: load("fc2_file"))
        return n1, n2, int(meta["fc1_packed_type"]), int(meta["fc2_packed_type"])

    def routed(
        self,
        idx: int,
        routed_in: str,
        pre: str | None = None,
        name: str | None = None,
        experts: str | None = None,
        latent_bits: int | None = None,
    ) -> str:
        g, r = self.g, self.recipe
        pre = pre or f"layers.{idx}"
        name = name or f"/model/layers.{idx}/moe"
        kind = experts or r.experts
        latent_bits = latent_bits or r.latent_bits
        logits = self.linear(
            g.op("Cast", [routed_in], f"{name}/router_in_f32", to=F32),
            self.w(f"{pre}.gate.weight"),
            16,
            f"{name}.router",
            "router",
            fp32=True,
        )
        bias = g.init(f"{name}.router_bias", self.w(f"{pre}.router_biases").float())
        latent = self.linear(
            routed_in, self.w(f"{pre}.routed_expert_down_proj.weight"), latent_bits, f"{name}.latent_down", "latent"
        )
        if kind in ("cptc", "cptc_var"):
            n1, n2, t1, t2 = self.cptc_experts(idx, name)
            out = g.op(
                "MoEPacked",
                [latent, logits, n1, "", n2, "", "", "", bias],
                f"{name}/MoEPacked",
                domain=MS,
                k=TOP_K,
                activation_type="relu2",
                relu2_softcap=RELU2_CLAMP,
                routing_type="sigmoid",
                normalize_routing_weights=1,
                routed_scaling_factor=ROUTED_SCALE,
                gate_type=t1,
                down_type=t2,
            )
        else:
            n1, n1s, n2, n2s, gs1, gs2, attrs = self.experts(pre, name, kind)
            out = g.op(
                "QMoE",
                [latent, logits, n1, n1s, "", n2, n2s, "", "", "", "", "", "", "", bias, gs1, gs2],
                f"{name}/QMoE",
                domain=MS,
                k=TOP_K,
                activation_type="relu2",
                swiglu_limit=RELU2_CLAMP,
                normalize_routing_weights=1,
                routing_type="sigmoid",
                routed_scaling_factor=ROUTED_SCALE,
                **attrs,
            )
        if r.fused:
            y = g.op(
                "SimplifiedLayerNormalization",
                [out, g.init(f"{name}.latent_norm", self.w(f"{pre}.routed_expert_norm.weight"))],
                f"{name}/latent_norm",
                axis=-1,
                epsilon=RMS_EPS,
                stash_type=1,
            )
        else:
            nw = g.init(f"{name}.latent_norm", self.w(f"{pre}.routed_expert_norm.weight").float())
            y = g.op("Cast", [out], f"{name}/latent_f32", to=F32)
            y = g.op(
                "SimplifiedLayerNormalization", [y, nw], f"{name}/latent_norm", axis=-1, epsilon=RMS_EPS, stash_type=1
            )
            y = g.op("Cast", [y], f"{name}/latent_bf16", to=BF16)
        return self.linear(y, self.w(f"{pre}.routed_expert_up_proj.weight"), latent_bits, f"{name}.latent_up", "latent")

    # ---- whole model --------------------------------------------------------------------------

    def build(self):
        g, r = self.g, self.recipe
        t0 = time.time()
        g.input("input_ids", I64, ["num_tokens"])
        g.input("cumulative_sequence_lengths", I32, ["batch_size + 1"])
        g.input("past_sequence_lengths", I32, ["batch_size"])
        g.input("block_table", I32, ["batch_size", "max_num_blocks"])
        g.input("attention_metadata", I32, [5])
        g.input("logits_indices", I32, ["num_logits"])
        if self.capture_tokens:
            g.input("state_update_capture_count", I32, ["batch_size"])
            g.input("state_update_active", I32, [1])
        for i in self.attn_layers:
            for kind in ("key", "value"):
                kv_type = TensorProto.INT8 if r.kv_cache == "int8" else BF16
                g.input(f"past_key_values.{i}.{kind}", kv_type, ["num_blocks", "block_size", 1, ATTN_DIM])
                g.output(f"present.{i}.{kind}", kv_type, ["num_blocks", "block_size", 1, ATTN_DIM])
            g.input(f"past.{i}.indexer_key", BF16, ["batch_size", r.indexer_capacity, INDEX_DIM])
            g.input(f"past.{i}.indexer_kv_buffer", BF16, ["batch_size", 1, INDEX_DIM])
            g.input(f"past.{i}.indexer_state_lengths", I32, ["batch_size", 2])
            g.output(f"present.{i}.indexer_key", BF16, ["batch_size", r.indexer_capacity, INDEX_DIM])
            g.output(f"present.{i}.indexer_kv_buffer", BF16, ["batch_size", 1, INDEX_DIM])
            g.output(f"present.{i}.indexer_state_lengths", I32, ["batch_size", 2])
            if self.capture_tokens:
                g.output(f"state_update.{i}.indexer_key", BF16, ["batch_size", self.capture_tokens, INDEX_DIM])
        capsule = GDP_STEPS * self.capture_tokens * (GDP_HEADS + GDP_HEADS * GDP_KEY + GDP_HEADS * GDP_VALUE)
        for i in self.gdp_layers:
            g.input(f"past_conv.{i}", BF16, ["batch_size", GDP_QKV, 3])
            g.input(f"past_recurrent.{i}", F32, ["batch_size", GDP_HEADS, GDP_VALUE, GDP_KEY])
            g.output(f"present_conv.{i}", BF16, ["batch_size", GDP_QKV, 3])
            g.output(f"present_recurrent.{i}", F32, ["batch_size", GDP_HEADS, GDP_VALUE, GDP_KEY])
            if self.capture_tokens:
                g.output(f"state_update.{i}.conv_value", BF16, ["batch_size", self.capture_tokens, GDP_QKV])
                g.output(f"state_update.{i}.recurrent_capsule", F32, ["batch_size", capsule])

        emb = g.init("model.embed_tokens.weight", self.w("tok_embeddings.weight"))
        self.count("embedding", VOCAB * HIDDEN * 2)
        x = g.op("Gather", [emb, "input_ids"], "/model/embed", axis=0)
        x = g.op("Cast", [x], "/model/embed_f32", to=F32)
        x = g.op("Unsqueeze", [x, g.const([1])], "/model/embed_unsqueeze")
        streams = g.op("Tile", [x, g.const([1, 3, 1])], "/model/streams")

        for idx, kind, has_moe in self.blocks:
            pre = f"layers.{idx}"
            name = f"/model/layers.{idx}"
            routed = None
            if kind in "M*":
                conn = self.connection(f"{pre}.attention_connection")
                reads = [(conn[0], self.w(f"{pre}.attention_norm.weight"))]
                if has_moe:
                    # The routed experts read the streams before the mixer, from the same streams as the mixer.
                    reads.append(
                        (
                            torch.sigmoid(self.w(f"{pre}.shortcut_moe_reader.read_logit").float()),
                            self.w(f"{pre}.shortcut_moe_pre_norm.weight"),
                        )
                    )
                streams, ys = self.read_streams(streams, reads, f"{name}/mixer_read")
                if has_moe:
                    routed = self.routed(idx, ys[1])
                y = self.gdp(idx, ys[0]) if kind == "M" else self.attention(idx, ys[0])
                streams = self.write(streams, conn, y, f"{name}/mixer")
            if kind == "-" or has_moe:
                conn = self.connection(f"{pre}.ffn_connection")
                streams, (x,) = self.read_streams(
                    streams, [(conn[0], self.w(f"{pre}.ffn_norm.weight"))], f"{name}/ffn_read"
                )
                if kind == "-":
                    y = self.mlp(
                        x,
                        self.w(f"{pre}.ffn.ffn.w1.weight"),
                        self.w(f"{pre}.ffn.ffn.w2.weight"),
                        r.dense_ffn_bits,
                        f"{name}/mlp",
                        "dense_ffn",
                    )
                    streams = self.write(streams, conn, y, f"{name}/ffn")
                else:
                    y = self.mlp(
                        x,
                        self.w(f"{pre}.shared_experts.w1.weight"),
                        self.w(f"{pre}.shared_experts.w2.weight"),
                        r.shared_bits,
                        f"{name}/shared",
                        "shared",
                    )
                    streams = self.write(streams, conn, y, f"{name}/ffn", update_1=routed)
            print(
                f"\rblock {idx:2d} ({kind}{'E' if has_moe else ''}) {time.time() - t0:7.1f}s  "
                f"data {self.writer.offset / 2**30:6.2f} GiB",
                end="",
                flush=True,
            )

        # The readout norm is row-wise, so reading every row and then gathering the logit rows is equivalent; the
        # reference rounds the normalized hidden state to BF16 and unembeds it in FP32.
        factors = torch.sigmoid(self.w("wide_residual_readout.read_logit").float())
        _, (hidden,) = self.read_streams(
            streams, [(factors, self.w("norm.weight"))], "/model/final", keep_streams=False
        )
        if self.capture_tokens:
            # The MTP head pairs each next token with this BF16 state (the unembedding input) of every packed row.
            g.nodes[-1].output[1] = hidden = "hidden_states"
            g.output("hidden_states", BF16, ["num_tokens", HIDDEN])
        hidden = g.op("Gather", [hidden, "logits_indices"], "/model/logits_rows", axis=0)
        if r.lm_head_dtype == "fp32":
            hidden = g.op("Cast", [hidden], "/model/final_f32", to=F32)
            self.linear(hidden, self.w("output.weight"), r.lm_head_bits, "lm_head", "lm_head", fp32=True)
        else:
            # 16-bit logits straight from the unembedding, as the Qwen4 packages do.
            fp16 = r.lm_head_dtype == "fp16"
            if fp16:
                hidden = g.op("Cast", [hidden], "/model/final_f16", to=TensorProto.FLOAT16)
            self.linear(hidden, self.w("output.weight"), r.lm_head_bits, "lm_head", "lm_head", fp16=fp16)
        g.nodes[-1].output[0] = "logits"
        g.output("logits", logits_type(r), ["num_logits", VOCAB])
        print()
        model = self.save_graph("model.onnx", "nemochonk")
        self.writer.close()
        if self.expert_writer is not None:
            self.expert_writer.close()
        # Always the index of the experts.onnx.data just written or linked (--experts-from), never a stale one.
        self.expert_index_path.write_text(json.dumps(self.expert_index))
        if r.mtp_depth > 0:
            self.build_mtp()
        return model

    def save_graph(self, filename: str, graph_name: str):
        g = self.g
        graph = helper.make_graph(g.nodes, graph_name, g.inputs, g.outputs, g.initializers)
        model = helper.make_model(
            graph,
            opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid(MS, 1)],
            producer_name="onnxruntime-genai nemochonk builder",
        )
        model.ir_version = 10
        onnx.save(model, str(self.out_dir / filename))
        return model

    # ---- MTP draft head -------------------------------------------------------------------------

    def reuse_tensor(self, tensor: TensorProto) -> str:
        """Reference a target initializer's bytes (model.onnx.data) from the graph being built."""
        copy = TensorProto()
        copy.CopyFrom(tensor)
        self.g.initializers.append(copy)
        return copy.name

    def read_external(self, tensor: TensorProto) -> np.ndarray:
        ext = {kv.key: kv.value for kv in tensor.external_data}
        dtype = {TensorProto.FLOAT: np.float32, TensorProto.UINT8: np.uint8}[tensor.data_type]
        data = np.fromfile(
            self.out_dir / ext["location"], dtype=np.uint8, count=int(ext["length"]), offset=int(ext["offset"])
        )
        return data.view(dtype).reshape(list(tensor.dims))

    def build_mtp(self, target_graph: onnx.GraphProto | None = None):
        """mtp.onnx: the checkpoint's MTP head (GenAI model.mtp, chained greedy drafts).

        Inputs are the target's packed rows plus `hidden_states`, the target's (or the previous draft step's) final
        normalized state of the position before each token. Mirrors the reference MTP step:
          pair = [rms(emb(t)) * norm_e, rms(h) * norm_h];  s = mtp_linear(pair)
          routed = MoE(rms(s) * shortcut_moe_pre_norm);   y = attn(rms(s) * attention_norm)   (BF16 keys/values)
          sum = bf16(s + y);  shared = mlp(rms(s + y) * ffn_norm)
          state = rms(sum + (shared + routed)) * mtp_norm  -> hidden_states_out, logits = head(state)
        """
        r = self.recipe
        target_inits, target_nodes = (
            (self.g.initializers, self.g.nodes)
            if target_graph is None
            else (target_graph.initializer, target_graph.node)
        )
        target = {t.name: t for t in target_inits}
        saved = (
            self.g,
            self.writer,
            self.expert_writer,
            self.expert_index,
            self.pending,
            self.stats,
            self.capture_tokens,
        )
        self.writer = DataWriter(self.out_dir / "mtp.onnx.data")
        self.g = g = Graph(self.writer)
        mtp_experts = r.mtp_experts or ("mxfp4" if r.experts in ("cptc", "cptc_var") else r.experts)
        self.expert_writer, self.expert_index = self.writer, {"experts": mtp_experts, "tensors": {}}
        self.pending, self.stats, self.capture_tokens = None, {}, 0
        L = "mtp_layers.0"
        one = torch.ones(1)
        try:
            g.input("input_ids", I64, ["num_tokens"])
            g.input("hidden_states", BF16, ["num_tokens", HIDDEN])
            g.input("cumulative_sequence_lengths", I32, ["batch_size + 1"])
            g.input("past_sequence_lengths", I32, ["batch_size"])
            g.input("block_table", I32, ["batch_size", "max_num_blocks"])
            g.input("attention_metadata", I32, [5])
            g.input("logits_indices", I32, ["num_logits"])
            # The Engine projects the target's fixed_indexer contract onto the head with capture disabled; it still
            # binds the capture count and sizes the (unused) indexer capture output from the session.
            capture = r.mtp_depth + 1
            g.input("state_update_capture_count", I32, ["batch_size"])
            g.input("state_update_active", I32, [1])
            g.output("state_update.0.indexer_key", BF16, ["batch_size", capture, INDEX_DIM])
            for kind in ("key", "value"):
                g.input(f"past_key_values.0.{kind}", BF16, ["num_blocks", "block_size", 1, ATTN_DIM])
                g.output(f"present.0.{kind}", BF16, ["num_blocks", "block_size", 1, ATTN_DIM])
            g.input("past.0.indexer_key", BF16, ["batch_size", r.indexer_capacity, INDEX_DIM])
            g.input("past.0.indexer_kv_buffer", BF16, ["batch_size", 1, INDEX_DIM])
            g.input("past.0.indexer_state_lengths", I32, ["batch_size", 2])
            g.output("present.0.indexer_key", BF16, ["batch_size", r.indexer_capacity, INDEX_DIM])
            g.output("present.0.indexer_kv_buffer", BF16, ["batch_size", 1, INDEX_DIM])
            g.output("present.0.indexer_state_lengths", I32, ["batch_size", 2])

            emb = self.reuse_tensor(target["model.embed_tokens.weight"])
            e = g.op("Gather", [emb, "input_ids"], "/mtp/embed", axis=0)
            en = g.op(
                "SimplifiedLayerNormalization",
                [e, g.init("/mtp/norm_e.weight", self.w("mtp_norm_e.weight"))],
                "/mtp/norm_e",
                axis=-1,
                epsilon=RMS_EPS,
                stash_type=1,
            )
            hn = g.op(
                "SimplifiedLayerNormalization",
                ["hidden_states", g.init("/mtp/norm_h.weight", self.w("mtp_norm_h.weight"))],
                "/mtp/norm_h",
                axis=-1,
                epsilon=RMS_EPS,
                stash_type=1,
            )
            pair = g.op("Concat", [en, hn], "/mtp/pair", axis=-1)
            mb = r.mtp_bits or None
            s = self.linear(pair, self.w("mtp_linear.weight"), mb or r.attn_proj_bits, "/mtp/linear", "mtp")
            # One FP32 stream; the attention and shortcut-MoE norms read it in one kernel.
            stream = g.op("Unsqueeze", [g.op("Cast", [s], "/mtp/s_f32", to=F32), g.const([1])], "/mtp/stream")
            _, (x, routed_in) = self.read_streams(
                stream,
                [(one, self.w(f"{L}.attention_norm.weight")), (one, self.w(f"{L}.shortcut_moe_pre_norm.weight"))],
                "/mtp/mixer_read",
            )
            routed = self.routed(
                0, routed_in, pre=L, name="/mtp/moe", experts=mtp_experts, latent_bits=r.mtp_latent_bits or mb
            )
            y = self.attention(
                0,
                x,
                pre=f"{L}.attention",
                name="/mtp/attn",
                fp8_kv=False,
                group="mtp",
                capture=capture,
                proj_bits=mb,
                kv_int8=False,
            )
            x2, _, _, s2 = g.op(
                "SkipSimplifiedLayerNormalization",
                [s, y, g.init("/mtp/ffn_norm.weight", self.w(f"{L}.ffn_norm.weight"))],
                "/mtp/ffn_norm",
                domain=MS,
                epsilon=RMS_EPS,
                outputs=["/mtp/ffn_in", "", "", "/mtp/sum"],
            )
            shared = self.mlp(
                x2,
                self.w(f"{L}.shared_experts.w1.weight"),
                self.w(f"{L}.shared_experts.w2.weight"),
                r.mtp_shared_bits or mb or r.shared_bits,
                "/mtp/shared",
                "mtp",
            )
            stream = g.op("Unsqueeze", [g.op("Cast", [s2], "/mtp/sum_f32", to=F32), g.const([1])], "/mtp/sum_stream")
            self.pending = (shared, routed, (None, one, one), "/mtp/final")
            self.read_streams(stream, [(one, self.w("mtp_norm.weight"))], "/mtp/final", keep_streams=False)
            state = "hidden_states_out"
            g.nodes[-1].output[1] = state
            g.output("hidden_states_out", BF16, ["num_tokens", HIDDEN])

            # Drafts only need the argmax: unembed with the target's quantized weights (or the head's own) and emit
            # logits of the target's type.
            rows = g.op("Gather", [state, "logits_indices"], "/mtp/logits_rows", axis=0)
            if r.lm_head_dtype == "fp16":
                rows = g.op("Cast", [rows], "/mtp/logits_rows_f16", to=TensorProto.FLOAT16)
            if r.mtp_lm_head_bits:
                logits = self.linear(
                    rows,
                    self.w("output.weight"),
                    r.mtp_lm_head_bits,
                    "/mtp/lm_head",
                    "mtp_lm_head",
                    fp16=r.lm_head_dtype == "fp16",
                )
            elif r.lm_head_bits < 16 and r.lm_head_dtype != "fp32":
                # The target LM head is already 16-bit (and prepacked when eligible): share its weights and scales.
                lm_node = next(nd for nd in target_nodes if nd.name == "lm_head/MatMulNBits")
                lm_attrs = {a.name: helper.get_attribute_value(a) for a in lm_node.attribute}
                qweight = self.reuse_tensor(target["lm_head.qweight"])
                sc = self.reuse_tensor(target["lm_head.scales"])
                logits = g.op("MatMulNBits", [rows, qweight, sc], "/mtp/lm_head", domain=MS, **lm_attrs)
            elif r.lm_head_bits < 16:
                qweight = self.reuse_tensor(target["lm_head.qweight"])
                scales = torch.from_numpy(self.read_external(target["lm_head.scales"]).copy()).to(torch.bfloat16)
                sc = g.init("/mtp/lm_head.scales", scales)
                logits = g.op(
                    "MatMulNBits",
                    [rows, qweight, sc],
                    "/mtp/lm_head",
                    domain=MS,
                    K=HIDDEN,
                    N=VOCAB,
                    bits=r.lm_head_bits,
                    block_size=r.block_size,
                    accuracy_level=0,
                )
                self.count("lm_head_scales", scales.numel() * 2)
            else:
                # Match the rows' type: FP16 when lm_head_dtype is fp16, otherwise the BF16 readout.
                wdtype = torch.float16 if r.lm_head_dtype == "fp16" else torch.bfloat16
                wt = g.init("/mtp/lm_head.weight_t", self.w("output.weight").t().contiguous().to(wdtype))
                logits = g.op("MatMul", [rows, wt], "/mtp/lm_head")
            if r.lm_head_dtype == "fp32":
                g.op("Cast", [logits], "/mtp/logits_f32", to=F32, outputs=["logits"])
            else:
                g.nodes[-1].output[0] = "logits"
            g.output("logits", logits_type(r), ["num_logits", VOCAB])
            self.save_graph("mtp.onnx", "nemochonk_mtp")
            self.mtp_stats = dict(self.stats)
            for k, v in sorted(self.stats.items()):
                print(f"  mtp {k:12s} {v / 2**30:8.3f} GiB")
        finally:
            self.writer.close()
            (
                self.g,
                self.writer,
                self.expert_writer,
                self.expert_index,
                self.pending,
                self.stats,
                self.capture_tokens,
            ) = saved


# ---------------------------------------------------------------------------------------------
# Package files
# ---------------------------------------------------------------------------------------------


def write_genai_config(out_dir: Path, pattern: str, max_layers: int | None, recipe: Recipe, args):
    blocks = block_layout(pattern, max_layers)
    gdp = [i for i, c, _ in blocks if c == "M"]
    attn = [i for i, c, _ in blocks if c == "*"]
    num_layers = blocks[-1][0] + (2 if blocks[-1][2] else 1)
    blocks_per_request = math.ceil(recipe.indexer_capacity / args.block_size) + 2
    # GenAI carves the MTP head's paged KV cache (one BF16 attention layer) out of the same num_blocks budget, which it
    # counts in target-cache blocks. Scale the budget so that every slot still gets blocks_per_request target blocks.
    target_bytes = len(attn) * 2 * ATTN_DIM * (1 if recipe.kv_cache == "int8" else 2)
    draft_bytes = 2 * ATTN_DIM * 2 if recipe.mtp_depth > 0 else 0

    def block_budget(slots: int) -> int:
        return math.ceil(slots * blocks_per_request * (target_bytes + draft_bytes) / target_bytes)

    session_options = {
        "log_id": "onnxruntime-genai",
        "session.use_device_allocator_for_initializers": "1",
        "ep.cuda.gated_delta_net_bf16_precision": recipe.gdn_precision,
        "ep.cuda.fpa_intb_gemm": "1",
        "provider_options": [{"cuda": {"enable_cuda_graph": "1"}}],
    }
    config = {
        "model": {
            "type": "decoder",
            "bos_token_id": 1,
            "eos_token_id": [2],
            "pad_token_id": 11,
            "vocab_size": VOCAB,
            "context_length": recipe.indexer_capacity,
            "decoder": {
                "filename": "model.onnx",
                "session_options": session_options,
                "hidden_size": HIDDEN,
                "num_attention_heads": ATTN_HEADS,
                "num_key_value_heads": 1,
                "head_size": ATTN_DIM,
                "num_hidden_layers": num_layers,
                "inputs": {
                    "input_ids": "input_ids",
                    "block_table": "block_table",
                    "cumulative_sequence_lengths": "cumulative_sequence_lengths",
                    "past_sequence_lengths": "past_sequence_lengths",
                    "attention_metadata": "attention_metadata",
                    "logits_indices": "logits_indices",
                    "past_key_names": "past_key_values.%d.key",
                    "past_value_names": "past_key_values.%d.value",
                    "past_conv_names": "past_conv.%d",
                    "past_recurrent_names": "past_recurrent.%d",
                    "past_indexer_names": "past.%d.indexer_key",
                    "past_indexer_kv_buffer_names": "past.%d.indexer_kv_buffer",
                    "past_indexer_state_lengths_names": "past.%d.indexer_state_lengths",
                },
                "outputs": {
                    "logits": "logits",
                    "present_key_names": "present.%d.key",
                    "present_value_names": "present.%d.value",
                    "present_conv_names": "present_conv.%d",
                    "present_recurrent_names": "present_recurrent.%d",
                    "present_indexer_names": "present.%d.indexer_key",
                    "present_indexer_kv_buffer_names": "present.%d.indexer_kv_buffer",
                    "present_indexer_state_lengths_names": "present.%d.indexer_state_lengths",
                },
                "indexer_compress_ratio": 1,
                "state_groups": [
                    {"kind": "paged_kv", "layer_ids": attn},
                    {"kind": "fixed_conv", "layer_ids": gdp},
                    {"kind": "fixed_recurrent", "layer_ids": gdp},
                    {"kind": "fixed_indexer", "layer_ids": attn},
                ],
            },
        },
        "search": {
            "do_sample": False,
            "max_length": recipe.indexer_capacity,
            "past_present_share_buffer": True,
            "temperature": 1.0,
            "top_k": 1,
            "top_p": 1.0,
        },
        "engine": {
            "dynamic_batching": {
                "block_size": args.block_size,
                "max_batch_size": 1,
                "max_scheduled_tokens": args.max_scheduled_tokens,
                "num_blocks": block_budget(1),
            }
        },
    }
    if args.num_blocks:
        config["engine"]["dynamic_batching"].update(max_batch_size=args.max_batch_size, num_blocks=args.num_blocks)
    elif args.max_batch_size > 1:
        # Every slot can hold a full-context request on large GPUs; the indexer key cache is a fixed
        # [slots, capacity, 128] state, so the slot count is what this profile buys.
        config["runtime_profiles"] = [
            {
                "id": "datacenter-gpu-120gb",
                "eligibility": {"minimum_total_device_memory_bytes": 120_000_000_000},
                "overlay": {
                    "engine": {
                        "dynamic_batching": {
                            "max_batch_size": args.max_batch_size,
                            "num_blocks": block_budget(args.max_batch_size),
                        }
                    }
                },
            }
        ]
    if recipe.mtp_depth > 0:
        add_mtp_config(config, out_dir, recipe)
    (out_dir / "genai_config.json").write_text(json.dumps(config, indent=2))


def add_mtp_config(config: dict, out_dir: Path, recipe: Recipe):
    """Verify capture contracts on the target's state groups and the Engine-hosted MTP draft head."""
    decoder = config["model"]["decoder"]
    capture = recipe.mtp_depth + 1
    updates = {
        "fixed_conv": {"capacity": capture},
        # A token is GDP_STEPS consecutive GatedDeltaNet rows.
        "fixed_recurrent": {"capacity": capture, "key_head_count": GDP_HEADS, "transitions_per_token": GDP_STEPS},
        "fixed_indexer": {"capacity": capture, "compress_ratio": 1},
    }
    for group in decoder["state_groups"]:
        if group["kind"] in updates:
            group["state_update"] = updates[group["kind"]]
    decoder["inputs"].update(
        state_update_capture_count="state_update_capture_count", state_update_active="state_update_active"
    )
    decoder["outputs"].update(
        hidden_states="hidden_states",
        state_update_conv_value_names="state_update.%d.conv_value",
        state_update_recurrent_capsule_names="state_update.%d.recurrent_capsule",
        state_update_indexer_names="state_update.%d.indexer_key",
    )
    # The head reads the target's embedding table in place (one device copy for both sessions).
    target = onnx.load(str(out_dir / "model.onnx"), load_external_data=False)
    emb = next(t for t in target.graph.initializer if t.name == "model.embed_tokens.weight")
    ext = {kv.key: kv.value for kv in emb.external_data}
    shared = [
        {
            "name": emb.name,
            "data_file": ext["location"],
            "offset": ext["offset"],
            "length": ext["length"],
            "data_type": emb.data_type,
            "shape": list(emb.dims),
        }
    ]
    decoder["shared_initializers"] = shared
    config["model"]["mtp"] = {
        "filename": "mtp.onnx",
        "num_hidden_layers": 1,
        "num_key_value_heads": 1,
        "head_size": ATTN_DIM,
        "main_hidden_states": "hidden_states",
        "shared_initializers": shared,
        "inputs": {
            "input_ids": "input_ids",
            "hidden_states": "hidden_states",
            "past_key_names": "past_key_values.%d.key",
            "past_value_names": "past_key_values.%d.value",
            "past_indexer_names": "past.%d.indexer_key",
            "logits_indices": "logits_indices",
        },
        "outputs": {
            "logits": "logits",
            "hidden_states": "hidden_states_out",
            "present_key_names": "present.%d.key",
            "present_value_names": "present.%d.value",
            "present_indexer_names": "present.%d.indexer_key",
        },
    }
    config["speculative"] = {"max_draft_tokens": recipe.mtp_depth}


def write_tokenizer(model_dir: Path, out_dir: Path):
    from transformers.integrations.mistral import convert_tekken_tokenizer  # noqa: PLC0415

    tok = convert_tekken_tokenizer(str(model_dir / "tekken.json"))
    tok.save_pretrained(str(out_dir))
    (out_dir / "generation_config.json").write_text(
        json.dumps(
            {
                "bos_token_id": 1,
                "eos_token_id": 2,
                "pad_token_id": 11,
                "temperature": 1.0,
                "top_p": 1.0,
                "min_p": 0.005,
            },
            indent=2,
        )
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--model", type=Path, default=Path(os.environ.get("NEMOCHONK_MODEL", "NemoChonk-Nano-95B-A7B-Preview"))
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--recipe", type=str, default="", help="JSON overrides of Recipe fields")
    ap.add_argument("--max-layers", type=int, default=None, help="Debug: only the first N checkpoint blocks")
    ap.add_argument("--block-size", type=int, default=256)
    ap.add_argument("--max-batch-size", type=int, default=8)
    ap.add_argument("--max-scheduled-tokens", type=int, default=4096)
    ap.add_argument("--num-blocks", type=int, default=0)
    ap.add_argument("--experts-from", type=Path, default=None, help="Hard-link experts.onnx.data from this package")
    ap.add_argument(
        "--config-only",
        action="store_true",
        help="Only rewrite genai_config.json of an existing package (recipe from its build_recipe.json)",
    )
    ap.add_argument(
        "--mtp-only",
        action="store_true",
        help="Only rebuild mtp.onnx(.data) of an existing package: its build_recipe.json updated with "
        "--recipe (e.g. mtp_bits). The package's model.onnx.data is read, not written.",
    )
    args = ap.parse_args()

    pattern = json.loads((args.model / "params.json").read_text())["hybrid_layer_pattern"]
    if args.config_only:
        built = json.loads((args.out / "build_recipe.json").read_text())
        write_genai_config(args.out, pattern, built["max_layers"], Recipe(**built["recipe"]), args)
        return
    if args.mtp_only:
        built = json.loads((args.out / "build_recipe.json").read_text())
        overrides = json.loads(args.recipe) if args.recipe else {}
        # model.onnx is not rebuilt, so only the head's own precision may change; anything else (draft depth, KV
        # cache, indexer capacity, ...) would make the rewritten config disagree with the target graph.
        target_changes = sorted(
            k for k, v in overrides.items() if k not in MTP_ONLY_FIELDS and built["recipe"].get(k) != v
        )
        if target_changes:
            raise ValueError(f"--mtp-only cannot change target recipe fields {target_changes}; rebuild the package")
        recipe = Recipe(**{**built["recipe"], **overrides})
        if recipe.mtp_depth <= 0:
            raise ValueError("--mtp-only needs mtp_depth > 0")
        print("recipe:", json.dumps(asdict(recipe)))
        builder = NemoChonkBuilder(args.model, args.out, recipe, built["max_layers"], mtp_only=True)
        builder.build_mtp(onnx.load(str(args.out / "model.onnx"), load_external_data=False).graph)
        built["recipe"], built["mtp_bytes"] = asdict(recipe), builder.mtp_stats
        (args.out / "build_recipe.json").write_text(json.dumps(built, indent=2))
        write_genai_config(args.out, pattern, built["max_layers"], recipe, args)
        return

    recipe = Recipe(**json.loads(args.recipe)) if args.recipe else Recipe()
    args.out.mkdir(parents=True, exist_ok=True)
    print("recipe:", json.dumps(asdict(recipe)))
    builder = NemoChonkBuilder(args.model, args.out, recipe, args.max_layers, args.experts_from)
    builder.build()
    write_genai_config(args.out, pattern, args.max_layers, recipe, args)
    write_tokenizer(args.model, args.out)
    (args.out / "build_recipe.json").write_text(
        json.dumps(
            {
                "recipe": asdict(recipe),
                "bytes": builder.stats,
                "mtp_bytes": builder.mtp_stats,
                "max_layers": args.max_layers,
            },
            indent=2,
        )
    )
    for k, v in sorted(builder.stats.items()):
        print(f"  {k:12s} {v / 2**30:8.3f} GiB")
    print(f"total {sum(builder.stats.values()) / 2**30:.2f} GiB")
    shutil.copy(Path(__file__), args.out / "build_package.py.txt")


if __name__ == "__main__":
    main()
