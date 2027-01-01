# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Export the Muse Glimmer 1.5 DFlash-2 drafter (meta-models/Muse-Glimmer-1.5-30B-assistant) into a target package.

A UBTree drafter with the DFlash 2 backbone (Muse-Glimmer-1.5-30B-UBTree, `dflash_config.bigram_selector`) exports
the same graph with its own candidate selector as `ubtree.onnx`: the top `candidate_k` candidates per position and
the lattice `score_d(prev -> cand) = alpha_d * unary[cand] + lambda_d * (pred[prev] * proj(h)) . succ[cand]` over
the materialized factor tables, which the Engine searches for a verification tree (`tree_budget`).

Writes `dflash2.onnx` + `dflash2.onnx.data` next to the target's `model.onnx` and returns what build_package.py writes
into `genai_config.json`: the GenAI `model.dflash2` section, the target's `aux_hidden_states` output and the shared LM
head. The target must have been built with `aux_layers` equal to the drafter's `target_layer_ids`; build_package.py
--dflash2 does both. Run standalone, this script records the result in `build_recipe.json`, and
`build_package.py --config-only` then rewrites the config.

The graph follows the GenAI DFlash 2 contract of tools/python/inkling-2-mini/dflash2_package_common.py (inputs
`aux_hidden_states`, `input_ids`, `inputs_embeds`, `qkv_row_map`, `block_row_index`, paged KV and sequence metadata;
outputs `draft_candidate_ids` [batch, 15, 16] and the candidate lattice `draft_scores` [batch, 15, 16, 16]) with the
Muse Glimmer specifics, matching dflash2_ref.py:
  - The drafter consumes raw token embeddings, while the target's embedding model emits RMS-normalized ones, so the
    block embeddings are scaled back by each token's RMS (a [vocab] FP32 table).
  - Candidate logits use the target's INT4 or INT8 LM head without its output multiplier and soft cap. The head is not
    duplicated: the drafter references the target's `lm_head.*` initializers in `model.onnx.data`, which GenAI loads
    once for both sessions (`shared_initializers`).
  - With `fused_drafter` (default), ShiftMixTransition nodes compute everything between two projections (convolutions,
    residual adds and norms) and one DraftCandidateScores everything behind the LM head.
  - fc and the attention / MLP projections are INT4 (block 32, MSE scales, SM80-prepacked MatMulNBits); the
    convolution kernel projections, the candidate selector and the norms stay BF16.

  python build_dflash2.py --package <target package> [--drafter /data/models/Muse-Glimmer-1.5-30B-assistant]

The `ubtree.onnx` of a UBTree drafter is usually added to an existing DFlash 2 package with build_ubtree_package.py.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx_graph import (
    BF16,
    F16,
    F32,
    I32,
    I64,
    MODEL,
    MS,
    RMS_EPS,
    DataWriter,
    Graph,
    open_checkpoint,
    resolve_block_size,
    save_model,
    write_new_text,
)
from quant_utils import prepack_sm80, quantize_int4_mse, sm80_prepack_supported, swiglu_block4_order
from safetensors import safe_open

DRAFTER = Path("/data/models/Muse-Glimmer-1.5-30B-assistant")
LM_HEAD_INITS = ("lm_head.qweight", "lm_head.scales")
TAPS = 2  # convolution width (conv_kernel_size)
# UBTree candidates per position: 32 accept as many tokens as the trained 64, with a smaller lattice for the Engine to
# copy and search each step.
UBTREE_CANDIDATE_K = 32
# A single request verifies its full draft tree only when it is expected to earn its 16-row cost (1.18x 8 rows on
# H200, Engine adaptive_tree_budget), else its best 7 nodes.
ADAPTIVE_TREE_BUDGET = 7
ADAPTIVE_TREE_COST_RATIO = 1.18
# Copies of earlier text join the draft tree where the last 12 tokens occurred before (Engine copy_min_match).
COPY_MIN_MATCH = 12
# On SM 12.0, NVFP4 targets verify 32 rows in 1.06x the time of 16 (NVFP4 terms as activations), so the tree has 31
# nodes. From 16K tokens on, the attention of the global layers costs more than the wider half of the tree earns.
NVFP4_TREE = {"tree_budget": 31, "tree_budget_long_context": 15, "adaptive_tree_budget": 0}
# For INT4 targets on SM 12.0 the smaller tree of ADAPTIVE_TREE_BUDGET does not pay: 8 rows cost as much as 16.
CONSUMER_INT4_TREE = {"adaptive_tree_budget": 0}


def shared_descriptor(tensor: onnx.TensorProto) -> dict:
    ext = {e.key: e.value for e in tensor.external_data}
    return {
        "name": tensor.name,
        "data_file": ext["location"],
        "offset": ext.get("offset", "0"),
        "length": ext["length"],
        "data_type": int(tensor.data_type),
        "shape": [int(d) for d in tensor.dims],
    }


def lm_head_tensors(package: Path) -> tuple[list[onnx.TensorProto], onnx.NodeProto]:
    """The initializers of the target's LM head (external data in model.onnx.data, but for a scalar) and its node: a
    MatMulNBits, or a MatMulBlockQuantizedFp4Weight with NVFP4 weights."""
    model = onnx.load(str(package / "model.onnx"), load_external_data=False)
    node = next((n for n in model.graph.node if len(n.input) > 1 and n.input[1] == "lm_head.qweight"), None)
    if node is None or "aux_hidden_states" not in {o.name for o in model.graph.output}:
        raise ValueError(f"{package}/model.onnx needs a quantized LM head and an aux_hidden_states output")
    names = list(node.input[1:])
    inits = {t.name: t for t in model.graph.initializer if t.name in names}
    if node.op_type == "MatMulNBits":
        bits = next(a.i for a in node.attribute if a.name == "bits")
        if names != list(LM_HEAD_INITS) or bits not in (4, 8) or inits[names[1]].data_type not in (F16, BF16):
            raise ValueError("the target needs an INT4 or INT8 MatMulNBits LM head with FP16 or BF16 scales")
    elif node.op_type != "MatMulBlockQuantizedFp4Weight":
        raise ValueError(f"unsupported LM head {node.op_type}")
    return [inits[n] for n in names], node


def check_ubtree_selector(sel: dict) -> None:
    """The UBTree selector form the export implements (the Muse Glimmer UBTree drafter's)."""
    expected = {
        "architecture": "cp",
        "unary_logits": "raw_lm_head",
        "depth_conditioning": "unary_correction_two_scale",
        "hidden_projection_type": "shared",
    }
    for key, value in expected.items():
        if sel.get(key) != value:
            raise ValueError(f"unsupported UBTree selector: {key}={sel.get(key)!r} (expected {value!r})")
    if not sel.get("adds_unary_logits", False):
        raise ValueError("unsupported UBTree selector: adds_unary_logits must be true")


def ubtree_factor_tables(drafter: Path, w: dict, model_dir: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Predecessor / successor factor tables [vocab, rank] (BF16) of the UBTree selector.

    They are a function of the drafter weights and the target's raw input embedding: each is its free codebook plus a
    SiLU MLP of the embedding row. The drafter package's `ubtree_factor_tables.safetensors` stores them; without it they
    are materialized here the way the reference harness does at load time."""
    path = drafter / "ubtree_factor_tables.safetensors"
    if path.exists():
        with safe_open(str(path), framework="pt") as f:
            return (
                f.get_tensor("predecessor_table").to(torch.bfloat16),
                f.get_tensor("successor_table").to(torch.bfloat16),
            )
    embedding = open_checkpoint(model_dir).get("model.language_model.embed_tokens.weight")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    prefix = "bigram_selector.tied_token_factorizer"
    tables = []
    for role in ("predecessor", "successor"):
        w_in = w[f"{prefix}.{role}_mlp.input_projection.weight"].to(device, torch.bfloat16)
        w_out = w[f"{prefix}.{role}_mlp.output_projection.weight"].to(device, torch.bfloat16)
        codebook = w[f"{prefix}.{role}_codebook"].to(torch.bfloat16)
        rows = []
        with torch.inference_mode():
            for s in range(0, embedding.shape[0], 4096):
                e = embedding[s : s + 4096].to(device, torch.bfloat16)
                rows.append(
                    (codebook[s : s + 4096].to(device) + torch.nn.functional.silu(e @ w_in.t()) @ w_out.t()).cpu()
                )
        tables.append(torch.cat(rows).contiguous())
    return tables[0], tables[1]


def ubtree_depth_scales(w: dict, n_spec: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-position unary (alpha) and correction (lambda) scales, FP32 [n_spec]; positions past the trained ones reuse
    the last trained scales."""
    scales = []
    for name in ("unary_log_scale", "correction_log_scale"):
        s = w[f"bigram_selector.depth_conditioner.{name}"].float().exp()
        if s.numel() < n_spec:
            s = torch.cat([s, s[-1:].expand(n_spec - s.numel())])
        scales.append(s[:n_spec].contiguous())
    return scales[0], scales[1]


def ubtree_tree_defaults(sel: dict, num_draft_tokens: int) -> dict:
    """The GenAI tree settings of a UBTree drafter: the beam width and sampled-tree tail temperature of the largest
    trained profile within the Engine's 31 tree nodes, for a tree of `num_draft_tokens` nodes (the 16 verify rows of a
    15-draft block keep the target's projections on the INT4 tensor-core GEMV; 31 nodes accept about 15% more tokens
    per step but run the 32-row step through the CUTLASS GEMM at about 1.5x the step time)."""
    profiles = list(sel.get("inference_profiles", {}).values())
    profiles.append({"tree_budget": sel["tree_budget"], "tree_supertree_width": sel["tree_supertree_width"]})
    fitting = [p for p in profiles if int(p["tree_budget"]) <= 31]
    best = max(fitting, key=lambda p: int(p["tree_budget"])) if fitting else profiles[-1]
    defaults = {
        "tree_budget": min(31, num_draft_tokens),
        "supertree_width": int(best["tree_supertree_width"]),
        "tree_depth_bonus": float(sel.get("tree_depth_bonus", 0.0)),
    }
    tail = best.get("tail_temperature", sel.get("tail_temperature"))
    if tail is not None and float(tail) != 1.0:
        defaults["tree_tail_temperature"] = float(tail)
    return defaults


def build_dflash2(
    package: Path,
    drafter: Path = DRAFTER,
    model_dir: Path = MODEL,
    paged_block_size: int = 128,
    candidate_k: int | None = None,
) -> dict:
    """Exports the drafter. A UBTree checkpoint (`dflash_config.bigram_selector`) gets its selector instead of the
    DFlash 2 one and is written as `ubtree.onnx`; `candidate_k` sets its candidates per position (default
    UBTREE_CANDIDATE_K, at most the trained number)."""
    t0 = time.time()
    cfg = json.loads((drafter / "config.json").read_text())
    d = cfg["dflash_config"]
    hidden, inter = int(cfg["hidden_size"]), int(cfg["intermediate_size"])
    num_layers, heads, kv_heads, head = (
        int(cfg[k]) for k in ("num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim")
    )
    eps = float(cfg["rms_norm_eps"])
    window = int(cfg["sliding_window"]) if cfg.get("use_sliding_window") else -1
    ubtree = d.get("bigram_selector")
    if ubtree is not None:
        check_ubtree_selector(ubtree)
        trained_k = int(ubtree["candidate_k"])
        top_k = int(candidate_k or min(UBTREE_CANDIDATE_K, trained_k))
        if not 1 <= top_k <= trained_k:
            raise ValueError(f"candidate_k must be in [1, {trained_k}] (the drafter's trained candidates)")
        block, rank = int(d["block_size"]), int(ubtree["rank"])
    else:
        if candidate_k is not None:
            raise ValueError("candidate_k applies to a UBTree drafter only")
        block, top_k, rank = int(d["block_size"]), int(d["selector_top_k"]), int(d["selector_rank"])
    onnx_name = "ubtree.onnx" if ubtree is not None else "dflash2.onnx"
    n_spec = block - 1
    group_size = int(d["conv_group_size"])
    num_groups = hidden // group_size
    if int(d["conv_kernel_size"]) != TAPS or cfg.get("is_causal", False):
        raise ValueError("expected a non-causal DFlash 2 drafter with conv_kernel_size 2")
    target_layer_ids = [int(x) for x in d["target_layer_ids"]]
    recipe = json.loads((package / "build_recipe.json").read_text())["recipe"]
    if list(recipe.get("aux_layers", [])) != target_layer_ids:
        raise ValueError(
            f"target aux_layers {recipe.get('aux_layers')} != drafter target_layer_ids "
            f"{target_layer_ids}; rebuild the target with --dflash2"
        )
    head_inits, head_node = lm_head_tensors(package)
    fused = bool(recipe.get("fused_drafter", False)) and ubtree is not None

    w = {}
    with safe_open(str(drafter / "model.safetensors"), framework="pt") as f:
        for k in f.keys():  # noqa: SIM118
            w[k] = f.get_tensor(k)

    writer = DataWriter(package / f"{onnx_name}.data")
    g = Graph(writer)
    g.initializers.extend(head_inits)
    stats = {"int4": 0, "bf16": 0}

    def bf16_init(name: str, t: torch.Tensor) -> str:
        stats["bf16"] += t.numel() * 2
        return g.init(name, t.to(torch.bfloat16).contiguous())

    def linear(x: str, weight: torch.Tensor, name: str, quantize: bool = True, activation: str = "") -> str:
        n, k = weight.shape
        if quantize and sm80_prepack_supported(n, k, 4, 32):
            packed, scales = quantize_int4_mse(weight)
            qw = g.init(f"{name}.qweight", prepack_sm80(packed, n, k, 4))
            sc = g.init(f"{name}.scales", scales.reshape(-1))
            stats["int4"] += packed.numel() + scales.numel() * 2
            return g.op(
                "MatMulNBits",
                [x, qw, sc],
                f"/dflash2/{name}/MatMulNBits",
                domain=MS,
                K=k,
                N=n,
                bits=4,
                block_size=32,
                accuracy_level=0,
                weight_prepacked=1,
                **({"activation": activation} if activation else {}),
            )
        if activation:
            raise ValueError(f"{name}: activation={activation} needs an INT4 MatMulNBits")
        return g.op("MatMul", [x, bf16_init(f"{name}.weight_t", weight.t())], f"/dflash2/{name}/MatMul")

    def rms(x: str, weight: torch.Tensor, name: str) -> str:
        return g.op(
            "SimplifiedLayerNormalization",
            [x, bf16_init(f"{name}.weight", weight)],
            f"/dflash2/{name}",
            axis=-1,
            epsilon=eps,
            stash_type=1,
        )

    def skip_rms(residual: str, update: str, weight: torch.Tensor, name: str) -> tuple[str, str]:
        y, s = f"/dflash2/{name}/output_0", f"/dflash2/{name}/sum"
        g.op(
            "SkipSimplifiedLayerNormalization",
            [residual, update, bf16_init(f"{name}.weight", weight)],
            f"/dflash2/{name}",
            domain=MS,
            epsilon=eps,
            outputs=[y, "", "", s],
        )
        return y, s

    for name, dtype, shape in (
        ("aux_hidden_states", BF16, ["num_ctx", hidden * len(target_layer_ids)]),
        ("input_ids", I64, ["num_block"]),
        ("qkv_row_map", I32, ["num_tokens"]),
        ("block_row_index", I32, ["num_block"]),
        ("cumulative_sequence_lengths", I32, ["batch_size_plus_1"]),
        ("past_sequence_lengths", I32, ["batch_size"]),
        ("block_table", I32, ["batch_size", "max_num_blocks"]),
        ("inputs_embeds", BF16, ["num_block", hidden]),
        ("attention_metadata", I32, [3]),
    ):
        g.input(name, dtype, shape)

    # RoPE tables, rotate-half layout [positions, head / 2].
    inv = 1.0 / (float(cfg["rope_parameters"]["rope_theta"]) ** (torch.arange(0, head, 2, dtype=torch.float64) / head))
    ang = torch.outer(torch.arange(int(recipe["context_length"]) + block, dtype=torch.float64), inv)
    cos, sin = bf16_init("dflash2.cos_cache", ang.cos()), bf16_init("dflash2.sin_cache", ang.sin())

    # Context: target taps -> fc -> hidden_norm, shared by every layer.
    ctx = rms(linear("aux_hidden_states", w["fc.weight"], "fc"), w["hidden_norm.weight"], "hidden_norm")

    # Block embeddings: the target's normalized rows times each token's RMS give the raw embeddings.
    raw = open_checkpoint(model_dir).get("model.language_model.embed_tokens.weight")
    token_rms = torch.cat(
        [raw[s : s + 16384].float().pow(2).mean(-1).add(RMS_EPS).sqrt() for s in range(0, raw.shape[0], 16384)]
    )
    rms_rows = g.op("Gather", [g.init("dflash2.embedding_rms", token_rms), "input_ids"], "/dflash2/embed/rms")
    emb = g.op(
        "Mul",
        [
            g.op("Cast", ["inputs_embeds"], "/dflash2/embed/f32", to=F32),
            g.op("Unsqueeze", [rms_rows, g.const([-1])], "/dflash2/embed/rms_col"),
        ],
        "/dflash2/embed/raw",
    )
    emb = g.op("Cast", [emb], "/dflash2/embed/bf16", to=BF16)

    if not fused:
        # Block geometry: rows are whole blocks, so everything follows from the block count (shape arithmetic on the CPU).
        # The convolution's second tap is masked at each block's first row, which leaves its state unread: all blocks and
        # layers share one zero state.
        rows = g.op("Gather", [g.op("Shape", [emb], "/dflash2/conv/shape"), g.const(0)], "/dflash2/conv/rows")
        end = g.op("Add", [rows, g.const(1)], "/dflash2/conv/end")
        offsets = g.op(
            "Cast",
            [g.op("Range", [g.const(0), end, g.const(block)], "/dflash2/conv/offsets64")],
            "/dflash2/conv/offsets",
            to=I32,
        )
        blocks = g.op("Div", [rows, g.const(block)], "/dflash2/conv/blocks")
        blocks = g.op("Unsqueeze", [blocks, g.const([0])], "/dflash2/conv/blocks_1d")
        block_mask = np.ones((block, 1), dtype=np.float32)
        block_mask[0] = 0
        shift_mask = g.op(
            "Tile",
            [
                g.const(block_mask, BF16),
                g.op("Concat", [blocks, g.const([1])], "/dflash2/conv/mask_repeats", axis=0),
            ],
            "/dflash2/conv/mask",
        )
        zero_state = g.op(
            "ConstantOfShape",
            [g.op("Concat", [blocks, g.const([hidden, 1])], "/dflash2/conv/state_shape", axis=0)],
            "/dflash2/conv/state",
            value=onnx.helper.make_tensor("value", BF16, [1], [0.0]),
        )

    def conv_deltas(x: str, weight: torch.Tensor, name: str) -> str:
        proj = linear(x, weight, f"{name}.kernel_projection", quantize=False)
        return g.op("Reshape", [proj, g.const([-1, 2 * TAPS, num_groups])], f"/dflash2/{name}/deltas")

    def conv(x: str, deltas: str, delta_offset: int, base: torch.Tensor, name: str) -> str:
        kernel = bf16_init(f"{name}.base_kernel", base.reshape(TAPS, hidden).flip(0).t().unsqueeze(1))
        out = [f"/dflash2/{name}/output_0", f"/dflash2/{name}/final_state"]
        g.op(
            "VarlenCausalConvWithState",
            [x, kernel, offsets, "", zero_state, "", deltas, shift_mask],
            f"/dflash2/{name}/VarlenCausalConvWithState",
            domain=MS,
            activation="none",
            group_size=group_size,
            delta_offset=delta_offset,
            outputs=out,
        )
        return out[0]

    def transition(h: str, residual: str | None, finish: str, norm: str, conv_name: str | None) -> tuple[str, str, str]:
        """ShiftMixTransition: finish convolution of the last projection, residual add, norm and, with conv_name, the
        prepare convolution of the next one. Returns (input of the next projection, residual, finish factors)."""
        name = f"/dflash2/{conv_name or norm}/ShiftMixTransition"
        inputs = ["", "", h] if residual is None else [h, finish, residual]
        inputs.append(bf16_init(f"{norm}.weight", w[f"{norm}.weight"]))
        outputs = [f"{name}/output_0"]
        if conv_name:
            inputs.append(bf16_init(f"{conv_name}.mix_weight", w[f"{conv_name}.kernel_projection.weight"].t()))
            base = w[f"{conv_name}.base_kernel"].reshape(1, 1, 2 * TAPS, num_groups, group_size)
            inputs.append(bf16_init(f"{conv_name}.base_mix", base))
            outputs += [f"{name}/residual", f"{name}/finish"]
        g.op("ShiftMixTransition", inputs, name, domain=MS, epsilon=eps, block_length=block, outputs=outputs)
        return outputs[0], outputs[1] if conv_name else "", outputs[2] if conv_name else ""

    h, residual, finish = emb, None, ""
    for i in range(num_layers):
        p = f"layers.{i}"
        if fused:
            x, new_residual, finish = transition(h, residual, finish, f"{p}.input_layernorm", f"{p}.attention_conv")
            residual = h if residual is None else new_residual
        elif residual is None:
            x, residual = rms(h, w[f"{p}.input_layernorm.weight"], f"{p}.input_layernorm"), h
        else:
            x, residual = skip_rms(residual, h, w[f"{p}.input_layernorm.weight"], f"{p}.input_layernorm")
        if not fused:
            a_delta = conv_deltas(x, w[f"{p}.attention_conv.kernel_projection.weight"], f"{p}.attention_conv")
            x = conv(x, a_delta, 0, w[f"{p}.attention_conv.base_kernel"][0], f"{p}.attention_conv.prepare")
        # One projection over the block rows and the context rows; qkv_row_map orders them per request (context,
        # then block) for PagedAttention, and block_row_index picks the block rows of its output.
        qkv_rows = g.op("Concat", [x, ctx], f"/dflash2/{p}/qkv_rows", axis=0)
        wqkv = torch.cat([w[f"{p}.self_attn.{n}_proj.weight"] for n in ("q", "k", "v")])
        qkv = g.op(
            "Gather",
            [linear(qkv_rows, wqkv, f"{p}.self_attn.qkv_proj"), "qkv_row_map"],
            f"/dflash2/{p}/qkv_gather",
            axis=0,
        )
        attn, _, _ = g.op(
            "PagedAttention",
            [
                qkv,
                "",
                "",
                f"past_key_values.{i}.key",
                f"past_key_values.{i}.value",
                "cumulative_sequence_lengths",
                "past_sequence_lengths",
                "block_table",
                cos,
                sin,
                "",
                "",
                bf16_init(f"{p}.self_attn.q_norm.weight", w[f"{p}.self_attn.q_norm.weight"]),
                bf16_init(f"{p}.self_attn.k_norm.weight", w[f"{p}.self_attn.k_norm.weight"]),
                "",
                "",
                "attention_metadata",
            ],
            f"/dflash2/{p}/PagedAttention",
            domain=MS,
            num_heads=heads,
            kv_num_heads=kv_heads,
            local_window_size=window,
            is_causal=0,
            do_rotary=1,
            rotary_interleaved=0,
            qk_norm_epsilon=eps,
            outputs=[f"/dflash2/{p}/attn_out", f"present.{i}.key", f"present.{i}.value"],
        )
        attn = g.op("Gather", [attn, "block_row_index"], f"/dflash2/{p}/block_rows", axis=0)
        attn = linear(attn, w[f"{p}.self_attn.o_proj.weight"], f"{p}.self_attn.o_proj")
        if fused:
            y, residual, finish = transition(attn, residual, finish, f"{p}.post_attention_layernorm", f"{p}.mlp_conv")
        else:
            attn = conv(attn, a_delta, TAPS, w[f"{p}.attention_conv.base_kernel"][1], f"{p}.attention_conv.finish")
            y, residual = skip_rms(
                residual, attn, w[f"{p}.post_attention_layernorm.weight"], f"{p}.post_attention_layernorm"
            )
            m_delta = conv_deltas(y, w[f"{p}.mlp_conv.kernel_projection.weight"], f"{p}.mlp_conv")
            y = conv(y, m_delta, 0, w[f"{p}.mlp_conv.base_kernel"][0], f"{p}.mlp_conv.prepare")
        wgu = torch.cat([w[f"{p}.mlp.gate_proj.weight"], w[f"{p}.mlp.up_proj.weight"]])
        if recipe.get("fused_swiglu", False):
            act = linear(y, wgu[swiglu_block4_order(wgu.shape[0])], f"{p}.mlp.gate_up", activation="swiglu")
        else:
            gu = linear(y, wgu, f"{p}.mlp.gate_up")
            act = g.op("SwiGLU", [gu], f"/dflash2/{p}/SwiGLU", domain=MS)
        h = linear(act, w[f"{p}.mlp.down_proj.weight"], f"{p}.mlp.down_proj")
        if not fused:
            h = conv(h, m_delta, TAPS, w[f"{p}.mlp_conv.base_kernel"][1], f"{p}.mlp_conv.finish")
    if fused:
        final, _, _ = transition(h, residual, finish, "norm", None)
    else:
        final, _ = skip_rms(residual, h, w["norm.weight"], "norm")

    # The 15 mask rows of each block -> raw logits of the shared LM head -> top-16 candidates.
    sel = g.op(
        "Reshape",
        [
            g.op(
                "Slice",
                [
                    g.op("Reshape", [final, g.const([-1, block, hidden])], "/dflash2/sel/blocks"),
                    g.const([1]),
                    g.const([block]),
                    g.const([1]),
                ],
                "/dflash2/sel/mask_rows",
            ),
            g.const([-1, hidden]),
        ],
        "/dflash2/sel/rows",
    )
    # The LM head's node of the target over these rows. MatMulNBits takes activations of its scales' type; an NVFP4 head
    # takes FP16 for finer logits.
    head_type = head_inits[1].data_type if head_node.op_type == "MatMulNBits" else F16
    head_rows = g.op("Cast", [sel], "/dflash2/lm_head/cast", to=head_type)
    logits = g.op(
        head_node.op_type,
        [head_rows, *(t.name for t in head_inits)],
        f"/dflash2/lm_head/{head_node.op_type}",
        domain=MS,
        **{a.name: onnx.helper.get_attribute_value(a) for a in head_node.attribute},
    )
    if fused:
        # The type of the logits throughout. ONNX Runtime runs the producers of a node beginning with the last one, so the
        # projection overlaps the kernels in front of the LM head.
        dtype = {F16: torch.float16, BF16: torch.bfloat16}[head_type]
        pred_table, succ_table = (t.to(dtype) for t in ubtree_factor_tables(drafter, w, model_dir))
        alpha, lam = ubtree_depth_scales(w, n_spec)
        projection = w["bigram_selector.hidden_projection.weight"].t().contiguous().to(dtype)
        stats["bf16"] += (pred_table.numel() + succ_table.numel() + projection.numel()) * 2
        projection = g.init("bigram_selector.hidden_projection.weight_t", projection)
        hp = g.op("MatMul", [head_rows, projection], "/dflash2/bigram_selector.hidden_projection/MatMul")
        g.op(
            "DraftCandidateScores",
            [
                logits,
                hp,
                "input_ids",
                g.init("bigram_selector.predecessor_table", pred_table),
                g.init("bigram_selector.successor_table", succ_table),
                g.init("bigram_selector.unary_scale", alpha),
                g.init("bigram_selector.correction_scale", lam),
            ],
            "/ubtree/selector/DraftCandidateScores",
            domain=MS,
            top_k=top_k,
            outputs=["draft_candidate_ids", "draft_scores"],
        )
    else:
        # TopK takes the FP16 logits as they are. ONNX Runtime has no BF16 TopK in this opset (it starts at 24).
        if head_type == BF16:
            logits = g.op("Cast", [logits], "/dflash2/lm_head/f32", to=F32)
        unary, cand = g.op("TopK", [logits, g.const([top_k])], "/dflash2/topk", n_out=2, axis=-1, largest=1, sorted=1)
        if head_type != BF16:
            unary = g.op("Cast", [unary], "/dflash2/topk/f32", to=F32)
        cand = g.op("Reshape", [cand, g.const([-1, n_spec, top_k])], "/dflash2/topk/cand")
        unary = g.op("Reshape", [unary, g.const([-1, n_spec, 1, top_k])], "/dflash2/topk/unary")

        # Candidate selector over the candidates of consecutive positions; position 0 transitions from the anchor.
        selector = "bigram_selector" if ubtree is not None else "candidate_selector"
        hp = linear(sel, w[f"{selector}.hidden_projection.weight"], f"{selector}.hidden_projection", quantize=False)
        anchor = g.op(
            "Slice",
            [
                g.op("Reshape", ["input_ids", g.const([-1, block])], "/dflash2/selector/ids"),
                g.const([0]),
                g.const([1]),
                g.const([1]),
            ],
            "/dflash2/selector/anchor",
        )
        anchor = g.op(
            "Tile",
            [g.op("Reshape", [anchor, g.const([-1, 1, 1])], "/dflash2/selector/anchor3"), g.const([1, 1, top_k])],
            "/dflash2/selector/anchor_tile",
        )
        prev = g.op(
            "Concat",
            [
                anchor,
                g.op("Slice", [cand, g.const([0]), g.const([n_spec - 1]), g.const([1])], "/dflash2/selector/prev_tail"),
            ],
            "/dflash2/selector/prev",
            axis=1,
        )
        if ubtree is None:
            # score(prev -> candidate) = unary[candidate] + (pred[prev] * proj(h)) . succ[candidate].
            hp = g.op("Reshape", [hp, g.const([-1, n_spec, 1, rank])], "/dflash2/selector/hp")
            pred = g.op(
                "Gather",
                [
                    bf16_init("candidate_selector.predecessor_codebook", w["candidate_selector.predecessor_codebook"]),
                    prev,
                ],
                "/dflash2/selector/pred",
            )
            succ = g.op(
                "Gather",
                [bf16_init("candidate_selector.successor_codebook", w["candidate_selector.successor_codebook"]), cand],
                "/dflash2/selector/succ",
            )
            pair = g.op(
                "MatMul",
                [
                    g.op("Mul", [pred, hp], "/dflash2/selector/pw"),
                    g.op("Transpose", [succ], "/dflash2/selector/succ_t", perm=[0, 1, 3, 2]),
                ],
                "/dflash2/selector/pair",
            )
            pair = g.op("Cast", [pair], "/dflash2/selector/pair_f32", to=F32)
            g.op("Add", [pair, unary], "/dflash2/selector/scores", outputs=["draft_scores"])
        else:
            # UBTree: score_d(prev -> candidate) = alpha_d * unary[candidate] + lambda_d * (pred[prev] * proj(h)) .
            # succ[candidate], with the factor tables materialized over the vocabulary and the pairing in FP32 (the
            # reference harness's precision). The Engine normalizes each predecessor's row.
            pred_table, succ_table = ubtree_factor_tables(drafter, w, model_dir)
            stats["bf16"] += (pred_table.numel() + succ_table.numel()) * 2
            alpha, lam = ubtree_depth_scales(w, n_spec)
            hp = g.op(
                "Reshape",
                [g.op("Cast", [hp], "/ubtree/selector/hp_f32", to=F32), g.const([-1, n_spec, 1, rank])],
                "/ubtree/selector/hp",
            )
            pred = g.op(
                "Cast",
                [
                    g.op(
                        "Gather",
                        [g.init("bigram_selector.predecessor_table", pred_table), prev],
                        "/ubtree/selector/pred",
                    )
                ],
                "/ubtree/selector/pred_f32",
                to=F32,
            )
            succ = g.op(
                "Cast",
                [
                    g.op(
                        "Gather", [g.init("bigram_selector.successor_table", succ_table), cand], "/ubtree/selector/succ"
                    )
                ],
                "/ubtree/selector/succ_f32",
                to=F32,
            )
            pair = g.op(
                "MatMul",
                [
                    g.op("Mul", [pred, hp], "/ubtree/selector/pw"),
                    g.op("Transpose", [succ], "/ubtree/selector/succ_t", perm=[0, 1, 3, 2]),
                ],
                "/ubtree/selector/pair",
            )
            g.op(
                "Add",
                [
                    g.op(
                        "Mul",
                        [pair, g.init("bigram_selector.correction_scale", lam.reshape(n_spec, 1, 1))],
                        "/ubtree/selector/corr",
                    ),
                    g.op(
                        "Mul",
                        [unary, g.init("bigram_selector.unary_scale", alpha.reshape(n_spec, 1, 1))],
                        "/ubtree/selector/unary",
                    ),
                ],
                "/ubtree/selector/scores",
                outputs=["draft_scores"],
            )
        g.op("Cast", [cand], "/dflash2/selector/cand_i32", to=I32, outputs=["draft_candidate_ids"])
    g.output("draft_candidate_ids", I32, ["batch_size", n_spec, top_k])
    g.output("draft_scores", F32, ["batch_size", n_spec, top_k, top_k])
    for i in range(num_layers):
        for kind in ("key", "value"):
            shape = ["num_blocks", paged_block_size, kv_heads, head]  # the Engine's paged block size
            g.input(f"past_key_values.{i}.{kind}", BF16, shape)
            g.output(f"present.{i}.{kind}", BF16, shape)
    save_model(g, package / onnx_name, "muse_glimmer_ubtree" if ubtree is not None else "muse_glimmer_dflash2")
    writer.close()
    print(
        f"{onnx_name}: INT4 {stats['int4'] / 2**30:.3f} GiB, BF16 {stats['bf16'] / 2**30:.3f} GiB, "
        f"built in {time.time() - t0:.0f}s"
    )
    info = {
        "filename": onnx_name,
        "num_hidden_layers": num_layers,
        "num_key_value_heads": kv_heads,
        "head_size": head,
        "block_size": block,
        "num_draft_tokens": n_spec,
        "selector_top_k": top_k,
        "mask_token_id": int(d["mask_token_id"]),
        "sliding_window": window,
        "target_layer_ids": target_layer_ids,
        "intermediate_size": inter,
        "shared_initializers": [shared_descriptor(t) for t in head_inits if t.external_data],
    }
    if ubtree is not None:
        info["ubtree"] = ubtree_tree_defaults(ubtree, n_spec)
    return info


def reserved_target_blocks(
    info: dict, max_batch_size: int, paged_block_size: int, target_bytes_per_block: int, hidden_size: int
) -> int:
    """Target paged blocks that GenAI carves out of engine.dynamic_batching.num_blocks for the drafter.

    An explicit num_blocks is a memory budget shared with the drafter's windowed BF16 ring (window plus two query
    blocks, rounded up to paged blocks, plus one block per request) and its embedding staging rows (three BF16 copies
    of one query block per request); see Dflash2Drafter::PoolBlocks, PoolBytes and EmbeddingReservedBytes and
    ResolveConfiguredPagedBlockCount in onnxruntime-genai. A package that promises the full context per request adds
    these blocks to its num_blocks.
    """
    if info["sliding_window"] <= 0:
        # A full-attention drafter is billed per target block instead (Dflash2Drafter::BytesPerBlock and
        # FullAttentionReservedBytes), which this formula does not model.
        raise NotImplementedError("num_blocks reservation is implemented for a sliding-window drafter only")
    ring_blocks = math.ceil((info["sliding_window"] + 2 * info["block_size"]) / paged_block_size) + 1
    drafter_bytes_per_block = (
        2 * info["num_hidden_layers"] * paged_block_size * info["num_key_value_heads"] * info["head_size"] * 2
    )
    per_request = ring_blocks * drafter_bytes_per_block + 3 * info["block_size"] * hidden_size * 2
    return math.ceil(max_batch_size * per_request / target_bytes_per_block)


def tree_settings(info: dict, tree: bool) -> dict:
    """The draft-tree settings of `model.dflash2` (GenAI UBTree runtime): a UBTree drafter's trained ones, with `tree`
    a DFlash 2 drafter's, else none (linear drafts); build_ubtree_package.py records overrides in `tree_overrides`."""
    if "ubtree" in info:
        settings = dict(info["ubtree"])
    elif tree:
        # DFlash 2's raw-logit lattice is overconfident: its edge scores are flattened by 1.5 before the search, which
        # spends more of the 15 nodes on siblings near the root.
        settings = {"tree_budget": info["num_draft_tokens"], "tree_temperature": 1.5}
    else:
        return {}
    settings.setdefault("copy_min_match", COPY_MIN_MATCH)
    settings.update(info.get("tree_overrides", {}))
    adaptive = settings.pop("adaptive_tree_budget", ADAPTIVE_TREE_BUDGET)
    if 0 < adaptive < settings["tree_budget"]:
        settings["adaptive_tree_budget"] = adaptive
        settings["adaptive_tree_cost_ratio"] = ADAPTIVE_TREE_COST_RATIO
    return settings


def check_tree_rows(tree_budget: int, max_verify_rows: int) -> None:
    """Rejects a tree that max_verify_rows cuts even for a single request: a round verifies the tree's nodes and their
    anchor."""
    if 0 < max_verify_rows <= tree_budget:
        raise ValueError(
            f"a tree of {tree_budget} nodes needs {tree_budget + 1} verify rows, but max_verify_rows is "
            f"{max_verify_rows}: use --max-verify-rows {tree_budget + 1} (0: no limit) or a smaller --tree-budget"
        )


def dflash2_config(info: dict, session_options: dict, tree: bool = False, max_verify_rows: int = 16) -> dict:
    """The `model.dflash2` section of genai_config.json."""
    settings = tree_settings(info, tree)
    check_tree_rows(settings.get("tree_budget", 0), max_verify_rows)
    return {
        "filename": info.get("filename", "dflash2.onnx"),
        "session_options": session_options,
        **{
            k: info[k]
            for k in (
                "num_hidden_layers",
                "num_key_value_heads",
                "head_size",
                "block_size",
                "num_draft_tokens",
                "selector_top_k",
                "mask_token_id",
                "sliding_window",
            )
        },
        "main_aux_hidden_states": "aux_hidden_states",
        # Concurrent requests share the verify rows of a step: with the default 16, 2 requests draft 7 tokens each and 4
        # draft 3, which keeps the target's projections on the M <= 16 GEMV instead of a GEMM. A drafting request costs
        # a whole query block however few of its drafts the step can verify, so above 5 requests (one draft each) nobody
        # drafts and the drafter only ingests context (context_only_steps; needs ONNX Runtime's
        # VarlenCausalConvWithState with an empty batch). H200, conversation / structured / prose prompts: 557 / 735 /
        # 1,051 / 1,573 tok/s at 2 / 4 / 8 / 16 requests (target only: 312 / 597 / 1,102 / 1,648), against 456 / 489 /
        # 671 / 725 with 15 drafts each. The context pass is what is left at 8 and 16 (5% to 7% of a decode step).
        "max_verify_rows": max_verify_rows,
        "max_drafting_requests": 5,
        "context_only_steps": True,
        # Draft-tree verification: see Recipe.tree in build_package.py.
        **settings,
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
        "aux_hidden_state_layers": info["target_layer_ids"],
        "shared_initializers": info["shared_initializers"],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--package", type=Path, required=True, help="target package built with --dflash2")
    ap.add_argument("--drafter", type=Path, default=DRAFTER)
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument(
        "--block-size", type=int, default=None, help="the target's engine paged block size (default: the package's)"
    )
    ap.add_argument(
        "--candidate-k", type=int, default=None, help=f"UBTree: candidates per position (default {UBTREE_CANDIDATE_K})"
    )
    args = ap.parse_args()
    block_size = resolve_block_size(args.package, args.block_size)
    path = args.package / "build_recipe.json"
    saved = json.loads(path.read_text())
    is_ubtree = "bigram_selector" in json.loads((args.drafter / "config.json").read_text())["dflash_config"]
    if is_ubtree and not saved["recipe"].get("tree"):
        raise ValueError("a UBTree drafter needs a target with tree_parent_ids: use build_ubtree_package.py")
    info = build_dflash2(args.package, args.drafter, args.model, block_size, args.candidate_k)
    saved["dflash2"] = info
    saved["block_size"] = block_size
    write_new_text(path, json.dumps(saved, indent=2))
    print("run build_package.py --config-only to refresh genai_config.json")


if __name__ == "__main__":
    main()
