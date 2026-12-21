# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Export the Muse Glimmer 1.5 DFlash-2 drafter (meta-models/Muse-Glimmer-1.5-30B-assistant) into a target package.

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
  - fc and the attention / MLP projections are INT4 (block 32, MSE scales, SM80-prepacked MatMulNBits); the
    convolution kernel projections, the candidate selector and the norms stay BF16.

  python build_dflash2.py --package <target package> [--drafter /data/models/Muse-Glimmer-1.5-30B-assistant]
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


def lm_head_tensors(package: Path) -> tuple[list[onnx.TensorProto], dict]:
    """The target's LM head initializers (external data in model.onnx.data) and its MatMulNBits attributes."""
    model = onnx.load(str(package / "model.onnx"), load_external_data=False)
    inits = {t.name: t for t in model.graph.initializer if t.name in LM_HEAD_INITS}
    if set(inits) != set(LM_HEAD_INITS):
        raise ValueError(f"{package}/model.onnx has no {LM_HEAD_INITS} (the LM head must be MatMulNBits)")
    node = next(n for n in model.graph.node if n.op_type == "MatMulNBits" and n.input[1] == "lm_head.qweight")
    attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
    if attrs.get("bits") not in (4, 8) or "aux_hidden_states" not in {o.name for o in model.graph.output}:
        raise ValueError("the target needs an INT4 or INT8 MatMulNBits LM head and an aux_hidden_states output")
    if inits["lm_head.scales"].data_type not in (F16, BF16):
        raise ValueError("the target's LM head scales must be FP16 or BF16")
    return [inits[n] for n in LM_HEAD_INITS], attrs


def build_dflash2(package: Path, drafter: Path = DRAFTER, model_dir: Path = MODEL, paged_block_size: int = 128) -> dict:
    t0 = time.time()
    cfg = json.loads((drafter / "config.json").read_text())
    d = cfg["dflash_config"]
    hidden, inter = int(cfg["hidden_size"]), int(cfg["intermediate_size"])
    num_layers, heads, kv_heads, head = (
        int(cfg[k]) for k in ("num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim")
    )
    eps = float(cfg["rms_norm_eps"])
    window = int(cfg["sliding_window"]) if cfg.get("use_sliding_window") else -1
    block, top_k, rank = int(d["block_size"]), int(d["selector_top_k"]), int(d["selector_rank"])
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
    head_inits, head_attrs = lm_head_tensors(package)

    w = {}
    with safe_open(str(drafter / "model.safetensors"), framework="pt") as f:
        for k in f.keys():  # noqa: SIM118
            w[k] = f.get_tensor(k)

    writer = DataWriter(package / "dflash2.onnx.data")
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

    # Block geometry: rows are whole blocks; the convolution's second tap is masked at each block's first row.
    rows = g.op("Gather", [g.op("Shape", [emb], "/dflash2/conv/shape"), g.const(0)], "/dflash2/conv/rows")
    pos_in_block = g.op(
        "Mod",
        [g.op("Range", [g.const(0), rows, g.const(1)], "/dflash2/conv/range"), g.const(block)],
        "/dflash2/conv/mod",
    )
    shift_mask = g.op(
        "Reshape",
        [
            g.op(
                "Cast",
                [g.op("Greater", [pos_in_block, g.const(0)], "/dflash2/conv/gt")],
                "/dflash2/conv/mask_cast",
                to=BF16,
            ),
            g.const([-1, 1]),
        ],
        "/dflash2/conv/mask",
    )
    starts = g.op("Range", [g.const(0), rows, g.const(block)], "/dflash2/conv/starts")
    ends = g.op(
        "Slice",
        [
            g.op(
                "Range",
                [g.const(0), g.op("Add", [rows, g.const(1)], "/dflash2/conv/end"), g.const(1)],
                "/dflash2/conv/all",
            ),
            g.const([-1]),
            g.const([np.iinfo(np.int64).max]),
            g.const([0]),
        ],
        "/dflash2/conv/last",
    )
    offsets = g.op(
        "Cast", [g.op("Concat", [starts, ends], "/dflash2/conv/offsets64", axis=0)], "/dflash2/conv/offsets", to=I32
    )
    seed_rows = g.op(
        "Max", [g.op("Sub", [starts, g.const(1)], "/dflash2/conv/seed_sub"), g.const(0)], "/dflash2/conv/seed"
    )

    def conv_deltas(x: str, weight: torch.Tensor, name: str) -> str:
        proj = linear(x, weight, f"{name}.kernel_projection", quantize=False)
        return g.op("Reshape", [proj, g.const([-1, 2 * TAPS, num_groups])], f"/dflash2/{name}/deltas")

    def conv(x: str, deltas: str, delta_offset: int, base: torch.Tensor, name: str) -> str:
        kernel = bf16_init(f"{name}.base_kernel", base.reshape(TAPS, hidden).flip(0).t().unsqueeze(1))
        state = g.op(
            "Unsqueeze",
            [g.op("Gather", [x, seed_rows], f"/dflash2/{name}/seed", axis=0), g.const([2])],
            f"/dflash2/{name}/state",
        )
        out = [f"/dflash2/{name}/output_0", f"/dflash2/{name}/final_state"]
        g.op(
            "VarlenCausalConvWithState",
            [x, kernel, offsets, "", state, "", deltas, shift_mask],
            f"/dflash2/{name}/VarlenCausalConvWithState",
            domain=MS,
            activation="none",
            group_size=group_size,
            delta_offset=delta_offset,
            outputs=out,
        )
        return out[0]

    h, residual = emb, None
    for i in range(num_layers):
        p = f"layers.{i}"
        if residual is None:
            x, residual = rms(h, w[f"{p}.input_layernorm.weight"], f"{p}.input_layernorm"), h
        else:
            x, residual = skip_rms(residual, h, w[f"{p}.input_layernorm.weight"], f"{p}.input_layernorm")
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
        h = conv(
            linear(act, w[f"{p}.mlp.down_proj.weight"], f"{p}.mlp.down_proj"),
            m_delta,
            TAPS,
            w[f"{p}.mlp_conv.base_kernel"][1],
            f"{p}.mlp_conv.finish",
        )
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
    # MatMulNBits takes activations of its scales' type (FP16 for the default target recipe).
    head_type = head_inits[1].data_type
    logits = g.op(
        "MatMulNBits",
        [g.op("Cast", [sel], "/dflash2/lm_head/cast", to=head_type), *LM_HEAD_INITS],
        "/dflash2/lm_head/MatMulNBits",
        domain=MS,
        K=int(head_attrs["K"]),
        N=int(head_attrs["N"]),
        bits=int(head_attrs["bits"]),
        block_size=int(head_attrs["block_size"]),
        accuracy_level=0,
        weight_prepacked=int(head_attrs.get("weight_prepacked", 0)),
    )
    logits = g.op("Cast", [logits], "/dflash2/lm_head/f32", to=F32)
    unary, cand = g.op("TopK", [logits, g.const([top_k])], "/dflash2/topk", n_out=2, axis=-1, largest=1, sorted=1)
    cand = g.op("Reshape", [cand, g.const([-1, n_spec, top_k])], "/dflash2/topk/cand")
    unary = g.op("Reshape", [unary, g.const([-1, n_spec, 1, top_k])], "/dflash2/topk/unary")

    # Candidate selector: score(prev candidate -> candidate) = (pred[prev] * proj(h)) . succ[candidate].
    hp = g.op(
        "Reshape",
        [
            linear(
                sel,
                w["candidate_selector.hidden_projection.weight"],
                "candidate_selector.hidden_projection",
                quantize=False,
            ),
            g.const([-1, n_spec, 1, rank]),
        ],
        "/dflash2/selector/hp",
    )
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
    pred = g.op(
        "Gather",
        [bf16_init("candidate_selector.predecessor_codebook", w["candidate_selector.predecessor_codebook"]), prev],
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
    g.op("Cast", [cand], "/dflash2/selector/cand_i32", to=I32, outputs=["draft_candidate_ids"])
    g.output("draft_candidate_ids", I32, ["batch_size", n_spec, top_k])
    g.output("draft_scores", F32, ["batch_size", n_spec, top_k, top_k])
    for i in range(num_layers):
        for kind in ("key", "value"):
            shape = ["num_blocks", paged_block_size, kv_heads, head]  # the Engine's paged block size
            g.input(f"past_key_values.{i}.{kind}", BF16, shape)
            g.output(f"present.{i}.{kind}", BF16, shape)
    save_model(g, package / "dflash2.onnx", "muse_glimmer_dflash2")
    writer.close()
    print(
        f"dflash2.onnx: INT4 {stats['int4'] / 2**30:.3f} GiB, BF16 {stats['bf16'] / 2**30:.3f} GiB, "
        f"built in {time.time() - t0:.0f}s"
    )
    return {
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
        "shared_initializers": [shared_descriptor(t) for t in head_inits],
    }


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


def dflash2_config(info: dict, session_options: dict, tree: bool = False) -> dict:
    """The `model.dflash2` section of genai_config.json."""
    return {
        "filename": "dflash2.onnx",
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
        # Concurrent requests share 16 verify rows per step (2 requests draft 7 tokens each, 4 draft 3), which keeps
        # the target's projections on the M <= 16 GEMV instead of a GEMM. A drafting request costs a whole query block
        # however few of its drafts the step can verify, so above 5 requests (one draft each) nobody drafts and the
        # drafter only ingests context (context_only_steps; needs ONNX Runtime's VarlenCausalConvWithState with an
        # empty batch). H200, conversation / structured / prose prompts: 557 / 735 / 1,051 / 1,573 tok/s at 2 / 4 / 8 /
        # 16 requests (target only: 312 / 597 / 1,102 / 1,648), against 456 / 489 / 671 / 725 with 15 drafts each.
        "max_verify_rows": 16,
        "max_drafting_requests": 5,
        "context_only_steps": True,
        # Draft-tree verification (UBTree runtime): a 15-node tree searched over the lattice with edge scores flattened
        # by 1.5, cut to its best 7 nodes unless the full tree is expected to earn its 16-row cost (1.22x 8 rows on
        # H200). See Recipe.tree in build_package.py.
        **(
            {
                "tree_budget": info["num_draft_tokens"],
                "tree_temperature": 1.5,
                "adaptive_tree_budget": 7,
                "adaptive_tree_cost_ratio": 1.22,
            }
            if tree
            else {}
        ),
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
    args = ap.parse_args()
    block_size = resolve_block_size(args.package, args.block_size)
    info = build_dflash2(args.package, args.drafter, args.model, block_size)
    path = args.package / "build_recipe.json"
    saved = json.loads(path.read_text())
    saved["dflash2"] = info
    saved["block_size"] = block_size
    write_new_text(path, json.dumps(saved, indent=2))
    print("run build_package.py --config-only to refresh genai_config.json")


if __name__ == "__main__":
    main()
