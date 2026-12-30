# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Put a from-scratch UBTree drafter (`MuseScratchDraftModel`) into an existing Muse Glimmer tree package.

The target keeps its weights: `model.onnx` only emits the feature layers that the drafter reads. The drafter graph,
`ubtree.onnx`, differs from the one of build_dflash2.py:

  - Its width is its own. The block embeddings are the target's normalized rows, as the embedding model emits them, behind
    an INT4 projection; the LM head is the drafter's, folded from its up-projection, the target's head and the drafter's own
    share for the vocabulary rows that it proposes (`draft_head.token_ids`).
  - Everything between two projections of a sublayer is one ShiftMixTransition, and everything behind the LM head one
    DraftCandidateScores.
  - The block is causal, which PagedAttention serves with its block attention kernel. Its first rows then do not depend on
    the others, and the graph computes blocks of any length: input_ids is [blocks, rows per block]. A step whose requests
    verify few drafts runs short blocks.
  - A KV-reading layer attends to the target's INT8 cache of one global layer: its PagedAttention has the target's block
    table, lengths and cache scales and appends the block's own rows behind the committed ones.

All INT4 weights are symmetric, block 32, without zero points, and prepacked in the SM80 layout.

  python build_scratch_drafter.py --base <int4_ubtree_v2> --drafter <checkpoint> --head-rows <rows.npy> --out <package>
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper
from onnx_graph import (
    BF16,
    F16,
    F32,
    I32,
    I64,
    MODEL,
    MS,
    DataWriter,
    Graph,
    open_checkpoint,
    save_model,
    write_new_text,
)
from quant_utils import prepack_sm80, quantize_blockwise, quantize_int4_mse, swiglu_block4_order
from safetensors import safe_open

TARGET_HIDDEN = 6656
READER_HEADS, READER_KV_HEADS = 32, 2
QK_SCALE = 3.87
READER_INPUTS = {
    "cumulative": "target_cumulative_sequence_lengths",
    "past": "target_past_sequence_lengths",
    "block_table": "target_block_table",
    "metadata": "target_attention_metadata",
    "key": "target_key.%d",
    "value": "target_value.%d",
}


def read_initializer(package: Path, tensor: TensorProto) -> np.ndarray:
    if tensor.data_location != TensorProto.EXTERNAL:
        return numpy_helper.to_array(tensor)
    ext = {e.key: e.value for e in tensor.external_data}
    dtype = helper.tensor_dtype_to_np_dtype(tensor.data_type)
    count = int(ext["length"]) // np.dtype(dtype).itemsize
    raw = np.fromfile(package / ext["location"], dtype, count, offset=int(ext.get("offset", 0)))
    return raw.reshape(tuple(tensor.dims))


def retap(model: onnx.ModelProto, layers: list[int]) -> None:
    """Makes aux_hidden_states the residual streams after these decoder layers."""
    concat = next(n for n in model.graph.node if "aux_hidden_states" in n.output)
    residuals = {
        n.name: n for n in model.graph.node if n.op_type == "SandwichNorm" and n.name.endswith("/mlp_norm/SandwichNorm")
    }
    names = [residuals[f"/model/layers.{i}/mlp_norm/SandwichNorm"].output[1] for i in layers]
    if not all(names):
        raise ValueError(f"the target graph does not keep the residual stream of every layer in {layers}")
    del concat.input[:]
    concat.input.extend(names)
    output = next(o for o in model.graph.output if o.name == "aux_hidden_states")
    output.type.tensor_type.shape.dim[1].dim_value = len(layers) * TARGET_HIDDEN


def build_drafter(
    out: Path,
    base: Path,
    drafter: Path,
    head_rows: np.ndarray,
    *,
    rounding: str,
    top_k: int,
    context: int,
    model_dir: Path,
    paged_block: int,
) -> dict:
    cfg = json.loads((drafter / "config.json").read_text())
    d = cfg["dflash_config"]
    hidden, layers, block = int(cfg["hidden_size"]), int(cfg["num_hidden_layers"]), int(d["block_size"])
    heads, kv_heads, head = (int(cfg[k]) for k in ("num_attention_heads", "num_key_value_heads", "head_dim"))
    eps, window = float(cfg["rms_norm_eps"]), int(cfg["sliding_window"])
    taps = [int(t) for t in d["target_layer_ids"]]
    readers = {int(k): int(v) for k, v in (d.get("kv_reader_layers") or {}).items()}
    own = [i for i in range(layers) if i not in readers]  # layers with a cache of the drafter
    groups, drafts = hidden // int(d["conv_group_size"]), block - 1
    if cfg["architectures"] != ["MuseScratchDraftModel"] or int(d["conv_kernel_size"]) != 2 or d.get("no_conv"):
        raise ValueError("expected a MuseScratchDraftModel checkpoint with convolutions of width 2")
    if not own:
        raise NotImplementedError("drafters without a context layer are not exported yet")
    with safe_open(str(drafter / "model.safetensors"), framework="pt") as f:
        w = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118

    g = Graph(DataWriter(out / "ubtree.onnx.data"))
    size = {"int4": 0, "other": 0}

    def init(name: str, t: torch.Tensor, dtype=torch.bfloat16) -> str:
        t = t.to(dtype).contiguous()
        size["other"] += t.numel() * t.element_size()
        return g.init(name, t)

    def linear(x: str, weight: torch.Tensor, name: str, activation: str = "", scale_type=torch.bfloat16) -> str:
        n, k = weight.shape
        if n % 64 or k % 32:
            raise ValueError(f"{name}: [{n}, {k}] has no SM80-prepacked INT4 kernel")
        packed, scales = quantize_blockwise(weight, 4, 32) if rounding == "qat" else quantize_int4_mse(weight)
        stored = scales.to(scale_type)
        if not torch.equal(stored.float(), scales.float()):
            raise ValueError(f"{name}: scales are not exact in {scale_type}")
        size["int4"] += packed.numel() + stored.numel() * 2
        inputs = [
            x,
            g.init(f"{name}.qweight", prepack_sm80(packed, n, k, 4)),
            g.init(f"{name}.scales", stored.reshape(-1)),
        ]
        extra = {"activation": activation} if activation else {}
        return g.op(
            "MatMulNBits",
            inputs,
            f"/ubtree/{name}/MatMulNBits",
            domain=MS,
            K=k,
            N=n,
            bits=4,
            block_size=32,
            accuracy_level=0,
            weight_prepacked=1,
            **extra,
        )

    for name, dtype, shape in (
        ("aux_hidden_states", BF16, ["num_ctx", TARGET_HIDDEN * len(taps)]),
        ("input_ids", I64, ["num_drafting", "rows_per_block"]),
        ("qkv_row_map", I32, ["num_tokens"]),
        ("block_row_index", I32, ["num_block"]),
        ("cumulative_sequence_lengths", I32, ["batch_size_plus_1"]),
        ("past_sequence_lengths", I32, ["batch_size"]),
        ("block_table", I32, ["batch_size", "max_num_blocks"]),
        ("inputs_embeds", BF16, ["num_block", TARGET_HIDDEN]),
        ("attention_metadata", I32, [3]),
    ):
        g.input(name, dtype, shape)
    for i in range(len(own)):
        for kind in ("key", "value"):
            shape = ["num_blocks", paged_block, kv_heads, head]
            g.input(f"past_key_values.{i}.{kind}", BF16, shape)
            g.output(f"present.{i}.{kind}", BF16, shape)
    cache_scales = {}
    if readers:
        for name, shape in (
            (READER_INPUTS["cumulative"], ["num_drafting_plus_1"]),
            (READER_INPUTS["past"], ["num_drafting"]),
            (READER_INPUTS["block_table"], ["num_drafting", "max_target_blocks"]),
            (READER_INPUTS["metadata"], [3]),
        ):
            g.input(name, I32, shape)
        target = onnx.load(str(base / "model.onnx"), load_external_data=False)
        tensors = {t.name: t for t in target.graph.initializer}
        for layer in sorted(set(readers.values())):
            for kind in ("key", "value"):
                g.input(
                    READER_INPUTS[kind] % layer,
                    TensorProto.INT8,
                    ["num_target_blocks", paged_block, READER_KV_HEADS, 128],
                )
                scale = read_initializer(base, tensors[f"/model/layers.{layer}/attn.{kind[0]}_scale"])
                cache_scales[layer, kind] = g.init(
                    f"target_{kind}_scale.{layer}", torch.from_numpy(scale.copy()).float()
                )

    blocks = g.op("Shape", ["input_ids"], "/ubtree/blocks")  # stays in CPU memory, like all that is computed from it
    rows_per_block = g.op("Slice", [blocks, g.const([1]), g.const([2]), g.const([0])], "/ubtree/rows_per_block")
    inv = 1.0 / (float(cfg["rope_parameters"]["rope_theta"]) ** (torch.arange(0, head, 2, dtype=torch.float64) / head))
    angle = torch.outer(torch.arange(context + block, dtype=torch.float64), inv)
    cos, sin = init("rotary.cos", angle.cos()), init("rotary.sin", angle.sin())

    rms = torch.tensor(d.get("tap_rms") or [1.0] * len(taps)).repeat_interleave(TARGET_HIDDEN)
    ctx = linear("aux_hidden_states", w["fc.weight"].float() / rms, "fc")
    ctx = g.op(
        "SimplifiedLayerNormalization",
        [ctx, init("hidden_norm.weight", w["hidden_norm.weight"])],
        "/ubtree/hidden_norm",
        axis=-1,
        epsilon=eps,
        stash_type=1,
    )
    x = linear("inputs_embeds", w["embed_proj.weight"], "embed_proj") if hidden != TARGET_HIDDEN else "inputs_embeds"

    if d.get("anchor_feature"):
        # The last committed token's features and a row embedding are added to the rows of a block, with one projection for all
        # rows or one for each.
        projected = w["anchor_proj.weight"].shape[0] // hidden
        g.input("anchor_row_index", I32, ["num_drafting"])
        last = g.op("Gather", [ctx, "anchor_row_index"], "/ubtree/anchor/context_row", axis=0)
        last = g.op(
            "Reshape",
            [linear(last, w["anchor_proj.weight"], "anchor_proj"), g.const([-1, projected, hidden])],
            "/ubtree/anchor/block",
        )
        if projected > 1:
            last = g.op("Slice", [last, g.const([0]), rows_per_block, g.const([1])], "/ubtree/anchor/block_rows")
        position = g.op(
            "Slice",
            [init("row_embedding", w["row_embedding"]), g.const([0]), rows_per_block, g.const([1])],
            "/ubtree/anchor/position",
        )
        added = g.op("Add", [last, position], "/ubtree/anchor/added")
        x = g.op(
            "Reshape",
            [x, g.op("Concat", [blocks, g.const([hidden])], "/ubtree/anchor/blocks_shape", axis=0)],
            "/ubtree/anchor/blocks",
        )
        x = g.op(
            "Reshape", [g.op("Add", [x, added], "/ubtree/anchor/input"), g.const([-1, hidden])], "/ubtree/anchor/rows"
        )

    state = {"output": "", "mix": "", "residual": x, "count": 0}

    def transition(norm: str, conv: str = "") -> str:
        """Finishes the previous sublayer, adds it to the residual, normalizes and starts the next one."""
        n = state["count"]
        inputs = [state["output"], state["mix"], state["residual"], init(f"{norm}.weight", w[f"{norm}.weight"])]
        outputs = [f"/ubtree/transition.{n}/output", f"/ubtree/transition.{n}/residual" if n and conv else ""]
        if conv:
            inputs += [
                init(f"{conv}.mix_weight", w[f"{conv}.kernel_projection.weight"].t()),
                init(f"{conv}.base_mix", w[f"{conv}.base_kernel"].reshape(1, 1, 4, groups, hidden // groups)),
            ]
            outputs.append(f"/ubtree/transition.{n}/finish_mix")
        else:
            inputs += ["", ""]
        inputs.append(rows_per_block)
        while not outputs[-1]:
            outputs.pop()
        g.op(
            "ShiftMixTransition",
            inputs,
            f"/ubtree/transition.{n}",
            domain=MS,
            epsilon=eps,
            block_length=block,
            outputs=outputs,
        )
        if n and conv:
            state["residual"] = outputs[1]
        state.update(mix=outputs[2] if conv else "", count=n + 1)
        return outputs[0]

    for i in range(layers):
        p = f"layers.{i}"
        a = f"{p}.self_attn"
        y = transition(f"{p}.input_layernorm", f"{p}.attention_conv")
        if i in readers:
            layer = readers[i]
            qkvg = linear(y, torch.cat([w[f"{a}.{n}_proj.weight"] for n in ("q", "k", "v", "gate")]), f"{a}.qkvg_proj")
            y = g.op(
                "PagedAttention",
                [
                    qkvg,
                    "",
                    "",
                    READER_INPUTS["key"] % layer,
                    READER_INPUTS["value"] % layer,
                    READER_INPUTS["cumulative"],
                    READER_INPUTS["past"],
                    READER_INPUTS["block_table"],
                    "",
                    "",
                    "",
                    "",
                    init(f"{a}.q_norm.weight", w[f"{a}.q_norm.weight"]),
                    init(f"{a}.k_norm.weight", w[f"{a}.k_norm.weight"]),
                    cache_scales[layer, "key"],
                    cache_scales[layer, "value"],
                    READER_INPUTS["metadata"],
                ],
                f"/ubtree/{p}/TargetAttention",
                domain=MS,
                num_heads=READER_HEADS,
                kv_num_heads=READER_KV_HEADS,
                is_causal=1,
                do_rotary=0,
                local_window_size=-1,
                qk_norm_epsilon=eps,
                scale=QK_SCALE / 128**0.5,
                output_gate_packed=1,
                k_quant_type="PER_CHANNEL",
                v_quant_type="PER_CHANNEL",
            )
        else:
            cache = own.index(i)
            rows = g.op("Concat", [y, ctx], f"/ubtree/{p}/qkv_rows", axis=0)
            qkv = linear(rows, torch.cat([w[f"{a}.{n}_proj.weight"] for n in ("q", "k", "v")]), f"{a}.qkv_proj")
            qkv = g.op("Gather", [qkv, "qkv_row_map"], f"/ubtree/{p}/qkv_gather", axis=0)
            y, _, _ = g.op(
                "PagedAttention",
                [
                    qkv,
                    "",
                    "",
                    f"past_key_values.{cache}.key",
                    f"past_key_values.{cache}.value",
                    "cumulative_sequence_lengths",
                    "past_sequence_lengths",
                    "block_table",
                    cos,
                    sin,
                    "",
                    "",
                    init(f"{a}.q_norm.weight", w[f"{a}.q_norm.weight"]),
                    init(f"{a}.k_norm.weight", w[f"{a}.k_norm.weight"]),
                    "",
                    "",
                    "attention_metadata",
                ],
                f"/ubtree/{p}/PagedAttention",
                domain=MS,
                num_heads=heads,
                kv_num_heads=kv_heads,
                local_window_size=window,
                is_causal=1,
                do_rotary=1,
                rotary_interleaved=0,
                qk_norm_epsilon=eps,
                outputs=[f"/ubtree/{p}/attention", f"present.{cache}.key", f"present.{cache}.value"],
            )
            y = g.op("Gather", [y, "block_row_index"], f"/ubtree/{p}/block_rows", axis=0)
        state["output"] = linear(y, w[f"{a}.o_proj.weight"], f"{a}.o_proj")
        y = transition(f"{p}.post_attention_layernorm", f"{p}.mlp_conv")
        gate_up = torch.cat([w[f"{p}.mlp.gate_proj.weight"], w[f"{p}.mlp.up_proj.weight"]])
        y = linear(y, gate_up[swiglu_block4_order(gate_up.shape[0])], f"{p}.mlp.gate_up", activation="swiglu")
        state["output"] = linear(y, w[f"{p}.mlp.down_proj.weight"], f"{p}.mlp.down_proj")
    y = transition("norm")

    y = g.op(
        "Reshape",
        [y, g.op("Concat", [blocks, g.const([hidden])], "/ubtree/head/blocks_shape", axis=0)],
        "/ubtree/head/blocks",
    )
    y = g.op("Slice", [y, g.const([1]), g.const([2**31 - 1]), g.const([1])], "/ubtree/head/mask_rows")
    y = g.op(
        "Cast", [g.op("Reshape", [y, g.const([-1, hidden])], "/ubtree/head/rows")], "/ubtree/head/rows_f16", to=F16
    )
    lm_head = open_checkpoint(model_dir).get("lm_head.weight")[torch.from_numpy(head_rows)]
    if hidden != TARGET_HIDDEN:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        lm_head = (lm_head.to(device) @ w["head_up.weight"].to(device)).cpu()
    if "own_head" in w:
        lm_head = lm_head + w["own_head"]
    logits = linear(y, lm_head, "draft_head", scale_type=torch.float16)

    predecessors, successors = selector_tables(w, model_dir)
    scales = []
    for name in ("unary", "correction"):  # one value per draft; the value in front of them is not used
        depths = w[f"bigram_selector.depth_conditioner.{name}_log_scale"].float().exp()[:drafts]
        depths = g.init(f"bigram_selector.{name}_scale", torch.cat([torch.zeros(1), depths]))
        scales.append(
            g.op("Slice", [depths, g.const([1]), rows_per_block, g.const([0])], f"/ubtree/selector/{name}_scale")
        )
    projected = g.op(
        "MatMul",
        [
            y,
            init("bigram_selector.hidden_projection", w["bigram_selector.hidden_projection.weight"].t(), torch.float16),
        ],
        "/ubtree/selector/hidden",
    )
    g.op(
        "DraftCandidateScores",
        [
            logits,
            projected,
            "input_ids",
            init("bigram_selector.predecessors", predecessors, torch.float16),
            init("bigram_selector.successors", successors, torch.float16),
            *scales,
            g.init("draft_head.token_ids", torch.from_numpy(head_rows)),
        ],
        "/ubtree/selector/scores",
        domain=MS,
        top_k=top_k,
        outputs=["draft_candidate_ids", "draft_scores"],
    )
    g.output("draft_candidate_ids", I32, ["num_drafting", "num_drafts", top_k])
    g.output("draft_scores", F32, ["num_drafting", "num_drafts", top_k, top_k])
    save_model(g, out / "ubtree.onnx", "muse_glimmer_scratch_ubtree")
    g.writer.close()
    print(
        f"ubtree.onnx: {len(g.nodes)} nodes, INT4 {size['int4'] / 1e6:.0f} MB, other {size['other'] / 1e6:.0f} MB, readers {readers}"
    )
    return {
        "taps": taps,
        "block": block,
        "own_layers": len(own),
        "kv_heads": kv_heads,
        "head": head,
        "window": window,
        "mask": int(d["mask_token_id"]),
        "anchor": bool(d.get("anchor_feature")),
    }


def drafter_section(info: dict, top_k: int) -> dict:
    """model.dflash2 of genai_config.json. A step verifies at most 16 rows: 15 drafts of one request, 7 of each of two, 3 of each
    of four, and the drafter then computes blocks of 16, 8 or 4 rows."""
    return {
        "filename": "ubtree.onnx",
        "session_options": {
            "log_id": "onnxruntime-genai",
            "session.use_device_allocator_for_initializers": "1",
            "ep.cuda.fpa_intb_gemm": "1",
            "ep.cuda.gemm_tactic_cache_to_model": "1",
            "provider_options": [{"cuda": {"enable_cuda_graph": "1"}}],
        },
        "num_hidden_layers": info["own_layers"],
        "num_key_value_heads": info["kv_heads"],
        "head_size": info["head"],
        "block_size": info["block"],
        "num_draft_tokens": info["block"] - 1,
        "selector_top_k": top_k,
        "mask_token_id": info["mask"],
        "sliding_window": info["window"],
        "main_aux_hidden_states": "aux_hidden_states",
        "max_verify_rows": 16,
        "max_drafting_requests": 5,
        "context_only_steps": True,
        "tree_budget": 15,
        "supertree_width": 12,
        "tree_depth_bonus": 0.0,
        "tree_tail_temperature": 0.5,
        "adaptive_tree_budget": 7,
        "adaptive_tree_cost_ratio": 1.18,
        "inputs": {
            "aux_hidden_states": "aux_hidden_states",
            "input_ids": "input_ids",
            "inputs_embeds": "inputs_embeds",
            "qkv_row_map": "qkv_row_map",
            "block_row_index": "block_row_index",
            "cumulative_sequence_lengths": "cumulative_sequence_lengths",
            "past_sequence_lengths": "past_sequence_lengths",
            "block_table": "block_table",
            "attention_metadata": "attention_metadata",
            "past_key_names": "past_key_values.%d.key",
            "past_value_names": "past_key_values.%d.value",
            **({"anchor_row_index": "anchor_row_index"} if info["anchor"] else {}),
        },
        "outputs": {
            "candidate_ids": "draft_candidate_ids",
            "scores": "draft_scores",
            "present_key_names": "present.%d.key",
            "present_value_names": "present.%d.value",
        },
        "aux_hidden_state_layers": info["taps"],
    }


def selector_tables(w: dict, model_dir: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """The selector's factors of every token: its free codebooks plus an MLP of the token's normalized target embedding."""
    raw = open_checkpoint(model_dir).get("model.language_model.embed_tokens.weight")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    p, out = "bigram_selector.tied_token_factorizer", []
    for role in ("predecessor", "successor"):
        down, up = (w[f"{p}.{role}_mlp.{n}_projection.weight"].to(device, torch.float32) for n in ("input", "output"))
        rows = []
        for s in range(0, raw.shape[0], 16384):
            e = raw[s : s + 16384].to(device, torch.float32)
            e = e * torch.rsqrt(e.pow(2).mean(-1, keepdim=True) + 1e-5)
            rows.append((torch.nn.functional.silu(e @ down.t()) @ up.t()).cpu())
        out.append(w[f"{p}.{role}_codebook"].float() + torch.cat(rows))
    return out[0], out[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--drafter", type=Path, required=True)
    ap.add_argument("--head-rows", type=Path, default=None, help="default: head_rows.npy of the checkpoint")
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--top-k", type=int, default=32)
    ap.add_argument(
        "--rounding", choices=["qat", "mse"], default="mse", help="qat: exactly the rounding of the training"
    )
    ap.add_argument(
        "--config-from", type=Path, default=None, help="package whose genai_config.json is adapted (default: --base)"
    )
    args = ap.parse_args()
    if args.out.exists():
        raise ValueError(f"{args.out} exists")
    args.out.mkdir(parents=True)
    for f in args.base.iterdir():
        if (
            f.name.startswith(("ubtree.onnx", "dflash2.onnx", "README", "genai_config", "build_recipe"))
            or f.name == "model.onnx"
            or ".tsv" in f.name
        ):
            continue
        os.link(f, args.out / f.name)
    config = json.loads(((args.config_from or args.base) / "genai_config.json").read_text())
    rows = np.load(args.head_rows or args.drafter / "head_rows.npy").astype(np.int64)
    info = build_drafter(
        args.out,
        args.base,
        args.drafter,
        rows,
        rounding=args.rounding,
        top_k=args.top_k,
        model_dir=args.model,
        context=int(config["model"]["context_length"]),
        paged_block=int(config["engine"]["dynamic_batching"]["block_size"]),
    )
    target = onnx.load(str(args.base / "model.onnx"), load_external_data=False)
    retap(target, info["taps"])
    onnx.save(target, str(args.out / "model.onnx"))
    config["model"]["dflash2"] = drafter_section(info, args.top_k)
    config["model"]["decoder"].pop("shared_initializers", None)
    config["model"]["decoder"]["outputs"]["aux_hidden_states"] = "aux_hidden_states"
    config["speculative"] = {"max_draft_tokens": 15}
    write_new_text(args.out / "genai_config.json", json.dumps(config, indent=2))
    if shutil.disk_usage(args.out).free < 1 << 30:
        raise RuntimeError("the disk is almost full")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
