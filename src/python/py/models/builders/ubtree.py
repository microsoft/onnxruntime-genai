# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.  See License.txt in the project root for
# license information.
# --------------------------------------------------------------------------
"""Builder for a UBTree block-diffusion tree draft model (``ubtree.onnx``).

UBTree (e.g. ``inclusionAI/Qwen3.8-27B-UBTree``) combines a 5-layer full-attention
pre-norm Qwen3 block drafter (``block_size = 16``, anchor-inclusive) with a trained
residual-bigram selector (``UBTreeSelector``):

1. Context features ``aux_hidden_states`` from the target's auxiliary taps are projected
   through ``fc`` -> ``hidden_norm`` to form context K/V across all 5 full-attention layers.
2. Query block ``[anchor, MASK, ..., MASK]`` (16 rows) attends non-causally (``is_causal=0``,
   ``local_window_size=-1``) to the full context plus itself.
3. The ``15`` mask rows are projected through the target's shared LM head to obtain the top-64
   unigram candidates and logits per depth.
4. ``UBTreeSelector`` materializes predecessor/successor rank-256 token factor caches from the
   target's embedding table via its trained 2-layer SiLU factorizer MLPs, combines them with
   ``hidden_projection(h)`` and learned per-depth scales ``exp(unary_log_scale)`` /
   ``exp(correction_log_scale)``, and applies ``LogSoftmax(axis=-1)`` to emit calibrated
   transition log-probabilities ``draft_scores [B, 15, 64, 64]`` alongside
   ``draft_candidate_ids [B, 15, 64]``.
"""

from __future__ import annotations

import glob
import json
import os
from typing import TypedDict

import numpy as np
import onnx_ir as ir
import safetensors.torch as safetensors_torch
import torch
import torch.nn.functional as F

from .block_drafter import BlockDrafterBuilder


class _UBTreeAttrs(TypedDict):
    """Normalized selector dimensions and runtime tree policy shared by the graph and GenAI config."""

    selector_rank: int
    selector_top_k: int
    supertree_width: int
    tree_budget: int
    tree_depth_bonus: float


class UBTreeBuilder(BlockDrafterBuilder):
    """Emits ``ubtree.onnx`` from a UBTree checkpoint plus the target's embedding and LM head."""

    def __init__(
        self,
        draft_dir: str,
        target_dir: str,
        io_dtype,
        paged_block_size: int = 256,
        max_position_embeddings: int | None = None,
        filename: str = "ubtree.onnx",
        quant: dict | None = None,
        lm_head_quant: dict | None = None,
        ep: str = "cuda",
        compute_dtype=None,
        exclude_embeds: bool = True,
        embed_weight: torch.Tensor | None = None,
        skip_lm_head_weight: bool = False,
    ):
        self.draft_dir = draft_dir
        self.target_dir = target_dir
        self.target_model = None
        self.exclude_embeds = exclude_embeds
        self.external_embed_weight = embed_weight
        self.skip_lm_head_weight = skip_lm_head_weight
        self.io_dtype = compute_dtype or (ir.DataType.BFLOAT16 if ep == "cuda" else io_dtype)
        self.external_dtype = io_dtype
        if quant is not None:
            self.quant_bits = quant["bits"]
            self.quant_block_size = quant["block_size"]
            self.quant_prepack = quant.get("prepack", 0)
        self.lm_head_quant = lm_head_quant
        self.filename = filename
        self.paged_block_size = paged_block_size
        self.ep = ep
        self.uses_q_row_map = False

        with open(os.path.join(draft_dir, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        self.make_drafter_config_init(cfg, max_position_embeddings)
        super().__init__("ubtree_graph", "ubtree")

    def make_drafter_config_init(self, cfg: dict, max_position_embeddings: int | None) -> None:
        dfl = cfg.get("dflash_config") or {}
        ub = cfg["ubtree_config"]

        self.hidden_size = int(cfg["hidden_size"])
        self.num_layers = int(cfg["num_hidden_layers"])
        self.num_heads = int(cfg["num_attention_heads"])
        self.num_kv_heads = int(cfg["num_key_value_heads"])
        self.head_size = int(cfg["head_dim"])
        self.intermediate_size = int(cfg["intermediate_size"])
        self.vocab_size = int(cfg["vocab_size"])
        self.rms_eps = float(cfg["rms_norm_eps"])
        self.max_position = int(max_position_embeddings or cfg["max_position_embeddings"])
        rope_params = cfg.get("rope_parameters") or {}
        self.rope_theta = float(rope_params.get("rope_theta", cfg.get("rope_theta", 10000000.0)))
        self.sliding_window = self.resolve_sliding_window(cfg)
        self.is_causal = bool(cfg.get("is_causal", False))

        self.block_size = int(cfg.get("block_size") or dfl["block_size"])
        self.num_draft_tokens = self.block_size - 1
        self.ubtree_attrs: _UBTreeAttrs = {
            "selector_rank": int(ub["rank"]),
            "selector_top_k": int(ub["candidate_k"]),
            "supertree_width": int(ub["tree_supertree_width"]),
            "tree_budget": min(int(ub["tree_budget"]), 31),
            "tree_depth_bonus": float(ub.get("tree_depth_bonus", 0.0)),
        }
        self.mask_token_id = int(cfg.get("mask_token_id", dfl.get("mask_token_id")))
        self.validate_token_metadata(cfg, dfl)
        self.target_layer_ids = list(cfg.get("target_layer_ids") or dfl["target_layer_ids"])
        self.aux_hidden_size = self.hidden_size * len(self.target_layer_ids)

        if int(ub["depth_condition_count"]) != self.num_draft_tokens:
            raise ValueError("ubtree depth_condition_count must equal block_size - 1.")

    @property
    def selector_top_k(self) -> int:
        return self.ubtree_attrs["selector_top_k"]

    def make_rope_caches(self) -> None:
        dim = self.head_size
        inv_freq = 1.0 / (self.rope_theta ** (np.arange(0, dim, 2, dtype=np.float64) / dim))
        pos = np.arange(self.max_position, dtype=np.float64)[:, None]
        freqs = pos * inv_freq[None, :]
        for name, fn in (("ubtree.cos_cache", np.cos), ("ubtree.sin_cache", np.sin)):
            self.make_initializer(torch.from_numpy(fn(freqs).astype(np.float32)), name, to=self.io_dtype)

    @torch.inference_mode()
    def materialize_factor_caches(self, w: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        embed = w["embed_tokens.weight"]
        device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        pred_in = w["ubtree_selector.tied_token_factorizer.predecessor_mlp.input_projection.weight"].to(device)
        pred_out = w["ubtree_selector.tied_token_factorizer.predecessor_mlp.output_projection.weight"].to(device)
        succ_in = w["ubtree_selector.tied_token_factorizer.successor_mlp.input_projection.weight"].to(device)
        succ_out = w["ubtree_selector.tied_token_factorizer.successor_mlp.output_projection.weight"].to(device)
        preds, succs = [], []
        chunk = 8192
        for start in range(0, self.vocab_size, chunk):
            rows = embed[start : start + chunk].to(device=device, dtype=pred_in.dtype)
            p = F.linear(F.silu(F.linear(rows, pred_in)), pred_out)
            s = F.linear(F.silu(F.linear(rows.to(dtype=succ_in.dtype), succ_in)), succ_out)
            preds.append(p.cpu())
            succs.append(s.cpu())
        return torch.cat(preds, dim=0).contiguous(), torch.cat(succs, dim=0).contiguous()

    def make_model(self, input_path=None):
        # input_path matches Model.make_model; drafter weights always come from draft_dir.
        del input_path
        w = self.load_drafter_weights()
        self.declare_io()
        self.make_rope_caches()

        rows_q = "num_block"
        if self.external_dtype != self.io_dtype:
            aux = self.unary(
                "Cast",
                "/ubtree/aux/Cast",
                "aux_hidden_states",
                self.io_dtype,
                ["num_ctx", self.aux_hidden_size],
                to=self.io_dtype,
            )
        else:
            aux = "aux_hidden_states"
        ctx = self.matmul("/ubtree/fc/MatMul", aux, w["fc.weight"], self.aux_hidden_size, self.hidden_size, "num_ctx")
        ctx_n = self.rms_norm("/ubtree/hidden_norm", ctx, w["hidden_norm.weight"], "num_ctx")

        emb_ext = self.make_embedding("/ubtree/embed_tokens/Gather", rows_q)
        if self.external_dtype != self.io_dtype:
            hidden = self.unary(
                "Cast",
                "/ubtree/embed_tokens/Cast",
                emb_ext,
                self.io_dtype,
                [rows_q, self.hidden_size],
                to=self.io_dtype,
            )
        else:
            hidden = emb_ext

        residual = None
        for i in range(self.num_layers):
            p = f"/ubtree/layers.{i}"
            if residual is None:
                x = self.rms_norm(f"{p}/input_layernorm", hidden, w[f"layers.{i}.input_layernorm.weight"], rows_q)
                residual = hidden
            else:
                x, residual = self.skip_rms_norm(
                    f"{p}/input_layernorm", residual, hidden, w[f"layers.{i}.input_layernorm.weight"], rows_q
                )

            attn_out = self.make_ubtree_attention(i, x, ctx_n, w, rows_q)
            y, residual = self.skip_rms_norm(
                f"{p}/post_attention_layernorm",
                residual,
                attn_out,
                w[f"layers.{i}.post_attention_layernorm.weight"],
                rows_q,
            )
            hidden = self.make_ubtree_mlp(i, y, w, rows_q)

        final, _ = self.skip_rms_norm("/ubtree/norm", residual, hidden, w["norm.weight"], rows_q, want_sum=False)
        self.make_candidates_and_selector(final, w)
        self.graph.sort()
        return self.model

    def make_ubtree_attention(self, i: int, x: str, ctx_n: str, w: dict[str, torch.Tensor], rows_q: str) -> str:
        p = f"/ubtree/layers.{i}"
        rows = self.out(f"{p}/attn/qkv_rows/Concat")
        self.make_node("Concat", [x, ctx_n], [rows], name=f"{p}/attn/qkv_rows/Concat", axis=0)
        self.make_value(rows, self.io_dtype, ["num_rows", self.hidden_size])
        qkv_dim = (self.num_heads + 2 * self.num_kv_heads) * self.head_size
        qkv = self.matmul(
            f"{p}/attn/qkv_proj/MatMul",
            rows,
            torch.cat([w[f"layers.{i}.self_attn.{proj}.weight"] for proj in ("q_proj", "k_proj", "v_proj")], dim=0),
            self.hidden_size,
            qkv_dim,
            "num_rows",
        )
        packed_qkv = self.binary(
            "Gather", f"{p}/attn/qkv_gather", qkv, "qkv_row_map", self.io_dtype, ["num_tokens", qkv_dim]
        )
        q_norm = self.make_initializer(
            w[f"layers.{i}.self_attn.q_norm.weight"], f"ubtree.layers.{i}.self_attn.q_norm.weight", to=self.io_dtype
        )
        k_norm = self.make_initializer(
            w[f"layers.{i}.self_attn.k_norm.weight"], f"ubtree.layers.{i}.self_attn.k_norm.weight", to=self.io_dtype
        )

        attn_name = f"{p}/attn/PagedAttention"
        attn_out = self.out(attn_name)
        self.make_node(
            "PagedAttention",
            [
                packed_qkv,
                "",
                "",
                f"past_key_values.{i}.key",
                f"past_key_values.{i}.value",
                "cumulative_sequence_lengths",
                "past_sequence_lengths",
                "block_table",
                "ubtree.cos_cache",
                "ubtree.sin_cache",
                "",
                "",
                q_norm,
                k_norm,
                "",
                "",
                "attention_metadata" if self.ep == "cuda" else "",
            ],
            [attn_out, f"present.{i}.key", f"present.{i}.value"],
            name=attn_name,
            domain="com.microsoft",
            num_heads=self.num_heads,
            kv_num_heads=self.num_kv_heads,
            local_window_size=self.sliding_window,
            is_causal=1 if self.is_causal else 0,
            do_rotary=1,
            rotary_interleaved=0,
            qk_norm_epsilon=self.rms_eps,
        )
        self.make_value(attn_out, self.io_dtype, ["num_tokens", self.num_heads * self.head_size])
        for suffix in ("key", "value"):
            self.make_value(
                f"present.{i}.{suffix}",
                self.io_dtype,
                ["num_blocks", self.paged_block_size, self.num_kv_heads, self.head_size],
            )
        block_out = self.binary(
            "Gather",
            f"{p}/attn/out_gather",
            attn_out,
            "block_row_index",
            self.io_dtype,
            [rows_q, self.num_heads * self.head_size],
        )
        return self.matmul(
            f"{p}/attn/o_proj/MatMul",
            block_out,
            w[f"layers.{i}.self_attn.o_proj.weight"],
            self.num_heads * self.head_size,
            self.hidden_size,
            rows_q,
        )

    def make_ubtree_mlp(self, i: int, x: str, w: dict[str, torch.Tensor], rows_q: str) -> str:
        p = f"/ubtree/layers.{i}/mlp"
        gate_up = self.matmul(
            f"{p}/gate_up_proj/MatMul",
            x,
            torch.cat((w[f"layers.{i}.mlp.gate_proj.weight"], w[f"layers.{i}.mlp.up_proj.weight"]), dim=0),
            self.hidden_size,
            2 * self.intermediate_size,
            rows_q,
        )
        gate, up = self.out(f"{p}/gate_proj/MatMul"), self.out(f"{p}/up_proj/MatMul")
        self.make_node(
            "Split",
            [gate_up, self.const([self.intermediate_size, self.intermediate_size])],
            [gate, up],
            name=f"{p}/gate_up_proj/Split",
            axis=-1,
        )
        self.make_value(gate, self.io_dtype, [rows_q, self.intermediate_size])
        self.make_value(up, self.io_dtype, [rows_q, self.intermediate_size])
        sig = self.unary("Sigmoid", f"{p}/act/Sigmoid", gate, self.io_dtype, [rows_q, self.intermediate_size])
        silu = self.binary("Mul", f"{p}/act/Mul", gate, sig, self.io_dtype, [rows_q, self.intermediate_size])
        prod = self.binary("Mul", f"{p}/act/MulUp", silu, up, self.io_dtype, [rows_q, self.intermediate_size])
        return self.matmul(
            f"{p}/down_proj/MatMul",
            prod,
            w[f"layers.{i}.mlp.down_proj.weight"],
            self.intermediate_size,
            self.hidden_size,
            rows_q,
        )

    def make_lm_head_placeholder(self, root: str, rows: str) -> str:
        if self.io_dtype != self.external_dtype:
            root = self.unary(
                "Cast", "/lm_head/Cast", root, self.external_dtype, [rows, self.hidden_size], to=self.external_dtype
            )
        name = "/lm_head/MatMul"
        output = self.out(name)
        self.make_lm_head_adopted(name, root, output)
        self.make_value(output, self.external_dtype, [rows, self.vocab_size])
        return output

    def make_candidates_and_selector(self, final: str, w: dict[str, torch.Tensor]) -> None:
        hsel, cand, unary_logits = self.make_ubtree_candidates(final)
        prev = self.make_ubtree_predecessors(cand)
        pair = self.make_ubtree_pair_scores(hsel, prev, cand, w)
        self.make_ubtree_selector_outputs(cand, unary_logits, pair, w)

    def make_ubtree_candidates(self, final: str) -> tuple[str, str, str]:
        n_spec, top_k = self.num_draft_tokens, self.selector_top_k
        h3 = self.reshape(
            "/ubtree/select/Reshape",
            final,
            [-1, self.block_size, self.hidden_size],
            self.io_dtype,
            ["batch_size", self.block_size, self.hidden_size],
        )
        sl = self.out("/ubtree/select/Slice")
        self.make_node(
            "Slice",
            [h3, self.const([1]), self.const([self.block_size]), self.const([1])],
            [sl],
            name="/ubtree/select/Slice",
        )
        self.make_value(sl, self.io_dtype, ["batch_size", n_spec, self.hidden_size])
        hsel = self.reshape(
            "/ubtree/select/Flatten",
            sl,
            [-1, self.hidden_size],
            self.io_dtype,
            ["num_sample", self.hidden_size],
        )

        logits = (
            self.make_lm_head_placeholder(hsel, "num_sample")
            if self.skip_lm_head_weight
            else self.make_lm_head(hsel, "num_sample")
        )
        logits32 = self.unary(
            "Cast",
            "/ubtree/topk/Cast",
            logits,
            ir.DataType.FLOAT,
            ["num_sample", self.vocab_size],
            to=ir.DataType.FLOAT,
        )
        vals, idx = "/ubtree/topk/values", "/ubtree/topk/indices"
        self.make_node(
            "TopK",
            [logits32, self.const([top_k])],
            [vals, idx],
            name="/ubtree/topk/TopK",
            axis=-1,
            largest=1,
            sorted=1,
        )
        self.make_value(vals, ir.DataType.FLOAT, ["num_sample", top_k])
        self.make_value(idx, ir.DataType.INT64, ["num_sample", top_k])

        cand = self.reshape(
            "/ubtree/topk/cand", idx, [-1, n_spec, top_k], ir.DataType.INT64, ["batch_size", n_spec, top_k]
        )
        unary_logits = self.reshape(
            "/ubtree/topk/unary", vals, [-1, n_spec, top_k], ir.DataType.FLOAT, ["batch_size", n_spec, top_k]
        )
        return hsel, cand, unary_logits

    def make_ubtree_predecessors(self, cand: str) -> str:
        n_spec, top_k = self.num_draft_tokens, self.selector_top_k
        ids2 = self.reshape(
            "/ubtree/selector/ids",
            "input_ids",
            [-1, self.block_size],
            ir.DataType.INT64,
            ["batch_size", self.block_size],
        )
        anchor = self.out("/ubtree/selector/anchor")
        self.make_node(
            "Slice",
            [ids2, self.const([0]), self.const([1]), self.const([1])],
            [anchor],
            name="/ubtree/selector/anchor",
        )
        self.make_value(anchor, ir.DataType.INT64, ["batch_size", 1])
        anchor3 = self.reshape("/ubtree/selector/anchor3", anchor, [-1, 1, 1], ir.DataType.INT64, ["batch_size", 1, 1])
        anchor_tiled = self.binary(
            "Tile",
            "/ubtree/selector/anchor_tile",
            anchor3,
            self.const([1, 1, top_k]),
            ir.DataType.INT64,
            ["batch_size", 1, top_k],
        )
        prev_tail = self.out("/ubtree/selector/prev_tail")
        self.make_node(
            "Slice",
            [cand, self.const([0]), self.const([n_spec - 1]), self.const([1])],
            [prev_tail],
            name="/ubtree/selector/prev_tail",
        )
        self.make_value(prev_tail, ir.DataType.INT64, ["batch_size", n_spec - 1, top_k])
        prev = self.out("/ubtree/selector/prev")
        self.make_node("Concat", [anchor_tiled, prev_tail], [prev], name="/ubtree/selector/prev", axis=1)
        self.make_value(prev, ir.DataType.INT64, ["batch_size", n_spec, top_k])
        return prev

    def make_ubtree_pair_scores(self, hsel: str, prev: str, cand: str, w: dict[str, torch.Tensor]) -> str:
        n_spec, top_k, rank = self.num_draft_tokens, self.selector_top_k, self.ubtree_attrs["selector_rank"]
        hp = self.matmul(
            "/ubtree/selector/hidden_projection/MatMul",
            hsel,
            w["ubtree_selector.hidden_projection.weight"],
            self.hidden_size,
            rank,
            "num_sample",
            quantize=False,
        )
        hp3 = self.reshape(
            "/ubtree/selector/hp",
            hp,
            [-1, n_spec, 1, rank],
            self.io_dtype,
            ["batch_size", n_spec, 1, rank],
        )
        pred_cache, succ_cache = self.materialize_factor_caches(w)
        self.make_initializer(pred_cache, "ubtree.selector.predecessor_codebook", to=self.io_dtype)
        self.make_initializer(succ_cache, "ubtree.selector.successor_codebook", to=self.io_dtype)

        pred = self.binary(
            "Gather",
            "/ubtree/selector/pred_gather",
            "ubtree.selector.predecessor_codebook",
            prev,
            self.io_dtype,
            ["batch_size", n_spec, top_k, rank],
        )
        succ = self.binary(
            "Gather",
            "/ubtree/selector/succ_gather",
            "ubtree.selector.successor_codebook",
            cand,
            self.io_dtype,
            ["batch_size", n_spec, top_k, rank],
        )
        pw = self.binary("Mul", "/ubtree/selector/pw", pred, hp3, self.io_dtype, ["batch_size", n_spec, top_k, rank])
        succ_t = self.unary(
            "Transpose",
            "/ubtree/selector/succ_t",
            succ,
            self.io_dtype,
            ["batch_size", n_spec, rank, top_k],
            perm=[0, 1, 3, 2],
        )
        pair = self.binary(
            "MatMul",
            "/ubtree/selector/pair",
            pw,
            succ_t,
            self.io_dtype,
            ["batch_size", n_spec, top_k, top_k],
        )
        return self.unary(
            "Cast",
            "/ubtree/selector/pair_cast",
            pair,
            ir.DataType.FLOAT,
            ["batch_size", n_spec, top_k, top_k],
            to=ir.DataType.FLOAT,
        )

    def make_ubtree_selector_outputs(
        self, cand: str, unary_logits: str, pair32: str, w: dict[str, torch.Tensor]
    ) -> None:
        n_spec, top_k = self.num_draft_tokens, self.selector_top_k
        unary4 = self.reshape(
            "/ubtree/selector/unary4",
            unary_logits,
            [-1, n_spec, 1, top_k],
            ir.DataType.FLOAT,
            ["batch_size", n_spec, 1, top_k],
        )

        alpha_np = w["ubtree_selector.depth_conditioner.unary_log_scale"].float().exp().numpy().reshape(1, n_spec, 1, 1)
        lam_np = (
            w["ubtree_selector.depth_conditioner.correction_log_scale"].float().exp().numpy().reshape(1, n_spec, 1, 1)
        )
        alpha_c = self.const(alpha_np, ir.DataType.FLOAT)
        lam_c = self.const(lam_np, ir.DataType.FLOAT)

        scaled_unary = self.binary(
            "Mul",
            "/ubtree/selector/unary_scale",
            unary4,
            alpha_c,
            ir.DataType.FLOAT,
            ["batch_size", n_spec, 1, top_k],
        )
        scaled_pair = self.binary(
            "Mul",
            "/ubtree/selector/pair_scale",
            pair32,
            lam_c,
            ir.DataType.FLOAT,
            ["batch_size", n_spec, top_k, top_k],
        )
        edge_logits = self.binary(
            "Add",
            "/ubtree/selector/edge_logits",
            scaled_pair,
            scaled_unary,
            ir.DataType.FLOAT,
            ["batch_size", n_spec, top_k, top_k],
        )
        self.make_node("LogSoftmax", [edge_logits], ["draft_scores"], name="/ubtree/selector/log_softmax", axis=-1)
        self.make_value("draft_scores", ir.DataType.FLOAT, ["batch_size", n_spec, top_k, top_k])
        self.make_node("Cast", [cand], ["draft_candidate_ids"], name="/ubtree/selector/cand_cast", to=ir.DataType.INT32)
        self.make_value("draft_candidate_ids", ir.DataType.INT32, ["batch_size", n_spec, top_k])

        self.graph.outputs.append(self.values["draft_candidate_ids"])
        self.graph.outputs.append(self.values["draft_scores"])
        for i in range(self.num_layers):
            self.graph.outputs.append(self.values[f"present.{i}.key"])
            self.graph.outputs.append(self.values[f"present.{i}.value"])

    def adopt_target_node(self, target, adoption, target_model_name):
        """Adopt the target LM head, including an EXL3 ``MatMulPacked`` head over ``lm_head.trellis``.

        The shared path only adopts a ``MatMulNBits`` head under the placeholder's names. An EXL3 target
        runs its head as ``MatMulPacked`` instead, so the placeholder takes that operator, every weight input
        (absent optional inputs keep their positions) and the attributes; the weights are copied lazily from
        the target, so the saved drafter owns its copy and runtime sharing binds the target's.
        """
        packed = None
        if adoption is self.lm_head_adoption:
            packed = next(
                (
                    node
                    for node in target.graph
                    if (node.domain, node.op_type) == ("com.microsoft", "MatMulPacked")
                    and len(node.inputs) > 1
                    and node.inputs[1] is not None
                    and node.inputs[1].name == "lm_head.trellis"
                ),
                None,
            )
        if packed is None:
            super().adopt_target_node(target, adoption, target_model_name)
            return
        node = adoption["node"]
        inputs = [node.inputs[0]]
        for value in packed.inputs[1:]:
            if value is None or not value.name:
                inputs.append(None)
                continue
            if value.const_value is None:
                raise ValueError(f"'{target_model_name}' LM head input '{value.name}' is not an initializer.")
            copied = self.make_value(value.name, value.const_value.dtype, value.const_value.shape)
            copied.const_value = value.const_value
            self.graph.register_initializer(copied)
            inputs.append(copied)
        replacement = ir.Node(
            packed.domain, packed.op_type, inputs, packed.attributes, num_outputs=len(node.outputs), name=node.name
        )
        ir.convenience.replace_nodes_and_values(self.graph, node, [node], [replacement], node.outputs, replacement.outputs)
        adoption["node"] = replacement
        for output in replacement.outputs:
            self.values[output.name] = output

    def genai_config_section(self):
        section = super().genai_config_section()
        section["is_ubtree"] = True
        section["tree_budget"] = self.ubtree_attrs["tree_budget"]
        section["supertree_width"] = self.ubtree_attrs["supertree_width"]
        section["tree_depth_bonus"] = self.ubtree_attrs["tree_depth_bonus"]
        return section

    def load_drafter_weights(self) -> dict[str, torch.Tensor]:
        weights: dict[str, torch.Tensor] = {}
        for shard in sorted(glob.glob(os.path.join(self.draft_dir, "*.safetensors"))):
            with safetensors_torch.safe_open(shard, framework="pt") as f:
                for key in f.keys():  # noqa: SIM118
                    weights[key] = f.get_tensor(key)
        for req in (
            "fc.weight",
            "ubtree_selector.hidden_projection.weight",
            "ubtree_selector.depth_conditioner.unary_log_scale",
            "ubtree_selector.depth_conditioner.correction_log_scale",
            "ubtree_selector.tied_token_factorizer.predecessor_mlp.input_projection.weight",
            "ubtree_selector.tied_token_factorizer.successor_mlp.input_projection.weight",
        ):
            if req not in weights:
                raise ValueError(f"'{self.draft_dir}' is missing required UBTree tensor '{req}'.")

        if self.external_embed_weight is not None:
            weights["embed_tokens.weight"] = self.external_embed_weight
        embed_keys = {"model.embed_tokens.weight", "model.language_model.embed_tokens.weight"}
        need_embed = "embed_tokens.weight" not in weights
        need_lm_head = not self.skip_lm_head_weight and "lm_head.weight" not in weights
        if need_embed or need_lm_head:
            for shard in sorted(glob.glob(os.path.join(self.target_dir, "*.safetensors"))):
                if os.path.basename(shard).startswith("model_mtp"):
                    continue
                with safetensors_torch.safe_open(shard, framework="pt") as f:
                    for key in f.keys():  # noqa: SIM118
                        if need_embed and key in embed_keys:
                            weights["embed_tokens.weight"] = f.get_tensor(key)
                            need_embed = False
                        elif need_lm_head and key in {"lm_head.weight", "model.language_model.lm_head.weight"}:
                            weights["lm_head.weight"] = f.get_tensor(key)
                            need_lm_head = False
        if "embed_tokens.weight" not in weights:
            raise ValueError("UBTreeBuilder requires target embed_tokens.weight to materialize factorizer codebooks.")
        if not self.skip_lm_head_weight and "lm_head.weight" not in weights:
            raise ValueError(f"Could not find 'lm_head.weight' in the target checkpoint '{self.target_dir}'.")
        self.weights = weights
        return weights
