# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.  See License.txt in the project root for
# license information.
# --------------------------------------------------------------------------
"""Builder for a DSpine block draft model (``dspine.onnx``).

DSpine (``DSpineDraftModel``) drafts a block of tokens in parallel while propagating
causal predecessor dependencies through network depth via a per-layer code bridge,
followed by an exact serial last-write refinement over the top-``K`` candidates at
each proposal position:

1. **Cross-attention over target auxiliary hidden states.** Every draft layer's context
   K/V is projected from the shared target feature stream (``fc`` -> ``hidden_norm``),
   packed alongside the ``block_size`` query rows into a single ``PagedAttention`` call
   via ``qkv_row_map``.
2. **Causal sliding-window block attention** (``is_causal=1``, ``local_window_size=8192``):
   context keys precede the query block, so every query row sees all live context keys
   and causally attends to earlier block rows ``0..j``.
3. **Post-layer DSpine code bridge** (``selected_prefix_bridge``): after each active
   transformer layer, normalized residual states are projected to unit-norm codes of
   width ``code_size`` (with row 0 replaced by the exact anchor token's codebook vector),
   gated predecessor messages ``sigmoid(q_i + s_{i-1} + b) * v_{i-1}`` are written back
   into the residual stream scaled by the pre-write RMS, and the next layer's RMSNorm is
   applied.
4. **Serial last-write refinement tail**: Pass 1 projects the final normed proposal rows
   ``1..block_size-1`` through the shared target ``lm_head`` to select the top-``K``
   candidate token IDs per position (sorted ascending by token ID). Pass 2 redoes the
   last layer's code-bridge write in FP32 using the exact codebook vectors of each
   predecessor candidate (or the anchor for position 0), normalizes with ``norm.weight``,
   and scores against the gathered candidate ``lm_head`` rows to emit a
   ``[batch_size, num_draft_tokens, K, K]`` lattice consumed directly by ``Engine``.
"""

from __future__ import annotations

import glob
import json
import math
import os

import numpy as np
import onnx_ir as ir
import torch
from quantization import CudaQuantizer

from .block_drafter import BlockDrafterBuilder


def _resolve_dspine_head_topk(cfg: dict, dflash_cfg: dict, num_layers: int) -> int:
    found: dict[str, int] = {}
    second = cfg.get("code_bridge_second_pass")
    if second is not None:
        if not isinstance(second, dict):
            raise ValueError("code_bridge_second_pass must be an object.")
        unknown = set(second) - {"mode", "first_exact", "head_topk"}
        if unknown:
            raise ValueError(f"Unknown code_bridge_second_pass keys: {sorted(unknown)}")
        if second.get("mode") != "serial_table":
            raise ValueError(
                f"DSpine supports code_bridge_second_pass.mode='serial_table' only, got {second.get('mode')!r}."
            )
        if int(second.get("first_exact", -1)) != num_layers - 1:
            raise ValueError(
                f"serial_table must refine the last layer ({num_layers - 1}), got {second.get('first_exact')!r}."
            )
        found["code_bridge_second_pass.head_topk"] = int(second["head_topk"])

    refine = dflash_cfg.get("selected_prefix_last_write_refine")
    if refine is not None:
        if not isinstance(refine, dict):
            raise ValueError("dflash_config.selected_prefix_last_write_refine must be an object.")
        if (
            set(refine) - {"kind", "version", "head_topk", "weight"}
            or not {"kind", "head_topk"} <= set(refine)
            or refine["kind"] != "exact_sender"
            or int(refine.get("version", 1)) != 1
            or not float(refine.get("weight", 1.0)) >= 0.0
        ):
            raise ValueError(
                f"Unsupported dflash_config.selected_prefix_last_write_refine: {refine!r}."
            )
        found["dflash_config.selected_prefix_last_write_refine.head_topk"] = int(refine["head_topk"])

    if not found:
        raise ValueError("DSpine config must specify head_topk in code_bridge_second_pass or selected_prefix_last_write_refine.")
    values = set(found.values())
    if len(values) != 1:
        raise ValueError(f"DSpine head_topk declarations disagree: {found}")
    k = values.pop()
    if (k & (k - 1)) != 0 or not 2 <= k <= 64:
        raise ValueError(f"DSpine head_topk must be a power of two in [2, 64], got {k}.")
    return k


class DSpineBuilder(BlockDrafterBuilder):
    """Emits ``dspine.onnx`` from a DSpine draft checkpoint plus the target's embedding and LM head."""

    config_section_name = "dspine"
    display_name = "DSpine"
    path_option_name = "dspine_path"
    default_filename = "dspine.onnx"
    requires_local_target_snapshot = True

    @classmethod
    def parse_export_options(cls, composite, io_dtype, extra_options) -> dict:
        import copy  # noqa: PLC0415

        draft_path = extra_options[cls.path_option_name]
        if not composite.decoder.use_paged_attention:
            raise ValueError("dspine_path requires use_paged_attention=true.")
        if composite.decoder.ep == "webgpu":
            raise ValueError(
                "dspine_path is not supported on WebGPU: the DSpine code bridge requires "
                "BF16 activations and KV caches, which WebGPU PagedAttention does not support."
            )

        shared_weight_policies = copy.deepcopy(
            extra_options.get("_shared_weight_policies", {"embedding": "auto", "lm_head": "auto"})
        )
        drafter_quant_config = extra_options.get("_drafter_quant_config")
        drafter_io_dtype = (
            drafter_quant_config.to_onnx_dtypes()[0]
            if drafter_quant_config is not None
            else ir.DataType.BFLOAT16
        )

        num_draft_tokens = None
        if "dspine_num_draft_tokens" in extra_options:
            try:
                num_draft_tokens = int(extra_options["dspine_num_draft_tokens"])
            except (TypeError, ValueError) as error:
                raise ValueError("dspine_num_draft_tokens must be a positive integer.") from error
            if num_draft_tokens < 1:
                raise ValueError("dspine_num_draft_tokens must be a positive integer.")

        top_k = None
        if "dspine_top_k" in extra_options:
            try:
                top_k = int(extra_options["dspine_top_k"])
            except (TypeError, ValueError) as error:
                raise ValueError("dspine_top_k must be a power-of-two integer in [2, 64].") from error

        cb_prec = str(extra_options.get("dspine_codebook_precision", "bf16")).lower()
        if cb_prec not in {"bf16", "int4", "int8"}:
            raise ValueError(f"dspine_codebook_precision must be bf16, int4, or int8, got '{cb_prec}'.")
        cb_block_size = int(extra_options.get("dspine_codebook_block_size", 32))
        codebook_quant = (
            {"bits": int(cb_prec.removeprefix("int")), "block_size": cb_block_size}
            if cb_prec != "bf16"
            else None
        )
        quantize_fc = bool(extra_options.get("dspine_quantize_fc", True))
        precision = composite.block_drafter_precision(extra_options, "dspine_precision")

        with open(os.path.join(draft_path, "config.json"), encoding="utf-8") as handle:
            draft_config = json.load(handle)
        checkpoint_draft_limit = int(draft_config["block_size"]) - 1
        if num_draft_tokens is not None and num_draft_tokens > checkpoint_draft_limit:
            raise ValueError(
                f"dspine_num_draft_tokens must not exceed the drafter checkpoint limit ({checkpoint_draft_limit})."
            )
        composite.require_specforge_aux_taps(draft_config["dflash_config"]["target_layer_ids"], cls.display_name)
        return {
            "io_dtype": io_dtype,
            "compute_dtype": drafter_io_dtype,
            "num_draft_tokens": num_draft_tokens,
            "top_k": top_k,
            "precision": precision,
            "quant_config": drafter_quant_config,
            "codebook_quant": codebook_quant,
            "quantize_fc": quantize_fc,
            "shared_weight_policies": shared_weight_policies,
        }

    @classmethod
    def build_constructor_kwargs(cls, composite, attrs: dict) -> dict:
        decoder = composite.decoder
        return {
            "num_draft_tokens": attrs["num_draft_tokens"],
            "top_k": attrs["top_k"],
            "quant": composite.block_drafter_quant(attrs["precision"], attrs.get("quant_config")),
            "quantize_fc": attrs["quantize_fc"],
            "codebook_quant": attrs["codebook_quant"],
            "lm_head_quant": composite.block_drafter_lm_head_quant(),
            "embed_quant": composite.block_drafter_embed_quant(),
            "ep": decoder.ep,
            "compute_dtype": attrs.get("compute_dtype"),
            "target_model": (decoder.embedding_model if decoder.exclude_embeds else decoder).model,
            "exclude_embeds": decoder.exclude_embeds,
        }

    @classmethod
    def disables_prefix_caching_by_default(cls, section: dict) -> bool:
        return section.get("sliding_window", 0) < 0

    def __init__(
        self,
        draft_dir,
        target_dir,
        io_dtype,
        paged_block_size,
        max_position_embeddings,
        filename="dspine.onnx",
        num_draft_tokens=None,
        top_k=None,
        quant=None,
        quantize_fc=True,
        codebook_quant=None,
        lm_head_quant=None,
        embed_quant=None,
        ep="cuda",
        compute_dtype=None,
        target_model=None,
        exclude_embeds=False,
    ):
        self.draft_dir = draft_dir
        self.target_dir = target_dir
        self.target_model = target_model
        self.exclude_embeds = exclude_embeds
        # DSpine's code bridge requires BF16 activations (fc / hidden_norm values exceed FP16 range).
        self.io_dtype = compute_dtype or (ir.DataType.BFLOAT16 if ep == "cuda" else io_dtype)
        self.external_dtype = io_dtype
        if quant is not None:
            self.quant_bits = quant["bits"]
            self.quant_block_size = quant["block_size"]
            self.quant_prepack = quant["prepack"]
        self.quantize_fc = bool(quantize_fc)
        self.codebook_quant = codebook_quant
        self.lm_head_quant = lm_head_quant
        self.embed_quant = embed_quant
        self.filename = filename
        self.paged_block_size = paged_block_size
        self.ep = ep
        # Packed QKV over concat(block, context) avoids an unconsumed q_row_map input during CUDA graph capture.
        self.uses_q_row_map = False

        with open(os.path.join(draft_dir, "config.json"), encoding="utf-8") as handle:
            cfg = json.load(handle)
        self.cfg = cfg
        self.make_drafter_config_init(cfg, max_position_embeddings, num_draft_tokens, top_k)
        super().__init__("dspine_graph", "dspine")

    def make_drafter_config_init(self, cfg, max_position_embeddings, num_draft_tokens, top_k):
        dfl = cfg.get("dflash_config")
        if not isinstance(dfl, dict):
            raise ValueError("DSpine checkpoint config.json is missing 'dflash_config'.")
        self.dflash_config = dfl

        for unsupported_key in ("selector_rank", "selector_top_k", "projector_type", "attention_sink_bias"):
            if dfl.get(unsupported_key):
                raise ValueError(f"Unsupported DSpine dflash_config key '{unsupported_key}'.")
        if dfl.get("conv_kernel_size") or dfl.get("conv_group_size"):
            raise ValueError("DSpine checkpoints do not use grouped draft convolutions.")
        if dfl.get("attention_value_scale") is not None:
            raise ValueError("DSpine does not support attention_value_scale.")
        if dfl.get("selected_prefix_feature_reliability") is not None:
            raise ValueError("DSpine does not support selected_prefix_feature_reliability.")
        if dfl.get("selected_prefix_feature_next_token_rows", False):
            raise ValueError("DSpine serial refinement requires anchor-row semantics.")
        if dfl.get("selected_prefix_terminal", True) is not False:
            raise ValueError("DSpine supports terminal-disabled code bridges (selected_prefix_terminal=false) only.")
        if dfl.get("selected_prefix_decode_mode") != "serial":
            raise ValueError("DSpine requires selected_prefix_decode_mode='serial'.")
        if dfl.get("selected_prefix_feature_writes") is not True:
            raise ValueError("DSpine requires selected_prefix_feature_writes=true.")
        if dfl.get("selected_prefix_feature_write_mode") != "independent":
            raise ValueError("DSpine requires selected_prefix_feature_write_mode='independent'.")
        if not dfl.get("draft_block_causal", False):
            raise ValueError("DSpine requires causal block attention (draft_block_causal=true).")

        self.hidden_size = int(cfg["hidden_size"])
        self.num_layers = int(cfg["num_hidden_layers"])
        self.num_heads = int(cfg["num_attention_heads"])
        self.num_kv_heads = int(cfg["num_key_value_heads"])
        self.head_size = int(cfg["head_dim"])
        self.intermediate_size = int(cfg["intermediate_size"])
        self.vocab_size = int(cfg["vocab_size"])
        if cfg.get("draft_vocab_size") is not None and int(cfg["draft_vocab_size"]) != self.vocab_size:
            raise ValueError(f"DSpine draft_vocab_size ({cfg['draft_vocab_size']}) != vocab_size ({self.vocab_size}).")
        self.rms_eps = float(cfg["rms_norm_eps"])
        self.max_position = int(max_position_embeddings or cfg["max_position_embeddings"])

        rope_parameters = cfg.get("rope_parameters") or {}
        rope_type = str(rope_parameters.get("rope_type", rope_parameters.get("type", "default"))).lower()
        if rope_type != "default" or cfg.get("rope_scaling") is not None:
            raise ValueError(f"DSpine supports default 1D RoPE only, got '{rope_type}'.")
        rope_theta = cfg.get("rope_theta", rope_parameters.get("rope_theta"))
        if rope_theta is None:
            raise ValueError("DSpine config is missing rope_theta.")
        self.rope_theta = float(rope_theta)
        if float(cfg.get("partial_rotary_factor") or 1.0) != 1.0:
            raise ValueError("DSpine requires partial_rotary_factor=1.0.")

        self.sliding_window = self.resolve_sliding_window(cfg)
        self.is_causal = bool(cfg.get("is_causal", True))
        if not self.is_causal:
            raise ValueError("DSpine requires is_causal=true.")

        bridge_cfg = dfl.get("selected_prefix_code_bridge")
        if not isinstance(bridge_cfg, dict):
            raise ValueError("DSpine config is missing dflash_config.selected_prefix_code_bridge.")
        self.code_size = int(bridge_cfg["code_size"])
        self.bridge_rank = int(bridge_cfg["rank"])
        self.bridge_eps = float(bridge_cfg["eps"])
        self.terminal_residual_rank = int(dfl.get("selected_prefix_terminal_residual_rank", 0) or 0)
        if self.terminal_residual_rank != 0:
            raise ValueError("DSpine terminal_residual_rank > 0 is not supported.")

        feature_layers_raw = dfl.get("selected_prefix_feature_layers")
        if not isinstance(feature_layers_raw, list) or not feature_layers_raw:
            raise ValueError("DSpine config must define dflash_config.selected_prefix_feature_layers.")
        self.active_bridge_layers = frozenset(int(x) - 1 for x in feature_layers_raw)
        if not self.active_bridge_layers <= set(range(self.num_layers)):
            raise ValueError(f"selected_prefix_feature_layers out of range: {sorted(self.active_bridge_layers)}")
        if (self.num_layers - 1) not in self.active_bridge_layers:
            raise ValueError("DSpine refines the last layer's write, so the last layer must be active.")

        checkpoint_head_topk = _resolve_dspine_head_topk(cfg, dfl, self.num_layers)
        if top_k is not None:
            top_k = int(top_k)
            if (top_k & (top_k - 1)) != 0 or not 2 <= top_k <= 64:
                raise ValueError(f"DSpine top_k must be a power of two in [2, 64], got {top_k}.")
            self.selector_top_k = top_k
        else:
            self.selector_top_k = checkpoint_head_topk

        self.mask_token_id = int(dfl["mask_token_id"])
        self.validate_token_metadata(cfg, dfl)
        self.target_layer_ids = [int(x) for x in dfl["target_layer_ids"]]
        if not self.target_layer_ids:
            raise ValueError("DSpine checkpoint must define at least one target_layer_ids entry.")

        self.trained_block_size = int(cfg["block_size"])
        if self.trained_block_size < 2:
            raise ValueError(f"DSpine checkpoint block_size must be >= 2, got {self.trained_block_size}.")
        if num_draft_tokens is not None:
            n_draft = int(num_draft_tokens)
            if not 1 <= n_draft < self.trained_block_size:
                raise ValueError(
                    f"num_draft_tokens must be between 1 and {self.trained_block_size - 1}, got {n_draft}."
                )
            self.block_size = n_draft + 1
        else:
            self.block_size = self.trained_block_size
        self.num_draft_tokens = self.block_size - 1
        self.aux_hidden_size = self.hidden_size * len(self.target_layer_ids)

    # ------------------------------------------------------------ rope caches

    def _make_rope_caches(self):
        dim = self.head_size
        inv_freq = 1.0 / (self.rope_theta ** (np.arange(0, dim, 2, dtype=np.float64) / dim))
        pos = np.arange(self.max_position, dtype=np.float64)[:, None]
        freqs = pos * inv_freq[None, :]
        for name, fn in (("dspine.cos_cache", np.cos), ("dspine.sin_cache", np.sin)):
            self.make_initializer(torch.from_numpy(fn(freqs).astype(np.float32)), name, to=self.io_dtype)

    # -------------------------------------------------------- bridge codebook

    def _prepare_bridge_initializers(self, w: dict[str, torch.Tensor]):
        sqrt_c = math.sqrt(self.code_size)
        scaled_cb = (sqrt_c * w["selected_prefix_bridge.codebook"].float()).to(torch.bfloat16).contiguous()
        if self.codebook_quant is None:
            self.make_initializer(scaled_cb, "dspine.bridge.scaled_codebook", to=self.io_dtype)
        else:
            cb_bits = int(self.codebook_quant["bits"])
            cb_bs = int(self.codebook_quant.get("block_size", 32))
            if cb_bits not in (4, 8) or cb_bs not in (16, 32, 64, 128, 256) or self.code_size % cb_bs != 0:
                raise ValueError(f"Unsupported codebook_quant={self.codebook_quant} for code_size={self.code_size}.")
            qweight, scales = CudaQuantizer.matmulnbits_blockwise_quantize(
                scaled_cb,
                cb_bits,
                cb_bs,
                flatten_qweight=True,
                use_ort_quantizer=True,
            )
            self.make_initializer(qweight, f"dspine.bridge.scaled_codebook_Q{cb_bits}")
            self.make_initializer(scales, "dspine.bridge.scaled_codebook_scales", to=self.io_dtype)

        packed_w = torch.cat(
            (
                w["selected_prefix_bridge.gate.weight"],
                w["selected_prefix_bridge.predecessor_gate.weight"],
                w["selected_prefix_bridge.prev.weight"],
            ),
            dim=0,
        ).contiguous()
        self.make_initializer(packed_w.T, "dspine.bridge.packed_weight", to=self.io_dtype)
        self.make_initializer(
            w["selected_prefix_bridge.gate.bias"].contiguous(),
            "dspine.bridge.gate.bias",
            to=self.io_dtype,
        )
        self.make_initializer(
            torch.ones(self.hidden_size, dtype=torch.bfloat16),
            "dspine.bridge.ones_h",
            to=self.io_dtype,
        )
        self.make_initializer(
            torch.ones(self.code_size, dtype=torch.bfloat16),
            "dspine.bridge.ones_c",
            to=self.io_dtype,
        )

    def _gather_scaled_codebook(self, name: str, indices: str, out_shape: list):
        output = self.out(name)
        if self.codebook_quant is None:
            self.make_node("Gather", ["dspine.bridge.scaled_codebook", indices], [output], name=name, axis=0)
        else:
            cb_bits = int(self.codebook_quant["bits"])
            cb_bs = int(self.codebook_quant.get("block_size", 32))
            self.make_node(
                "GatherBlockQuantized",
                [f"dspine.bridge.scaled_codebook_Q{cb_bits}", indices, "dspine.bridge.scaled_codebook_scales"],
                [output],
                name=name,
                domain="com.microsoft",
                bits=cb_bits,
                block_size=cb_bs,
                gather_axis=0,
                quantize_axis=1,
            )
        self.make_value(output, self.io_dtype, out_shape)
        return output

    # ------------------------------------------------------------------ graph

    def make_model(self):
        w = self.load_drafter_weights()
        self.declare_io()
        self._make_rope_caches()
        self._prepare_bridge_initializers(w)

        rows_q = "num_block"
        t_blk = self.block_size
        n_spec = self.num_draft_tokens

        # --- context path: fc -> hidden_norm ---
        aux = self.unary(
            "Cast",
            "/dspine/aux/Cast",
            "aux_hidden_states",
            self.io_dtype,
            ["num_ctx", self.aux_hidden_size],
            to=self.io_dtype,
        )
        ctx = self.matmul(
            "/dspine/fc/MatMul",
            aux,
            w["fc.weight"],
            self.aux_hidden_size,
            self.hidden_size,
            "num_ctx",
            quantize=self.quantize_fc,
        )
        ctx_n = self.rms_norm("/dspine/hidden_norm", ctx, w["hidden_norm.weight"], "num_ctx")

        # --- query path + shared anchor codebook lookup ---
        emb_ext = self.make_embedding("/dspine/embed_tokens/Gather", rows_q)
        emb = self.unary(
            "Cast",
            "/dspine/embed_tokens/Cast",
            emb_ext,
            self.io_dtype,
            [rows_q, self.hidden_size],
            to=self.io_dtype,
        )

        ids_2d = self.reshape(
            "/dspine/anchors/ids_Reshape",
            "input_ids",
            [-1, t_blk],
            ir.DataType.INT64,
            ["batch_size", t_blk],
        )
        anchors_2d = self.make_slice_range(
            "/dspine/anchors/Slice",
            ids_2d,
            0,
            1,
            1,
            ir.DataType.INT64,
            ["batch_size", 1],
        )
        anchor_codes = self._gather_scaled_codebook(
            "/dspine/anchors/codebook_Gather",
            anchors_2d,
            ["batch_size", 1, self.code_size],
        )

        residual = emb
        x_in = self.rms_norm("/dspine/layers.0/input_layernorm", emb, w["layers.0.input_layernorm.weight"], rows_q)
        input_normed = True
        hidden_out = x_in
        last_stash = None

        for i in range(self.num_layers):
            p = f"/dspine/layers.{i}"
            if not input_normed:
                x_in, residual = self.skip_rms_norm(
                    f"{p}/input_layernorm",
                    residual,
                    hidden_out,
                    w[f"layers.{i}.input_layernorm.weight"],
                    rows_q,
                )
            attn_out = self._make_attention(i, x_in, ctx_n, rows_q)
            y, residual = self.skip_rms_norm(
                f"{p}/post_attention_layernorm",
                residual,
                attn_out,
                w[f"layers.{i}.post_attention_layernorm.weight"],
                rows_q,
            )
            hidden_out = self._make_mlp(i, y, w, rows_q)

            if i in self.active_bridge_layers:
                is_last = i == self.num_layers - 1
                next_norm_w = w["norm.weight"] if is_last else w[f"layers.{i + 1}.input_layernorm.weight"]
                x_in, residual, stash = self._make_bridge(
                    i,
                    hidden_out,
                    residual,
                    anchor_codes,
                    next_norm_w,
                    w,
                    rows_q,
                    is_last=is_last,
                )
                input_normed = True
                if is_last:
                    last_stash = stash
            else:
                input_normed = False

        if last_stash is None:
            raise RuntimeError("DSpine's final layer must end with an active code-bridge write.")

        # x_in on the final layer is already normed over the proposal rows [batch_size * n_spec, hidden_size].
        self.make_candidates_and_refinement(x_in, last_stash, anchors_2d, w, n_spec)
        self.graph.sort()
        return self.model

    def _make_attention(self, i: int, x: str, ctx_n: str, rows_q: str) -> str:
        p = f"/dspine/layers.{i}"
        w = self.weights
        query = self.make_packed_qkv(i, x, ctx_n)

        q_norm = self.make_initializer(
            w[f"layers.{i}.self_attn.q_norm.weight"],
            f"dspine.layers.{i}.self_attn.q_norm.weight",
            to=self.io_dtype,
        )
        k_norm = self.make_initializer(
            w[f"layers.{i}.self_attn.k_norm.weight"],
            f"dspine.layers.{i}.self_attn.k_norm.weight",
            to=self.io_dtype,
        )

        attn_name = f"{p}/attn/PagedAttention"
        attn_out = self.out(attn_name)
        self.make_node(
            "PagedAttention",
            [
                query,
                "",
                "",
                f"past_key_values.{i}.key",
                f"past_key_values.{i}.value",
                "cumulative_sequence_lengths",
                "past_sequence_lengths",
                "block_table",
                "dspine.cos_cache",
                "dspine.sin_cache",
                "",  # slot_mapping derived from block_table + past_sequence_lengths
                "",  # head_sink
                q_norm,
                k_norm,
                "",
                "",  # k_scale / v_scale
                "attention_metadata" if self.ep == "cuda" else "",
            ],
            [attn_out, f"present.{i}.key", f"present.{i}.value"],
            name=attn_name,
            domain="com.microsoft",
            num_heads=self.num_heads,
            kv_num_heads=self.num_kv_heads,
            local_window_size=self.sliding_window,
            is_causal=1,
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

    def make_packed_qkv(self, i: int, x: str, ctx_n: str) -> str:
        p = f"/dspine/layers.{i}"
        w = self.weights
        rows = self.make_concat(
            f"{p}/attn/qkv_rows/Concat",
            [x, ctx_n],
            self.io_dtype,
            ["num_rows", self.hidden_size],
            axis=0,
        )
        qkv_dim = (self.num_heads + 2 * self.num_kv_heads) * self.head_size
        qkv = self.matmul(
            f"{p}/attn/qkv_proj/MatMul",
            rows,
            torch.cat([w[f"layers.{i}.self_attn.{proj}.weight"] for proj in ("q_proj", "k_proj", "v_proj")], dim=0),
            self.hidden_size,
            qkv_dim,
            "num_rows",
        )
        return self.binary(
            "Gather",
            f"{p}/attn/qkv_gather",
            qkv,
            "qkv_row_map",
            self.io_dtype,
            ["num_tokens", qkv_dim],
        )

    def _make_mlp(self, i: int, x: str, w: dict[str, torch.Tensor], rows_q: str) -> str:
        p = f"/dspine/layers.{i}/mlp"
        gate_up = self.matmul(
            f"{p}/gate_up_proj/MatMul",
            x,
            torch.cat((w[f"layers.{i}.mlp.gate_proj.weight"], w[f"layers.{i}.mlp.up_proj.weight"]), dim=0),
            self.hidden_size,
            2 * self.intermediate_size,
            rows_q,
        )
        if self.ep == "cuda":
            prod = self.out(f"{p}/act/SwiGLU")
            self.make_node(
                "SwiGLU",
                [gate_up],
                [prod],
                name=f"{p}/act/SwiGLU",
                domain="com.microsoft",
                round_activation=1,
            )
            self.make_value(prod, self.io_dtype, [rows_q, self.intermediate_size])
        else:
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
            silu = self.make_silu(f"{p}/act", gate, self.io_dtype, [rows_q, self.intermediate_size])
            prod = self.binary("Mul", f"{p}/act/MulUp", silu, up, self.io_dtype, [rows_q, self.intermediate_size])
        return self.matmul(
            f"{p}/down_proj/MatMul",
            prod,
            w[f"layers.{i}.mlp.down_proj.weight"],
            self.intermediate_size,
            self.hidden_size,
            rows_q,
        )

    def _make_bridge(
        self,
        layer: int,
        hidden: str,
        residual: str,
        anchor_codes: str,
        next_norm_w: torch.Tensor,
        w: dict[str, torch.Tensor],
        rows_q: str,
        *,
        is_last: bool,
    ):
        """Emit one fused post-layer DSpine code-bridge write.

        Bridge weights stay dense BF16 even when the draft backbone is quantized, matching
        ``dspine_mlx.model.quantize_draft``. Pre-write RMS and code L2-normalization each fuse into
        a single ``SimplifiedLayerNormalization`` kernel (since ``x / sqrt(mean(x^2) + eps) ==
        sqrt(C) * x / sqrt(sum(x^2) + C * eps)``), and the post-write residual add + next-layer
        RMSNorm fuses into ``SkipSimplifiedLayerNormalization``.
        """
        p = f"/dspine/layers.{layer}/bridge"
        h = self.hidden_size
        c = self.code_size
        r = self.bridge_rank
        t_blk = self.block_size
        n_spec = self.num_draft_tokens

        # 1. Pre-write raw sum and fused RMS normalization + inverse-RMS stash.
        raw = self.binary("Add", f"{p}/raw/Add", hidden, residual, self.io_dtype, [rows_q, h])
        normalized = self.out(f"{p}/rms/Norm")
        inv_rms = f"{p}/rms/inv_rms"
        self.make_node(
            "SimplifiedLayerNormalization",
            [raw, "dspine.bridge.ones_h"],
            [normalized, inv_rms],
            name=f"{p}/rms/SimplifiedLayerNormalization",
            axis=-1,
            epsilon=1e-12,
            stash_type=1,
        )
        self.make_value(normalized, self.io_dtype, [rows_q, h])
        self.make_value(inv_rms, ir.DataType.FLOAT, [rows_q, 1])
        rms_f = self.unary("Reciprocal", f"{p}/rms/Reciprocal", inv_rms, ir.DataType.FLOAT, [rows_q, 1])
        rms = (
            rms_f
            if self.io_dtype == ir.DataType.FLOAT
            else self.unary("Cast", f"{p}/rms/CastRms", rms_f, self.io_dtype, [rows_q, 1], to=self.io_dtype)
        )

        # 2. Read projection on proposal rows 1..T-1 -> fused sqrt(C)*L2Norm via RMSNorm(ones_c).
        norm_3d = self.reshape(
            f"{p}/read/norm_Reshape", normalized, [-1, t_blk, h], self.io_dtype, ["batch_size", t_blk, h]
        )
        norm_tail = self.make_slice_range(
            f"{p}/read/TailSlice", norm_3d, 1, t_blk, 1, self.io_dtype, ["batch_size", n_spec, h]
        )
        norm_tail_2d = self.reshape(
            f"{p}/read/FlattenTail", norm_tail, [-1, h], self.io_dtype, ["num_sample", h]
        )
        read_w = (
            w["selected_prefix_bridge.read_weight"]
            if layer == self.num_layers - 1
            else w["selected_prefix_bridge.early_read_weights"][layer]
        )
        projected = self.matmul(
            f"{p}/read/MatMul",
            norm_tail_2d,
            read_w,
            h,
            c,
            "num_sample",
            weight_name=f"dspine.bridge.layers.{layer}.read_weight",
            quantize=False,
        )
        proj_3d = self.reshape(
            f"{p}/read/proj_Reshape", projected, [-1, n_spec, c], self.io_dtype, ["batch_size", n_spec, c]
        )
        pred_codes = self.out(f"{p}/codes/Norm")
        self.make_node(
            "SimplifiedLayerNormalization",
            [proj_3d, "dspine.bridge.ones_c"],
            [pred_codes],
            name=f"{p}/codes/SimplifiedLayerNormalization",
            axis=-1,
            epsilon=1e-12,
            stash_type=1,
        )
        self.make_value(pred_codes, self.io_dtype, ["batch_size", n_spec, c])
        codes_3d = self.make_concat(
            f"{p}/codes/Concat",
            [anchor_codes, pred_codes],
            self.io_dtype,
            ["batch_size", t_blk, c],
            axis=1,
        )
        codes = self.reshape(f"{p}/codes/Flatten", codes_3d, [-1, c], self.io_dtype, [rows_q, c])

        # 3. Packed [G_q; G_p; A] projection and causal adjacent message (i-1 -> i).
        packed = self.binary(
            "MatMul",
            f"{p}/packed/MatMul",
            codes,
            "dspine.bridge.packed_weight",
            self.io_dtype,
            [rows_q, 3 * r],
        )
        packed_3d = self.reshape(
            f"{p}/packed/Reshape",
            packed,
            [-1, t_blk, 3 * r],
            self.io_dtype,
            ["batch_size", t_blk, 3 * r],
        )
        q_all, s_all, v_all = (
            self.out(f"{p}/packed/q"),
            self.out(f"{p}/packed/s"),
            self.out(f"{p}/packed/v"),
        )
        self.make_node(
            "Split",
            [packed_3d, self.const([r, r, r])],
            [q_all, s_all, v_all],
            name=f"{p}/packed/Split",
            axis=-1,
        )
        for part in (q_all, s_all, v_all):
            self.make_value(part, self.io_dtype, ["batch_size", t_blk, r])

        q_recv = self.make_slice_range(
            f"{p}/msg/q_Slice", q_all, 1, t_blk, 1, self.io_dtype, ["batch_size", n_spec, r]
        )
        s_send = self.make_slice_range(
            f"{p}/msg/s_Slice", s_all, 0, n_spec, 1, self.io_dtype, ["batch_size", n_spec, r]
        )
        v_send = self.make_slice_range(
            f"{p}/msg/v_Slice", v_all, 0, n_spec, 1, self.io_dtype, ["batch_size", n_spec, r]
        )
        qs_sum = self.binary(
            "Add", f"{p}/msg/AddQS", q_recv, s_send, self.io_dtype, ["batch_size", n_spec, r]
        )
        gate_pre = self.binary(
            "Add",
            f"{p}/msg/AddBias",
            qs_sum,
            "dspine.bridge.gate.bias",
            self.io_dtype,
            ["batch_size", n_spec, r],
        )
        gate = self.unary("Sigmoid", f"{p}/msg/Sigmoid", gate_pre, self.io_dtype, ["batch_size", n_spec, r])
        msg_tail = self.binary("Mul", f"{p}/msg/Mul", gate, v_send, self.io_dtype, ["batch_size", n_spec, r])

        # 4. Feature write + fused SkipSimplifiedLayerNormalization into next layer or final norm.
        write_w = w["selected_prefix_bridge.feature_write_weights"][layer]
        if is_last:
            msg_flat = self.reshape(f"{p}/msg/Flatten", msg_tail, [-1, r], self.io_dtype, ["num_sample", r])
            delta_tail = self.matmul(
                f"{p}/write/MatMul",
                msg_flat,
                write_w,
                r,
                h,
                "num_sample",
                weight_name=f"dspine.bridge.layers.{layer}.write_weight",
                quantize=False,
            )
            raw_3d = self.reshape(
                f"{p}/finish/raw_Reshape", raw, [-1, t_blk, h], self.io_dtype, ["batch_size", t_blk, h]
            )
            rms_3d = self.reshape(
                f"{p}/finish/rms_Reshape", rms, [-1, t_blk, 1], self.io_dtype, ["batch_size", t_blk, 1]
            )
            raw_tail = self.make_slice_range(
                f"{p}/finish/raw_TailSlice", raw_3d, 1, t_blk, 1, self.io_dtype, ["batch_size", n_spec, h]
            )
            rms_tail = self.make_slice_range(
                f"{p}/finish/rms_TailSlice", rms_3d, 1, t_blk, 1, self.io_dtype, ["batch_size", n_spec, 1]
            )
            raw_tail_2d = self.reshape(
                f"{p}/finish/FlattenRaw", raw_tail, [-1, h], self.io_dtype, ["num_sample", h]
            )
            rms_tail_2d = self.reshape(
                f"{p}/finish/FlattenRms", rms_tail, [-1, 1], self.io_dtype, ["num_sample", 1]
            )
            scaled_delta = self.binary(
                "Mul", f"{p}/finish/MulRms", delta_tail, rms_tail_2d, self.io_dtype, ["num_sample", h]
            )
            normed, hsel_in = self.skip_rms_norm("/dspine/norm", raw_tail_2d, scaled_delta, next_norm_w, "num_sample")
            stash = {"raw_tail": raw_tail, "rms_tail": rms_tail, "q_recv": q_recv}
            return normed, hsel_in, stash

        q_anchor = self.make_slice_range(
            f"{p}/msg/zero_Slice", q_all, 0, 1, 1, self.io_dtype, ["batch_size", 1, r]
        )
        zero_anchor = self.binary(
            "Sub", f"{p}/msg/zero_Sub", q_anchor, q_anchor, self.io_dtype, ["batch_size", 1, r]
        )
        msg_3d = self.make_concat(
            f"{p}/msg/Concat", [zero_anchor, msg_tail], self.io_dtype, ["batch_size", t_blk, r], axis=1
        )
        msg_flat = self.reshape(f"{p}/msg/Flatten", msg_3d, [-1, r], self.io_dtype, [rows_q, r])
        delta = self.matmul(
            f"{p}/write/MatMul",
            msg_flat,
            write_w,
            r,
            h,
            rows_q,
            weight_name=f"dspine.bridge.layers.{layer}.write_weight",
            quantize=False,
        )
        scaled_delta = self.binary("Mul", f"{p}/finish/MulRms", delta, rms, self.io_dtype, [rows_q, h])
        normed, out = self.skip_rms_norm(
            f"/dspine/layers.{layer + 1}/input_layernorm",
            raw,
            scaled_delta,
            next_norm_w,
            rows_q,
        )
        return normed, out, None

    # ------------------------------------------------- refinement tail & head

    def _uses_sm80_prepacked_lm_head_perm(self, w: dict[str, torch.Tensor]) -> bool:
        if "lm_head.qweight" in w or "lm_head.MatMul.fp8_weight" in self.values or self.lm_head_quant is None:
            return False
        bits = int(self.lm_head_quant["bits"])
        bs = int(self.lm_head_quant["block_size"])
        prepack = int(self.lm_head_quant.get("prepack", 0))
        return prepack == 1 and bits == 4 and bs >= 32 and self.hidden_size % 64 == 0

    @staticmethod
    def _permute_sm80_int4_cols(tensor: torch.Tensor) -> torch.Tensor:
        h = tensor.shape[-1]
        return tensor.reshape(*tensor.shape[:-1], h // 32, 4, 8).transpose(-2, -1).reshape(tensor.shape).contiguous()

    def _ensure_uint4_lut(self) -> str:
        name = "dspine.refine.uint4_lut"
        if name not in self.values:
            b = np.arange(256, dtype=np.int32)
            lut = np.stack([(b & 0xF) - 8, ((b >> 4) & 0xF) - 8], axis=-1).astype(np.float32)
            self.make_initializer(torch.from_numpy(lut), name, to=self.io_dtype)
        return name

    def _make_candidate_head_rows(
        self,
        cand_flat: str,
        w: dict[str, torch.Tensor],
        top_k: int,
    ) -> str:
        """Gather and dequantize ``[num_sample, top_k, hidden_size]`` LM-head rows in ``io_dtype``."""
        p = "/dspine/refine/head_rows"
        h = self.hidden_size
        dt = self.io_dtype

        if "lm_head.qweight" in w:
            q_rows = self.binary(
                "Gather",
                f"{p}/qweight_Gather",
                "lm_head.MatMul.weight_Q8",
                cand_flat,
                ir.DataType.UINT8,
                ["num_cand", h // 32, 32],
                axis=0,
            )
            q_f = self.unary("Cast", f"{p}/qweight_Cast", q_rows, dt, ["num_cand", h // 32, 32], to=dt)
            q_centered = self.binary(
                "Sub",
                f"{p}/qweight_Sub",
                q_f,
                self.const(np.float32(128.0), dt),
                dt,
                ["num_cand", h // 32, 32],
            )
            sc_dtype = self.values["lm_head.MatMul.weight_scales"].dtype
            sc = self.binary(
                "Gather",
                f"{p}/scales_Gather",
                "lm_head.MatMul.weight_scales",
                cand_flat,
                sc_dtype,
                ["num_cand", h // 32],
                axis=0,
            )
            sc_io = sc if sc_dtype == dt else self.unary("Cast", f"{p}/scales_Cast", sc, dt, ["num_cand", h // 32], to=dt)
            sc_3d = self.reshape(f"{p}/scales_Reshape", sc_io, [-1, h // 32, 1], dt, ["num_cand", h // 32, 1])
            deq = self.binary("Mul", f"{p}/Mul", q_centered, sc_3d, dt, ["num_cand", h // 32, 32])
            return self.reshape(f"{p}/Reshape", deq, [-1, top_k, h], dt, ["num_sample", top_k, h])

        if "lm_head.MatMul.fp8_weight" in self.values:
            fp8_dtype = self.values["lm_head.MatMul.fp8_weight"].dtype
            q_rows = self.binary(
                "Gather",
                f"{p}/fp8_Gather",
                "lm_head.MatMul.fp8_weight",
                cand_flat,
                fp8_dtype,
                ["num_cand", h],
                axis=0,
            )
            q_io = self.unary("Cast", f"{p}/fp8_Cast", q_rows, dt, ["num_cand", h], to=dt)
            sc = self.binary(
                "Gather",
                f"{p}/fp8_scales_Gather",
                "lm_head.MatMul.fp8_weight_scale",
                cand_flat,
                ir.DataType.FLOAT,
                ["num_cand", 1],
                axis=0,
            )
            sc_io = sc if dt == ir.DataType.FLOAT else self.unary("Cast", f"{p}/fp8_scales_Cast", sc, dt, ["num_cand", 1], to=dt)
            deq = self.binary("Mul", f"{p}/fp8_Mul", q_io, sc_io, dt, ["num_cand", h])
            return self.reshape(f"{p}/Reshape", deq, [-1, top_k, h], dt, ["num_sample", top_k, h])

        if self.lm_head_quant is None:
            cols = self.binary(
                "Gather",
                f"{p}/dense_Gather",
                "lm_head.MatMul.weight",
                cand_flat,
                self.external_dtype,
                [h, "num_cand"],
                axis=1,
            )
            rows_2d = self.unary(
                "Transpose",
                f"{p}/dense_Transpose",
                cols,
                self.external_dtype,
                ["num_cand", h],
                perm=[1, 0],
            )
            rows_io = (
                rows_2d
                if self.external_dtype == dt
                else self.unary("Cast", f"{p}/dense_Cast", rows_2d, dt, ["num_cand", h], to=dt)
            )
            return self.reshape(f"{p}/Reshape", rows_io, [-1, top_k, h], dt, ["num_sample", top_k, h])

        bits = int(self.lm_head_quant["bits"])
        bs = int(self.lm_head_quant["block_size"])
        prepack = int(self.lm_head_quant.get("prepack", 0))
        qweight_name = f"lm_head.MatMul.weight_Q{bits}"
        scales_name = "lm_head.MatMul.weight_scales"
        num_blocks_k = h // bs

        sc = self.binary(
            "Gather",
            f"{p}/scales_Gather",
            scales_name,
            cand_flat,
            self.external_dtype,
            ["num_cand", num_blocks_k],
            axis=0,
        )
        sc_io = (
            sc
            if self.external_dtype == dt
            else self.unary("Cast", f"{p}/scales_Cast", sc, dt, ["num_cand", num_blocks_k], to=dt)
        )
        sc_3d = self.reshape(f"{p}/scales_Reshape", sc_io, [-1, num_blocks_k, 1], dt, ["num_cand", num_blocks_k, 1])

        if prepack == 0:
            blob_size = bs * bits // 8
            q_rows = self.binary(
                "Gather",
                f"{p}/qweight_Gather",
                qweight_name,
                cand_flat,
                ir.DataType.UINT8,
                ["num_cand", num_blocks_k, blob_size],
                axis=0,
            )
            if bits == 4:
                lut = self._ensure_uint4_lut()
                q_i32 = self.unary(
                    "Cast",
                    f"{p}/qweight_CastI32",
                    q_rows,
                    ir.DataType.INT32,
                    ["num_cand", num_blocks_k, blob_size],
                    to=ir.DataType.INT32,
                )
                pair = self.binary(
                    "Gather",
                    f"{p}/lut_Gather",
                    lut,
                    q_i32,
                    dt,
                    ["num_cand", num_blocks_k, blob_size, 2],
                    axis=0,
                )
                unpacked = self.reshape(
                    f"{p}/lut_Reshape", pair, [-1, num_blocks_k, bs], dt, ["num_cand", num_blocks_k, bs]
                )
            elif bits == 8:
                q_io = self.unary(
                    "Cast",
                    f"{p}/qweight_Cast",
                    q_rows,
                    dt,
                    ["num_cand", num_blocks_k, bs],
                    to=dt,
                )
                unpacked = self.binary(
                    "Sub",
                    f"{p}/qweight_Sub",
                    q_io,
                    self.const(np.float32(128.0), dt),
                    dt,
                    ["num_cand", num_blocks_k, bs],
                )
            else:
                raise ValueError(f"Unsupported non-prepacked LM-head bit width: {bits}.")
            deq = self.binary("Mul", f"{p}/Mul", unpacked, sc_3d, dt, ["num_cand", num_blocks_k, bs])
            return self.reshape(f"{p}/Reshape", deq, [-1, top_k, h], dt, ["num_sample", top_k, h])

        if prepack == 1 and bits == 4 and bs >= 32:
            if h % 64 != 0:
                raise ValueError(f"SM80 prepacked INT4 LM-head gather requires hidden_size % 64 == 0, got {h}.")
            lut = self._ensure_uint4_lut()
            c4 = self.const(4)
            tile_idx = self.binary("Div", f"{p}/tile_Div", cand_flat, c4, ir.DataType.INT64, ["num_cand"])
            tile_base = self.binary("Mul", f"{p}/tile_Mul", tile_idx, c4, ir.DataType.INT64, ["num_cand"])
            tile_base_2d = self.reshape(f"{p}/tile_Reshape", tile_base, [-1, 1], ir.DataType.INT64, ["num_cand", 1])
            row_idx4 = self.binary(
                "Add",
                f"{p}/tile_AddOffsets",
                tile_base_2d,
                self.const([0, 1, 2, 3]),
                ir.DataType.INT64,
                ["num_cand", 4],
            )
            tile4 = self.binary(
                "Gather",
                f"{p}/tile_Gather",
                qweight_name,
                row_idx4,
                ir.DataType.UINT8,
                ["num_cand", 4, num_blocks_k, bs // 2],
                axis=0,
            )
            tile4_flat = self.reshape(
                f"{p}/tile64_Flatten",
                tile4,
                [-1, 32],
                ir.DataType.UINT8,
                ["num_cand_chunks_x4", 32],
            )
            num_chunks64 = h // 64
            cand_stride = self.const(num_chunks64 * 4)
            cand_shape = self.unary("Shape", f"{p}/cand_Shape", cand_flat, ir.DataType.INT64, [1])
            cand_count = self.binary("Gather", f"{p}/cand_Count", cand_shape, self.const(0), ir.DataType.INT64, [])
            cand_limit = self.binary("Mul", f"{p}/cand_Limit", cand_count, cand_stride, ir.DataType.INT64, [])
            base_seq = self.out(f"{p}/cand_Range")
            self.make_node(
                "Range",
                [self.const(0), cand_limit, cand_stride],
                [base_seq],
                name=f"{p}/cand_Range",
            )
            self.make_value(base_seq, ir.DataType.INT64, ["num_cand"])
            rem = self.binary("Mod", f"{p}/rem_Mod", cand_flat, c4, ir.DataType.INT64, ["num_cand"])
            row_base = self.binary("Add", f"{p}/sel_AddBase", base_seq, rem, ir.DataType.INT64, ["num_cand"])
            row_base_2d = self.reshape(f"{p}/sel_ReshapeBase", row_base, [-1, 1], ir.DataType.INT64, ["num_cand", 1])
            chunk_offsets = self.const(np.arange(num_chunks64, dtype=np.int64) * 4)
            sel_idx = self.binary(
                "Add",
                f"{p}/sel_AddChunk",
                row_base_2d,
                chunk_offsets,
                ir.DataType.INT64,
                ["num_cand", num_chunks64],
            )
            sel_3d = self.binary(
                "Gather",
                f"{p}/sel_Gather",
                tile4_flat,
                sel_idx,
                ir.DataType.UINT8,
                ["num_cand", num_chunks64, 32],
                axis=0,
            )
            sel_i32 = self.unary(
                "Cast",
                f"{p}/sel_CastI32",
                sel_3d,
                ir.DataType.INT32,
                ["num_cand", h // 64, 32],
                to=ir.DataType.INT32,
            )
            pair = self.binary(
                "Gather",
                f"{p}/lut_Gather",
                lut,
                sel_i32,
                dt,
                ["num_cand", h // 64, 32, 2],
                axis=0,
            )
            unpacked = self.reshape(
                f"{p}/unpacked_Reshape",
                pair,
                [-1, num_blocks_k, bs],
                dt,
                ["num_cand", num_blocks_k, bs],
            )
            # No runtime unpermute needed: normalized query columns are pre-permuted into SM80 nibble order.
            deq = self.binary("Mul", f"{p}/Mul", unpacked, sc_3d, dt, ["num_cand", num_blocks_k, bs])
            return self.reshape(f"{p}/Reshape", deq, [-1, top_k, h], dt, ["num_sample", top_k, h])

        raise ValueError(
            f"Unsupported DSpine LM-head quantization layout: bits={bits}, block_size={bs}, prepack={prepack}."
        )

    def make_candidates_and_refinement(
        self,
        hsel: str,
        stash: dict[str, str],
        anchors_2d: str,
        w: dict[str, torch.Tensor],
        n_spec: int,
    ):
        """Pass-1 top-K selection + Tensor-Core Pass-2 serial last-write refinement lattice."""
        top_k = self.selector_top_k
        h = self.hidden_size
        c = self.code_size
        r = self.bridge_rank
        dt = self.io_dtype
        use_sm80_perm = self._uses_sm80_prepacked_lm_head_perm(w)

        # Pass 1: shared LM head -> top-K candidates sorted ascending by token ID.
        logits = self.make_lm_head(hsel, "num_sample")
        logits32 = self.unary(
            "Cast",
            "/dspine/topk/Cast",
            logits,
            ir.DataType.FLOAT,
            ["num_sample", self.vocab_size],
            to=ir.DataType.FLOAT,
        )
        vals, idx = "/dspine/topk/values", "/dspine/topk/indices"
        self.make_node(
            "TopK",
            [logits32, self.const([top_k])],
            [vals, idx],
            name="/dspine/topk/TopK",
            axis=-1,
            largest=1,
            sorted=1,
        )
        self.make_value(vals, ir.DataType.FLOAT, ["num_sample", top_k])
        self.make_value(idx, ir.DataType.INT64, ["num_sample", top_k])

        if self.vocab_size >= (1 << 24):
            raise ValueError(f"Vocabulary size {self.vocab_size} exceeds exact float32 integer range for candidate sort.")
        idx_f = self.unary(
            "Cast", "/dspine/topk/sort_CastIn", idx, ir.DataType.FLOAT, ["num_sample", top_k], to=ir.DataType.FLOAT
        )
        sorted_f, sorted_order = "/dspine/topk/sorted_f", "/dspine/topk/sorted_order"
        self.make_node(
            "TopK",
            [idx_f, self.const([top_k])],
            [sorted_f, sorted_order],
            name="/dspine/topk/SortAsc",
            axis=-1,
            largest=0,
            sorted=1,
        )
        self.make_value(sorted_f, ir.DataType.FLOAT, ["num_sample", top_k])
        self.make_value(sorted_order, ir.DataType.INT64, ["num_sample", top_k])
        cand_2d = self.unary(
            "Cast",
            "/dspine/topk/sort_CastOut",
            sorted_f,
            ir.DataType.INT64,
            ["num_sample", top_k],
            to=ir.DataType.INT64,
        )
        cand = self.reshape(
            "/dspine/topk/cand",
            cand_2d,
            [-1, n_spec, top_k],
            ir.DataType.INT64,
            ["batch_size", n_spec, top_k],
        )
        cand_flat = self.reshape("/dspine/topk/cand_flat", cand_2d, [-1], ir.DataType.INT64, ["num_cand"])

        # Predecessor sender token IDs: anchor at slot 0, cand[slot - 1] at slots 1..n_spec-1.
        anchor_3d = self.reshape(
            "/dspine/refine/anchor_3d", anchors_2d, [-1, 1, 1], ir.DataType.INT64, ["batch_size", 1, 1]
        )
        anchor_tiled = self.binary(
            "Tile",
            "/dspine/refine/anchor_Tile",
            anchor_3d,
            self.const([1, 1, top_k]),
            ir.DataType.INT64,
            ["batch_size", 1, top_k],
        )
        if n_spec > 1:
            prev_tail = self.make_slice_range(
                "/dspine/refine/prev_Slice",
                cand,
                0,
                n_spec - 1,
                1,
                ir.DataType.INT64,
                ["batch_size", n_spec - 1, top_k],
            )
            sid = self.make_concat(
                "/dspine/refine/sid_Concat",
                [anchor_tiled, prev_tail],
                ir.DataType.INT64,
                ["batch_size", n_spec, top_k],
                axis=1,
            )
        else:
            sid = anchor_tiled
        sid_flat = self.reshape("/dspine/refine/sid_flat", sid, [-1], ir.DataType.INT64, ["num_cand"])

        # Tensor-Core redo of the last code-bridge write per sender candidate.
        e_io = self._gather_scaled_codebook("/dspine/refine/codebook_Gather", sid_flat, ["num_cand", c])

        pv_w_t = torch.cat(
            (
                w["selected_prefix_bridge.predecessor_gate.weight"],
                w["selected_prefix_bridge.prev.weight"],
            ),
            dim=0,
        ).T.contiguous()
        self.make_initializer(pv_w_t, "dspine.refine.pv_weight_t", to=dt)
        gv = self.binary(
            "MatMul",
            "/dspine/refine/pv_MatMul",
            e_io,
            "dspine.refine.pv_weight_t",
            dt,
            ["num_cand", 2 * r],
        )
        gv_4d = self.reshape(
            "/dspine/refine/pv_Reshape",
            gv,
            [-1, n_spec, top_k, 2 * r],
            dt,
            ["batch_size", n_spec, top_k, 2 * r],
        )
        g_send, v_send = self.out("/dspine/refine/g_send"), self.out("/dspine/refine/v_send")
        self.make_node(
            "Split",
            [gv_4d, self.const([r, r])],
            [g_send, v_send],
            name="/dspine/refine/pv_Split",
            axis=-1,
        )
        self.make_value(g_send, dt, ["batch_size", n_spec, top_k, r])
        self.make_value(v_send, dt, ["batch_size", n_spec, top_k, r])

        q_4d = self.reshape(
            "/dspine/refine/q_Reshape",
            stash["q_recv"],
            [-1, n_spec, 1, r],
            dt,
            ["batch_size", n_spec, 1, r],
        )
        qg = self.binary(
            "Add", "/dspine/refine/AddQG", q_4d, g_send, dt, ["batch_size", n_spec, top_k, r]
        )
        gate_pre = self.binary(
            "Add",
            "/dspine/refine/AddBias",
            qg,
            "dspine.bridge.gate.bias",
            dt,
            ["batch_size", n_spec, top_k, r],
        )
        gate = self.unary(
            "Sigmoid", "/dspine/refine/Sigmoid", gate_pre, dt, ["batch_size", n_spec, top_k, r]
        )
        msg_4d = self.binary(
            "Mul", "/dspine/refine/MulMsg", gate, v_send, dt, ["batch_size", n_spec, top_k, r]
        )
        msg_2d = self.reshape("/dspine/refine/msg_Flatten", msg_4d, [-1, r], dt, ["num_cand", r])

        write_last_t = w["selected_prefix_bridge.feature_write_weights"][-1].T.contiguous()
        norm_w = w["norm.weight"].contiguous()
        raw_tail_src = stash["raw_tail"]
        if use_sm80_perm:
            write_last_t = self._permute_sm80_int4_cols(write_last_t)
            norm_w = self._permute_sm80_int4_cols(norm_w)
            raw_p4 = self.reshape(
                "/dspine/refine/raw_perm_Reshape",
                raw_tail_src,
                [-1, h // 32, 4, 8],
                dt,
                ["num_sample", h // 32, 4, 8],
            )
            raw_tail_src = self.unary(
                "Transpose",
                "/dspine/refine/raw_perm_Transpose",
                raw_p4,
                dt,
                ["num_sample", h // 32, 8, 4],
                perm=[0, 1, 3, 2],
            )

        self.make_initializer(write_last_t, "dspine.refine.write_last_t", to=dt)
        delta_2d = self.binary(
            "MatMul",
            "/dspine/refine/write_MatMul",
            msg_2d,
            "dspine.refine.write_last_t",
            dt,
            ["num_cand", h],
        )
        delta_4d = self.reshape(
            "/dspine/refine/write_Reshape",
            delta_2d,
            [-1, n_spec, top_k, h],
            dt,
            ["batch_size", n_spec, top_k, h],
        )

        raw_4d = self.reshape(
            "/dspine/refine/raw_Reshape",
            raw_tail_src,
            [-1, n_spec, 1, h],
            dt,
            ["batch_size", n_spec, 1, h],
        )
        rms_4d = self.reshape(
            "/dspine/refine/rms_Reshape",
            stash["rms_tail"],
            [-1, n_spec, 1, 1],
            dt,
            ["batch_size", n_spec, 1, 1],
        )
        scaled_delta = self.binary(
            "Mul",
            "/dspine/refine/MulRms",
            rms_4d,
            delta_4d,
            dt,
            ["batch_size", n_spec, top_k, h],
        )
        refined = self.binary(
            "Add", "/dspine/refine/AddRaw", raw_4d, scaled_delta, dt, ["batch_size", n_spec, top_k, h]
        )
        refined_3d = self.reshape(
            "/dspine/refine/refined_3d", refined, [-1, top_k, h], dt, ["num_sample", top_k, h]
        )

        self.make_initializer(norm_w, "dspine.refine.norm.weight", to=dt)
        normalized = self.out("/dspine/refine/SimplifiedLayerNormalization")
        self.make_node(
            "SimplifiedLayerNormalization",
            [refined_3d, "dspine.refine.norm.weight"],
            [normalized],
            name="/dspine/refine/SimplifiedLayerNormalization",
            axis=-1,
            epsilon=self.rms_eps,
            stash_type=1,
        )
        self.make_value(normalized, dt, ["num_sample", top_k, h])

        head_rows = self._make_candidate_head_rows(cand_flat, w, top_k)
        head_rows_t = self.unary(
            "Transpose",
            "/dspine/refine/head_Transpose",
            head_rows,
            dt,
            ["num_sample", h, top_k],
            perm=[0, 2, 1],
        )
        scores_3d = self.binary(
            "MatMul",
            "/dspine/refine/scores_MatMul",
            normalized,
            head_rows_t,
            dt,
            ["num_sample", top_k, top_k],
        )
        scores_f32 = (
            scores_3d
            if dt == ir.DataType.FLOAT
            else self.unary(
                "Cast",
                "/dspine/refine/scores_Cast",
                scores_3d,
                ir.DataType.FLOAT,
                ["num_sample", top_k, top_k],
                to=ir.DataType.FLOAT,
            )
        )
        self.make_node(
            "Reshape",
            [scores_f32, self.const([-1, n_spec, top_k, top_k])],
            ["draft_scores"],
            name="/dspine/refine/scores_Reshape",
        )
        self.make_value("draft_scores", ir.DataType.FLOAT, ["batch_size", n_spec, top_k, top_k])
        self.make_node(
            "Cast",
            [cand],
            ["draft_candidate_ids"],
            name="/dspine/refine/cand_Cast",
            to=ir.DataType.INT32,
        )
        self.make_value("draft_candidate_ids", ir.DataType.INT32, ["batch_size", n_spec, top_k])

        self.graph.outputs.append(self.values["draft_candidate_ids"])
        self.graph.outputs.append(self.values["draft_scores"])
        for i in range(self.num_layers):
            self.graph.outputs.append(self.values[f"present.{i}.key"])
            self.graph.outputs.append(self.values[f"present.{i}.value"])

    # --------------------------------------------------------------- weights

    def _load_target_tensors(self, needed_keys: dict[str, str]) -> dict[str, torch.Tensor]:
        import safetensors.torch as safetensors_torch  # noqa: PLC0415

        found: dict[str, torch.Tensor] = {}
        index_path = os.path.join(self.target_dir, "model.safetensors.index.json")
        if os.path.isfile(index_path):
            with open(index_path, encoding="utf-8") as handle:
                weight_map = json.load(handle).get("weight_map", {})
            shards_to_keys: dict[str, list[tuple[str, str]]] = {}
            for src_key, dst_key in needed_keys.items():
                shard_rel = weight_map.get(src_key)
                if shard_rel:
                    shards_to_keys.setdefault(os.path.join(self.target_dir, shard_rel), []).append((src_key, dst_key))
            for shard_path, pairs in shards_to_keys.items():
                with safetensors_torch.safe_open(shard_path, framework="pt") as handle:
                    for src_key, dst_key in pairs:
                        found[dst_key] = handle.get_tensor(src_key)
            return found

        for shard in sorted(glob.glob(os.path.join(self.target_dir, "*.safetensors"))):
            if os.path.basename(shard).startswith("model_mtp"):
                continue
            with safetensors_torch.safe_open(shard, framework="pt") as handle:
                shard_keys = set(handle.keys())
                for src_key, dst_key in needed_keys.items():
                    if src_key in shard_keys:
                        found[dst_key] = handle.get_tensor(src_key)
        return found

    def load_drafter_weights(self) -> dict[str, torch.Tensor]:
        import safetensors.torch as safetensors_torch  # noqa: PLC0415

        weights: dict[str, torch.Tensor] = {}
        draft_shards = sorted(glob.glob(os.path.join(self.draft_dir, "*.safetensors")))
        if not draft_shards:
            raise ValueError(f"No *.safetensors files found in '{self.draft_dir}'.")
        for shard in draft_shards:
            with safetensors_torch.safe_open(shard, framework="pt") as handle:
                for key in handle.keys():  # noqa: SIM118 -- safetensors handles are not iterable
                    short = key.removeprefix("model.")
                    weights[short] = handle.get_tensor(key)

        for version_key in (
            "draft_block_causal_version",
            "last_write_refine_version",
            "selected_prefix_bridge.independent_write_version",
            "selected_prefix_bridge.terminal_disabled_version",
        ):
            if version_key in weights and int(weights[version_key].item()) != 1:
                raise ValueError(f"Unsupported DSpine {version_key}={int(weights[version_key].item())}.")

        if "selected_prefix_bridge.codebook" not in weights:
            raise ValueError(f"'{self.draft_dir}' does not look like a DSpine checkpoint (missing bridge codebook).")
        if "selected_prefix_bridge.out.weight" in weights and int(
            weights["selected_prefix_bridge.out.weight"].count_nonzero().item()
        ) != 0:
            raise ValueError("Terminal-disabled DSpine checkpoint contains a non-zero out.weight.")

        need_embed = self.target_model is None and not self.exclude_embeds
        need_lm_head = "lm_head.qweight" not in weights
        target_map: dict[str, str] = {}
        if need_embed:
            target_map["model.embed_tokens.weight"] = "embed_tokens.weight"
            target_map["model.language_model.embed_tokens.weight"] = "embed_tokens.weight"
        if need_lm_head:
            target_map["lm_head.weight"] = "lm_head.weight"
            target_map["lm_head.weight_scale"] = "lm_head.weight_scale"
            target_map["lm_head.weight_global_scale"] = "lm_head.weight_scale"

        if target_map:
            weights.update(self._load_target_tensors(target_map))

        required_target = (
            ("embed_tokens.weight", "lm_head.weight")
            if need_embed and need_lm_head
            else ("embed_tokens.weight",)
            if need_embed
            else ("lm_head.weight",)
            if need_lm_head
            else ()
        )
        for req in required_target:
            if req not in weights:
                raise ValueError(f"Could not find '{req}' in target checkpoint '{self.target_dir}'.")

        self.validate_weights(weights)
        self.weights = weights
        return weights

    def validate_weights(self, weights: dict[str, torch.Tensor]):
        h = self.hidden_size
        c = self.code_size
        r = self.bridge_rank
        q_dim = self.num_heads * self.head_size
        kv_dim = self.num_kv_heads * self.head_size
        expected = {
            "fc.weight": (h, self.aux_hidden_size),
            "hidden_norm.weight": (h,),
            "norm.weight": (h,),
            "selected_prefix_bridge.codebook": (self.vocab_size, c),
            "selected_prefix_bridge.read_weight": (c, h),
            "selected_prefix_bridge.early_read_weights": (self.num_layers - 1, c, h),
            "selected_prefix_bridge.feature_write_weights": (self.num_layers, h, r),
            "selected_prefix_bridge.gate.weight": (r, c),
            "selected_prefix_bridge.gate.bias": (r,),
            "selected_prefix_bridge.predecessor_gate.weight": (r, c),
            "selected_prefix_bridge.prev.weight": (r, c),
            "selected_prefix_bridge.out.weight": (c, r),
        }
        if self.target_model is None and not self.exclude_embeds:
            expected["embed_tokens.weight"] = (self.vocab_size, h)
        if "lm_head.qweight" not in weights:
            expected["lm_head.weight"] = (self.vocab_size, h)
        for i in range(self.num_layers):
            expected[f"layers.{i}.input_layernorm.weight"] = (h,)
            expected[f"layers.{i}.post_attention_layernorm.weight"] = (h,)
            expected[f"layers.{i}.self_attn.q_proj.weight"] = (q_dim, h)
            expected[f"layers.{i}.self_attn.k_proj.weight"] = (kv_dim, h)
            expected[f"layers.{i}.self_attn.v_proj.weight"] = (kv_dim, h)
            expected[f"layers.{i}.self_attn.o_proj.weight"] = (h, q_dim)
            expected[f"layers.{i}.self_attn.q_norm.weight"] = (self.head_size,)
            expected[f"layers.{i}.self_attn.k_norm.weight"] = (self.head_size,)
            expected[f"layers.{i}.mlp.gate_proj.weight"] = (self.intermediate_size, h)
            expected[f"layers.{i}.mlp.up_proj.weight"] = (self.intermediate_size, h)
            expected[f"layers.{i}.mlp.down_proj.weight"] = (h, self.intermediate_size)
        self.validate_weight_shapes(weights, expected)

    def genai_config_section(self):
        section = super().genai_config_section()
        if self.ep == "cuda":
            section["session_options"]["session.paged_attention.skip_input_sanitizer"] = "1"
        return section
