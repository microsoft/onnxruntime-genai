# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License

import copy
import os
import tempfile

import onnx_ir as ir
import torch
from loaders.engram import EngramWeights
from onnx_ir.tensor_adapters import TorchTensor, to_torch_dtype

from ..base import Model
from ..expansions.standard import Standard
from ..qwen3_5.text import Qwen35MoETextModel


class Qwen4ExpTextModel(Qwen35MoETextModel):
    """Qwen4-Exp decoder builder using external token/vision embeddings."""

    get_engram_pad_id = EngramWeights.get_engram_pad_id

    def stage_compact_experts(self, layer_id):
        if not hasattr(self, "expert_storage"):
            self.created_expert_cache_dir = bool(self.cache_dir) and not os.path.exists(self.cache_dir)
            if self.cache_dir:
                os.makedirs(self.cache_dir, exist_ok=True)
            self.expert_storage = tempfile.TemporaryDirectory(dir=self.cache_dir or None)
        directory = self.expert_storage.name
        self.expert_data_dir = directory
        filename = "packed-experts.bin"
        names = self.make_moe_expert_names(layer_id)
        with open(os.path.join(directory, filename), "ab") as stream:
            for key in ("gate_up_weight", "gate_up_scales", "down_weight", "down_scales"):
                value = self.model.graph.initializers[names[key]]
                tensor = value.const_value
                offset = stream.tell()
                tensor.tofile(stream)
                value.const_value = ir.ExternalTensor(
                    filename,
                    offset,
                    stream.tell() - offset,
                    tensor.dtype,
                    shape=tensor.shape,
                    name=tensor.name,
                    base_dir=directory,
                )

    def make_matmul_float(self, matmul, name, root_input, **kwargs):
        if (
            getattr(self, "compact_fp8_export", False)
            and matmul.weight.dtype == torch.float32
            and self.io_dtype != ir.DataType.FLOAT
            and not torch.isfinite(matmul.weight.to(to_torch_dtype(self.io_dtype))).all()
        ):
            # Keep finite FP32 weights that exceed FP16 range in FP32 until `to_nbits()` quantizes
            # them so INT4 block scales (1/8 the weight magnitude) stay finite in `self.io_dtype`.
            weight = name[1:].replace("/", ".") + ".weight"
            self.make_initializer(matmul.weight.T, weight, to=ir.DataType.FLOAT)
            if not hasattr(self, "compact_fp32_weights"):
                self.compact_fp32_weights = set()
            self.compact_fp32_weights.add(weight)

            last_dim = matmul.weight.shape[0]
            seq_dim = kwargs.get("seq_dim", "sequence_length")
            output = "logits" if kwargs.get("logits", False) else f"{name}/output_0"
            self.make_node("MatMul", inputs=[root_input, weight], outputs=[output], name=name)
            output_shape = kwargs.get("output_shape", self.make_hidden_state_shape(seq_dim=seq_dim, last_dim=last_dim))
            self.make_value(output, self.io_dtype, shape=output_shape)
            return name
        return super().make_matmul_float(matmul, name, root_input, **kwargs)

    def to_nbits(self):
        model = super().to_nbits()
        fp32_weights = getattr(self, "compact_fp32_weights", None)
        if fp32_weights:
            scale_torch_dtype = to_torch_dtype(self.io_dtype)
            inits = model.graph.initializers
            bits = self.quant_attrs["bits"]
            block_size = self.quant_attrs["matmul_block_size"]
            for weight_name in sorted(fp32_weights):
                if weight_name in inits:
                    raise ValueError(
                        f"Unquantized Qwen4 FP8 weight '{weight_name}' overflows {self.io_dtype}."
                    )
                scale_name = next(
                    (candidate for candidate in (f"{weight_name}_scales", f"{weight_name}_scale") if candidate in inits),
                    None,
                )
                if scale_name is None:
                    continue
                scale_value = inits[scale_name]
                scale_f32 = torch.from_numpy(scale_value.const_value.numpy().copy()).float()
                cast_scale = scale_f32.to(scale_torch_dtype)
                if not torch.isfinite(cast_scale).all():
                    max_scale = float(scale_f32.abs().max().item())
                    raise ValueError(
                        f"Qwen4 INT4 weight '{weight_name}' block scale overflows {self.io_dtype} "
                        f"(max |scale|={max_scale:g})."
                    )
                qweight_name = next(
                    (
                        candidate
                        for candidate in (f"{weight_name}_Q{bits}", f"{weight_name}_Q{bits}G{block_size}")
                        if candidate in inits
                    ),
                    None,
                )
                changed = cast_scale.float() != scale_f32
                has_zero_scale = bool((cast_scale == 0).any().item())
                if (
                    qweight_name is not None
                    and bits == 4
                    and self.quant_attrs.get("is_symmetric", True)
                    and (changed.any() or has_zero_scale)
                    and weight_name in self.model.graph.initializers
                ):
                    orig_t = torch.from_numpy(self.model.graph.initializers[weight_name].const_value.numpy().copy()).float()
                    orig_nk = orig_t.T.contiguous()
                    n, k = orig_nk.shape
                    pad = (-k) % block_size
                    if pad:
                        orig_nk = torch.nn.functional.pad(orig_nk, (0, pad))
                    num_blocks = orig_nk.shape[1] // block_size
                    blocked = orig_nk.reshape(n, num_blocks, block_size)
                    cast_2d = cast_scale.reshape(n, num_blocks)
                    underflow_2d = (cast_2d == 0) & (blocked.abs().amax(dim=2) > 0)
                    if underflow_2d.any():
                        min_scale = float(
                            torch.tensor(0.0, dtype=scale_torch_dtype)
                            .nextafter(torch.tensor(1.0, dtype=scale_torch_dtype))
                            .item()
                        )
                        uf_blocks = blocked[underflow_2d]
                        argmax = uf_blocks.abs().argmax(dim=1, keepdim=True)
                        signed_max = uf_blocks.gather(1, argmax).squeeze(1)
                        raw_scale = scale_f32.reshape(n, num_blocks)[underflow_2d]
                        sign_ref = torch.where(raw_scale != 0, raw_scale, signed_max / -8.0)
                        cast_2d = cast_2d.clone()
                        cast_2d[underflow_2d] = torch.copysign(
                            torch.full_like(sign_ref, min_scale), sign_ref
                        ).to(scale_torch_dtype)
                        cast_scale = cast_2d.reshape(cast_scale.shape)
                    changed_2d = (cast_scale.float() != scale_f32).reshape(n, num_blocks) | underflow_2d
                    if changed_2d.any():
                        eff_f32 = cast_scale.float().reshape(n, num_blocks)[changed_2d]
                        safe_eff = torch.where(eff_f32 == 0, torch.ones_like(eff_f32), eff_f32)
                        quantized = (
                            torch.round(blocked[changed_2d] / safe_eff.unsqueeze(1)).clamp(-8, 7).to(torch.int16) + 8
                        ).to(torch.uint8)
                        packed_changed = (quantized[:, 0::2] & 0xF) | ((quantized[:, 1::2] & 0xF) << 4)
                        qw_val = inits[qweight_name]
                        qw_arr = torch.from_numpy(qw_val.const_value.numpy().copy())
                        qw_3d = qw_arr.reshape(n, num_blocks, block_size // 2)
                        qw_3d[changed_2d] = packed_changed
                        qw_val.const_value = TorchTensor(qw_3d.reshape(qw_arr.shape).contiguous(), name=qweight_name)
                scale_value.dtype = self.io_dtype
                scale_value.const_value = TorchTensor(cast_scale.contiguous(), name=scale_name)
        expert_data_dir = getattr(self, "expert_data_dir", None)
        if expert_data_dir is not None:
            # The ModelProto round trip preserves external offsets, not their external-data directory.
            ir.external_data.set_base_dir(model.graph, expert_data_dir)
        return model

    def rebind_staged_experts(self, out_dir):
        expert_data_dir = getattr(self, "expert_data_dir", None)
        filename = getattr(self, "filename", None)
        if expert_data_dir is None or not filename or not hasattr(self, "model"):
            return
        saved_path = os.path.join(out_dir, filename)
        if not os.path.exists(saved_path):
            return
        source_dir = os.path.abspath(expert_data_dir)
        staged_names = [
            name
            for name, value in self.model.graph.initializers.items()
            if isinstance(value.const_value, ir.ExternalTensor)
            and value.const_value.base_dir is not None
            and os.path.abspath(value.const_value.base_dir) == source_dir
        ]
        if not staged_names:
            return
        saved = ir.load(saved_path)
        for name in staged_names:
            saved_value = saved.graph.initializers.get(name)
            if saved_value is not None and saved_value.const_value is not None:
                self.model.graph.initializers[name].const_value = saved_value.const_value
        self.expert_data_dir = os.path.abspath(out_dir)

    def cleanup_expert_storage(self):
        storage = getattr(self, "expert_storage", None)
        if storage is not None:
            storage.cleanup()
            del self.expert_storage
            if (
                getattr(self, "created_expert_cache_dir", False)
                and self.cache_dir
                and os.path.isdir(self.cache_dir)
                and not os.listdir(self.cache_dir)
            ):
                os.rmdir(self.cache_dir)
            self.created_expert_cache_dir = False

    def save_model(self, out_dir):
        super().save_model(out_dir)
        self.rebind_staged_experts(out_dir)
        self.cleanup_expert_storage()

    def make_ple(self, layer_id, ple, root_input):
        if getattr(self, "compact_fp8_export", False):
            self.engram_weights = ple
        if self.use_paged_attention:
            return self.make_paged_ple(layer_id, ple, root_input)
        return self.make_non_paged_ple(layer_id, ple, root_input)

    def make_ple_token_state(self, layer_id):
        basename = f"/model/layers.{layer_id}/ple/token_state"
        past = self.input_names["past.ple_tokens"][layer_id]
        capacity = (
            getattr(self, "context_length_attrs", {}).get("state_update_capacity", 0) if self.use_paged_attention else 0
        )
        if not capacity:
            return
        history = self.ple_attrs["ngram_size"] - 1
        pad = self.ple_attrs["token_pad_id"]
        dtype = ir.DataType.INT64
        # Snapshot the accepted token prefixes without duplicating hashing or lookup in the decoder.
        self.make_shape(f"{basename}/Shape", past, [2])
        self.make_gather(
            f"{basename}/Batch", [f"{basename}/Shape/output_0", "/model/constants/INT64/0"], dtype, [], axis=0
        )
        self.make_node(
            "Range",
            ["/model/constants/INT64/0", f"{basename}/Batch/output_0", "/model/constants/INT64/1"],
            [f"{basename}/rows"],
            name=f"{basename}/Range",
        )
        self.make_value(f"{basename}/rows", dtype, ["batch_size"])
        self.make_cast(f"{basename}/Cu", self.input_names["cumulative_sequence_lengths"], dtype, ["batch_size + 1"])
        self.make_gather(
            f"{basename}/Start", [f"{basename}/Cu/output_0", f"{basename}/rows"], dtype, ["batch_size"], axis=0
        )
        self.make_add(f"{basename}/Next", [f"{basename}/rows", "/model/constants/INT64/1"], dtype, ["batch_size"])
        self.make_gather(
            f"{basename}/End", [f"{basename}/Cu/output_0", f"{basename}/Next/output_0"], dtype, ["batch_size"], axis=0
        )
        self.make_sub(
            f"{basename}/Length", [f"{basename}/End/output_0", f"{basename}/Start/output_0"], dtype, ["batch_size"]
        )
        offsets = [[t + 1 - history + j for j in range(history)] for t in range(capacity)]
        offset_name = f"model.layers.{layer_id}.ple.token_offsets"
        self.make_initializer(torch.tensor(offsets, dtype=torch.int64).unsqueeze(0), offset_name)
        self.make_unsqueeze(
            f"{basename}/Starts",
            [f"{basename}/Start/output_0", "/model/constants/INT64/[1, 2]"],
            dtype,
            ["batch_size", 1, 1],
        )
        self.make_add(
            f"{basename}/Indices",
            [f"{basename}/Starts/output_0", offset_name],
            dtype,
            ["batch_size", capacity, history],
        )
        self.make_node(
            "Max",
            [f"{basename}/Indices/output_0", "/model/constants/INT64/0"],
            [f"{basename}/safe_indices"],
            name=f"{basename}/Max",
        )
        self.make_value(f"{basename}/safe_indices", dtype, ["batch_size", capacity, history])
        # Append pad rows so unused capture slots never gather past the token buffer.
        token_pad = f"model.layers.{layer_id}.ple.capture_padding"
        self.make_initializer(torch.full((capacity,), pad, dtype=torch.int64), token_pad)
        self.make_concat(
            f"{basename}/Tokens", [self.input_names["input_ids"], token_pad], dtype, ["num_tokens + capacity"], axis=0
        )
        self.make_gather(
            f"{basename}/Current",
            [f"{basename}/Tokens/output_0", f"{basename}/safe_indices"],
            dtype,
            ["batch_size", capacity, history],
            axis=0,
        )
        self.make_reshape(f"{basename}/History", [past, "/model/constants/INT64/[-1]"], dtype, ["batch_size * history"])
        self.make_mul(
            f"{basename}/HistoryBase", [f"{basename}/rows", f"/model/constants/INT64/{history}"], dtype, ["batch_size"]
        )
        self.make_unsqueeze(
            f"{basename}/HistoryRows",
            [f"{basename}/HistoryBase/output_0", "/model/constants/INT64/[1, 2]"],
            dtype,
            ["batch_size", 1, 1],
        )
        past_offsets = f"model.layers.{layer_id}.ple.history_offsets"
        self.make_initializer(
            torch.tensor(
                [[min(t + 1 + j, history - 1) for j in range(history)] for t in range(capacity)], dtype=torch.int64
            ).unsqueeze(0),
            past_offsets,
        )
        self.make_add(
            f"{basename}/HistoryIndices",
            [f"{basename}/HistoryRows/output_0", past_offsets],
            dtype,
            ["batch_size", capacity, history],
        )
        self.make_gather(
            f"{basename}/Past",
            [f"{basename}/History/output_0", f"{basename}/HistoryIndices/output_0"],
            dtype,
            ["batch_size", capacity, history],
            axis=0,
        )
        self.make_node(
            "Less", [offset_name, "/model/constants/INT64/0"], [f"{basename}/from_history"], name=f"{basename}/Less"
        )
        self.make_value(f"{basename}/from_history", ir.DataType.BOOL, [1, capacity, history])
        self.make_where(
            f"{basename}/Snapshot",
            [f"{basename}/from_history", f"{basename}/Past/output_0", f"{basename}/Current/output_0"],
            dtype,
            ["batch_size", capacity, history],
        )
        self.make_cast(f"{basename}/Capture", self.input_names["state_update.capture_count"], dtype, ["batch_size"])
        self.make_node(
            "Min",
            [f"{basename}/Capture/output_0", f"{basename}/Length/output_0"],
            [f"{basename}/limit"],
            name=f"{basename}/Min",
        )
        self.make_value(f"{basename}/limit", dtype, ["batch_size"])
        self.make_unsqueeze(
            f"{basename}/Limits", [f"{basename}/limit", "/model/constants/INT64/[1, 2]"], dtype, ["batch_size", 1, 1]
        )
        captured_positions = f"model.layers.{layer_id}.ple.capture_positions"
        self.make_initializer(torch.arange(capacity, dtype=torch.int64).reshape(1, capacity, 1), captured_positions)
        self.make_node(
            "Less",
            [captured_positions, f"{basename}/Limits/output_0"],
            [f"{basename}/active"],
            name=f"{basename}/Active",
        )
        self.make_value(f"{basename}/active", ir.DataType.BOOL, ["batch_size", capacity, 1])
        self.make_node(
            "Where",
            inputs=[f"{basename}/active", f"{basename}/Snapshot/output_0", f"/model/constants/INT64/{pad}"],
            outputs=[self.output_names["state_update.ple_tokens"][layer_id]],
            name=f"{basename}/Output",
        )
        self.make_value(
            self.output_names["state_update.ple_tokens"][layer_id], dtype, ["batch_size", capacity, history]
        )

    def resolve_model_loader(self):
        """Load Qwen4-Exp weights independently of the Qwen3.5 multimodal runtime alias."""
        return self.resolve_transformers_class("Qwen4ExpForConditionalGeneration")

    def is_packed_matmul_supported(self):
        return Model.is_packed_matmul_supported(self)

    def make_attention_init(self, config):
        super().make_attention_init(config)
        self.attention_attrs["use_packed_matmul"] = self.is_packed_matmul_supported()

    def make_moe_router(self, layer_id, moe, root_input):
        return super().make_moe_router(layer_id, moe, root_input)

    def make_shared_expert(self, layer_id, shared_expert, shared_expert_gate, root_input):
        return super().make_shared_expert(layer_id, shared_expert, shared_expert_gate, root_input)

    def make_ep_expansions_init(self):
        super().make_ep_expansions_init()
        if getattr(self, "compact_fp8_export", False):
            for name in (
                "make_branchwise_rms_norm",
                "make_scaled_silu",
                "make_hyper_connection_pre_mix",
                "make_hyper_connection_post_mix",
            ):
                setattr(self, name, getattr(Standard, name).__get__(self, self.__class__))

    def __init__(self, config, io_dtype, onnx_dtype, ep, cache_dir, extra_options):
        extra_options = copy.deepcopy(extra_options)
        text_only = extra_options.get("text_only", False)
        extra_options["exclude_embeds"] = not text_only
        extra_options.setdefault("filename", "model.onnx" if text_only else "text.onnx")
        super().__init__(config, io_dtype, onnx_dtype, ep, cache_dir, extra_options)
        if extra_options.get("deferred_state_update", False) and (
            config.ple_layer_ids or "indexed_attention" in self.layer_types
        ):
            raise ValueError("deferred_state_update does not support Qwen4 PLE or indexer state")
        compact_fp8_candidate = (
            text_only
            and ep == "webgpu"
            and self.quant_type == "fp8"
            and self.onnx_dtype in (ir.DataType.INT4, ir.DataType.UINT4)
        )
        if compact_fp8_candidate and (
            self.onnx_dtype == ir.DataType.UINT4 or not self.quant_attrs.get("is_symmetric", True)
        ):
            raise ValueError(
                "Portable Qwen4 FP8-to-INT4 export requires symmetric INT4 (UINT4/asymmetric is not supported)."
            )
        self.compact_fp8_export = compact_fp8_candidate
        if self.compact_fp8_export:
            if self.quant_config.moe.type != "int4" or self.quant_config.moe.block_size not in (32, 64, 128):
                raise ValueError("Portable Qwen4 FP8-to-INT4 export requires INT4 MoE with block_size 32, 64, or 128.")
            if self.quant_attrs["use_qdq"]:
                raise ValueError(
                    "Portable Qwen4 FP8-to-INT4 export does not support use_qdq=True; use the default MatMulNBits format."
                )
            self.quant_attrs["stream_qwen4_engram"] = True
            self.quant_attrs["compact_fp8_to_int4"] = True
            self.quant_attrs["compact_moe_block_size"] = self.quant_config.moe.block_size
            self.quant_attrs["compact_moe_scale_dtype"] = {
                ir.DataType.FLOAT: torch.float32,
                ir.DataType.BFLOAT16: torch.bfloat16,
                ir.DataType.FLOAT16: torch.float16,
            }.get(self.io_dtype, torch.float16)
            self.make_ep_expansions_init()
        if not hasattr(self, "context_length_attrs"):
            self.context_length_attrs = {"state_window": 0, "state_window_dims": []}
        self.use_cpu_embedding_gather = False
        self.model.metadata_props["qwen4_exp.past_indexer_names"] = "past.%d.indexer_key"
        self.model.metadata_props["qwen4_exp.present_indexer_names"] = "present.%d.indexer_key"
        self.model.metadata_props["qwen4_exp.past_ple_token_names"] = "past.%d.ple_tokens"
        self.model.metadata_props["qwen4_exp.present_ple_token_names"] = "present.%d.ple_tokens"
        self.model.metadata_props["qwen4_exp.past_ple_conv_names"] = "past.%d.ple_conv"
        self.model.metadata_props["qwen4_exp.present_ple_conv_names"] = "present.%d.ple_conv"

        self.hyper_connection_attrs = {
            "num_branches": config.hc_count,
            "hidden_size": config.hc_count * self.hidden_size,
            "tile_first_hidden_state": True,
            "emit_pre_final_hidden_states": False,
        }
        self.ple_attrs = {
            "layer_ids": {layer_id - 1 for layer_id in config.ple_layer_ids},
            "embed_dim": config.ple_embed_dim,
            "conv_kernel_size": config.ple_conv_kernel_size,
            "conv_dilation": config.ngram_size,
            "ngram_size": config.ngram_size,
            "token_pad_id": self.get_engram_pad_id(config.eos_token_id),
            "heads_per_ngram": config.heads_per_ngram,
        }
        self.rope_attrs["cast"]["use_fp32"] = False
        self.attention_attrs["output_gate_type"] = config.output_gate_type or config.hidden_act
        self.sparse_indexer_attrs = {
            "num_heads": config.indexer_n_heads,
            "kv_heads": config.indexer_kv_heads,
            "head_dim": config.indexer_head_dim,
            "token_budget": config.indexer_budget,
            "compress_ratio": config.indexer_compress_ratio,
            "fixed_cache": not self.use_paged_attention and self.ep == "cuda",
        }
        if extra_options.get("kv_cache_quant_scheme", "none") != "none":
            raise ValueError(
                "Qwen3.8 sparse attention does not support quantized KV caches; use kv_cache_quant_scheme=none."
            )
        self.make_sparse_rotary_init(not text_only)
        if self.ple_attrs["layer_ids"]:
            self.input_names["engram_embeddings"] = "engram_embeddings"
            self.input_types["engram_embeddings"] = self.io_dtype
            self.input_shapes["engram_embeddings"] = self.make_hidden_state_shape(last_dim=self.ple_attrs["embed_dim"])

        qsa_layers = {
            layer_id: f"past.{layer_id}.indexer_key"
            for layer_id, layer_type in enumerate(self.layer_types)
            if layer_type == "indexed_attention"
        }
        qsa_outputs = {
            layer_id: f"present.{layer_id}.indexer_key"
            for layer_id, layer_type in enumerate(self.layer_types)
            if layer_type == "indexed_attention"
        }
        self.input_names["past_key_values.key"] = self.make_cache_names(["indexed_attention"], "past_key_values.key")
        self.input_names["past_key_values.value"] = self.make_cache_names(
            ["indexed_attention"], "past_key_values.value"
        )
        self.output_names["present.key"] = self.make_cache_names(["indexed_attention"], "present.key")
        self.output_names["present.value"] = self.make_cache_names(["indexed_attention"], "present.value")
        self.input_names["past.indexer"] = qsa_layers
        self.input_types["past.indexer"] = self.io_dtype
        self.output_names["present.indexer"] = qsa_outputs
        self.output_types["present.indexer"] = self.io_dtype
        if self.use_paged_attention:
            self.sparse_indexer_attrs["state_capacity"] = (
                self.context_length + self.sparse_indexer_attrs["compress_ratio"] - 1
            ) // self.sparse_indexer_attrs["compress_ratio"]
            indexer_state_shape = [
                "batch_size",
                self.sparse_indexer_attrs["state_capacity"],
                self.sparse_indexer_attrs["head_dim"],
            ]
            indexer_buffer_shape = [
                "batch_size",
                2 * self.sparse_indexer_attrs["compress_ratio"] - 1,
                self.sparse_indexer_attrs["head_dim"],
            ]
            indexer_lengths_shape = ["batch_size", 2]
            self.input_shapes["past.indexer"] = indexer_state_shape
            self.output_shapes["present.indexer"] = indexer_state_shape
            self.input_names["past.indexer_kv_buffer"] = {
                layer_id: f"past.{layer_id}.indexer_kv_buffer" for layer_id in qsa_layers
            }
            self.input_types["past.indexer_kv_buffer"] = self.io_dtype
            self.input_shapes["past.indexer_kv_buffer"] = indexer_buffer_shape
            self.output_names["present.indexer_kv_buffer"] = {
                layer_id: f"present.{layer_id}.indexer_kv_buffer" for layer_id in qsa_layers
            }
            self.output_types["present.indexer_kv_buffer"] = self.io_dtype
            self.output_shapes["present.indexer_kv_buffer"] = indexer_buffer_shape
            self.input_names["past.indexer_state_lengths"] = {
                layer_id: f"past.{layer_id}.indexer_state_lengths" for layer_id in qsa_layers
            }
            self.input_types["past.indexer_state_lengths"] = ir.DataType.INT32
            self.input_shapes["past.indexer_state_lengths"] = indexer_lengths_shape
            self.output_names["present.indexer_state_lengths"] = {
                layer_id: f"present.{layer_id}.indexer_state_lengths" for layer_id in qsa_layers
            }
            self.output_types["present.indexer_state_lengths"] = ir.DataType.INT32
            self.output_shapes["present.indexer_state_lengths"] = indexer_lengths_shape
            self.input_shapes["attention_metadata"] = [5]
        else:
            self.input_shapes["past.indexer"] = [
                "batch_size",
                "past_sequence_length",
                self.sparse_indexer_attrs["head_dim"],
            ]
            self.output_shapes["present.indexer"] = [
                "batch_size",
                "total_sequence_length",
                self.sparse_indexer_attrs["head_dim"],
            ]
        if self.sparse_indexer_attrs["fixed_cache"]:
            self.input_names["past_sequence_length"] = "past_sequence_length"
            self.input_types["past_sequence_length"] = ir.DataType.INT32
            self.input_shapes["past_sequence_length"] = [1]

        ple_token_state = {layer_id: f"past.{layer_id}.ple_tokens" for layer_id in self.ple_attrs["layer_ids"]}
        ple_conv_state = {layer_id: f"past.{layer_id}.ple_conv" for layer_id in self.ple_attrs["layer_ids"]}
        present_ple_tokens = {layer_id: f"present.{layer_id}.ple_tokens" for layer_id in self.ple_attrs["layer_ids"]}
        if not self.use_paged_attention:
            present_ple_tokens = ple_token_state
        present_ple_conv = {layer_id: f"present.{layer_id}.ple_conv" for layer_id in self.ple_attrs["layer_ids"]}
        self.input_names["past.ple_tokens"] = ple_token_state
        self.input_types["past.ple_tokens"] = ir.DataType.INT64
        self.input_shapes["past.ple_tokens"] = ["batch_size", self.ple_attrs["ngram_size"] - 1]
        self.input_names["past.ple_conv"] = ple_conv_state
        self.input_types["past.ple_conv"] = self.io_dtype
        ple_conv_state_length = self.ple_attrs["conv_dilation"] * (self.ple_attrs["conv_kernel_size"] - 1)
        self.input_shapes["past.ple_conv"] = (
            ["batch_size", self.hyper_connection_attrs["hidden_size"], ple_conv_state_length]
            if self.use_paged_attention
            else [
                *self.context_length_attrs["state_window_dims"],
                "batch_size",
                ple_conv_state_length,
                self.hyper_connection_attrs["hidden_size"],
            ]
        )
        self.output_names["present.ple_tokens"] = present_ple_tokens
        self.output_types["present.ple_tokens"] = ir.DataType.INT64
        self.output_shapes["present.ple_tokens"] = ["batch_size", self.ple_attrs["ngram_size"] - 1]
        if self.use_paged_attention and self.ple_attrs["layer_ids"]:
            # Engine supplies the standalone component's history using this existing runtime binding.
            self.input_names["engram_present_tokens"] = present_ple_tokens
            self.input_types["engram_present_tokens"] = ir.DataType.INT64
            self.input_shapes["engram_present_tokens"] = self.output_shapes["present.ple_tokens"]
        self.output_names["present.ple_conv"] = present_ple_conv
        self.output_types["present.ple_conv"] = self.io_dtype
        self.output_shapes["present.ple_conv"] = self.input_shapes["past.ple_conv"]

        state_update_capacity = (
            int(extra_options.get("state_update_capacity", self.context_length_attrs["state_update_capacity"]))
            if self.use_paged_attention
            else 0
        )
        if state_update_capacity > 8 and (self.ple_attrs["layer_ids"] or qsa_layers):
            raise ValueError("Qwen4 PLE and sparse indexer state_update_capacity must not exceed 8")
        if state_update_capacity and (self.ple_attrs["layer_ids"] or qsa_layers):
            self.context_length_attrs["state_update_capacity"] = state_update_capacity
            self.input_names["state_update.capture_count"] = "state_update_capture_count"
            self.input_types["state_update.capture_count"] = ir.DataType.INT32
            self.input_shapes["state_update.capture_count"] = ["batch_size"]
            self.input_names["state_update.active"] = "state_update_active"
            self.input_types["state_update.active"] = ir.DataType.INT32
            self.input_shapes["state_update.active"] = [1]
            self.output_names["state_update.ple_tokens"] = {
                layer_id: f"state_update.{layer_id}.ple_tokens" for layer_id in self.ple_attrs["layer_ids"]
            }
            self.output_types["state_update.ple_tokens"] = ir.DataType.INT64
            self.output_shapes["state_update.ple_tokens"] = [
                "batch_size",
                state_update_capacity,
                self.ple_attrs["ngram_size"] - 1,
            ]
            self.output_names["state_update.ple_conv_value"] = {
                layer_id: f"state_update.{layer_id}.ple_conv_value" for layer_id in self.ple_attrs["layer_ids"]
            }
            self.output_types["state_update.ple_conv_value"] = self.io_dtype
            self.output_shapes["state_update.ple_conv_value"] = [
                "batch_size",
                state_update_capacity,
                self.hyper_connection_attrs["hidden_size"],
            ]
            self.output_names["state_update.indexer"] = {
                layer_id: f"state_update.{layer_id}.indexer" for layer_id in qsa_layers
            }
            self.output_types["state_update.indexer"] = self.io_dtype
            self.output_shapes["state_update.indexer"] = [
                "batch_size",
                state_update_capacity,
                self.sparse_indexer_attrs["head_dim"],
            ]

        self.input_names["input_ids"] = "input_ids"
        self.input_types["input_ids"] = ir.DataType.INT64
        self.input_shapes["input_ids"] = (
            ["num_tokens"] if self.use_paged_attention else ["batch_size", "sequence_length"]
        )

    def make_sparse_rotary_init(self, multimodal):
        self.sparse_rotary_attrs = {"multimodal": multimodal}
        if multimodal:
            self.input_names["rotary_position_ids"] = "rotary_position_ids"
            self.input_types["rotary_position_ids"] = ir.DataType.INT64
            self.input_shapes["rotary_position_ids"] = [3, "batch_size", "rotary_sequence_length"]

    def update_genai_config(self, genai_config):
        super().update_genai_config(genai_config)
        decoder = genai_config["model"]["decoder"]
        if "rotary_position_ids" in self.input_names:
            decoder["inputs"]["rotary_position_ids"] = self.input_names["rotary_position_ids"]
        decoder["inputs"]["past_ple_token_names"] = "past.%d.ple_tokens"
        decoder["inputs"]["past_ple_conv_names"] = "past.%d.ple_conv"
        decoder["inputs"]["past_indexer_names"] = "past.%d.indexer_key"
        decoder["inputs"]["past_indexer_kv_buffer_names"] = "past.%d.indexer_kv_buffer"
        decoder["inputs"]["past_indexer_state_lengths_names"] = "past.%d.indexer_state_lengths"
        if self.sparse_indexer_attrs["fixed_cache"]:
            decoder["inputs"]["past_sequence_length"] = self.input_names["past_sequence_length"]
        decoder["outputs"]["present_ple_token_names"] = (
            "present.%d.ple_tokens" if self.use_paged_attention else "past.%d.ple_tokens"
        )
        decoder["outputs"]["present_ple_conv_names"] = "present.%d.ple_conv"
        decoder["outputs"]["present_indexer_names"] = "present.%d.indexer_key"
        decoder["outputs"]["present_indexer_kv_buffer_names"] = "present.%d.indexer_kv_buffer"
        decoder["outputs"]["present_indexer_state_lengths_names"] = "present.%d.indexer_state_lengths"
        if getattr(self, "context_length_attrs", {}).get("state_window", 0):
            decoder["outputs"]["state_update_indexer_value_names"] = "state_update.%d.indexer_value"
            decoder["outputs"]["state_update_indexer_row_names"] = "state_update.%d.indexer_row"
        decoder["ple_token_pad_id"] = self.ple_attrs["token_pad_id"]
        decoder["indexer_compress_ratio"] = self.sparse_indexer_attrs["compress_ratio"]

    def make_decoder_state_groups(self, inputs, outputs):
        state_groups = super().make_decoder_state_groups(inputs, outputs)
        if not self.use_paged_attention:
            return state_groups

        qsa_layers = [
            layer_id for layer_id, layer_type in enumerate(self.layer_types) if layer_type == "indexed_attention"
        ]
        if qsa_layers:
            paged_group = next((group for group in state_groups if group["kind"] == "paged_kv"), None)
            if paged_group is None:
                state_groups.insert(0, self.make_paged_key_value_state_group(qsa_layers))
            else:
                paged_group["layer_ids"] = sorted(set(paged_group["layer_ids"] + qsa_layers))

        if self.ple_attrs["layer_ids"]:
            group = {
                "kind": "fixed_ple",
                "layer_ids": sorted(self.ple_attrs["layer_ids"]),
            }
            if self.context_length_attrs["state_update_capacity"]:
                group["state_update"] = {"capacity": self.context_length_attrs["state_update_capacity"]}
            state_groups.append(group)

        indexer_bindings = {
            "past.indexer",
            "past.indexer_kv_buffer",
            "past.indexer_state_lengths",
        }
        if indexer_bindings.issubset(self.input_names):
            if qsa_layers:
                group = {
                    "kind": "fixed_indexer",
                    "layer_ids": qsa_layers,
                }
                if self.context_length_attrs["state_update_capacity"]:
                    group["state_update"] = {
                        "capacity": self.context_length_attrs["state_update_capacity"],
                        "compress_ratio": self.sparse_indexer_attrs["compress_ratio"],
                    }
                state_groups.append(group)
        return state_groups

    def make_layer(self, layer_id, layer):
        if layer_id == 0 and self.hyper_connection_attrs["tile_first_hidden_state"]:
            tile_name = "/model/hyper_connection/Tile"
            num_branches = self.hyper_connection_attrs["num_branches"]
            tile_repeats = [1, num_branches] if self.use_paged_attention else [1, 1, num_branches]
            self.make_tile(
                tile_name,
                [self.layernorm_attrs["root_input"], f"/model/constants/INT64/{tile_repeats}"],
                self.io_dtype,
                self.make_hidden_state_shape(last_dim=self.hyper_connection_attrs["hidden_size"]),
            )
            self.layernorm_attrs["root_input"] = f"{tile_name}/output_0"

        hyper_states = self.layernorm_attrs["root_input"]
        if layer_id in self.ple_attrs["layer_ids"]:
            ple_output = self.make_ple(layer_id, layer.ple, hyper_states)
            ple_add = f"/model/layers.{layer_id}/ple/residual/Add"
            self.make_add(
                ple_add,
                [hyper_states, ple_output],
                self.io_dtype,
                self.make_hidden_state_shape(last_dim=self.hyper_connection_attrs["hidden_size"]),
            )
            hyper_states = f"{ple_add}/output_0"

        mixed, residual, injection = self.make_hyper_connection_mix(
            layer_id, layer.attn_hyper_connection, hyper_states, "attn"
        )
        if layer_id in getattr(self, "aux_hidden_state_layers", ()):
            self.aux_hidden_state_taps[layer_id] = (mixed, self.values[mixed].dtype)
        attention = self.get_attn_module(layer_id, layer)
        if self.layer_types[layer_id] == "linear_attention":
            self.make_qwen_gated_delta_net(layer_id, attention, mixed)
        else:
            self.make_qwen_sparse_attention(layer_id, attention, mixed)
        hyper_states = self.make_hyper_connection_injection(
            layer_id, self.layernorm_attrs["skip_input"], residual, injection, "attn"
        )

        mixed, residual, injection = self.make_hyper_connection_mix(
            layer_id, layer.mlp_hyper_connection, hyper_states, "mlp"
        )
        moe = self.get_moe_module(layer_id, layer)
        self.make_moe_preprocessing(layer_id, moe, mixed)
        self.make_moe_router(layer_id, moe, mixed)
        moe_output = self.make_moe_subgraph(layer_id, moe, mixed)
        hidden_states_output = (
            self.output_names["hidden_states"]
            if layer_id == self.num_layers - 1
            and self.hyper_connection_attrs["emit_pre_final_hidden_states"]
            and (self.include_hidden_states or self.exclude_lm_head)
            else None
        )
        hyper_states = self.make_hyper_connection_injection(
            layer_id, moe_output, residual, injection, "mlp", output_name=hidden_states_output
        )
        self.layernorm_attrs["root_input"] = hyper_states
        self.layernorm_attrs["skip_input"] = hyper_states

        if layer_id == self.num_layers - 1:
            final_output = self.make_hyper_connection_mix(
                self.num_layers,
                self.get_final_hyper_connection_mixer(),
                hyper_states,
                "final",
                combine=False,
            )
            if (self.include_hidden_states or self.exclude_lm_head) and not self.hyper_connection_attrs["emit_pre_final_hidden_states"]:
                final_output = self.rename_value(final_output, self.output_names["hidden_states"])
            self.layernorm_attrs["output_0"] = final_output

    def get_final_hyper_connection_mixer(self):
        return self.weights.model.language_model.hyper_connection_mixer

    def make_ple_projections(self, layer_id, ple, root_input, engram_embeddings, token_shape, grouped_dims):
        basename = f"/model/layers.{layer_id}/ple"
        key_scale = f"model.layers.{layer_id}.ple.key_norm_scale"
        query_scale = f"model.layers.{layer_id}.ple.query_norm_scale"
        conv_scale = f"model.layers.{layer_id}.ple.conv_norm_scale"
        self.make_initializer(
            (ple.norm_key.weight + 1).reshape(self.hyper_connection_attrs["num_branches"], self.hidden_size),
            key_scale,
            to=self.io_dtype,
        )
        self.make_initializer(
            (ple.norm_query.weight + 1).reshape(self.hyper_connection_attrs["num_branches"], self.hidden_size),
            query_scale,
            to=self.io_dtype,
        )
        self.make_initializer(
            (ple.norm_conv.weight + 1).reshape(self.hyper_connection_attrs["num_branches"], self.hidden_size),
            conv_scale,
            to=self.io_dtype,
        )
        key_matmul = self.make_matmul(ple.key_proj, f"{basename}/key_proj/MatMul", engram_embeddings)
        value_matmul = self.make_matmul(ple.value_proj, f"{basename}/value_proj/MatMul", engram_embeddings)
        grouped_shape = [*token_shape, self.hyper_connection_attrs["num_branches"], self.hidden_size]
        key_reshape = f"{basename}/key_proj/Reshape"
        query_reshape = f"{basename}/query/Reshape"
        self.make_reshape(
            key_reshape,
            [f"{key_matmul}/output_0", f"/model/constants/INT64/{grouped_dims}"],
            self.io_dtype,
            grouped_shape,
        )
        self.make_reshape(
            query_reshape, [root_input, f"/model/constants/INT64/{grouped_dims}"], self.io_dtype, grouped_shape
        )
        gate_inputs = [f"{key_reshape}/output_0", f"{query_reshape}/output_0", f"{value_matmul}/output_0"]
        return (gate_inputs, grouped_shape, key_scale, query_scale, conv_scale)

    def make_ple_gate(
        self, gate_name, gated_value, gated_value_normed, gate_inputs, key_scale, query_scale, conv_scale, gate_shape
    ):
        self.make_node(
            "EngramGate",
            inputs=[*gate_inputs, key_scale, query_scale, conv_scale],
            outputs=[gated_value, gated_value_normed],
            name=gate_name,
            domain="com.microsoft",
            epsilon=self.layernorm_attrs["epsilon"],
        )
        self.make_value(gated_value, self.io_dtype, gate_shape)
        self.make_value(gated_value_normed, self.io_dtype, gate_shape)
        return None

    def make_ple_conv_inputs(
        self, layer_id, ple, gate_name, gated_value, gated_value_normed, token_shape, flatten_dims
    ):
        ple_shape = [*token_shape, self.hyper_connection_attrs["hidden_size"]]
        gated_value_flat = f"{gate_name}/Flatten"
        gated_value_normed_flat = f"{gate_name}/FlattenNormed"
        self.make_reshape(
            gated_value_flat,
            [gated_value, f"/model/constants/INT64/{[*flatten_dims[:-1], self.hyper_connection_attrs['hidden_size']]}"],
            self.io_dtype,
            ple_shape,
        )
        self.make_reshape(
            gated_value_normed_flat,
            [
                gated_value_normed,
                f"/model/constants/INT64/{[*flatten_dims[:-1], self.hyper_connection_attrs['hidden_size']]}",
            ],
            self.io_dtype,
            ple_shape,
        )
        conv_weight = f"model.layers.{layer_id}.ple.conv1d.weight"
        self.make_initializer(ple.conv1d.weight, conv_weight, to=self.io_dtype)
        return (ple_shape, gated_value_flat, gated_value_normed_flat, conv_weight)

    def select_projection_outputs(self, projection, indices):
        """Clone a projection while selecting output rows and their quantization metadata."""
        selected = copy.copy(projection)
        if hasattr(projection, "_parameters"):
            selected._parameters = projection._parameters.copy()
        if hasattr(projection, "_buffers"):
            selected._buffers = projection._buffers.copy()
        out_features = getattr(projection, "out_features", None)
        if out_features is None:
            out_features = projection.weight.shape[0]
        for attribute in ("weight", "bias", "qweight", "scales", "qzeros", "weight_scale"):
            tensor = getattr(projection, attribute, None)
            if tensor is None or tensor.ndim == 0:
                continue
            index = indices.to(tensor.device)
            if tensor.shape[0] == out_features:
                value = tensor.index_select(0, index).contiguous()
            elif tensor.ndim > 1 and tensor.shape[1] == out_features:
                value = tensor.index_select(1, index).contiguous()
            else:
                continue
            if isinstance(tensor, torch.nn.Parameter):
                value = torch.nn.Parameter(value, requires_grad=False)
            setattr(selected, attribute, value)
        selected.out_features = indices.numel()
        return selected

    def make_linear_attention_qkv_z_proj(self, layer_id, attention, root_input):
        qkv = attention.in_proj_qkv
        z = attention.in_proj_z
        basename = f"/model/layers.{layer_id}/linear_attn"
        projection_names = {f"{basename}/{projection}_proj/MatMul" for projection in ("qkv", "z")}
        if any(
            getattr(projection, "quant_type", "none") != "none"
            or hasattr(projection, "base_layer")
            or getattr(projection, "exclude_from_quantization", False)
            for projection in (qkv, z)
        ) or not projection_names.isdisjoint(self.quant_attrs["nodes_to_exclude"]) or not projection_names.isdisjoint(
            self.exact_quant_override_names
        ):
            return super().make_linear_attention_qkv_z_proj(layer_id, attention, root_input)

        packed_name = f"{basename}/qkv_z_proj/MatMul"

        packed = self.make_packed_matmul_class(qkv, z)
        packed_matmul = self.make_matmul(packed, packed_name, root_input)
        if hasattr(packed, "qweight"):
            qkv_size = qkv.out_features
            z_size = z.out_features
        else:
            qkv_size = qkv.weight.shape[0]
            z_size = z.weight.shape[0]

        qkv_name = f"{basename}/qkv_proj/MatMul"
        z_name = f"{basename}/z_proj/MatMul"
        self.make_split(
            f"{basename}/qkv_z_proj/Split",
            [f"{packed_matmul}/output_0", f"/model/constants/INT64/[{qkv_size}, {z_size}]"],
            [f"{qkv_name}/output_0", f"{z_name}/output_0"],
            [self.io_dtype] * 2,
            [
                self.make_hidden_state_shape(last_dim=qkv_size),
                self.make_hidden_state_shape(last_dim=z_size),
            ],
            axis=-1,
        )
        return f"{qkv_name}/output_0", f"{z_name}/output_0"

    def make_linear_attention_a_b_proj(self, layer_id, attention, root_input):
        basename = f"/model/layers.{layer_id}/linear_attn"
        a = attention.in_proj_a
        b = attention.in_proj_b
        a_name = f"{basename}/a_proj/MatMul"
        b_name = f"{basename}/b_proj/MatMul"
        self.require_dense_linear_attention_gate(a, a_name)
        self.require_dense_linear_attention_gate(b, b_name)
        if any(hasattr(projection, "base_layer") for projection in (a, b)):
            return super().make_linear_attention_a_b_proj(layer_id, attention, root_input)

        packed_name = f"{basename}/a_b_proj/MatMul"
        self.exclude_node_from_quantization(packed_name)
        packed = self.make_packed_matmul_float_class(a, b)
        packed_matmul = self.make_matmul(packed, packed_name, root_input)
        a_size = a.weight.shape[0]
        b_size = b.weight.shape[0]
        self.make_split(
            f"{basename}/a_b_proj/Split",
            [f"{packed_matmul}/output_0", f"/model/constants/INT64/[{a_size}, {b_size}]"],
            [f"{a_name}/output_0", f"{b_name}/output_0"],
            [self.io_dtype] * 2,
            [
                self.make_hidden_state_shape(last_dim=a_size),
                self.make_hidden_state_shape(last_dim=b_size),
            ],
            axis=-1,
        )
        return f"{b_name}/output_0", f"{a_name}/output_0"

    def make_branchwise_rms_norm(self, name, root_input, norm, hidden_size):
        token_shape = ["num_tokens"] if self.use_paged_attention else ["batch_size", "sequence_length"]
        output = f"{name}/output_0"
        scale_name = f"{name[1:].replace('/', '.')}.weight"
        self.make_initializer(norm.weight + 1.0, scale_name, to=self.io_dtype)
        self.make_node(
            "BranchwiseRMSNorm",
            inputs=[root_input, scale_name],
            outputs=[output],
            name=name,
            domain="com.microsoft",
            epsilon=self.layernorm_attrs["epsilon"],
            num_branches=self.hyper_connection_attrs["num_branches"],
        )
        self.make_value(output, self.io_dtype, [*token_shape, self.hyper_connection_attrs["num_branches"] * hidden_size])
        return output

    def make_hyper_connection_mix(self, layer_id, hyper_connection, root_input, location, combine=True):
        basename = f"/model/layers.{layer_id}/{location}_hyper_connection"
        token_shape = ["num_tokens"] if self.use_paged_attention else ["batch_size", "sequence_length"]
        normalized = self.make_branchwise_rms_norm(
            f"{basename}/hc_norm", root_input, hyper_connection.hc_norm, self.hidden_size
        )
        if combine:
            down_name, inject_name = self.make_hyper_connection_down_inject_proj(
                basename, hyper_connection, normalized, token_shape
            )
        else:
            down_name = self.make_matmul(
                hyper_connection.input_mix_weight_down, f"{basename}/input_mix_weight_down/MatMul", normalized
            )
        silu_shape = [*token_shape, hyper_connection.input_mix_weight_down.out_features]
        silu_name = f"{basename}/input_mix_weight_down/SiLU"
        silu_output = self.make_scaled_silu(
            silu_name, f"{down_name}/output_0", silu_shape, self.hyper_connection_attrs["num_branches"]
        )
        up_name = self.make_matmul(
            hyper_connection.input_mix_weight_up,
            f"{basename}/input_mix_weight_up/MatMul",
            silu_output,
        )
        mix_sigmoid_shape = [*token_shape, self.hyper_connection_attrs["hidden_size"]]
        mix_sigmoid = f"{basename}/input_mix_weight_up/Sigmoid"
        self.make_sigmoid(
            mix_sigmoid,
            f"{up_name}/output_0",
            self.io_dtype,
            mix_sigmoid_shape,
        )
        mixed_name = f"{basename}/mixed/Mean"
        mixed_output = self.make_hyper_connection_pre_mix(
            mixed_name,
            normalized,
            f"{mix_sigmoid}/output_0",
            token_shape,
            self.hyper_connection_attrs["num_branches"],
        )
        if not combine:
            return mixed_output

        inject_div = f"{basename}/block_inject_weight/Div"
        inject_shape = [*token_shape, self.hyper_connection_attrs["num_branches"]]
        self.make_div(
            inject_div,
            [f"{inject_name}/output_0", f"/model/constants/{self.to_str_dtype(self.io_dtype)}/{self.hyper_connection_attrs['num_branches']}"],
            self.io_dtype,
            inject_shape,
        )
        inject_sigmoid = f"{basename}/block_inject_weight/Sigmoid"
        self.make_sigmoid(inject_sigmoid, f"{inject_div}/output_0", self.io_dtype, inject_shape)
        inject_scale = f"{basename}/block_inject_weight/Mul"
        self.make_mul(
            inject_scale,
            [f"{inject_sigmoid}/output_0", f"/model/constants/{self.to_str_dtype(self.io_dtype)}/2"],
            self.io_dtype,
            inject_shape,
        )
        return mixed_output, root_input, f"{inject_scale}/output_0"

    def make_hyper_connection_down_inject_proj(self, basename, hyper_connection, root_input, token_shape):
        down = hyper_connection.input_mix_weight_down
        inject = hyper_connection.block_inject_weight
        down_name = f"{basename}/input_mix_weight_down/MatMul"
        inject_name = f"{basename}/block_inject_weight/MatMul"
        quant_types = {getattr(projection, "quant_type", "none") for projection in (down, inject)}
        if any(hasattr(projection, "qweight") for projection in (down, inject)) or not quant_types <= {
            "none",
            "fp8",
        }:
            raise ValueError("Input-mix-down and block-inject must use dense weights before graph quantization.")
        if "fp8" in quant_types:
            return (
                self.make_matmul(down, down_name, root_input),
                self.make_matmul(inject, inject_name, root_input),
            )
        packed_weight = torch.cat([down.weight, inject.weight], dim=0)

        class PackedDownInject:
            weight = packed_weight

        packed_name = f"{basename}/input_mix_down_block_inject/MatMul"
        packed_matmul = self.make_matmul(PackedDownInject(), packed_name, root_input)
        down_size = down.out_features
        inject_size = inject.out_features
        self.make_split(
            f"{basename}/input_mix_down_block_inject/Split",
            [f"{packed_matmul}/output_0", f"/model/constants/INT64/[{down_size}, {inject_size}]"],
            [f"{down_name}/output_0", f"{inject_name}/output_0"],
            [self.io_dtype] * 2,
            [
                [*token_shape, down_size],
                [*token_shape, inject_size],
            ],
            axis=-1,
        )
        return down_name, inject_name

    def make_hyper_connection_injection(
        self, layer_id, block_output, hyper_input, injection_weights, location, output_name=None
    ):
        basename = f"/model/layers.{layer_id}/{location}_hyper_connection/injection"
        token_shape = ["num_tokens"] if self.use_paged_attention else ["batch_size", "sequence_length"]
        return self.make_hyper_connection_post_mix(
            basename, hyper_input, block_output, injection_weights, token_shape,
            self.hyper_connection_attrs["num_branches"], output_name=output_name
        )

    def make_qwen_sparse_attention(self, layer_id, attention, root_input):
        index_share = self.sparse_indexer_attrs.get("index_share")
        indexer_root_input = root_input
        if index_share:
            gather_name = f"/model/layers.{layer_id}/attn/indexshare/GatherProjectionRows"
            self.make_gather(
                gather_name,
                [root_input, self.input_names["projection_rows"]],
                self.io_dtype,
                ["indexer_projection_rows", self.hidden_size],
                axis=0,
            )
            indexer_root_input = f"{gather_name}/output_0"
        self.make_attention_input_proj(
            layer_id,
            attention,
            root_input,
            indexer_proj=attention.indexer.index_qk_proj,
            indexer_root_input=indexer_root_input,
        )
        q_norm_weight, k_norm_weight = self.get_qk_norm_weight_names(layer_id)
        self.make_initializer(attention.q_norm.weight + 1, q_norm_weight, to=self.io_dtype)
        self.make_initializer(attention.k_norm.weight + 1, k_norm_weight, to=self.io_dtype)
        cos_cache, sin_cache = self.make_rotary_embedding_caches()
        multimodal = getattr(self, "sparse_rotary_attrs", {}).get("multimodal", False)
        if multimodal:
            self.make_sparse_mrope_projections(layer_id, attention, cos_cache, sin_cache)
            indexer_cos, indexer_sin = self.make_indexer_mrope_caches(cos_cache, sin_cache)
        else:
            indexer_cos, indexer_sin = self.make_indexer_rope_caches(cos_cache, sin_cache)
        past_k, past_v, present_k, present_v = self.make_key_value_cache_names(layer_id)
        capacity = self.sparse_indexer_attrs["token_budget"] + self.sparse_indexer_attrs["compress_ratio"] - 1
        index_qk_path = self.attention_attrs.pop("indexer_qk_path", None)
        if index_qk_path is None:
            index_matmul = self.make_matmul(
                attention.indexer.index_qk_proj,
                f"/model/layers.{layer_id}/attn/indexer/index_qk_proj/MatMul",
                indexer_root_input,
                **(
                    {"output_shape": ["indexer_projection_rows", (self.sparse_indexer_attrs["num_heads"] + 1) * self.sparse_indexer_attrs["head_dim"]]}
                    if index_share else {}
                ),
            )
            index_qk_path = f"{index_matmul}/output_0"
        index_q_scale = f"model.layers.{layer_id}.attn.indexer.q_norm.weight"
        index_k_scale = f"model.layers.{layer_id}.attn.indexer.k_norm.weight"
        self.make_initializer(attention.indexer.q_layernorm.weight + 1, index_q_scale, to=self.io_dtype)
        self.make_initializer(attention.indexer.k_layernorm.weight + 1, index_k_scale, to=self.io_dtype)

        if self.use_paged_attention:
            if self.sparse_indexer_attrs["kv_heads"] != 1:
                raise ValueError("PackedSparseAttentionIndexer requires indexer_kv_heads=1 for QSA.")
            indexer_name = f"/model/layers.{layer_id}/attn/PackedSparseAttentionIndexer"
            index_query = f"{indexer_name}/query"
            index_key = f"{indexer_name}/key"
            query_size = self.sparse_indexer_attrs["num_heads"] * self.sparse_indexer_attrs["head_dim"]
            key_size = self.sparse_indexer_attrs["head_dim"]
            extra_inputs = []
            if index_share:
                capacity += index_share["max_draft_tokens"] - 1
                merge_name = f"/model/layers.{layer_id}/attn/indexshare/IndexerMerge"
                self.make_packed_sparse_attention_indexer_merge(
                    merge_name,
                    [self.input_names[name] for name in ("past_indices", "past_counts", "base_row_indices", "range_starts", "range_ends")],
                    capacity,
                )
                index_query, index_key = index_qk_path, ""
                selected_indices, selected_counts = "present_indices", "present_counts"
                extra_inputs = [self.input_names["mode"], *(f"{merge_name}/output_{i}" for i in range(3))]
            else:
                self.make_split(
                    f"{indexer_name}/Split",
                    [index_qk_path, f"/model/constants/INT64/[{query_size}, {key_size}]"],
                    [index_query, index_key],
                    [self.io_dtype] * 2,
                    [["num_tokens", query_size], ["num_tokens", key_size]],
                    axis=-1,
                )
                selected_indices = f"{indexer_name}/output_0"
                selected_counts = f"{indexer_name}/output_1"
            self.make_node(
                "PackedSparseAttentionIndexer",
                inputs=[
                    index_query,
                    index_key,
                    index_q_scale,
                    index_k_scale,
                    indexer_cos,
                    indexer_sin,
                    self.input_names["cumulative_sequence_lengths"],
                    self.input_names["past_sequence_lengths"],
                    "",
                    "",
                    "",
                    "",
                    self.input_names["past.indexer"][layer_id],
                    self.input_names["past.indexer_kv_buffer"][layer_id],
                    "",
                    self.input_names["past.indexer_state_lengths"][layer_id],
                    *(
                        [
                            self.input_names["state_update.capture_count"],
                            self.input_names["state_update.active"],
                        ]
                        if getattr(self, "context_length_attrs", {}).get("state_update_capacity", 0)
                        else (["", ""] if index_share else [])
                    ),
                    *extra_inputs,
                ],
                outputs=[
                    selected_indices,
                    selected_counts,
                    self.output_names["present.indexer"][layer_id],
                    self.output_names["present.indexer_kv_buffer"][layer_id],
                    "",
                    self.output_names["present.indexer_state_lengths"][layer_id],
                    *(
                        [self.output_names["state_update.indexer"][layer_id]]
                        if getattr(self, "context_length_attrs", {}).get("state_update_capacity", 0)
                        else ([""] if index_share else [])
                    ),
                    *(["indexer_status"] if index_share else []),
                ],
                name=indexer_name,
                domain="com.microsoft",
                policy_mode="qsa",
                compress_ratio=self.sparse_indexer_attrs["compress_ratio"],
                state_capacity=self.sparse_indexer_attrs["state_capacity"],
                token_budget=self.sparse_indexer_attrs["token_budget"],
                epsilon=self.layernorm_attrs["epsilon"],
                scale=self.sparse_indexer_attrs["head_dim"]**-0.5,
                **({"max_output_entries": capacity} if index_share else {}),
                **(
                    {"state_update_capacity": self.context_length_attrs["state_update_capacity"]}
                    if getattr(self, "context_length_attrs", {}).get("state_update_capacity", 0)
                    else {}
                ),
            )
            self.make_value(selected_indices, ir.DataType.INT32, ["num_tokens", capacity])
            self.make_value(selected_counts, ir.DataType.INT32, ["num_tokens"])
            if index_share:
                self.make_value("indexer_status", ir.DataType.INT32, ["num_tokens"])
        else:
            indexer_name = f"/model/layers.{layer_id}/attn/SparseAttentionIndexer"
            selected_indices = f"{indexer_name}/output_0"
            if self.sparse_indexer_attrs["fixed_cache"]:
                indexer_inputs = [
                    index_qk_path,
                    "",
                    index_q_scale,
                    index_k_scale,
                    indexer_cos,
                    indexer_sin,
                    "",
                    self.input_names["past.indexer"][layer_id],
                    "",
                    "",
                    "",
                    "",
                    self.input_names["past_sequence_length"],
                ]
            else:
                indexer_inputs = [
                    index_qk_path,
                    "",
                    index_q_scale,
                    index_k_scale,
                    indexer_cos,
                    indexer_sin,
                    self.input_names["attention_mask"],
                    self.input_names["past.indexer"][layer_id],
                ]
            capture_indexer_updates = getattr(self, "context_length_attrs", {}).get("state_window", 0) > 0
            self.make_node(
                "SparseAttentionIndexer",
                inputs=indexer_inputs,
                outputs=(
                    [
                        selected_indices,
                        self.output_names["present.indexer"][layer_id],
                        f"state_update.{layer_id}.indexer_value",
                        f"state_update.{layer_id}.indexer_row",
                    ]
                    if capture_indexer_updates
                    else [selected_indices, self.output_names["present.indexer"][layer_id]]
                ),
                name=indexer_name,
                domain="com.microsoft",
                policy_mode="qsa",
                compress_ratio=self.sparse_indexer_attrs["compress_ratio"],
                token_budget=self.sparse_indexer_attrs["token_budget"],
                epsilon=self.layernorm_attrs["epsilon"],
                scale=self.sparse_indexer_attrs["head_dim"]**-0.5,
            )
            self.make_value(
                selected_indices,
                ir.DataType.INT32,
                ["batch_size", "sequence_length", capacity],
            )
            if capture_indexer_updates:
                indexer_update_value = self.make_value(
                    f"state_update.{layer_id}.indexer_value",
                    self.io_dtype,
                    ["batch_size", "sequence_length", self.sparse_indexer_attrs["head_dim"]],
                )
                indexer_update_row = self.make_value(
                    f"state_update.{layer_id}.indexer_row",
                    ir.DataType.INT32,
                    ["batch_size", "sequence_length"],
                )
                self.model.graph.outputs.extend([indexer_update_value, indexer_update_row])
            selected_counts = self.make_selected_counts(layer_id, selected_indices, capacity, packed=False)
            selected_indices_flat = f"{indexer_name}/Flatten"
            selected_counts_flat = f"{indexer_name}/CountsFlatten"
            self.make_reshape(
                selected_indices_flat,
                [selected_indices, f"/model/constants/INT64/[-1, {capacity}]"],
                ir.DataType.INT32,
                ["batch_size * sequence_length", capacity],
            )
            self.make_reshape(
                selected_counts_flat,
                [selected_counts, "/model/constants/INT64/[-1]"],
                ir.DataType.INT32,
                ["batch_size * sequence_length"],
            )
            selected_indices = f"{selected_indices_flat}/output_0"
            selected_counts = f"{selected_counts_flat}/output_0"

        op_type = "SparsePagedAttention" if self.use_paged_attention else "DynamicSparseAttention"
        name = f"/model/layers.{layer_id}/attn/{op_type}"
        if self.use_paged_attention:
            inputs = [
                self.attention_attrs["q_path"],
                self.attention_attrs["k_path"],
                self.attention_attrs["v_path"],
                past_k,
                past_v,
                self.input_names["cumulative_sequence_lengths"],
                self.input_names["past_sequence_lengths"],
                self.input_names["block_table"],
                "",
                selected_indices,
                selected_counts,
                "",
                "",
                "",
                "" if multimodal else cos_cache,
                "" if multimodal else sin_cache,
                "",
                "" if multimodal else q_norm_weight,
                "" if multimodal else k_norm_weight,
                "",
                "",
                self.input_names["attention_metadata"],
            ]
        else:
            attention_position_ids = ""
            if not multimodal:
                position_name = f"{name}/position_ids/Gather"
                self.make_gather(
                    position_name,
                    [self.input_names["position_ids"], "/model/constants/INT64/0"],
                    ir.DataType.INT64,
                    ["batch_size", "sequence_length"],
                    axis=0,
                )
                attention_position_ids = f"{position_name}/output_0"
            inputs = [
                self.attention_attrs["q_path"],
                self.attention_attrs["k_path"],
                self.attention_attrs["v_path"],
                past_k,
                past_v,
                "",
                "",
                selected_indices,
                selected_counts,
                f"{self.mask_attrs['seqlens_k']}/output_0",
                f"{self.mask_attrs['total_seq_len']}/output_0",
                "" if multimodal else cos_cache,
                "" if multimodal else sin_cache,
                attention_position_ids,
                "" if multimodal else q_norm_weight,
                "" if multimodal else k_norm_weight,
                "",
            ]
            if self.ep == "cuda":
                inputs.extend(["", "", "", self.attention_attrs["gate_path"]])
        outputs = [
            f"{name}/output_0",
            present_k,
            present_v,
        ]
        attributes = dict(
            num_heads=self.num_attn_heads,
            kv_num_heads=self.num_kv_heads,
            scale=self.attention_attrs["scale"],
            is_causal=1,
            attention_mode="selected_only",
            selected_kv_source="main",
            do_rotary=int(not multimodal),
            rotary_interleaved=self.rope_attrs["interleaved"],
            qk_norm_epsilon=self.attention_attrs["qk_norm_epsilon"],
        )
        if self.use_paged_attention and self.attention_attrs["softcap"] is not None:
            attributes["softcap"] = self.attention_attrs["softcap"]
        self.make_node(
            op_type,
            inputs=inputs,
            outputs=outputs,
            name=name,
            domain="com.microsoft",
            **attributes,
        )
        self.make_value(
            f"{name}/output_0",
            self.io_dtype,
            self.make_hidden_state_shape(last_dim=self.num_attn_heads * self.head_size),
        )
        self.attention_attrs["o_path"] = f"{name}/output_0"
        if not self.use_paged_attention and self.ep == "cuda":
            Model.make_attention_output_proj(self, layer_id, attention, root_input)
        else:
            self.make_attention_output_proj(layer_id, attention, root_input)

    def make_sparse_mrope_projections(self, layer_id, attention, cos_cache, sin_cache):
        """Normalize and rotate current Q/K using all three coordinate streams."""
        if not self.attention_attrs["k_path"]:
            name = f"/model/layers.{layer_id}/attn/sparse_qkv/Split"
            sizes = [self.q_size, self.kv_size, self.kv_size]
            outputs = [f"{name}/output_{index}" for index in range(3)]
            self.make_split(
                name,
                [self.attention_attrs["q_path"], f"/model/constants/INT64/{sizes}"],
                outputs,
                [self.io_dtype] * 3,
                [self.make_hidden_state_shape(last_dim=size) for size in sizes],
                axis=-1,
            )
            self.attention_attrs.update(zip(("q_path", "k_path", "v_path"), outputs, strict=True))
        self.make_qk_norm(layer_id, attention)
        for path, heads in (("q_path", self.num_attn_heads), ("k_path", self.num_kv_heads)):
            name = f"/model/layers.{layer_id}/attn/{path}/MRotaryEmbedding"
            output = f"{name}/output_0"
            self.make_mrotary_embedding(
                name,
                self.attention_attrs[path],
                output,
                num_heads=heads,
                dtype=self.io_dtype,
                position_ids=self.input_names["position_ids"],
                cos_cache_name=cos_cache,
                sin_cache_name=sin_cache,
            )
            self.attention_attrs[path] = output

    def make_indexer_rope_caches(self, cos_cache, sin_cache):
        """QSA uses a full split-half rotary table, unlike attention's half-width cache."""
        outputs = tuple(f"/model/indexer_rotary/{kind}/Concat/output_0" for kind in ("cos", "sin"))
        if outputs[0] not in self.values:
            length, width = self.values[cos_cache].shape
            if 2 * width > self.sparse_indexer_attrs["head_dim"]:
                raise ValueError("Qwen3.8 indexer head must cover the full rotary dimension.")
            for kind, cache in (("cos", cos_cache), ("sin", sin_cache)):
                self.make_concat(
                    f"/model/indexer_rotary/{kind}/Concat",
                    [cache, cache],
                    self.io_dtype,
                    [length, 2 * width],
                    axis=-1,
                )
        return outputs

    def make_indexer_mrope_caches(self, cos_cache, sin_cache):
        """Recompose request-specific tables indexed by chronological key position."""
        basename = "/model/indexer_rotary"
        outputs = tuple(f"{basename}/{kind}/Concat/output_0" for kind in ("cos", "sin"))
        if outputs[0] in self.values:
            return outputs
        rotary_dim = self.rope_attrs["rotary_embedding_dim"] or self.head_size
        if rotary_dim > self.sparse_indexer_attrs["head_dim"]:
            raise ValueError("Qwen3.8 indexer head must cover the full rotary dimension.")
        owners = self.get_mrope_owners(rotary_dim)
        shape = ["batch_size", "rotary_sequence_length", rotary_dim // 2]
        positions = []
        for dim in range(3):
            name = f"{basename}/position_{dim}/Gather"
            self.make_gather(
                name,
                [self.input_names["rotary_position_ids"], f"/model/constants/INT64/{dim}"],
                ir.DataType.INT64,
                shape[:-1],
                axis=0,
            )
            positions.append(f"{name}/output_0")
        for kind, cache in (("cos", cos_cache), ("sin", sin_cache)):
            streams = []
            for dim, position in enumerate(positions):
                name = f"{basename}/{kind}/stream_{dim}/Gather"
                self.make_gather(name, [cache, position], self.io_dtype, shape, axis=0)
                streams.append(f"{name}/output_0")
            selected = streams[0]
            for dim in (1, 2):
                mask = f"{basename}/mask_{dim}"
                if mask not in self.values:
                    self.make_initializer(torch.from_numpy(owners == dim), mask)
                name = f"{basename}/{kind}/select_{dim}/Where"
                self.make_where(name, [mask, streams[dim], selected], self.io_dtype, shape)
                selected = f"{name}/output_0"
            self.make_concat(
                f"{basename}/{kind}/Concat",
                [selected, selected],
                self.io_dtype,
                ["batch_size", "rotary_sequence_length", rotary_dim],
                axis=-1,
            )
        return outputs

    def make_moe_preprocessing(self, layer_id, moe, root_input):
        if getattr(self, "compact_fp8_export", False) and getattr(moe.experts, "quant_type", None) == "int":
            self.make_moe_expert_initializers(layer_id, moe.experts)
            self.stage_compact_experts(layer_id)
            return
        if getattr(moe.experts, "quant_type", None) != "fp8_block":
            return super().make_moe_preprocessing(layer_id, moe, root_input)
        if self.ep not in {"cuda", "webgpu"}:
            raise ValueError("Native block-FP8 Qwen3.8 experts require the CUDA or WebGPU execution provider.")
        self.moe_attrs.update(
            op_type="QMoE",
            quant_type="fp8",
            expert_weight_bits=8,
            block_size=128,
            activation_type="silu",
            swiglu_fusion=0,
            weights_prepacked=-1,
        )
        names = self.make_moe_expert_names(layer_id)
        projections = [getattr(moe.experts, str(index)) for index in range(self.moe_attrs["num_experts"])]
        gate = torch.stack([expert.gate_proj.weight for expert in projections])
        gate_scales = torch.stack([expert.gate_proj.weight_scale_inv for expert in projections])
        up = torch.stack([expert.up_proj.weight for expert in projections])
        up_scales = torch.stack([expert.up_proj.weight_scale_inv for expert in projections])
        down = torch.stack([expert.down_proj.weight for expert in projections])
        down_scales = torch.stack([expert.down_proj.weight_scale_inv for expert in projections])
        scale_dtype = ir.DataType.FLOAT if self.ep == "webgpu" else None
        self.make_initializer(gate, names["gate_up_weight"])
        self.make_initializer(gate_scales, names["gate_up_scales"], to=scale_dtype)
        prefix = f"model.layers.{layer_id}.moe.experts.up_proj"
        self.moe_attrs["up_projection_names"] = (f"{prefix}.qweight", f"{prefix}.scales")
        self.make_initializer(up, f"{prefix}.qweight")
        self.make_initializer(up_scales, f"{prefix}.scales", to=scale_dtype)
        self.make_initializer(down, names["down_weight"])
        self.make_initializer(down_scales, names["down_scales"], to=scale_dtype)
        return None

    def make_moe_expert_names(self, layer_id):
        names = super().make_moe_expert_names(layer_id)
        if self.moe_attrs.get("quant_type") == "fp8" and self.moe_attrs.get("block_size", 0) > 0:
            for name in ("gate_up_weight", "gate_up_scales"):
                names[name] = names[name].replace("gate_up_proj", "gate_proj")
            names["gate_up_bias"] = names["down_bias"] = ""
        if getattr(self, "compact_fp8_export", False):
            names["gate_up_bias"] = names["down_bias"] = ""
        return names

    def make_moe_op(self, name, **kwargs):
        if self.moe_attrs.get("quant_type") == "fp8" and self.moe_attrs.get("block_size", 0) > 0:
            kwargs["weight3"], kwargs["scales3"] = self.moe_attrs["up_projection_names"]
        return super().make_moe_op(name, **kwargs)

    def make_attention_input_proj(self, layer_id, attention, root_input, **kwargs):
        indexer_proj = kwargs.pop("indexer_proj", None)
        indexer_root_input = kwargs.pop("indexer_root_input", root_input)
        packable = self.is_qkv_projection_packable(layer_id, attention)
        if indexer_proj is not None and self.attention_attrs["use_packed_matmul"] and packable:
            q_size = self.q_size
            q_gate_rows = torch.arange(2 * q_size).reshape(self.num_attn_heads, 2, self.head_size)
            q_proj = self.select_projection_outputs(attention.q_proj, q_gate_rows[:, 0, :].reshape(-1))
            gate_proj = self.select_projection_outputs(attention.q_proj, q_gate_rows[:, 1, :].reshape(-1))

            qkv_projections = (q_proj, attention.k_proj, attention.v_proj)
            packed_qkv = self.make_packed_matmul_class(*qkv_projections)
            packed_qkv_name = self.make_matmul(
                packed_qkv,
                f"/model/layers.{layer_id}/attn/qkv_proj/MatMul",
                root_input,
            )
            packed_qkv_output = f"{packed_qkv_name}/output_0"
            biases = [getattr(projection, "bias", None) for projection in qkv_projections]
            if any(bias is not None and torch.count_nonzero(bias) > 0 for bias in biases):
                bias_template = next(bias for bias in biases if bias is not None)
                packed_bias = torch.cat(
                    [
                        bias
                        if bias is not None
                        else torch.zeros(
                            projection.out_features,
                            dtype=bias_template.dtype,
                            device=bias_template.device,
                        )
                        for projection, bias in zip(qkv_projections, biases, strict=True)
                    ]
                )
                packed_add = f"/model/layers.{layer_id}/attn/qkv_proj/Add"
                self.make_add_bias(packed_bias, packed_add, packed_qkv_output)
                packed_qkv_output = f"{packed_add}/output_0"

            gate_name = self.make_matmul(
                gate_proj,
                f"/model/layers.{layer_id}/attn/gate_proj/MatMul",
                root_input,
            )
            gate_output = f"{gate_name}/output_0"
            gate_bias = getattr(gate_proj, "bias", None)
            if gate_bias is not None and torch.count_nonzero(gate_bias) > 0:
                gate_add = f"/model/layers.{layer_id}/attn/gate_proj/Add"
                self.make_add_bias(gate_bias, gate_add, gate_output)
                gate_output = f"{gate_add}/output_0"

            indexer_name = self.make_matmul(
                indexer_proj,
                f"/model/layers.{layer_id}/attn/indexer/index_qk_proj/MatMul",
                indexer_root_input,
                **(
                    {"output_shape": ["indexer_projection_rows", indexer_proj.out_features]}
                    if indexer_root_input != root_input else {}
                ),
            )
            indexer_output = f"{indexer_name}/output_0"
            indexer_bias = getattr(indexer_proj, "bias", None)
            if indexer_bias is not None and torch.count_nonzero(indexer_bias) > 0:
                indexer_add = f"/model/layers.{layer_id}/attn/indexer/index_qk_proj/Add"
                self.make_add_bias(indexer_bias, indexer_add, indexer_output)
                indexer_output = f"{indexer_add}/output_0"

            self.attention_attrs["q_path"] = packed_qkv_output
            self.attention_attrs["k_path"] = ""
            self.attention_attrs["v_path"] = ""
            self.attention_attrs["gate_path"] = gate_output
            self.attention_attrs["indexer_qk_path"] = indexer_output
            return None

        if not self.attention_attrs["use_packed_matmul"] or not packable:
            return super().make_attention_input_proj(layer_id, attention, root_input, **kwargs)

        q_size = self.q_size
        self.q_size = 2 * q_size
        try:
            super().make_attention_input_proj(layer_id, attention, root_input, **kwargs)
        finally:
            self.q_size = q_size
        return None

    def make_gated_rms_norm(self, name, root_input, scale, gate, shape, epsilon=1e-5):
        output = f"{name}/output_0"
        self.make_node(
            "GatedRMSNorm",
            inputs=[root_input, scale, gate],
            outputs=[output],
            name=name,
            domain="com.microsoft",
            epsilon=epsilon,
            activation=self.attention_attrs["output_gate_type"],
        )
        self.make_value(output, self.io_dtype, shape=shape)

    def make_paged_ple(self, layer_id, ple, root_input):
        basename = f"/model/layers.{layer_id}/ple"
        token_shape = ["num_tokens"]
        state_update_capacity = getattr(self, "context_length_attrs", {}).get("state_update_capacity", 0)
        flatten_dims = [-1, self.ple_attrs["embed_dim"]]
        engram_embeddings = self.input_names["engram_embeddings"]
        self.make_ple_token_state(layer_id)
        grouped_dims = [-1, self.hyper_connection_attrs["num_branches"], self.hidden_size]
        gate_inputs, grouped_shape, key_scale, query_scale, conv_scale = self.make_ple_projections(
            layer_id, ple, root_input, engram_embeddings, token_shape, grouped_dims
        )
        gate_name = f"{basename}/EngramGate"
        gated_value = f"{gate_name}/output_0"
        gated_value_normed = f"{gate_name}/output_1"
        gate_shape = [1, *grouped_shape]
        for index, value in enumerate(gate_inputs):
            name = f"{gate_name}/input_{index}/Unsqueeze"
            self.make_unsqueeze(
                name,
                [value, "/model/constants/INT64/[0]"],
                self.io_dtype,
                [1, *grouped_shape] if index < 2 else [1, *token_shape, self.hidden_size],
            )
            gate_inputs[index] = f"{name}/output_0"
        self.make_ple_gate(
            gate_name, gated_value, gated_value_normed, gate_inputs, key_scale, query_scale, conv_scale, gate_shape
        )
        ple_shape, gated_value_flat, gated_value_normed_flat, conv_weight = self.make_ple_conv_inputs(
            layer_id, ple, gate_name, gated_value, gated_value_normed, token_shape, flatten_dims
        )
        conv_op_type = "VarlenCausalConvWithState"
        conv_name = f"{basename}/{conv_op_type}"
        conv_output = f"{conv_name}/output_0"
        self.make_varlen_causal_conv_with_state(
            conv_name,
            root_input=f"{gated_value_normed_flat}/output_0",
            weight=conv_weight,
            cumulative_sequence_length=self.input_names["cumulative_sequence_lengths"],
            bias="",
            past_conv_state=self.input_names["past.ple_conv"][layer_id],
            present_conv_state=self.output_names["present.ple_conv"][layer_id],
            output_shape=ple_shape,
            present_conv_shape=[
                "batch_size",
                self.hyper_connection_attrs["hidden_size"],
                self.ple_attrs["conv_dilation"] * (self.ple_attrs["conv_kernel_size"] - 1),
            ],
            dilation=self.ple_attrs["conv_dilation"],
            **{
                "state_update_capacity": state_update_capacity,
                "state_update_capture_count": self.input_names["state_update.capture_count"],
                "state_update_active": (
                    None if getattr(self, "compact_fp8_export", False) else self.input_names["state_update.active"]
                ),
                "state_update_value": self.output_names["state_update.ple_conv_value"][layer_id],
                "state_update_value_shape": self.output_shapes["state_update.ple_conv_value"],
            }
            if state_update_capacity
            else {},
        )
        add_name = f"{basename}/Add"
        self.make_add(add_name, [f"{gated_value_flat}/output_0", conv_output], self.io_dtype, ple_shape)
        return f"{add_name}/output_0"

    def make_non_paged_ple(self, layer_id, ple, root_input):
        basename = f"/model/layers.{layer_id}/ple"
        token_shape = ["batch_size", "sequence_length"]
        flatten_dims = [0, 0, self.ple_attrs["embed_dim"]]
        engram_embeddings = self.input_names["engram_embeddings"]
        self.make_ple_token_state(layer_id)
        grouped_dims = [
            0,
            0,
            self.hyper_connection_attrs["num_branches"],
            self.hidden_size,
        ]
        gate_inputs, grouped_shape, key_scale, query_scale, conv_scale = self.make_ple_projections(
            layer_id, ple, root_input, engram_embeddings, token_shape, grouped_dims
        )
        gate_name = f"{basename}/EngramGate"
        gated_value = f"{gate_name}/output_0"
        gated_value_normed = f"{gate_name}/output_1"
        gate_shape = grouped_shape
        self.make_ple_gate(
            gate_name,
            gated_value,
            gated_value_normed,
            gate_inputs,
            key_scale,
            query_scale,
            conv_scale,
            gate_shape,
        )
        self.make_shape(f"{gate_name}/token_shape", self.input_names["input_ids"], [2])
        self.make_gather(
            f"{gate_name}/sequence_length",
            [f"{gate_name}/token_shape/output_0", "/model/constants/INT64/[1]"],
            ir.DataType.INT64,
            [1],
            axis=0,
        )
        self.make_node(
            "Neg",
            [f"{gate_name}/sequence_length/output_0"],
            [f"{gate_name}/start"],
            name=f"{gate_name}/start/Neg",
        )
        self.make_value(f"{gate_name}/start", ir.DataType.INT64, [1])
        mask_name = f"{gate_name}/padding/Slice"
        self.make_slice(
            mask_name,
            [
                self.input_names["attention_mask"],
                f"{gate_name}/start",
                "/model/constants/INT64/[9223372036854775807]",
                "/model/constants/INT64/[1]",
            ],
            ir.DataType.INT64,
            ["batch_size", "sequence_length"],
        )
        self.make_cast(
            f"{gate_name}/padding/Cast",
            f"{mask_name}/output_0",
            ir.DataType.BOOL,
            token_shape,
        )
        self.make_unsqueeze(
            f"{gate_name}/padding/Unsqueeze",
            [f"{gate_name}/padding/Cast/output_0", "/model/constants/INT64/[2, 3]"],
            ir.DataType.BOOL,
            [*token_shape, 1, 1],
        )
        for name, value in (("value", gated_value), ("normed", gated_value_normed)):
            self.make_where(
                f"{gate_name}/padding/{name}",
                [
                    f"{gate_name}/padding/Unsqueeze/output_0",
                    value,
                    f"/model/constants/{self.io_dtype}/0",
                ],
                self.io_dtype,
                grouped_shape,
            )
        gated_value = f"{gate_name}/padding/value/output_0"
        gated_value_normed = f"{gate_name}/padding/normed/output_0"
        ple_shape, gated_value_flat, gated_value_normed_flat, conv_weight = self.make_ple_conv_inputs(
            layer_id,
            ple,
            gate_name,
            gated_value,
            gated_value_normed,
            token_shape,
            flatten_dims,
        )
        conv_op_type = "CausalConvWithState"
        conv_name = f"{basename}/{conv_op_type}"
        conv_output = f"{conv_name}/output_0"
        self.make_node(
            "CausalConvWithState",
            inputs=[
                f"{gated_value_normed_flat}/output_0",
                conv_weight,
                "",
                self.input_names["past.ple_conv"][layer_id],
            ],
            outputs=[conv_output, self.output_names["present.ple_conv"][layer_id]],
            name=conv_name,
            domain="com.microsoft",
            ndim=1,
            dilation=self.ple_attrs["conv_dilation"],
            channels_last=1,
            activation="silu",
            state_window=getattr(self, "context_length_attrs", {}).get("state_window", 0),
        )
        self.make_value(conv_output, self.io_dtype, ple_shape)
        add_name = f"{basename}/Add"
        self.make_add(
            add_name,
            [f"{gated_value_flat}/output_0", conv_output],
            self.io_dtype,
            ple_shape,
        )
        return f"{add_name}/output_0"
