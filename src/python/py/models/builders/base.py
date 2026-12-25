# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.  See License.txt in the project root for
# license information.
#
# Modifications Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Portions of this file consist of AI generated content.
# --------------------------------------------------------------------------
from __future__ import annotations

import ast
import copy
import json
import math
import os
import subprocess
from collections.abc import Sequence
from typing import Any

import numpy as np
import onnx
import onnx_ir as ir
import torch
import transformers
from builder_config import serialize_genai_config
from onnx_ir.tensor_adapters import TorchTensor, to_torch_dtype
from onnxruntime.quantization.matmul_nbits_quantizer import (
    KQuantWeightOnlyQuantConfig,
    MatMulNBitsQuantizer,
    QuantFormat,
    RTNWeightOnlyQuantConfig,
)
from quantization import CudaQuantizer, QuantConfig, kv_cache_calibration_factor, resolve_dtype
from tqdm import tqdm
from transformers import AutoTokenizer, GenerationConfig


def load_text_backbone_adapter(
    base_container, source, cache_dir=None, token=None
):
    """Load and merge an adapter whose keys target the nested text backbone."""
    from peft import PeftConfig, get_peft_model
    from peft.utils.save_and_load import (
        load_peft_weights,
        set_peft_model_state_dict,
    )

    if not hasattr(base_container, "model"):
        raise ValueError(
            "model-specific adapter base must expose its text backbone as model"
        )
    parent = base_container.model
    attribute = "language_model" if hasattr(parent, "language_model") else None
    text_backbone = (
        parent.language_model if attribute is not None else parent
    )
    config = PeftConfig.from_pretrained(
        source, cache_dir=cache_dir, token=token
    )
    adapted = get_peft_model(text_backbone, config)
    weights = load_peft_weights(source, device="cpu")
    load_result = set_peft_model_state_dict(
        adapted, weights, adapter_name="default"
    )
    missing_adapter_keys = [
        key
        for key in load_result.missing_keys
        if "lora_" in key or "modules_to_save" in key
    ]
    if missing_adapter_keys or load_result.unexpected_keys:
        raise ValueError(
            "model-specific adapter weights did not load exactly: "
            f"missing={missing_adapter_keys}, "
            f"unexpected={load_result.unexpected_keys}"
        )
    merged = adapted.merge_and_unload()
    if attribute is None:
        base_container.model = merged
    else:
        parent.language_model = merged
    return base_container


def tree_parent_ids_input_positions() -> dict[str, int]:
    """Return the tree_parent_ids input index of each tree-aware com.microsoft op."""
    return {"PagedAttention": 23, "VarlenCausalConvWithState": 13, "GatedDeltaNet": 13}


class Model:
    def __init__(
        self, config=None, io_dtype=None, onnx_dtype=None, ep=None, cache_dir=None, extra_options=None,
        *, graph_name=None, graph_opset=20,
    ):
        if graph_name is not None:
            self.graph_attrs = {**Model.default_graph_attrs(), "ai.onnx": graph_opset}
            Model.make_graph(self, graph_name, opset=graph_opset)
            return
        if config is None or extra_options is None:
            raise ValueError("Decoder construction requires a configuration and extra_options.")
        self.extra_options = extra_options
        self.make_config_init(config)

        # Context length attributes from config
        self.context_length = config.seq_length if hasattr(config, "seq_length") else config.max_position_embeddings
        self.original_context_length = (
            config.original_max_position_embeddings
            if hasattr(config, "original_max_position_embeddings")
            else self.context_length
        )
        self.context_length_attrs = {
            "state_window": 0,                                                                                                       # Retained per-position recurrent/conv states
            "state_window_dims": [],                                                                                                 # Optional leading dimensions for state windows
            "state_update_capacity": 0,                                                                                              # Per-token state transitions captured compactly by a forward
            "window_kv_cache": True,                                                                                                 # Use bounded KV caches for sliding-attention layers
            "window_kv_cache_slack": 0,                                                                                              # Positions beyond the window; 0 uses the EP default
        }
        self.make_context_length_init(config)

        # Model attributes from config
        self.intermediate_size = (
            config.ffn_hidden_size
            if hasattr(config, "ffn_hidden_size")
            else config.moe_intermediate_size
            if hasattr(config, "moe_intermediate_size")
            else config.intermediate_size
        )
        self.hidden_size = config.hidden_size
        self.num_kv_heads = (
            config.num_key_value_heads
            if hasattr(config, "num_key_value_heads")
            else config.multi_query_group_num
            if hasattr(config, "multi_query_group_num")
            else config.num_attention_heads
        )
        self.num_attn_heads = config.num_attention_heads
        self.head_size = (
            config.head_dim
            if getattr(config, "head_dim", None) is not None
            else config.hidden_size // config.num_attention_heads
        )
        self.num_layers = (
            int(extra_options["num_hidden_layers"])
            if "num_hidden_layers" in extra_options
            else config.num_hidden_layers
            if hasattr(config, "num_hidden_layers")
            else config.num_layers
        )
        self.layer_types = (
            list(config.layer_types[: self.num_layers])
            if getattr(config, "layer_types", None) is not None
            else [self.default_layer_type(config)] * self.num_layers
        )
        self.vocab_size = config.vocab_size
        self.activation = (
            config.hidden_activation
            if getattr(config, "hidden_activation", None) is not None
            else config.hidden_act
        )

        self.linear_key_head_dim = getattr(config, "linear_key_head_dim", 128)
        self.linear_value_head_dim = getattr(config, "linear_value_head_dim", 128)
        self.linear_num_key_heads = getattr(config, "linear_num_key_heads", 16)
        self.linear_num_value_heads = getattr(config, "linear_num_value_heads", 16)
        self.linear_conv_kernel_dim = getattr(config, "linear_conv_kernel_dim", 4)
        self.linear_key_dim = self.linear_num_key_heads * self.linear_key_head_dim
        self.linear_value_dim = self.linear_num_value_heads * self.linear_value_head_dim
        self.linear_conv_dim = self.linear_key_dim * 2 + self.linear_value_dim

        # Global variables for model builder
        self.model_name_or_path = config._name_or_path
        self.model_type = config.architectures[0]
        self.io_dtype = ir.DataType(io_dtype)
        self.onnx_dtype = ir.DataType(onnx_dtype)
        self.quant_type = config.quantization_config["quant_method"] if hasattr(config, "quantization_config") else None
        self.adapter_path = extra_options.get("adapter_path", None)

        self.cache_dir = cache_dir
        self.filename = extra_options.get("filename", "model.onnx")
        self.hf_token = extra_options.get("hf_token", True)
        self.hf_remote = extra_options.get("hf_remote", False)
        self.revision = extra_options.get("base_revision")

        self.graph_attrs = Model.default_graph_attrs()

        # States for building the model
        Model.make_graph(
            self,
            "main_graph",
            opset=self.graph_attrs["ai.onnx"],
            ir_version=self.graph_attrs["ir_version"],
            producer_name=self.graph_attrs["producer_name"],
        )
        self.graph.opset_imports["com.microsoft"] = self.graph_attrs["com.microsoft"]

        # EP-specific variables
        self.ep = ep
        self.ep_attrs = {
            "cpu": {},
            "cuda": {
                "enable_cuda_graph": "1" if extra_options.get("enable_cuda_graph", False) else "0",
            },
            "dml": {
                "enable_graph_capture": "1" if extra_options.get("enable_dml_graph", True) else "0"
            },
            "amdgpu": {
                "profile": "hip",
                "enable_graph_capture": "0",
            },
            "mlx": {},
            "webgpu": {
                "enableGraphCapture": "1" if extra_options.get("enable_webgpu_graph", False) else "0",
                "validationMode": "disabled" if extra_options.get("enable_webgpu_graph", False) else "basic",
            },
            "trt-rtx": {
                "enable_cuda_graph": "1"
            },
        }
        # Initialize EP-specific expansions
        self.make_ep_expansions_init()

        # Map all input names, types, and shapes
        self.input_names = {
            "input_ids": "input_ids",                                                                                                # For standard models
            "attention_mask": "attention_mask",                                                                                      # For standard models
            "position_ids": "position_ids",                                                                                          # For standard models
            "inputs_embeds": "inputs_embeds",                                                                                        # For standard models where you want to remove the embedding layer from the model (note that `inputs_embeds` is written this way to match Hugging Face format)
            "past_key_values.key": self.make_cache_names(["full_attention", "sliding_attention"], "past_key_values.key"),            # For standard models (note that `past_key_values.key` is written this way to match Hugging Face format)
            "past_key_values.value": self.make_cache_names(["full_attention", "sliding_attention"], "past_key_values.value"),        # For standard models (note that `past_key_values.value` is written this way to match Hugging Face format)
            "past.conv": self.make_cache_names(["conv", "linear_attention"], "past.conv"),                                           # For causal convolution models
            "past.recurrent": self.make_cache_names(["linear_attention"], "past.recurrent"),                                         # For linear attention models
        }
        self.input_types = {
            "input_ids": ir.DataType.INT64,                                                                                          # For standard models
            "attention_mask": ir.DataType.INT64,                                                                                     # For standard models
            "position_ids": ir.DataType.INT64,                                                                                       # For standard models
            "inputs_embeds": self.io_dtype,                                                                                          # For standard models where you want to remove the embedding layer from the model (note that `inputs_embeds` is written this way to match Hugging Face format)
            "past_key_values.key": self.io_dtype,                                                                                    # For standard models (note that `past_key_values.key` is written this way to match Hugging Face format)
            "past_key_values.value": self.io_dtype,                                                                                  # For standard models (note that `past_key_values.value` is written this way to match Hugging Face format)
            "past.conv": self.io_dtype,                                                                                              # For causal convolution models
            "past.recurrent": self.io_dtype,                                                                                         # For linear attention models
        }
        self.input_shapes = {
            "input_ids": ["batch_size", "sequence_length"],                                                                          # For standard models
            "attention_mask": ["batch_size", "total_sequence_length"],                                                               # For standard models
            "position_ids": ["batch_size", "sequence_length"],                                                                       # For standard models
            "inputs_embeds": ["batch_size", "sequence_length", self.hidden_size],                                                    # For standard models where you want to remove the embedding layer from the model (note that `inputs_embeds` is written this way to match Hugging Face format)
            "past_key_values.key": ["batch_size", self.num_kv_heads, "past_sequence_length", "kv_cache_dim"],                        # For standard models (note that `past_key_values.key` is written this way to match Hugging Face format). Last dim is symbolic so a single export serves both non-quantized (head_size) and quantized (compressed) KV caches.
            "past_key_values.value": ["batch_size", self.num_kv_heads, "past_sequence_length", "kv_cache_dim"],                      # For standard models (note that `past_key_values.value` is written this way to match Hugging Face format). Last dim is symbolic so a single export serves both non-quantized (head_size) and quantized (compressed) KV caches.
            "past.conv": [                                                                                                           # For causal convolution models
                *self.context_length_attrs["state_window_dims"],
                "batch_size",
                self.linear_conv_dim,
                self.linear_conv_kernel_dim - 1
            ],
            "past.recurrent": [                                                                                                      # For linear attention models
                *self.context_length_attrs["state_window_dims"],
                "batch_size",
                self.linear_num_value_heads,
                self.linear_key_head_dim,
                self.linear_value_head_dim
            ],
        }
        self.make_inputs_init()

        # Map all output names, types, and shapes
        self.output_names = {
            "hidden_states": "hidden_states",                                                                                        # For standard models where you want to remove the language modeling head from the model (note that `hidden_states` is written this way to match Hugging Face format)
            "logits": "logits",                                                                                                      # For standard models
            "present.key": self.make_cache_names(["full_attention", "sliding_attention"], "present.key"),                            # For standard models (note that `present.key` is written this way to match Hugging Face format)
            "present.value": self.make_cache_names(["full_attention", "sliding_attention"], "present.value"),                        # For standard models (note that `present.value` is written this way to match Hugging Face format)
            "present.conv": self.make_cache_names(["conv", "linear_attention"], "present.conv"),                                     # For causal convolution models
            "present.recurrent": self.make_cache_names(["linear_attention"], "present.recurrent"),                                   # For linear attention models
        }
        self.output_types = {
            "hidden_states": self.io_dtype,                                                                                          # For standard models where you want to remove the language modeling head from the model (note that `hidden_states` is written this way to match Hugging Face format)
            "logits": self.io_dtype,                                                                                                 # For standard models
            "present.key": self.io_dtype,                                                                                            # For standard models (note that `present.key` is written this way to match Hugging Face format)
            "present.value": self.io_dtype,                                                                                          # For standard models (note that `present.value` is written this way to match Hugging Face format)
            "present.conv": self.io_dtype,                                                                                           # For causal convolution models (note that `present.conv` is written this way to match Hugging Face format)
            "present.recurrent": self.io_dtype,                                                                                      # For linear attention models (note that `present.recurrent` is written this way to match Hugging Face format)
        }
        self.output_shapes = {
            "hidden_states": ["batch_size", "sequence_length", self.hidden_size],                                                    # For standard models where you want to remove the language modeling head from the model (note that `hidden_states` is written this way to match Hugging Face format)
            "logits": ["batch_size", "sequence_length", self.vocab_size],                                                            # For standard models
            "present.key": ["batch_size", self.num_kv_heads, "total_sequence_length", "kv_cache_dim"],                               # For standard models (note that `present.key` is written this way to match Hugging Face format). Last dim is symbolic so a single export serves both non-quantized (head_size) and quantized (compressed) KV caches.
            "present.value": ["batch_size", self.num_kv_heads, "total_sequence_length", "kv_cache_dim"],                             # For standard models (note that `present.value` is written this way to match Hugging Face format). Last dim is symbolic so a single export serves both non-quantized (head_size) and quantized (compressed) KV caches.
            "present.conv": [                                                                                                        # For causal convolution models
                *self.context_length_attrs["state_window_dims"],
                "batch_size",
                self.linear_conv_dim,
                self.linear_conv_kernel_dim - 1,
            ],
            "present.recurrent": [                                                                                                   # For linear attention models
                *self.context_length_attrs["state_window_dims"],
                "batch_size",
                self.linear_num_value_heads,
                self.linear_key_head_dim,
                self.linear_value_head_dim,
            ],
        }
        self.make_outputs_init()

        # Store names of nodes already created
        self.node_names = set()

        # Mask-specific variables
        # TODO: Reconcile differences between `seqlens_k` and `key_total_seq_lens` in the GroupQueryAttention and SparseAttention implementations. Ideally the same subgraph can be shared for both.
        self.mask_attrs = {
            "mask_name": "",             # Name of node that outputs 4D causal attention mask (used as add_qk in MultiHeadAttention)
            "seqlens_k": "",             # Sum of each row in attention mask - 1 (used as input to GroupQueryAttention)
            "total_seq_len": "",         # Size of total sequence length in attention mask (used as input to GroupQueryAttention and SparseAttention)
            "block_row_indices": "",     # Row indices of CSR format of block mask (used as input to SparseAttention)
            "block_col_indices": "",     # Col indices of CSR format of block mask (used as input to SparseAttention)
            "key_total_seq_lens": "",    # Sum of each row in attention mask (used as input to SparseAttention)
        }

        # Embedding-specific variables
        self.embed_attrs = {
            "scale": 1,                  # Scale value to multiply output of Embedding layer by
            "emit_component": self.use_paged_attention,  # Standalone lookup for external embedding consumers.
        }

        # LayerNorm-specific variables
        epsilon = config.rms_norm_eps if hasattr(config, "rms_norm_eps") else 1e-06
        self.layernorm_attrs = {
            "simple": True,              # Use SimplifiedLayerNorm/SkipSimplifiedLayerNorm vs. LayerNorm/SkipLayerNorm
            "first_layernorm": True,     # 1st LayerNorm = LayerNorm, then SkipLayerNorm for all subsequent LayerNorms
            "last_layernorm": False,     # Last LayerNorm = SkipLayerNorm with only output 0 (no output 3)
            "root_input": "",            # Root input from parent node for LayerNorm and SkipLayerNorm
            "skip_input": "",            # Skip input from parent node for SkipLayerNorm
            "output_0": "",              # Output 0 for LayerNorm and SkipLayerNorm
            "output_3": "",              # Output 3 for SkipLayerNorm
            "add_offset": 0,             # Offset value for LayerNorm weight
            "epsilon": epsilon,          # Epsilon value to avoid `sqrt(0)` in LayerNorm
            "cast": {                    # Casting LayerNorm-specific variables
                "use_fp32": False,       # Use float32 precision to compute LayerNorm
                "root_input": False,     # Cast root_input
                "skip_input": False,     # Cast skip_input
                "output_0": False,       # Cast output_0
                "output_3": False,       # Cast output_3
            },
        }

        # MatMul-specific variables
        is_lora = hasattr(config, "peft_type") and config.peft_type == "LORA"
        self.matmul_attrs = {
            "use_lora": is_lora,         # Use LoRA/QLoRA format
            "weights_prepacked": False,  # It offline prepacks the weights into the fpA_intB mixed-GEMM layout so the kernel can consume them directly:
                                         # CUDA MatMulNBits layout: 0 = off (raw blockwise layout), 1 = SM80/Ampere fpA_intB layout,
                                         # 2 = SM90/Hopper fpA_intB layout. Only meaningful on the CUDA EP; other EPs keep the raw blockwise layout.
        }

        # RoPE-specific variables
        position_scale = config.rope_position_scale if hasattr(config, "rope_position_scale") else 1
        partial_rotary_factor = config.partial_rotary_factor if hasattr(config, "partial_rotary_factor") else 1.0
        rope_dim = int(self.head_size * partial_rotary_factor) if partial_rotary_factor != 1.0 else 0
        rope_theta = (
            config.rope_theta
            if hasattr(config, "rope_theta")
            else config.rope_embedding_base
            if hasattr(config, "rope_embedding_base")
            else 10000
        )
        self.rope_attrs = {
            "op_type": "RotaryEmbedding",                    # Rotary embedding op to use
            "create_caches": True,                           # Create cos/sin caches for rotary embeddings
            "save_caches": True,                             # Auto-save cos/sin caches for rotary embeddings after creation
            "cache_length": self.context_length,             # Cache length to use when creating cos/sin caches for rotary embeddings
            "position_start": 0,  # First signed coordinate represented by the rotary cache
            "theta": rope_theta,                             # Base value if calculating cos/sin caches from scratch
            "partial_rotary_factor": partial_rotary_factor,  # Factor for partial rotary embeddings
            "interleaved": 0,                                # Interleave the rotary embeddings (e.g. [0, 0, 0, 1, 1, 1] to [0, 1, 0, 1, 0, 1], RotaryEmbedding kernel expects a default value of 0)
            "rotary_embedding_dim": rope_dim,                # For partial rotary embeddings (RotaryEmbedding kernel expects a default value of 0)
            "rescale_factors": 1,                            # Rescale factors when calculating `inv_freq` in rotary embeddings
            "t_dtype": torch.int64,                          # Torch dtype when calculating `t` in rotary embeddings
            "position_scale": position_scale,                # Scale value when calculating `t` in rotary embeddings
            "mscale": 1,                                     # Magnitude scaling factor when scaling `emb.cos()/emb.sin()` in rotary embeddings
            "mscale_policy": "",                             # Magnitude scaling policy when scaling `emb.cos()/emb.sin()` in rotary embeddings
            "mrope_layout": 0,                               # M-RoPE layout: 0 = sectioned (contiguous T/H/W chunks), 1 = interleaved, 2 = blocked
            "mrope_section": [],                             # M-RoPE sections: list of section sizes for the rotary embeddings
            "cast": {                                        # Casting RoPE-specific variables
                "use_fp32": False,                           # Use float32 precision to compute RoPE
                "root_input": False,                         # Cast root_input
                "output_0": False,                           # Cast output_0
            },
        }
        self.make_rope_init(config)

        # Attention-specific variables (MHA, GQA, GQA + Rot.Emb., etc.)
        attn_softcap = config.attn_logit_softcapping if getattr(config, "attn_logit_softcapping", None) is not None else 0.0  # default is 0.0 in GroupQueryAttention kernel
        self.attention_attrs = {
            # Attributes for MHA, GQA, etc:
            "q_path": "",                                    # Q path to attention
            "k_path": "",                                    # K path to attention
            "v_path": "",                                    # V path to attention
            "o_path": "",                                    # O path from attention
            "op_type": "MultiHeadAttention",                 # Attention op to use
            "scale": 1 / np.sqrt(self.head_size),            # Scale value after calculating Q x K' in attention
            "softcap": attn_softcap,                         # Softcap value to prevent values from exploding in attention
            "use_rope_in_attn": False,                       # Use rotary embeddings within attention (instead of a separate RotaryEmbedding op)
            "use_packed_matmul": False,                      # Use packed MatMul (instead of 3 separate MatMuls for Q/K/V)
            "rope": True,                                    # Use rotary embeddings in attention subgraph
            "q_norm": False,                                 # LayerNorm after MatMul in Q path
            "k_norm": False,                                 # LayerNorm after MatMul in K path
            "qk_norm_epsilon": epsilon,                      # Epsilon value for Q/K norm in GroupQueryAttention
            "sinks": False,                                  # Sink values for softmax in attention
            # Attributes for packed Attention op:
            "root_input": "",                                # Root input to attention
            "weights": "",                                   # Weights for attention
            "bias": "",                                      # Bias for attention
            "mask_filter_value": -10000.0,                   # Masking value to use in attention mask
            "unidirectional": False,                         # Whether every token can only attend to previous tokens
            "use_matmul_in_attn": False,                     # Use MatMuls with attention (instead of separate MatMul ops)
            # Attributes for PagedAttention op:
            "paged_block_size": None,                        # KV cache block size (set when use_paged_attention is enabled)
        }
        self.make_attention_init(config)

        # KV-cache specific variables
        # kv_cache_quant_scheme bakes one KV cache format into the exported graph. With CUDA PagedAttention,
        # a model exported with an unquantized (fp16/bf16) cache can instead choose its KV cache format at
        # runtime by preset (e.g. int8_g64, fp8_token_head, nvfp4_g16, k8v4) through
        # model.decoder.kv_cache.format.preset in genai_config.json, so trying another format needs no re-export.
        quant_scheme = extra_options.get("kv_cache_quant_scheme", "none")
        quant_type = (
            ir.DataType.INT8
            if quant_scheme.startswith("int8")
            else ir.DataType.INT4
            if quant_scheme.startswith("int4")
            else ir.DataType.FLOAT8E4M3FN
            if quant_scheme.startswith("fp8")
            else None
        )
        bit_width = 4 if quant_type == ir.DataType.INT4 else 8 if quant_type is not None else 0
        quant_mode = "PER_TOKEN_HEAD" if quant_scheme.endswith("per_token") else "PER_CHANNEL" if quant_scheme.endswith("per_channel") else "PER_TENSOR"
        self.kv_cache_attrs = {
            "quant_scheme": quant_scheme,                                 # Quantization scheme for key-value caches
            "quant_type": quant_type,                                     # Quantization type for key-value caches
            "bit_width": bit_width,                                       # Bit width for key-value caches
            "quant_mode": quant_mode,                                     # Quantization mode for key-value caches
            "scales_path": extra_options.get("kv_cache_scale_file", ""),  # Filepath to where the calibrated scales are stored on disk
        }
        self.make_kv_cache_init()

        # MLP-specific variables
        self.mlp_attrs = {
            "use_proj": True,                                # Use projection style for MLP (GateProj/UpProj/DownProj)
            "use_fc": False,                                 # Use fully-connected style for MLP (FC1/FC2)
            "output_0": "",                                  # Output 0 for MLP subgraph
        }

        # Make quantization config for multiple `attrs` dictionaries to reference
        self.make_quant_config_init()

        # MoE-specific variables
        self.make_moe_attrs_init(config)
        self.make_moe_init()

        # LM head-specific variables
        lm_head_softcap = config.final_logit_softcapping if getattr(config, "final_logit_softcapping", None) is not None else 0.0  # default is 0.0 in GroupQueryAttention kernel
        self.lm_head_attrs = {
            "scale": 1,                                      # Scale value to multiply output of LM head by
            "mask": None,                                    # LM head mask for tokens in the vocabulary
            "softcap": lm_head_softcap,                      # Softcap value to prevent values from exploding in LM head
        }
        self.make_lm_head_init(config)

        # Global quantization-specific variables (INT4, INT8, etc.)
        nodes_to_exclude = [override.match["name"] for override in self.quant_config.weights.overrides if override.exclude]

        # matmulnbits_weights_prepacked is a CUDA-only MatMulNBits (int4/int8) layout selector. It offline
        # prepacks the weights into the fpA_intB mixed-GEMM layout so the kernel can consume them directly:
        # 0 = off (raw blockwise layout), 1 = SM80/Ampere fpA_intB layout (weight_prepacked=1),
        # 2 = SM90/Hopper fpA_intB layout (weight_prepacked=2). Only meaningful on the CUDA EP; other EPs
        # keep the raw blockwise layout. The execution provider and active NVIDIA GPU SM determine the mode.
        self.matmul_attrs["weights_prepacked"] = self.quant_config.runtime.matmulnbits_weights_prepacked

        self.quant_attrs = {
            "accuracy_level": self.quant_config.weights.accuracy_level,                    # ORT quantization accuracy level for MatMulNBits
            "qmoe_block_size": self.quant_config.moe.block_size,                           # QMoE block size (MXFP4 is pinned to 32 and NVFP4 to 16 inside MoEConfig)
            "qmoe_weights_prepacked": self.quant_config.moe.weights_prepacked,
            "matmul_block_size": int(self.quant_config.weights.block_size),                # MatMulNBits block size
            "bits": 8 if self.onnx_dtype in {ir.DataType.INT8, ir.DataType.UINT8} else 4,  # Dense MatMulNBits weight bit-width (int4 vs int8 precision)
            "is_symmetric": self.quant_config.weights.symmetric,                           # Use symmetric zero-centered weight quantization
            "op_types_to_quantize": self.quant_config.weights.op_types,                    # Operator types eligible for weight quantization
            "embedding_bits": resolve_dtype(self.extra_options["embedding_quant_type"]).bits
            if self.extra_options.get("embedding_quant_type")
            else (8 if self.onnx_dtype in {ir.DataType.INT8, ir.DataType.UINT8} else 4),
            "nodes_to_exclude": nodes_to_exclude,                                          # Node names excluded from weight quantization
            "use_qdq": self.quant_config.runtime.use_qdq,                                  # Create QuantizeLinear/DequantizeLinear nodes for quantized weights instead of using MatMulNBits.
        }
        self.make_quant_init(config)

        # Initialize tied embeddings
        self.make_tied_embeddings_init(config)

    def make_config_init(self, config):
        """
        Initialize the model configuration.

        This method can be overridden in subclasses to customize the initialization of the model configuration.
        """
        # Note: the order in which the below cases are executed does matter. There are some cases
        # where a config.json file contains nested sections where all of them are covered below.
        # Ex: there could be a rope_parameters section inside a text_config.
        if hasattr(config, "text_config"):
            # Collapse all options inside text_config to the top-level config for easier access.
            text_config = config.text_config
            for key in text_config:
                if not hasattr(config, key):
                    setattr(config, key, getattr(text_config, key))

        if hasattr(config, "rope_scaling"):
            # Collapse all options inside rope_scaling to rope_parameters for easier access.
            rope_scaling = config.rope_scaling
            for key in rope_scaling:
                if not hasattr(config, "rope_parameters"):
                    config.rope_parameters = dict()
                if not hasattr(config.rope_parameters, key):
                    config.rope_parameters[key] = rope_scaling[key]

        if hasattr(config, "rope_parameters") and isinstance(config.rope_parameters, dict):
            # Collapse all options inside rope_parameters to the top-level config for easier access.
            rope_params = config.rope_parameters
            for key in rope_params:
                if not hasattr(config, key):
                    setattr(config, key, rope_params[key])

    def make_context_length_init(self, config):
        """Initialize settings related to context length (e.g. sliding window, paged KV-cache)."""
        self.window_size = getattr(config, "sliding_window", -1)  # default is -1 in attention kernels

        # Build packed, variable-length inputs for the continuous-batching engine.
        self.use_paged_attention = self.extra_options.get("use_paged_attention", False)
        self.context_length_attrs["window_kv_cache"] = self.extra_options.get("windowed_kv_cache", True)

        # Optionally widen the recurrent/conv state I/O into a window of the last W per-position
        # states (`state_window=W`): {past,present}.%d.{conv,recurrent} become
        # [W, B, ...] instead of [B, ...], right-aligned, with slot W-1 holding the state after the
        # final token of the forward (i.e. the unwindowed state) and being the only slot the op
        # reads back. This lets a multi-token (num_speculative_tokens>1) MTP self-speculative loop
        # CROP the recurrent state to the accepted prefix on partial accept -- copying slot `a`
        # into slot W-1 -- instead of running a full-cost main-model replay forward.
        #
        # W must be at least num_speculative_tokens+1 (the length of a verify forward).
        # 0 (the default) disables the window entirely and produces
        # the legacy unwindowed state I/O (no cropping, so MTP falls back to snapshot + replay).
        # Requires ORT kernels that understand the `state_window` attribute.
        state_window = int(self.extra_options.get("state_window", 0))
        self.context_length_attrs["state_window"] = state_window

        # Leading-axis window extent to splice into the state shapes, or none when unwindowed.
        self.context_length_attrs["state_window_dims"] = [state_window] if state_window else []

        # Instead of retaining a window of whole states, a forward can emit up to N compact per-token
        # transitions (a conv value plus a recurrent capsule per layer) that the engine replays to land
        # on any accepted prefix. 0 (the default) omits the capture I/O entirely.
        self.context_length_attrs["state_update_capacity"] = int(self.extra_options.get("state_update_capacity", 0))
        # The next verify step commits the accepted prefix of those transitions itself (pending_state_update
        # inputs), so the engine skips its separate replay pass.
        self.context_length_attrs["deferred_state_update"] = bool(self.extra_options.get("deferred_state_update", False))

        # Zero lets the runtime choose the EP-specific number of positions retained beyond the window.
        self.context_length_attrs["window_kv_cache_slack"] = 0

    def make_ep_expansions_init(self):
        """
        Replace the current class's methods with the appropriate expansion class's methods.

        For an EP with specific subgraph requirements, this can be used to extend the current class
        with additional functionality provided by the expansion class.
        """
        if self.ep in {"trt-rtx", "dml"}:
            from .expansions import DML, TRT_RTX

            expansion = TRT_RTX if self.ep == "trt-rtx" else DML
            for name, method in vars(expansion).items():
                if callable(method):
                    setattr(self, name, method.__get__(self, self.__class__))

        elif self.ep == "webgpu":
            from .expansions import WebGPU

            if self.extra_options.get("enable_webgpu_graph", False):
                self.make_attention_mask_reformatting_for_gqa = (
                    WebGPU.make_attention_mask_graph_capture_reformatting_for_gqa.__get__(self, self.__class__)
                )

        else:
            return

    def make_cache_names(self, valid_layer_types, input_format_name):
        """Return cache names for layers whose type is in the valid layer types."""
        name_prefix, cache_type = input_format_name.rsplit(".", 1)
        return {
            layer_id: f"{name_prefix}.{layer_id}.{cache_type}"
            for layer_id, layer_type in enumerate(self.layer_types)
            if layer_type in valid_layer_types
        }

    def make_inputs_init(self):
        self.input_names.update(
            {
                "block_table": "block_table",
                "block_table_windowed": "block_table_windowed",
                "cumulative_sequence_lengths": "cumulative_sequence_lengths",
                "past_sequence_lengths": "past_sequence_lengths",
                "attention_metadata": "attention_metadata",
                "logits_indices": "logits_indices",
            }
        )
        self.input_types.update(
            {
                "block_table": ir.DataType.INT32,
                "block_table_windowed": ir.DataType.INT32,
                "cumulative_sequence_lengths": ir.DataType.INT32,
                "past_sequence_lengths": ir.DataType.INT32,
                "attention_metadata": ir.DataType.INT32,
                "logits_indices": ir.DataType.INT32,
            }
        )
        self.input_shapes.update(
            {
                "block_table": ["batch_size", "max_num_blocks"],
                "block_table_windowed": ["batch_size", "max_num_blocks"],
                "cumulative_sequence_lengths": ["batch_size + 1"],
                "past_sequence_lengths": ["batch_size"],
                "attention_metadata": [3],
                "logits_indices": ["num_logits"],
            }
        )

        # Row dim of paged hidden states; "num_logits" once the LM head's rows have been selected.
        self.hidden_rows_dim = "num_tokens"

        # Manage the inputs for the embedding
        self.exclude_embeds = self.extra_options.get("exclude_embeds", False)
        if self.exclude_embeds:
            del self.input_names["input_ids"]
        else:
            del self.input_names["inputs_embeds"]

        # Manage the inputs for linear attention + causal conv
        if "conv" not in self.layer_types and "linear_attention" not in self.layer_types:
            del self.input_names["past.conv"]
        if "linear_attention" not in self.layer_types:
            del self.input_names["past.recurrent"]

        # Manage the inputs for paged attention
        if self.use_paged_attention:
            self.input_shapes["input_ids"] = ["num_tokens"]
            if self.exclude_embeds:
                self.input_shapes["inputs_embeds"] = ["num_tokens", self.hidden_size]
            self.input_shapes["past_key_values.key"] = ["num_blocks", "block_size", self.num_kv_heads, self.head_size]
            self.input_shapes["past_key_values.value"] = ["num_blocks", "block_size", self.num_kv_heads, self.head_size]
            if "attention_mask" in self.input_names:
                del self.input_names["attention_mask"]
            if not self.has_windowed_paged_layers():
                del self.input_names["block_table_windowed"]
            if not self.extra_options.get("prune_lm_head", False):
                del self.input_names["logits_indices"]
            if self.extra_options.get("tree_verification", False):
                # UBTree verification packs a draft tree per request; each paged attention, causal conv, and
                # GatedDeltaNet node reads the parent offsets to follow tree ancestry instead of token order.
                self.input_names["tree_parent_ids"] = "tree_parent_ids"
                self.input_types["tree_parent_ids"] = ir.DataType.INT32
                self.input_shapes["tree_parent_ids"] = ["num_tokens"]
        else:
            for name in [
                "block_table",
                "block_table_windowed",
                "cumulative_sequence_lengths",
                "past_sequence_lengths",
                "attention_metadata",
                "logits_indices",
            ]:
                del self.input_names[name]

    def make_outputs_init(self):
        # Always use float32 logits to improve accuracy in the case of bf16 models.
        if self.io_dtype == ir.DataType.BFLOAT16:
            self.output_types["logits"] = ir.DataType.FLOAT

        # Manage the outputs for linear attention + causal conv
        if "conv" not in self.layer_types and "linear_attention" not in self.layer_types:
            self.output_names.pop("present.conv", None)
        if "linear_attention" not in self.layer_types:
            self.output_names.pop("present.recurrent", None)

        # Manage the outputs for the LM head and hidden states
        self.exclude_lm_head = self.extra_options.get("exclude_lm_head", False)
        self.include_hidden_states = self.extra_options.get("include_hidden_states", False)
        self.prune_lm_head = self.extra_options.get("prune_lm_head", False)

        # Auxiliary hidden states for an EAGLE3/DFlash-style drafter. Entry `i` is the residual
        # stream *entering* decoder layer i, which only exists as a tensor inside layer i's skip
        # layer norm -- taking the layer boundary instead is an off-by-one that silently yields a
        # drafter whose acceptance rate saturates at 1.000.
        aux_hidden_state_layers = self.extra_options.get("aux_hidden_state_layers", "")
        try:
            self.aux_hidden_state_layers = [
                int(layer_id) for layer_id in str(aux_hidden_state_layers).split(",") if layer_id.strip()
            ]
        except ValueError as error:
            raise ValueError(
                "aux_hidden_state_layers must be a comma-separated list of integers, "
                f"got {aux_hidden_state_layers!r}."
            ) from error
        self.aux_hidden_state_taps = {}

        if self.prune_lm_head and self.exclude_lm_head:
            self.prune_lm_head = False

        # Manage the outputs for paged attention
        if self.use_paged_attention:
            self.output_shapes["present.key"] = ["num_blocks", "block_size", self.num_kv_heads, self.head_size]
            self.output_shapes["present.value"] = ["num_blocks", "block_size", self.num_kv_heads, self.head_size]
            self.output_shapes["hidden_states"] = ["num_tokens", self.hidden_size]
            logits_first_dim = "num_logits" if self.prune_lm_head else "num_tokens"
            self.output_shapes["logits"] = [logits_first_dim, self.vocab_size]

        if not (self.include_hidden_states or self.exclude_lm_head):
            del self.output_names["hidden_states"]

        if self.aux_hidden_state_layers:
            invalid = [i for i in self.aux_hidden_state_layers if not 1 <= i < self.num_layers]
            if invalid:
                raise ValueError(
                    f"aux_hidden_state_layers {invalid} are outside [1, {self.num_layers}); entry i is the "
                    "residual stream entering decoder layer i."
                )
            self.output_names["aux_hidden_states"] = "aux_hidden_states"
            self.output_types["aux_hidden_states"] = self.io_dtype
            self.output_shapes["aux_hidden_states"] = self.make_hidden_state_shape(
                last_dim=self.hidden_size * len(self.aux_hidden_state_layers)
            )

        if self.exclude_lm_head:
            del self.output_names["logits"]

    def make_rope_init(self, config):
        if not hasattr(config, "rope_parameters") or not isinstance(config.rope_parameters, dict):
            # Early return if no RoPE parameters are set
            return

        if config.rope_parameters["rope_type"] == "yarn":
            # For models that use YARN (e.g. GPT-OSS, Ministral-3)
            factor = config.rope_parameters["factor"] if "factor" in config.rope_parameters else 0
            beta_slow = config.rope_parameters["beta_slow"] if "beta_slow" in config.rope_parameters else 0
            beta_fast = config.rope_parameters["beta_fast"] if "beta_fast" in config.rope_parameters else 0

            self.rope_attrs["mscale_policy"] = config.rope_parameters["rope_type"]
            self.rope_attrs["mscale"] = self.make_mscale(
                factor,
                config_mscale=config.rope_parameters.get("mscale", 0),
                config_mscale_all_dim=config.rope_parameters.get("mscale_all_dim", 0),
            )
            self.rope_attrs["rescale_inv_freq"] = {
                "factor": factor,
                "ntk_alpha": beta_slow,
                "ntk_beta": beta_fast,
            }

        elif config.rope_parameters["rope_type"] == "default":
            if config.rope_parameters.get("mrope_section") is not None:
                # For models that use MRoPE (e.g. Qwen-2.5 VL, Qwen-3 VL)
                self.rope_attrs["op_type"] = "MRotaryEmbedding"
                self.rope_attrs["mrope_section"] = config.rope_parameters["mrope_section"]  # Sections for MRoPE

        elif config.rope_parameters["rope_type"] == "linear":
            # For models that use linear scaling (e.g. NeuTTS Nano)
            # Hugging Face: modeling_rope_utils._compute_linear_scaling_rope_parameters — inv_freq /= factor
            # Equivalent to inv_freq = 1 / (factor * theta ** (i / dim)) in make_rotary_embedding_caches_from_scratch.)
            self.rope_attrs["rescale_factors"] = config.rope_parameters["factor"]

        else:
            raise NotImplementedError(f"The {config.rope_parameters['rope_type']} RoPE style is not currently supported.")

    def is_gqa_supported(self) -> bool:
        valid_gqa_configurations = {
            ("cpu", ir.DataType.FLOAT),
            ("cuda", ir.DataType.FLOAT16),
            ("cuda", ir.DataType.BFLOAT16),
            ("dml", ir.DataType.FLOAT16),
            ("amdgpu", ir.DataType.FLOAT16),
            ("mlx", ir.DataType.FLOAT16),
            ("mlx", ir.DataType.BFLOAT16),
            ("webgpu", ir.DataType.FLOAT16),
            ("webgpu", ir.DataType.FLOAT),
            ("trt-rtx", ir.DataType.FLOAT16),
            ("trt-rtx", ir.DataType.BFLOAT16),
        }
        return (self.ep, self.io_dtype) in valid_gqa_configurations

    def is_packed_attn_supported(self) -> bool:
        valid_packed_attn_configurations = {
            ("cpu", ir.DataType.FLOAT),
            ("cuda", ir.DataType.FLOAT),
            ("cuda", ir.DataType.FLOAT16),
            ("cuda", ir.DataType.BFLOAT16),
            ("dml", ir.DataType.FLOAT16),
            ("dml", ir.DataType.FLOAT),
            ("webgpu", ir.DataType.FLOAT16),
            ("webgpu", ir.DataType.FLOAT),
            ("trt-rtx", ir.DataType.FLOAT),
            ("trt-rtx", ir.DataType.FLOAT16),
            ("trt-rtx", ir.DataType.BFLOAT16),
        }
        return (self.ep, self.io_dtype) in valid_packed_attn_configurations

    def is_packed_matmul_supported(self):
        # Packed MatMul with LoRA/QLoRA is not currently supported
        # use_packed_matmul can be overrided by upstream quantization choice
        # (e.g., when q_proj, k_proj, v_proj have different quantization settings)
        return (
            self.ep not in ["dml"]
            and not self.matmul_attrs["use_lora"]
        )

    def is_fused_rope_supported(self):
        # DML EP requires separate RoPE op, so fused RoPE is not supported on DML.
        return self.ep not in ["dml"]

    def is_fused_qk_norm_gqa_supported(self):
        return (
            self.attention_attrs["op_type"] == "GroupQueryAttention"
            and self.ep in {"cuda", "webgpu"}
            and (not self.attention_attrs["rope"] or self.attention_attrs["use_rope_in_attn"])
        )

    def make_paged_attention_init(self):
        valid_paged_configurations = {
            ("cuda", ir.DataType.FLOAT16),
            ("cuda", ir.DataType.BFLOAT16),
            ("mlx", ir.DataType.FLOAT16),
            ("mlx", ir.DataType.BFLOAT16),
            ("webgpu", ir.DataType.FLOAT16),
            ("amdgpu", ir.DataType.FLOAT16),
        }
        if (self.ep, self.io_dtype) not in valid_paged_configurations:
            raise NotImplementedError(
                "PagedAttention (use_paged_attention=true) requires CUDA with FP16/BF16, MLX with FP16/BF16, "
                f"WebGPU with FP16, or AMDGPU with FP16, not ({self.ep}, {self.io_dtype})."
            )
        if self.ep in {"amdgpu", "mlx"}:
            self.validate_explicit_paged_block_count()
        if self.ep == "amdgpu" and self.attention_attrs["softcap"] != 0:
            raise NotImplementedError("AMDGPU paged attention does not support nonzero softcap.")
        block_size = int(self.extra_options.get("paged_block_size", 256))
        self.attention_attrs["paged_block_size"] = block_size
        if "multi_cache" in self.rope_attrs and self.original_context_length % block_size != 0:
            raise ValueError(
                "paged_block_size must evenly divide original_max_position_embeddings "
                "for models that use short and long rotary caches."
            )
        self.attention_attrs["op_type"] = "PagedAttention"
        print("PagedAttention (PA) is used in this model.")

        # Packed Q/K/V MatMul is used unless disabled by LoRA/QLoRA or Q/K norm.
        self.attention_attrs["use_packed_matmul"] = (
            not self.matmul_attrs["use_lora"]
            and not self.attention_attrs["q_norm"]
            and not self.attention_attrs["k_norm"]
        )

        # Some architectures require a separate RoPE op before PagedAttention.
        self.attention_attrs["use_rope_in_attn"] = self.is_fused_rope_supported()
        if self.attention_attrs["use_rope_in_attn"] and "position_ids" in self.input_names:
            del self.input_names["position_ids"]

    def make_attention_init(self, config):
        self.q_size = self.num_attn_heads * self.head_size
        self.kv_size = self.num_kv_heads * self.head_size

        if self.use_paged_attention:
            self.make_paged_attention_init()

        elif self.is_gqa_supported():
            # Change model settings for GroupQueryAttention
            self.attention_attrs["op_type"] = "GroupQueryAttention"
            print("GroupQueryAttention (GQA) is used in this model.")

            # Some EPs don't support packed Q/K/V for GQA yet
            self.attention_attrs["use_packed_matmul"] = self.is_packed_matmul_supported()

            # Some EPs don't support fusing rotary embeddings inside GQA yet
            self.attention_attrs["use_rope_in_attn"] = self.is_fused_rope_supported()
            if self.attention_attrs["use_rope_in_attn"]:
                # GQA + Rot.Emb. does not require `position_ids` as input
                del self.input_names["position_ids"]

        elif self.is_packed_attn_supported():
            # Change model settings for packed Attention
            self.attention_attrs["op_type"] = "Attention"
            self.attention_attrs["use_matmul_in_attn"] = True
            print("Attention (packed) is used in this model.")

        self.past_present_share_buffer = self.attention_attrs["op_type"] in ("GroupQueryAttention", "PagedAttention")

    def make_kv_cache_init(self):
        rotation = self.extra_options.get("kv_cache_rotation", "none").lower()
        if rotation not in {"none", "hadamard"}:
            raise ValueError("kv_cache_rotation must be none or hadamard.")
        self.kv_cache_attrs["rotation"] = rotation.upper()
        if rotation != "none":
            if self.ep != "cuda" or not self.use_paged_attention:
                raise ValueError("kv_cache_rotation requires CUDA PagedAttention.")
            if self.head_size not in {16, 32, 64, 128, 256}:
                raise ValueError("Hadamard KV rotation requires head_size in {16, 32, 64, 128, 256}.")
            if self.kv_cache_attrs["quant_mode"] == "PER_CHANNEL":
                raise ValueError("Hadamard KV rotation does not support per-channel scales.")
        if self.kv_cache_attrs["quant_mode"] == "PER_TOKEN_HEAD":
            if self.ep != "cuda" or not self.use_paged_attention:
                raise ValueError("Per-token KV quantization requires CUDA PagedAttention.")
            if self.kv_cache_attrs["scales_path"]:
                raise ValueError("Per-token KV quantization does not use kv_cache_scale_file.")
        if self.kv_cache_attrs["quant_scheme"] == "none":
            # Return early if quantized KV caches aren't used
            return

        if self.attention_attrs["op_type"] not in {"GroupQueryAttention", "PagedAttention"}:
            # Return early if invalid op is used
            raise ValueError("Quantized KV cache requires GroupQueryAttention or PagedAttention.")

        if self.ep not in {"cpu", "cuda", "mlx"}:
            # Return early if selected EP is not supported with quantized KV caches
            raise ValueError(
                "Quantized KV cache is only supported for the CPU, CUDA, and MLX execution providers. "
                f"Got execution_provider='{self.ep}'."
            )
        if self.ep == "mlx" and self.kv_cache_attrs["quant_scheme"] not in {
            "int8_per_tensor",
            "int8_per_channel",
            "int4_per_tensor",
            "int4_per_channel",
        }:
            raise ValueError(
                "MLX quantized KV cache supports static integer schemes only "
                "(int8_per_tensor, int8_per_channel, int4_per_tensor, int4_per_channel). "
                f"Got '{self.kv_cache_attrs['quant_scheme']}'."
            )

        cache_dtype = (
            # FP8 E4M3: stored one byte per element (no bit-packing), kernel selects the fp8
            # path from the cache element type; kv_cache_bit_width stays 8.
            ir.DataType.FLOAT8E4M3FN
            if self.kv_cache_attrs["quant_scheme"].startswith("fp8")
            else ir.DataType.UINT8
            if self.kv_cache_attrs["bit_width"] == 4
            else ir.DataType.INT8
        )

        # Update input and output KV cache dtypes
        self.input_types["past_key_values.key"] = cache_dtype
        self.input_types["past_key_values.value"] = cache_dtype
        self.output_types["present.key"] = cache_dtype
        self.output_types["present.value"] = cache_dtype

        # Update input and output KV cache shapes based on bit width
        if self.kv_cache_attrs["bit_width"] == 4:
            packed_head_size = (self.head_size + 1) // 2
            self.input_shapes["past_key_values.key"][-1] = packed_head_size
            self.input_shapes["past_key_values.value"][-1] = packed_head_size
            self.output_shapes["present.key"][-1] = packed_head_size
            self.output_shapes["present.value"][-1] = packed_head_size

        # Restrict buffer sharing with quantized KV caches to specific EPs
        self.past_present_share_buffer = self.ep == "cuda"

        # Save calibrated scales for quantized KV caches
        if self.kv_cache_attrs["quant_mode"] == "PER_TOKEN_HEAD":
            self.make_kv_cache_scale_io()
        else:
            self.make_kv_cache_scale_initializers()

    def make_kv_cache_scale_io(self):
        for side in ("key", "value"):
            input_key = f"past_key_values.{side}_scale"
            output_key = f"present.{side}_scale"
            self.input_names[input_key] = {
                layer_id: name + "_scale" for layer_id, name in self.input_names[f"past_key_values.{side}"].items()
            }
            self.output_names[output_key] = {
                layer_id: name + "_scale" for layer_id, name in self.output_names[f"present.{side}"].items()
            }
            self.input_types[input_key] = ir.DataType.FLOAT16
            self.output_types[output_key] = ir.DataType.FLOAT16
            self.input_shapes[input_key] = ["num_blocks", "block_size", self.num_kv_heads]
            self.output_shapes[output_key] = ["num_blocks", "block_size", self.num_kv_heads]

    def get_kv_cache_scale_names(self, layer_id):
        # Convention-based initializer names for the per-layer KV cache quantization scales,
        # matching the `model.layers.{layer_id}.attn.*` naming used by other attention
        # initializers (like `get_qk_norm_weight_names`).
        return (
            f"model.layers.{layer_id}.attn.k_scale",
            f"model.layers.{layer_id}.attn.v_scale",
        )

    def get_kv_cache_calibration_factor(self, file_qmax):
        return kv_cache_calibration_factor(file_qmax, self.kv_cache_attrs["quant_scheme"])

    def make_kv_cache_scale_initializers(self):
        per_channel = self.kv_cache_attrs["quant_mode"] == "PER_CHANNEL"
        scale_size = self.num_kv_heads * self.head_size if per_channel else 1

        # Calibrated per-layer scales are required and supplied via a JSON file. Optional
        # `layer_ids` maps sparse scale entries to their original model layers; without it,
        # the scale arrays use the legacy dense 0..num_layers-1 order.
        if self.kv_cache_attrs["scales_path"] == "":
            raise ValueError("kv_cache_scale_file is required when kv_cache_quant_scheme is enabled.")

        # Load JSON file
        with open(self.kv_cache_attrs["scales_path"], encoding="utf-8") as file:
            scale_data = json.load(file)

        # Identify the section of the JSON file corresponding to this model.
        scale_section = os.path.splitext(os.path.basename(getattr(self, "filename", "model.onnx")))[0]
        if scale_section in scale_data:
            scale_data = scale_data[scale_section]

        # Load per-layer scales for KV caches
        try:
            k_scales_per_layer = scale_data["scales"]["k_scales"]
            v_scales_per_layer = scale_data["scales"]["v_scales"]
        except (KeyError, TypeError):
            raise ValueError("Scales file must contain scales.k_scales and scales.v_scales.")

        layer_ids = scale_data.get("layer_ids", None)
        scale_factor = self.get_kv_cache_calibration_factor(scale_data.get("qmax", None))
        if layer_ids is None:
            layer_ids = list(range(self.num_layers))
            expected_scale_count = self.num_layers
        else:
            # Validate layer ids
            if not isinstance(layer_ids, list) or any(type(layer_id) is not int for layer_id in layer_ids):
                raise ValueError("kv_cache_scale_file layer_ids must be a list of integer model layer IDs.")
            if not layer_ids:
                raise ValueError("kv_cache_scale_file layer_ids must not be empty.")
            if len(set(layer_ids)) != len(layer_ids):
                raise ValueError("kv_cache_scale_file layer_ids must not contain duplicates.")
            if any(layer_id < 0 or layer_id >= self.num_layers for layer_id in layer_ids):
                raise ValueError(
                    f"Scales file layer_ids must be in [0, {self.num_layers}), got {layer_ids}."
                )

            # `make_cache_names` keys the cache names by model layer id, so the layers that
            # actually carry a KV cache are the keys.
            kv_layer_ids = set(self.input_names.get("past_key_values.key", {}))
            if set(layer_ids) != kv_layer_ids:
                raise ValueError(
                    f"kv_cache_scale_file layer_ids must match the model's KV-cache layers; "
                    f"got {sorted(layer_ids)}, expected {sorted(kv_layer_ids)}."
                )
            expected_scale_count = len(layer_ids)
        if len(k_scales_per_layer) != expected_scale_count or len(v_scales_per_layer) != expected_scale_count:
            raise ValueError(
                f"kv_cache_scale_file must provide {expected_scale_count} per-layer scales, "
                f"got k={len(k_scales_per_layer)} v={len(v_scales_per_layer)}"
            )

        # PagedAttention validates the per-channel scale shape and requires the canonical
        # (kv_num_heads, 1, head_size) form, while GroupQueryAttention only looks at the element
        # count. Emit the canonical shape on the paged path and keep the flat vector elsewhere.
        scale_shape = (self.num_kv_heads, 1, self.head_size) if (per_channel and self.use_paged_attention) else (-1,)

        # Create a helper function for reformatting a scale tensor to the right output format
        def make_kv_cache_scale(per_layer, scale_index, layer_id):
            scale = np.asarray(per_layer[scale_index], dtype=np.float32).reshape(-1)
            if scale.size != scale_size:
                raise ValueError(
                    f"kv_cache scale for layer {layer_id} has size {scale.size}, expected {scale_size}"
                )
            if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
                raise ValueError(f"kv_cache scale for layer {layer_id} must contain finite positive values")
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                scale = (scale.astype(np.float64) * scale_factor).astype(np.float32)
            if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
                raise ValueError(f"Rescaled kv_cache scale for layer {layer_id} must contain finite positive values")
            return scale.reshape(scale_shape)

        # Make initializers for each scale tensor
        for scale_index, layer_id in enumerate(layer_ids):
            k_scale_name, v_scale_name = self.get_kv_cache_scale_names(layer_id)
            self.make_initializer(make_kv_cache_scale(k_scales_per_layer, scale_index, layer_id), k_scale_name)
            self.make_initializer(make_kv_cache_scale(v_scales_per_layer, scale_index, layer_id), v_scale_name)

    def make_quant_config_init(self):
        self.quant_config = copy.deepcopy(self.extra_options.get("_quant_config", None))
        if self.quant_config is None:
            self.quant_config = QuantConfig.from_extra_options(
                extra_options=self.extra_options,
                precision=self.onnx_dtype,
                execution_provider=self.ep,
            )
        elif not isinstance(self.quant_config, QuantConfig):
            raise TypeError("_quant_config must be a QuantConfig instance")
        self.make_weight_packing_init()

    def make_weight_packing_init(self):
        """Honor explicit target layouts without depending on the export host's GPU."""
        if self.ep != "cuda" or torch.version.hip is not None:
            self.quant_config.moe.weights_prepacked = 0
            self.quant_config.runtime.matmulnbits_weights_prepacked = 0

    def make_moe_attrs_init(self, config):
        num_experts = (
            config.num_local_experts
            if hasattr(config, "num_local_experts")
            else config.num_experts
            if hasattr(config, "num_experts")
            else 0
        )
        top_k_experts = config.num_experts_per_tok if hasattr(config, "num_experts_per_tok") else 0
        swiglu_limit = config.swiglu_limit if hasattr(config, "swiglu_limit") else None
        self.moe_attrs = {
            "op_type": "MoE",                                # MoE op to use
            "num_experts": num_experts,                      # Number of experts in MoE layer
            "top_k": top_k_experts,                          # Number of experts to select in MoE layer
            "activation_alpha": 1.0,                         # Alpha parameter used in activation function
            "activation_beta": 0.0,                          # Beta parameter used in activation function
            "activation_type": self.activation,              # Activation function for MoE layer
            "expert_weight_bits": -1,                        # Number of bits used in quantized MoE weights (only INT4 or INT8 are supported).
            "normalize_routing_weights": False,              # Normalize routing weights in MoE layer
            "swiglu_fusion": 0,                              # Fusion level for SwiGLU activation function
            "swiglu_limit": swiglu_limit,                    # Value used to clamp results into a certain range in SwiGLU activation function
            "use_sparse_mixer": False,                       # Use SparseMixer in MoE layer (used in Phi-3.5 MoE)
            "router_sentinel": None,                         # Router score given to unselected experts when the model selects them in-graph (e.g. LFM2-MoE)
            "num_dense_layers": 0,                           # Leading decoder layers that keep a dense MLP instead of a MoE layer (e.g. LFM2-MoE)
            "use_expert_bias": False,                        # Select experts on scores + a load-balancing bias but mix with the unbiased scores (e.g. LFM2-MoE)
            "routed_scaling_factor": 1.0,                    # Multiplier applied to the routed experts' output (e.g. LFM2-MoE)
            "weights_prepacked": 0,                          # CUDA QMoE layout: -1=auto/omit, 0=raw, 1=CUTLASS-prepacked
            "quant_type": "int",                             # QMoE quantization type: "int" (INT4/INT8), "fp4" (MXFP4), or "nvfp4" (NVFP4).
            "global_scale_names": {},                        # Per-layer QMoE global-scale initializer names, when required.
            "zero_point_names": {},                          # Per-layer QMoE zero-point initializer names, when required.
        }

    def make_moe_init(self):
        # MoE quantization scheme comes from `quant_config.moe.type` ("int4"/"int8"/"mxfp4"/"nvfp4"), which maps to
        # (expert_weight_bits, QMoE quant_type):
        #   "int4"  -> (4, "int")    INT4 QMoE (default)
        #   "int8"  -> (8, "int")    INT8 QMoE
        #   "mxfp4" -> (4, "fp4")    MXFP4 QMoE (CUDA-only)
        #   "nvfp4" -> (4, "nvfp4")  NVFP4 QMoE (CUDA-only)
        # Structured quantization config: parse the flat extra_options into a single QuantConfig
        # (weights / moe / runtime), then source every quantization knob below from it so there is a
        # single source of truth. `from_extra_options` mirrors the legacy desugaring exactly, so the
        # exported models remain byte-identical to the flat-option path.
        moe_descriptor = resolve_dtype(self.quant_config.moe.type)
        self.moe_attrs["expert_weight_bits"] = moe_descriptor.bits
        fc1_descriptor = resolve_dtype(getattr(self.quant_config.moe, "fc1_type", None) or self.quant_config.moe.type)
        fc2_descriptor = resolve_dtype(getattr(self.quant_config.moe, "fc2_type", None) or self.quant_config.moe.type)
        mixed_width = fc1_descriptor.bits != moe_descriptor.bits or fc2_descriptor.bits != moe_descriptor.bits
        uses_int2 = 2 in (moe_descriptor.bits, fc1_descriptor.bits, fc2_descriptor.bits)
        if mixed_width or uses_int2:
            if self.ep != "cuda":
                raise ValueError("INT2 and mixed-width QMoE are currently supported only on the CUDA EP.")
            block_size = self.quant_config.moe.block_size
            if block_size not in (64, 128):
                raise ValueError("INT2 and mixed-width CUDA QMoE require block_size 64 or 128.")
            if self.hidden_size % block_size != 0 or self.intermediate_size % block_size != 0:
                raise ValueError(
                    "INT2 and mixed-width CUDA QMoE require hidden_size and intermediate_size "
                    f"to be divisible by block_size {block_size}; got hidden_size={self.hidden_size} "
                    f"and intermediate_size={self.intermediate_size}."
                )
        if mixed_width:
            self.moe_attrs["fc1_expert_weight_bits"] = fc1_descriptor.bits
            self.moe_attrs["fc2_expert_weight_bits"] = fc2_descriptor.bits
            self.moe_attrs["fc3_expert_weight_bits"] = fc1_descriptor.bits

        # MXFP4 and NVFP4 both resolve to the "mx" kind; the QMoE op tells them apart by dtype name
        # ("mxfp4" -> op "fp4", "nvfp4" -> op "nvfp4"). Integer dtypes use the plain "int" QMoE path.
        self.moe_attrs["op_type"] = "QMoE" if moe_descriptor.is_quantized else "MoE"
        if moe_descriptor.kind == "mx":
            self.moe_attrs["quant_type"] = "nvfp4" if moe_descriptor.name == "nvfp4" else "fp4"
        else:
            self.moe_attrs["quant_type"] = "int"

        # weights_prepacked is a CUDA-only QMoE layout contract. Non-CUDA EPs omit the attribute and use
        # their normal blockwise QMoE encoding, so CUDA-prepacked exports are not intended to be shared
        # with CPU/WebGPU/TRT-RTX. The configured mode describes the deployment target, not the build host.
        self.moe_attrs["weights_prepacked"] = self.quant_config.moe.weights_prepacked
        if moe_descriptor.name in {"nvfp4", "fp8"} and self.moe_attrs["weights_prepacked"] == -1:
            self.moe_attrs["weights_prepacked"] = 0
        if mixed_width or uses_int2:
            self.moe_attrs["weights_prepacked"] = 0

        if self.moe_attrs["swiglu_limit"] is None and self.ep == "trt-rtx":
            # TRT-RTX EP builds currently require QMoE swiglu_limit to be present on every MoE model;
            # use +inf to preserve the "no clamp" behavior when the model omits it.
            self.moe_attrs["swiglu_limit"] = float("inf")

    def make_lm_head_init(self, config):
        pass

    def make_quant_init(self, config):
        # Decouple the int4 quantization *method* (how weights are rounded) from the
        # *mixed-precision placement* (which MatMuls use a different quant type than the
        # int4 body). The base method is one of {"default", "rtn", "k_quant"}. Legacy
        # compound names (e.g. "rtn_last", "k_quant_mixed") are still accepted as aliases.
        #
        # `matmul_mixed_precision` maps a node-group selector to a quant-type name (int4/int8,
        # extensible to fp8/fp4); the bit width is resolved on demand via `resolve_dtype`, so a
        # new scheme needs no new option and no stored bit table.

        # Resolve quant config
        self.quantization_algo = self.quant_config.weights.method
        self.matmul_mixed_precision = {}
        customized_weight_config = {}
        self.exact_quant_override_names = set()
        self.exact_quant_overrides = {}
        resolved_names = set()
        nodes_to_exclude = []
        legacy_nodes_to_exclude = getattr(self.quant_config, "legacy_nodes_to_exclude", frozenset())
        self.int4_customized_weight_config = {}
        for override in self.quant_config.weights.overrides:
            if set(override.match) == {"preset"}:
                preset = override.match["preset"]
                if preset in self.matmul_mixed_precision:
                    continue
                descriptor = self.resolve_weight_override_type(override.type)
                if descriptor.bits == 8 and self.quant_attrs.get("use_qdq", False):
                    raise NotImplementedError("preset INT8 weight overrides are not supported with QDQ format")
                self.matmul_mixed_precision[preset] = override.type
                self.make_matmul_mixed_precision({preset: override.type})
                for node_name, node_config in self.int4_customized_weight_config.items():
                    if node_name not in resolved_names:
                        customized_weight_config[node_name] = node_config
                        resolved_names.add(node_name)
                continue
            if set(override.match) == {"name"}:
                node_name = override.match["name"]
                if node_name in resolved_names:
                    continue
                if not (override.exclude and node_name in legacy_nodes_to_exclude):
                    self.exact_quant_override_names.add(node_name)
                    self.exact_quant_overrides[node_name] = override
                resolved_names.add(node_name)
                if override.exclude:
                    nodes_to_exclude.append(node_name)
                    continue
                descriptor = self.resolve_weight_override_type(override.type)
                if node_name.endswith("/Gather") and descriptor.bits == 8:
                    raise NotImplementedError(
                        "INT8 embedding export is not supported; GatherBlockQuantized currently supports INT4 only"
                    )
                if descriptor.bits == 8 and self.quant_attrs.get("use_qdq", False):
                    raise NotImplementedError("exact INT8 weight overrides are not supported with QDQ format")
                customized_weight_config[node_name] = {"bits": descriptor.bits}
                continue
            raise ValueError(
                "weight overrides currently support only a preset or an exact node name"
            )

        self.quant_attrs["nodes_to_exclude"] = nodes_to_exclude
        self.int4_customized_weight_config = customized_weight_config
        lm_head_config = customized_weight_config.get("/lm_head/MatMul")
        if lm_head_config is not None:
            self.matmul_mixed_precision["last_matmul"] = f"int{lm_head_config['bits']}"

        if self.quant_type is not None:
            # Create quantized attributes from quantization config
            self.quant_attrs["config"] = config.quantization_config
            self.quant_attrs["use_g_idx"] = (
                config.quantization_config["desc_act"] if "desc_act" in config.quantization_config else False
            )

        # Positive FP4_E2M1 representable magnitudes (codes 0-7); negatives use codes 8-15.
        self.FP4_E2M1_POS_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
        self.FP4_E2M1_MAX = 6.0

    def make_tied_embeddings_init(self, config):
        # Determine if tied embeddings is even possible on the graph
        shared_embeddings = (
            self.extra_options.get("shared_embeddings", False)
            and not self.exclude_embeds
            and not self.exclude_lm_head
        )

        # Determine if embeddings and lm_head will be quantized or not.
        # Embeddings use Gather/GatherBlockQuantized, which only supports 4-bit (INT4/UINT4).
        quantized_embeds = (
            self.onnx_dtype in {ir.DataType.INT4, ir.DataType.UINT4}
            and "Gather" in self.quant_attrs["op_types_to_quantize"]
            and "/model/embed_tokens/Gather" not in self.quant_attrs["nodes_to_exclude"]
        )
        quantized_lm_head = self.is_lm_head_quantized()

        if shared_embeddings:
            self.tied_quantized_embeddings = quantized_embeds and quantized_lm_head
            self.tied_unquantized_embeddings = not quantized_embeds and not quantized_lm_head
        else:
            self.tied_quantized_embeddings = False
            self.tied_unquantized_embeddings = False

    def is_lm_head_quantized(self):
        return (
            self.onnx_dtype in {ir.DataType.INT4, ir.DataType.UINT4, ir.DataType.INT8, ir.DataType.UINT8}
            and "MatMul" in self.quant_attrs["op_types_to_quantize"]
            and "/lm_head/MatMul" not in self.quant_attrs["nodes_to_exclude"]
        )

    def make_tied_quantized_embedding_input_names(self, lm_head):
        # Quantized tied embeddings in make_embedding() consume lm_head weights using
        # algorithm-specific naming. Returns (bits, block_size, weight, scales, zero points),
        # all taken from `lm_head` so they cannot disagree.
        #
        # Reference for quantized input names that will be produced:
        # +------------+-------------+--------------------------------------+--------------------------+-------------------------------+
        # | Symmetry   | Algorithm   | Weight Input Name Format             | Scales Input Name Format | Zero-Points Input Name Format |
        # +------------+-------------+--------------------------------------+--------------------------+-------------------------------+
        # | asymmetric | default     | *.MatMul.weight_Q4 or _Q8            | *.MatMul.weight_scales   | *.MatMul.weight_zero_points   |
        # | symmetric  | default     | *.MatMul.weight_Q4 or _Q8            | *.MatMul.weight_scales   | N/A                           |
        # | asymmetric | rtn*        | *.MatMul.weight_Q4G32 or _Q8G32      | *.MatMul.weight_scale    | *.MatMul.weight_zp            |
        # | symmetric  | rtn*        | *.MatMul.weight_Q4G32 or _Q8G32      | *.MatMul.weight_scale    | N/A                           |
        # | asymmetric | k_quant*    | *.MatMul.weight_Q4G32 or _Q8G32      | *.MatMul.weight_scale    | *.MatMul.weight_zp            |
        # | symmetric  | k_quant*    | *.MatMul.weight_Q4G32 or _Q8G32      | *.MatMul.weight_scale    | *.MatMul.weight_zp            |
        # +------------+-------------+--------------------------------------+--------------------------+-------------------------------+
        # where rtn* = rtn, rtn_last
        #       k_quant* = k_quant, k_quant_last, k_quant_linear, k_quant_mixed

        # Pre-quantized lm_head (e.g. quant_auto): make_matmul_nbits registers weight under
        # the MatMulNBits naming scheme rather than the to_nbits naming scheme, and keeps the
        # group size of its checkpoint.
        if getattr(lm_head, "qweight", None) is not None:
            has_zeros = getattr(lm_head, "qzeros", None) is not None
            return (
                lm_head.bits,
                int(lm_head.group_size),
                "lm_head.MatMulNBits.qweight",
                "lm_head.MatMulNBits.scales",
                "lm_head.MatMulNBits.qzeros" if has_zeros else "",
            )

        block_size = int(self.quant_attrs["matmul_block_size"])
        base_method = self.quantization_algo
        placement = self.matmul_mixed_precision

        last_matmul_type = placement.get("last_matmul")
        default_bits = {
            ir.DataType.INT4: 4,
            ir.DataType.UINT4: 4,
            ir.DataType.INT8: 8,
            ir.DataType.UINT8: 8,
        }.get(getattr(self, "onnx_dtype", ir.DataType.INT4), 4)
        bits = resolve_dtype(last_matmul_type).bits if last_matmul_type else default_bits
        is_symmetric = self.quant_attrs["is_symmetric"]

        if base_method == "rtn":
            return (
                bits,
                block_size,
                f"lm_head.MatMul.weight_Q{bits}G{block_size}",
                "lm_head.MatMul.weight_scale",
                "lm_head.MatMul.weight_zp" if not is_symmetric else "",
            )

        if base_method == "k_quant":
            return (
                bits,
                block_size,
                f"lm_head.MatMul.weight_Q{bits}G{block_size}",
                "lm_head.MatMul.weight_scale",
                "lm_head.MatMul.weight_zp",
            )

        # Fallback to default convention for unknown values.
        assert base_method == "default", "Unknown quantization algo config name detected"
        return (
            bits,
            block_size,
            f"lm_head.MatMul.weight_Q{bits}",
            "lm_head.MatMul.weight_scales",
            "" if is_symmetric else "lm_head.MatMul.weight_zero_points",
        )

    def make_paged_config_inputs(self, inputs):
        if self.use_paged_attention:
            inputs["block_table"] = self.input_names["block_table"]
            if self.has_windowed_paged_layers():
                inputs["block_table_windowed"] = self.input_names["block_table_windowed"]
            inputs["cumulative_sequence_lengths"] = self.input_names["cumulative_sequence_lengths"]
            inputs["past_sequence_lengths"] = self.input_names["past_sequence_lengths"]
            if "attention_metadata" in self.input_names:
                inputs["attention_metadata"] = self.input_names["attention_metadata"]
            if "logits_indices" in self.input_names:
                inputs["logits_indices"] = self.input_names["logits_indices"]

    def make_paged_window_config(self, genai_config):
        if self.has_windowed_paged_layers():
            # The runtime sizes the ring from `window_size` and the prefill chunk size, and
            # builds `block_table_windowed` by repeating each request's ring across the columns.
            # Only these layers read that table and the smaller `num_blocks_windowed` cache.
            genai_config["model"]["decoder"]["sliding_window"] = {
                "window_size": self.window_size,
                "slide_key_value_cache": False,
                "slide_inputs": False,
                "layers": [layer_id for layer_id in range(self.num_layers) if self.is_windowed_paged_layer(layer_id)],
                "cache_slack": 0,  # ring capacity comes from chunk_size, not from slack
            }
            # The ring only holds `chunk_size + window_size - 1` positions, so a prefill that
            # ran in one shot would overwrite positions it still had to attend to. Chunking is
            # not optional for this model, hence a default rather than an opt-in.
            genai_config["search"]["chunk_size"] = int(
                self.extra_options.get("paged_chunk_size", self.attention_attrs["paged_block_size"])
            )
        elif self.use_paged_attention and "paged_chunk_size" in self.extra_options:
            # Nothing forces chunking without a ring, but this caps one request where
            # max_scheduled_tokens only caps the step, so concurrent prefills interleave
            # instead of running one at a time.
            genai_config["search"]["chunk_size"] = int(self.extra_options["paged_chunk_size"])

    def validate_explicit_paged_block_count(self):
        runtime_config = self.extra_options.get("_runtime_config")
        runtime_engine = runtime_config.get("engine") if isinstance(runtime_config, dict) else None
        runtime_batching = runtime_engine.get("dynamic_batching") if isinstance(runtime_engine, dict) else None
        if not isinstance(runtime_batching, dict):
            runtime_batching = {}
        if "num_blocks" in runtime_batching:
            num_blocks = runtime_batching["num_blocks"]
        elif "gpu_utilization_factor" in runtime_batching:
            num_blocks = 0
        else:
            num_blocks = self.extra_options.get("num_blocks", 0)
        try:
            valid = (
                not isinstance(num_blocks, bool)
                and int(num_blocks) > 0
                and str(int(num_blocks)) == str(num_blocks).strip()
            )
        except (TypeError, ValueError):
            valid = False
        if not valid:
            label = "AMDGPU" if self.ep == "amdgpu" else "MLX"
            raise ValueError(f"{label} paged export requires an explicit positive num_blocks.")
        return int(num_blocks)

    def make_paged_engine_config(self, genai_config):
        if self.use_paged_attention:
            explicit_num_blocks = None
            if self.ep in {"amdgpu", "mlx"}:
                explicit_num_blocks = self.validate_explicit_paged_block_count()
            dynamic_batching = {
                "block_size": self.attention_attrs["paged_block_size"],
                "max_batch_size": int(self.extra_options.get("max_batch_size", 100)),
            }
            if self.has_windowed_paged_layers():
                dynamic_batching["prefix_caching"] = False
            if explicit_num_blocks is not None:
                dynamic_batching["num_blocks"] = explicit_num_blocks
            elif "num_blocks" in self.extra_options:
                dynamic_batching["num_blocks"] = int(self.extra_options["num_blocks"])
            else:
                dynamic_batching["gpu_utilization_factor"] = float(
                    self.extra_options.get("gpu_utilization_factor", 0.6)
                )
            if "max_scheduled_tokens" in self.extra_options:
                dynamic_batching["max_scheduled_tokens"] = int(self.extra_options["max_scheduled_tokens"])
            genai_config["engine"] = {"dynamic_batching": dynamic_batching}

    def load_generation_config(self, extra_kwargs):
        return GenerationConfig.from_pretrained(
            self.model_name_or_path, token=self.hf_token, trust_remote_code=self.hf_remote, **extra_kwargs
        )

    def make_genai_config(self, config, extra_kwargs, out_dir):
        # Create config with attributes from config.json and generation_config.json (if latter file exists)
        try:
            # Override search attributes in config based on values in generation_config.json
            gen_config = self.load_generation_config(extra_kwargs)
            defaults = {
                "bos_token_id": None,
                "do_sample": False,
                "eos_token_id": None,
                "pad_token_id": None,
                "temperature": 1.0,
                "top_k": 50,
                "top_p": 1.0,
            }
            for key, default_val in defaults.items():
                val = getattr(gen_config, key)
                if val is not None and val != default_val:
                    setattr(config, key, getattr(gen_config, key))
        except Exception as e:
            # config.json alone often names only <|endoftext|> as EOS, while chat models end
            # each turn with a different token, so make the fallback visible rather than silent.
            print(f"Warning: could not read generation_config.json ({e}). Falling back to config.json.")

        bos_token_id, eos_token_id, pad_token_id = self.resolve_special_token_ids(config, extra_kwargs)

        # Create inputs dict
        inputs = {}
        if "input_ids" in self.input_names:
            inputs["input_ids"] = self.input_names["input_ids"]
        else:
            inputs["inputs_embeds"] = self.input_names["inputs_embeds"]
        if "attention_mask" in self.input_names:
            inputs["attention_mask"] = self.input_names["attention_mask"]
        if "position_ids" in self.input_names:
            inputs["position_ids"] = self.input_names["position_ids"]
        self.make_paged_config_inputs(inputs)
        if "past_key_values.key" in self.input_names:
            inputs["past_key_names"] = "past_key_values.%d.key"
        if "past_key_values.value" in self.input_names:
            inputs["past_value_names"] = "past_key_values.%d.value"
        if "past_key_values.key_scale" in self.input_names:
            inputs["past_key_scale_names"] = "past_key_values.%d.key_scale"
            inputs["past_value_scale_names"] = "past_key_values.%d.value_scale"
        if "past.conv" in self.input_names:
            inputs["past_conv_names"] = "past.%d.conv"
        if "past.recurrent" in self.input_names:
            inputs["past_recurrent_names"] = "past.%d.recurrent"
        if "state_update.capture_count" in self.input_names:
            inputs["state_update_capture_count"] = self.input_names["state_update.capture_count"]
        if "state_update.active" in self.input_names:
            inputs["state_update_active"] = self.input_names["state_update.active"]
        if "state_update.pending_count" in self.input_names:
            inputs["state_update_pending_count"] = self.input_names["state_update.pending_count"]
        if "past_state_update.conv_value" in self.input_names:
            inputs["past_state_update_conv_value_names"] = "past_state_update.%d.conv_value"
        if "past_state_update.recurrent_capsule" in self.input_names:
            inputs["past_state_update_recurrent_capsule_names"] = "past_state_update.%d.recurrent_capsule"
        if "tree_parent_ids" in self.input_names:
            inputs["tree_parent_ids"] = self.input_names["tree_parent_ids"]

        # Create outputs dict
        outputs = {}
        if "logits" in self.output_names:
            outputs["logits"] = self.output_names["logits"]
        if "present.key" in self.output_names:
            outputs["present_key_names"] = "present.%d.key"
        if "present.value" in self.output_names:
            outputs["present_value_names"] = "present.%d.value"
        if "present.key_scale" in self.output_names:
            outputs["present_key_scale_names"] = "present.%d.key_scale"
            outputs["present_value_scale_names"] = "present.%d.value_scale"
        if "present.conv" in self.output_names:
            outputs["present_conv_names"] = "present.%d.conv"
        if "present.recurrent" in self.output_names:
            outputs["present_recurrent_names"] = "present.%d.recurrent"
        if "state_update.conv_value" in self.output_names:
            outputs["state_update_conv_value_names"] = "state_update.%d.conv_value"
        if "state_update.recurrent_capsule" in self.output_names:
            outputs["state_update_recurrent_capsule_names"] = "state_update.%d.recurrent_capsule"
        if "state_update.ple_tokens" in self.output_names:
            outputs["state_update_ple_token_names"] = "state_update.%d.ple_tokens"
        if "state_update.ple_conv_value" in self.output_names:
            outputs["state_update_ple_conv_value_names"] = "state_update.%d.ple_conv_value"
        if "state_update.indexer" in self.output_names:
            outputs["state_update_indexer_names"] = "state_update.%d.indexer"

        genai_config = {
            "model": {
                "bos_token_id": bos_token_id,
                "context_length": self.context_length,
                "decoder": {
                    "session_options": {
                        "log_id": "onnxruntime-genai",
                        "provider_options": [],
                    },
                    "filename": self.filename,
                    "head_size": self.head_size,
                    "hidden_size": self.hidden_size,
                    "inputs": inputs,
                    "outputs": outputs,
                    "num_attention_heads": self.num_attn_heads,
                    "num_hidden_layers": self.num_layers,
                    "num_key_value_heads": self.num_kv_heads,
                },
                "eos_token_id": eos_token_id,
                "pad_token_id": pad_token_id,
                "type": self.model_type[: self.model_type.find("For") if "For" in self.model_type else len(self.model_type)].lower(),
                "vocab_size": self.vocab_size,
            },
            "search": {
                "diversity_penalty": config.diversity_penalty if hasattr(config, "diversity_penalty") else 0.0,
                "do_sample": config.do_sample if hasattr(config, "do_sample") else False,
                "early_stopping": True,
                "length_penalty": config.length_penalty if hasattr(config, "length_penalty") else 1.0,
                "max_length": self.context_length,
                "min_length": 0,
                "no_repeat_ngram_size": config.no_repeat_ngram_size if hasattr(config, "no_repeat_ngram_size") else 0,
                "num_beams": config.num_beams if hasattr(config, "num_beams") else 1,
                "num_return_sequences": config.num_return_sequences if hasattr(config, "num_return_sequences") else 1,
                "past_present_share_buffer": False if "config_only" in self.extra_options else self.past_present_share_buffer,
                "repetition_penalty": config.repetition_penalty if hasattr(config, "repetition_penalty") else 1.0,
                "temperature": config.temperature if hasattr(config, "temperature") else 1.0,
                "top_k": config.top_k if getattr(config, "top_k", None) is not None else 50,
                "top_p": config.top_p if getattr(config, "top_p", None) is not None else 1.0,
            },
        }

        for token_id_name in ("bot_token_id", "eot_token_id", "bor_token_id", "eor_token_id"):
            if hasattr(config, token_id_name):
                genai_config["model"][token_id_name] = int(getattr(config, token_id_name))

        if self.uses_windowed_kv_cache() and self.window_size is not None and self.window_size > 0:
            # Compute layer indices that use sliding window attention
            layer_idxs = [layer_id for layer_id in range(self.num_layers) if self.is_local(layer_id)]

            # An empty layer list means uniform window allocation to the runtime, not full attention.
            if layer_idxs:
                genai_config["model"]["decoder"]["sliding_window"] = {
                    "window_size": self.window_size,
                    "slide_key_value_cache": False,
                    "slide_inputs": False,
                    "layers": layer_idxs,
                    # Positions kept beyond the window so the runtime can size the cache reproducibly.
                    # Unused by trt-rtx, whose EP evicts internally.
                    "cache_slack": self.context_length_attrs["window_kv_cache_slack"],
                }

        self.make_paged_window_config(genai_config)

        if self.ep != "cpu":
            ep_name = {
                "trt-rtx": "NvTensorRtRtx",
                "amdgpu": "AMDGPU",
                "mlx": "MLXExecutionProvider",
            }.get(self.ep, self.ep)
            ep_options = {ep_name: self.ep_attrs[self.ep]}
            genai_config["model"]["decoder"]["session_options"]["provider_options"].append(ep_options)
        if self.ep == "mlx" and self.use_paged_attention and "logits_indices" in inputs:
            # MLX supports empty logits_indices during intermediate prefill chunks so the LM head can be skipped.
            genai_config["model"]["decoder"]["allow_zero_selected_logits"] = True

        session_options = genai_config["model"]["decoder"]["session_options"]
        if self.ep == "cuda" and (
            self.matmul_attrs["weights_prepacked"] > 0 or self.extra_options.get("enable_cuda_fpa_intb_gemm", False)
        ):
            # Prepacked nodes take the fpA_intB path unconditionally. This flag also selects that
            # kernel family for raw-layout nodes and prepack-pass skips.
            session_options["ep.cuda.fpa_intb_gemm"] = "1"
        if self.extra_options.get("use_device_allocator_for_initializers", False):
            session_options["session.use_device_allocator_for_initializers"] = "1"
        if self.ep == "cuda" and self.matmul_attrs["weights_prepacked"] > 0:
            # MatMulNBitsFusion folds a following Add into optional bias input 5, but offline-
            # prepacked weights force the fpA_intB path, which does not support bias. Keep the
            # builder's separate Add nodes intact.
            session_options["optimization.disable_specified_optimizers"] = "MatMulNBitsFusion"

        self.make_paged_engine_config(genai_config)

        if "max_draft_tokens" in self.extra_options:
            # Caps how many drafted tokens the engine verifies per step. This is independent of
            # the drafter's exported geometry, which costs the same no matter how many of its
            # tokens are used, so the best value is workload-specific and must be measured.
            # check_extra_options already validated and normalized this to an int.
            genai_config["speculative"] = {"max_draft_tokens": self.extra_options["max_draft_tokens"]}

        state_groups = self.make_decoder_state_groups(inputs, outputs)
        if state_groups:
            genai_config["model"]["decoder"]["state_groups"] = state_groups
        if "state_update.capture_count" in self.input_names:
            genai_config["model"]["decoder"]["state_update_capacity"] = self.context_length_attrs[
                "state_update_capacity"
            ]

        self.update_genai_config(genai_config)
        if hasattr(self, "embedding_model"):
            genai_config["model"]["embedding"] = {
                "filename": self.embedding_model.filename,
                "session_options": {"intra_op_num_threads": 1},
                "inputs": {"input_ids": "input_ids"},
                "outputs": {"inputs_embeds": "inputs_embeds"},
            }

        print(f"Saving GenAI config in {out_dir}")
        with open(os.path.join(out_dir, "genai_config.json"), "w") as f:
            f.write(serialize_genai_config(genai_config))

    def update_genai_config(self, genai_config):
        """
        Override in subclasses to modify genai_config before it is written to disk.
        """

    def make_hidden_state_shape(self, seq_dim="sequence_length", last_dim=None):
        """Return a standard 3D shape or a 2D paged-attention shape."""
        last_dim = self.hidden_size if last_dim is None else last_dim
        if self.use_paged_attention:
            first_dim = self.hidden_rows_dim if seq_dim == "sequence_length" else seq_dim
            return [first_dim, last_dim]
        return ["batch_size", seq_dim, last_dim]

    def default_layer_type(self, config):
        """Return the attention type of every layer when the config has no `layer_types`.

        Configs such as Mistral and Phi-3 only carry `sliding_window`, which Hugging Face
        applies to every layer. `use_sliding_window=False` (Qwen) or a missing/non-positive window
        means full attention. So does a window that is at least the context length (for example
        Phi-4-mini's 262144 with a 131072 context): it never masks anything, and the windowed KV
        cache on CUDA would require a cache at least that large.
        """
        sliding_window = getattr(config, "sliding_window", None)
        if not (getattr(config, "use_sliding_window", True) and isinstance(sliding_window, int) and sliding_window > 0):
            return "full_attention"
        context_length = getattr(self, "context_length", None)
        if isinstance(context_length, int) and sliding_window >= context_length:
            return "full_attention"
        return "sliding_attention"

    def is_local(self, layer_id):
        """Return whether Hugging Face marks this layer as sliding-window attention."""
        return self.layer_types[layer_id] == "sliding_attention"

    def uses_windowed_kv_cache(self):
        """Return whether local layers use bounded contiguous KV caches on this EP."""
        return (
            self.context_length_attrs["window_kv_cache"]
            and not self.use_paged_attention
            and self.ep in {"cpu", "cuda", "trt-rtx"}
        )

    def make_decoder_state_groups(self, inputs, outputs):
        """Group paged decoder layers by the runtime state they maintain."""
        if not self.use_paged_attention:
            return []

        full_attention_layers = [
            layer_id
            for layer_id, layer_type in enumerate(self.layer_types)
            if layer_type in {"full_attention", "sliding_attention"}
        ]
        conv_layers = [
            layer_id
            for layer_id, layer_type in enumerate(self.layer_types)
            if layer_type in {"conv", "linear_attention"}
        ]
        recurrent_layers = [
            layer_id for layer_id, layer_type in enumerate(self.layer_types) if layer_type == "linear_attention"
        ]

        state_groups = []
        if full_attention_layers:
            state_groups.append(self.make_paged_key_value_state_group(full_attention_layers))
        if conv_layers:
            state_groups.append(
                {
                    "kind": "fixed_conv",
                    "layer_ids": conv_layers,
                }
            )
        if recurrent_layers:
            state_groups.append(
                {
                    "kind": "fixed_recurrent",
                    "layer_ids": recurrent_layers,
                }
            )
        return state_groups

    def make_paged_key_value_state_group(self, layer_ids):
        return {
            "kind": "paged_kv",
            "layer_ids": layer_ids,
        }

    def make_key_value_cache_names(self, layer_id):
        """
        Make input and output names for key/value cache based on layer id
        """
        past_k = self.input_names["past_key_values.key"][layer_id]
        past_v = self.input_names["past_key_values.value"][layer_id]
        present_k = self.output_names["present.key"][layer_id]
        present_v = self.output_names["present.value"][layer_id]
        return past_k, past_v, present_k, present_v

    def is_windowed_paged_layer(self, layer_id):
        """True when this layer's paged KV cache is a ring sized to the window rather than to the
        full context. Such layers read a different block table and a differently sized cache."""
        return self.has_windowed_paged_layers() and self.is_local(layer_id)

    def has_windowed_paged_layers(self):
        """True when at least one layer is actually served from the ring.

        A model can carry `sliding_window` in its config without the builder knowing which layers
        it applies to, in which case no layer reads the ring and nothing extra must be emitted.
        The runtime also needs at least one full-context layer to size the shared paged cache, so
        an all-local export falls back to full paged caches.
        """
        if (
            not self.context_length_attrs["window_kv_cache"]
            or not self.use_paged_attention
            or self.window_size is None
            or self.window_size <= 0
        ):
            return False
        local_layers = [self.is_local(layer_id) for layer_id in range(self.num_layers)]
        return any(local_layers) and not all(local_layers)

    def make_key_value_cache_shape(self, layer_id, shape):
        """
        Modifies KV cache shape dimension names for models with alternating attention patterns.
        Sliding window layers get a distinct symbolic sequence dim so ONNX shape inference does not
        unify them with the full-attention layers, whose cache is allocated at max_length.
        """
        if self.is_windowed_paged_layer(layer_id):
            # Paged layout is [num_blocks, block_size, heads, head_size]; only the block count shrinks.
            return ["num_blocks_windowed", shape[1], shape[2], shape[3]]
        if self.uses_windowed_kv_cache() and self.is_local(layer_id):
            return [shape[0], shape[1], shape[2].replace("sequence", "sliding"), shape[3]]
        return shape

    def resolve_special_token_ids(self, config, extra_kwargs):
        """Resolve special-token IDs and include the tokenizer's end-of-turn token in EOS.

        A chat model ends every assistant turn with the tokenizer's ``eos_token`` (for
        Qwen that is ``<|im_end|>``), but ``config.json`` frequently records only
        ``<|endoftext|>``. When the checkpoint ships no ``generation_config.json`` to
        correct that, generation never stops at the end of a turn and the model keeps
        writing the following turns itself, which is especially visible with tool calls:
        it invents the tool's result instead of yielding to the caller.
        """
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                self.model_name_or_path, token=self.hf_token, trust_remote_code=self.hf_remote, **extra_kwargs
            )
        except Exception as e:
            print(f"Warning: could not resolve tokenizer special tokens ({e}).")
            tokenizer = None

        text_config = getattr(config, "text_config", None)

        def resolve(attribute):
            for source in (config, text_config, tokenizer):
                value = getattr(source, attribute, None) if source is not None else None
                if value is not None:
                    return value
            return None

        bos_token_id = resolve("bos_token_id")
        eos_token_id = resolve("eos_token_id")
        pad_token_id = resolve("pad_token_id")

        if bos_token_id is None:
            bos_token_id = 1
        if eos_token_id is None:
            raise ValueError("Could not resolve eos_token_id from the model config, text config, or tokenizer")

        ids = list(eos_token_id) if isinstance(eos_token_id, list) else [eos_token_id]
        turn_end_token = getattr(tokenizer, "eos_token", None) if tokenizer is not None else None
        try:
            turn_end_id = tokenizer.convert_tokens_to_ids(turn_end_token) if turn_end_token is not None else None
        except Exception as e:
            print(f"Warning: could not resolve the tokenizer's end-of-turn token ({e}).")
            turn_end_id = None

        if turn_end_id is None or turn_end_id in ids:
            resolved_eos_token_id = eos_token_id
        else:
            print(
                f"Adding the tokenizer's end-of-turn token {turn_end_token} (id {turn_end_id}) "
                f"to eos_token_id from the model configuration: {eos_token_id}."
            )
            resolved_eos_token_id = [turn_end_id, *ids]

        if pad_token_id is None:
            pad_token_id = ids[0]

        return bos_token_id, resolved_eos_token_id, pad_token_id

    @classmethod
    def load_tokenizer(cls, source, extra_options, **kwargs):
        return AutoTokenizer.from_pretrained(source, trust_remote_code=extra_options.get("hf_remote", False), **kwargs)

    def save_processing(self, model_name_or_path, extra_kwargs, out_dir):
        tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path, token=self.hf_token, trust_remote_code=self.hf_remote, **extra_kwargs
        )
        # Overwrite model_max_length with the model's context_length so it is a normal integer
        # (HF often uses 1e30 for "no limit", which can serialize to a huge decimal in JSON)
        tokenizer.model_max_length = self.context_length
        print(f"Saving processing files in {out_dir} for GenAI")
        tokenizer.save_pretrained(out_dir)

    def resolve_weight_override_type(self, quant_type):
        descriptor = resolve_dtype(quant_type)
        if descriptor.name not in ("int4", "int8"):
            raise ValueError("weight overrides currently support only int4 or int8")
        return descriptor

    def make_matmul_mixed_precision(self, placement):
        """Build the per-node `customized_weight_config` from the mixed-precision map.

        `placement` maps selectors ("last_matmul", "mixed_layers", "linear_attn") to a quant
        type ("int4" or "int8"). Each selected MatMul uses that bit-width with the
        base quantizer's remaining settings.
        """
        customized_weight_config = {}

        last_matmul = placement.get("last_matmul")
        if last_matmul:
            customized_weight_config["/lm_head/MatMul"] = {"bits": resolve_dtype(last_matmul).bits}

        mixed_layers = placement.get("mixed_layers")
        if mixed_layers:
            bits = resolve_dtype(mixed_layers).bits
            # Mixed precision from llama.cpp: promote the most quantization-sensitive MatMuls.
            # Reference: https://github.com/ggml-org/llama.cpp/blob/36667c8edcded08063ed51c7d57e9e086bbfc903/src/llama-quant.cpp#L136
            layers_to_upgrade = [
                i
                for i in range(self.num_layers)
                if i < self.num_layers / 8
                or i >= 7 * self.num_layers / 8
                or (i - (round)(self.num_layers / 8)) % 3 == 2
            ]
            for i in layers_to_upgrade:
                customized_weight_config["/model/layers." + str(i) + "/attn/qkv_proj/MatMul"] = {"bits": bits}
                customized_weight_config["/model/layers." + str(i) + "/attn/v_proj/MatMul"] = {"bits": bits}
                customized_weight_config["/model/layers." + str(i) + "/mlp/down_proj/MatMul"] = {"bits": bits}
                # LFM2/LFM3 conv layers have no attention projections; promote the conv projections instead.
                customized_weight_config["/model/layers." + str(i) + "/conv/in_proj/MatMul"] = {"bits": bits}
                customized_weight_config["/model/layers." + str(i) + "/conv/out_proj/MatMul"] = {"bits": bits}

        linear_attn = placement.get("linear_attn")
        if linear_attn and hasattr(self, "layer_types"):
            bits = resolve_dtype(linear_attn).bits
            # Promote linear attention projections and their MLPs.
            # Linear attention recurrence accumulates quantization errors across
            # the full sequence (no softmax normalization). The decay/beta gates
            # (a_proj/b_proj) are excluded from quantization entirely, so they are absent here.
            for i, lt in enumerate(self.layer_types):
                if lt == "linear_attention":
                    for proj in ("qkv_proj", "z_proj", "out_proj"):
                        customized_weight_config[f"/model/layers.{i}/linear_attn/{proj}/MatMul"] = {"bits": bits}
                    for proj in ("gate_proj", "up_proj", "down_proj"):
                        customized_weight_config[f"/model/layers.{i}/mlp/{proj}/MatMul"] = {"bits": bits}

        self.int4_customized_weight_config = customized_weight_config

    def make_algo_config(self, quant_method: str, customized_weight_config=None):
        """Create the MatMulNBitsQuantizer algo config for a *base* method.

        `quant_method` is one of {"default", "rtn", "k_quant"}. Per-node bit
        placement is supplied via `customized_weight_config`. The "default" method
        returns ``None`` (MatMulNBitsQuantizer's built-in DEFAULT quantizer), which
        cannot apply per-node bits in a single pass; `to_nbits` performs an extra
        DEFAULT pass per distinct upgraded bit-width (``algo_config=None``) to honor any
        mixed-precision placement for that method.
        """
        customized_weight_config = customized_weight_config or {}

        if quant_method == "default":
            return None
        if quant_method == "rtn":
            return RTNWeightOnlyQuantConfig(customized_weight_config=customized_weight_config)
        if quant_method == "k_quant":
            return KQuantWeightOnlyQuantConfig(customized_weight_config=customized_weight_config)

        raise ValueError(
            f"Unsupported algo_config base method '{quant_method}'. "
            "Expected one of 'default', 'rtn', 'k_quant' (optionally with a mixed_precision_config), "
            "or a legacy alias ('rtn_last', 'k_quant_last', 'k_quant_mixed', 'k_quant_linear')."
        )

    def to_nbits(self) -> ir.Model:
        exact_quant_override_names = getattr(self, "exact_quant_override_names", set())
        if exact_quant_override_names:
            emitted_nodes = {node.name: node for node in self.model.graph}
            missing = exact_quant_override_names - emitted_nodes.keys()
            if missing:
                raise ValueError(
                    "exact quantization override(s) did not match an emitted node: "
                    + ", ".join(sorted(missing))
                )
            ineligible = [
                name
                for name in exact_quant_override_names
                if emitted_nodes[name].op_type not in self.quant_attrs["op_types_to_quantize"]
            ]
            if ineligible:
                raise ValueError(
                    "exact quantization override(s) matched an ineligible operator: "
                    + ", ".join(sorted(ineligible))
                )
            nonconstant = []
            for name in exact_quant_override_names:
                node = emitted_nodes[name]
                weight_index = 0 if node.op_type == "Gather" else 1
                if len(node.inputs) <= weight_index or node.inputs[weight_index].const_value is None:
                    nonconstant.append(name)
            if nonconstant:
                raise ValueError(
                    "exact quantization override(s) require a constant weight initializer: "
                    + ", ".join(sorted(nonconstant))
                )
        quant_format = QuantFormat.QDQ if self.quant_attrs["use_qdq"] else QuantFormat.QOperator
        nodes_to_exclude = list(self.quant_attrs["nodes_to_exclude"])
        customized_weight_config = getattr(self, "int4_customized_weight_config", {}) or {}
        base_method = getattr(self, "quantization_algo", "default")

        # The DEFAULT quantizer (`DefaultWeightOnlyQuantConfig`) applies a single global
        # bit-width per pass and does not accept a per-node `customized_weight_config`
        # (its constructor rejects that kwarg), unlike RTN/k_quant which honor per-node
        # bits in one pass. So mixing an int4 body with higher-precision bit placement under
        # the DEFAULT method requires multiple passes: quantize the int4 body first (excluding
        # the upgraded nodes), then upgrade the designated nodes grouped by their target
        # bit-width in one DEFAULT pass per distinct width. All passes use the MLAS
        # DefaultWeightOnlyQuantizer, so the int4 body stays byte-identical to a plain DEFAULT
        # model and the upgraded nodes get DEFAULT quantization at their chosen width.
        # (MLAS symmetric int8 stores unsigned uint8 offset-by-128 with SIGNED per-block
        # scales. The MatMulNBits CUDA kernels — default GEMV/batched/dequant-GEMM and the
        # fpA_intB int8 GEMM/GEMV — consume negative scales correctly on sm_80 and sm_90,
        # verified end-to-end, so RTN is no longer needed for the upgraded nodes.)
        if base_method == "default" and customized_weight_config:
            upgraded_nodes = list(customized_weight_config.keys())
            # Group upgraded nodes by their target bit-width so each distinct width gets one pass.
            nodes_by_bits = {}
            for node, node_config in customized_weight_config.items():
                nodes_by_bits.setdefault(node_config["bits"], []).append(node)

            quant_int4 = MatMulNBitsQuantizer(
                model=ir.to_proto(self.model),
                bits=self.quant_attrs["bits"],
                block_size=self.quant_attrs["matmul_block_size"],
                is_symmetric=self.quant_attrs["is_symmetric"],
                accuracy_level=self.quant_attrs["accuracy_level"],
                nodes_to_exclude=nodes_to_exclude + upgraded_nodes,
                quant_format=quant_format,
                op_types_to_quantize=self.quant_attrs["op_types_to_quantize"],
                algo_config=None,
            )
            quant_int4.process()
            model_proto = quant_int4.model.model

            for bits, include_nodes in nodes_by_bits.items():
                quant_upgraded = MatMulNBitsQuantizer(
                    model=model_proto,
                    bits=bits,
                    block_size=self.quant_attrs["matmul_block_size"],
                    is_symmetric=self.quant_attrs["is_symmetric"],
                    accuracy_level=self.quant_attrs["accuracy_level"],
                    nodes_to_exclude=nodes_to_exclude,
                    nodes_to_include=include_nodes,
                    quant_format=quant_format,
                    op_types_to_quantize=self.quant_attrs["op_types_to_quantize"],
                    algo_config=None,
                )
                quant_upgraded.process()
                model_proto = quant_upgraded.model.model
        else:
            algo_config = None
            if base_method != "default":
                # ORT's _generate_q4_node_config hard-codes 4 bits for RTN/k_quant MatMuls without a per-node entry.
                weight_config = {
                    node.name: {"bits": self.quant_attrs["bits"]}
                    for node in self.model.graph
                    if node.op_type == "MatMul"
                }
                algo_config = self.make_algo_config(base_method, {**weight_config, **customized_weight_config})
            quant = MatMulNBitsQuantizer(
                model=ir.to_proto(self.model),
                bits=self.quant_attrs["bits"],
                block_size=self.quant_attrs["matmul_block_size"],
                is_symmetric=self.quant_attrs["is_symmetric"],
                accuracy_level=self.quant_attrs["accuracy_level"],
                nodes_to_exclude=nodes_to_exclude,
                quant_format=quant_format,
                op_types_to_quantize=self.quant_attrs["op_types_to_quantize"],
                algo_config=algo_config,
            )
            quant.process()
            model_proto = quant.model.model

        exact_quant_overrides = getattr(self, "exact_quant_overrides", {})
        if exact_quant_overrides:
            quantized_nodes = {node.name: node for node in model_proto.graph.node}
            for name, override in exact_quant_overrides.items():
                if override.exclude:
                    if name not in quantized_nodes:
                        raise ValueError(f"exact exclusion override for '{name}' was not preserved")
                    continue
                bits = resolve_dtype(override.type).bits
                expected_name = f"{name}_matmul_Q4" if quant_format == QuantFormat.QDQ else f"{name}_Q{bits}"
                quantized_node = quantized_nodes.get(expected_name)
                if quantized_node is None:
                    raise ValueError(
                        f"exact quantization override for '{name}' did not produce the requested int{bits} node"
                    )
                if quant_format == QuantFormat.QOperator:
                    attributes = {attribute.name: attribute for attribute in quantized_node.attribute}
                    if "bits" in attributes and attributes["bits"].i != bits:
                        raise ValueError(
                            f"exact quantization override for '{name}' produced {attributes['bits'].i} bits, expected {bits}"
                        )

        # Repack 4-bit GatherBlockQuantized initializers to packed UINT8 for MLX EP before
        # building the IR model so adopted drafter graphs inherit the same UINT8 layout.
        self.repack_mlx_gather_block_quantized(model_proto)

        # Offline CUDA weight prepacking is a pure weight *layout* conversion for the
        # fpA_intB mixed-GEMM kernel and is independent of the quantization method or bit
        # width above, so it is applied here as an orthogonal post-pass over the quantized
        # MatMulNBits nodes.
        model = ir.from_proto(model_proto)
        self.prepack_matmulnbits_weights(model)
        return model

    def repack_mlx_gather_block_quantized(self, model_proto):
        """MLX-only post-pass that repacks 4-bit GatherBlockQuantized initializers into packed UINT8.

        MatMulNBitsQuantizer emits 4-bit quantized Gather weights as TensorProto.INT4 (symmetric)
        or TensorProto.UINT4 (asymmetric), whereas onnxruntime-ep-mlx's GatherBlockQuantized op
        claims packed UINT8 data (and UINT8 zero_points when present) along the trailing axis.
        XORing symmetric INT4 bytes with 0x88 shifts signed nibbles [-8, 7] to unsigned [0, 15],
        preserving exact dequantization against GatherBlockQuantized's implicit zero_point of 8
        when zero_points is omitted.
        """
        if self.ep != "mlx":
            return

        initializers = {init.name: init for init in model_proto.graph.initializer}
        consumer_ops = {}
        for node in model_proto.graph.node:
            for input_name in node.input:
                if input_name in initializers:
                    consumer_ops.setdefault(input_name, set()).add((node.domain, node.op_type))

        def read_packed_bytes(tensor):
            if tensor.data_location == onnx.TensorProto.EXTERNAL:
                return None
            if tensor.raw_data:
                return np.frombuffer(tensor.raw_data, dtype=np.uint8).copy()
            if tensor.int32_data:
                return np.asarray(tensor.int32_data, dtype=np.uint8)
            return None

        def unpack_nibbles_flat(packed, total_elems):
            low = packed & np.uint8(0x0F)
            high = (packed >> np.uint8(4)) & np.uint8(0x0F)
            nibbles = np.empty(packed.size * 2, dtype=np.uint8)
            nibbles[0::2] = low
            nibbles[1::2] = high
            return nibbles[:total_elems]

        def pack_uint8_last_axis(nibbles, dims):
            last_dim = int(dims[-1])
            outer = int(math.prod(dims[:-1])) if len(dims) > 1 else 1
            rows = nibbles.reshape(outer, last_dim)
            if last_dim % 2 != 0:
                rows = np.pad(rows, ((0, 0), (0, 1)), mode="constant", constant_values=0)
            packed = rows[:, 0::2] | (rows[:, 1::2] << np.uint8(4))
            new_dims = [*dims[:-1], (last_dim + 1) // 2]
            return packed.astype(np.uint8).tobytes(), new_dims

        repacked = set()
        for node in model_proto.graph.node:
            if node.domain != "com.microsoft" or node.op_type != "GatherBlockQuantized":
                continue
            attrs = {attr.name: attr for attr in node.attribute}
            bits = attrs["bits"].i if "bits" in attrs else 4
            if bits != 4 or not node.input:
                continue

            data_name = node.input[0]
            data_init = initializers.get(data_name)
            if data_init is None or data_name in repacked:
                continue
            if consumer_ops.get(data_name) != {("com.microsoft", "GatherBlockQuantized")}:
                continue
            dims = list(data_init.dims)
            if not dims or dims[-1] % 2 != 0:
                continue
            quantize_axis = attrs["quantize_axis"].i if "quantize_axis" in attrs else len(dims) - 1
            if quantize_axis < 0:
                quantize_axis += len(dims)
            if quantize_axis != len(dims) - 1:
                continue

            has_zero_points = len(node.input) >= 4 and bool(node.input[3])
            expected_bytes = math.prod(dims[:-1]) * (dims[-1] // 2)
            if data_init.data_type == onnx.TensorProto.INT4:
                if has_zero_points:
                    continue
                raw = read_packed_bytes(data_init)
                if raw is None or raw.size != expected_bytes:
                    continue
                repacked_bytes = np.bitwise_xor(raw, np.uint8(0x88)).tobytes()
                new_dims = [*dims[:-1], dims[-1] // 2]
                data_init.data_type = onnx.TensorProto.UINT8
                del data_init.dims[:]
                data_init.dims.extend(new_dims)
                del data_init.int32_data[:]
                data_init.raw_data = repacked_bytes
                repacked.add(data_name)
            elif data_init.data_type == onnx.TensorProto.UINT4:
                raw = read_packed_bytes(data_init)
                if raw is None or raw.size != expected_bytes:
                    continue
                zp_update = None
                if has_zero_points:
                    zp_name = node.input[3]
                    zp_init = initializers.get(zp_name)
                    if zp_init is None:
                        continue
                    if zp_init.data_type == onnx.TensorProto.UINT4:
                        if zp_name not in repacked:
                            if consumer_ops.get(zp_name) != {("com.microsoft", "GatherBlockQuantized")}:
                                continue
                            zp_dims = list(zp_init.dims)
                            if not zp_dims:
                                continue
                            zp_raw = read_packed_bytes(zp_init)
                            total_zp = math.prod(zp_dims)
                            if zp_raw is None or zp_raw.size != (total_zp + 1) // 2:
                                continue
                            if zp_dims[-1] % 2 == 0:
                                zp_bytes = zp_raw.tobytes()
                                new_zp_dims = [*zp_dims[:-1], zp_dims[-1] // 2]
                            else:
                                zp_nibbles = unpack_nibbles_flat(zp_raw, total_zp)
                                zp_bytes, new_zp_dims = pack_uint8_last_axis(zp_nibbles, zp_dims)
                            zp_update = (zp_name, zp_init, new_zp_dims, zp_bytes)
                    elif zp_init.data_type != onnx.TensorProto.UINT8:
                        continue
                if zp_update is not None:
                    zp_name, zp_init, new_zp_dims, zp_bytes = zp_update
                    zp_init.data_type = onnx.TensorProto.UINT8
                    del zp_init.dims[:]
                    zp_init.dims.extend(new_zp_dims)
                    del zp_init.int32_data[:]
                    zp_init.raw_data = zp_bytes
                    repacked.add(zp_name)
                new_dims = [*dims[:-1], dims[-1] // 2]
                data_init.data_type = onnx.TensorProto.UINT8
                del data_init.dims[:]
                data_init.dims.extend(new_dims)
                del data_init.int32_data[:]
                data_init.raw_data = raw.tobytes()
                repacked.add(data_name)

    def prepack_matmulnbits_weights(self, model):
        """CUDA-only post-pass that converts eligible MatMulNBits weights to the fpA_intB layout.

        Prepacking only rearranges the already-quantized weight bytes into the layout the
        CUDA mixed-GEMM kernel consumes directly; it does not change the numeric values and
        is independent of the quantization method (default/rtn/k_quant) and bit width
        (int4/int8) used to produce them. This lets any `algo_config` (e.g. `k_quant`)
        be combined with the explicitly selected deployment layout.

        Eligibility mirrors the runtime fpA_intB kernel: bits in {4, 8}, block_size supported
        by the target layout (SM80 -> {32, 64, 128}, SM90 -> {64, 128}), K % block_size == 0,
        and N aligned to the kernel tile (N % 32 for int8, N % 64 for int4). Only symmetric
        weights are prepacked; nodes already carrying `weight_prepacked` are left untouched.
        Eligible prepacked nodes select fpA-intB automatically. The emitted session option
        enables the same kernel family for nodes that remain in raw blockwise layout.
        """
        prepack_mode = self.matmul_attrs["weights_prepacked"]
        if self.ep != "cuda" or prepack_mode <= 0 or not self.quant_attrs["is_symmetric"]:
            return

        force_arch = 90 if prepack_mode == 2 else 80
        allowed_block_sizes = (32, 64, 128) if prepack_mode == 1 else (64, 128)
        graph = model.graph
        initializers = graph.initializers

        candidates = 0
        prepacked = 0
        redundant_zero_points = set()

        for node in graph:
            if node.op_type != "MatMulNBits" or node.domain != "com.microsoft":
                continue
            attrs = node.attributes
            if "weight_prepacked" in attrs:
                continue
            if not all(key in attrs for key in ("bits", "block_size", "K", "N")):
                continue

            candidates += 1
            bits = attrs["bits"].as_int()
            block_size = attrs["block_size"].as_int()
            k = attrs["K"].as_int()
            n = attrs["N"].as_int()
            fpa_intb_eligible = (
                bits in (4, 8)
                and block_size in allowed_block_sizes
                and k % block_size == 0
                and n % (32 if bits == 8 else 64) == 0
            )
            if not fpa_intb_eligible or self.io_dtype not in (ir.DataType.FLOAT16, ir.DataType.BFLOAT16):
                continue
            if len(node.inputs) > 4 and node.inputs[4] is not None:
                continue

            init = node.inputs[1]
            if init is None or init.name not in initializers or init.const_value is None:
                continue
            # Shared embedding lookups must continue to read the original blockwise bytes.
            if any(use.node is not node for use in init.uses()) or init.is_graph_output():
                continue
            if len(node.inputs) > 3 and node.inputs[3] is not None:
                zero_points = node.inputs[3]
                if zero_points.const_value is None or not np.all(
                    zero_points.const_value.numpy() == (0x88 if bits == 4 else 0x80)
                ):
                    continue

            packed = CudaQuantizer.prepack_matmulnbits_weight(init.const_value.numpy(), n, k, bits, force_arch)
            init.const_value = ir.Tensor(
                np.ascontiguousarray(packed),
                name=init.name,
                doc_string=init.const_value.doc_string,
                metadata_props=init.const_value.metadata_props,
            )
            node.attributes["weight_prepacked"] = ir.AttrInt64("weight_prepacked", prepack_mode)
            if len(node.inputs) > 3 and node.inputs[3] is not None:
                redundant_zero_points.add(node.inputs[3].name)
                node.replace_input_with(3, None)
            prepacked += 1

        if redundant_zero_points:
            for name in redundant_zero_points:
                initializer = initializers[name]
                if not initializer.uses() and not initializer.is_graph_output() and not initializer.is_graph_input():
                    del initializers[name]

        if candidates:
            print(f"Prepacked {prepacked}/{candidates} MatMulNBits weights into the SM{force_arch} fpA_intB layout.")

    @classmethod
    def get_genai_version(cls) -> str | None:
        """Return the GenAI package version when source metadata is available."""
        # Attempt to read the version information from the VERSION_INFO file in the repository root.
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))
        version_info_path = os.path.join(repo_root, "VERSION_INFO")
        if os.path.exists(version_info_path):
            try:
                with open(version_info_path, encoding="utf-8") as version_info:
                    return version_info.read().strip()
            except OSError:
                pass

        try:
            # If VERSION_INFO file is missing, we are installing from whl package. Use the version from the package metadata.
            from onnxruntime_genai import __version__

            return __version__ or None
        except ImportError:
            return None

    @classmethod
    def get_genai_commit(cls) -> str | None:
        """Return the current GenAI source revision when Git metadata is available."""
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))
        try:
            # Attempt to get the current Git commit hash from the repository root.
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=repo_root,
                check=True,
                capture_output=True,
                text=True,
            )
            return result.stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            try:
                # If Git metadata is unavailable, we are installing from whl package. Use the commit information from the package metadata.
                from onnxruntime_genai import __commit__

                return __commit__ or None
            except ImportError:
                return None

    @classmethod
    def stamp_build_metadata(cls, model: ir.Model) -> None:
        """Add GenAI version and an optional abbreviated source revision to an exported ONNX graph."""
        if version := cls.get_genai_version():
            commit_suffix = f"+{commit[:7]}" if (commit := cls.get_genai_commit()) else ""
            model.producer_version = f"{version}{commit_suffix}"

    def make_packed_sparse_attention_indexer_merge(self, name, inputs, max_output_entries):
        outputs = [f"{name}/output_{i}" for i in range(3)]
        self.make_node(
            "PackedSparseAttentionIndexerMerge",
            inputs=inputs,
            outputs=outputs,
            name=name,
            domain="com.microsoft",
            policy_mode="append_range",
            max_output_entries=max_output_entries,
        )
        for output, shape in zip(
            outputs,
            (["indexshare_merge_queries", max_output_entries], ["indexshare_merge_queries"], ["indexshare_merge_queries"]),
            strict=True,
        ):
            self.make_value(output, ir.DataType.INT32, shape)

    @staticmethod
    def default_graph_attrs():
        """Return the ONNX graph metadata used by the builders' default graphs."""
        return {
            "ai.onnx": 22,
            "com.microsoft": 1,
            "ir_version": 10,
            "producer_name": "onnxruntime-genai",
        }

    def make_graph(self, graph_name, opset=20, ir_version=10, producer_name="onnxruntime-genai"):
        self.graph = ir.Graph(inputs=(), outputs=(), nodes=(), name=graph_name, opset_imports={"": opset})
        self.model = ir.Model(self.graph, ir_version=ir_version, producer_name=producer_name)
        self.values = {}
        self.node_names = set()

    @classmethod
    def save_onnx_model(cls, model, path, callback=None, *, inline_small_initializers=False):
        """Save private weight data, optionally keeping tiny imported shape initializers inline."""
        path = os.fspath(path)
        data_name = os.path.basename(path) + ".data"
        staged_data_name = data_name + ".saving"
        staged_data_path = os.path.join(os.path.dirname(path), staged_data_name)
        staged_model_path = path + ".saving"
        graphs = list(model.graphs())
        for function in model.functions.values():
            graphs.extend([function.graph, *function.graph.subgraphs()])
        initializers = [
            value for graph in graphs for value in graph.initializers.values()
            if value.const_value is not None and (not inline_small_initializers or value.const_value.nbytes > 256)
        ]
        inline_initializers = [
            (value, value.const_value) for graph in graphs for value in graph.initializers.values()
            if inline_small_initializers and isinstance(value.const_value, ir.ExternalTensor) and value.const_value.nbytes <= 256
        ]
        attributes = [
            (node, attribute)
            for graph in graphs
            for node in graph
            for attribute in node.attributes.values()
            if not attribute.is_ref()
            and attribute.type in {ir.AttributeType.TENSOR, ir.AttributeType.TENSORS}
            # Keep small shape/axis constants readable by ORT shape inference.
            and not (
                node.op_type == "Constant" and node.domain in ("", "onnx.ai")
                and attribute.type == ir.AttributeType.TENSOR and attribute.as_tensor().nbytes <= 256
            )
        ]
        constant_attributes = [
            (node, attribute)
            for graph in graphs
            for node in graph
            if node.op_type == "Constant" and node.domain in ("", "onnx.ai")
            for attribute in node.attributes.values()
            if not attribute.is_ref() and attribute.type == ir.AttributeType.TENSOR
            and attribute.as_tensor().nbytes <= 256
            and isinstance(attribute.as_tensor(), ir.ExternalTensor)
        ]
        original_tensors = [value.const_value for value in initializers]
        tensors = list(original_tensors)
        for _, attribute in attributes:
            tensors.extend(
                [attribute.as_tensor()] if attribute.type == ir.AttributeType.TENSOR else attribute.as_tensors()
            )
        backups = []
        installed = []
        try:
            for value, tensor in inline_initializers:
                value.const_value = ir.Tensor(
                    tensor.numpy(), dtype=tensor.dtype, name=tensor.name,
                    doc_string=tensor.doc_string, metadata_props=tensor.metadata_props,
                )
            for node, attribute in constant_attributes:
                tensor = attribute.as_tensor()
                node.attributes[attribute.name] = ir.AttrTensor(
                    attribute.name,
                    ir.Tensor(
                        tensor.numpy(), dtype=tensor.dtype, name=tensor.name,
                        doc_string=tensor.doc_string, metadata_props=tensor.metadata_props,
                    ),
                    attribute.doc_string,
                )
            # A different staging path avoids materializing existing destination tensors in memory.
            external_tensors = ir.external_data.convert_tensors_to_external(
                tensors, os.path.dirname(path), staged_data_name, callback=callback
            )
            external_tensors = iter(
                ir.ExternalTensor(
                    data_name, tensor.offset, tensor.length, tensor.dtype, shape=tensor.shape,
                    name=original.name, doc_string=original.doc_string, metadata_props=original.metadata_props,
                    base_dir=os.path.dirname(path),
                )
                for tensor, original in zip(external_tensors, tensors, strict=True)
            )
            for value in initializers:
                value.const_value = next(external_tensors)
            for node, attribute in attributes:
                if attribute.type == ir.AttributeType.TENSOR:
                    replacement = ir.AttrTensor(attribute.name, next(external_tensors), attribute.doc_string)
                else:
                    replacement = ir.AttrTensors(
                        attribute.name, [next(external_tensors) for _ in attribute.as_tensors()], attribute.doc_string
                    )
                node.attributes[attribute.name] = replacement
            ir.save(model, staged_model_path, format="protobuf")
            try:
                for destination in (path + ".data", path):
                    if os.path.exists(destination):
                        os.replace(destination, destination + ".bak")
                        backups.append(destination)
                for staged, destination in ((staged_data_path, path + ".data"), (staged_model_path, path)):
                    os.replace(staged, destination)
                    installed.append(destination)
            except Exception:
                for destination in installed:
                    os.remove(destination)
                for destination in reversed(backups):
                    os.replace(destination + ".bak", destination)
                raise
            for destination in backups:
                os.remove(destination + ".bak")
        finally:
            for value, tensor in inline_initializers:
                value.const_value = tensor
            for value, tensor in zip(initializers, original_tensors, strict=True):
                value.const_value = tensor
            for node, attribute in [*attributes, *constant_attributes]:
                node.attributes[attribute.name] = attribute
            for staged_path in (staged_data_path, staged_model_path):
                if os.path.exists(staged_path):
                    os.remove(staged_path)

    def save_model(self, out_dir, *, nbits_model=None):
        print(f"Saving ONNX model in {out_dir}")

        # Skip quantizing `MatMul` in `DequantizeLinear --> Transpose --> MatMul` path
        already_quantized_in_qdq_format = self.quant_type is not None and self.quant_attrs["use_qdq"]
        if nbits_model is not None:
            model = nbits_model
        elif self.onnx_dtype in {ir.DataType.INT4, ir.DataType.UINT4, ir.DataType.INT8, ir.DataType.UINT8} and not already_quantized_in_qdq_format:
            model = self.to_nbits()
        else:
            model = self.model

        if hasattr(self, "quant_config"):
            model.metadata_props["onnxruntime_genai.qmoe_weights_prepacked"] = str(self.moe_attrs["weights_prepacked"])
            model.metadata_props["onnxruntime_genai.matmulnbits_weights_prepacked"] = str(self.matmul_attrs["weights_prepacked"])

        # Make sure all nodes are topologically sorted
        model.graph.sort()

        # Each graph owns one complete external-data file.
        out_path = os.path.join(out_dir, self.filename)

        with tqdm() as pbar:
            total_set = False

            def callback(tensor: ir.TensorProtocol, metadata: dict):
                nonlocal total_set
                if not total_set:
                    pbar.total = metadata.total
                    total_set = True

                pbar.update()
                pbar.set_description(f"Saving {tensor.name} ({tensor.dtype.short_name()}, {tensor.shape})")

            Model.stamp_build_metadata(model)
            self.save_onnx_model(model, out_path, callback=callback)

        # Delete temporary cache dir if empty. The MTP head shares the main model's
        # cache dir and saves afterwards, so it may already be gone.
        if os.path.isdir(self.cache_dir) and not os.listdir(self.cache_dir):
            os.rmdir(self.cache_dir)
        if hasattr(self, "embedding_model"):
            self.embedding_model.save_model(out_dir)

    def to_str_dtype(self, dtype: ir.DataType) -> str:
        return dtype.name

    def make_initializer(
        self,
        tensor: torch.Tensor | np.ndarray | ir.TensorProtocol,
        /,
        name: str,
        *,
        to: ir.DataType | None = None,
        raw: bool = False,
    ):
        """Register an initializer.

        Modes:
            1) Default mode: infer the dtype from a tensor, Parameter, or ir.TensorProtocol.
            2) Cast mode: numerically cast values to ``to`` through the corresponding torch dtype.
            3) Encoded-bytes mode: with ``raw=True``, treat uint8 input as an already-encoded
                    payload and stamp its ONNX dtype to ``to`` without numeric conversion.

        Notes:
            - ``to`` performs numeric conversion unless ``raw=True``; it does not otherwise
                reinterpret the input bytes.
            - Encoded-bytes mode is for formats such as FLOAT8E8M0 and FLOAT8E4M3FN whose
                payload is supplied as raw uint8 bytes, and requires ``to`` to be specified.
        """
        if raw:
            if to is None:
                raise ValueError("A target dtype is required for a raw initializer.")
            arr = tensor.detach().cpu().numpy() if isinstance(tensor, torch.Tensor) else np.asarray(tensor)
            if arr.dtype != np.uint8:
                raise TypeError(f"Raw initializer data must be uint8 encoded bytes, got {arr.dtype}.")
            ir_tensor = ir.Tensor(np.ascontiguousarray(arr), dtype=to, name=name)

        elif to is not None:
            # Cast tensor from current dtype into target dtype
            torch_dtype = to_torch_dtype(to)

            def tensor_func():
                t = tensor if isinstance(tensor, torch.Tensor) else torch.as_tensor(tensor)
                return TorchTensor(t.to(torch_dtype), name=name)

            shape = tensor.shape if hasattr(tensor, "shape") else torch.as_tensor(tensor).shape
            ir_tensor = ir.LazyTensor(tensor_func, dtype=to, shape=ir.Shape(shape), name=name)

        elif isinstance(tensor, torch.nn.parameter.Parameter):
            ir_tensor = TorchTensor(tensor, name=name)

        else:
            ir_tensor = ir.tensor(tensor, name=name)

        value = self.make_value(name, ir_tensor.dtype, ir_tensor.shape)
        value.const_value = ir_tensor
        self.model.graph.register_initializer(value)

    def make_node(
        self,
        op_type,
        inputs: Sequence[str],
        outputs: Sequence[str],
        *,
        name: str,
        domain="",
        metadata_props: dict[str, str] | None = None,
        **kwargs,
    ):
        assert name, "Node name must be provided"
        if name in self.node_names:
            # Note:
            #
            # This approach allows functions that make similar subgraphs with the same naming schema
            # to share existing nodes without needing to know whether the nodes already exist or not
            # (e.g. attention mask subgraphs).
            #
            # This means that the nodes can be created in those functions regardless of their actual
            # status in the graph. This checks can then decide whether the proposed node actually
            # needs to be added into the graph or not.
            return

        # Save any constants as nodes
        for input_name in inputs:
            if not input_name.startswith("/model/constants"):
                continue
            value = self.values.get(input_name)
            if value is None or (
                value.producer() is None and value.const_value is None and not value.is_graph_input()
            ):
                self.make_constant(input_name)

        # Resolve values from names
        input_values = [self.make_value(name) for name in inputs]
        output_values = [self.make_value(name) for name in outputs]
        node = ir.node(
            op_type,
            inputs=input_values,
            attributes={key: int(value) if isinstance(value, bool) else value for key, value in kwargs.items()},
            domain=domain,
            outputs=output_values,
            name=name,
            metadata_props=metadata_props,
        )
        self.model.graph.append(node)
        self.node_names.add(name)

    def rename_value(self, name, output_name):
        value = self.values[name]
        if name == output_name:
            return output_name
        if value.is_graph_input() or value.is_initializer():
            raise ValueError(f"Cannot rename graph input or initializer '{name}' to '{output_name}'.")
        previous = self.values.get(output_name)
        if previous is not None and previous is not value:
            if previous.producer() is not None or previous.const_value is not None or previous.is_graph_input():
                raise ValueError(f"Graph value '{output_name}' is already defined.")
            if value.type is None:
                value.type = previous.type
            if value.shape is None:
                value.shape = previous.shape
            value.metadata_props.update(previous.metadata_props)
            graph = self.model.graph
            graph.outputs[:] = [value if output is previous else output for output in graph.outputs]
            ir.convenience.replace_all_uses_with(previous, value)
        value.name = output_name
        self.values[output_name] = value
        del self.values[name]
        return output_name

    def make_value(
        self,
        name,
        dtype: ir.DataType | int | None = None,
        shape: Sequence[int | str] | ir.Shape | None = None,
        *,
        value_type: ir.TypeProtocol | None = None,
    ) -> ir.Value:
        """Obtain or create an IR value by value name.

        If the value does not exist a new one is created.
        A complete value_type is copied before applying optional dtype or shape overrides.

        Args:
            name: The name of the value.
            output: Whether the value is an output value.
        """
        if name == "":
            # None value
            return ir.Value(name="")
        value = self.values.setdefault(name, ir.Value(name=name))
        if value_type is not None:
            value.type = copy.deepcopy(value_type)
        if dtype is not None:
            value.dtype = ir.DataType(dtype)
        if shape is not None:
            value.shape = ir.Shape(shape)
        return value

    def make_inputs_and_outputs(self):
        # Add model-specific inputs to list of model inputs
        inputs = self.model.graph.inputs
        for key in self.input_names:
            name = self.input_names[key]
            dtype = self.input_types[key]
            shape = self.input_shapes[key]

            if type(name) == dict:
                # Cache inputs
                for i, cache_name in name.items():
                    if key in {"past_key_values.key_scale", "past_key_values.value_scale"}:
                        cache_shape = ["num_blocks_windowed", *shape[1:]] if self.is_windowed_paged_layer(i) else shape
                    elif key in {"past_key_values.key", "past_key_values.value"}:
                        cache_shape = self.make_key_value_cache_shape(i, shape)
                    else:
                        cache_shape = shape
                    inputs.append(self.make_value(cache_name, dtype=dtype, shape=cache_shape))
            else:
                inputs.append(self.make_value(name, dtype=dtype, shape=shape))

        # Add model-specific outputs to list of model outputs
        outputs = self.model.graph.outputs
        for key in self.output_names:
            name = self.output_names[key]
            dtype = self.output_types[key]
            shape = self.output_shapes[key]

            if type(name) == dict:
                # Cache outputs
                for i, cache_name in name.items():
                    if key in {"present.key_scale", "present.value_scale"}:
                        cache_shape = ["num_blocks_windowed", *shape[1:]] if self.is_windowed_paged_layer(i) else shape
                    elif key in {"present.key", "present.value"}:
                        cache_shape = self.make_key_value_cache_shape(i, shape)
                    else:
                        cache_shape = shape
                    outputs.append(self.make_value(cache_name, dtype=dtype, shape=cache_shape))
            else:
                outputs.append(self.make_value(name, dtype=dtype, shape=shape))

    def make_constant(self, name):
        # Make constant ops for 0, 1, 2, 3, etc.
        # Format of name is "/model/constants/{dtype}/{num}"

        path = name.split("/")
        onnx_dtype = ir.DataType[path[-2]]
        num = ast.literal_eval(path[-1])
        assert isinstance(num, (int, float, list, tuple)), f"Invalid constant value: {num}"
        tensor = ir.tensor(num, dtype=onnx_dtype, name=name)

        node_name = name.replace("constants", "constant_nodes")
        self.make_node("Constant", inputs=[], outputs=[name], name=node_name, value=tensor)
        self.make_value(name, onnx_dtype, shape=tensor.shape)

    def make_gather(self, name, inputs, dtype, shape, axis):
        output = f"{name}/output_0"
        self.make_node("Gather", inputs=inputs, outputs=[output], name=name, axis=axis)
        self.make_value(output, dtype, shape=shape)

    def make_gather_elements(self, name, inputs, dtype, shape, axis, output=None):
        # output is the name of the result. It defaults to {name}/output_0; pass a graph output name to write it directly.
        output = output or f"{name}/output_0"
        self.make_node("GatherElements", inputs=inputs, outputs=[output], name=name, axis=axis)
        self.make_value(output, dtype, shape=shape)

    def make_scatter_elements(self, name, inputs, dtype, shape, axis):
        output = f"{name}/output_0"
        self.make_node("ScatterElements", inputs=inputs, outputs=[output], name=name, axis=axis)
        self.make_value(output, dtype, shape=shape)

    def make_topk(self, name, inputs, dtype, shape, axis=-1, largest=True):
        # Emits both TopK outputs: `{name}/output_0` holds the values and `{name}/output_1` the indices.
        outputs = [f"{name}/output_0", f"{name}/output_1"]
        self.make_node("TopK", inputs=inputs, outputs=outputs, name=name, axis=axis, largest=largest)
        self.make_value(outputs[0], dtype, shape=shape)
        self.make_value(outputs[1], ir.DataType.INT64, shape=shape)

    def make_reshape(self, name, inputs, dtype, shape):
        output = f"{name}/output_0"
        self.make_node("Reshape", inputs=inputs, outputs=[output], name=name)
        self.make_value(output, dtype, shape=shape)

    def make_shape(self, name, root_input, shape, **kwargs):
        output = f"{name}/output_0"
        self.make_node("Shape", inputs=[root_input], outputs=[output], name=name, **kwargs)
        self.make_value(output, ir.DataType.INT64, shape=shape)

    def make_constant_of_shape(self, name, root_input, value, dtype, shape):
        output = f"{name}/output_0"
        self.make_node("ConstantOfShape", inputs=[root_input], outputs=[output], name=name, value=value)
        self.make_value(output, dtype, shape=shape)

    def make_unsqueeze(self, name, inputs, dtype, shape):
        output = f"{name}/output_0"
        self.make_node("Unsqueeze", inputs=inputs, outputs=[output], name=name)
        self.make_value(output, dtype, shape=shape)

    def make_squeeze(self, name, inputs, dtype, shape):
        output = f"{name}/output_0"
        self.make_node("Squeeze", inputs=inputs, outputs=[output], name=name)
        self.make_value(output, dtype, shape=shape)

    def make_concat(self, name, inputs, dtype, shape, axis=0):
        output = f"{name}/output_0"
        self.make_node("Concat", inputs=inputs, outputs=[output], name=name, axis=axis)
        self.make_value(output, dtype, shape=shape)

    def make_tile(self, name, inputs, dtype, shape):
        output = f"{name}/output_0"
        self.make_node("Tile", inputs=inputs, outputs=[output], name=name)
        self.make_value(output, dtype, shape=shape)

    def make_equal(self, name, inputs, shape):
        output = f"{name}/output_0"
        self.make_node("Equal", inputs=inputs, outputs=[output], name=name)
        self.make_value(output, ir.DataType.BOOL, shape=shape)

    def make_greater(self, name, inputs, shape):
        output = f"{name}/output_0"
        self.make_node("Greater", inputs=inputs, outputs=[output], name=name)
        self.make_value(output, ir.DataType.BOOL, shape=shape)

    def make_greater_or_equal(self, name, inputs, shape):
        output = f"{name}/output_0"
        self.make_node("GreaterOrEqual", inputs=inputs, outputs=[output], name=name)
        self.make_value(output, ir.DataType.BOOL, shape=shape)

    def make_and(self, name, inputs, shape):
        output = f"{name}/output_0"
        self.make_node("And", inputs=inputs, outputs=[output], name=name)
        self.make_value(output, ir.DataType.BOOL, shape=shape)

    def make_isinf(self, name, root_input, shape):
        output = f"{name}/output_0"
        self.make_node("IsInf", inputs=[root_input], outputs=[output], name=name)
        self.make_value(output, ir.DataType.BOOL, shape=shape)

    def make_clip(self, name, inputs, dtype, shape):
        output = f"{name}/output_0"
        self.make_node("Clip", inputs=inputs, outputs=[output], name=name)
        self.make_value(output, dtype, shape=shape)

    def make_where(self, name, inputs, dtype, shape):
        output = f"{name}/output_0"
        self.make_node("Where", inputs=inputs, outputs=[output], name=name)
        self.make_value(output, dtype, shape=shape)

    def make_expand(self, name, inputs, dtype, shape):
        output = f"{name}/output_0"
        self.make_node("Expand", inputs=inputs, outputs=[output], name=name)
        self.make_value(output, dtype, shape=shape)

    def make_reduce_sum(self, name, inputs, dtype, shape, keepdims=False):
        output = f"{name}/output_0"
        self.make_node("ReduceSum", inputs=inputs, outputs=[output], name=name, keepdims=keepdims)
        self.make_value(output, dtype, shape=shape)

    def make_reduce_max(self, name, inputs, dtype, shape, keepdims=False):
        output = f"{name}/output_0"
        self.make_node("ReduceMax", inputs=inputs, outputs=[output], name=name, keepdims=keepdims)
        self.make_value(output, dtype, shape=shape)

    def make_cumsum(self, name, inputs, dtype, shape):
        output = f"{name}/output_0"
        self.make_node("CumSum", inputs=inputs, outputs=[output], name=name)
        self.make_value(output, dtype, shape=shape)

    def make_reduce_mean(self, name, inputs, dtype, shape, keepdims=False):
        output = f"{name}/output_0"
        self.make_node("ReduceMean", inputs=inputs, outputs=[output], name=name, keepdims=keepdims)
        self.make_value(output, dtype, shape=shape)

    def make_sqrt(self, name, inputs, dtype, shape):
        output = f"{name}/output_0"
        self.make_node("Sqrt", inputs=inputs, outputs=[output], name=name)
        self.make_value(output, dtype, shape=shape)

    def make_rsqrt(self, name, inputs, dtype, shape):
        """Reciprocal square root: 1 / sqrt(x)."""
        sqrt_name = f"{name}/Sqrt"
        self.make_sqrt(sqrt_name, inputs, dtype, shape)
        output = f"{name}/output_0"
        self.make_node("Reciprocal", inputs=[f"{sqrt_name}/output_0"], outputs=[output], name=f"{name}/Reciprocal")
        self.make_value(output, dtype, shape=shape)

    def make_cast(self, name, root_input, dtype, shape):
        output = f"{name}/output_0"
        self.make_node("Cast", inputs=[root_input], outputs=[output], name=name, to=dtype)
        self.make_value(output, dtype, shape=shape)

    def make_add(self, name, inputs, dtype, shape):
        output = f"{name}/output_0"
        self.make_node("Add", inputs=inputs, outputs=[output], name=name)
        self.make_value(output, dtype, shape=shape)

    def make_sub(self, name, inputs, dtype, shape):
        output = f"{name}/output_0"
        self.make_node("Sub", inputs=inputs, outputs=[output], name=name)
        self.make_value(output, dtype, shape=shape)

    def make_min(self, name, inputs, dtype, shape):
        output = f"{name}/output_0"
        self.make_node("Min", inputs=inputs, outputs=[output], name=name)
        self.make_value(output, dtype, shape=shape)

    def make_max(self, name, inputs, dtype, shape):
        output = f"{name}/output_0"
        self.make_node("Max", inputs=inputs, outputs=[output], name=name)
        self.make_value(output, dtype, shape=shape)

    def make_less(self, name, inputs):
        output = f"{name}/output_0"
        self.make_node("Less", inputs=inputs, outputs=[output], name=name)
        self.make_value(output, ir.DataType.BOOL, shape=None)

    def make_range(self, name, inputs, dtype, shape):
        output = f"{name}/output_0"
        self.make_node("Range", inputs=inputs, outputs=[output], name=name)
        self.make_value(output, dtype, shape=shape)

    def make_slice(self, name, inputs, dtype, shape):
        output = f"{name}/output_0"
        self.make_node("Slice", inputs=inputs, outputs=[output], name=name)
        self.make_value(output, dtype, shape=shape)

    def make_split(self, name, inputs, outputs, dtypes, shapes, axis=-1, num_outputs=None):
        kwargs = {"axis": axis}
        if num_outputs is not None:
            kwargs["num_outputs"] = num_outputs
        self.make_node("Split", inputs=inputs, outputs=outputs, name=name, **kwargs)
        for out, dt, shape in zip(outputs, dtypes, shapes, strict=True):
            self.make_value(out, dt, shape=shape)

    def make_mul(self, name, inputs, dtype, shape):
        output = f"{name}/output_0"
        self.make_node("Mul", inputs=inputs, outputs=[output], name=name)
        self.make_value(output, dtype, shape=shape)

    def make_transpose(self, name, root_input, dtype, shape, perm):
        output = f"{name}/output_0"
        self.make_node("Transpose", inputs=[root_input], outputs=[output], name=name, perm=perm)
        self.make_value(output, dtype, shape=shape)

    def make_tensor_scatter(
        self,
        name,
        data,
        updates,
        indices,
        dtype,
        shape,
        *,
        output=None,
        axis=-2,
        mode="linear",
    ):
        """Update slices of a tensor with the standard ONNX TensorScatter op."""
        output = output or f"{name}/output_0"
        self.make_node(
            "TensorScatter",
            inputs=[data, updates, indices],
            outputs=[output],
            name=name,
            axis=axis,
            mode=mode,
        )
        self.make_value(output, dtype, shape=shape)
        return output

    def make_lp_normalization(self, name, root_input, dtype, shape, axis=-1, p=2):
        output = f"{name}/output_0"
        self.make_node("LpNormalization", inputs=[root_input], outputs=[output], name=name, axis=axis, p=p)
        self.make_value(output, dtype, shape=shape)

    def make_div(self, name, inputs, dtype, shape):
        output = f"{name}/output_0"
        self.make_node("Div", inputs=inputs, outputs=[output], name=name)
        self.make_value(output, dtype, shape=shape)

    def make_mod(self, name, inputs, dtype, shape):
        output = f"{name}/output_0"
        self.make_node("Mod", inputs=inputs, outputs=[output], name=name)
        self.make_value(output, dtype, shape=shape)

    def make_abs(self, name, root_input, dtype, shape):
        output = f"{name}/output_0"
        self.make_node("Abs", inputs=[root_input], outputs=[output], name=name)
        self.make_value(output, dtype, shape=shape)

    def make_tanh(self, name, root_input, dtype, shape):
        output = f"{name}/output_0"
        self.make_node("Tanh", inputs=[root_input], outputs=[output], name=name)
        self.make_value(output, dtype, shape=shape)

    def make_softmax(self, name, root_input, dtype, shape, axis=-1):
        output = f"{name}/output_0"
        self.make_node("Softmax", inputs=[root_input], outputs=[output], name=name, axis=axis)
        self.make_value(output, dtype, shape=shape)

    def make_sigmoid(self, name, root_input, dtype, shape):
        output = f"{name}/output_0"
        self.make_node("Sigmoid", inputs=[root_input], outputs=[output], name=name)
        self.make_value(output, dtype, shape=shape)

    def make_log(self, name, root_input, dtype, shape):
        output = f"{name}/output_0"
        self.make_node("Log", inputs=[root_input], outputs=[output], name=name)
        self.make_value(output, dtype, shape=shape)

    def make_exp(self, name, root_input, dtype, shape):
        output = f"{name}/output_0"
        self.make_node("Exp", inputs=[root_input], outputs=[output], name=name)
        self.make_value(output, dtype, shape=shape)

    def make_neg(self, name, root_input, dtype, shape):
        output = f"{name}/output_0"
        self.make_node("Neg", inputs=[root_input], outputs=[output], name=name)
        self.make_value(output, dtype, shape=shape)

    def make_reciprocal(self, name, root_input, dtype, shape):
        output = f"{name}/output_0"
        self.make_node("Reciprocal", inputs=[root_input], outputs=[output], name=name)
        self.make_value(output, dtype, shape=shape)

    def make_cos(self, name, root_input, dtype, shape):
        output = f"{name}/output_0"
        self.make_node("Cos", inputs=[root_input], outputs=[output], name=name)
        self.make_value(output, dtype, shape=shape)

    def make_sin(self, name, root_input, dtype, shape):
        output = f"{name}/output_0"
        self.make_node("Sin", inputs=[root_input], outputs=[output], name=name)
        self.make_value(output, dtype, shape=shape)

    def make_softplus(self, name, root_input, dtype, shape):
        output = f"{name}/output_0"
        self.make_node("Softplus", inputs=[root_input], outputs=[output], name=name)
        self.make_value(output, dtype, shape=shape)

    def make_reduce_l2(self, name, inputs, dtype, shape, keepdims=False):
        output = f"{name}/output_0"
        self.make_node("ReduceL2", inputs=inputs, outputs=[output], name=name, keepdims=keepdims)
        self.make_value(output, dtype, shape=shape)

    def make_conv(self, name, inputs, dtype, shape, **kwargs):
        output = f"{name}/output_0"
        self.make_node("Conv", inputs=inputs, outputs=[output], name=name, **kwargs)
        self.make_value(output, dtype, shape=shape)

    def make_causal_conv_with_state(self, name, **kwargs):
        inputs = [
            kwargs["root_input"],
            kwargs["weight"],
            kwargs["bias"],
            kwargs["past_conv_state"],
        ]
        output = f"{name}/output_0"

        # state_window=W widens past_conv_state / present_conv_state to [W, B, C, K-1]: the carry
        # states after the last W positions, right-aligned. Slot W-1 is the state after the final
        # position (i.e. what the unwindowed op produces) and is the only slot the op reads.
        self.make_node(
            "CausalConvWithState",
            inputs=inputs,
            outputs=[output, kwargs["present_conv_state"]],
            name=name,
            domain="com.microsoft",
            ndim=kwargs.get("ndim", 1),
            activation=kwargs.get("activation", "silu"),
            state_window=self.context_length_attrs["state_window"],
        )
        self.make_value(output, self.io_dtype, shape=["batch_size", kwargs["channels"], "sequence_length"])
        self.make_value(kwargs["present_conv_state"], self.io_dtype, shape=self.output_shapes["present.conv"])

    def make_causal_conv_state_at_last_real_token(self, name, **kwargs):
        """Write each row's conv state from the K-1 columns that end at its last real token.

        CausalConvWithState returns its last K-1 input columns as the state. In a right-padded batch
        those are pads for the shorter rows. Here row b reads columns n_b .. n_b + K-2 of
        Concat(past_conv_state, conv_input), where n_b comes from make_last_real_token_position: the row's
        last real token in this step is at index n_b - 1. Later steps then see the same state as a run of
        that row alone. A row with n_b = 0 keeps its past state. An unpadded or left-padded row has
        n_b = S, which gives the op's own state.

        The Generator API pads only on the right and only in the first prefill, which this covers. The
        Engine's static batching pads every step with a mask of ones, so its shorter rows still get pad
        columns, as before. The index nodes are named by (C, K-1), so all layers of the same size share them.

        S is read from root_input, the layer's [B, S, H] input, and not from the [B, C, S] conv input. With
        WebGPU, ORT's transpose optimizer moves the Transpose before the conv past the Mul, so a Shape of the
        conv input becomes Shape + Gather. That adds copy nodes, and the graph capture session is not created.
        """
        #   n (make_last_real_token_position)
        #         |
        #   Add([0 .. K-2])         past_conv_state   conv_input
        #         |                         \           /
        #   Unsqueeze(1)                     +- Concat -+
        #         |                               |
        #   Expand([1, C, 1]) ----------- GatherElements(axis=2)
        #                                         |
        #                                 present_conv_state
        channels = kwargs["channels"]
        state_size = kwargs["state_size"]

        indices_basename = f"/model/conv_state/indices_{channels}x{state_size}"
        add_name = f"{indices_basename}/Add"
        add_inputs = [self.make_last_real_token_position(kwargs["root_input"]), f"/model/constants/INT32/{list(range(state_size))}"]
        self.make_add(add_name, add_inputs, dtype=ir.DataType.INT32, shape=["batch_size", state_size])
        unsqueeze_name = f"{indices_basename}/Unsqueeze"
        unsqueeze_inputs = [f"{add_name}/output_0", "/model/constants/INT64/[1]"]
        self.make_unsqueeze(unsqueeze_name, unsqueeze_inputs, dtype=ir.DataType.INT32, shape=["batch_size", 1, state_size])
        expand_name = f"{indices_basename}/Expand"
        expand_inputs = [f"{unsqueeze_name}/output_0", f"/model/constants/INT64/{[1, channels, 1]}"]
        self.make_expand(expand_name, expand_inputs, dtype=ir.DataType.INT32, shape=["batch_size", channels, state_size])

        concat_name = f"{name}/Concat"
        concat_inputs = [kwargs["past_conv_state"], kwargs["conv_input"]]
        self.make_concat(concat_name, concat_inputs, dtype=self.io_dtype, shape=["batch_size", channels, None], axis=2)

        # genai keeps separate past and present conv buffers, so reading past while writing present is safe.
        gather_name = f"{name}/GatherElements"
        gather_inputs = [f"{concat_name}/output_0", f"{expand_name}/output_0"]
        self.make_gather_elements(
            gather_name,
            gather_inputs,
            dtype=self.io_dtype,
            shape=["batch_size", channels, state_size],
            axis=2,
            output=kwargs["present_conv_state"],
        )

    def make_varlen_causal_conv_with_state(self, name, **kwargs):
        """Emit packed causal convolution with optional compact state updates."""
        inputs = [
            kwargs["root_input"],
            kwargs["weight"],
            kwargs["cumulative_sequence_length"],
            kwargs["bias"],
            kwargs["past_conv_state"],
        ]
        state_update_capacity = kwargs.get("state_update_capacity", 0)
        if state_update_capacity:
            inputs.append(kwargs["state_update_capture_count"])
            if kwargs.get("state_update_active"):
                inputs.append(kwargs["state_update_active"])
        if kwargs.get("pending_state_update"):
            if not state_update_capacity:
                raise ValueError("pending_state_update requires state_update_capacity")
            # Inputs 11 and 12 follow the optional slots this emitter leaves empty.
            inputs.extend([""] * (11 - len(inputs)))
            inputs.extend([kwargs["pending_state_update"], kwargs["state_update_pending_count"]])
        self.append_tree_parent_ids_input(inputs, 13)

        output = f"{name}/output_0"
        present_conv = kwargs["present_conv_state"]
        outputs = [output, present_conv]
        if state_update_capacity:
            outputs.append(kwargs["state_update_value"])

        attributes = {
            "activation": kwargs.get("activation", "silu"),
            "dilation": kwargs.get("dilation", 1),
        }
        if state_update_capacity:
            attributes["state_update_capacity"] = state_update_capacity
        self.make_node(
            "VarlenCausalConvWithState",
            inputs=inputs,
            outputs=outputs,
            name=name,
            domain="com.microsoft",
            **attributes,
        )
        self.make_value(output, self.io_dtype, shape=kwargs["output_shape"])
        self.make_value(present_conv, self.io_dtype, shape=kwargs["present_conv_shape"])
        if state_update_capacity:
            self.make_value(kwargs["state_update_value"], self.io_dtype, shape=kwargs["state_update_value_shape"])

    def make_gated_rms_norm(self, name, root_input, scale, gate, shape, epsilon=1e-5, activation=None):
        output = f"{name}/output_0"
        attrs = {"epsilon": epsilon}
        if activation is not None:
            attrs["activation"] = activation
        self.make_node(
            "GatedRMSNorm",
            inputs=[root_input, scale, gate],
            outputs=[output],
            name=name,
            domain="com.microsoft",
            **attrs,
        )
        self.make_value(output, self.io_dtype, shape=shape)

    def make_scaled_silu(self, name, root_input, shape, branches):
        output = f"{name}/output_0"
        self.make_node(
            "ScaledSiLU",
            inputs=[root_input],
            outputs=[output],
            name=name,
            domain="com.microsoft",
            alpha=1.0 / branches,
        )
        self.make_value(output, self.io_dtype, shape)
        return output

    def make_hyper_connection_pre_mix(self, name, streams, pre_mix, token_shape, branches):
        output = f"{name}/output_0"
        self.make_node(
            "HyperConnectionPreMix",
            inputs=[streams, pre_mix],
            outputs=[output],
            name=name,
            domain="com.microsoft",
            num_branches=branches,
            reduction_scale=1.0 / branches,
        )
        self.make_value(output, self.io_dtype, [*token_shape, self.hidden_size])
        return output

    def make_hyper_connection_post_mix(
        self, name, streams, block_output, post_mix, token_shape, branches, output_name=None
    ):
        output = f"{name}/output_0" if output_name is None else output_name
        self.make_node(
            "HyperConnectionPostMix",
            inputs=[streams, block_output, post_mix],
            outputs=[output],
            name=name,
            domain="com.microsoft",
            num_branches=branches,
        )
        self.make_value(output, self.io_dtype, [*token_shape, branches * self.hidden_size])
        return output

    def make_gated_add(self, name, root_input, scaled_input, gate, shape):
        output = f"{name}/output_0"
        self.make_node(
            "GatedAdd",
            inputs=[root_input, scaled_input, gate],
            outputs=[output],
            name=name,
            domain="com.microsoft",
        )
        self.make_value(output, self.io_dtype, shape=shape)

    def exclude_node_from_quantization(self, basename):
        nodes_to_exclude = self.quant_attrs["nodes_to_exclude"]
        if basename not in nodes_to_exclude:
            nodes_to_exclude.append(basename)

    def make_matmul(self, matmul, basename, root_input, **kwargs):
        if getattr(matmul, "exclude_from_quantization", False):
            self.exclude_node_from_quantization(basename)
        if hasattr(matmul, "base_layer"):
            # For LoRA `MatMul`
            return self.make_matmul_lora(matmul, basename, root_input, **kwargs)
        elif getattr(matmul, "quant_type", "none") != "none":
            return self.make_matmul_quantized(matmul, basename, root_input, **kwargs)
        else:
            # For regular `MatMul`
            return self.make_matmul_op(matmul, basename, root_input, **kwargs)

    def make_matmul_quantized(self, matmul, basename, root_input, **kwargs):
        if matmul.quant_type == "nvfp4":
            return self.make_matmul_nvfp4(matmul, basename, root_input, **kwargs)
        elif matmul.quant_type == "fp8":
            return self.make_matmul_fp8(matmul, basename, root_input, **kwargs)
        else:
            raise NotImplementedError(f"The {matmul.quant_type} quantized MatMul format is not currently supported.")

    def make_matmul_nvfp4(self, matmul, basename, root_input, **kwargs):
        global_scale = float(matmul.weight_scale_2.float().item())
        return self.make_matmul_block_quantized_nvfp4_weight(
            basename, root_input, matmul.weight, matmul.weight_scale, global_scale, **kwargs
        )

    def make_matmul_fp8(self, matmul, basename, root_input, **kwargs):
        input_scale_tensor = getattr(matmul, "input_scale", None)
        input_scale = float(input_scale_tensor.float().item()) if input_scale_tensor is not None else None
        kwargs.setdefault("block_size", getattr(matmul, "block_size", None))
        return self.make_matmul_block_quantized_fp8_weight(
            basename, root_input, matmul.weight, matmul.weight_scale, input_scale, **kwargs
        )

    def make_matmul_op(self, matmul, basename, root_input, **kwargs):
        if self.onnx_dtype in {ir.DataType.FLOAT16, ir.DataType.BFLOAT16, ir.DataType.FLOAT}:
            return self.make_matmul_float(matmul, basename, root_input, **kwargs)
        elif self.onnx_dtype in {ir.DataType.INT4, ir.DataType.UINT4, ir.DataType.INT8, ir.DataType.UINT8}:
            if self.quant_attrs["use_qdq"]:
                return self.make_matmul_nbits_qdq(matmul, basename, root_input, **kwargs)
            else:
                return self.make_matmul_nbits(matmul, basename, root_input, **kwargs)
        else:
            raise NotImplementedError(f"The {self.onnx_dtype} precision is not currently supported.")

    @classmethod
    def prepare_matmul_block_quantized_scales(cls, weight_scale, out_features, block_count):
        scale = weight_scale.float()
        if scale.numel() == 1:
            return scale.reshape(1, 1).expand(out_features, block_count).contiguous()
        if scale.ndim >= 2 and scale.shape[0] == out_features:
            scale = scale.reshape(out_features, -1)
            if scale.shape[1] == block_count:
                return scale.contiguous()
        if scale.ndim >= 2 and scale.shape[0] == block_count:
            scale = scale.reshape(block_count, -1)
            if scale.shape[1] == out_features:
                return scale.transpose(0, 1).contiguous()
        if scale.ndim == 1 and scale.numel() == out_features * block_count:
            return scale.view(out_features, block_count).contiguous()
        return None

    def make_fp8_activation_scale_initializer(self, scale):
        cache = getattr(self, "_fp8_activation_scale_cache", None)
        if cache is None:
            cache = self._fp8_activation_scale_cache = {}
        if scale in cache:
            return cache[scale]

        name = f"model.fp8_input_scale.{len(cache)}"
        self.make_initializer(torch.tensor([scale], dtype=torch.float32), name, to=ir.DataType.FLOAT)
        cache[scale] = name
        return name

    def make_matmul_block_quantized_fp8_weight(
        self, basename, root_input, weight, weight_scale, input_scale=None, **kwargs
    ):
        if weight.dtype != torch.float8_e4m3fn:
            raise ValueError(f"FP8 weight for '{basename}' must be float8_e4m3fn, got {weight.dtype}.")
        if weight.ndim != 2:
            raise ValueError(f"FP8 weight for '{basename}' must have shape [N, K], got {tuple(weight.shape)}.")

        out_features = int(weight.shape[0])
        in_features = int(weight.shape[1])
        block_size = kwargs.pop("block_size", None)
        if block_size is None:
            block_size = in_features
        if block_size <= 0:
            raise ValueError(f"FP8 block size for '{basename}' must be positive, got {block_size}.")
        block_count = (in_features + block_size - 1) // block_size
        scale = self.prepare_matmul_block_quantized_scales(weight_scale, out_features, block_count)
        if scale is None:
            raise ValueError(
                f"FP8 weight scale for '{basename}' has shape {tuple(weight_scale.shape)}, "
                f"expected a scalar or [{out_features}, {block_count}]."
            )

        prefix = basename[1:].replace("/", ".")
        weight_name = f"{prefix}.fp8_weight"
        self.make_initializer(weight.contiguous(), weight_name)
        scale_name = f"{prefix}.fp8_weight_scale"
        self.make_initializer(scale, scale_name, to=ir.DataType.FLOAT)

        inputs = [root_input, weight_name, scale_name]
        if input_scale is not None:
            inputs.append(self.make_fp8_activation_scale_initializer(input_scale))

        output = "logits" if kwargs.get("logits", False) else f"{basename}/output_0"
        self.make_node(
            "MatMulBlockQuantizedFp8Weight",
            inputs=inputs,
            outputs=[output],
            name=basename,
            domain="com.microsoft",
            block_size=block_size,
        )
        seq_dim = kwargs.get("seq_dim", "sequence_length")
        self.make_value(
            output, self.io_dtype, shape=self.make_hidden_state_shape(seq_dim=seq_dim, last_dim=out_features)
        )
        return basename

    def make_matmul_block_quantized_nvfp4_weight(
        self, basename, root_input, weight, weight_scale, global_scale, **kwargs
    ):
        if weight.dtype != torch.uint8:
            raise ValueError(f"NVFP4 weight for '{basename}' must contain packed uint8 codes, got {weight.dtype}.")
        if weight.ndim != 2 or weight.shape[1] % 8 != 0:
            raise ValueError(
                f"NVFP4 weight for '{basename}' must have shape [N, K/2] with K divisible by 16, "
                f"got {tuple(weight.shape)}."
            )

        out_features = int(weight.shape[0])
        prefix = basename[1:].replace("/", ".")
        weight_name = f"{prefix}.nvfp4_weight"
        self.make_initializer(weight, weight_name)
        scale_name = f"{prefix}.nvfp4_weight_scale"
        self.make_initializer(weight_scale, scale_name)
        global_scale_name = f"{prefix}.nvfp4_weight_scale_2"
        self.make_initializer(torch.tensor([global_scale], dtype=torch.float32), global_scale_name)

        output = "logits" if kwargs.get("logits", False) else f"{basename}/output_0"
        self.make_node(
            "MatMulBlockQuantizedFp4Weight",
            inputs=[root_input, weight_name, scale_name, global_scale_name],
            outputs=[output],
            name=basename,
            domain="com.microsoft",
            block_size=16,
        )
        seq_dim = kwargs.get("seq_dim", "sequence_length")
        self.make_value(
            output, self.io_dtype, shape=self.make_hidden_state_shape(seq_dim=seq_dim, last_dim=out_features)
        )
        return basename

    def make_matmul_float(self, matmul, name, root_input, **kwargs):
        weight = name[1:].replace("/", ".") + ".weight"
        self.make_initializer(matmul.weight.T, weight, to=self.io_dtype)

        last_dim = matmul.weight.shape[0]
        seq_dim = kwargs.get("seq_dim", "sequence_length")
        output = "logits" if kwargs.get("logits", False) else f"{name}/output_0"
        self.make_node("MatMul", inputs=[root_input, weight], outputs=[output], name=name)
        output_shape = kwargs.get("output_shape", self.make_hidden_state_shape(seq_dim=seq_dim, last_dim=last_dim))
        self.make_value(output, self.io_dtype, shape=output_shape)

        return name

    def make_matmul_nbits(self, matmul, basename, root_input, **kwargs):
        # Emit a `MatMulNBits` (weight-only int4/int8) node.
        #
        # Raw float weights are NOT quantized here. Instead emit a float `MatMul` and defer
        # the int4/int8 quantization to the graph-level pass `to_nbits`, which honors the
        # selected `algo_config` (default/rtn/k_quant) and any per-node int8 bit
        # placement. Only pre-quantized weights (e.g. AWQ/GPTQ, already carrying `qweight`/
        # `scales`) are emitted directly below. Keeping quantization in `to_nbits` also means
        # this path never depends on the CUDA-only `CudaQuantizer`, so it is safe for every EP
        # (cpu/cuda/webgpu). Offline CUDA weight prepacking is likewise not done here: it is a
        # pure weight *layout* conversion applied as an orthogonal post-pass in `to_nbits`
        # (see `prepack_matmulnbits_weights`).
        if not hasattr(matmul, "qweight"):
            return self.make_matmul_float(matmul, basename, root_input, **kwargs)

        bits = matmul.bits
        group_size = matmul.group_size
        qweight = matmul.qweight
        scales = matmul.scales
        qzeros = matmul.qzeros if hasattr(matmul, "qzeros") else None
        in_features = matmul.in_features
        out_features = matmul.out_features

        name = f"{basename}NBits"

        # Input weights are quantized, save quantized MatMul weights for onnx model
        weight_name = name[1:].replace("/", ".") + ".qweight"
        self.make_initializer(qweight, weight_name)
        scales_name = name[1:].replace("/", ".") + ".scales"
        self.make_initializer(scales, scales_name, to=self.io_dtype)

        inputs = [root_input, weight_name, scales_name]

        if qzeros is not None:
            zeros = name[1:].replace("/", ".") + ".qzeros"
            self.make_initializer(qzeros, zeros)
            inputs.append(zeros)

        if getattr(matmul, "g_idx", None) is not None:
            g_idx = name[1:].replace("/", ".") + ".g_idx"
            self.make_initializer(matmul.g_idx, g_idx, to=ir.DataType.INT32)
            inputs.append(g_idx)

        output = "logits" if kwargs.get("logits", False) else f"{name}/output_0"
        seq_dim = kwargs.get("seq_dim", "sequence_length")
        self.make_node(
            "MatMulNBits",
            inputs=inputs,
            outputs=[output],
            name=name,
            domain="com.microsoft",
            accuracy_level=self.quant_attrs["accuracy_level"],
            bits=bits,
            block_size=group_size,
            K=in_features,
            N=out_features,
        )
        self.make_value(output, self.io_dtype, shape=self.make_hidden_state_shape(seq_dim=seq_dim, last_dim=out_features))

        return name

    def make_dequantize_linear(self, dequantize_name, quantized_op):
        # Input weights are quantized, save quantized MatMul weights for onnx model
        qweight = dequantize_name[1:].replace("/", ".") + ".qweight"
        qweight_shape = quantized_op.qweight.shape
        self.make_initializer(
            ir.PackedTensor(
                quantized_op.qweight,
                self.onnx_dtype,
                shape=[*qweight_shape[:-2], qweight_shape[-2] * qweight_shape[-1] * 2],
            ),
            qweight,
        )

        scales = dequantize_name[1:].replace("/", ".") + ".scales"
        scales_target_shape = [
            *qweight_shape[:-2],
            qweight_shape[-2] * qweight_shape[-1] * 2 // quantized_op.group_size,
        ]
        scales_pt = quantized_op.scales.to(to_torch_dtype(self.io_dtype))
        scales_pt = scales_pt.reshape(scales_target_shape)
        self.make_initializer(scales_pt, scales)

        dequantize_inputs = [qweight, scales]

        if getattr(quantized_op, "qzeros", None) is not None:
            zeros = dequantize_name[1:].replace("/", ".") + ".qzeros"
            self.make_initializer(
                ir.PackedTensor(quantized_op.qzeros, self.onnx_dtype, shape=scales_target_shape),
                zeros,
            )
            dequantize_inputs.append(zeros)

        dequantize_output = f"{dequantize_name}/output_0"
        self.make_node(
            "DequantizeLinear",
            inputs=dequantize_inputs,
            outputs=[dequantize_output],
            name=dequantize_name,
            block_size=quantized_op.group_size,
            axis=-1,
        )
        self.make_value(
            dequantize_output,
            self.io_dtype,
            shape=[*scales_pt.shape[:-1], scales_pt.shape[-1] * quantized_op.group_size],
        )

        return dequantize_output

    def make_matmul_nbits_qdq(self, matmul, matmul_name, root_input, **kwargs):
        if not hasattr(matmul, "qweight"):
            return self.make_matmul_float(matmul, matmul_name, root_input, **kwargs)

        if matmul.bits != 4:
            # Code below assume 4 bits with hard coded shapes (* 2)
            raise NotImplementedError(f"{matmul.bits} bits precision is not currently supported in QDQ format.")

        dequantize_output = self.make_dequantize_linear(f"{matmul_name}/DequantizeLinear", matmul)

        # Add a transpose instead of transposing the weights offline. The reason for this is that it is more natural and usually more performant to
        # compute quantized matmul when the weights are transposed. In most implementations, the transpose should usually be converted to a "transposeB"
        # attribute on the MatMul itself. A more natural way to represent this would have been to use Gemm since it already supports a transB attribute,
        # but unfortunately Gemm doesn't support batches.
        qweight_shape = matmul.qweight.shape
        transposed_shape = [qweight_shape[1] * qweight_shape[2] * 2, qweight_shape[0]]
        transpose_name = f"{matmul_name}/Transpose"
        self.make_transpose(transpose_name, dequantize_output, self.io_dtype, transposed_shape, [1, 0])

        seq_dim = kwargs.get("seq_dim", "sequence_length")
        matmul_output = "logits" if kwargs.get("logits", False) else f"{matmul_name}/output_0"
        self.make_node(
            "MatMul", inputs=[root_input, f"{transpose_name}/output_0"], outputs=[matmul_output], name=matmul_name
        )
        self.make_value(
            matmul_output,
            self.io_dtype,
            shape=self.make_hidden_state_shape(seq_dim=seq_dim, last_dim=matmul.out_features),
        )

        return matmul_name

    def make_matmul_lora(self, matmul, basename, root_input, **kwargs):
        # Make nodes for the MatMul-LoRA subgraph
        #
        #            root_input
        #                |
        #         +------+------+
        #         |             |
        #   MatMul_LoRA_A     MatMul
        #         |             |
        #   MatMul_LoRA_B       |
        #         |             |
        #         +------+------+
        #                |
        #           Add_LoRA_Add

        basename_parts = basename.split("/")
        seq_dim = kwargs.get("seq_dim", "sequence_length")

        # Make LoRA MatMul path
        matmul_A_basename = "/".join(basename_parts[:-1] + ["lora_A"] + basename_parts[-1:])
        matmul_A_name = self.make_matmul_op(matmul.lora_A.default, matmul_A_basename, root_input=root_input, seq_dim=seq_dim)
        lora_A = f"{matmul_A_name}/output_0"

        matmul.lora_B.default.weight.requires_grad = False  # since a leaf variable is updated in-place
        matmul.lora_B.default.weight *= matmul.scaling["default"]
        matmul_B_basename = "/".join(basename_parts[:-1] + ["lora_B"] + basename_parts[-1:])
        matmul_B_name = self.make_matmul_op(matmul.lora_B.default, matmul_B_basename, root_input=lora_A, seq_dim=seq_dim)
        lora_B = f"{matmul_B_name}/output_0"

        # Make regular MatMul path
        last_dim = matmul.base_layer.weight.shape[0]
        matmul_name = self.make_matmul_op(matmul.base_layer, basename, root_input, **kwargs)

        # Make LoRA Add node
        add_name = "/".join(basename_parts[:-1] + ["lora", "Add"])
        add_inputs = [f"{matmul_name}/output_0", lora_B]
        add_shape = self.make_hidden_state_shape(seq_dim=seq_dim, last_dim=last_dim)
        self.make_add(add_name, add_inputs, dtype=self.io_dtype, shape=add_shape)

        return add_name

    def make_packed_matmul(self, q_matmul, k_matmul, v_matmul, basename, root_input, **kwargs):
        if self.onnx_dtype in {ir.DataType.FLOAT, ir.DataType.FLOAT16, ir.DataType.BFLOAT16}:
            return self.make_packed_matmul_float(q_matmul, k_matmul, v_matmul, basename, root_input, **kwargs)
        elif self.onnx_dtype in {ir.DataType.INT4, ir.DataType.UINT4, ir.DataType.INT8, ir.DataType.UINT8}:
            return self.make_packed_matmul_int4(q_matmul, k_matmul, v_matmul, basename, root_input, **kwargs)
        else:
            raise NotImplementedError(f"The {self.onnx_dtype} precision is not currently supported.")

    def make_packed_matmul_class(self, *matmuls):
        if self.onnx_dtype in {ir.DataType.FLOAT, ir.DataType.FLOAT16, ir.DataType.BFLOAT16}:
            return self.make_packed_matmul_float_class(*matmuls)
        elif self.onnx_dtype in {ir.DataType.INT4, ir.DataType.UINT4, ir.DataType.INT8, ir.DataType.UINT8}:
            return self.make_packed_matmul_int4_class(*matmuls)
        else:
            raise NotImplementedError(f"The {self.onnx_dtype} precision is not currently supported.")

    def make_packed_matmul_float_class(self, *matmuls, **kwargs):
        if not matmuls:
            raise ValueError("Packed MatMul requires at least one projection.")

        # Create dummy PackedMatMul class
        class PackedMatMul:
            def __init__(self):
                self.weight = torch.cat([matmul.weight for matmul in matmuls], dim=0)

        matmul = PackedMatMul()
        return matmul

    def make_packed_matmul_int4_class(self, *matmuls):
        if not matmuls:
            raise ValueError("Packed MatMul requires at least one projection.")
        if any(hasattr(matmul, "qweight") != hasattr(matmuls[0], "qweight") for matmul in matmuls[1:]):
            raise ValueError("All MatMuls must have the same weight representation for packed MatMul.")
        if not hasattr(matmuls[0], "qweight"):
            return self.make_packed_matmul_float_class(*matmuls)

        first = matmuls[0]
        if any(matmul.bits != first.bits for matmul in matmuls[1:]):
            raise ValueError("All MatMuls must have the same bits for packed MatMul.")
        if any(matmul.group_size != first.group_size for matmul in matmuls[1:]):
            raise ValueError("All MatMuls must have the same group size for packed MatMul.")
        if any(matmul.in_features != first.in_features for matmul in matmuls[1:]):
            raise ValueError("All MatMuls must have the same input size for packed MatMul.")
        if any(
            (getattr(matmul, "qzeros", None) is None) != (getattr(first, "qzeros", None) is None)
            for matmul in matmuls[1:]
        ):
            raise ValueError("All MatMuls must have the same zero-point representation for packed MatMul.")
        g_idx = getattr(first, "g_idx", None)
        if any(
            (getattr(matmul, "g_idx", None) is None) != (g_idx is None)
            or (g_idx is not None and not torch.equal(matmul.g_idx, g_idx))
            for matmul in matmuls[1:]
        ):
            raise ValueError("All MatMuls must have the same channel mapping for packed MatMul.")

        # Create dummy PackedMatMul class
        class PackedMatMul:
            def __init__(self):
                self.qweight = torch.cat([matmul.qweight for matmul in matmuls], dim=0)
                self.scales = torch.cat([matmul.scales for matmul in matmuls], dim=0)
                self.qzeros = (
                    torch.cat([matmul.qzeros for matmul in matmuls], dim=0)
                    if getattr(first, "qzeros", None) is not None
                    else None
                )
                self.g_idx = g_idx

                self.in_features = first.in_features
                self.out_features = sum(matmul.out_features for matmul in matmuls)
                self.bits = first.bits
                self.group_size = first.group_size

        matmul = PackedMatMul()
        return matmul

    def make_packed_matmul_float(self, q_matmul, k_matmul, v_matmul, basename, root_input, **kwargs):
        matmul = self.make_packed_matmul_float_class(q_matmul, k_matmul, v_matmul)
        new_name = self.make_matmul(matmul, basename, root_input, **kwargs)
        return new_name

    def make_packed_matmul_int4(self, q_matmul, k_matmul, v_matmul, basename, root_input, **kwargs):
        if not hasattr(q_matmul, "qweight"):
            return self.make_packed_matmul_float(q_matmul, k_matmul, v_matmul, basename, root_input, **kwargs)

        matmul = self.make_packed_matmul_int4_class(q_matmul, k_matmul, v_matmul)
        if self.quant_attrs["use_qdq"]:
            return self.make_matmul_nbits_qdq(matmul, basename, root_input, **kwargs)
        return self.make_matmul_nbits(matmul, basename, root_input, **kwargs)

    def make_add_bias(self, add, name, root_input, **kwargs):
        bias = name[1:].replace("/", ".") + ".bias"
        self.make_initializer(add, bias, to=self.io_dtype)

        add_bias_inputs = [root_input, bias]
        seq_dim = kwargs.get("seq_dim", "sequence_length")
        shape = self.make_hidden_state_shape(seq_dim=seq_dim, last_dim=add.shape[0])

        if kwargs.get("logits", False):
            output = "logits"
            self.make_node("Add", inputs=add_bias_inputs, outputs=[output], name=name)
            self.make_value(output, dtype=self.io_dtype, shape=shape)
        else:
            self.make_add(name, add_bias_inputs, dtype=self.io_dtype, shape=shape)

    def make_packed_add_tensor(self, q_add, k_add, v_add):
        # Combine 3 Adds of shape N_q, N_kv, and N_kv into 1 packed Add of shape N_q + N_kv + N_kv
        add = torch.cat([q_add, k_add, v_add], dim=0).flatten()
        return add

    def make_packed_add(self, q_add, k_add, v_add, name, root_input, **kwargs):
        add = self.make_packed_add_tensor(q_add, k_add, v_add)
        self.make_add_bias(add, name, root_input, **kwargs)

    def make_embedding_lookup(self, embedding, basename, lm_head):
        # Tied quantized: lm_head weight -> Reshape -> GatherBlockQuantized [-> Slice]
        # Tied float:     lm_head weight -> Transpose -> Gather
        # Separate:       embedding weight -------------> Gather
        can_reuse_lm_head = getattr(lm_head, "can_reuse_as_embedding", True)
        requested_bits = (
            self.quant_attrs.get("embedding_bits")
            if getattr(self, "extra_options", {}).get("embedding_quant_type") is not None
            else None
        )
        if requested_bits is not None:
            if "Gather" not in self.quant_attrs["op_types_to_quantize"] or f"{basename}/Gather" in self.quant_attrs["nodes_to_exclude"]:
                raise ValueError("embedding_quant_type conflicts with the token embedding's quantization exclusion.")
            if requested_bits == 4 and self.onnx_dtype not in (ir.DataType.INT4, ir.DataType.UINT4):
                raise ValueError("embedding_quant_type=int4 currently requires int4 model precision.")
            if requested_bits != self.quant_attrs["bits"]:
                can_reuse_lm_head = False
        if not can_reuse_lm_head:
            # The LM head cannot back the lookup, so the graph is untied after all.
            self.tied_quantized_embeddings = False
            self.tied_unquantized_embeddings = False

        # Use GatherBlockQuantized if and only if tied embeddings are enabled and the export model
        # is quantized. Quantized d_type in set_onnx_dtype is INT4/UINT4.
        if self.tied_quantized_embeddings:
            bits, block_size, tied_weight_name, tied_weight_scale_name, tied_weight_zp_name = (
                self.make_tied_quantized_embedding_input_names(lm_head)
            )

            gather_name = f"{basename}/GatherBlockQuantized"
            gather_output = f"{gather_name}/output_0"

            # The quantized LM head pads each row to whole blocks, so gather the padded rows and slice the padding off.
            padded_hidden_size = (self.hidden_size + block_size - 1) // block_size * block_size

            weight_reshape_name = f"{basename}/Reshape"
            flat_dim = padded_hidden_size * bits // 8
            weight_reshape_inputs = [
                tied_weight_name,
                f"/model/constants/INT64/[{self.vocab_size}, {flat_dim}]",
            ]
            weight_reshape_output = f"{weight_reshape_name}/output_0"

            # Quantized weight dtype is uint8. See here for more info:
            # https://github.com/microsoft/onnxruntime/blob/0c9356cb986fd4cd2c5d510909d31186010ba226/onnxruntime/python/tools/quantization/neural_compressor/weight_only.py#L73
            self.make_reshape(weight_reshape_name, weight_reshape_inputs, dtype=ir.DataType.UINT8, shape=[self.vocab_size, flat_dim])
            input_names = [weight_reshape_output, self.input_names["input_ids"]]
            if tied_weight_scale_name:
                input_names.append(tied_weight_scale_name)
            if tied_weight_zp_name:
                input_names.append(tied_weight_zp_name)

            self.make_node(
                "GatherBlockQuantized",
                inputs=input_names,
                outputs=[gather_output],
                name=gather_name,
                domain="com.microsoft",
                metadata_props=(
                    {"layer_ann": "cpu_embedding"}
                    if getattr(self, "use_cpu_embedding_gather", False)
                    else None
                ),
                bits=bits,
                block_size=block_size,
                gather_axis=0,
                quantize_axis=1,
            )

            if padded_hidden_size != self.hidden_size:
                self.make_value(gather_output, self.io_dtype, shape=self.make_hidden_state_shape(last_dim=padded_hidden_size))
                slice_name = f"{basename}/Slice"
                slice_inputs = [
                    gather_output,
                    "/model/constants/INT64/[0]",
                    f"/model/constants/INT64/[{self.hidden_size}]",
                    "/model/constants/INT64/[-1]",
                ]
                self.make_slice(slice_name, slice_inputs, dtype=self.io_dtype, shape=self.make_hidden_state_shape())
                gather_output = f"{slice_name}/output_0"

        # Use Transpose + Gather for tied embeddings for float embedding layers
        elif self.tied_unquantized_embeddings:
            transpose_name = f"{basename}/Transpose"
            transpose_output = f"{transpose_name}/output_0"
            self.make_transpose(
                transpose_name,
                "lm_head.MatMul.weight",
                self.io_dtype,
                shape=[self.vocab_size, self.hidden_size],
                perm=[1, 0],
            )

            gather_name = f"{basename}/Gather"
            gather_output = f"{gather_name}/output_0"
            self.make_node("Gather", inputs=[transpose_output, self.input_names["input_ids"]], outputs=[gather_output], name=gather_name)

        elif (
            getattr(self, "quant_attrs", {}).get("embedding_bits") == 8
            and "Gather" in self.quant_attrs["op_types_to_quantize"]
            and f"{basename}/Gather" not in self.quant_attrs["nodes_to_exclude"]
        ):
            if not self.quant_attrs["is_symmetric"]:
                raise NotImplementedError("Direct INT8 embedding quantization currently requires is_symmetric=true.")

            block_size = int(self.quant_attrs["matmul_block_size"])
            signed_weight, scales = CudaQuantizer.symmetric_blockwise_quantize(
                embedding,
                bits=8,
                block_size=block_size,
            )
            quantized_weight = (signed_weight.to(torch.int16) + 128).to(torch.uint8)
            weight_name = "model.embed_tokens.weight_Q8"
            scales_name = "model.embed_tokens.weight_scales"
            self.make_initializer(quantized_weight, weight_name)
            lookup_dtype = ir.DataType.FLOAT if self.io_dtype == ir.DataType.BFLOAT16 else self.io_dtype
            self.make_initializer(scales, scales_name, to=lookup_dtype)

            gather_name = f"{basename}/GatherBlockQuantized"
            gather_output = f"{gather_name}/output_0"
            self.make_node(
                "GatherBlockQuantized",
                inputs=[weight_name, self.input_names["input_ids"], scales_name],
                outputs=[gather_output],
                name=gather_name,
                domain="com.microsoft",
                metadata_props=(
                    {"layer_ann": "cpu_embedding"}
                    if getattr(self, "use_cpu_embedding_gather", False)
                    else None
                ),
                bits=8,
                block_size=block_size,
                gather_axis=0,
                quantize_axis=1,
            )
            if lookup_dtype != self.io_dtype:
                self.make_value(gather_output, lookup_dtype, shape=self.make_hidden_state_shape())
                cast_name = f"{gather_name}/Cast"
                self.make_cast(cast_name, gather_output, self.io_dtype, shape=self.make_hidden_state_shape())
                gather_output = f"{cast_name}/output_0"

        else:
            weight = "model.embed_tokens.weight"
            self.make_initializer(embedding, weight, to=self.io_dtype)

            gather_name = f"{basename}/Gather"
            gather_output = f"{gather_name}/output_0"
            metadata_props = (
                {"layer_ann": "cpu_embedding"}
                if getattr(self, "use_cpu_embedding_gather", False)
                else None
            )
            self.make_node(
                "Gather",
                inputs=[weight, self.input_names["input_ids"]],
                outputs=[gather_output],
                name=gather_name,
                metadata_props=metadata_props,
            )

        return gather_output

    def make_embedding_component(self, embedding):
        component = copy.copy(self)
        if hasattr(component, "embedding_model"):
            del component.embedding_model
        component.filename = "embedding.onnx"
        component.make_graph("token_embedding")
        component.input_names = {"input_ids": "input_ids"}
        component.layernorm_attrs = copy.deepcopy(self.layernorm_attrs)
        component.layernorm_attrs["cast"]["use_fp32"] = False
        component.model.graph.inputs.append(
            component.make_value("input_ids", self.input_types["input_ids"], self.input_shapes["input_ids"])
        )
        component.make_embedding(embedding)
        if hasattr(component, "weights"):
            del component.weights
        component.exact_quant_override_names = self.exact_quant_override_names.intersection(component.node_names)
        component.exact_quant_overrides = {
            name: override for name, override in self.exact_quant_overrides.items()
            if name in component.node_names
        }
        component.rename_value(component.layernorm_attrs["root_input"], "inputs_embeds")
        component.model.graph.outputs.append(
            component.make_value("inputs_embeds", self.io_dtype, self.make_hidden_state_shape())
        )
        return component

    def make_embedding(self, embedding):
        basename = "/model/embed_tokens"
        lm_head = getattr(getattr(self, "weights", None), "lm_head", None)
        gather_output = self.make_embedding_lookup(embedding, basename, lm_head)

        self.make_value(gather_output, self.io_dtype, shape=self.make_hidden_state_shape())

        if self.embed_attrs["scale"] != 1:
            # Scale the embeddings
            mul_name = f"{basename}/Mul"
            mul_inputs = [
                gather_output,
                f"/model/constants/{self.to_str_dtype(self.io_dtype)}/{self.embed_attrs['scale']}",
            ]
            mul_output = f"{mul_name}/output_0"
            self.make_node("Mul", inputs=mul_inputs, outputs=[mul_output], name=mul_name)
            self.make_value(mul_output, self.io_dtype, shape=self.make_hidden_state_shape())

            layernorm_attrs_value = mul_output
        else:
            layernorm_attrs_value = gather_output

        if self.layernorm_attrs["cast"]["use_fp32"] and self.io_dtype != ir.DataType.FLOAT:
            # Insert output Cast node
            cast_name = f"{basename}/Cast"
            self.make_cast(
                cast_name,
                layernorm_attrs_value,
                ir.DataType.FLOAT,
                shape=self.make_hidden_state_shape(),
            )
            layernorm_attrs_value = f"{cast_name}/output_0"

        self.layernorm_attrs["root_input"] = layernorm_attrs_value
        self.layernorm_attrs["skip_input"] = layernorm_attrs_value

    def make_layernorm(self, layer_id, layernorm, skip, simple, location):
        if location == "final_norm" and self.prunes_hidden_rows():
            self.make_selected_hidden_rows()
        root_input = self.layernorm_attrs["root_input"]
        skip_input = self.layernorm_attrs["skip_input"]

        # Get precision types to use
        old_io_dtype = self.io_dtype
        new_io_dtype = ir.DataType.FLOAT if self.layernorm_attrs["cast"]["use_fp32"] else self.io_dtype
        cast = old_io_dtype != new_io_dtype

        # Create weight and bias tensors
        weight = f"model.layers.{layer_id}.{location}_layernorm.weight"
        self.make_initializer(layernorm.weight + self.layernorm_attrs["add_offset"], weight, to=new_io_dtype)
        bias = f"model.layers.{layer_id}.{location}_layernorm.bias"
        if not simple:
            self.make_initializer(layernorm.bias, bias, to=new_io_dtype)

        # Create input names for op
        inputs = [root_input, skip_input, weight] if skip else [root_input, weight]
        if not simple:
            inputs.append(bias)

        name = f"/model/layers.{layer_id}/{location}_layernorm/{'Skip' if skip else ''}LayerNorm"
        op_type = f"{'Skip' if skip else ''}{'Simplified' if simple else ''}LayerNormalization"
        kwargs = {"epsilon": self.layernorm_attrs["epsilon"]}
        if not skip:
            kwargs.update({"axis": -1, "stash_type": 1})

        # Create output names for op
        output_0 = f"/model/layers.{layer_id}/{location}_layernorm/output_0"
        output_3 = f"/model/layers.{layer_id}/{location}_layernorm/output_3"
        use_hidden_states_as_output = self.layernorm_attrs["last_layernorm"] and (self.include_hidden_states or self.exclude_lm_head)
        if use_hidden_states_as_output:
            output_0 = self.output_names["hidden_states"]
        outputs = [output_0, "", "", output_3] if skip and not self.layernorm_attrs["last_layernorm"] else [output_0]

        # Create Cast nodes for inputs and outputs if old_dtype != new_dtype
        if cast:
            inputs, outputs = self.make_layernorm_casts(name, inputs, outputs, old_io_dtype, new_io_dtype)

        # Make op subgraph and its shapes
        self.make_layernorm_subgraph(
            name,
            op_type=op_type,
            inputs=inputs,
            outputs=outputs,
            skip=skip,
            new_io_dtype=new_io_dtype,
            **kwargs,
        )
        if not use_hidden_states_as_output:
            # Add shape only if not graph output
            self.make_value(outputs[0], new_io_dtype, shape=self.make_hidden_state_shape())
        if skip and not self.layernorm_attrs["last_layernorm"]:
            self.make_value(outputs[3], new_io_dtype, shape=self.make_hidden_state_shape())

        # Update LayerNorm attributes
        self.layernorm_attrs["output_0"] = output_0
        if skip and not self.layernorm_attrs["last_layernorm"]:
            self.layernorm_attrs["output_3"] = output_3

            # Assign output 3 of current SkipLayerNorm as root input to next SkipLayerNorm
            self.layernorm_attrs["root_input"] = output_3

            if location == "input" and layer_id in self.aux_hidden_state_layers:
                self.aux_hidden_state_taps[layer_id] = (output_3, self.values[output_3].dtype)

    def make_layernorm_casts(self, name, inputs, outputs, old_dtype, new_dtype):
        # Name = name of original LayerNorm op as if the cast nodes did not exist
        # Inputs = inputs into the original LayerNorm op as if the cast nodes did not exist
        # Outputs = outputs from the original LayerNorm op as if the cast nodes did not exist

        # Save original inputs and outputs
        skip = len(inputs) > 2  # [root_input, skip_input, weight] vs. [root_input, weight]
        root_input = inputs[0]
        skip_input = inputs[1] if skip else None
        output_0 = outputs[0]
        output_3 = outputs[3] if skip and not self.layernorm_attrs["last_layernorm"] else None

        root_input_shape = self.values[root_input].shape

        if self.layernorm_attrs["cast"]["root_input"] and self.values[root_input].dtype != new_dtype:
            # Cast root_input
            root_input_cast_name = f"{name}/root_input/Cast"
            root_input_cast_output = f"{root_input_cast_name}/output_0"
            self.make_node(
                "Cast", inputs=[root_input], outputs=[root_input_cast_output], name=root_input_cast_name, to=new_dtype
            )
            self.make_value(root_input_cast_output, new_dtype, shape=root_input_shape)
            inputs[0] = root_input_cast_output

        if skip and self.layernorm_attrs["cast"]["skip_input"] and self.values[skip_input].dtype != new_dtype:
            # Cast skip_input
            assert skip_input is not None
            skip_input_cast_name = f"{name}/skip_input/Cast"
            skip_input_cast_output = f"{skip_input_cast_name}/output_0"
            self.make_node(
                "Cast", inputs=[skip_input], outputs=[skip_input_cast_output], name=skip_input_cast_name, to=new_dtype
            )
            self.make_value(skip_input_cast_output, new_dtype, shape=self.values[skip_input].shape)
            inputs[1] = skip_input_cast_output

        if self.layernorm_attrs["cast"]["output_0"]:
            # Cast output_0
            output_0_cast_name = f"{name}/output_0/Cast"
            output_0_cast_output = f"{output_0_cast_name}/output_0"
            self.make_node(
                "Cast", inputs=[output_0_cast_output], outputs=[output_0], name=output_0_cast_name, to=old_dtype
            )
            self.make_value(output_0, old_dtype, shape=root_input_shape)
            outputs[0] = output_0_cast_output

        if skip and not self.layernorm_attrs["last_layernorm"] and self.layernorm_attrs["cast"]["output_3"]:
            # Cast output_3
            assert output_3 is not None
            output_3_cast_name = f"{name}/output_3/Cast"
            output_3_cast_output = f"{output_3_cast_name}/output_3"
            self.make_node(
                "Cast", inputs=[output_3_cast_output], outputs=[output_3], name=output_3_cast_name, to=old_dtype
            )
            self.make_value(output_3, old_dtype, shape=root_input_shape)
            outputs[3] = output_3_cast_output

        return inputs, outputs

    def make_layernorm_subgraph(self, name, **kwargs):
        # This method can be used to create multiple LayerNorm operations
        op_type = kwargs.pop("op_type")
        inputs = kwargs.pop("inputs")
        outputs = kwargs.pop("outputs")
        skip = kwargs.pop("skip")
        new_io_dtype = kwargs.pop("new_io_dtype")

        # Create LayerNorm op
        self.make_layernorm_op(name, op_type, inputs, outputs, skip, new_io_dtype, **kwargs)

    def make_layernorm_op(self, name, op_type, inputs, outputs, skip, new_io_dtype, **kwargs):
        # Create the LayerNorm, SimplifiedLayerNorm, SkipLayerNorm, or SkipSimplifiedLayerNorm op
        self.make_node(op_type, inputs=inputs, outputs=outputs, name=name, domain=("com.microsoft" if skip else ""), **kwargs)

    def make_mscale_su(self, mscale):
        if mscale <= 1.0:
            return 1.0
        return np.sqrt(1 + np.log(mscale) / np.log(self.original_context_length))

    def make_mscale_yarn(self, mscale):
        if mscale <= 1.0:
            return 1.0
        return 0.1 * np.log(mscale) + 1.0

    def make_mscale(self, mscale, config_mscale=0, config_mscale_all_dim=0):
        """Compute the magnitude scaling factor for rotary embeddings.

        When both ``config_mscale`` and ``config_mscale_all_dim`` are provided
        and > 0, uses the full HuggingFace formula:
            get_mscale(s, ms) = 0.1 * ms * log(s) + 1.0  (if s > 1, else 1.0)
            attention_factor = get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dim)
        When only ``config_mscale`` > 0, it is used directly as the cos/sin
        multiplier (e.g. Ministral-3-3B sets ``mscale=1.0`` to disable scaling).
        Otherwise, compute from the scaling factor using the policy-specific formula.
        """
        if config_mscale > 0 and config_mscale_all_dim > 0:
            def _get_mscale(scale, ms):
                return (0.1 * ms * np.log(scale) + 1.0) if scale > 1 else 1.0
            return float(_get_mscale(mscale, config_mscale) / _get_mscale(mscale, config_mscale_all_dim))
        if config_mscale > 0:
            return float(config_mscale)
        if self.rope_attrs["mscale_policy"] in {"su", "longrope"}:
            return self.make_mscale_su(mscale)
        elif self.rope_attrs["mscale_policy"] == "yarn":
            return self.make_mscale_yarn(mscale)
        else:
            return float(mscale)

    def make_inv_freq_rescaled(self, inv_freq):
        if "low_freq_factor" in self.rope_attrs["rescale_inv_freq"]:
            return self.make_inv_freq_rescaled_with_freq_factors(inv_freq)
        elif "ntk_alpha" in self.rope_attrs["rescale_inv_freq"]:
            return self.make_inv_freq_rescaled_with_ntk(inv_freq)
        else:
            raise NotImplementedError("The method to rescale inv_freq could not be identified.")

    def make_inv_freq_rescaled_with_freq_factors(self, inv_freq):
        scale_factor = self.rope_attrs["rescale_inv_freq"]["factor"]
        low_freq_factor = self.rope_attrs["rescale_inv_freq"]["low_freq_factor"]
        high_freq_factor = self.rope_attrs["rescale_inv_freq"]["high_freq_factor"]
        old_context_len = self.original_context_length

        low_freq_wavelen = old_context_len / low_freq_factor
        high_freq_wavelen = old_context_len / high_freq_factor
        new_freqs = []
        for freq in inv_freq:
            wavelen = 2 * torch.pi / freq
            if wavelen < high_freq_wavelen:
                new_freqs.append(freq)
            elif wavelen > low_freq_wavelen:
                new_freqs.append(freq / scale_factor)
            else:
                smooth = (old_context_len / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
                new_freqs.append((1 - smooth) * freq / scale_factor + smooth * freq)

        return torch.tensor(new_freqs, dtype=inv_freq.dtype)

    def make_inv_freq_rescaled_with_ntk(self, inv_freq):
        d_half = self.head_size / 2
        # NTK by parts
        low = (
            d_half
            * np.log(self.original_context_length / (self.rope_attrs["rescale_inv_freq"]["ntk_beta"] * 2 * np.pi))
            / np.log(self.rope_attrs["theta"])
        )
        high = (
            d_half
            * np.log(self.original_context_length / (self.rope_attrs["rescale_inv_freq"]["ntk_alpha"] * 2 * np.pi))
            / np.log(self.rope_attrs["theta"])
        )
        assert 0 < low < high < d_half - 1

        interpolation = inv_freq / self.rope_attrs["rescale_inv_freq"]["factor"]
        extrapolation = inv_freq

        ramp = (torch.arange(d_half, dtype=torch.float32, device=inv_freq.device) - low) / (high - low)
        mask = 1 - ramp.clamp(0, 1)

        inv_freq = interpolation * (1 - mask) + extrapolation * mask
        return inv_freq

    def make_rotary_embedding_caches_from_scratch(self):
        dim = int(self.rope_attrs["partial_rotary_factor"] * self.head_size)
        inv_freq = 1.0 / (
            self.rope_attrs["rescale_factors"]
            * (self.rope_attrs["theta"] ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
        )
        if "rescale_inv_freq" in self.rope_attrs:
            inv_freq = self.make_inv_freq_rescaled(inv_freq)

        position_scale = self.rope_attrs["position_scale"] if self.context_length == self.original_context_length else 1
        t = torch.arange(self.rope_attrs["cache_length"], dtype=self.rope_attrs["t_dtype"])
        t = ((t + self.rope_attrs.get("position_start", 0)) * position_scale).type_as(inv_freq)

        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos_cache, sin_cache = emb.cos() * self.rope_attrs["mscale"], emb.sin() * self.rope_attrs["mscale"]
        return cos_cache, sin_cache

    def make_rotary_embedding_caches(self, **kwargs):
        cos_cache_name = kwargs.get("cos_cache_name", "cos_cache")
        sin_cache_name = kwargs.get("sin_cache_name", "sin_cache")
        dtype = ir.DataType.FLOAT if self.rope_attrs["cast"]["use_fp32"] else self.io_dtype

        if self.rope_attrs["create_caches"]:
            # Create cos/sin caches if not already created
            cos_cache, sin_cache = self.make_rotary_embedding_caches_from_scratch()

            # Remove any dims of size 1 and cast to target dtype
            cos_cache = cos_cache.squeeze().to(to_torch_dtype(dtype))
            sin_cache = sin_cache.squeeze().to(to_torch_dtype(dtype))

            # Slice cos/sin caches from (M, H) to (M, H/2) if hidden dim = head size (i.e. if cos/sin caches haven't been halved yet)
            hidden_dim = cos_cache.shape[-1]
            if hidden_dim == self.head_size:
                cos_cache = cos_cache[:, : (hidden_dim // 2)]
                sin_cache = sin_cache[:, : (hidden_dim // 2)]

            # Slice cos/sin caches from (M, H/2) to (M, R/2) if partial rotary embeddings are used
            if self.rope_attrs["partial_rotary_factor"] != 1.0:
                cos_cache = cos_cache[:, : (self.rope_attrs["rotary_embedding_dim"] // 2)]
                sin_cache = sin_cache[:, : (self.rope_attrs["rotary_embedding_dim"] // 2)]

            self.rope_attrs["create_caches"] = False

            if self.rope_attrs["save_caches"]:
                # Save cos/sin caches to disk
                self.make_initializer(cos_cache, cos_cache_name)
                self.make_initializer(sin_cache, sin_cache_name)
            else:
                # Return cos/sin caches since they will be custom-saved
                return cos_cache, sin_cache

        return cos_cache_name, sin_cache_name

    def make_rotary_embedding_casts(self, name, root_input, original_output, old_dtype, new_dtype):
        input_0 = root_input
        output_0 = original_output
        root_input_shape = self.values[root_input].shape

        if self.rope_attrs["cast"]["root_input"] and self.values[root_input].dtype != new_dtype:
            # Input cast
            root_input_cast_name = f"{name}/root_input/Cast"
            root_input_cast_output = f"{root_input_cast_name}/output_0"
            self.make_node(
                "Cast", inputs=[root_input], outputs=[root_input_cast_output], name=root_input_cast_name, to=new_dtype
            )
            self.make_value(root_input_cast_output, new_dtype, shape=root_input_shape)
            input_0 = root_input_cast_output

        if self.rope_attrs["cast"]["output_0"]:
            # Output cast
            output_0_cast_name = f"{name}/output_0/Cast"
            output_0_cast_output = f"{output_0_cast_name}/output_0"
            self.make_node(
                "Cast", inputs=[output_0_cast_output], outputs=[original_output], name=output_0_cast_name, to=old_dtype
            )
            self.make_value(original_output, old_dtype, shape=root_input_shape)
            output_0 = output_0_cast_output

        return (input_0, output_0)

    def make_rotary_embedding_op(self, name, root_input, **kwargs):
        cos_cache_name, sin_cache_name = self.make_rotary_embedding_caches()
        num_heads = self.num_kv_heads if "k_rotary" in name else self.num_attn_heads
        op_type = self.rope_attrs["op_type"]
        dtype = ir.DataType.FLOAT if self.rope_attrs["cast"]["use_fp32"] else self.io_dtype

        original_output = f"{name}/output_0"
        if self.rope_attrs["cast"]["use_fp32"] and self.io_dtype != ir.DataType.FLOAT:
            (root_input, original_output) = self.make_rotary_embedding_casts(name, root_input, original_output, self.io_dtype, ir.DataType.FLOAT)

        if op_type == "RotaryEmbedding":
            self.make_rotary_embedding(
                name,
                root_input,
                original_output,
                dtype=dtype,
                cos_cache_name=cos_cache_name,
                sin_cache_name=sin_cache_name,
                num_heads=num_heads,
                **kwargs,
            )
        elif op_type == "MRotaryEmbedding":
            self.make_mrotary_embedding(
                name,
                root_input,
                original_output,
                dtype=dtype,
                cos_cache_name=cos_cache_name,
                sin_cache_name=sin_cache_name,
                num_heads=num_heads,
                **kwargs,
            )
        else:
            raise NotImplementedError(f"The {op_type} op is not currently supported.")

    def make_rotary_embedding(self, name, root_input, output, **kwargs):
        num_heads = kwargs.pop("num_heads")
        inputs = [root_input, kwargs.pop("position_ids"), kwargs.pop("cos_cache_name"), kwargs.pop("sin_cache_name")]

        self.make_node(
            "RotaryEmbedding",
            inputs=inputs,
            outputs=[output],
            name=name,
            domain="com.microsoft",
            interleaved=self.rope_attrs["interleaved"],
            num_heads=0 if self.rope_attrs["partial_rotary_factor"] == 1.0 else num_heads,  # default is 0 in RotaryEmbedding kernel
            rotary_embedding_dim=self.rope_attrs["rotary_embedding_dim"],
        )
        self.make_value(output, kwargs.pop("dtype"), shape=["batch_size", "sequence_length", self.head_size * num_heads])

    def make_mrotary_embedding(self, name, root_input, output, **kwargs):
        # Applies MRoPE (multi-modal rotary position embeddings) to `root_input` using the
        # MRotaryEmbedding (com.microsoft) contrib op.
        #
        # MRotaryEmbedding accepts one position stream per T/H/W dimension. Packed model inputs
        # retain their flattened ABI, but are promoted to the operator's required rank-3 ABI.
        #
        #      q_or_k (B, S, N*H)     position_ids (3, B, S)     cos_cache, sin_cache (M, H/2)
        #                  \                    |                    /
        #                   +-------------------+-------------------+
        #                                        |
        #                    [Unsqueeze] --> MRotaryEmbedding --> [Squeeze]
        #                                        |
        #                                 output (B, S, N*H)
        num_heads = kwargs.pop("num_heads")
        position_ids = kwargs.pop("position_ids")
        dtype = kwargs.pop("dtype")
        mrope_input = root_input
        mrope_position_ids = position_ids
        mrope_output = output

        if self.use_paged_attention:
            input_unsqueeze_name = f"{name}/input/Unsqueeze"
            self.make_unsqueeze(
                input_unsqueeze_name,
                [root_input, "/model/constants/INT64/[0]"],
                dtype,
                [1, "num_tokens", self.head_size * num_heads],
            )
            position_ids_unsqueeze_name = f"{name}/position_ids/Unsqueeze"
            self.make_unsqueeze(
                position_ids_unsqueeze_name,
                [position_ids, "/model/constants/INT64/[1]"],
                ir.DataType.INT64,
                [3, 1, "num_tokens"],
            )
            mrope_input = f"{input_unsqueeze_name}/output_0"
            mrope_position_ids = f"{position_ids_unsqueeze_name}/output_0"
            mrope_output = f"{name}/rank3_output_0"

        inputs = [mrope_input, mrope_position_ids, kwargs.pop("cos_cache_name"), kwargs.pop("sin_cache_name")]

        self.make_node(
            "MRotaryEmbedding",
            inputs=inputs,
            outputs=[mrope_output],
            name=name,
            domain="com.microsoft",
            interleaved=self.rope_attrs["interleaved"],
            rotary_embedding_dim=self.rope_attrs["rotary_embedding_dim"],
            num_heads=num_heads,
            mrope_section=self.rope_attrs["mrope_section"],
            mrope_layout=self.rope_attrs["mrope_layout"],
            is_packed_batching=int(self.use_paged_attention),
        )
        self.make_value(
            mrope_output,
            dtype,
            shape=[1, "num_tokens", self.head_size * num_heads]
            if self.use_paged_attention
            else self.make_hidden_state_shape(last_dim=self.head_size * num_heads),
        )

        if self.use_paged_attention:
            self.make_node(
                "Squeeze",
                inputs=[mrope_output, "/model/constants/INT64/[0]"],
                outputs=[output],
                name=f"{name}/output/Squeeze",
            )
            self.make_value(output, dtype, shape=["num_tokens", self.head_size * num_heads])

    def make_rotary_embedding_multi_cache(self, **kwargs):
        cos_cache_name = kwargs.get("cos_cache_name", "cos_cache")
        sin_cache_name = kwargs.get("sin_cache_name", "sin_cache")

        # Set cache attributes for when sequence_length > self.original_context_length
        self.rope_attrs["rescale_factors"] = self.rope_attrs["multi_cache"]["long_factor"]
        self.rope_attrs["cache_length"] = self.context_length
        self.rope_attrs["mscale"] = self.rope_attrs["multi_cache"]["long_mscale"]

        # Create caches for when sequence_length > self.original_context_length
        cos_cache_large_name, sin_cache_large_name = "cos_cache_large", "sin_cache_large"
        self.rope_attrs["save_caches"] = False
        cos_cache_large, sin_cache_large = self.make_rotary_embedding_caches(
            cos_cache_name=cos_cache_large_name, sin_cache_name=sin_cache_large_name
        )

        # Set cache attributes for when sequence_length <= self.original_context_length
        self.rope_attrs["rescale_factors"] = self.rope_attrs["multi_cache"]["short_factor"]
        self.rope_attrs["cache_length"] = self.original_context_length
        self.rope_attrs["mscale"] = self.rope_attrs["multi_cache"]["short_mscale"]
        self.rope_attrs["create_caches"] = True

        # Create caches for when sequence_length <= self.original_context_length
        cos_cache_small_name, sin_cache_small_name = "cos_cache_small", "sin_cache_small"
        self.rope_attrs["save_caches"] = False
        cos_cache_small, sin_cache_small = self.make_rotary_embedding_caches(
            cos_cache_name=cos_cache_small_name, sin_cache_name=sin_cache_small_name
        )

        # Determine which EPs don't support the If operator
        self.eps_without_if_support = ["dml", "trt-rtx"]
        if self.extra_options.get("enable_webgpu_graph", False):
            self.eps_without_if_support.append("webgpu")

        if self.ep in self.eps_without_if_support:
            cos_cache = torch.cat((cos_cache_small, cos_cache_large), dim=0)
            sin_cache = torch.cat((sin_cache_small, sin_cache_large), dim=0)
            # Save cos/sin caches to disk
            self.make_initializer(cos_cache, cos_cache_name)
            self.make_initializer(sin_cache, sin_cache_name)
            # EPs that read a concatenated cache need the row where the long cache starts.
            if self.ep == "webgpu":
                self.ep_attrs["webgpu"]["multiRotaryCacheConcatOffset"] = str(self.original_context_length)
            if self.ep == "trt-rtx":
                self.ep_attrs["trt-rtx"]["multi_rotary_cache_concat_offset"] = str(self.original_context_length)
            # Do NOT make the subgraph with the If node for EPs that select the cache in-kernel.
            return

        # For other EPs (CPU, CUDA, WebGPU), create regular If node with multiple outputs
        # Make the following subgraph to decide which cos/sin caches to use in the rotary embeddings
        #
        # rope_context_length --> Greater --> If --> (cos_cache, sin_cache)
        #
        # Or for PagedAttention (no attention_mask input):
        #
        # block_table --> Shape --> Gather --> Multiply --> Greater --> If --> (cos_cache, sin_cache)
        #                          (idx=1)    (x block_size)
        #

        basename = "/model/rope_caches_subgraph"
        if not self.use_paged_attention and "input_ids" in self.input_names:
            self.input_names["rope_context_length"] = "rope_context_length"
            self.input_types["rope_context_length"] = ir.DataType.INT64
            self.input_shapes["rope_context_length"] = []
            self.model.metadata_props["com.microsoft.genai.rope_context_length_input"] = "rope_context_length"
            self.model.metadata_props["com.microsoft.genai.original_context_length"] = str(self.original_context_length)
            context_length_input = self.input_names["rope_context_length"]
        elif self.attention_attrs["op_type"] == "GroupQueryAttention":
            context_length_input = "/model/attn_mask_reformat/attn_mask_subgraph/Gather/output_0"
        elif self.attention_attrs["op_type"] == "PagedAttention":
            self.make_paged_rotary_multi_cache_subgraph()
            context_length_input = "/model/context_length_subgraph/Mul/output_0"
        else:
            context_length_input = "/model/attn_mask_reformat/attn_mask_subgraph/Gather_2/output_0"

        greater_name = f"{basename}/Greater"
        greater_inputs = [context_length_input, f"/model/constants/INT64/{self.original_context_length}"]
        self.make_greater(greater_name, greater_inputs, shape=[])
        if_name = f"{basename}/If"

        cos_cache_large_node = ir.node(
            "Constant",
            [],
            outputs=[
                ir.Value(
                    name=cos_cache_large_name, type=ir.TensorType(self.io_dtype), shape=ir.Shape(cos_cache_large.shape)
                )
            ],
            name="/large/cos_cache/Constant",
            attributes=dict(value=ir.tensor(cos_cache_large)),
        )
        sin_cache_large_node = ir.node(
            "Constant",
            [],
            outputs=[
                ir.Value(
                    name=sin_cache_large_name, type=ir.TensorType(self.io_dtype), shape=ir.Shape(sin_cache_large.shape)
                )
            ],
            name="/large/sin_cache/Constant",
            attributes=dict(value=ir.tensor(sin_cache_large)),
        )
        cos_cache_small_node = ir.node(
            "Constant",
            [],
            outputs=[
                ir.Value(
                    name=cos_cache_small_name, type=ir.TensorType(self.io_dtype), shape=ir.Shape(cos_cache_small.shape)
                )
            ],
            name="/small/cos_cache/Constant",
            attributes=dict(value=ir.tensor(cos_cache_small)),
        )
        sin_cache_small_node = ir.node(
            "Constant",
            [],
            outputs=[
                ir.Value(
                    name=sin_cache_small_name, type=ir.TensorType(self.io_dtype), shape=ir.Shape(sin_cache_small.shape)
                )
            ],
            name="/small/sin_cache/Constant",
            attributes=dict(value=ir.tensor(sin_cache_small)),
        )

        # Create single If node with multiple outputs
        self.make_node(
            "If",
            inputs=[f"{greater_name}/output_0"],
            outputs=[cos_cache_name, sin_cache_name],
            name=if_name,
            then_branch=ir.Graph(
                inputs=[],
                outputs=[
                    cos_cache_large_node.outputs[0],
                    sin_cache_large_node.outputs[0],
                ],
                nodes=[
                    cos_cache_large_node,
                    sin_cache_large_node,
                ],
                name="large_rope_caches_graph",
            ),
            else_branch=ir.Graph(
                inputs=[],
                outputs=[
                    cos_cache_small_node.outputs[0],
                    sin_cache_small_node.outputs[0],
                ],
                nodes=[
                    cos_cache_small_node,
                    sin_cache_small_node,
                ],
                name="small_rope_caches_graph",
            ),
        )
        self.make_value(cos_cache_name, self.io_dtype, shape=["max_sequence_length", "head_dim / 2"])
        self.make_value(sin_cache_name, self.io_dtype, shape=["max_sequence_length", "head_dim / 2"])

    def make_paged_rotary_multi_cache_subgraph(self):
        # PagedAttention has no `attention_mask` input to derive the current sequence length from,
        # so approximate the effective context length from the block table:
        #
        #   block_table --> Shape --> Gather(idx=1) --> Multiply(x block_size) --> (context length)
        #
        # The result feeds the Greater node that selects the short vs. long rotary cache.
        basename = "/model/context_length_subgraph"
        shape_name = f"{basename}/Shape"
        shape_output = f"{shape_name}/output_0"
        self.make_shape(shape_name, "block_table", shape=[2])

        gather_name = f"{basename}/Gather"
        gather_output = f"{gather_name}/output_0"
        self.make_gather(
            gather_name, [shape_output, "/model/constants/INT64/1"], dtype=ir.DataType.INT64, shape=None, axis=0
        )

        # max_num_blocks (block_table dim 1) x block_size approximates the max representable
        # context length. block_size is a build-time constant (matches the engine's block_size).
        block_size = self.attention_attrs["paged_block_size"]
        mul_name = f"{basename}/Mul"
        mul_inputs = [gather_output, f"/model/constants/INT64/{block_size}"]
        self.make_mul(mul_name, mul_inputs, dtype=ir.DataType.INT64, shape=None)

    def make_qk_norm(self, layer_id, attention):
        # Make subgraph to compute SimplifiedLayerNorm after Q and K MatMuls in attention:
        #
        #     root_input (BxSxD)
        #          |
        #       Reshape (BxSxNxH)
        #          |
        #  SimplifiedLayerNorm (BxSxNxH)
        #          |
        #       Reshape (BxSxD)

        # Save kwargs shared by LayerNorm ops and precision types to use
        layernorm_kwargs = {"epsilon": self.layernorm_attrs["epsilon"], "axis": -1, "stash_type": 1}
        old_io_dtype = self.io_dtype
        new_io_dtype = ir.DataType.FLOAT if self.layernorm_attrs["cast"]["use_fp32"] else self.io_dtype
        cast = old_io_dtype != new_io_dtype

        q_norm_shape = (
            ["num_tokens", self.q_size // self.head_size, self.head_size]
            if self.use_paged_attention
            else ["batch_size", "sequence_length * num_attention_heads", self.head_size]
        )
        k_norm_shape = (
            ["num_tokens", self.kv_size // self.head_size, self.head_size]
            if self.use_paged_attention
            else ["batch_size", "sequence_length * num_key_value_heads", self.head_size]
        )
        # Reshape Q MatMul from BxSxD to Bx(SxN)xH before LayerNorm
        q_reshape_1_name = f"/model/layers.{layer_id}/attn/q_norm/Reshape_1"
        q_reshape_1_inputs = [self.attention_attrs["q_path"], f"/model/constants/INT64/[0, -1, {self.head_size}]"]
        q_reshape_1_output = f"{q_reshape_1_name}/output_0"
        self.make_reshape(q_reshape_1_name, q_reshape_1_inputs, dtype=self.io_dtype, shape=q_norm_shape)

        # Make Q LayerNorm
        q_layernorm_name = f"/model/layers.{layer_id}/attn/q_norm/SimplifiedLayerNormalization"
        q_weight_name = f"model.layers.{layer_id}.attn.q_norm.layernorm.weight"
        q_layernorm_output = f"{q_layernorm_name}/output_0"
        self.make_initializer(attention.q_norm.weight + self.layernorm_attrs["add_offset"], q_weight_name, to=new_io_dtype)

        # Create Cast nodes for inputs and outputs if old_dtype != new_dtype
        q_layernorm_inputs = [q_reshape_1_output, q_weight_name]
        q_layernorm_outputs = [q_layernorm_output]
        if cast:
            q_layernorm_inputs, q_layernorm_outputs = self.make_layernorm_casts(q_layernorm_name, q_layernorm_inputs, q_layernorm_outputs, old_io_dtype, new_io_dtype)

        self.make_node(
            "SimplifiedLayerNormalization",
            inputs=q_layernorm_inputs,
            outputs=q_layernorm_outputs,
            name=q_layernorm_name,
            **layernorm_kwargs,
        )
        self.make_value(
            q_layernorm_outputs[0],
            dtype=new_io_dtype,
            shape=q_norm_shape,
        )

        # Reshape Q path after LayerNorm from Bx(SxN)xH to BxSxD.
        # PagedAttention consumes 2D [num_tokens, q_size] queries, so collapse to 2D on the paged path.
        q_reshape_2_name = f"/model/layers.{layer_id}/attn/q_norm/Reshape_2"
        q_reshape_2_inputs = [
            q_layernorm_output,
            f"/model/constants/INT64/[-1, {self.q_size}]" if self.use_paged_attention else f"/model/constants/INT64/[0, -1, {self.q_size}]",
        ]
        self.make_reshape(
            q_reshape_2_name,
            q_reshape_2_inputs,
            dtype=self.io_dtype,
            shape=["num_tokens", self.q_size] if self.use_paged_attention else ["batch_size", "sequence_length", self.q_size],
        )

        # Reshape K MatMul from BxSxD to Bx(SxN)xH before LayerNorm
        k_reshape_1_name = f"/model/layers.{layer_id}/attn/k_norm/Reshape_1"
        k_reshape_1_inputs = [self.attention_attrs["k_path"], f"/model/constants/INT64/[0, -1, {self.head_size}]"]
        k_reshape_1_output = f"{k_reshape_1_name}/output_0"
        self.make_reshape(
            k_reshape_1_name,
            k_reshape_1_inputs,
            dtype=self.io_dtype,
            shape=k_norm_shape,
        )

        # Make K LayerNorm
        k_layernorm_name = f"/model/layers.{layer_id}/attn/k_norm/SimplifiedLayerNormalization"
        k_weight_name = f"model.layers.{layer_id}.attn.k_norm.layernorm.weight"
        k_layernorm_output = f"{k_layernorm_name}/output_0"
        self.make_initializer(
            attention.k_norm.weight + self.layernorm_attrs["add_offset"], k_weight_name, to=new_io_dtype
        )

        # Create Cast nodes for inputs and outputs if old_dtype != new_dtype
        k_layernorm_inputs = [k_reshape_1_output, k_weight_name]
        k_layernorm_outputs = [k_layernorm_output]
        if cast:
            k_layernorm_inputs, k_layernorm_outputs = self.make_layernorm_casts(
                k_layernorm_name, k_layernorm_inputs, k_layernorm_outputs, old_io_dtype, new_io_dtype
            )

        self.make_node(
            "SimplifiedLayerNormalization",
            inputs=k_layernorm_inputs,
            outputs=k_layernorm_outputs,
            name=k_layernorm_name,
            **layernorm_kwargs,
        )
        self.make_value(
            k_layernorm_outputs[0],
            dtype=new_io_dtype,
            shape=k_norm_shape,
        )

        # Reshape K path after LayerNorm from Bx(SxN)xH to BxSxD.
        # PagedAttention consumes 2D [num_tokens, kv_size] keys, so collapse to 2D on the paged path.
        k_reshape_2_name = f"/model/layers.{layer_id}/attn/k_norm/Reshape_2"
        k_reshape_2_inputs = [
            k_layernorm_output,
            f"/model/constants/INT64/[-1, {self.kv_size}]" if self.use_paged_attention else f"/model/constants/INT64/[0, -1, {self.kv_size}]",
        ]
        self.make_reshape(
            k_reshape_2_name,
            k_reshape_2_inputs,
            dtype=self.io_dtype,
            shape=["num_tokens", self.kv_size] if self.use_paged_attention else ["batch_size", "sequence_length", self.kv_size],
        )

        # Update q_path and k_path now
        self.attention_attrs["q_path"] = f"{q_reshape_2_name}/output_0"
        self.attention_attrs["k_path"] = f"{k_reshape_2_name}/output_0"

    def make_repeat_kv(self, layer_id, root_input, past_kv, present_kv, **kwargs):
        # Make subgraph that repeats tensor of shape (batch_size, sequence_length, num_kv_heads, head_size)
        # to shape (batch_size, sequence_length, num_attn_heads, head_size) in an interleaved pattern
        # and updates the KV caches
        #
        #           root_input
        #                |
        #             Reshape
        #                |
        #            Transpose
        #                |
        #                |   past_kv
        #                |  /
        #             Concat
        #                |  \
        #                |   present_kv
        #                |
        #        +-------+---------+
        #        |                 |
        #        |               Shape
        #        |                 |
        #        |     +-----------+-----------+-----------+
        #        |     |           |           |           |
        #        |   Gather     Gather      Gather      Gather
        #        |   (idx=0)    (idx=1)     (idx=2)     (idx=3)
        #        |     |           |           |           |
        #        | Unsqueeze   Unsqueeze   Unsqueeze   Unsqueeze
        #        |     |           |           |           |
        #        |     +-----------+-----------+-----------+
        #        |                 |
        #        |                 +-----------------------+
        #        |                 |                       |
        #        |                 |                      Mul
        #        |                 |                       |
        #        |              Concat                   Concat
        #        |               (5D)                     (4D)
        #        |                 |                       |
        #        |              Reshape                    |
        #        |             /   |   \                   |
        #        |            /    |    \                  |
        #        |           /     |     \                /
        #        |          /      |      \              /
        #        |         /       |       \            /
        #        |        /      Shape      \          /
        #        |       /         |         \        /
        #        |      |   ConstantOfShape   \      /
        #        |       \         |       \   \    /
        #        |        \        |       Mul  |  /
        #        |         \       |        |  /  /
        #        |          \      |      Equal  /
        #        |           \     |       /    /
        #         \           \    |      /    /
        #          \           \   |     /    /
        #           \           \  |    /    /
        #            \           \ |   /    /
        #         Unsqueeze       Where    /
        #             \           /       /
        #              \         /       /
        #               \       /       /
        #                \     /       /
        #                 Expand      /
        #                    |       /
        #                    |      /
        #                    |     /
        #                    |    /
        #                    |   /
        #                 Reshape
        #                    |
        #                Transpose
        #                    |
        #                 Reshape
        basename = f"/model/layers.{layer_id}/attn/{'k_proj' if past_kv.endswith('key') else 'v_proj'}/repeat_kv"

        # Make the initial subgraph
        #
        #                                                       +------> Gather --> Unsqueeze -----+
        #                                                       |                                  |
        #                                         past_kv       +------> Gather --> Unsqueeze -----+---> Mul --> Concat (4D)
        #                                            |          |                                  |
        # root_input --> Reshape --> Transpose --> Concat --> Shape ---> Gather --> Unsqueeze -----+---> Concat (5D)
        #                                            |          |                                  |
        #                                        present_kv     +------> Gather --> Unsqueeze -----+
        reshape_1_name = f"{basename}/Reshape_1"
        reshape_1_inputs = [root_input, f"/model/constants/INT64/[0, 0, {self.num_kv_heads}, -1]"]
        self.make_reshape(
            reshape_1_name,
            reshape_1_inputs,
            dtype=self.io_dtype,
            shape=["batch_size", "sequence_length", self.num_kv_heads, self.head_size],
        )
        transpose_1_name = f"{basename}/Transpose_1"
        transpose_1_input = f"{reshape_1_name}/output_0"
        self.make_transpose(
            transpose_1_name,
            transpose_1_input,
            dtype=self.io_dtype,
            shape=["batch_size", self.num_kv_heads, "sequence_length", self.head_size],
            perm=[0, 2, 1, 3],
        )
        concat_1_name = f"{basename}/Concat_1"
        concat_1_inputs = [past_kv, f"{transpose_1_name}/output_0"]
        self.make_node("Concat", inputs=concat_1_inputs, outputs=[present_kv], name=concat_1_name, axis=2)

        shape_1_name = f"{basename}/Shape_1"
        self.make_shape(shape_1_name, present_kv, shape=[4])
        gather_1_name = f"{basename}/Gather_1"
        gather_1_inputs = [f"{shape_1_name}/output_0", "/model/constants/INT64/0"]
        self.make_gather(gather_1_name, gather_1_inputs, dtype=ir.DataType.INT64, shape=[], axis=0)
        unsqueeze_1_name = f"{basename}/Unsqueeze_1"
        unsqueeze_1_inputs = [f"{gather_1_name}/output_0", "/model/constants/INT64/[0]"]
        self.make_unsqueeze(unsqueeze_1_name, unsqueeze_1_inputs, dtype=ir.DataType.INT64, shape=[1])
        gather_2_name = f"{basename}/Gather_2"
        gather_2_inputs = [f"{shape_1_name}/output_0", "/model/constants/INT64/1"]
        self.make_gather(gather_2_name, gather_2_inputs, dtype=ir.DataType.INT64, shape=[], axis=0)
        unsqueeze_2_name = f"{basename}/Unsqueeze_2"
        unsqueeze_2_inputs = [f"{gather_2_name}/output_0", "/model/constants/INT64/[0]"]
        self.make_unsqueeze(unsqueeze_2_name, unsqueeze_2_inputs, dtype=ir.DataType.INT64, shape=[1])
        gather_3_name = f"{basename}/Gather_3"
        gather_3_inputs = [f"{shape_1_name}/output_0", "/model/constants/INT64/2"]
        self.make_gather(gather_3_name, gather_3_inputs, dtype=ir.DataType.INT64, shape=[], axis=0)
        unsqueeze_3_name = f"{basename}/Unsqueeze_3"
        unsqueeze_3_inputs = [f"{gather_3_name}/output_0", "/model/constants/INT64/[0]"]
        self.make_unsqueeze(unsqueeze_3_name, unsqueeze_3_inputs, dtype=ir.DataType.INT64, shape=[1])
        gather_4_name = f"{basename}/Gather_4"
        gather_4_inputs = [f"{shape_1_name}/output_0", "/model/constants/INT64/3"]
        self.make_gather(gather_4_name, gather_4_inputs, dtype=ir.DataType.INT64, shape=[], axis=0)
        unsqueeze_4_name = f"{basename}/Unsqueeze_4"
        unsqueeze_4_inputs = [f"{gather_4_name}/output_0", "/model/constants/INT64/[0]"]
        self.make_unsqueeze(unsqueeze_4_name, unsqueeze_4_inputs, dtype=ir.DataType.INT64, shape=[1])
        concat_2_name = f"{basename}/Concat_2"
        concat_2_inputs = [
            f"{unsqueeze_1_name}/output_0",
            f"{unsqueeze_2_name}/output_0",
            f"/model/constants/INT64/[{self.num_attn_heads // self.num_kv_heads}]",
            f"{unsqueeze_3_name}/output_0",
            f"{unsqueeze_4_name}/output_0",
        ]
        self.make_concat(concat_2_name, concat_2_inputs, dtype=ir.DataType.INT64, shape=[5], axis=0)

        mul_1_name = f"{basename}/Mul_1"
        mul_1_inputs = [
            f"{unsqueeze_2_name}/output_0",
            f"/model/constants/INT64/{self.num_attn_heads // self.num_kv_heads}",
        ]
        self.make_mul(mul_1_name, mul_1_inputs, dtype=ir.DataType.INT64, shape=None)
        concat_3_name = f"{basename}/Concat_3"
        concat_3_inputs = [
            f"{unsqueeze_1_name}/output_0",
            f"{mul_1_name}/output_0",
            f"{unsqueeze_3_name}/output_0",
            f"{unsqueeze_4_name}/output_0",
        ]
        self.make_concat(concat_3_name, concat_3_inputs, dtype=ir.DataType.INT64, shape=[4], axis=0)

        # Make the subgraph that follows the initial subgraph
        #
        #                               Mul ---> Equal
        #                              /              \
        # Reshape --> Shape --> ConstantOfShape --> Where
        #    |                                        |
        #    +----------------------------------------+
        reshape_2_name = f"{basename}/Reshape_2"
        reshape_2_inputs = [f"{concat_2_name}/output_0", "/model/constants/INT64/[-1]"]
        self.make_reshape(reshape_2_name, reshape_2_inputs, dtype=ir.DataType.INT64, shape=None)
        shape_2_name = f"{basename}/Shape_2"
        self.make_shape(shape_2_name, f"{reshape_2_name}/output_0", shape=[1])
        constant_shape_name = f"{basename}/ConstantOfShape"
        constant_shape_value = ir.tensor([1], dtype=ir.DataType.INT64)
        self.make_constant_of_shape(
            constant_shape_name,
            f"{shape_2_name}/output_0",
            value=constant_shape_value,
            dtype=ir.DataType.INT64,
            shape=[5],
        )
        mul_2_name = f"{basename}/Mul"
        mul_2_inputs = [f"{constant_shape_name}/output_0", "/model/constants/INT64/-1"]
        self.make_mul(mul_2_name, mul_2_inputs, dtype=ir.DataType.INT64, shape=[5])
        equal_name = f"{basename}/Equal"
        equal_inputs = [f"{reshape_2_name}/output_0", f"{mul_2_name}/output_0"]
        self.make_equal(equal_name, equal_inputs, shape=[5])
        where_name = f"{basename}/Where"
        where_inputs = [f"{equal_name}/output_0", f"{constant_shape_name}/output_0", f"{reshape_2_name}/output_0"]
        self.make_where(where_name, where_inputs, dtype=ir.DataType.INT64, shape=[5])

        # Make the final nodes
        #
        # Where (from above)  Concat (from above)
        #                   \           \
        # Unsqueeze --> Expand --> Reshape --> Transpose --> Reshape
        unsqueeze_5_name = f"{basename}/Unsqueeze_5"
        unsqueeze_5_inputs = [present_kv, "/model/constants/INT64/[2]"]
        self.make_unsqueeze(
            unsqueeze_5_name,
            unsqueeze_5_inputs,
            dtype=self.io_dtype,
            shape=["batch_size", self.num_kv_heads, 1, "sequence_length", self.head_size],
        )
        expand_name = f"{basename}/Expand"
        expand_inputs = [f"{unsqueeze_5_name}/output_0", f"{where_name}/output_0"]
        self.make_expand(
            expand_name,
            expand_inputs,
            dtype=self.io_dtype,
            shape=[
                "batch_size",
                self.num_kv_heads,
                self.num_attn_heads // self.num_kv_heads,
                "sequence_length",
                self.head_size,
            ],
        )
        reshape_3_name = f"{basename}/Reshape_3"
        reshape_3_inputs = [f"{expand_name}/output_0", f"{concat_3_name}/output_0"]
        self.make_reshape(
            reshape_3_name,
            reshape_3_inputs,
            dtype=self.io_dtype,
            shape=["batch_size", self.num_attn_heads, "sequence_length", self.head_size],
        )
        transpose_2_name = f"{basename}/Transpose_2"
        transpose_2_input = f"{reshape_3_name}/output_0"
        self.make_transpose(
            transpose_2_name,
            transpose_2_input,
            dtype=self.io_dtype,
            shape=["batch_size", "sequence_length", self.num_attn_heads, self.head_size],
            perm=[0, 2, 1, 3],
        )
        reshape_4_name = f"{basename}/Reshape_4"
        reshape_4_inputs = [
            f"{transpose_2_name}/output_0",
            f"/model/constants/INT64/[0, 0, {self.q_size}]",
        ]
        self.make_reshape(
            reshape_4_name,
            reshape_4_inputs,
            dtype=self.io_dtype,
            shape=["batch_size", "sequence_length", self.q_size],
        )

        input_to_attention = f"{reshape_4_name}/output_0"
        return input_to_attention

    def make_attention_op(self, name, **kwargs):
        op_type = self.attention_attrs["op_type"]

        if op_type == "Attention":
            self.make_packed_attention(
                name,
                **kwargs
            )
        elif op_type == "MultiHeadAttention":
            self.make_multi_head_attention(
                name,
                add_qk=f"{self.mask_attrs['mask_name']}/output_0" if self.mask_attrs["mask_name"] != "" else "",
                **kwargs
            )
        elif op_type == "GroupQueryAttention":
            self.make_group_query_attention(
                name,
                seqlens_k=f"{self.mask_attrs['seqlens_k']}/output_0",
                total_seq_len=f"{self.mask_attrs['total_seq_len']}/output_0",
                **kwargs,
            )
        elif op_type == "SparseAttention":
            self.make_sparse_attention(
                name,
                block_row_indices=self.mask_attrs["block_row_indices"],
                block_col_indices=self.mask_attrs["block_col_indices"],
                key_total_seq_lens=f"{self.mask_attrs['key_total_seq_lens']}/output_0",
                total_seq_len=f"{self.mask_attrs['total_seq_len']}/output_0",
                **kwargs,
            )
        elif op_type == "PagedAttention":
            # A sliding-window layer is served from a ring of blocks, so it reads the repeating
            # block table instead of the growing one. Both tables have the same column count,
            # because the op indexes them with the token's true position.
            block_table = (
                self.input_names["block_table_windowed"]
                if self.is_windowed_paged_layer(kwargs["layer_id"])
                else self.input_names["block_table"]
            )
            self.make_paged_attention(
                name,
                cumulative_sequence_lengths=self.input_names["cumulative_sequence_lengths"],
                past_sequence_lengths=self.input_names["past_sequence_lengths"],
                block_table=block_table,
                attention_metadata=self.input_names.get("attention_metadata", ""),
                **kwargs,
            )
        else:
            raise NotImplementedError(f"The {op_type} op is not currently supported.")

    def make_packed_attention(self, name, **kwargs):
        inputs = [
            kwargs["root_input"],
            self.attention_attrs["weights"],
            self.attention_attrs["bias"],
            kwargs.get("mask_index", ""),
            kwargs.get("past_key_values", ""),
            kwargs.get("attention_bias", ""),
            kwargs.get("past_sequence_length", ""),
        ]
        output = f"{name}/output_0"
        outputs = [output, kwargs.get("present_key_values", "")]
        self.make_node(
            "Attention",
            inputs=inputs,
            outputs=outputs,
            name=name,
            domain="com.microsoft",
            do_rotary=self.attention_attrs["use_rope_in_attn"],
            mask_filter_value=self.attention_attrs["mask_filter_value"],
            num_heads=self.num_attn_heads,
            past_present_share_buffer=self.past_present_share_buffer,
            qkv_hidden_sizes=[self.head_size * self.num_attn_heads, self.head_size * self.num_kv_heads, self.head_size * self.num_kv_heads],
            rotary_embedding_dim=self.rope_attrs["rotary_embedding_dim"],
            scale=self.attention_attrs["scale"],
            unidirectional=self.attention_attrs["unidirectional"],
        )
        self.make_value(
            output, self.io_dtype, shape=["batch_size", "sequence_length", self.head_size * self.num_attn_heads]
        )

    def make_multi_head_attention(self, name, **kwargs):
        inputs = [
            kwargs["q_path"],
            kwargs["k_path"],
            kwargs["v_path"],
            kwargs.get("bias", ""),
            kwargs.get("attn_mask", ""),
            kwargs.get("add_qk", ""),
            kwargs.get("past_k", ""),
            kwargs.get("past_v", ""),
        ]
        output = f"{name}/output_0"
        outputs = [output, kwargs.get("present_k", ""), kwargs.get("present_v", "")]
        self.make_node(
            "MultiHeadAttention",
            inputs=inputs,
            outputs=outputs,
            name=name,
            domain="com.microsoft",
            num_heads=self.num_attn_heads,
            scale=self.attention_attrs["scale"],
            unidirectional=self.attention_attrs["unidirectional"],
        )
        self.make_value(
            output, self.io_dtype, shape=["batch_size", "sequence_length", self.head_size * self.num_attn_heads]
        )

    def extend_with_optional_inputs(self, inputs, optional_inputs):
        # ONNX lets trailing optional inputs be omitted entirely, so drop the unused ones at the
        # end instead of emitting empty placeholders. Placeholders in the middle are kept because
        # they reserve the position of the later inputs.
        while optional_inputs and not optional_inputs[-1]:
            optional_inputs.pop()
        inputs.extend(optional_inputs)

    def append_tree_parent_ids_input(self, inputs, index):
        """Bind the UBTree tree_parent_ids graph input at the op's schema `index` when it is exported."""
        tree_parent_ids = getattr(self, "input_names", {}).get("tree_parent_ids", "")
        if not tree_parent_ids:
            return
        if len(inputs) > index:
            raise ValueError(f"tree_parent_ids must be input {index}, but {len(inputs)} inputs are already bound.")
        inputs.extend([""] * (index - len(inputs)))
        inputs.append(tree_parent_ids)

    def get_qk_norm_weight_inputs(self, **kwargs):
        # Shared by GroupQueryAttention and PagedAttention: both fuse the Q/K RMSNorm and both
        # require the pair to be provided together.
        q_norm_weight = kwargs.get("q_norm_weight", "")
        k_norm_weight = kwargs.get("k_norm_weight", "")
        if bool(q_norm_weight) != bool(k_norm_weight):
            raise ValueError("q_norm_weight and k_norm_weight must be provided together.")
        return q_norm_weight, k_norm_weight

    def get_kv_cache_scale_inputs(self, **kwargs):
        # Shared by GroupQueryAttention and PagedAttention: returns the per-layer k/v scale
        # initializer names, or empty placeholders when the KV cache is not quantized.
        if self.kv_cache_attrs["quant_scheme"] == "none" or self.kv_cache_attrs["quant_mode"] == "PER_TOKEN_HEAD":
            return "", ""
        layer_id = kwargs.get("layer_id")
        if layer_id is None:
            raise ValueError("layer_id is required for quantized KV cache.")
        return self.get_kv_cache_scale_names(layer_id)

    def get_attention_op_attributes(self, **kwargs):
        # Attributes shared by GroupQueryAttention and PagedAttention. Op-specific attributes
        # (e.g. GQA's `kv_cache_bit_width`) are added by the caller.
        attributes = {
            "num_heads": self.num_attn_heads,
            "kv_num_heads": self.num_kv_heads,
            "scale": self.attention_attrs["scale"],
            "local_window_size": self.window_size,
            "softcap": self.attention_attrs["softcap"],
            "do_rotary": self.attention_attrs["use_rope_in_attn"],
            "rotary_interleaved": self.rope_attrs["interleaved"],
        }
        if kwargs.get("q_norm_weight", ""):
            attributes["qk_norm_epsilon"] = kwargs.get("qk_norm_epsilon", self.attention_attrs["qk_norm_epsilon"])

        if self.kv_cache_attrs["quant_scheme"] != "none":
            attributes["k_quant_type"] = self.kv_cache_attrs["quant_mode"]
            attributes["v_quant_type"] = self.kv_cache_attrs["quant_mode"]

        if (
            self.window_size is not None
            and self.window_size > 0
            and self.uses_windowed_kv_cache()
            and self.ep != "trt-rtx"
        ):
            # The past/present buffers of this layer are window-sized rather than max_length-sized,
            # so the kernel indexes them in cache-relative coordinates and evicts as the window moves.
            attributes["sliding_window_cache"] = 1

        return attributes

    def make_group_query_attention(self, name, **kwargs):
        inputs = [
            kwargs["q_path"],
            kwargs["k_path"],
            kwargs["v_path"],
            kwargs.get("past_k", ""),
            kwargs.get("past_v", ""),
            kwargs.get("seqlens_k", ""),
            kwargs.get("total_seq_len", ""),
            kwargs.get("cos_cache", ""),
            kwargs.get("sin_cache", ""),
            "",  # position_ids
            "",  # attention_bias
            kwargs.get("sinks", ""),
        ]
        q_norm_weight, k_norm_weight = self.get_qk_norm_weight_inputs(**kwargs)
        k_scale_name, v_scale_name = self.get_kv_cache_scale_inputs(**kwargs)

        # Optional trailing inputs of GroupQueryAttention, in schema order:
        #   12: k_scale, 13: v_scale, 14: q_norm_weight, 15: k_norm_weight
        self.extend_with_optional_inputs(
            inputs,
            [
                k_scale_name,
                v_scale_name,
                q_norm_weight,
                k_norm_weight,
            ],
        )

        output = f"{name}/output_0"
        outputs = [output, kwargs.get("present_k", ""), kwargs.get("present_v", "")]
        attributes = self.get_attention_op_attributes(**kwargs)
        if self.kv_cache_attrs["quant_scheme"] != "none":
            attributes["kv_cache_bit_width"] = self.kv_cache_attrs["bit_width"]
        self.make_node(
            "GroupQueryAttention",
            inputs=inputs,
            outputs=outputs,
            name=name,
            domain="com.microsoft",
            **attributes,
        )
        self.make_value(
            output, self.io_dtype, shape=["batch_size", "sequence_length", self.head_size * self.num_attn_heads]
        )

    def make_linear_attention(self, name, **kwargs):
        inputs = [
            kwargs["q_path"],
            kwargs["k_path"],
            kwargs["v_path"],
            kwargs["past_recurrent_state"],
            kwargs["decay"],
            kwargs["beta"],
        ]
        output = f"{name}/output_0"

        self.make_node(
            "LinearAttention",
            inputs=inputs,
            outputs=[output, kwargs["present_recurrent_state"]],
            name=name,
            domain="com.microsoft",
            q_num_heads=kwargs["q_num_heads"],
            kv_num_heads=kwargs["kv_num_heads"],
            update_rule=kwargs.get("update_rule", "gated_delta"),
            scale=kwargs.get("scale", 1.0),
            # state_window=W widens past/present_recurrent_state to [W, B, H_kv, d_k, d_v]: the
            # recurrent states after the last W tokens, right-aligned. Slot W-1 is the state after the
            # final token (i.e. what the unwindowed op produces) and is the only slot the op reads.
            state_window=self.context_length_attrs["state_window"],
        )
        self.make_value(output, self.io_dtype, shape=["batch_size", "sequence_length", self.linear_value_dim])

    def make_gated_delta_net_attributes(self, kwargs):
        """Attribute policy shared by the dense and packed emitters so both layouts stay equivalent."""
        attrs = {
            "update_rule": kwargs.get("update_rule", "gated_delta"),
            "scale": kwargs.get("scale", 0.0),
            "gate_activation": kwargs.get("gate_activation", "none"),
            "beta_activation": kwargs.get("beta_activation", "none"),
            "qk_l2_norm": kwargs.get("qk_l2_norm", 0),
            "chunk_size": kwargs.get("chunk_size", 64),
        }
        if "gate_lower_bound" in kwargs:
            attrs["gate_lower_bound"] = kwargs["gate_lower_bound"]
        return attrs

    def make_gated_delta_net_gates(self, name, kwargs):
        """Cast the decay/beta gates to the float32 the kernel accumulates in."""
        decay_cast = f"{name}/decay_fp32/Cast"
        beta_cast = f"{name}/beta_fp32/Cast"
        decay_shape = kwargs.get("decay_shape", kwargs.get("gate_shape"))
        beta_shape = kwargs.get("beta_shape", kwargs.get("gate_shape"))
        self.make_cast(decay_cast, kwargs["decay"], ir.DataType.FLOAT, decay_shape)
        self.make_cast(beta_cast, kwargs["beta"], ir.DataType.FLOAT, beta_shape)
        return f"{decay_cast}/output_0", f"{beta_cast}/output_0"

    def make_gated_delta_net(self, name, **kwargs):
        """Emit dense GatedDeltaNet with token-major inputs and V-major float32 state."""
        decay, beta = self.make_gated_delta_net_gates(name, kwargs)
        inputs = [
            kwargs["q_path"],
            kwargs["k_path"],
            kwargs["v_path"],
            kwargs.get("cu_seqlens", ""),
            decay,
            beta,
            kwargs["initial_state"],
        ]
        a_log = kwargs.get("a_log", "")
        dt_bias = kwargs.get("dt_bias", "")
        if bool(a_log) != bool(dt_bias):
            raise ValueError("a_log and dt_bias must be set together")
        state_update_capacity = kwargs.get("state_update_capacity", 0)
        if a_log or state_update_capacity:
            inputs.extend([a_log, dt_bias])
        if state_update_capacity:
            inputs.extend(
                [
                    kwargs["state_update_capture_count"],
                    kwargs["state_update_active"],
                ]
            )

        output = f"{name}/output_0"
        final_state = kwargs["final_state"]
        outputs = [output, final_state]
        if state_update_capacity:
            outputs.append(kwargs["state_update_capsule"])
        attributes = self.make_gated_delta_net_attributes(kwargs)
        if state_update_capacity:
            attributes["state_update_capacity"] = state_update_capacity
        self.make_node(
            "GatedDeltaNet",
            inputs=inputs,
            outputs=outputs,
            name=name,
            domain="com.microsoft",
            **attributes,
        )
        self.make_value(output, self.io_dtype, shape=kwargs["output_shape"])
        self.make_value(final_state, ir.DataType.FLOAT, shape=kwargs["state_shape"])
        if state_update_capacity:
            self.make_value(
                kwargs["state_update_capsule"],
                ir.DataType.FLOAT,
                shape=kwargs["state_update_capsule_shape"],
            )

    def make_varlen_gated_delta_net(self, name, **kwargs):
        """Emit packed GatedDeltaNet with optional compact transition capsules."""
        decay, beta = self.make_gated_delta_net_gates(name, kwargs)
        inputs = [
            kwargs["q_path"],
            kwargs["k_path"],
            kwargs["v_path"],
            kwargs["cumulative_sequence_length"],
            decay,
            beta,
            kwargs["past_recurrent_state"],
        ]
        a_log = kwargs.get("a_log", "")
        dt_bias = kwargs.get("dt_bias", "")
        if bool(a_log) != bool(dt_bias):
            raise ValueError("a_log and dt_bias must be set together")
        state_update_capacity = kwargs.get("state_update_capacity", 0)
        if a_log or state_update_capacity:
            inputs.extend([a_log, dt_bias])
        state_update_capture_count = kwargs.get("state_update_capture_count", "")
        state_update_active = kwargs.get("state_update_active", "")
        if bool(state_update_capture_count) != bool(state_update_active):
            raise ValueError("state_update_capture_count and state_update_active must be provided together")
        if state_update_capacity:
            if not state_update_capture_count:
                raise ValueError(
                    "state_update_capture_count and state_update_active are required when state_update_capacity is set"
                )
            inputs.extend([state_update_capture_count, state_update_active])
        if kwargs.get("pending_state_update"):
            if not state_update_capacity:
                raise ValueError("pending_state_update requires state_update_capacity")
            inputs.extend([kwargs["pending_state_update"], kwargs["state_update_pending_count"]])
        self.append_tree_parent_ids_input(inputs, 13)

        output = f"{name}/output_0"
        present_recurrent = kwargs["present_recurrent_state"]
        outputs = [output, present_recurrent]
        if state_update_capacity:
            outputs.append(kwargs["state_update_capsule"])

        attributes = self.make_gated_delta_net_attributes(kwargs)
        if state_update_capacity:
            attributes["state_update_capacity"] = state_update_capacity
        self.make_node(
            "GatedDeltaNet",
            inputs=inputs,
            outputs=outputs,
            name=name,
            domain="com.microsoft",
            **attributes,
        )
        self.make_value(output, self.io_dtype, shape=kwargs["output_shape"])
        self.make_value(present_recurrent, ir.DataType.FLOAT, shape=kwargs["present_recurrent_shape"])
        if state_update_capacity:
            self.make_value(
                kwargs["state_update_capsule"],
                ir.DataType.FLOAT,
                shape=kwargs["state_update_capsule_shape"],
            )

    def make_linear_attention_gate(self, name, a, dt_bias, decay_scale, b, shape):
        decay = f"{name}/output_0"
        beta = f"{name}/output_1"
        self.make_node(
            "LinearAttentionGate",
            inputs=[a, dt_bias, decay_scale, b],
            outputs=[decay, beta],
            name=name,
            domain="com.microsoft",
        )
        self.make_value(decay, self.io_dtype, shape=shape)
        self.make_value(beta, self.io_dtype, shape=shape)

    def make_sparse_attention(self, name, **kwargs):
        inputs = [
            kwargs["q_path"],
            kwargs["k_path"],
            kwargs["v_path"],
            kwargs.get("past_k"),
            kwargs.get("past_v"),
            kwargs.get("block_row_indices"),
            kwargs.get("block_col_indices"),
            kwargs.get("total_seq_len"),
            kwargs.get("key_total_seq_lens"),
            kwargs.get("cos_cache", ""),
            kwargs.get("sin_cache", ""),
        ]
        output = f"{name}/output_0"
        outputs = [output, kwargs.get("present_k", ""), kwargs.get("present_v", "")]
        self.make_node(
            "SparseAttention",
            inputs=inputs,
            outputs=outputs,
            name=name,
            domain="com.microsoft",
            num_heads=self.num_attn_heads,
            kv_num_heads=self.num_kv_heads,
            scale=self.attention_attrs["scale"],
            sparse_block_size=self.attention_attrs["block_sparse"]["sparse_block_size"],
            do_rotary=self.attention_attrs["use_rope_in_attn"],
            rotary_interleaved=self.rope_attrs["interleaved"],
        )

    def make_paged_attention(self, name, **kwargs):
        inputs = [
            kwargs["q_path"],
            kwargs["k_path"],
            kwargs["v_path"],
            kwargs.get("past_k", ""),
            kwargs.get("past_v", ""),
            kwargs["cumulative_sequence_lengths"],
            kwargs["past_sequence_lengths"],
            kwargs["block_table"],
            kwargs.get("cos_cache", ""),
            kwargs.get("sin_cache", ""),
        ]

        q_norm_weight, k_norm_weight = self.get_qk_norm_weight_inputs(**kwargs)
        k_scale_name, v_scale_name = self.get_kv_cache_scale_inputs(**kwargs)

        # Optional trailing inputs of PagedAttention, in schema order:
        #   10: slot_mapping, 11: head_sink, 12: q_norm_weight, 13: k_norm_weight, 14: k_scale, 15: v_scale,
        #   16: attention_metadata
        # The scheduler-provided slot_mapping is not used here; slots are derived from
        # past_seqlens / cumulative_sequence_length / block_table by the op.
        # attention_metadata carries [max_query_len_bound, max_kv_len_bound, max_kv_len_lower_bound]
        # in CPU memory so the op can select a backend and size its launch without a device-to-host
        # readback of the sequence lengths. Feeding it is what removes the per-node stream
        # synchronization on the decode path.
        self.extend_with_optional_inputs(
            inputs,
            [
                "",  # slot_mapping
                kwargs.get("sinks", ""),  # head_sink
                q_norm_weight,
                k_norm_weight,
                k_scale_name,
                v_scale_name,
                kwargs.get("attention_metadata", ""),
            ],
        )

        output = f"{name}/output_0"
        outputs = [output, kwargs.get("present_k", ""), kwargs.get("present_v", "")]
        # PagedAttention derives the cache element type from the tensor itself, so unlike
        # GroupQueryAttention it has no `kv_cache_bit_width` attribute.
        attributes = self.get_attention_op_attributes(**kwargs)
        if self.ep == "amdgpu":
            separate = bool(inputs[1] or inputs[2])
            if (
                self.head_size != (256 if separate else 64)
                or not 0 < self.num_kv_heads <= self.num_attn_heads <= 65535
                or self.num_attn_heads % self.num_kv_heads != 0
                or attributes["local_window_size"] not in (None, -1)
                or bool(attributes["do_rotary"]) == separate
                or attributes["rotary_interleaved"]
                or kwargs.get("sinks")
                or q_norm_weight
                or k_norm_weight
            ):
                raise NotImplementedError(
                    "AMDGPU HIP PagedAttention export supports optimized Qwen FP16 target layouts only; "
                    "generic HIP FP16 targets, including local-window attention, are outside this exporter scope."
                )
        if self.kv_cache_attrs.get("bit_width", 0) == 4:
            attributes.update(k_cache_dtype="int4", v_cache_dtype="int4")
        rotation = self.kv_cache_attrs.get("rotation", "NONE")
        if rotation != "NONE":
            attributes.update(qk_rotation=rotation, v_rotation=rotation)
        if self.kv_cache_attrs.get("quant_mode") == "PER_TOKEN_HEAD":
            layer_id = kwargs["layer_id"]
            inputs.extend([""] * (17 - len(inputs)))
            inputs.extend(self.input_names[f"past_key_values.{side}_scale"][layer_id] for side in ("key", "value"))
            outputs.extend(self.output_names[f"present.{side}_scale"][layer_id] for side in ("key", "value"))
        self.append_tree_parent_ids_input(inputs, 23)
        self.make_node(
            "PagedAttention",
            inputs=inputs,
            outputs=outputs,
            name=name,
            domain="com.microsoft",
            **attributes,
        )
        self.make_value(output, self.io_dtype, shape=["num_tokens", self.head_size * self.num_attn_heads])

    def make_attention(self, layer_id, attention, root_input, **kwargs):
        # Make nodes for the Attention subgraph
        #
        # MultiHeadAttention example:
        #
        #               root_input
        #              /     |     \
        #       Q_MatMul  K_MatMul  V_MatMul  4D causal mask  past_key  past_value
        #           |        |         |            |            |           |
        #         Q_Add    K_Add     V_Add          +------------+-----------+
        #           |        |         |                         |
        #       Q_Rotary  K_Rotary     |                         |
        #           \        |        /                          |
        #            MultiHeadAttention--------------------------+
        #                    |
        #                O_MatMul
        #                    |
        #                  O_Add
        #
        # GroupQueryAttention example:
        #
        #               root_input
        #              /     |     \
        #       Q_MatMul  K_MatMul  V_MatMul  seqlens_k  total_seq_len  past_key  past_value
        #           |        |         |          |            |           |          |
        #         Q_Add    K_Add     V_Add        +------------+-----------+----------+
        #           |        |         |                       |
        #       Q_Rotary  K_Rotary     |                       |
        #           \        |        /                        |
        #            GroupQueryAttention-----------------------+
        #                    |
        #                O_MatMul
        #                    |
        #                  O_Add
        #
        # GroupQueryAttention with packed QKV (no Q/K norm) example:
        #
        #                  root_input
        #                       |
        #                  QKV_MatMul                     seqlens_k  total_seq_len  past_key  past_value
        #                       |                            |            |           |          |
        #                  QKV_Add (packed)                  +------------+-----------+----------+
        #                       |                                         |
        #                  Q_Rotary / K_Rotary (in-attn or external)      |
        #                       |                                         |
        #                  GroupQueryAttention----------------------------+
        #                       |
        #                   O_MatMul
        #                       |
        #                     O_Add
        #
        # GroupQueryAttention with packed QKV + Q/K norm example:
        #
        #                  root_input
        #                       |
        #                  QKV_MatMul
        #                       |
        #                  QKV_Add (packed, only if bias exists)
        #                       |
        #                     Split  ->  Q, K, V
        #                  /     |     \
        #             Q_Norm   K_Norm   V             seqlens_k  total_seq_len  past_key  past_value
        #                |       |      |                 |            |           |          |
        #            Q_Rotary  K_Rotary V                 +------------+-----------+----------+
        #                  \     |     /                               |
        #                  GroupQueryAttention-------------------------+
        #                       |
        #                   O_MatMul
        #                       |
        #                     O_Add
        original_window_size = self.window_size
        self.window_size = original_window_size if self.is_local(layer_id) else -1
        try:
            self.make_attention_input_proj(layer_id, attention, root_input, **kwargs)
            self.make_attention_qk_subgraph(layer_id, attention, root_input, **kwargs)
            self.make_attention_output_proj(layer_id, attention, root_input, **kwargs)
        finally:
            self.window_size = original_window_size

    def make_attention_input_proj(self, layer_id, attention, root_input, **kwargs):
        # Unpack attention weights if needed
        self.make_attention_unpacked(layer_id, attention, root_input, **kwargs)

        # Get dtype used for MatMul ops
        q_dtype = getattr(attention.q_proj, "weight", getattr(attention.q_proj, "bits", None))
        k_dtype = getattr(attention.k_proj, "weight", getattr(attention.k_proj, "bits", None))
        v_dtype = getattr(attention.v_proj, "weight", getattr(attention.v_proj, "bits", None))
        qkv_dtype_equal = (
            getattr(q_dtype, "dtype", q_dtype)
            == getattr(k_dtype, "dtype", k_dtype)
            == getattr(v_dtype, "dtype", v_dtype)
        )
        pack_qkv = (
            self.attention_attrs["use_packed_matmul"]
            and qkv_dtype_equal
            and self.is_qkv_projection_packable(layer_id, attention)
        )

        if self.attention_attrs["use_matmul_in_attn"]:
            # Make packed weights initializer
            qkv_basename = f"/model/layers.{layer_id}/attn/qkv_proj"
            self.attention_attrs["weights"] = qkv_basename[1:].replace("/", ".") + ".weight"

            matmul = self.make_packed_matmul_class(attention.q_proj, attention.k_proj, attention.v_proj)
            self.make_initializer(matmul.weight.T, self.attention_attrs["weights"], to=self.io_dtype)

        else:
            # Make MatMul nodes
            if pack_qkv:
                # Combine 3 MatMuls into 1 packed MatMul
                qkv_matmul_basename = f"/model/layers.{layer_id}/attn/qkv_proj/MatMul"
                qkv_matmul_name = self.make_packed_matmul(
                    attention.q_proj, attention.k_proj, attention.v_proj, qkv_matmul_basename, root_input
                )
                self.attention_attrs["q_path"] = f"{qkv_matmul_name}/output_0"
            else:
                q_matmul_basename = f"/model/layers.{layer_id}/attn/q_proj/MatMul"
                q_matmul_name = self.make_matmul(attention.q_proj, q_matmul_basename, root_input)
                self.attention_attrs["q_path"] = f"{q_matmul_name}/output_0"
                k_matmul_basename = f"/model/layers.{layer_id}/attn/k_proj/MatMul"
                k_matmul_name = self.make_matmul(attention.k_proj, k_matmul_basename, root_input)
                self.attention_attrs["k_path"] = f"{k_matmul_name}/output_0"
                v_matmul_basename = f"/model/layers.{layer_id}/attn/v_proj/MatMul"
                v_matmul_name = self.make_matmul(attention.v_proj, v_matmul_basename, root_input)
                self.attention_attrs["v_path"] = f"{v_matmul_name}/output_0"

        # Check which bias values exist
        q_bias_exists = attention.q_proj.bias is not None and torch.count_nonzero(attention.q_proj.bias) > 0
        k_bias_exists = attention.k_proj.bias is not None and torch.count_nonzero(attention.k_proj.bias) > 0
        v_bias_exists = attention.v_proj.bias is not None and torch.count_nonzero(attention.v_proj.bias) > 0
        any_bias_exists = q_bias_exists or k_bias_exists or v_bias_exists

        if self.attention_attrs["use_matmul_in_attn"] and qkv_dtype_equal and any_bias_exists:
            # Combine 3 bias tensors into 1 packed bias tensor
            # Save packed bias tensor as initializer
            qkv_basename = f"/model/layers.{layer_id}/attn/qkv_proj"
            self.attention_attrs["bias"] = qkv_basename[1:].replace("/", ".") + ".bias"

            add = self.make_packed_add_tensor(attention.q_proj.bias, attention.k_proj.bias, attention.v_proj.bias)
            self.make_initializer(add, self.attention_attrs["bias"], to=self.io_dtype)

        else:
            # Make Add nodes (if bias exists)
            if pack_qkv and any_bias_exists:
                # Combine 3 Adds into 1 packed Add
                qkv_add_name = f"/model/layers.{layer_id}/attn/qkv_proj/Add"
                self.make_packed_add(
                    attention.q_proj.bias,
                    attention.k_proj.bias,
                    attention.v_proj.bias,
                    qkv_add_name,
                    root_input=self.attention_attrs["q_path"],
                )
                self.attention_attrs["q_path"] = f"{qkv_add_name}/output_0"
            else:
                if q_bias_exists:
                    q_add_name = f"/model/layers.{layer_id}/attn/q_proj/Add"
                    self.make_add_bias(attention.q_proj.bias, q_add_name, root_input=self.attention_attrs["q_path"])
                    self.attention_attrs["q_path"] = f"{q_add_name}/output_0"
                if k_bias_exists:
                    k_add_name = f"/model/layers.{layer_id}/attn/k_proj/Add"
                    self.make_add_bias(attention.k_proj.bias, k_add_name, root_input=self.attention_attrs["k_path"])
                    self.attention_attrs["k_path"] = f"{k_add_name}/output_0"
                if v_bias_exists:
                    v_add_name = f"/model/layers.{layer_id}/attn/v_proj/Add"
                    self.make_add_bias(attention.v_proj.bias, v_add_name, root_input=self.attention_attrs["v_path"])
                    self.attention_attrs["v_path"] = f"{v_add_name}/output_0"

        # When q_norm/k_norm are present, the packed-QKV path inside GQA cannot be used
        # (norm runs per-head before attention). Split here so downstream sees Q/K/V separately.
        # Placed after the (optional) packed Add so packed bias fusion is preserved.
        if (
            pack_qkv
            and self.attention_attrs["q_norm"]
            and self.attention_attrs["k_norm"]
        ):
            split_name = f"/model/layers.{layer_id}/attn/qkv_proj/Split"
            split_outputs = [f"{split_name}/output_{i}" for i in range(3)]
            # Q can be wider than q_size (e.g. Qwen3.5 packs a per-head output gate into q_proj).
            q_width = getattr(attention.q_proj, "out_features", 0) or attention.q_proj.weight.shape[0]
            self.make_split(
                split_name,
                inputs=[
                    self.attention_attrs["q_path"],
                    f"/model/constants/INT64/[{q_width}, {self.kv_size}, {self.kv_size}]",
                ],
                outputs=split_outputs,
                dtypes=[self.io_dtype] * 3,
                shapes=[
                    self.make_hidden_state_shape(last_dim=q_width),
                    self.make_hidden_state_shape(last_dim=self.kv_size),
                    self.make_hidden_state_shape(last_dim=self.kv_size),
                ],
                axis=-1,
            )
            self.attention_attrs["q_path"] = split_outputs[0]
            self.attention_attrs["k_path"] = split_outputs[1]
            self.attention_attrs["v_path"] = split_outputs[2]

    def is_qkv_projection_packable(self, layer_id, attention):
        # Packing concatenates raw weights, so all three projections must share one weight layout and quantization policy.
        projections = (attention.q_proj, attention.k_proj, attention.v_proj)
        if any(
            getattr(proj, "quant_type", "none") != "none" or getattr(proj, "exclude_from_quantization", False)
            for proj in projections
        ):
            return False

        names = {f"/model/layers.{layer_id}/attn/{name}/MatMul" for name in ("q_proj", "k_proj", "v_proj")}
        if not names.isdisjoint(self.quant_attrs["nodes_to_exclude"]) or not names.isdisjoint(
            self.exact_quant_override_names
        ):
            return False

        q_proj = attention.q_proj
        if not hasattr(q_proj, "qweight"):
            return True
        # The packed weight keeps one g_idx, so GPTQ act-order projections must share their channel mapping.
        return all(
            proj.group_size == q_proj.group_size
            and (proj.g_idx is None) == (q_proj.g_idx is None)
            and (proj.g_idx is None or torch.equal(proj.g_idx, q_proj.g_idx))
            for proj in (attention.k_proj, attention.v_proj)
        )

    def make_attention_qk_norm(self, layer_id, attention):
        # Make Q/K SimplifiedLayerNorm nodes
        if self.attention_attrs["q_norm"] and self.attention_attrs["k_norm"]:
            if self.is_fused_qk_norm_gqa_supported():
                self.make_fused_gqa_qk_norm_inputs(layer_id, attention)
            else:
                self.make_qk_norm(layer_id, attention)

    def get_qk_norm_weight_names(self, layer_id):
        # Convention-based initializer names for the fused GQA Q/K norm weights.
        # Derived from the layer id (like the `sinks` initializer) so callers only need
        # the `q_norm`/`k_norm` booleans instead of separate stored weight-name attributes.
        return (
            f"model.layers.{layer_id}.attn.q_norm.layernorm.weight",
            f"model.layers.{layer_id}.attn.k_norm.layernorm.weight",
        )

    def make_fused_gqa_qk_norm_inputs(self, layer_id, attention):
        q_weight_name, k_weight_name = self.get_qk_norm_weight_names(layer_id)
        self.make_initializer(
            attention.q_norm.weight + self.layernorm_attrs["add_offset"], q_weight_name, to=self.io_dtype
        )
        self.make_initializer(
            attention.k_norm.weight + self.layernorm_attrs["add_offset"], k_weight_name, to=self.io_dtype
        )

    def make_attention_qk_rope(self, layer_id, **kwargs):
        # Make RotaryEmbedding nodes; returns (cos_cache_name, sin_cache_name)
        cos_cache_name, sin_cache_name = "", ""
        if self.attention_attrs["rope"]:
            if self.attention_attrs["use_rope_in_attn"]:
                cos_cache_name, sin_cache_name = self.make_rotary_embedding_caches()
            else:
                q_rotary_name = f"/model/layers.{layer_id}/attn/q_rotary/{self.rope_attrs['op_type']}"
                self.make_rotary_embedding_op(
                    q_rotary_name,
                    root_input=self.attention_attrs["q_path"],
                    position_ids=kwargs.get("position_ids", self.input_names["position_ids"]),
                )
                self.attention_attrs["q_path"] = f"{q_rotary_name}/output_0"
                k_rotary_name = f"/model/layers.{layer_id}/attn/k_rotary/{self.rope_attrs['op_type']}"
                self.make_rotary_embedding_op(
                    k_rotary_name,
                    root_input=self.attention_attrs["k_path"],
                    position_ids=kwargs.get("position_ids", self.input_names["position_ids"]),
                )
                self.attention_attrs["k_path"] = f"{k_rotary_name}/output_0"
        return cos_cache_name, sin_cache_name

    def make_attention_qk_rope_and_norm(self, layer_id, attention, **kwargs):
        # Base order: norm first, then RoPE
        self.make_attention_qk_norm(layer_id, attention)
        return self.make_attention_qk_rope(layer_id, **kwargs)

    def make_attention_qk_subgraph(self, layer_id, attention, root_input, **kwargs):
        cos_cache_name, sin_cache_name = self.make_attention_qk_rope_and_norm(layer_id, attention, **kwargs)

        # Get key-value cache names if they exist
        (past_k, past_v, present_k, present_v) = self.make_key_value_cache_names(layer_id)

        # Make repeat KV nodes (Note: `repeat_kv` needs to be kept since GroupQueryAttention isn't supported for FP32 CUDA)
        if self.num_attn_heads != self.num_kv_heads and self.attention_attrs["op_type"] == "MultiHeadAttention":
            self.attention_attrs["k_path"] = self.make_repeat_kv(
                layer_id, root_input=self.attention_attrs["k_path"], past_kv=past_k, present_kv=present_k
            )
            self.attention_attrs["v_path"] = self.make_repeat_kv(
                layer_id, root_input=self.attention_attrs["v_path"], past_kv=past_v, present_kv=present_v
            )
            past_k, past_v, present_k, present_v = "", "", "", ""

        # Make sinks input
        sinks_name = ""
        if self.attention_attrs["sinks"]:
            sinks_name = f"model.layers.{layer_id}.attn.sinks"
            self.make_initializer(attention.sinks, sinks_name, to=self.io_dtype)

        # Fused GQA QK-norm weights are convention-named (like `sinks`) and are only fed to
        # GroupQueryAttention when the fused path is active. Otherwise `make_qk_norm` emits
        # separate SimplifiedLayerNorm nodes and no norm weights are passed into the op.
        q_norm_weight = k_norm_weight = ""
        if (
            self.attention_attrs["q_norm"]
            and self.attention_attrs["k_norm"]
            and self.is_fused_qk_norm_gqa_supported()
        ):
            q_norm_weight, k_norm_weight = self.get_qk_norm_weight_names(layer_id)

        # Make attention node (e.g. MultiHeadAttention, GroupQueryAttention, etc.)
        attn_name = f"/model/layers.{layer_id}/attn/{self.attention_attrs['op_type']}"
        self.make_attention_op(
            attn_name,
            layer_id=layer_id,
            root_input=root_input,
            q_path=self.attention_attrs["q_path"],
            k_path=self.attention_attrs["k_path"],
            v_path=self.attention_attrs["v_path"],
            past_k=past_k,
            past_v=past_v,
            present_k=present_k,
            present_v=present_v,
            cos_cache=cos_cache_name,
            sin_cache=sin_cache_name,
            sinks=sinks_name,
            q_norm_weight=q_norm_weight,
            k_norm_weight=k_norm_weight,
            qk_norm_epsilon=self.attention_attrs["qk_norm_epsilon"],
            **kwargs,
        )
        self.attention_attrs["o_path"] = f"{attn_name}/output_0"

    def make_attention_output_proj(self, layer_id, attention, root_input, **kwargs):
        # Make MatMul node (output projection weight node)
        o_proj = (
            "o_proj" if hasattr(attention, "o_proj")
            else "out_proj" if hasattr(attention, "out_proj")
            else "dense"
        )
        o_matmul_basename = f"/model/layers.{layer_id}/attn/o_proj/MatMul"
        o_weight = getattr(attention, o_proj)
        o_matmul_name = self.make_matmul(o_weight, o_matmul_basename, root_input=self.attention_attrs["o_path"])

        # Make Add node (output projection bias node if bias exists)
        o_bias_exists = getattr(attention, o_proj).bias is not None
        if o_bias_exists:
            o_add_name = f"/model/layers.{layer_id}/attn/o_proj/Add"
            o_bias = getattr(attention, o_proj).bias
            self.make_add_bias(o_bias, o_add_name, root_input=f"{o_matmul_name}/output_0")

        # Assign output 0 of previous output node as skip input to next SkipLayerNorm
        self.layernorm_attrs["skip_input"] = f"{o_matmul_name if not o_bias_exists else o_add_name}/output_0"

    def make_attention_unpacked(self, layer_id, attention, root_input, **kwargs):
        qkv_linear = getattr(attention, "qkv_proj", None) or getattr(attention, "query_key_value", None)
        if qkv_linear is None:
            # Return early if there's nothing to unpack
            return

        if hasattr(qkv_linear, "base_layer"):
            # For LoRA packed `MatMul`
            self.make_attention_unpacked_lora(layer_id, attention, qkv_linear, root_input, **kwargs)
        else:
            # For regular packed `MatMul`
            self.make_attention_unpacked_regular(layer_id, attention, qkv_linear, root_input, **kwargs)

        # Delete original packed weights
        del qkv_linear

    def make_attention_unpacked_lora(self, layer_id, attention, qkv_linear, root_input, **kwargs):
        from peft.tuners.lora.layer import LoraLayer

        q_size = self.q_size
        kv_size = self.kv_size

        # Create Q/K/V base layers
        q_proj = torch.nn.Linear(in_features=q_size, out_features=q_size)
        q_proj.weight = torch.nn.Parameter(qkv_linear.weight[:q_size, :], requires_grad=False)
        q_proj.bias = (
            None if qkv_linear.bias is None else torch.nn.Parameter(qkv_linear.bias[:q_size], requires_grad=False)
        )

        k_proj = torch.nn.Linear(in_features=q_size, out_features=kv_size)
        k_proj.weight = torch.nn.Parameter(qkv_linear.weight[q_size : q_size + kv_size, :], requires_grad=False)
        k_proj.bias = (
            None
            if qkv_linear.bias is None
            else torch.nn.Parameter(qkv_linear.bias[q_size : q_size + kv_size], requires_grad=False)
        )

        v_proj = torch.nn.Linear(in_features=q_size, out_features=kv_size)
        v_proj.weight = torch.nn.Parameter(qkv_linear.weight[q_size + kv_size :, :], requires_grad=False)
        v_proj.bias = (
            None
            if qkv_linear.bias is None
            else torch.nn.Parameter(qkv_linear.bias[q_size + kv_size :], requires_grad=False)
        )

        # Create Q/K/V lora_B layers
        lora_B = qkv_linear.lora_B.default

        q_lora_B = torch.nn.Linear(in_features=q_size, out_features=q_size)
        q_lora_B.weight = torch.nn.Parameter(lora_B.weight[:q_size, :], requires_grad=False)
        q_lora_B.bias = None if lora_B.bias is None else torch.nn.Parameter(lora_B.bias[:q_size], requires_grad=False)

        k_lora_B = torch.nn.Linear(in_features=q_size, out_features=kv_size)
        k_lora_B.weight = torch.nn.Parameter(lora_B.weight[q_size : q_size + kv_size, :], requires_grad=False)
        k_lora_B.bias = (
            None
            if lora_B.bias is None
            else torch.nn.Parameter(lora_B.bias[q_size : q_size + kv_size], requires_grad=False)
        )

        v_lora_B = torch.nn.Linear(in_features=q_size, out_features=kv_size)
        v_lora_B.weight = torch.nn.Parameter(lora_B.weight[q_size + kv_size :, :], requires_grad=False)
        v_lora_B.bias = (
            None if lora_B.bias is None else torch.nn.Parameter(lora_B.bias[q_size + kv_size :], requires_grad=False)
        )

        # Create Q/K/V LoRA layers
        attention.q_proj = LoraLayer(q_proj)
        attention.q_proj.lora_A.default = qkv_linear.lora_A.default
        attention.q_proj.lora_B.default = q_lora_B
        attention.q_proj.scaling = qkv_linear.scaling

        attention.k_proj = LoraLayer(k_proj)
        attention.k_proj.lora_A.default = qkv_linear.lora_A.default
        attention.k_proj.lora_B.default = k_lora_B
        attention.k_proj.scaling = qkv_linear.scaling

        attention.v_proj = LoraLayer(v_proj)
        attention.v_proj.lora_A.default = qkv_linear.lora_A.default
        attention.v_proj.lora_B.default = v_lora_B
        attention.v_proj.scaling = qkv_linear.scaling

    def make_attention_unpacked_regular(self, layer_id, attention, qkv_linear, root_input, **kwargs):
        q_size = self.q_size
        kv_size = self.kv_size

        attention.q_proj = torch.nn.Linear(in_features=q_size, out_features=q_size)
        attention.q_proj.weight = torch.nn.Parameter(qkv_linear.weight[:q_size, :], requires_grad=False)
        attention.q_proj.bias = (
            None if qkv_linear.bias is None else torch.nn.Parameter(qkv_linear.bias[:q_size], requires_grad=False)
        )

        attention.k_proj = torch.nn.Linear(in_features=q_size, out_features=kv_size)
        attention.k_proj.weight = torch.nn.Parameter(
            qkv_linear.weight[q_size : q_size + kv_size, :], requires_grad=False
        )
        attention.k_proj.bias = (
            None
            if qkv_linear.bias is None
            else torch.nn.Parameter(qkv_linear.bias[q_size : q_size + kv_size], requires_grad=False)
        )

        attention.v_proj = torch.nn.Linear(in_features=q_size, out_features=kv_size)
        attention.v_proj.weight = torch.nn.Parameter(qkv_linear.weight[q_size + kv_size :, :], requires_grad=False)
        attention.v_proj.bias = (
            None
            if qkv_linear.bias is None
            else torch.nn.Parameter(qkv_linear.bias[q_size + kv_size :], requires_grad=False)
        )

    def make_mlp(self, layer_id, mlp, root_input):
        # Unpack MLP weights if needed
        self.make_mlp_unpacked(layer_id, mlp, root_input)

        if self.mlp_attrs["use_proj"]:
            self.make_mlp_proj(layer_id, mlp, root_input)
        elif self.mlp_attrs["use_fc"]:
            self.make_mlp_fc(layer_id, mlp, root_input)
        else:
            raise NotImplementedError("The MLP layer type is not set.")

        self.layernorm_attrs["skip_input"] = self.mlp_attrs["output_0"]

    def make_mlp_unpacked(self, layer_id, mlp, root_input):
        gate_up_linear = getattr(mlp, "gate_up_proj", None) or getattr(mlp, "dense_h_to_4h", None)
        if gate_up_linear is None:
            # Return early if there's nothing to unpack
            return

        if hasattr(gate_up_linear, "base_layer"):
            # For LoRA packed `MatMul`
            self.make_mlp_unpacked_lora(layer_id, mlp, gate_up_linear, root_input)
        else:
            # For regular packed `MatMul`
            self.make_mlp_unpacked_regular(layer_id, mlp, gate_up_linear, root_input)

        # Delete original packed weights
        del gate_up_linear

    def make_mlp_unpacked_lora(self, layer_id, mlp, gate_up_linear, root_input):
        from peft.tuners.lora.layer import LoraLayer

        # Create GateProj/UpProj base layers
        gate_proj = torch.nn.Linear(in_features=self.hidden_size, out_features=self.intermediate_size)
        gate_proj.weight = torch.nn.Parameter(gate_up_linear.weight[: self.intermediate_size, :], requires_grad=False)
        gate_proj.bias = (
            None
            if gate_up_linear.bias is None
            else torch.nn.Parameter(gate_up_linear.bias[: self.intermediate_size], requires_grad=False)
        )

        up_proj = torch.nn.Linear(in_features=self.hidden_size, out_features=self.intermediate_size)
        up_proj.weight = torch.nn.Parameter(gate_up_linear.weight[self.intermediate_size :, :], requires_grad=False)
        up_proj.bias = (
            None
            if gate_up_linear.bias is None
            else torch.nn.Parameter(gate_up_linear.bias[self.intermediate_size :], requires_grad=False)
        )

        # Create GateProj/UpProj lora_B layers
        lora_B = gate_up_linear.lora_B.default

        gate_proj_lora_B = torch.nn.Linear(in_features=self.hidden_size, out_features=self.intermediate_size)
        gate_proj_lora_B.weight = torch.nn.Parameter(lora_B.weight[: self.intermediate_size, :], requires_grad=False)
        gate_proj_lora_B.bias = (
            None
            if lora_B.bias is None
            else torch.nn.Parameter(lora_B.bias[: self.intermediate_size], requires_grad=False)
        )

        up_proj_lora_B = torch.nn.Linear(in_features=self.hidden_size, out_features=self.intermediate_size)
        up_proj_lora_B.weight = torch.nn.Parameter(lora_B.weight[self.intermediate_size :, :], requires_grad=False)
        up_proj_lora_B.bias = (
            None
            if lora_B.bias is None
            else torch.nn.Parameter(lora_B.bias[self.intermediate_size :], requires_grad=False)
        )

        # Create GateProj/UpProj LoRA layers
        mlp.gate_proj = LoraLayer(gate_proj)
        mlp.gate_proj.lora_A.default = gate_up_linear.lora_A.default
        mlp.gate_proj.lora_B.default = gate_proj_lora_B
        mlp.gate_proj.scaling = gate_up_linear.scaling

        mlp.up_proj = LoraLayer(up_proj)
        mlp.up_proj.lora_A.default = gate_up_linear.lora_A.default
        mlp.up_proj.lora_B.default = up_proj_lora_B
        mlp.up_proj.scaling = gate_up_linear.scaling

    def make_mlp_unpacked_regular(self, layer_id, mlp, gate_up_linear, root_input):
        mlp.gate_proj = torch.nn.Linear(in_features=self.hidden_size, out_features=self.intermediate_size)
        mlp.gate_proj.weight = torch.nn.Parameter(
            gate_up_linear.weight[: self.intermediate_size, :], requires_grad=False
        )
        mlp.gate_proj.bias = (
            None
            if gate_up_linear.bias is None
            else torch.nn.Parameter(gate_up_linear.bias[: self.intermediate_size], requires_grad=False)
        )

        mlp.up_proj = torch.nn.Linear(in_features=self.hidden_size, out_features=self.intermediate_size)
        mlp.up_proj.weight = torch.nn.Parameter(gate_up_linear.weight[self.intermediate_size :, :])
        mlp.up_proj.bias = (
            None
            if gate_up_linear.bias is None
            else torch.nn.Parameter(gate_up_linear.bias[self.intermediate_size :], requires_grad=False)
        )

    def make_mlp_proj(self, layer_id, mlp, root_input):
        # Make nodes for the MLP subgraph
        #
        #            root_input
        #           /          \
        #          /            \
        #   UpProjMatMul    GateProjMatMul
        #         |              |
        #     UpProjAdd     GateProjAdd
        #          \             |
        #           \         ActFunc
        #            \       /
        #             \     /
        #              \   /
        #               Mul
        #                |
        #          DownProjMatMul
        #                |
        #           DownProjAdd

        basename = f"/model/layers.{layer_id}/mlp"

        # Check if Add nodes need to be made (if bias exists)
        gate_bias_exists = mlp.gate_proj.bias is not None and torch.count_nonzero(mlp.gate_proj.bias) > 0
        up_bias_exists = mlp.up_proj.bias is not None and torch.count_nonzero(mlp.up_proj.bias) > 0
        down_bias_exists = mlp.down_proj.bias is not None and torch.count_nonzero(mlp.down_proj.bias) > 0

        # Make Gate proj nodes
        gate_matmul_basename = f"{basename}/gate_proj/MatMul"
        gate_matmul_name = self.make_matmul(mlp.gate_proj, gate_matmul_basename, root_input)
        gate_name = gate_matmul_name
        if gate_bias_exists:
            gate_add_name = f"{basename}/gate_proj/Add"
            self.make_add_bias(mlp.gate_proj.bias, gate_add_name, root_input=f"{gate_name}/output_0")
            gate_name = gate_add_name

        # Make Up proj nodes
        up_matmul_basename = f"{basename}/up_proj/MatMul"
        up_matmul_name = self.make_matmul(mlp.up_proj, up_matmul_basename, root_input)
        up_name = up_matmul_name
        if up_bias_exists:
            up_add_name = f"{basename}/up_proj/Add"
            self.make_add_bias(mlp.up_proj.bias, up_add_name, root_input=f"{up_name}/output_0")
            up_name = up_add_name

        self.make_mlp_proj_fused(layer_id, gate_matmul_name, up_matmul_name)

        # Make activation node(s)
        act_fn_name = self.make_activation(layer_id, root_input=f"{gate_name}/output_0")

        # Make Mul node after activation
        mul_name = f"{basename}/Mul"
        mul_inputs = [f"{act_fn_name}/output_0", f"{up_name}/output_0"]
        self.make_mul(
            mul_name,
            mul_inputs,
            dtype=self.io_dtype,
            shape=self.make_hidden_state_shape(last_dim=self.intermediate_size),
        )

        # Make output MatMul node
        down_matmul_basename = f"{basename}/down_proj/MatMul"
        down_matmul_name = self.make_matmul(mlp.down_proj, down_matmul_basename, f"{mul_name}/output_0")
        down_name = down_matmul_name
        if down_bias_exists:
            down_add_name = f"{basename}/down_proj/Add"
            self.make_add_bias(mlp.down_proj.bias, down_add_name, root_input=f"{down_name}/output_0")
            down_name = down_add_name

        self.mlp_attrs["output_0"] = f"{down_name}/output_0"

    def make_mlp_proj_fused(self, layer_id, gate_name, up_name):
        """Combine compatible emitted projections, leaving their biases and policies intact."""
        names = [f"/model/layers.{layer_id}/mlp/{kind}_proj/MatMul" for kind in ("gate", "up")]
        if any(name in getattr(self, "exact_quant_override_names", ()) for name in (*names, gate_name, up_name)):
            return
        placement = getattr(self, "int4_customized_weight_config", {})
        if placement.get(names[0]) != placement.get(names[1]):
            return
        basename = f"/model/layers.{layer_id}/mlp"
        fused_name = f"{basename}/gate_up_proj/MatMul"
        policy = placement.get(names[0])
        fused_policy = placement.get(fused_name)
        if policy is not None and fused_policy is not None and fused_policy != policy:
            return
        policy = policy if policy is not None else fused_policy
        excluded = getattr(self, "quant_attrs", {}).get("nodes_to_exclude", ())
        exclusions = [
            name in excluded or actual in excluded for name, actual in zip(names, (gate_name, up_name), strict=True)
        ]
        if exclusions[0] != exclusions[1]:
            return

        gate = self.values[f"{gate_name}/output_0"].producer()
        up = self.values[f"{up_name}/output_0"].producer()
        if gate.op_type != up.op_type or gate.domain != up.domain or gate.inputs[0] is not up.inputs[0]:
            return
        if (gate.domain, gate.op_type) not in (
            ("", "MatMul"),
            ("com.microsoft", "MatMulNBits"),
            ("com.microsoft", "MatMulBlockQuantizedFp8Weight"),
        ):
            return
        if gate.attributes != up.attributes or len(gate.inputs) != len(up.inputs):
            return
        nbits = gate.op_type == "MatMulNBits"
        fp8_block = gate.op_type == "MatMulBlockQuantizedFp8Weight"
        if nbits and (
            len(gate.inputs) > 5
            or gate.attributes["N"].as_int() != self.intermediate_size
            or ("weight_prepacked" in gate.attributes and gate.attributes["weight_prepacked"].as_int() != 0)
        ):
            return
        if fp8_block and len(gate.inputs) > 4:
            return
        # MatMulNBits and MatMulBlockQuantizedFp8Weight initializers are output-channel major; g_idx/input_scale are shared.
        packed_inputs = 4 if nbits else (3 if fp8_block else 2)
        tensors = []
        for index, (left, right) in enumerate(zip(gate.inputs[1:], up.inputs[1:], strict=True), 1):
            if left is None or right is None or left.const_value is None or right.const_value is None:
                return
            if left.dtype != right.dtype or left.shape != right.shape:
                return
            if index >= packed_inputs:
                if not np.array_equal(left.const_value.numpy(), right.const_value.numpy()):
                    return
                tensors.append(None)
                continue
            axis = 0 if (nbits or fp8_block) else 1
            if len(left.shape) <= axis:
                return
            if not (nbits or fp8_block) and (len(left.shape) != 2 or left.shape[1] != self.intermediate_size):
                return
            if (nbits or fp8_block) and left.shape[0] != self.intermediate_size:
                return
            tensors.append((axis, left, right))

        if nbits:
            fused_name += "NBits"
        elif fp8_block:
            fused_name += "Fp8"
        inputs = [gate.inputs[0].name]
        for index, tensor in enumerate(tensors, 1):
            if tensor is None:
                inputs.append(gate.inputs[index].name)
            else:
                axis, left, right = tensor
                name = f"{fused_name[1:].replace('/', '.')}.input_{index}"
                if self.ep == "mlx" and not nbits and not fp8_block and left.dtype != ir.DataType.FLOAT8E4M3FN:
                    shape = list(left.shape)
                    shape[axis] += right.shape[axis]

                    def concatenate(lhs=left.const_value, rhs=right.const_value, dim=axis):
                        return ir.tensor(np.concatenate((lhs.numpy(), rhs.numpy()), axis=dim))

                    self.make_initializer(ir.LazyTensor(concatenate, left.dtype, ir.Shape(shape), name=name), name)
                else:
                    arr = np.concatenate((left.const_value.numpy(), right.const_value.numpy()), axis=axis)
                    if left.dtype == ir.DataType.FLOAT8E4M3FN:
                        self.make_initializer(
                            torch.from_numpy(arr.view(np.uint8)).view(torch.float8_e4m3fn),
                            name,
                            to=ir.DataType.FLOAT8E4M3FN,
                        )
                    else:
                        self.make_initializer(arr, name)
                inputs.append(name)
        attributes = {name: attribute.value for name, attribute in gate.attributes.items()}
        if nbits:
            attributes["N"] *= 2
        self.make_node(
            gate.op_type, inputs, [f"{fused_name}/output_0"], name=fused_name, domain=gate.domain, **attributes
        )
        self.make_value(
            f"{fused_name}/output_0",
            self.io_dtype,
            self.make_hidden_state_shape(last_dim=2 * self.intermediate_size),
        )
        split_outputs = [f"{basename}/gate_up_proj/Split/output_{i}" for i in range(2)]
        self.make_split(
            f"{basename}/gate_up_proj/Split",
            [f"{fused_name}/output_0"],
            split_outputs,
            [self.io_dtype, self.io_dtype],
            [self.make_hidden_state_shape(last_dim=self.intermediate_size)] * 2,
            num_outputs=2,
        )
        fused = self.values[f"{fused_name}/output_0"].producer()
        split = self.values[split_outputs[0]].producer()
        graph = self.model.graph
        graph.remove([fused, split])
        old_inputs = [*gate.inputs[1:], *up.inputs[1:]]
        old_outputs = [gate.outputs[0], up.outputs[0]]
        ir.convenience.replace_nodes_and_values(graph, gate, [gate, up], [fused, split], old_outputs, split.outputs)
        for temporary_name, output in zip(split_outputs, split.outputs, strict=True):
            self.values.pop(temporary_name)
            self.values[output.name] = output
        for value in old_inputs:
            if value is not None and not value.uses() and value.name in graph.initializers:
                graph.initializers.pop(value.name)
                self.values.pop(value.name, None)
        if policy is not None:
            placement[fused_name] = policy
            for name in names:
                placement.pop(name, None)
        if exclusions[0]:
            self.exclude_node_from_quantization(fused_name)

    def make_mlp_fc(self, layer_id, mlp, root_input):
        # Make nodes for the MLP subgraph
        #
        #          root_input
        #              |
        #          FC1_MatMul
        #              |
        #           FC1_Add
        #              |
        #           ActFunc
        #              |
        #          FC2_MatMul
        #              |
        #           FC2_Add

        # Check if Add nodes need to be made (if bias exists)
        fc1_bias_exists = mlp.fc1.bias is not None and torch.count_nonzero(mlp.fc1.bias) > 0
        fc2_bias_exists = mlp.fc2.bias is not None and torch.count_nonzero(mlp.fc2.bias) > 0

        # Make first layer of fully connected nodes (FC1)
        fc1_matmul_basename = f"/model/layers.{layer_id}/mlp/fc1/MatMul"
        fc1_matmul_name = self.make_matmul(mlp.fc1, fc1_matmul_basename, root_input)
        fc1_name = fc1_matmul_name
        if fc1_bias_exists:
            fc1_add_name = f"/model/layers.{layer_id}/mlp/fc1/Add"
            self.make_add_bias(mlp.fc1.bias, fc1_add_name, root_input=f"{fc1_name}/output_0")
            fc1_name = fc1_add_name

        # Make activation function
        act_fn_name = self.make_activation(layer_id, root_input=f"{fc1_name}/output_0")

        # Make second layer of fully connected nodes (FC2)
        fc2_matmul_basename = f"/model/layers.{layer_id}/mlp/fc2/MatMul"
        fc2_matmul_name = self.make_matmul(mlp.fc2, fc2_matmul_basename, root_input=f"{act_fn_name}/output_0")
        fc2_name = fc2_matmul_name
        if fc2_bias_exists:
            fc2_add_name = f"/model/layers.{layer_id}/mlp/fc2/Add"
            self.make_add_bias(mlp.fc2.bias, fc2_add_name, root_input=f"{fc2_name}/output_0")
            fc2_name = fc2_add_name

        self.mlp_attrs["output_0"] = f"{fc2_name}/output_0"

    def make_moe(self, layer_id, moe, root_input):
        self.make_moe_preprocessing(layer_id, moe, root_input)
        self.make_moe_router(layer_id, moe, root_input)
        self.make_moe_subgraph(layer_id, moe, root_input)

    def make_moe_preprocessing(self, layer_id, moe, root_input):
        raise NotImplementedError("MoE weight preprocessing must be implemented by the model class.")

    def make_moe_expert_names(self, layer_id):
        """Initializer names of the packed expert tensors that the MoE/QMoE op consumes.

        Returns a dict with the keys ``gate_up_weight``, ``gate_up_scales``, ``gate_up_bias``,
        ``down_weight``, ``down_scales`` and ``down_bias``. The weight name ends in ``qweight`` for
        QMoE and ``weight`` for MoE.
        """
        weight_type = "qweight" if self.moe_attrs["op_type"] == "QMoE" else "weight"
        names = {}
        for key, proj in (("gate_up", "gate_up_proj"), ("down", "down_proj")):
            prefix = f"model.layers.{layer_id}.moe.experts.{proj}"
            names[f"{key}_weight"] = f"{prefix}.{weight_type}"
            names[f"{key}_scales"] = f"{prefix}.scales"
            names[f"{key}_bias"] = f"{prefix}.bias"
        return names

    def make_interleaved_swiglu_moe_preprocessing(self, layer_id, moe, intermediate_size):
        """Emit the expert initializers for a bias-free SwiGLU MoE layer with fused gate/up experts.

        Hugging Face stores ``[gate | up]`` concatenated along the output axis of ``gate_up_proj``
        ``[E, 2I, H]``; the fused SwiGLU (``swiglu_fusion=1``) wants the rows interleaved
        ``[g0, u0, g1, u1, ...]``. Pre-quantized checkpoints (``gate_up_proj`` is ``None``) already
        carry QMoE-packed tensors and are passed through. The MoE/QMoE op takes the expert biases as
        separate inputs, so zero biases are emitted for the models that have none.
        """
        gate_up_weight = None
        down_weight = None
        if getattr(moe.experts, "gate_up_proj", None) is not None:
            raw_gate_up = moe.experts.gate_up_proj
            half = raw_gate_up.shape[1] // 2
            gate_up_weight = torch.stack([raw_gate_up[:, :half, :], raw_gate_up[:, half:, :]], dim=2).reshape_as(
                raw_gate_up
            )
            down_weight = moe.experts.down_proj
        self.make_moe_expert_initializers(layer_id, moe.experts, gate_up_weight, down_weight)

        names = self.make_moe_expert_names(layer_id)
        num_experts = self.moe_attrs["num_experts"]
        self.make_initializer(torch.zeros(num_experts, 2 * intermediate_size), names["gate_up_bias"], to=self.io_dtype)
        self.make_initializer(torch.zeros(num_experts, self.hidden_size), names["down_bias"], to=self.io_dtype)

    def make_moe_expert_initializers(self, layer_id, experts, gate_up_weight=None, down_weight=None):
        op_type = self.moe_attrs["op_type"]
        names = self.make_moe_expert_names(layer_id)
        gate_up_name = names["gate_up_weight"]
        gate_up_scales_name = names["gate_up_scales"]
        down_name = names["down_weight"]
        down_scales_name = names["down_scales"]

        native_quant_type = getattr(experts, "quant_type", None)
        if native_quant_type is not None:
            if native_quant_type != self.moe_attrs["quant_type"]:
                raise ValueError(
                    f"Checkpoint experts use {native_quant_type}, but QMoE is configured for "
                    f"{self.moe_attrs['quant_type']}."
                )
            self.moe_attrs["block_size"] = experts.block_size
            if native_quant_type == "nvfp4":
                self.moe_attrs["weights_prepacked"] = -1
            if experts.weights_prepacked is not None:
                self.moe_attrs["weights_prepacked"] = experts.weights_prepacked
            self.make_initializer(experts.gate_up_qweight, gate_up_name)
            self.make_initializer(experts.down_qweight, down_name)
            scale_dtype = experts.scale_dtype or self.io_dtype
            self.make_initializer(
                experts.gate_up_scales, gate_up_scales_name, to=scale_dtype, raw=experts.scales_raw
            )
            self.make_initializer(experts.down_scales, down_scales_name, to=scale_dtype, raw=experts.scales_raw)
            if experts.gate_up_zero_points is not None or experts.down_zero_points is not None:
                if experts.gate_up_zero_points is None or experts.down_zero_points is None:
                    raise ValueError("Packed QMoE experts must provide zero points for both projections.")
                gate_up_zero_name = f"model.layers.{layer_id}.moe.experts.gate_up_proj.zero_points"
                down_zero_name = f"model.layers.{layer_id}.moe.experts.down_proj.zero_points"
                self.make_initializer(experts.gate_up_zero_points, gate_up_zero_name)
                self.make_initializer(experts.down_zero_points, down_zero_name)
                self.moe_attrs.setdefault("zero_point_names", {})[layer_id] = (gate_up_zero_name, down_zero_name)
            if experts.gate_up_global_scales is not None or experts.down_global_scales is not None:
                if experts.gate_up_global_scales is None or experts.down_global_scales is None:
                    raise ValueError("Packed QMoE experts must provide global scales for both projections.")
                gate_up_global_name = f"model.layers.{layer_id}.moe.experts.gate_up_proj.global_scales"
                down_global_name = f"model.layers.{layer_id}.moe.experts.down_proj.global_scales"
                self.make_initializer(experts.gate_up_global_scales, gate_up_global_name)
                self.make_initializer(experts.down_global_scales, down_global_name)
                self.moe_attrs.setdefault("global_scale_names", {})[layer_id] = (gate_up_global_name, down_global_name)
            return

        if gate_up_weight is None or down_weight is None:
            raise ValueError("MoE experts must provide dense weights or native packed QMoE tensors.")
        if op_type == "MoE":
            self.make_initializer(gate_up_weight, gate_up_name, to=self.io_dtype)
            self.make_initializer(down_weight, down_name, to=self.io_dtype)
            return

        gate_up_weights, gate_up_scales = [], []
        down_weights, down_scales = [], []
        for expert_id in range(self.moe_attrs["num_experts"]):
            quantized_weight, scales = self.make_qmoe_weights(
                gate_up_weight[expert_id], self.moe_attrs.get("fc1_expert_weight_bits")
            )
            gate_up_weights.append(quantized_weight)
            gate_up_scales.append(scales)
            quantized_weight, scales = self.make_qmoe_weights(
                down_weight[expert_id], self.moe_attrs.get("fc2_expert_weight_bits")
            )
            down_weights.append(quantized_weight)
            down_scales.append(scales)
        self.make_initializer(torch.stack(gate_up_weights).to(torch.uint8), gate_up_name)
        self.make_initializer(torch.stack(down_weights).to(torch.uint8), down_name)
        self.make_initializer(torch.stack(gate_up_scales), gate_up_scales_name, to=self.io_dtype)
        self.make_initializer(torch.stack(down_scales), down_scales_name, to=self.io_dtype)

    def make_moe_router(self, layer_id, moe, root_input):
        raise NotImplementedError("MoE router construction must be implemented by the model class.")

    def make_moe_router_shape(self, last_dim=None):
        """Shape of a per-token router tensor: one row per token, `num_experts` (or `last_dim`) columns.

        The row dim follows `make_hidden_state_shape`: paged attention flattens tokens to `num_tokens`,
        so the router tensors must declare the same symbolic dim as the MoE op's input.
        """
        rows = self.hidden_rows_dim if self.use_paged_attention else "batch_size * sequence_length"
        return [rows, self.moe_attrs["num_experts"] if last_dim is None else last_dim]

    def make_moe_subgraph(self, layer_id, moe, root_input, router_probs=None, output_scale=None):
        # `router_probs` and `output_scale` are whatever the model's `make_moe_router` returned; models
        # whose router output is addressed by name (e.g. `.../router/Reshape/output_0`) leave them as None.
        raise NotImplementedError("MoE subgraph construction must be implemented by the model class.")

    def make_moe_op(self, name, **kwargs):
        op_type = self.moe_attrs["op_type"]

        if op_type == "MoE":
            self.make_base_moe_op(name, **kwargs)
        elif op_type == "QMoE":
            self.make_qmoe_op(name, **kwargs)
        else:
            raise NotImplementedError(f"The {op_type} op is not currently supported.")

    def make_base_moe_op(self, name, **kwargs):
        inputs = [
            kwargs["root_input"],
            kwargs["router_probs"],
            kwargs["weight1"],
            kwargs.get("bias1", ""),
            kwargs["weight2"],
            kwargs.get("bias2", ""),
            kwargs.get("weight3", ""),
            kwargs.get("bias3", ""),
        ]
        output = f"{name}/output_0"

        limit = kwargs.get("swiglu_limit", self.moe_attrs["swiglu_limit"])
        extra_kwargs = {"swiglu_limit": limit} if limit is not None else {}
        if "swiglu_limit_after_activation" in kwargs:
            extra_kwargs["swiglu_limit_after_activation"] = kwargs["swiglu_limit_after_activation"]
        self.make_node(
            "MoE",
            inputs=inputs,
            outputs=[output],
            name=name,
            domain="com.microsoft",
            activation_alpha=self.moe_attrs["activation_alpha"],
            activation_beta=self.moe_attrs["activation_beta"],
            activation_type=self.moe_attrs["activation_type"],
            k=self.moe_attrs["top_k"],
            normalize_routing_weights=self.moe_attrs["normalize_routing_weights"],
            swiglu_fusion=self.moe_attrs["swiglu_fusion"],
            use_sparse_mixer=self.moe_attrs["use_sparse_mixer"],
            **extra_kwargs,
        )
        self.make_value(output, self.io_dtype, shape=self.make_hidden_state_shape())

    def make_mxfp4_weights(self, weight, block_size=32):
        """Quantize one expert weight matrix [N, K] to MXFP4 (FP4 e2m1 + ue8m0 scales).

        Returns:
            packed:       [K, N//2] uint8 — column-major packed FP4 codes (low nibble = even N).
            block_scales: [N, K//block_size] uint8 — ue8m0 encoded block scales (FLOAT8E8M0 bytes).
            global_scale: float — 1.0 for MXFP4.
        """
        n, k = weight.shape
        if k % block_size != 0:
            raise ValueError(f"MXFP4 requires K={k} divisible by block_size={block_size}.")
        if n % 2 != 0:
            raise ValueError(f"MXFP4 requires an even N={n} for nibble packing.")

        w = weight.detach().float().cpu()
        num_blocks = k // block_size
        blocks = w.reshape(n, num_blocks, block_size)

        # Per-block ue8m0 (power-of-two) scale. code 127 => scale 1.0 (used when amax==0).
        block_amax = blocks.abs().amax(dim=-1)  # [N, num_blocks]
        ideal = block_amax / self.FP4_E2M1_MAX
        codes = torch.full((n, num_blocks), 127, dtype=torch.int64)
        pos = ideal > 0
        exps = torch.round(torch.log2(ideal[pos])).to(torch.int64) + 127
        codes[pos] = torch.clamp(exps, 1, 254)
        scales_float = torch.pow(2.0, (codes.float() - 127.0))  # all > 0

        # Quantize each scaled value to the nearest FP4 e2m1 code.
        scaled = blocks / scales_float.unsqueeze(-1)
        fp4_codes = self.fp4_e2m1_codes(scaled).reshape(n, k)  # [N, K] uint8 codes 0-15

        # Column-major pack: transpose to [K, N], pack pairs along N (even=low, odd=high).
        codes_kn = fp4_codes.T.contiguous()  # [K, N]
        low = codes_kn[:, 0::2].to(torch.uint8)
        high = codes_kn[:, 1::2].to(torch.uint8)
        packed = (high << 4) | low  # [K, N//2] uint8

        return packed, codes.to(torch.uint8), 1.0

    def fp4_e2m1_codes(self, values):
        """Map float values to nearest FP4 e2m1 4-bit codes (0-15). Sign bit is bit 3."""
        pos_vals = torch.tensor(self.FP4_E2M1_POS_VALUES, dtype=torch.float32)
        flat = values.float().reshape(-1)
        sign = flat.sign()
        absv = flat.abs().clamp(max=self.FP4_E2M1_MAX)
        nearest_idx = (absv.unsqueeze(-1) - pos_vals.unsqueeze(0)).abs().argmin(dim=-1)  # 0-7
        codes = nearest_idx.to(torch.uint8)
        codes[sign < 0] += 8
        codes[flat == 0] = 0
        return codes.reshape(values.shape)

    def make_qmoe_op(self, name, **kwargs):
        inputs = [
            kwargs["root_input"],
            kwargs["router_probs"],
            kwargs["weight1"],
            kwargs["scales1"],
            kwargs.get("bias1", ""),
            kwargs["weight2"],
            kwargs["scales2"],
            kwargs.get("bias2", ""),
            kwargs.get("weight3", ""),
            kwargs.get("scales3", ""),
            kwargs.get("bias3", ""),
        ]

        # TRT-RTX doesn't support zero_points inputs at all
        # For other EPs, always include as optional inputs (even empty strings)
        if self.ep != "trt-rtx":
            inputs.extend([
                kwargs.get("zero_points1", ""),
                kwargs.get("zero_points2", ""),
                kwargs.get("zero_points3", ""),
            ])

        quant_type = self.moe_attrs.get("quant_type")
        is_fp4 = quant_type in ("fp4", "nvfp4")
        if is_fp4:
            # The FP4 (MXFP4/NVFP4) QMoE op consumes per-expert float32 global scales at
            # fixed input positions 15 (fc1) and 16 (fc2). Positions 11-14 are the
            # optional zero_points (11-13) and router_weights (14). The zero_points
            # block above already appended inputs up to index 13 for non-TRT-RTX EPs
            # (FP4 is CUDA-only); pad index 14 (router_weights) then add the globals.
            while len(inputs) < 15:
                inputs.append("")  # 14: router_weights (unused)
            inputs.append(kwargs.get("global_scales1", ""))  # 15: fc1 global scale
            inputs.append(kwargs.get("global_scales2", ""))  # 16: fc2 global scale

        output = f"{name}/output_0"

        limit = kwargs.get("swiglu_limit", self.moe_attrs["swiglu_limit"])
        extra_kwargs = {"swiglu_limit": limit} if limit is not None else {}
        if "swiglu_limit_after_activation" in kwargs:
            extra_kwargs["swiglu_limit_after_activation"] = kwargs["swiglu_limit_after_activation"]

        # Only include block_size attribute if it was set
        if "block_size" in self.moe_attrs:
            extra_kwargs["block_size"] = self.moe_attrs["block_size"]

        if is_fp4 or quant_type == "fp8":
            # Select the MXFP4/NVFP4 kernel path; integer QMoE leaves quant_type at its default.
            extra_kwargs["quant_type"] = quant_type
        for attr_name in ("fc1_expert_weight_bits", "fc2_expert_weight_bits", "fc3_expert_weight_bits"):
            if attr_name in self.moe_attrs:
                extra_kwargs[attr_name] = self.moe_attrs[attr_name]

        weights_prepacked = self.moe_attrs.get("weights_prepacked", -1)
        if weights_prepacked != -1 and self.ep == "cuda" and (not is_fp4 or quant_type == "nvfp4"):
            extra_kwargs["weights_prepacked"] = weights_prepacked

        self.make_node(
            "QMoE",
            inputs=inputs,
            outputs=[output],
            name=name,
            domain="com.microsoft",
            activation_alpha=self.moe_attrs["activation_alpha"],
            activation_beta=self.moe_attrs["activation_beta"],
            activation_type=self.moe_attrs["activation_type"],
            expert_weight_bits=self.moe_attrs["expert_weight_bits"],
            k=self.moe_attrs["top_k"],
            normalize_routing_weights=self.moe_attrs["normalize_routing_weights"],
            swiglu_fusion=self.moe_attrs["swiglu_fusion"],
            use_sparse_mixer=self.moe_attrs["use_sparse_mixer"],
            **extra_kwargs,
        )
        self.make_value(output, self.io_dtype, shape=self.make_hidden_state_shape())

    def make_qmoe_weights(self, weights, bits=None):
        bits = int(bits if bits is not None else self.moe_attrs["expert_weight_bits"])
        weights_prepacked = self.moe_attrs.get("weights_prepacked")

        if self.quant_attrs["qmoe_block_size"] <= 0:
            try:
                if self.ep == "cuda":
                    qweight, scales = self._cuda_per_channel_quantize(
                        weights,
                        prepack=weights_prepacked != 0,
                    )
                else:
                    qweight, scales = self._symmetric_per_channel_quantize(weights)
                self.moe_attrs.pop("block_size", None)
                return qweight, scales.to(torch.float16)
            except Exception as e:
                raise RuntimeError(f"Per-channel QMoE quantization failed: {e}") from e

        supported_blockwise_eps = ["cpu", "cuda", "webgpu", "trt-rtx"]
        block_size = self.quant_attrs["qmoe_block_size"]
        if self.ep not in supported_blockwise_eps:
            raise RuntimeError(f"Please use a supported EP ({', '.join(supported_blockwise_eps)}) "
                               "for QMoE expert weights quantization. "
                               f"Got qmoe_block_size={block_size} and ep={self.ep}.")

        if self.ep == "trt-rtx":
            # TRT-RTX keeps the builder's original symmetric blockwise encoding (positive block scales,
            # so the block extreme can be clipped to 7/8 of its magnitude). The signed-scale MatMulNBits
            # grid used below has not been measured against the TRT-RTX kernel yet, so the EP stays on
            # the encoding it shipped with until that parity run exists.
            try:
                qweight, scales = self._symmetric_blockwise_quantize(weights, block_size)
                self.moe_attrs["block_size"] = block_size
                return qweight, scales.to(torch.float16)
            except Exception as e:
                raise RuntimeError(f"Block-wise quantization failed with block_size={block_size}: {e}") from e

        if block_size not in (32, 64, 128):
            raise ValueError(f"Block-wise QMoE only supports block_size 32, 64, or 128, got {block_size}.")

        if self.ep == "cuda":
            # CUDA QMoE consumes CUTLASS-prepacked expert weights (the kernel's fpA_intB mixed GEMM
            # layout). For weights_prepacked=-1 (auto) or 1, produce them offline so the QMoE op reads
            # them directly: quantize with ONNX Runtime's blockwise quantizer, keep the signed scales,
            # then run pack_weights_for_cuda_mixed_gemm. This is the encoding validated by the
            # com.microsoft QMoE CUDA parity tests.
            #
            # weights_prepacked=0 ships raw [N, K/pack] weights with ONNX Runtime's MatMulNBits-compatible
            # blockwise quantizer. This is the exact encoding the CUDA QMoE PrePack hook expects: raw
            # bytes + blockwise scales, which it lays out into the CUTLASS fpA_intB format at load time.
            quantize_method = (
                self._matmulnbits_blockwise_quantize
                if weights_prepacked == 0
                else self._cutlass_prepacked_blockwise_quantize
            )
            descriptor = "MatMulNBits-compatible" if weights_prepacked == 0 else "CUTLASS-prepacked"
            try:
                qweight, scales = quantize_method(weights, bits)
                self.moe_attrs["block_size"] = block_size
                return qweight, scales.to(torch.float16)
            except Exception as e:
                raise RuntimeError(f"{descriptor} QMoE quantization failed with block_size={block_size}: {e}") from e

        # CPU and WebGPU QMoE ship raw [N, K/pack] weights on ONNX Runtime's MatMulNBits grid (signed block
        # scales, so no extreme is clipped). The CPU kernel's MLAS Q4 fast path (ORT_USE_MLAS_Q4_GEMM_MOE=1)
        # re-quantizes to this same grid, which makes it lossless, and the WebGPU kernel consumes the
        # MatMulNBits layout directly.
        try:
            qweight, scales = self._matmulnbits_blockwise_quantize(weights, bits)
            self.moe_attrs["block_size"] = block_size
            return qweight, scales.to(torch.float16)
        except Exception as e:
            raise RuntimeError(f"Block-wise quantization failed with block_size={block_size}: {e}") from e

    # TODO: replace all five CudaQuantizer methods with calls to native ORT APIs
    def _symmetric_per_channel_quantize(self, weights):
        """Quantize a single expert's weights with one scale per output channel.

        ``weights`` has logical shape ``[N, K]``. Returns raw QMoE storage
        ``[N, K/pack]`` and scales ``[N]``. The QMoE op treats this as
        per-channel quantization when the ``block_size`` attribute is omitted.
        """
        bits = int(self.moe_attrs["expert_weight_bits"])
        return CudaQuantizer.qmoe_symmetric_per_channel_quantize(
            weights,
            bits,
            unsigned_full_range=True,
            signed_scale=False,
        )

    def _cuda_per_channel_quantize(self, weights, prepack):
        """Quantize per-channel QMoE weights and optionally CUTLASS-prepack them.

        ``weights_prepacked=0`` uses the raw schema layout from
        ``_symmetric_per_channel_quantize`` so the CUDA QMoE PrePack hook can do
        the layout transform. The default CUDA path ships the same weights already
        packed for the SM80 fpA_intB MoE GEMM layout, matching the QMoE op's
        default ``weights_prepacked=-1`` contract.
        """
        bits = int(self.moe_attrs["expert_weight_bits"])
        return CudaQuantizer.qmoe_per_channel_quantize(
            weights,
            bits,
            prepack,
            unsigned_full_range=True,
            signed_scale=False,
        )

    def _cutlass_prepacked_blockwise_quantize(self, weights, bits=None):
        """Quantize a single expert's weights and CUTLASS-prepack them for the
        CUDA QMoE fpA_intB mixed-GEMM kernel.

        ``weights`` has logical shape ``[N, K]`` (quantized along ``K``). Returns
        ``(qweight, scales)`` where ``qweight`` is the prepacked uint8 tensor of
        shape ``[K, N/pack]`` (``pack`` = 2 for INT4, 1 for INT8) and ``scales``
        is ``[N, K/block_size]`` SIGNED float scales. The sign is required: the
        CUDA kernel dequantizes as ``(q - 2^(bits-1)) * scale``, so abs() would
        corrupt every block whose max-magnitude element is negative. Stacking the
        per-expert results yields ``fc_weights`` ``[E, K, N/pack]`` and ``scales``
        ``[E, N, K/block_size]`` — the layout the QMoE op reads when
        ``weights_prepacked`` is left at its prepacked default.
        """
        bits = int(bits if bits is not None else self.moe_attrs["expert_weight_bits"])
        block_size = self.quant_attrs["qmoe_block_size"]
        return CudaQuantizer.qmoe_prepacked_blockwise_quantize(
            weights,
            bits,
            block_size,
            unsigned_full_range=True,
            signed_scale=True,
        )

    def _matmulnbits_blockwise_quantize(self, weights, bits=None):
        """Quantize per-expert weights with ONNX Runtime's MatMulNBits blockwise
        quantizer, matching the encoding the QMoE PrePack hook expects.

        ``weights`` is a single expert's weight of logical shape ``[N, K]``
        (quantized along the last/``K`` axis). Returns ``(qweight, scales)`` where
        ``qweight`` is ``[N, K/pack]`` uint8 (2 INT4 elements per byte; INT8
        is one element per byte) and ``scales`` is ``[N, ceil(K/block_size)]``
        float scales (SIGNED by default on this blockwise path — the MLAS
        ``default`` convention). Layout matches ``quantize_matmul_{4,8}bits``.
        """
        bits = int(bits if bits is not None else self.moe_attrs["expert_weight_bits"])
        block_size = self.quant_attrs["qmoe_block_size"]
        pack = 8 // bits
        k = weights.shape[-1]
        if k % pack != 0:
            raise ValueError(f"INT{bits} QMoE requires expert input dimension K ({k}) to be divisible by {pack}.")
        if self.ep == "webgpu" and k % block_size != 0:
            # WebGPU indexes raw weights with a whole-block stride, while QMoE requires unpadded storage.
            raise ValueError(
                f"WebGPU QMoE requires expert input dimension K ({k}) to be divisible by "
                f"qmoe_block_size ({block_size}); partial blocks are unsupported."
            )
        qweight, scales = CudaQuantizer.matmulnbits_blockwise_quantize(weights, bits, block_size)
        # QMoE validates raw storage as [E, N, K/pack]. Drop the quantizer's whole-block padding;
        # the scales retain ceil(K/block_size) columns. WebGPU partial blocks are rejected above.
        return qweight[:, : k // pack], scales

    def _symmetric_blockwise_quantize(self, weights, block_size):
        """Original symmetric blockwise encoding with positive scales; kept for the TRT-RTX EP."""
        bits = self.moe_attrs["expert_weight_bits"]
        return CudaQuantizer.symmetric_blockwise_quantize(
            weights,
            bits,
            block_size,
            unsigned_full_range=True,
        )

    def make_activation_with_mul(self, layer_id, root_input, activation, domain):
        # Make nodes for this activation subgraph
        #
        #       root_input (GateProjMatMul)
        #         /  |
        #   ActFunc  |
        #          \ |
        #           Mul
        basename = f"/model/layers.{layer_id}/mlp/act_fn"
        act_name = f"{basename}/{activation}"
        act_output = f"{act_name}/output_0"
        self.make_node(activation, inputs=[root_input], outputs=[act_output], name=act_name, domain=domain)
        self.make_value(
            act_output,
            dtype=self.io_dtype,
            shape=self.make_hidden_state_shape(last_dim=self.intermediate_size),
        )

        mul_act_name = f"{basename}/Mul"
        mul_act_inputs = [root_input, act_output]
        self.make_mul(
            mul_act_name,
            mul_act_inputs,
            dtype=self.io_dtype,
            shape=self.make_hidden_state_shape(last_dim=self.intermediate_size),
        )

        return mul_act_name

    def make_gelu(self, layer_id, root_input, activation):
        # Make nodes for this activation subgraph
        #
        #       root_input (Add)
        #           |
        #        GeluAct
        gelu_name = f"/model/layers.{layer_id}/mlp/act_fn/{activation}"
        output = f"{gelu_name}/output_0"

        if activation == "Gelu":
            self.make_node("Gelu", inputs=[root_input], outputs=[output], name=gelu_name, approximate="none")
        elif activation == "FastGelu":
            self.make_node("Gelu", inputs=[root_input], outputs=[output], name=gelu_name, approximate="tanh")
        else:
            self.make_node(activation, inputs=[root_input], outputs=[output], name=gelu_name, domain="com.microsoft")

        self.make_value(output, self.io_dtype, shape=self.make_hidden_state_shape(last_dim=self.intermediate_size))

        return gelu_name

    def make_relu(self, layer_id, root_input, activation):
        relu_name = f"/model/layers.{layer_id}/mlp/act_fn/{activation}"
        output = f"{relu_name}/output_0"
        self.make_node(activation, inputs=[root_input], outputs=[output], name=relu_name, domain="")
        self.make_value(output, self.io_dtype, shape=self.make_hidden_state_shape(last_dim=self.intermediate_size))
        return relu_name

    def make_relu_squared(self, layer_id, root_input, activation):
        relu_name = self.make_relu(layer_id, root_input, "Relu")
        basename = f"/model/layers.{layer_id}/mlp/square/{activation}"
        pow_name = f"{basename}/pow"
        pow_inputs = [f"{relu_name}/output_0", "/model/constants/INT32/[2]"]
        self.make_node("Pow", inputs=pow_inputs, outputs=[f"{pow_name}/output_0"], name=pow_name, domain="")
        self.make_value(
            f"{pow_name}/output_0",
            self.io_dtype,
            shape=self.make_hidden_state_shape(last_dim=self.intermediate_size),
        )
        return pow_name

    def make_activation(self, layer_id, root_input):
        if self.activation in {"silu", "swish", "swiglu"}:
            output_name = self.make_activation_with_mul(layer_id, root_input, activation="Sigmoid", domain=None)
        elif self.activation in {"gelu_new", "gelu_fast", "gelu_pytorch_tanh"}:
            output_name = self.make_gelu(layer_id, root_input, activation="FastGelu")
        elif self.activation in {"gelu"}:
            output_name = self.make_gelu(layer_id, root_input, activation="Gelu")
        elif self.activation in {"gegelu", "geglu"}:
            output_name = self.make_gelu(layer_id, root_input, activation="QuickGelu")
        elif self.activation in {"relu"}:
            output_name = self.make_relu(layer_id, root_input, activation="Relu")
        elif self.activation in {"relu2"}:
            output_name = self.make_relu_squared(layer_id, root_input, activation="Relu2")
        else:
            raise NotImplementedError(f"The {self.activation} activation function is not currently supported.")
        return output_name

    def prunes_hidden_rows(self):
        # The hidden_states output is the final norm's output, so it pins every row before the LM head.
        return self.use_paged_attention and self.prune_lm_head and not self.include_hidden_states

    def make_selected_hidden_rows(self):
        """Gather the residual-stream rows the LM head reads, so every later op runs on those rows only."""
        if self.hidden_rows_dim == "num_logits":
            return
        selected = {}
        for key in ("root_input", "skip_input"):
            name = self.layernorm_attrs[key]
            if name not in selected:
                gather_name = f"/model/selected_rows/{key}/Gather"
                self.make_gather(
                    gather_name,
                    [name, self.input_names["logits_indices"]],
                    dtype=self.values[name].dtype,
                    shape=["num_logits", self.hidden_size],
                    axis=0,
                )
                selected[name] = f"{gather_name}/output_0"
            self.layernorm_attrs[key] = selected[name]
        self.hidden_rows_dim = "num_logits"

    def make_last_real_token_position(self, root_input):
        """Find where each row's real tokens end in this step and return the [B, 1] int32 output name.

        The result is n = min(p, S). p is the position after the last 1 in the row's attention_mask (0 when
        the row has no 1), and S is the sequence length of root_input, any [B, S, ...] tensor of this step.
        The row's last real token in this step is at index n - 1. When n is 0, this step has none.

        This is right for every mask onnxruntime-genai's Generator API makes, and for other common ones:
        - a right-padded first prefill: p is the row's real length (genai pads batches on the right);
        - a left-padded prefill: p is S;
        - zeros inside the row: the Qwen-VL mask is 0 at every pad-id token, also inside a prompt;
        - a static mask, zero-filled to max_length for graph capture: the zeros come after p;
        - decode: S is 1, so n is 1;
        - a batch-1 continuation: the mask also counts past tokens, so n is S;
        - a row with no 1: n is 0.
        After the first prefill, every row must add the same number of new tokens, with no padding at the
        end of the new chunk. og.Generator does this.

        The nodes have fixed names, so every caller shares them: make_node skips names that already exist.
        S then comes from the first caller's root_input, which is fine because every caller passes a
        tensor of the same step.
        """
        #   attention_mask
        #         |
        #   Cast(int32) ---------------------+                root_input
        #         |                          |                    |
        #   Shape(start=1, end=2)            |            Shape(start=1, end=2)
        #         |                          |                    |
        #     Expand(1)                      |                Expand(1)
        #         |                          |                    |
        #    CumSum(axis=0)                  |                ReduceSum
        #    [1, 2, ..., T]                  |                    |
        #          \                         |                    |
        #           +--------- Mul ----------+                    |
        #                       |                                 |
        #                ReduceMax(axis=1)                        |
        #                        \                               /
        #                         +------------ Min ------------+
        #
        # Shape writes its output on the CPU, and Expand reads its shape input on the CPU, so T and S reach
        # the device as rows of ones. With CUDA, and with WebGPU when its graph capture is on, this adds no
        # copy node; a copy node would block graph capture. Shape -> Gather -> Sub feeding a device op
        # (measured with Clip) added one on CUDA. The math is int32 because WebGPU has no int64 CumSum or
        # ReduceMax, and its Shape does not take an int64 input. WebGPU exports built without
        # enable_webgpu_graph run the Cast on the CPU and copy the int32 mask to the device on each run.
        basename = "/model/last_real_token"

        mask_name = f"{basename}/Cast"
        self.make_cast(mask_name, self.input_names["attention_mask"], dtype=ir.DataType.INT32, shape=["batch_size", "total_sequence_length"])
        mask = f"{mask_name}/output_0"
        total_shape_name = f"{basename}/positions/Shape"
        self.make_shape(total_shape_name, mask, shape=[1], start=1, end=2)
        total_ones_name = f"{basename}/positions/Expand"
        total_ones_inputs = ["/model/constants/INT32/[1]", f"{total_shape_name}/output_0"]
        self.make_expand(total_ones_name, total_ones_inputs, dtype=ir.DataType.INT32, shape=["total_sequence_length"])
        positions_name = f"{basename}/positions/CumSum"
        self.make_cumsum(positions_name, [f"{total_ones_name}/output_0", "/model/constants/INT64/0"], dtype=ir.DataType.INT32, shape=["total_sequence_length"])
        mul_name = f"{basename}/Mul"
        self.make_mul(mul_name, [mask, f"{positions_name}/output_0"], dtype=ir.DataType.INT32, shape=["batch_size", "total_sequence_length"])
        end_name = f"{basename}/ReduceMax"
        end_inputs = [f"{mul_name}/output_0", "/model/constants/INT64/[1]"]
        self.make_reduce_max(end_name, end_inputs, dtype=ir.DataType.INT32, shape=["batch_size", 1], keepdims=True)

        seq_shape_name = f"{basename}/seq_len/Shape"
        self.make_shape(seq_shape_name, root_input, shape=[1], start=1, end=2)
        seq_ones_name = f"{basename}/seq_len/Expand"
        seq_ones_inputs = ["/model/constants/INT32/[1]", f"{seq_shape_name}/output_0"]
        self.make_expand(seq_ones_name, seq_ones_inputs, dtype=ir.DataType.INT32, shape=["sequence_length"])
        seq_len_name = f"{basename}/seq_len/ReduceSum"
        self.make_reduce_sum(seq_len_name, [f"{seq_ones_name}/output_0", "/model/constants/INT64/[0]"], dtype=ir.DataType.INT32, shape=[1], keepdims=True)

        min_name = f"{basename}/Min"
        self.make_min(min_name, [f"{end_name}/output_0", f"{seq_len_name}/output_0"], dtype=ir.DataType.INT32, shape=["batch_size", 1])
        return f"{min_name}/output_0"

    def make_last_real_token_selection(self, basename, root_input):
        """Pick each row's last real token from [B, S, H] hidden states and return the [B, 1, H] output name.

        The index is n - 1, with n from make_last_real_token_position. A row with no real token reads
        column 0.
        """
        #   n (make_last_real_token_position)       root_input
        #         |                                     |
        #   Sub(1) --> Max(0) --> Unsqueeze --> Expand  |
        #                                         |     |
        #                               GatherElements(axis=1)
        sub_name = f"{basename}/Sub"
        sub_inputs = [self.make_last_real_token_position(root_input), "/model/constants/INT32/1"]
        self.make_sub(sub_name, sub_inputs, dtype=ir.DataType.INT32, shape=["batch_size", 1])
        # A row with no real token would give -1, so keep the index at 0 or more.
        max_name = f"{basename}/Max"
        self.make_max(max_name, [f"{sub_name}/output_0", "/model/constants/INT32/0"], dtype=ir.DataType.INT32, shape=["batch_size", 1])
        unsqueeze_name = f"{basename}/Unsqueeze"
        self.make_unsqueeze(unsqueeze_name, [f"{max_name}/output_0", "/model/constants/INT64/[2]"], dtype=ir.DataType.INT32, shape=["batch_size", 1, 1])
        # GatherElements returns the shape of its indices, so this assumes the LM head input is hidden_size wide.
        expand_name = f"{basename}/Expand"
        expand_inputs = [f"{unsqueeze_name}/output_0", f"/model/constants/INT64/[1, 1, {self.hidden_size}]"]
        self.make_expand(expand_name, expand_inputs, dtype=ir.DataType.INT32, shape=["batch_size", 1, self.hidden_size])

        gather_name = f"{basename}/GatherElements"
        self.make_gather_elements(gather_name, [root_input, f"{expand_name}/output_0"], dtype=self.io_dtype, shape=["batch_size", 1, self.hidden_size], axis=1)
        return f"{gather_name}/output_0"

    def make_paged_lm_head(self, basename, root_input):
        seq_dim = "num_logits"
        if self.hidden_rows_dim != "num_logits":
            gather_name = f"{basename}/selected_hidden_states/Gather"
            gather_inputs = [root_input, self.input_names["logits_indices"]]
            self.make_gather(
                gather_name,
                gather_inputs,
                dtype=self.io_dtype,
                shape=["num_logits", self.hidden_size],
                axis=0,
            )
            root_input = f"{gather_name}/output_0"
        # Outputs built after the LM head, such as aux_hidden_states, keep every row.
        self.hidden_rows_dim = "num_tokens"
        self.output_shapes["logits"] = ["num_logits", self.vocab_size]
        return root_input, seq_dim

    def make_lm_head(self, lm_head):
        basename = "/lm_head"

        # Check if there are ops to insert after MatMul
        bias_exists = lm_head.bias is not None
        scale_exists = self.lm_head_attrs["scale"] != 1
        mask_exists = self.lm_head_attrs["mask"] is not None
        softcap_exists = self.lm_head_attrs["softcap"] != 0.0
        cast_exists = self.io_dtype != self.output_types["logits"]

        # List order matters here. It should match the order of the below if condition checks.
        # Add new checks to the end of the list and after the below if condition checks.
        exists_checks = [bias_exists, scale_exists, mask_exists, softcap_exists, cast_exists]

        matmul_basename = f"{basename}/MatMul"
        root_input = self.layernorm_attrs["output_0"]

        # Sequence dimension used for LM-head shape annotations.
        seq_dim = "sequence_length"

        if self.use_paged_attention and self.prune_lm_head:
            # The runtime selects one final row per prefill request and every row required for
            # speculative verification. Rows are usually selected earlier, in the last decoder layer;
            # gather here only when the final norm's output must keep every row.
            root_input, seq_dim = self.make_paged_lm_head(basename, root_input)

        elif self.prune_lm_head:
            # Select one hidden state per row before the LM head. This avoids the expensive MatMul
            # for all S tokens during prefill, reducing compute by ~S×.
            seq_dim = 1

            if "attention_mask" in self.input_names:
                root_input = self.make_last_real_token_selection(f"{basename}/prune", root_input)
            else:
                # Without a mask, take the last column, as before. Among non-paged exports only the Whisper
                # decoder gets here. Its decoder prompts usually have the same length in every row, but they
                # can differ, and then the shorter rows read a pad column, as they did before.
                # Gather: [B, S, H] + scalar(-1) -> [B, H]
                gather_name = f"{basename}/prune/Gather"
                self.make_gather(gather_name, inputs=[root_input, "/model/constants/INT64/-1"], dtype=self.io_dtype, shape=["batch_size", self.hidden_size], axis=1)

                # Unsqueeze: [B, H] -> [B, 1, H]
                unsqueeze_name = f"{basename}/prune/Unsqueeze"
                self.make_unsqueeze(unsqueeze_name, inputs=[f"{gather_name}/output_0", "/model/constants/INT64/[1]"], dtype=self.io_dtype, shape=["batch_size", 1, self.hidden_size])

                root_input = f"{unsqueeze_name}/output_0"

            # Update logits output shape
            self.output_shapes["logits"] = ["batch_size", 1, self.vocab_size]

        matmul_name = self.make_matmul(lm_head, matmul_basename, root_input, logits=not any(exists_checks), seq_dim=seq_dim)
        lm_name = matmul_name

        if bias_exists:
            add_name = f"{basename}/Add"
            self.make_add_bias(lm_head.bias, add_name, root_input=f"{lm_name}/output_0", logits=not any(exists_checks[1:]), seq_dim=seq_dim)
            lm_name = add_name

        if scale_exists:
            mul_name = f"{basename}/Mul"
            mul_inputs = [f"{lm_name}/output_0", f"/model/constants/{self.to_str_dtype(self.io_dtype)}/{self.lm_head_attrs['scale']}"]
            mul_output = "logits" if not any(exists_checks[2:]) else f"{mul_name}/output_0"
            self.make_node("Mul", inputs=mul_inputs, outputs=[mul_output], name=mul_name)
            self.make_value(
                mul_output,
                self.io_dtype,
                shape=self.make_hidden_state_shape(seq_dim=seq_dim, last_dim=self.vocab_size),
            )
            lm_name = mul_name

        if mask_exists:
            # Save logits mask as initializer
            logits_mask_name = "logits_mask"
            self.make_initializer(self.lm_head_attrs["mask"], logits_mask_name)

            where_name = f"{basename}/Where"
            where_inputs = [logits_mask_name, f"/model/constants/{self.to_str_dtype(self.io_dtype)}/{torch.finfo(to_torch_dtype(self.io_dtype)).min}", f"{lm_name}/output_0"]
            where_output = "logits" if not any(exists_checks[3:]) else f"{where_name}/output_0"
            self.make_node("Where", inputs=where_inputs, outputs=[where_output], name=where_name)
            self.make_value(
                where_output,
                self.io_dtype,
                shape=self.make_hidden_state_shape(seq_dim=seq_dim, last_dim=self.vocab_size),
            )
            lm_name = where_name

        if softcap_exists:
            # Add final logit softcapping (Div --> Tanh --> Mul)
            div_name = f"{basename}/softcap/Div"
            div_inputs = [f"{lm_name}/output_0", f"/model/constants/{self.to_str_dtype(self.io_dtype)}/{self.lm_head_attrs['softcap']}"]
            self.make_div(
                div_name,
                div_inputs,
                dtype=self.io_dtype,
                shape=self.make_hidden_state_shape(seq_dim=seq_dim, last_dim=self.vocab_size),
            )

            tanh_name = f"{basename}/softcap/Tanh"
            self.make_tanh(
                tanh_name,
                f"{div_name}/output_0",
                dtype=self.io_dtype,
                shape=self.make_hidden_state_shape(seq_dim=seq_dim, last_dim=self.vocab_size),
            )

            mul_name = f"{basename}/softcap/Mul"
            mul_inputs = [f"{tanh_name}/output_0", f"/model/constants/{self.to_str_dtype(self.io_dtype)}/{self.lm_head_attrs['softcap']}"]
            mul_output = "logits" if not any(exists_checks[4:]) else f"{mul_name}/output_0"
            self.make_node("Mul", inputs=mul_inputs, outputs=[mul_output], name=mul_name)
            self.make_value(
                mul_output,
                self.io_dtype,
                shape=self.make_hidden_state_shape(seq_dim=seq_dim, last_dim=self.vocab_size),
            )
            lm_name = mul_name

        if cast_exists:
            # Add final cast from io_dtype to logits_dtype
            cast_name = f"{basename}/Cast"
            cast_output = "logits"
            self.make_node("Cast", inputs=[f"{lm_name}/output_0"], outputs=[cast_output], name=cast_name, to=self.output_types["logits"])
            self.make_value(
                cast_output,
                self.output_types["logits"],
                shape=self.make_hidden_state_shape(seq_dim=seq_dim, last_dim=self.vocab_size),
            )

    def make_layer(self, layer_id, layer):
        # Each LLM decoder layer is typically defined as:
        # input_layernorm --> attention --> output_layernorm --> MLP/MoE
        self.make_layernorm(layer_id, layer.input_layernorm, skip=not self.layernorm_attrs["first_layernorm"], simple=self.layernorm_attrs["simple"], location="input")
        self.make_attention(layer_id, self.get_attn_module(layer_id, layer), root_input=self.layernorm_attrs["output_0"])
        if layer_id == self.num_layers - 1 and self.prunes_hidden_rows():
            # Past the last attention, every row only feeds the LM head, so drop the unselected ones.
            self.make_selected_hidden_rows()
        self.make_layernorm(layer_id, layer.post_attention_layernorm, skip=True, simple=self.layernorm_attrs["simple"], location="post_attention")

        if self.moe_attrs["num_experts"] > 0:
            self.make_moe(layer_id, self.get_moe_module(layer_id, layer), root_input=self.layernorm_attrs["output_0"])
        else:
            self.make_mlp(layer_id, self.get_mlp_module(layer_id, layer), root_input=self.layernorm_attrs["output_0"])

        self.layernorm_attrs["first_layernorm"] = False
        if layer_id == self.num_layers - 1:
            # Norm after last decoder layer of model (last layer --> norm)
            self.layernorm_attrs["last_layernorm"] = True

    def get_attn_module(self, layer_id, layer):
        return layer.self_attn

    def get_mlp_module(self, layer_id, layer):
        return layer.mlp

    def get_moe_module(self, layer_id, layer):
        return layer.moe

    def resolve_transformers_class(self, class_name: str) -> type[Any]:
        """Resolve only the selected Transformers class, without requiring newer architectures."""
        try:
            return getattr(transformers, class_name)
        except AttributeError as error:
            version = getattr(transformers, "__version__", "unknown")
            raise ImportError(
                f"The selected model requires transformers.{class_name}, but "
                f"Transformers {version} does not provide that class. Upgrade "
                "Transformers to use this model architecture."
            ) from error

    def resolve_model_loader(self) -> type[Any]:
        """Resolve the Transformers weight loader for this model's architecture."""
        # More specific markers must precede overlapping general markers (e.g. Qwen3.5 MoE before dense).
        model_loader_rules = (
            ("qwen4_exp", "Qwen4ExpForConditionalGeneration"),
            ("qwen3_5_moe", "Qwen3_5MoeForConditionalGeneration"),
            ("qwen3_5", "Qwen3_5ForConditionalGeneration"),
            ("qwen3_vl_text", "Qwen3VLForConditionalGeneration"),
            ("Qwen3VL", "Qwen3VLForConditionalGeneration"),
            ("qwen2_5_vl_text", "Qwen2_5_VLForConditionalGeneration"),
            ("Qwen2_5_VL", "Qwen2_5_VLForConditionalGeneration"),
            ("gemma3_vl_text", "Gemma3ForConditionalGeneration"),
            ("lfm2_vl", "Lfm2VlForConditionalGeneration"),
            ("mistral3_text", "Mistral3ForConditionalGeneration"),
            ("Mistral3", "Mistral3ForConditionalGeneration"),
            ("Whisper", "AutoModelForSpeechSeq2Seq"),
        )
        for model_type_marker, class_name in model_loader_rules:
            if model_type_marker in self.model_type:
                return self.resolve_transformers_class(class_name)
        return self.resolve_transformers_class("AutoModelForCausalLM")

    def load_weights(self, input_path):
        # Load weights of original model
        if input_path.endswith(".gguf"):
            # Load GGUF model
            try:
                from loaders.gguf import GGUFModel
            except ImportError:
                from onnxruntime_genai.models.loaders.gguf import GGUFModel
            model = GGUFModel.from_pretrained(
                self.model_type,
                input_path,
                self.head_size,
                self.hidden_size,
                self.intermediate_size,
                self.num_attn_heads,
                self.num_kv_heads,
                self.vocab_size,
            )
            self.layernorm_attrs["add_offset"] = 0  # add offset already done for GGUF models

        elif self.quant_type is not None:
            # Load quantized PyTorch model
            try:
                from loaders.quant_model import QuantModel
            except ImportError:
                from onnxruntime_genai.models.loaders.quant_model import QuantModel

            q_size = self.num_attn_heads * self.head_size
            kv_size = self.num_kv_heads * self.head_size
            model = QuantModel.from_pretrained(
                self.quant_type,
                input_path=input_path,
                quant_attrs=self.quant_attrs,
                q_size=q_size,
                kv_size=kv_size,
                intermediate_size=self.intermediate_size,
                num_layers=self.num_layers,
            )

        else:
            extra_kwargs = {}
            auto_class = self.resolve_model_loader()
            if "num_hidden_layers" in self.extra_options:
                hf_config = transformers.AutoConfig.from_pretrained(
                    self.model_name_or_path,
                    cache_dir=self.cache_dir,
                    token=self.hf_token,
                    trust_remote_code=self.hf_remote,
                    **({"revision": self.revision} if getattr(self, "revision", None) is not None else {}),
                )
                if hasattr(hf_config, "text_config"):
                    hf_config.num_hidden_layers = self.num_layers
                    hf_config.text_config.num_hidden_layers = self.num_layers
                    if getattr(hf_config, "layer_types", None) is not None:
                        hf_config.layer_types = hf_config.layer_types[: self.num_layers]
                    if getattr(hf_config.text_config, "layer_types", None) is not None:
                        hf_config.text_config.layer_types = hf_config.text_config.layer_types[: self.num_layers]
                    extra_kwargs["config"] = hf_config
                else:
                    extra_kwargs["num_hidden_layers"] = self.num_layers

            # Load PyTorch model
            revision = getattr(self, "revision", None)
            if revision is not None:
                extra_kwargs["revision"] = revision
            model = auto_class.from_pretrained(
                self.model_name_or_path,
                cache_dir=self.cache_dir,
                token=self.hf_token,
                trust_remote_code=self.hf_remote,
                **extra_kwargs,
            )

        if "adapter_path" in self.extra_options:
            if self.extra_options.get("_model_specific_hf", {}).get("adapter"):
                model = load_text_backbone_adapter(
                    model,
                    self.extra_options["adapter_path"],
                    cache_dir=self.cache_dir,
                    token=self.hf_token,
                )
            else:
                from peft import PeftModel

                model = PeftModel.from_pretrained(
                    model, self.extra_options["adapter_path"], cache_dir=self.cache_dir, token=self.hf_token
                )

        return model

    def make_model(self, input_path):
        # Make inputs and outputs to ONNX model
        self.make_inputs_and_outputs()

        # Load weights of original model
        self.weights = self.load_weights(input_path)

        # Make pre-processing nodes
        self.make_preprocessing_nodes()

        # Loop through model and map each module to ONNX/ORT ops
        self.layer_id = 0
        for module in self.weights.modules():
            if (isinstance(module, torch.nn.Embedding) and module.weight.shape[0] == self.vocab_size) or (
                hasattr(self.weights, "embedding") and module == self.weights.embedding
            ):
                # Checks (Hugging Face logic) or (GGUF logic)
                if not self.exclude_embeds:
                    # Embedding layer
                    print("Reading embedding layer")
                    self.make_embedding(module.weight)
                else:
                    # Exclude embedding layer from model
                    if self.embed_attrs["emit_component"] or self.extra_options.get("dflash2_path"):
                        self.embedding_model = self.make_embedding_component(module.weight)
                    self.layernorm_attrs["root_input"] = "inputs_embeds"
                    self.layernorm_attrs["skip_input"] = "inputs_embeds"

            elif self.is_layer(module) and self.layer_id < self.num_layers:
                # Each layer of model
                print(f"Reading layer {self.layer_id}")
                self.make_layer(self.layer_id, module)
                self.layer_id += 1

            elif self.layer_id == self.num_layers and self.has_final_norm(module, self.weights):
                # SkipLayerNorm after last decoder layer (MatMul --> SkipLayerNorm)
                print("Reading final norm")
                self.make_layernorm(
                    self.layer_id, module, skip=True, simple=self.layernorm_attrs["simple"], location="final_norm"
                )

            elif self.has_lm_head(module):
                # Checks (Hugging Face logic) or (GGUF logic)
                if not self.exclude_lm_head:
                    # Language modeling head (SkipLayerNorm --> logits)
                    print("Reading LM head")
                    self.make_lm_head(module)

        # Make post-processing nodes
        self.make_aux_hidden_states()
        self.make_postprocessing_nodes()
        self.validate_tree_parent_ids_bindings()

        del self.weights

    def validate_tree_parent_ids_bindings(self):
        """Reject an export whose tree_parent_ids input is not wired into every tree-aware op."""
        tree_parent_ids = self.input_names.get("tree_parent_ids", "")
        if not tree_parent_ids:
            return
        positions = tree_parent_ids_input_positions()
        for node in self.model.graph:
            index = positions.get(node.op_type)
            if index is None or node.domain != "com.microsoft":
                continue
            bound = node.inputs[index] if len(node.inputs) > index else None
            if bound is None or bound.name != tree_parent_ids:
                raise ValueError(
                    f"tree_verification requires {node.name} to read {tree_parent_ids} at input {index}; "
                    "this model does not support tree verification."
                )

    def is_layer(self, module):
        # Return whether the module represents a layer in the model
        return module.__class__.__name__.endswith("DecoderLayer")

    def has_final_norm(self, module, orig_model):
        # Find where the language model is stored to check attributes. Some classes
        # store the language model in a different attribute than `model.model`.
        if orig_model.__class__.__name__.startswith("Peft"):
            # Model is from PEFT
            model = orig_model.base_model.model
        else:
            model = orig_model

        # Hugging Face names (all models loaded with AutoModelForCausalLM.from_pretrained)
        #
        # hf_norm:                        for most models
        # hf_final_layernorm:             for Phi-2
        # hf_transformer_final_layernorm: for ChatGLM-3
        # hf_language_model_norm:         for Gemma-3 multimodal (4B, 12B, 27B)
        # hf_embedding_norm:              for LFM-2
        # hf_language_model_embedding_norm: for LFM2-VL (the LFM-2 decoder nested under a vision model)
        hf_norm = hasattr(model, "model") and hasattr(model.model, "norm") and module == model.model.norm
        hf_final_layernorm = (
            hasattr(model, "model")
            and hasattr(model.model, "final_layernorm")
            and module == model.model.final_layernorm
        )
        hf_transformer_final_layernorm = (
            hasattr(model, "transformer")
            and hasattr(model.transformer, "encoder")
            and hasattr(model.transformer.encoder, "final_layernorm")
            and module == model.transformer.encoder.final_layernorm
        )
        hf_language_model_norm = (
            hasattr(model, "model")
            and hasattr(model.model, "language_model")
            and hasattr(model.model.language_model, "norm")
            and module == model.model.language_model.norm
        )
        hf_embedding_norm = (
            hasattr(model, "model")
            and hasattr(model.model, "embedding_norm")
            and module == model.model.embedding_norm
        )
        hf_language_model_embedding_norm = (
            hasattr(model, "model")
            and hasattr(model.model, "language_model")
            and hasattr(model.model.language_model, "embedding_norm")
            and module == model.model.language_model.embedding_norm
        )

        # GGUF names (all models loaded with GGUFModel.from_pretrained)
        gguf_final_norm = hasattr(model, "final_norm") and module == model.final_norm

        hf_names = [
            hf_norm,
            hf_final_layernorm,
            hf_transformer_final_layernorm,
            hf_language_model_norm,
            hf_embedding_norm,
            hf_language_model_embedding_norm,
        ]
        gguf_names = [gguf_final_norm]
        return any(hf_names + gguf_names)

    def has_lm_head(self, module):
        # Hugging Face names
        hf_lm_head = isinstance(module, torch.nn.Linear) and module.out_features == self.vocab_size

        # Quantized model names
        quant_lm_head = hasattr(self.weights, "lm_head") and module == self.weights.lm_head

        return hf_lm_head or quant_lm_head

    def make_preprocessing_nodes(self):
        self.make_attention_mask_reformatting()

    def make_attention_mask_reformatting(self):
        if self.attention_attrs["op_type"] == "GroupQueryAttention":
            self.make_attention_mask_reformatting_for_gqa()
        elif self.attention_attrs["op_type"] == "MultiHeadAttention":
            # Make attention mask reformatting nodes
            #
            #           2D attention mask
            #                   |
            #    attention mask reformatting subgraph
            #                   |
            #         4D causal attention mask
            self.make_attention_mask_reformatting_for_mha()

    def make_attention_mask_reformatting_for_mha(self):
        # Make nodes for the attention mask subgraphs that reformat the
        # 2D attention mask (B, S) to 4D causal attention mask (B, N, S, T)
        #
        #             input_ids       past_key_values.0.key
        #            /         \               |
        #         Shape       Shape          Shape
        #          |            |              |
        #        Gather       Gather         Gather
        #       (idx=0)       (idx=1)        (idx=2)
        #          |            |    |\      /
        #          |            |    | \    /
        #          |            |    |   Add                                      attention_mask--------+
        #          |            |    |    |                                       /           \         |
        #      Unsqueeze   Unsqueeze | Unsqueeze                                Shape       Shape       |
        #              \        |    |  /                                         |           |         |
        #               \       |    +-/--------+----------+----------+         Gather      Gather    Unsqueeze
        #                \      |     /         |          |          |        (idx=0)     (idx=1)      |
        #                 \     |    /          |          |          |           |           |         |
        #                  \    |   /       Unsqueeze  Unsqueeze  Unsqueeze   Unsqueeze   Unsqueeze   Unsqueeze
        #                   \   |  /                \ /                    \      |      /              |
        #                    Concat               Concat                    \     |     /               |
        #                   /   |   \                |                       \    |    /                |
        #                  /    |    \               |                        \   |   /                 |
        #                 /     |     \        ConstantOfShape                  Concat                  |
        #                /      |      \           /   \      \                /  |   \                 |
        #               /     Shape     \      Shape   Shape   |              /   |    \                |
        #              /        |        \       |       |     |             /    |     \               |
        #             /         |         \    Slice   Slice   |            /     |      \              |
        #             \   ConstantOfShape  |     |       |     |           /    Shape     \             |
        #              \        |     |    |  Squeeze  Squeeze |          /       |        \            |
        #               \      Mul    |    |     |       |     |         /        |         \           |
        #                \      |     |    | Unsqueeze  Range  |         \  ConstantOfShape  \         /
        #                 \     |     |    |     |       |  |  |          \       |      |    |       /
        #                  \    |     |    |   Concat  Add  |  |           \     Mul     |    |      /
        #                   \   |     |    |     |    /     |  |            \     |      |    |     /
        #                     Equal   |   /    Reshape      |  |             \    |      |    |    /
        #                          \  |  /       |          |  |              \   |      |    |   /
        #                           Where      Less---------+  |               \  |      |    |  /
        #                             |          |             |                 Equal   |   /  /
        #                             |        Where-----------+                      \  |  /  /
        #                             |          |                                     Where  /
        #                             |      Unsqueeze                                   |   /
        #                             |          |                                    Expand
        #                             |      Unsqueeze                                   |
        #                              \    /                                          Cast
        #                              Expand                                            |
        #                                 |                                             Sub
        #                                 |                                            / |
        #                                 |                                           / Cast
        #                                 |                                           |  |
        #                                 |                                           Where
        #                                 |                                             |
        #                                 +----------------------+----------------------+
        #                                                        |
        #                                                       Add
        #                                                        |
        #                                                      Concat

        basename = "/model/attn_mask_reformat"
        input_ids_basename = f"{basename}/input_ids_subgraph"
        past_key_basename = f"{basename}/past_key_subgraph"
        attn_mask_basename = f"{basename}/attn_mask_subgraph"

        # Make past_key_values.0.key subgraph
        past_key_gather_name = self.make_past_key_subgraph(past_key_basename)

        # Make common attention mask subgraphs, one each for input_ids and attention_mask
        shared_unsqueeze_name, end_expand_name = self.make_input_ids_subgraph(input_ids_basename, past_key_gather_name)
        end_where_name = self.make_attention_mask_subgraph(attn_mask_basename, shared_unsqueeze_name)

        end_add_name = f"{basename}/Add"
        end_add_inputs = [f"{end_where_name}/output_0", f"{end_expand_name}/output_0"]
        end_add_shape = ["batch_size", 1, "source_sequence_length", "target_sequence_length"]
        self.make_add(end_add_name, end_add_inputs, dtype=self.io_dtype, shape=end_add_shape)  # Shape of mask is now (B, 1, S, T)

        tile_name = f"{basename}/Tile"
        tile_inputs = [f"{end_add_name}/output_0", f"/model/constants/INT64/[1, {self.num_attn_heads}, 1, 1]"]
        tile_shape = ["batch_size", self.num_attn_heads, "source_sequence_length", "target_sequence_length"]
        self.make_tile(tile_name, tile_inputs, dtype=self.io_dtype, shape=tile_shape)  # Shape of mask is now (B, N, S, T)

        self.mask_attrs["mask_name"] = tile_name

    def make_past_key_subgraph(self, basename):
        shape_name = f"{basename}/Shape"
        self.make_shape(shape_name, "past_key_values.0.key", shape=[4])
        gather_name = f"{basename}/Gather"
        gather_inputs = [f"{shape_name}/output_0", "/model/constants/INT64/2"]
        self.make_gather(gather_name, gather_inputs, dtype=ir.DataType.INT64, shape=[], axis=0)
        return gather_name

    def make_input_ids_subgraph(self, basename, past_key_gather_name):
        # Make shared nodes between past_key_values.0.key (Gather with idx=2) and input_ids (Gather with idx=1) subgraphs
        #
        #       Gather          Gather
        #       (idx=1)         (idx=2)
        #              \       /
        #               \     /
        #                \   /
        #                 Add
        #                  |
        #              Unsqueeze
        shared_add_name = f"{basename}/Add_1"
        shared_add_inputs = [f"{basename}/Gather_2/output_0", f"{past_key_gather_name}/output_0"]
        self.make_add(shared_add_name, shared_add_inputs, dtype=ir.DataType.INT64, shape=[])
        unsqueeze_3_name = f"{basename}/Unsqueeze_3"  # shared unsqueeze for input_ids and past_key_values.0.key
        unsqueeze_3_inputs = [f"{shared_add_name}/output_0", "/model/constants/INT64/[0]"]
        self.make_unsqueeze(unsqueeze_3_name, unsqueeze_3_inputs, dtype=ir.DataType.INT64, shape=[1])

        # Make the additional subgraph for input_ids
        #
        #       Unsqueeze (unsqueeze_4)                   Shape --> Slice --> Squeeze --> Unsqueeze --> Concat
        #      /          \                              /                                                    \
        # Gather (idx=1)   --> Concat --> ConstantOfShape                                                      Reshape --> Less --> Where --> Unsqueeze --> Unsqueeze --> Expand
        #      \          /                              \                                                     |
        #       Unsqueeze (unsqueeze_5)                   Shape --> Slice --> Squeeze --> Range --> Add -------+
        unsqueeze_inputs = [f"{basename}/Gather_2/output_0", "/model/constants/INT64/[0]"]
        unsqueeze_4_name = f"{basename}/Unsqueeze_4"
        self.make_unsqueeze(unsqueeze_4_name, unsqueeze_inputs, dtype=ir.DataType.INT64, shape=[1])
        unsqueeze_5_name = f"{basename}/Unsqueeze_5"
        self.make_unsqueeze(unsqueeze_5_name, unsqueeze_inputs, dtype=ir.DataType.INT64, shape=[1])
        unsqueeze_6_name = f"{basename}/Unsqueeze_6"  # shared unsqueeze for input_ids and attention_mask
        self.make_unsqueeze(unsqueeze_6_name, unsqueeze_inputs, dtype=ir.DataType.INT64, shape=[1])
        concat_2_name = f"{basename}/Concat_2"
        concat_inputs = [f"{unsqueeze_4_name}/output_0", f"{unsqueeze_5_name}/output_0"]
        self.make_concat(concat_2_name, concat_inputs, dtype=ir.DataType.INT64, shape=[2], axis=0)
        constant_shape_name = f"{basename}/ConstantOfShape_2"
        constant_shape_torch_dtype = to_torch_dtype(self.io_dtype)
        constant_shape_value = ir.tensor(
            torch.tensor([torch.finfo(constant_shape_torch_dtype).min], dtype=constant_shape_torch_dtype),
            name="make_input_ids_subgraph_shape",
        )
        self.make_constant_of_shape(
            constant_shape_name,
            f"{concat_2_name}/output_0",
            value=constant_shape_value,
            dtype=self.io_dtype,
            shape=["unk", "unk"],
        )

        # Top path
        shape_4_name = f"{basename}/Shape_4"
        self.make_shape(shape_4_name, f"{constant_shape_name}/output_0", shape=[2])
        slice_1_name = f"{basename}/Slice_1"
        slice_1_inputs = [
            f"{shape_4_name}/output_0",
            "/model/constants/INT64/[-1]",
            f"/model/constants/INT64/[{torch.iinfo(torch.int64).max}]",
            "/model/constants/INT64/[0]",
        ]
        self.make_slice(slice_1_name, slice_1_inputs, dtype=ir.DataType.INT64, shape=[1])
        squeeze_1_name = f"{basename}/Squeeze_1"
        squeeze_1_inputs = [f"{slice_1_name}/output_0", "/model/constants/INT64/[0]"]
        self.make_squeeze(squeeze_1_name, squeeze_1_inputs, dtype=ir.DataType.INT64, shape=[])
        unsqueeze_7_name = f"{basename}/output_0"
        unsqueeze_7_inputs = [f"{squeeze_1_name}/output_0", "/model/constants/INT64/[0]"]
        self.make_unsqueeze(unsqueeze_7_name, unsqueeze_7_inputs, dtype=ir.DataType.INT64, shape=[1])
        concat_3_name = f"{basename}/Concat_3"
        concat_3_inputs = [f"{unsqueeze_7_name}/output_0", "/model/constants/INT64/[1]"]
        self.make_concat(concat_3_name, concat_3_inputs, dtype=ir.DataType.INT64, shape=[2], axis=0)

        # Bottom path
        shape_5_name = f"{basename}/Shape_5"
        self.make_shape(shape_5_name, f"{constant_shape_name}/output_0", shape=[2])
        slice_2_name = f"{basename}/Slice_2"
        slice_2_inputs = [
            f"{shape_5_name}/output_0",
            "/model/constants/INT64/[-1]",
            f"/model/constants/INT64/[{torch.iinfo(torch.int64).max}]",
            "/model/constants/INT64/[0]",
        ]
        self.make_slice(slice_2_name, slice_2_inputs, dtype=ir.DataType.INT64, shape=[1])
        squeeze_2_name = f"{basename}/Squeeze_2"
        squeeze_2_inputs = [f"{slice_2_name}/output_0", "/model/constants/INT64/[0]"]
        self.make_squeeze(squeeze_2_name, squeeze_2_inputs, dtype=ir.DataType.INT64, shape=[])
        range_name = f"{basename}/Range"
        range_inputs = ["/model/constants/INT64/0", f"{squeeze_2_name}/output_0", "/model/constants/INT64/1"]
        self.make_range(range_name, range_inputs, dtype=ir.DataType.INT64, shape=["unk"])
        add_2_name = f"{basename}/Add_2"
        add_inputs = [f"{range_name}/output_0", "/model/constants/INT64/1"]
        self.make_add(add_2_name, add_inputs, dtype=ir.DataType.INT64, shape=["unk"])

        # Merged path
        reshape_name = f"{basename}/Reshape"
        reshape_inputs = [f"{add_2_name}/output_0", f"{concat_3_name}/output_0"]
        self.make_reshape(reshape_name, reshape_inputs, dtype=ir.DataType.INT64, shape=None)
        less_name = f"{basename}/Less"
        less_inputs = [f"{range_name}/output_0", f"{reshape_name}/output_0"]
        self.make_less(less_name, less_inputs)
        where_2_name = f"{basename}/Where_2"
        where_2_inputs = [
            f"{less_name}/output_0",
            f"/model/constants/{self.to_str_dtype(self.io_dtype)}/0",
            f"{constant_shape_name}/output_0",
        ]
        self.make_where(where_2_name, where_2_inputs, dtype=self.io_dtype, shape=None)
        unsqueeze_8_name = f"{basename}/Unsqueeze_8"
        unsqueeze_8_inputs = [f"{where_2_name}/output_0", "/model/constants/INT64/[0]"]
        self.make_unsqueeze(unsqueeze_8_name, unsqueeze_8_inputs, dtype=self.io_dtype, shape=None)
        unsqueeze_9_name = f"{basename}/Unsqueeze_9"
        unsqueeze_9_inputs = [f"{unsqueeze_8_name}/output_0", "/model/constants/INT64/[1]"]
        self.make_unsqueeze(unsqueeze_9_name, unsqueeze_9_inputs, dtype=self.io_dtype, shape=None)

        expand_name = self.make_common_mask_reformat_subgraph(
            basename,
            root_input=self.input_names["input_ids"] if not self.exclude_embeds else self.input_names["inputs_embeds"],
            unsqueeze_for_concat=unsqueeze_3_name,
            unsqueeze_for_expand=unsqueeze_9_name,
            input_ids_subgraph=True,
        )
        return unsqueeze_6_name, expand_name

    def make_attention_mask_subgraph(self, basename, unsqueeze_for_concat):
        # Make the additional subgraph to join Expand:
        # attention_mask --> Unsqueeze --> Unsqueeze --> Expand
        attention_mask_shape = self.input_shapes["attention_mask"]

        unsqueeze_3_name = f"{basename}/Unsqueeze_3"
        unsqueeze_3_inputs = [self.input_names["attention_mask"], "/model/constants/INT64/[1]"]
        attention_mask_shape.insert(
            1, 1
        )  # ['batch_size', 'total_sequence_length'] --> ['batch_size', 1, 'total_sequence_length']
        self.make_unsqueeze(unsqueeze_3_name, unsqueeze_3_inputs, dtype=ir.DataType.INT64, shape=attention_mask_shape)
        unsqueeze_4_name = f"{basename}/Unsqueeze_4"
        unsqueeze_4_inputs = [f"{unsqueeze_3_name}/output_0", "/model/constants/INT64/[2]"]
        attention_mask_shape.insert(
            1, 1
        )  # ['batch_size', 1, 'total_sequence_length'] --> ['batch_size', 1, 1, 'total_sequence_length']
        self.make_unsqueeze(unsqueeze_4_name, unsqueeze_4_inputs, dtype=ir.DataType.INT64, shape=attention_mask_shape)

        # Make the main subgraph
        expand_name = self.make_common_mask_reformat_subgraph(
            basename,
            root_input=self.input_names["attention_mask"],
            unsqueeze_for_concat=unsqueeze_for_concat,
            unsqueeze_for_expand=unsqueeze_4_name,
        )

        # Make the additional subgraph after Expand:
        #                      +-----------------+
        #                      |                 |
        # Expand --> Cast --> Sub --> Cast --> Where
        cast_1_name = f"{basename}/Cast_1"
        self.make_cast(cast_1_name, f"{expand_name}/output_0", dtype=self.io_dtype, shape=["unk", "unk", "unk", "unk"])
        sub_name = f"{basename}/Sub"
        sub_inputs = [f"/model/constants/{self.to_str_dtype(self.io_dtype)}/1", f"{cast_1_name}/output_0"]
        self.make_sub(sub_name, sub_inputs, dtype=self.io_dtype, shape=["unk", "unk", "unk", "unk"])
        cast_2_name = f"{basename}/Cast_2"
        self.make_cast(cast_2_name, f"{sub_name}/output_0", dtype=ir.DataType.BOOL, shape=["unk", "unk", "unk", "unk"])
        where_2_name = f"{basename}/Where_2"
        where_2_inputs = [
            f"{cast_2_name}/output_0",
            f"/model/constants/{self.to_str_dtype(self.io_dtype)}/{torch.finfo(to_torch_dtype(self.io_dtype)).min}",
            f"{sub_name}/output_0",
        ]
        self.make_where(where_2_name, where_2_inputs, dtype=self.io_dtype, shape=["unk", "unk", "unk", "unk"])

        return where_2_name

    def make_common_mask_reformat_subgraph(
        self, basename, root_input, unsqueeze_for_concat, unsqueeze_for_expand, input_ids_subgraph=False
    ):
        #             root_input
        #            /         \
        #         Shape       Shape
        #          |            |
        #        Gather       Gather
        #       (idx=0)       (idx=1)
        #          |            |
        #      Unsqueeze   Unsqueeze   Unsqueeze (unsqueeze_for_concat)
        #              \        |       /
        #               \       |      /
        #                \      |     /
        #                 \     |    /
        #                  \    |   /
        #                   \   |  /
        #                    Concat
        #                   /   |   \
        #                  /    |    \
        #                 /     |     \
        #                /      |      \
        #               /     Shape     \
        #              /        |        \
        #             /         |         \
        #             \   ConstantOfShape  |
        #              \        |     |    |
        #               \      Mul    |    |
        #                \      |     |    |
        #                 \     |     |    |
        #                  \    |     |    |
        #                   \   |     |    |
        #                     Equal   |   /
        #                          \  |  /
        #                           Where
        #                             |   Unsqueeze (unsqueeze_for_expand)
        #                              \    /
        #                              Expand

        shape_1_name = f"{basename}/Shape_1"
        self.make_shape(shape_1_name, root_input, shape=[3] if self.exclude_embeds and input_ids_subgraph else [2])
        shape_2_name = f"{basename}/Shape_2"
        self.make_shape(shape_2_name, root_input, shape=[3] if self.exclude_embeds and input_ids_subgraph else [2])
        gather_1_name = f"{basename}/Gather_1"
        gather_1_inputs = [f"{shape_1_name}/output_0", "/model/constants/INT64/0"]
        self.make_gather(gather_1_name, gather_1_inputs, dtype=ir.DataType.INT64, shape=[], axis=0)
        gather_2_name = f"{basename}/Gather_2"
        gather_2_inputs = [f"{shape_2_name}/output_0", "/model/constants/INT64/1"]
        self.make_gather(gather_2_name, gather_2_inputs, dtype=ir.DataType.INT64, shape=[], axis=0)
        unsqueeze_1_name = f"{basename}/Unsqueeze_1"
        unsqueeze_1_inputs = [f"{gather_1_name}/output_0", "/model/constants/INT64/[0]"]
        self.make_unsqueeze(unsqueeze_1_name, unsqueeze_1_inputs, dtype=ir.DataType.INT64, shape=[1])
        unsqueeze_2_name = f"{basename}/Unsqueeze_2"
        unsqueeze_2_inputs = [f"{gather_2_name}/output_0", "/model/constants/INT64/[0]"]
        self.make_unsqueeze(unsqueeze_2_name, unsqueeze_2_inputs, dtype=ir.DataType.INT64, shape=[1])

        concat_name = f"{basename}/Concat" if not input_ids_subgraph else f"{basename}/Concat_1"
        concat_first_two_inputs = [f"{unsqueeze_1_name}/output_0", "/model/constants/INT64/[1]"]
        concat_last_two_inputs = (
            [f"{unsqueeze_for_concat}/output_0", f"{unsqueeze_2_name}/output_0"]
            if not input_ids_subgraph
            else [f"{unsqueeze_2_name}/output_0", f"{unsqueeze_for_concat}/output_0"]
        )
        concat_inputs = concat_first_two_inputs + concat_last_two_inputs
        self.make_concat(concat_name, concat_inputs, dtype=ir.DataType.INT64, shape=[4], axis=0)
        shape_3_name = f"{basename}/Shape_3"
        self.make_shape(shape_3_name, f"{concat_name}/output_0", shape=[1])
        constant_shape_name = (
            f"{basename}/ConstantOfShape" if not input_ids_subgraph else f"{basename}/ConstantOfShape_1"
        )
        constant_shape_value = ir.tensor([1], dtype=ir.DataType.INT64)
        self.make_constant_of_shape(
            constant_shape_name,
            f"{shape_3_name}/output_0",
            value=constant_shape_value,
            dtype=ir.DataType.INT64,
            shape=["unk"],
        )
        mul_name = f"{basename}/Mul"
        mul_inputs = [f"{constant_shape_name}/output_0", "/model/constants/INT64/-1"]
        self.make_mul(mul_name, mul_inputs, dtype=ir.DataType.INT64, shape=["unk"])
        equal_name = f"{basename}/Equal"
        equal_inputs = [f"{concat_name}/output_0", f"{mul_name}/output_0"]
        self.make_equal(equal_name, equal_inputs, shape=[4])

        where_name = f"{basename}/Where_1"
        where_inputs = [f"{equal_name}/output_0", f"{constant_shape_name}/output_0", f"{concat_name}/output_0"]
        self.make_where(where_name, where_inputs, dtype=ir.DataType.INT64, shape=[4])
        expand_name = f"{basename}/Expand"
        expand_inputs = [f"{unsqueeze_for_expand}/output_0", f"{where_name}/output_0"]
        expand_dtype = self.io_dtype if input_ids_subgraph else ir.DataType.INT64
        expand_shape = None if input_ids_subgraph else ["unk", "unk", "unk", "unk"]
        self.make_expand(expand_name, expand_inputs, dtype=expand_dtype, shape=expand_shape)

        return expand_name

    def make_attention_mask_reformatting_for_gqa(self):
        # Make nodes for the attention mask subgraph that calculates
        # attributes about the 2D attention mask to use in GroupQueryAttention
        #
        #                attention_mask
        #               /              \
        #          ReduceSum          Shape
        #         (keepdims=0)          |
        #              |                |
        #             Sub             Gather
        #              |                |
        #        Cast to int32    Cast to int32
        #              |                |
        #          seqlens_k      total_seq_len
        #            (1D)             (int)
        basename = "/model/attn_mask_reformat"
        attn_mask_basename = f"{basename}/attn_mask_subgraph"

        # Left path
        reduce_sum_name = f"{attn_mask_basename}/ReduceSum"
        reduce_sum_inputs = [self.input_names["attention_mask"], "/model/constants/INT64/[1]"]
        self.make_reduce_sum(reduce_sum_name, reduce_sum_inputs, dtype=ir.DataType.INT64, shape=["batch_size"])
        sub_name = f"{attn_mask_basename}/Sub"
        sub_inputs = [f"{reduce_sum_name}/output_0", "/model/constants/INT64/[1]"]
        self.make_sub(sub_name, sub_inputs, dtype=ir.DataType.INT64, shape=["batch_size"])
        cast_1_name = f"{attn_mask_basename}/Sub/Cast"
        self.make_cast(cast_1_name, f"{sub_name}/output_0", dtype=ir.DataType.INT32, shape=["batch_size"])

        # Right path
        shape_name = f"{attn_mask_basename}/Shape"
        self.make_shape(shape_name, self.input_names["attention_mask"], shape=[2])
        gather_name = f"{attn_mask_basename}/Gather"
        gather_inputs = [f"{shape_name}/output_0", "/model/constants/INT64/1"]
        self.make_gather(gather_name, gather_inputs, dtype=ir.DataType.INT64, shape=[], axis=0)
        cast_2_name = f"{attn_mask_basename}/Gather/Cast"
        self.make_cast(cast_2_name, f"{gather_name}/output_0", dtype=ir.DataType.INT32, shape=None)

        self.mask_attrs["seqlens_k"] = cast_1_name
        self.mask_attrs["total_seq_len"] = cast_2_name

    def make_position_ids_reformatting(self):
        # For most cases, position_ids are already properly formatted as 2D tensors
        # with int64 values matching input_ids shape, so we can use them directly
        return self.input_names["position_ids"]

    def make_aux_hidden_states(self):
        """Concatenate the tapped residual streams into the ``aux_hidden_states`` output."""
        if not self.aux_hidden_state_layers:
            return

        missing = [i for i in self.aux_hidden_state_layers if i not in self.aux_hidden_state_taps]
        if missing:
            raise ValueError(f"No residual-stream tap was emitted for aux_hidden_state_layers {missing}.")

        inputs = []
        for layer_id in self.aux_hidden_state_layers:
            name, dtype = self.aux_hidden_state_taps[layer_id]
            if dtype != self.io_dtype:
                cast_name = f"/model/aux_hidden_states/{layer_id}/Cast"
                self.make_cast(cast_name, name, self.io_dtype, shape=self.make_hidden_state_shape())
                name = f"{cast_name}/output_0"
            inputs.append(name)

        output = self.output_names["aux_hidden_states"]
        self.make_node("Concat", inputs=inputs, outputs=[output], name="/model/aux_hidden_states/Concat", axis=-1)
        self.make_value(output, self.io_dtype, shape=self.output_shapes["aux_hidden_states"])

    def make_postprocessing_nodes(self):
        # For most models, no postprocessing subgraph is needed
        return

    def get_mrope_owners(self, rotary_dim):
        """Map each rotary cache column to its temporal, height, or width position stream."""
        if rotary_dim <= 0 or rotary_dim % 2 != 0 or rotary_dim > self.head_size:
            raise ValueError("TRT-RTX MRoPE requires a positive, even rotary dimension no greater than the head size")
        half = rotary_dim // 2
        sections = self.rope_attrs["mrope_section"]
        layout = self.rope_attrs["mrope_layout"]
        if layout not in (0, 1) or len(sections) != 3 or any(s < 0 for s in sections) or sum(sections) != half:
            raise ValueError(
                "TRT-RTX MRoPE requires sectioned/interleaved layout and three non-negative sections "
                "summing to half the rotary dimension"
            )
        if layout == 0:
            return np.repeat(np.arange(3), sections)
        # H/W replace every third slot; remaining columns belong to the temporal stream.
        owners = np.zeros(half, dtype=np.int64)
        for dim in (1, 2):
            owners[dim : min(3 * sections[dim], half) : 3] = dim
        return owners

    def make_selected_counts(self, layer_id, selected_indices, capacity, packed):
        """Expand the indexer's -1 padding convention into executor counts."""
        basename = f"/model/layers.{layer_id}/attn/indexer/selected"
        valid = f"{basename}/GreaterOrEqual"
        selected_shape = ["num_tokens", capacity] if packed else ["batch_size", "sequence_length", capacity]
        self.make_greater_or_equal(
            valid,
            [selected_indices, "/model/constants/INT32/0"],
            selected_shape,
        )
        valid_int = f"{basename}/Where"
        self.make_where(
            valid_int,
            [f"{valid}/output_0", "/model/constants/INT32/1", "/model/constants/INT32/0"],
            ir.DataType.INT32,
            selected_shape,
        )
        counts = f"{basename}/ReduceSum"
        count_shape = ["num_tokens"] if packed else ["batch_size", "sequence_length"]
        self.make_reduce_sum(
            counts,
            [f"{valid_int}/output_0", "/model/constants/INT64/[-1]"],
            ir.DataType.INT32,
            count_shape,
        )
        return f"{counts}/output_0"
