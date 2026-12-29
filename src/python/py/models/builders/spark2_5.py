# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.  See License.txt in the project root for
# license information.
# --------------------------------------------------------------------------
"""Builder for Spark X2.5/X2.6 (Spark2_5ForCausalLM).

Hybrid 3:1 sliding/full attention (window 512), dual RoPE (sliding theta 1e4
full rotary; full theta 5e6 partial 0.25), headwise sigmoid output gate.
One config-driven code path covers X2.5/X2.6 x 1.7B/4B.
"""

from __future__ import annotations

import glob
import os
from types import SimpleNamespace

import torch
from safetensors import safe_open

from .base import Model


class Spark2_5Model(Model):  # noqa: N801
    def __init__(self, config, io_dtype, onnx_dtype, ep, cache_dir, extra_options):
        super().__init__(config, io_dtype, onnx_dtype, ep, cache_dir, extra_options)
        # Base does not define these attrs (grep base.py); read them from config here.
        self.has_output_gate = bool(getattr(config, "headwise_attn_output_gate", False))
        self.tie_word_embeddings = bool(getattr(config, "tie_word_embeddings", False))
        self.attention_bias = bool(getattr(config, "attention_bias", False))
        self.mlp_bias = bool(getattr(config, "mlp_bias", False))
        self.attention_attrs["scale"] = self.head_size**-0.5
        self.rope_local_theta = config.rope_local_base_freq
        self.global_rotary_dim = self.rope_attrs["rotary_embedding_dim"]
        self.rope_global_partial = self.rope_attrs["partial_rotary_factor"]
        # 0 means full rotary (base convention, see base.py make_rope_init).
        self.local_rotary_dim = int(self.head_size * self.rope_local_partial) if self.rope_local_partial != 1.0 else 0
        self.make_rotary_embedding_multi_cache()

    def make_config_init(self, config):
        # Base reads config._name_or_path; allow configs without HF metadata.
        if not hasattr(config, "_name_or_path"):
            config._name_or_path = ""
        super().make_config_init(config)

    def make_rope_init(self, config):
        if not getattr(config, "layer_types", None):
            raise ValueError("Spark2_5 requires config.layer_types (sliding_attention/full_attention per layer).")
        if len(config.layer_types) != config.num_hidden_layers:
            raise ValueError("Spark2_5 config.layer_types length must equal num_hidden_layers.")
        rope_parameters = getattr(config, "rope_parameters", None)
        if (
            not isinstance(rope_parameters, dict)
            or "full_attention" not in rope_parameters
            or "sliding_attention" not in rope_parameters
        ):
            raise ValueError("Spark2_5 requires rope_parameters with 'full_attention' and 'sliding_attention' entries.")
        full = rope_parameters["full_attention"]
        local = rope_parameters["sliding_attention"]
        for entry in (full, local):
            rope_type = entry.get("rope_type", "default")
            if rope_type != "default":
                raise NotImplementedError(f"The {rope_type} RoPE style is not currently supported for Spark2_5.")
        self.rope_local_partial = local.get("partial_rotary_factor", 1.0)
        config.rope_local_base_freq = local["rope_theta"]
        self.rope_attrs["theta"] = full["rope_theta"]
        # Base derives partial-rotary geometry from flat config attrs only, so
        # apply the full-attention profile here (0 means full rotary).
        partial = full.get("partial_rotary_factor", 1.0)
        self.rope_attrs["partial_rotary_factor"] = partial
        self.rope_attrs["rotary_embedding_dim"] = int(self.head_size * partial) if partial != 1.0 else 0
        # Base initializer reads the full-attention profile (theta + partial rotary).
        super().make_rope_init(SimpleNamespace(rope_parameters={"rope_type": "default", **full}))

    def make_rotary_embedding_multi_cache(self):
        self.cos_cache_global_name, self.sin_cache_global_name = "cos_cache_global", "sin_cache_global"
        super().make_rotary_embedding_caches(
            cos_cache_name=self.cos_cache_global_name, sin_cache_name=self.sin_cache_global_name
        )
        # Local layers use default (unscaled) RoPE with their own theta and partial factor.
        global_rope_attrs = self.rope_attrs
        self.rope_attrs = {
            **global_rope_attrs,
            "create_caches": True,
            "theta": self.rope_local_theta,
            "partial_rotary_factor": self.rope_local_partial,
            "rotary_embedding_dim": self.local_rotary_dim,
            "rescale_factors": 1,
            "mscale": 1,
            "mscale_policy": "",
        }
        self.rope_attrs.pop("rescale_inv_freq", None)
        self.cos_cache_local_name, self.sin_cache_local_name = "cos_cache_local", "sin_cache_local"
        super().make_rotary_embedding_caches(
            cos_cache_name=self.cos_cache_local_name, sin_cache_name=self.sin_cache_local_name
        )
        self.rope_attrs = global_rope_attrs

    def make_rotary_embedding_caches(self, **kwargs):
        is_global = self.window_size == -1
        self.rope_attrs["partial_rotary_factor"] = self.rope_global_partial if is_global else self.rope_local_partial
        self.rope_attrs["rotary_embedding_dim"] = self.global_rotary_dim if is_global else self.local_rotary_dim
        cos_cache_name = kwargs.get(
            "cos_cache_name", self.cos_cache_global_name if is_global else self.cos_cache_local_name
        )
        sin_cache_name = kwargs.get(
            "sin_cache_name", self.sin_cache_global_name if is_global else self.sin_cache_local_name
        )
        return super().make_rotary_embedding_caches(cos_cache_name=cos_cache_name, sin_cache_name=sin_cache_name)

    def is_fused_rope_supported(self):
        # Partial rotary on full-attention layers needs the standalone
        # RotaryEmbedding op (GQA fused rope has no rotary_embedding_dim).
        return False

    def is_packed_matmul_supported(self):
        # External RotaryEmbedding needs separate Q/K/V tensors (packed QKV only feeds q_path).
        return False

    def make_paged_attention_init(self):
        # Base paged init forces packed QKV regardless of is_packed_matmul_supported.
        raise NotImplementedError(
            "PagedAttention export is not supported for Spark2_5: it requires separate Q/K/V projections "
            "and packed-token RoPE handling."
        )

    def make_attention_output_proj(self, layer_id, attention, root_input, **kwargs):
        """Apply the headwise sigmoid gate before out_proj (modeling_spark.py:198-206).

        gate = sigmoid(g_proj(x)) shaped [B,S,H,1]; attn output [B,S,H,D] * gate.
        """
        if getattr(attention, "g_proj", None) is not None:
            h, d = self.num_attn_heads, self.head_size
            q_size = h * d
            token_shape = ["num_tokens"] if self.use_paged_attention else ["batch_size", "sequence_length"]
            batch_dims = [0] if self.use_paged_attention else [0, 0]
            p = f"/model/layers.{layer_id}/attn"

            g_matmul = self.make_matmul(attention.g_proj, f"{p}/g_proj/MatMul", root_input)
            g_path = f"{g_matmul}/output_0"
            # Bias Add mirrors base's o_proj pattern (base.py make_attention_output_proj).
            if attention.g_proj.bias is not None:
                g_add_name = f"{p}/g_proj/Add"
                self.make_add_bias(attention.g_proj.bias, g_add_name, root_input=g_path)
                g_path = f"{g_add_name}/output_0"
            g_shape = [*token_shape, h, 1]
            self.make_reshape(
                f"{p}/g_proj/Reshape",
                [g_path, f"/model/constants/INT64/{[*batch_dims, h, 1]}"],
                self.io_dtype,
                g_shape,
            )
            self.make_sigmoid(f"{p}/gate/Sigmoid", f"{p}/g_proj/Reshape/output_0", self.io_dtype, g_shape)

            o_shape = [*token_shape, h, d]
            self.make_reshape(
                f"{p}/gate/o_Reshape",
                [self.attention_attrs["o_path"], f"/model/constants/INT64/{[*batch_dims, h, d]}"],
                self.io_dtype,
                o_shape,
            )
            self.make_mul(
                f"{p}/gate/Mul",
                [f"{p}/gate/o_Reshape/output_0", f"{p}/gate/Sigmoid/output_0"],
                self.io_dtype,
                o_shape,
            )
            self.make_reshape(
                f"{p}/gate/Reshape_back",
                [f"{p}/gate/Mul/output_0", f"/model/constants/INT64/{[*batch_dims, q_size]}"],
                self.io_dtype,
                [*token_shape, q_size],
            )
            self.attention_attrs["o_path"] = f"{p}/gate/Reshape_back/output_0"

        super().make_attention_output_proj(layer_id, attention, root_input, **kwargs)

    def load_weights(self, input_path):
        if self.quant_type is not None or input_path.endswith(".gguf"):
            return super().load_weights(input_path)

        if self.adapter_path is not None:
            # This path skips base's post-load PEFT merge; adapters would be silently dropped.
            raise ValueError(
                "adapter_path is not supported with Spark2_5 safetensors loading; "
                "merge the adapter into the checkpoint first."
            )

        # `-i` gives a local directory; with `-m` input_path is empty and the
        # checkpoint repo is the one the config was read from (lfm2.py pattern).
        source = input_path or self.model_name_or_path
        if not os.path.isdir(source):
            from huggingface_hub import snapshot_download  # noqa: PLC0415

            source = snapshot_download(
                source,
                cache_dir=self.cache_dir,
                token=self.hf_token,
                revision=self.revision,
                allow_patterns=["*.safetensors", "*.json"],
            )

        config = SimpleNamespace(
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            vocab_size=self.vocab_size,
            num_hidden_layers=self.num_layers,
            num_attention_heads=self.num_attn_heads,
            num_key_value_heads=self.num_kv_heads,
            head_dim=self.head_size,
            attention_bias=self.attention_bias,
            mlp_bias=self.mlp_bias,
            headwise_attn_output_gate=self.has_output_gate,
        )
        with torch.device("meta"):
            model = Spark2_5ForCausalLM(config)

        state_dict = {}
        for shard in sorted(glob.glob(os.path.join(source, "*.safetensors"))):
            with safe_open(shard, framework="pt") as f:
                for key in f.keys():  # noqa: SIM118 -- safetensors handles are not iterable
                    # Drop layers beyond the (possibly truncated) layer count (gemma.py pattern).
                    if key.startswith("model.layers.") and int(key.split(".")[2]) >= self.num_layers:
                        continue
                    new_key = key
                    if key == "model.embedding.weight":
                        new_key = "model.embed_tokens.weight"
                    elif ".self_attn.q_k_v_proj." in key:
                        new_key = key.replace("q_k_v_proj", "qkv_proj")
                    state_dict[new_key] = f.get_tensor(key)
        if self.tie_word_embeddings:
            state_dict["lm_head.weight"] = state_dict["model.embed_tokens.weight"]

        model.load_state_dict(state_dict, strict=True, assign=True)
        return model


class Spark2_5RMSNorm(torch.nn.Module):  # noqa: N801
    def __init__(self, hidden_size):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(hidden_size))


class Spark2_5Attention(torch.nn.Module):  # noqa: N801
    def __init__(self, config):
        super().__init__()
        q_dim = config.num_attention_heads * config.head_dim
        kv_dim = config.num_key_value_heads * config.head_dim
        self.qkv_proj = torch.nn.Linear(config.hidden_size, q_dim + 2 * kv_dim, bias=config.attention_bias)
        self.out_proj = torch.nn.Linear(q_dim, config.hidden_size, bias=config.attention_bias)
        self.g_proj = (
            torch.nn.Linear(config.hidden_size, config.num_attention_heads, bias=config.attention_bias)
            if config.headwise_attn_output_gate
            else None
        )


class Spark2_5MLP(torch.nn.Module):  # noqa: N801
    def __init__(self, config):
        super().__init__()
        self.gate_proj = torch.nn.Linear(config.hidden_size, config.intermediate_size, bias=config.mlp_bias)
        self.up_proj = torch.nn.Linear(config.hidden_size, config.intermediate_size, bias=config.mlp_bias)
        self.down_proj = torch.nn.Linear(config.intermediate_size, config.hidden_size, bias=config.mlp_bias)


class Spark2_5DecoderLayer(torch.nn.Module):  # noqa: N801
    # Class name must end with "DecoderLayer" for base.is_layer (base.py:7148).
    def __init__(self, config):
        super().__init__()
        self.self_attn = Spark2_5Attention(config)
        self.mlp = Spark2_5MLP(config)
        self.input_layernorm = Spark2_5RMSNorm(config.hidden_size)
        self.post_attention_layernorm = Spark2_5RMSNorm(config.hidden_size)


class Spark2_5InnerModel(torch.nn.Module):  # noqa: N801
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = torch.nn.ModuleList([Spark2_5DecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = Spark2_5RMSNorm(config.hidden_size)


class Spark2_5ForCausalLM(torch.nn.Module):  # noqa: N801
    def __init__(self, config):
        super().__init__()
        self.model = Spark2_5InnerModel(config)
        self.lm_head = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)
