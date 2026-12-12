# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.  See License.txt in the project root for
# license information.
# --------------------------------------------------------------------------
# Modifications Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Portions of this file consist of AI generated content.
# --------------------------------------------------------------------------
"""
Run the model builder to create the desired ONNX model.
"""

import argparse
import json
import os
import textwrap
from pathlib import Path
from typing import Any

import onnx_ir as ir
import torch
from builder_config import (
    apply_runtime_config,
    export_component_package,
    load_json_object,
    normalize_builder_config,
    plan_component_package,
    validate_component_backbone_destination,
    validate_model_dependent_config,
)
from builders import (
    BailingMoeV3Model,
    BailingVLModel,
    ChatGLMModel,
    ErnieModel,
    Gemma2Model,
    Gemma3Model,
    Gemma4Model,
    Gemma4MoEModel,
    GemmaModel,
    GPTOSSModel,
    GraniteModel,
    GraniteMoEHybridModel,
    HunyuanDenseV1Model,
    InternLM2Model,
    LFM2AudioModel,
    LFM2Model,
    LFM2MoEModel,
    LFM2VLModel,
    LFM3AudioModel,
    LFM3Model,
    LFM3VLModel,
    LlamaModel,
    Mistral3TextModel,
    MistralModel,
    Model,
    NemotronModel,
    NemotronParseModel,
    OLMoModel,
    Phi3MiniLongRoPEModel,
    Phi3MiniModel,
    Phi3MoELongRoPEModel,
    Phi3SmallLongRoPEModel,
    Phi3SmallModel,
    Phi3VModel,
    Phi4MMModel,
    PhiModel,
    Qwen3Model,
    Qwen3VLTextModel,
    Qwen4ExpModel,
    Qwen25VLTextModel,
    QwenModel,
    SmolLM3Model,
    VideoChatFlashQwenModel,
    WhisperModel,
)
from builders.non_generative import (
    configure_model_specific_export,
    prepare_model_specific_hf,
    validate_model_specific_components,
)
from builders.qwen3_5 import Qwen35Model, Qwen35MoEModel
from loaders.resolver import resolve_input
from model_builder_telemetry import ModelBuilderTelemetry
from quantization import KV_CACHE_QUANT_SCHEMES, QuantConfig, default_io_dtype
from transformers import AutoConfig, AutoTokenizer


def add_special_token_ids(config, tokenizer):
    """Add supported tool-call and reasoning token IDs to a model config."""
    token_options = {
        "bot_token_id": ("<tool_call>", "<|tool_call|>"),
        "eot_token_id": ("</tool_call>", "<|/tool_call|>"),
        "bor_token_id": ("<think>",),
        "eor_token_id": ("</think>",),
    }
    vocabulary = tokenizer.get_vocab()

    for attribute, candidates in token_options.items():
        for token in candidates:
            if token in vocabulary:
                setattr(config, attribute, int(vocabulary[token]))
                break


def parse_hf_token(hf_token):
    """
    Returns the authentication token needed for Hugging Face.
    Token is obtained either from the user or the environment.
    """
    if hf_token.lower() in {"false", "0"}:
        # Default is `None` for disabling authentication
        return None

    if hf_token.lower() in {"true", "1"}:
        # Return token in environment
        return True

    # Return user-provided token as string
    return hf_token


def get_hf_details(model_name, input_path, cache_dir, extra_options):
    """
    Get Hugging Face details based on the provided inputs
    """
    # Resolve URI sources (e.g. oci://) to local paths, once
    model_name, input_path = resolve_input(model_name), resolve_input(input_path)

    # Load model config
    extra_kwargs = {} if os.path.isdir(input_path) else {"cache_dir": cache_dir}
    if revision := extra_options.get("base_revision"):
        extra_kwargs["revision"] = revision
    hf_name = input_path if os.path.isdir(input_path) else model_name
    model_specific_hf = extra_options.get("_model_specific_hf", {})
    if model_specific_hf:
        hf_name = model_specific_hf["base_model"]
    hf_token = extra_options.get("hf_token", True)
    hf_remote = extra_options.get("hf_remote", False)

    try:
        config = AutoConfig.from_pretrained(hf_name, token=hf_token, trust_remote_code=hf_remote, **extra_kwargs)
    except ValueError:
        # These composite configurations do not require remote modeling code.
        config = BailingVLModel.load_config(hf_name, token=hf_token, **extra_kwargs)
        if config is None:
            config = LFM2AudioModel.load_config(hf_name, token=hf_token, **extra_kwargs)
        if config is None:
            raise
    tokenizer_name = model_specific_hf.get("tokenizer", hf_name)
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name, token=hf_token, trust_remote_code=hf_remote, **extra_kwargs
    )
    add_special_token_ids(config, tokenizer)
    if extra_options.get("adapter_path", False):
        from peft import PeftConfig

        adapter_source = (
            model_specific_hf.get("adapter")
            or extra_options["adapter_path"]
        )
        adapter_kwargs = {} if os.path.isdir(adapter_source) else {"cache_dir": cache_dir}
        peft_config = PeftConfig.from_pretrained(
            adapter_source,
            token=hf_token,
            trust_remote_code=hf_remote,
            **adapter_kwargs,
        )
        config.update(peft_config.__dict__)

    # Store Hugging Face details in dict
    hf_details = {
        "extra_kwargs": extra_kwargs,
        "hf_name": hf_name,
        "hf_config": config,
        "input_path": input_path,
    }
    return hf_details


def validate_paged_cache_config(dynamic_batching, execution_provider):
    # An explicit capacity and a utilization factor select incompatible cache-sizing policies.
    if "num_blocks" in dynamic_batching and "gpu_utilization_factor" in dynamic_batching:
        raise ValueError("num_blocks and gpu_utilization_factor are mutually exclusive.")
    if execution_provider == "webgpu":
        num_blocks = dynamic_batching.get("num_blocks")
        if isinstance(num_blocks, bool) or not isinstance(num_blocks, int) or num_blocks <= 0:
            raise ValueError("WebGPU paged attention requires num_blocks to be a positive integer.")


def check_extra_options(
    model_name,
    input_path,
    output_dir,
    precision,
    execution_provider,
    cache_dir,
    extra_options,
):
    """
    Check key-value pairs and set values correctly
    """
    bools = [
        "is_symmetric",
        "exclude_embeds",
        "exclude_lm_head",
        "include_hidden_states",
        "enable_cuda_graph",
        "enable_dml_graph",
        "enable_webgpu_graph",
        "use_8bits_moe",
        "use_qdq",
        "use_webgpu_fp32",
        "use_cuda_bf16",
        "shared_embeddings",
        "hf_remote",
        "prune_lm_head",
        "use_paged_attention",
        "windowed_kv_cache",
        "text_only",
        "enable_cuda_fpa_intb_gemm",
        "exclude_mtp",
        "use_device_allocator_for_initializers",
    ]

    for key in bools:
        if key in extra_options:
            if isinstance(extra_options[key], bool):
                continue
            if extra_options[key] in {"false", "False", "0"}:
                extra_options[key] = False
            elif extra_options[key] in {"true", "True", "1"}:
                extra_options[key] = True
            else:
                raise ValueError(f"{key} must be false/False/0 or true/True/1.")

    if "state_window" in extra_options:
        try:
            state_window = int(extra_options["state_window"])
        except (TypeError, ValueError) as e:
            raise ValueError("state_window must be a non-negative integer.") from e
        if state_window < 0:
            raise ValueError("state_window must be a non-negative integer.")
        extra_options["state_window"] = state_window

    if "state_update_capacity" in extra_options:
        # The kernel packs every captured transition into one fixed-width capsule per layer, so the
        # number of tokens a single forward can record is bounded by that capsule. Keep this limit
        # synchronized with kMaxStateUpdateCapacity in src/config.cpp and the model-builder README.
        max_state_update_capacity = 8
        message = f"state_update_capacity must be an integer from 0 through {max_state_update_capacity}."
        try:
            state_update_capacity = int(extra_options["state_update_capacity"])
        except (TypeError, ValueError) as e:
            raise ValueError(message) from e
        if not 0 <= state_update_capacity <= max_state_update_capacity:
            raise ValueError(message)
        if state_update_capacity and not extra_options.get("use_paged_attention", False):
            raise ValueError("state_update_capacity requires use_paged_attention=true.")
        extra_options["state_update_capacity"] = state_update_capacity

    if "max_draft_tokens" in extra_options:
        message = "max_draft_tokens must be an integer between 1 and 16."
        try:
            max_draft_tokens = int(str(extra_options["max_draft_tokens"]).strip())
        except (TypeError, ValueError) as e:
            raise ValueError(message) from e
        if not 1 <= max_draft_tokens <= 16:
            raise ValueError(message)
        extra_options["max_draft_tokens"] = max_draft_tokens

    if "mtp_quant_config" in extra_options:
        mtp_quant_config = extra_options["mtp_quant_config"]
        if not isinstance(mtp_quant_config, QuantConfig):
            mtp_quant_data = load_json_object(mtp_quant_config, "mtp_quant_config")
            wrapped_data = mtp_quant_data.get("quantization", mtp_quant_data)
            checkpoint_policy_explicit = "checkpoint_policy" in wrapped_data
            mtp_quant_config = QuantConfig.from_dict(mtp_quant_data)
            if not checkpoint_policy_explicit:
                mtp_quant_config.checkpoint_policy = "requantize"
        extra_options["mtp_quant_config"] = mtp_quant_config

    if extra_options.get("use_paged_attention", False):
        incompatible_options = [
            key
            for key in ("exclude_lm_head",)
            if extra_options.get(key, False)
        ]
        if incompatible_options:
            raise ValueError(
                "use_paged_attention cannot be combined with " + ", ".join(incompatible_options) + "."
            )

        for key in ("paged_block_size", "paged_chunk_size", "max_batch_size", "max_scheduled_tokens", "num_blocks"):
            if key not in extra_options:
                continue
            try:
                value = int(extra_options[key])
            except (TypeError, ValueError) as e:
                raise ValueError(f"{key} must be a positive integer.") from e
            if value <= 0:
                raise ValueError(f"{key} must be a positive integer.")
            extra_options[key] = value

        # Mirrors CheckInputs in onnxruntime paged_attention_helper.h, which is the only hard
        # bound. ORT's FlashAttention path wants block_size % tile == 0 on top of it, where tile
        # is 256 for head_size <= 64, 128 for head_size <= 128 and 64 above that, and falls back
        # to another backend otherwise. That is a throughput choice per head size, not a validity
        # rule, and the head sizes involved are not known here, so only the op-level rule is
        # enforced.
        # TODO: give a block drafter its own block size, so a target can take a small vLLM-style
        # page (16 tokens) without moving the drafter off its own FlashAttention tile.
        block_size = extra_options.get("paged_block_size")
        if block_size is not None and (block_size < 16 or block_size & (block_size - 1) != 0):
            raise ValueError("paged_block_size must be a power of two and at least 16.")
        if extra_options.get("max_batch_size", 1) > 256:
            raise ValueError("max_batch_size must be at most 256.")
        if "gpu_utilization_factor" in extra_options:
            try:
                gpu_utilization_factor = float(extra_options["gpu_utilization_factor"])
            except (TypeError, ValueError) as e:
                raise ValueError("gpu_utilization_factor must be greater than 0 and at most 1.") from e
            if not 0 < gpu_utilization_factor <= 1:
                raise ValueError("gpu_utilization_factor must be greater than 0 and at most 1.")
            extra_options["gpu_utilization_factor"] = gpu_utilization_factor

        runtime_batching = extra_options.get("_runtime_config", {}).get("engine", {}).get("dynamic_batching", {})
        cache_config = {
            key: extra_options[key] for key in ("num_blocks", "gpu_utilization_factor") if key in extra_options
        }
        cache_config.update(runtime_batching)
        validate_paged_cache_config(cache_config, execution_provider)
    else:
        engine_only_options = [
            key for key in ("max_scheduled_tokens", "num_blocks") if key in extra_options
        ]
        if engine_only_options:
            raise ValueError(
                ", ".join(engine_only_options) + " require use_paged_attention=true."
            )

    if "hf_token" in extra_options:
        extra_options["hf_token"] = parse_hf_token(extra_options["hf_token"])

    if extra_options.get("op_types_to_quantize", False):
        op_types = extra_options["op_types_to_quantize"]
        extra_options["op_types_to_quantize"] = (
            tuple(op_types.split("/")) if isinstance(op_types, str) else tuple(op_types)
        )

    if extra_options.get("nodes_to_exclude", False):
        excluded = extra_options["nodes_to_exclude"]
        extra_options["nodes_to_exclude"] = excluded.split(",") if isinstance(excluded, str) else list(excluded)

    for key, allowed in (("qmoe_weights_prepacked", (-1, 0, 1)), ("matmulnbits_weights_prepacked", (0, 1, 2))):
        if key in extra_options:
            extra_options[key] = int(extra_options[key])
            if extra_options[key] not in allowed:
                raise ValueError(f"{key} must be one of {allowed}.")

    # `moe_quant_type` is the single option that selects the MoE quantization scheme. It replaces the
    # older per-type flags (`use_8bits_moe``) so new schemes can be added without a new flag.
    supported_moe_quant_types = {"int2", "int4", "int8", "mxfp4", "nvfp4"}

    # Backward compatibility: `use_8bits_moe` is deprecated in favor of `moe_quant_type`.
    if "use_8bits_moe" in extra_options:
        print("WARNING: 'use_8bits_moe' is deprecated. Use 'moe_quant_type=int8' (or 'moe_quant_type=int4') instead.")
        if "moe_quant_type" not in extra_options:
            extra_options["moe_quant_type"] = "int8" if extra_options["use_8bits_moe"] else "int4"

    if "moe_quant_type" in extra_options:
        moe_quant_type = extra_options["moe_quant_type"]
        if moe_quant_type not in supported_moe_quant_types:
            raise ValueError(
                f"moe_quant_type must be one of {sorted(supported_moe_quant_types)}, got '{moe_quant_type}'."
            )
        if moe_quant_type in ("mxfp4", "nvfp4"):
            if execution_provider != "cuda":
                raise ValueError(
                    f"moe_quant_type={moe_quant_type} is only supported on the CUDA EP, got ep='{execution_provider}'."
                )
        if moe_quant_type == "mxfp4":
            if not (precision in ("int4", "int8") and extra_options.get("is_symmetric", True)):
                raise ValueError(
                    "moe_quant_type=mxfp4 requires building with symmetric int4 or int8 precision: the integer "
                    "build precision exports the quantized QMoE op, and the FP4 scheme sets only the MoE expert "
                    "weights to the FP4 encoding."
                )

    if extra_options.get("moe_quant_type") == "int2":
        if execution_provider != "cuda":
            raise ValueError("INT2 QMoE is only supported on the CUDA EP.")
        qmoe_block_size = int(extra_options.get("qmoe_block_size", 32))
        if qmoe_block_size not in (64, 128):
            raise ValueError("INT2 CUDA QMoE requires qmoe_block_size=64 or 128.")

    if extra_options.get("exclude_lm_head", False) and extra_options.get("include_hidden_states", False):
        # 'exclude_lm_head' is for when 'hidden_states' are outputted and 'logits' are not outputted
        # 'include_hidden_states' is for when 'hidden_states' are outputted and 'logits' are outputted
        raise ValueError(
            "Both 'exclude_lm_head' and 'include_hidden_states' cannot be used together. Please use only one of them at once."
        )

    if execution_provider == "NvTensorRtRtx":
        extra_options["use_qdq"] = True

    if precision == "int8" and extra_options.get("use_qdq", False):
        # 8-bit MatMulNBits is only supported in QOperator format, not QDQ.
        raise NotImplementedError("int8 precision does not support the QDQ format (use_qdq). Use QOperator (the default).")

    if "kv_cache_quant_scheme" in extra_options:
        quant_scheme = extra_options["kv_cache_quant_scheme"].lower()
        if quant_scheme not in KV_CACHE_QUANT_SCHEMES:
            raise ValueError(
                f"kv_cache_quant_scheme must be one of {sorted(KV_CACHE_QUANT_SCHEMES)}, "
                f"got '{extra_options['kv_cache_quant_scheme']}'"
            )
        if quant_scheme != "none" and execution_provider not in {"cpu", "cuda"}:
            raise ValueError(
                "Quantized KV cache is only supported for the CPU and CUDA execution providers. "
                f"Got execution_provider='{execution_provider}'."
            )
        extra_options["kv_cache_quant_scheme"] = quant_scheme

    if "kv_cache_rotation" in extra_options:
        rotation = extra_options["kv_cache_rotation"].lower()
        if rotation not in {"none", "hadamard"}:
            raise ValueError("kv_cache_rotation must be none or hadamard.")
        extra_options["kv_cache_rotation"] = rotation

    # Get Hugging Face details and temporarily set in extra options for use in `create_model`
    hf_details = get_hf_details(model_name, input_path, cache_dir, extra_options)
    config = hf_details["hf_config"]
    extra_options["hf_details"] = hf_details

    if extra_options.get("use_paged_attention", False) and extra_options.get("exclude_embeds", False):
        if not (
            getattr(config, "model_type", None) in {"bailing_moe_v3_vl", "qwen3_5", "qwen3_5_moe", "qwen4_exp"}
            and getattr(config, "vision_config", None) is not None
            and not extra_options.get("text_only", False)
        ):
            raise ValueError("use_paged_attention with exclude_embeds requires a complete supported vision composite.")

    if (
        execution_provider == "webgpu"
        and extra_options.get("use_paged_attention", False)
        and getattr(config, "attn_logit_softcapping", 0.0) not in (None, 0.0)
    ):
        raise ValueError("WebGPU paged attention does not support non-zero attention softcap.")

    if "num_hidden_layers" in extra_options:
        num_hidden_layers = int(extra_options["num_hidden_layers"])
        layer_types = getattr(config, "layer_types", None)
        if layer_types is not None and len(layer_types) < num_hidden_layers:
            raise ValueError(
                f"layer_types has {len(layer_types)} entries, but {num_hidden_layers} layers were requested"
            )
        extra_options["num_hidden_layers"] = num_hidden_layers

    quantization_config = getattr(config, "quantization_config", {})
    if quantization_config.get("quant_method") == "fp8":
        if getattr(config, "model_type", None) not in {
            "qwen4_exp",
            "qwen4_exp_text",
            "bailing_hybrid",
            "bailing_moe_v3_vl",
        }:
            raise ValueError("Native FP8 checkpoint export is currently supported only for Qwen3.8 and BailingMoeV3.")
        if execution_provider not in {"cuda", "webgpu"}:
            raise ValueError("Native Qwen3.8/BailingMoeV3 FP8 checkpoint export requires the CUDA or WebGPU EP.")
    if quantization_config.get("quant_method") in {"modelopt", "compressed-tensors"} and getattr(
        config, "model_type", None
    ) not in {"bailing_hybrid", "bailing_moe_v3_vl"}:
        if execution_provider != "cuda":
            raise ValueError("ModelOpt FP8/NVFP4 checkpoints are only supported on the CUDA EP.")
        if extra_options.get("moe_quant_type", "nvfp4") != "nvfp4":
            raise ValueError("ModelOpt checkpoints require moe_quant_type=nvfp4 to preserve the original experts.")
        extra_options["moe_quant_type"] = "nvfp4"

    state_window = int(extra_options.get("state_window", 0))
    if state_window >= 0:
        extra_options["state_window"] = state_window
    else:
        raise ValueError("state_window must be >= 0")

    # Weight sharing (shared_embeddings=true) reuses a single matrix for both the input
    # embedding and the LM head. This is only valid when the model actually ties them.
    hf_tie_word_embeddings = bool(getattr(config, "tie_word_embeddings", False))

    # Resolve shared_embeddings: use explicit value if provided, otherwise default to whether model ties embeddings
    if "shared_embeddings" not in extra_options:
        extra_options["shared_embeddings"] = hf_tie_word_embeddings

    if extra_options["shared_embeddings"]:
        # For an untied model (config.tie_word_embeddings is False) the token embedding and LM head are
        # distinct weights, so tying them would make the embedding read from the wrong matrix and
        # silently export a broken model (e.g. gpt-oss-20b generating gibberish). Reject the
        # combination up front instead of producing a corrupt model.
        if not hf_tie_word_embeddings:
            raise ValueError(
                "shared_embeddings=true requires a model that ties its input and output embeddings, "
                "but this model's config has tie_word_embeddings=false (the token embedding and LM head "
                "are separate weights). Sharing them would corrupt the exported model. Remove "
                "shared_embeddings=true from --extra_options for this model."
            )

    embedding_quant_type = extra_options.get("embedding_quant_type")
    if embedding_quant_type is not None and embedding_quant_type not in {"int4", "int8"}:
        raise ValueError("embedding_quant_type must be one of: int4, int8")

    if extra_options["shared_embeddings"] or embedding_quant_type is not None:
        op_types_to_quantize = extra_options.get("op_types_to_quantize", ())

        if "MatMul" not in op_types_to_quantize:
            op_types_to_quantize += ("MatMul",)

        if "Gather" not in op_types_to_quantize:
            op_types_to_quantize += ("Gather",)

        extra_options["op_types_to_quantize"] = op_types_to_quantize


def parse_extra_options(
    model_name,
    input_path,
    output_dir,
    precision,
    execution_provider,
    cache_dir,
    extra_options,
    builder_config_version=None,
    target_options=None,
    drafter_options=None,
    speculative_options=None,
    runtime_config=None,
    search=None,
    component_options=None,
):
    """
    Parse CLI KEY=VALUE options and normalize the structured envelope.

    Structured keyword arguments may be dictionaries, inline JSON, or JSON file
    paths. extra_options itself remains a list of KEY=VALUE strings. This step
    also loads Hugging Face metadata required by create_model; it is not a
    checkpoint-free validation API.
    """
    kv_pairs = {}

    if extra_options:
        for kv_str in extra_options:
            if "=" not in kv_str:
                raise ValueError(f"extra option must be KEY=VALUE, got '{kv_str}'")
            key, value = kv_str.split("=", 1)
            kv_pairs[key.strip()] = value.strip()

    effective_config = normalize_builder_config(
        precision,
        execution_provider,
        kv_pairs,
        builder_config_version=builder_config_version,
        target_options=target_options,
        drafter_options=drafter_options,
        speculative_options=speculative_options,
        runtime_config=runtime_config,
        search=search,
        component_options=component_options,
    )
    kv_pairs = effective_config.extra_options
    if effective_config.component_options is not None and effective_config.component_options.model_source is not None:
        base_source = input_path if os.path.isdir(input_path) else model_name
        prepare_model_specific_hf(effective_config.component_options, kv_pairs, base_source)
    print(f"Extra options: {kv_pairs}")
    check_extra_options(
        model_name,
        input_path,
        output_dir,
        effective_config.precision,
        execution_provider,
        cache_dir,
        kv_pairs
    )
    if "hf_details" in kv_pairs:
        validate_model_dependent_config(effective_config, kv_pairs["hf_details"]["hf_config"])
    kv_pairs["_effective_builder_config"] = effective_config
    return kv_pairs


def set_io_dtype(precision, execution_provider, extra_options) -> ir.DataType:
    """
    Set the input/output precision of the ONNX model based on the provided precision and execution provider.
    """
    return {
        "fp32": ir.DataType.FLOAT,
        "bf16": ir.DataType.BFLOAT16,
        "fp16": ir.DataType.FLOAT16,
    }[default_io_dtype(precision, execution_provider, extra_options)]


def set_onnx_dtype(precision: str, extra_options: dict[str, Any]) -> ir.DataType:
    """
    Set the ONNX model's internal precision based on the provided precision and extra options.
    """
    if precision == "int4":
        return ir.DataType.INT4 if extra_options.get("is_symmetric", True) else ir.DataType.UINT4

    if precision == "int8":
        return ir.DataType.INT8 if extra_options.get("is_symmetric", True) else ir.DataType.UINT8

    to_onnx_dtype = {
        "fp32": ir.DataType.FLOAT,
        "fp16": ir.DataType.FLOAT16,
        "bf16": ir.DataType.BFLOAT16,
    }
    return to_onnx_dtype[precision]


def checkpoint_weight_formats(quantization_config) -> set[tuple[int, str]]:
    """Return the weight formats a prequantized checkpoint declares, as ``{(bits, kind)}``.

    ``kind`` is ``"int"`` or ``"float"``. An empty set means the checkpoint states its format
    in a shape this function does not read, in which case callers must not infer a mismatch.
    """
    # ModelOpt names the whole checkpoint's format in `quant_algo` instead of per-group metadata.
    modelopt_algos = {
        "FP8": (8, "float"),
        "FP8_PB_WO": (8, "float"),
        "NVFP4": (4, "float"),
        "NVFP4_AWQ": (4, "float"),
        "W4A8_AWQ": (4, "int"),
        "INT4_AWQ": (4, "int"),
        "INT8_SQ": (8, "int"),
    }
    formats = set()
    for group in (quantization_config.get("config_groups") or {}).values():
        weights = (group or {}).get("weights") or {}
        if "num_bits" in weights:
            formats.add((int(weights["num_bits"]), str(weights.get("type") or "int")))
    if not formats:
        algo = modelopt_algos.get(str(quantization_config.get("quant_algo") or "").upper())
        if algo:
            formats.add(algo)
    if not formats and "bits" in quantization_config:
        formats.add((int(quantization_config["bits"]), "int"))
    return formats


def warn_if_checkpoint_overrides_precision(config, precision, onnx_dtype):
    """Say so when ``--precision`` cannot reach weights the checkpoint already quantized.

    Model Builder re-exports a prequantized checkpoint's tensors in their own format, so
    ``--precision int4`` against, say, an FP8/NVFP4 checkpoint only quantizes whatever that
    checkpoint left in floating point. That is a legitimate mixed build rather than an error,
    but it is otherwise silent: the only giveaway is an artifact far larger than an int4 model.
    """
    quantization_config = getattr(config, "quantization_config", None)
    quantized_dtypes = {ir.DataType.INT4, ir.DataType.UINT4, ir.DataType.INT8, ir.DataType.UINT8}
    if not quantization_config or onnx_dtype not in quantized_dtypes:
        return
    requested_bits = 4 if onnx_dtype in {ir.DataType.INT4, ir.DataType.UINT4} else 8
    formats = checkpoint_weight_formats(quantization_config)
    if not formats or formats == {(requested_bits, "int")}:
        return

    described = ", ".join(f"{bits}-bit {kind}" for bits, kind in sorted(formats))
    method = quantization_config.get("quant_method", "prequantized")
    print(
        f"WARNING: this is a '{method}' checkpoint whose weights are already {described}. Model Builder "
        f"re-exports those tensors unchanged, so `--precision {precision}` reaches only the parts of the "
        f"model the checkpoint left unquantized. Build from an unquantized checkpoint to quantize "
        f"everything to {precision}."
    )


@torch.no_grad
def create_model(
    model_name,
    input_path,
    output_dir,
    precision,
    execution_provider,
    cache_dir,
    *,
    disable_telemetry=False,
    **extra_options,
):
    """Export using options prepared by parse_extra_options.

    A standalone structured call still needs prepared hf_details. Python callers
    must supply the positional precision argument (None is allowed for an
    explicit target weight type), even when the CLI permits omitting it.
    """
    if disable_telemetry:
        os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    telemetry = ModelBuilderTelemetry()
    try:
        input_path = os.fsdecode(input_path) if input_path else input_path
        effective_config = extra_options.pop("_effective_builder_config", None)
        structured = {
            key: extra_options.pop(key)
            for key in (
                "builder_config_version",
                "target_options",
                "drafter_options",
                "speculative_options",
                "runtime_config",
                "search",
                "component_options",
            )
            if key in extra_options
        }
        if effective_config is None and structured:
            effective_config = normalize_builder_config(
                precision,
                execution_provider,
                extra_options,
                **structured,
            )
            extra_options = effective_config.extra_options
        if effective_config is not None:
            precision = effective_config.precision

        # Update name alias for TRT-RTX
        if execution_provider == "NvTensorRtRtx":
            execution_provider = "trt-rtx"
            extra_options["use_qdq"] = True

        # Create cache and output directories
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(cache_dir, exist_ok=True)

    # Load Hugging Face details
    try:
        hf_details = extra_options.pop("hf_details")
    except KeyError:
        raise Exception("Hugging Face details not found in extra_options. Please call `parse_extra_options` before `create_model`.")
    extra_kwargs = hf_details.pop("extra_kwargs")
    hf_name = hf_details.pop("hf_name")
    config = hf_details.pop("hf_config")
    # Local path from `get_hf_details`, after any URI resolution
    input_path = hf_details.pop("input_path", input_path)
    if effective_config is not None:
        validate_model_dependent_config(effective_config, config)
        if (
            effective_config.component_options is not None
            and effective_config.component_options.model_source is not None
        ):
            configure_model_specific_export(effective_config.component_options, config, extra_options)

    # Set input/output precision of ONNX model
    quant_config = extra_options.get("_quant_config")
    if quant_config is not None:
        io_dtype, onnx_dtype = quant_config.to_onnx_dtypes()
    else:
        io_dtype = set_io_dtype(precision, execution_provider, extra_options)
        onnx_dtype = set_onnx_dtype(precision, extra_options)
    config_only = extra_options.get("config_only", False)

    # List architecture options in alphabetical order
    if config.architectures[0] == "BailingMoeV3ForCausalLM":
        onnx_model = BailingMoeV3Model(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        onnx_model.model_type = "bailing_hybrid"
    elif config.architectures[0] == "BailingMoeV3VLForConditionalGeneration":
        onnx_model = BailingVLModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
    elif config.architectures[0] == "ChatGLMForConditionalGeneration" or config.architectures[0] == "ChatGLMModel":
        # Quantized ChatGLM model has ChatGLMForConditionalGeneration as architecture whereas HF model as the latter
        config.bos_token_id = 1
        config.hidden_act = "swiglu"
        onnx_model = ChatGLMModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        onnx_model.model_type = "chatglm"
    elif config.architectures[0] == "Ernie4_5ForCausalLM":
        onnx_model = ErnieModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
    elif config.architectures[0] == "GemmaForCausalLM":
        onnx_model = GemmaModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
    elif config.architectures[0] == "Gemma2ForCausalLM":
        print("WARNING: This model loses accuracy with float16 precision. It is recommended to set `--precision bf16` or `--precision int4 --extra_options use_cuda_bf16=true` by default.")
        onnx_model = Gemma2Model(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
    elif config.architectures[0] == "Gemma3ForCausalLM":
        print("WARNING: This model loses accuracy with float16 precision. It is recommended to set `--precision bf16` or `--precision int4 --extra_options use_cuda_bf16=true` by default.")
        onnx_model = Gemma3Model(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        onnx_model.model_type = "gemma3_text"
    elif config.architectures[0] == "Gemma3ForConditionalGeneration":
        print("WARNING: This model loses accuracy with float16 precision. It is recommended to set `--precision bf16` or `--precision int4 --extra_options use_cuda_bf16=true` by default.")
        onnx_model = Gemma3Model(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        if not onnx_model.exclude_embeds:
            onnx_model.model_type = "gemma3_vl_text"
    elif config.architectures[0] == "Gemma4ForConditionalGeneration":
        print("WARNING: This model loses accuracy with float16 precision. It is recommended to set `--precision bf16` or `--precision int4 --extra_options use_cuda_bf16=true` by default.")
        print("WARNING: This is only generating the text component of the model. The vision and audio components are not supported.")
        onnx_model = Gemma4MoEModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        onnx_model.model_type = "gemma4_text"
    elif config.architectures[0] == "Gemma4UnifiedForConditionalGeneration":
        print("WARNING: This model loses accuracy with float16 precision. It is recommended to set `--precision bf16` or `--precision int4 --extra_options use_cuda_bf16=true` by default.")
        print("WARNING: This is only generating the text component of the model. The vision and audio components are not supported.")
        onnx_model = Gemma4Model(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        onnx_model.model_type = "gemma4_text"
    elif config.architectures[0] == "GptOssForCausalLM":
        print("WARNING: This model only supports symmetric quantization for `QMoE`.")
        if hasattr(config, "quantization_config") and config.quantization_config.get("quant_method") != "quark":
            delattr(config, "quantization_config")
        onnx_model = GPTOSSModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
    elif config.architectures[0] == "GraniteForCausalLM":
        onnx_model = GraniteModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
    elif config.architectures[0] == "GraniteMoeHybridForCausalLM":
        onnx_model = GraniteMoEHybridModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
    elif config.architectures[0] == "HunYuanDenseV1ForCausalLM":
        onnx_model = HunyuanDenseV1Model(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
    elif config.architectures[0] == "InternLM2ForCausalLM":
        onnx_model = InternLM2Model(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
    elif config.architectures[0] == "Lfm2ForCausalLM":
        onnx_model = LFM2Model(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
    elif config.architectures[0] == "Lfm2MoeForCausalLM":
        onnx_model = LFM2MoEModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        onnx_model.model_type = "lfm2_moe"
    elif config.architectures[0] == "Lfm2VlForConditionalGeneration":
        if extra_options.get("exclude_embeds", False):
            # The decoder, embedding and vision models of the lfm2_vl pipeline
            onnx_model = LFM2VLModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        else:
            io_dtype = set_io_dtype(precision, execution_provider, extra_options)
            onnx_dtype = set_onnx_dtype(precision, extra_options)
        config_only = extra_options.get("config_only", False)

        # List architecture options in alphabetical order
        if config.architectures[0] == "ChatGLMForConditionalGeneration" or config.architectures[0] == "ChatGLMModel":
            # Quantized ChatGLM model has ChatGLMForConditionalGeneration as architecture whereas HF model as the latter
            config.bos_token_id = 1
            config.hidden_act = "swiglu"
            onnx_model = ChatGLMModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
            onnx_model.model_type = "chatglm"
        elif config.architectures[0] == "Ernie4_5ForCausalLM":
            onnx_model = ErnieModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        elif config.architectures[0] == "GemmaForCausalLM":
            onnx_model = GemmaModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        elif config.architectures[0] == "Gemma2ForCausalLM":
            print("WARNING: This model loses accuracy with float16 precision. It is recommended to set `--precision bf16` or `--precision int4 --extra_options use_cuda_bf16=true` by default.")
            onnx_model = Gemma2Model(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        elif config.architectures[0] == "Gemma3ForCausalLM":
            print("WARNING: This model loses accuracy with float16 precision. It is recommended to set `--precision bf16` or `--precision int4 --extra_options use_cuda_bf16=true` by default.")
            onnx_model = Gemma3Model(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
            onnx_model.model_type = "gemma3_text"
        elif config.architectures[0] == "Gemma3ForConditionalGeneration":
            print("WARNING: This model loses accuracy with float16 precision. It is recommended to set `--precision bf16` or `--precision int4 --extra_options use_cuda_bf16=true` by default.")
            onnx_model = Gemma3Model(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
            if not onnx_model.exclude_embeds:
                onnx_model.model_type = "gemma3_vl_text"
        elif config.architectures[0] == "Gemma4ForConditionalGeneration":
            print("WARNING: This model loses accuracy with float16 precision. It is recommended to set `--precision bf16` or `--precision int4 --extra_options use_cuda_bf16=true` by default.")
            print("WARNING: This is only generating the text component of the model. The vision and audio components are not supported.")
            onnx_model = Gemma4MoEModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
            onnx_model.model_type = "gemma4_text"
        elif config.architectures[0] == "Gemma4UnifiedForConditionalGeneration":
            print("WARNING: This model loses accuracy with float16 precision. It is recommended to set `--precision bf16` or `--precision int4 --extra_options use_cuda_bf16=true` by default.")
            print("WARNING: This is only generating the text component of the model. The vision and audio components are not supported.")
            onnx_model = Gemma4Model(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
            onnx_model.model_type = "gemma4_text"
        elif config.architectures[0] == "GptOssForCausalLM":
            print("WARNING: This model only supports symmetric quantization for `QMoE`.")
            if hasattr(config, "quantization_config") and config.quantization_config.get("quant_method") != "quark":
                delattr(config, "quantization_config")
            onnx_model = GPTOSSModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        elif config.architectures[0] == "GraniteForCausalLM":
            onnx_model = GraniteModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        elif config.architectures[0] == "GraniteMoeHybridForCausalLM":
            onnx_model = GraniteMoEHybridModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        elif config.architectures[0] == "HunYuanDenseV1ForCausalLM":
            onnx_model = HunyuanDenseV1Model(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        elif config.architectures[0] == "InternLM2ForCausalLM":
            onnx_model = InternLM2Model(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        elif config.architectures[0] == "Lfm2ForCausalLM":
            onnx_model = LFM2Model(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        elif config.architectures[0] == "Lfm2MoeForCausalLM":
            onnx_model = LFM2MoEModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
            onnx_model.model_type = "lfm2_moe"
        elif config.architectures[0] == "Lfm2VlForConditionalGeneration":
            if extra_options.get("exclude_embeds", False):
                # The decoder, embedding and vision models of the lfm2_vl pipeline
                onnx_model = LFM2VLModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
            else:
                # A standalone text model that happens to come from a VLM checkpoint
                onnx_model = LFM2Model(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
                onnx_model.model_type = "lfm2_vl_text"
        elif config.architectures[0] == "Lfm2AudioForConditionalGeneration":
            onnx_model = LFM2AudioModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
            # Same split as LFM2-VL: the decoder stage of the lfm2_audio pipeline, or a plain text model.
            onnx_model.model_type = "lfm2_audio" if onnx_model.exclude_embeds else "lfm2_audio_text"
        elif config.architectures[0] == "Lfm3ForCausalLM":
            onnx_model = LFM3Model(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        elif config.architectures[0] in LFM3Model.MULTIMODAL:
            onnx_model = LFM3Model(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
            # With the embedding layer excluded the decoder is one stage of the lfm3_vl / lfm3_audio /
            # lfm3_omni pipeline (which the runtime does not have yet); otherwise a plain LFM3 text model.
            _, pipeline = LFM3Model.MULTIMODAL[config.architectures[0]]
            onnx_model.model_type = pipeline if onnx_model.exclude_embeds else "lfm3"
        elif config.architectures[0] == "LlamaForCausalLM":
            onnx_model = LlamaModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        elif config.architectures[0] == "MistralForCausalLM":
            onnx_model = MistralModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        elif config.architectures[0] == "Mistral3ForConditionalGeneration":
            if hasattr(config, "quantization_config"):
                delattr(config, "quantization_config")
            onnx_model = Mistral3TextModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
            if not onnx_model.exclude_embeds:
                onnx_model.model_type = "mistral3_text"
        elif config.architectures[0] == "NemotronForCausalLM":
            onnx_model = NemotronModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        elif config.architectures[0] == "NemotronParseForConditionalGeneration":
            onnx_model = NemotronParseModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        elif config.architectures[0] == "OlmoForCausalLM":
            onnx_model = OLMoModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        elif config.architectures[0] == "PhiForCausalLM":
            onnx_model = PhiModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        elif config.architectures[0] == "Phi3ForCausalLM" and config.max_position_embeddings == config.original_max_position_embeddings:
            onnx_model = Phi3MiniModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        elif config.architectures[0] == "Phi3ForCausalLM" and config.max_position_embeddings != config.original_max_position_embeddings:
            onnx_model = Phi3MiniLongRoPEModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        elif config.architectures[0] == "PhiMoEForCausalLM" and config.max_position_embeddings != config.original_max_position_embeddings:
            print("WARNING: This model only works for CUDA currently because `MoE` is only supported for CUDA in ONNX Runtime. Setting `--execution_provider cuda` by default.")
            print("WARNING: This model currently only supports the quantized version. Setting `--precision int4` by default.")
            execution_provider = "cuda"
            onnx_dtype = set_onnx_dtype("int4", extra_options)
            onnx_model = Phi3MoELongRoPEModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        elif config.architectures[0] == "Phi3SmallForCausalLM" and config.max_position_embeddings == config.original_max_position_embeddings:
            onnx_model = Phi3SmallModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        elif config.architectures[0] == "Phi3SmallForCausalLM" and config.max_position_embeddings != config.original_max_position_embeddings:
            onnx_model = Phi3SmallLongRoPEModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        elif config.architectures[0] == "Phi3VForCausalLM":
            onnx_model = Phi3VModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
            if not onnx_model.exclude_embeds:
                onnx_model.model_type = "phi3"
        elif config.architectures[0] == "Phi4MMForCausalLM":
            onnx_model = Phi4MMModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
            if not onnx_model.exclude_embeds:
                onnx_model.model_type = "phi3"
        elif config.architectures[0] == "Qwen2ForCausalLM":
            onnx_model = QwenModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        elif config.architectures[0] == "Qwen2_5_VLForConditionalGeneration":
            onnx_model = Qwen25VLTextModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
            if not onnx_model.exclude_embeds:
                onnx_model.model_type = "qwen2_5_vl_text"
        elif config.architectures[0] == "Qwen3ForCausalLM":
            onnx_model = Qwen3Model(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        elif config.architectures[0] == "Qwen3VLForConditionalGeneration":
            onnx_model = Qwen3VLTextModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
            if not onnx_model.exclude_embeds:
                onnx_model.model_type = "qwen3_vl_text"
        elif config.architectures[0] == "Qwen3_5ForConditionalGeneration":
            onnx_model = Qwen35Model(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
            if not onnx_model.exclude_embeds:
                onnx_model.model_type = "qwen3_5_text"
        elif config.architectures[0] == "Qwen3_5MoeForConditionalGeneration":
            onnx_model = Qwen35MoEModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
            if not onnx_model.exclude_embeds:
                onnx_model.model_type = "qwen3_5_moe_text"
            else:
                onnx_model.model_type = "qwen3_5_moe"
        elif config.architectures[0] == "Qwen4ExpForConditionalGeneration":
            onnx_model = Qwen4ExpModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        elif config.architectures[0] == "SmolLM3ForCausalLM":
            onnx_model = SmolLM3Model(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        elif config.architectures[0] == "VideoChatFlashQwenForCausalLM":
            onnx_model = VideoChatFlashQwenModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
            onnx_model.model_type = "qwen2"
        elif config.architectures[0] == "WhisperForConditionalGeneration":
            onnx_model = WhisperModel(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        elif config_only:
            # Create base Model class to guess model attributes
            onnx_model = Model(config, io_dtype, onnx_dtype, execution_provider, cache_dir, extra_options)
        else:
            raise NotImplementedError(f"The {hf_name} model is not currently supported.")

        # Checked after the architecture dispatch above, which is where a checkpoint's quantization
        # metadata is dropped when the builder does not honor it.
        warn_if_checkpoint_overrides_precision(config, precision, onnx_dtype)

        if effective_config is not None and effective_config.component_options is not None:
            validate_component_backbone_destination(
                effective_config.component_options,
                output_dir,
                require_exists=config_only,
            )
            if effective_config.component_options.model_source is not None:
                validate_model_specific_components(
                    effective_config.component_options, Path(output_dir).resolve()
                )
            else:
                plan_component_package(
                    effective_config.component_options, Path(output_dir).resolve()
                )

        if not config_only:
            # Make ONNX model
            onnx_model.make_model(input_path)

            # Save ONNX model
            onnx_model.save_model(output_dir)

        # Make GenAI config
        onnx_model.make_genai_config(config, extra_kwargs, output_dir)
        if effective_config is not None and effective_config.component_options is not None:
            export_component_package(effective_config.component_options, output_dir)

        # Composite exporters append MTP/block-drafter sections after the decoder.
        # Applying a profile earlier would reject valid component names or lose it
        # when a component rewrites the generated configuration.
        runtime_config = effective_config.runtime_config if effective_config is not None else extra_options.get("_runtime_config", {})
        if runtime_config:
            config_path = os.path.join(output_dir, "genai_config.json")
            with open(config_path, encoding="utf-8") as config_file:
                genai_config = json.load(config_file)
            genai_config = apply_runtime_config(genai_config, runtime_config)
            if extra_options.get("use_paged_attention", False):
                validate_paged_cache_config(
                    genai_config.get("engine", {}).get("dynamic_batching", {}), execution_provider
                )
            with open(config_path, "w", encoding="utf-8") as config_file:
                json.dump(genai_config, config_file, indent=4)

        # Copy Hugging Face processing files to output folder
        onnx_model.save_processing(hf_name, extra_kwargs, output_dir)
        telemetry.emit(
            config=config,
            onnx_model=onnx_model,
            precision=precision,
            execution_provider=execution_provider,
            output_dir=output_dir,
            extra_options=extra_options,
            input_path=input_path,
            model_name=model_name,
        )
    finally:
        telemetry.shutdown()


def get_args():
    parser = argparse.ArgumentParser(formatter_class=argparse.RawTextHelpFormatter)

    parser.add_argument(
        "-m",
        "--model_name",
        required=False,
        default=None,
        help="Model name in Hugging Face, or an oci://<registry>/<repo>:<tag> reference. Do not use if providing an input path to a Hugging Face directory in -i/--input.",
    )

    parser.add_argument(
        "-i",
        "--input",
        required=False,
        default="",
        help=textwrap.dedent("""\
            Input model source. Currently supported options are:
                hf_path: Path to folder on disk containing the Hugging Face config, model, tokenizer, etc.
                gguf_path: Path to float16/float32 GGUF file on disk containing the GGUF model
                oci://<registry>/<repo>:<tag>: CNCF ModelPack artifact, pulled via an llmman daemon
            """),
    )

    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Path to folder to store ONNX model and additional files (e.g. GenAI config, external data files, etc.)",
    )

    parser.add_argument(
        "-p",
        "--precision",
        required=False,
        default=None,
        choices=["int4", "int8", "bf16", "fp16", "fp32"],
        help="Precision of model. Optional when target_options.quant_config specifies the target weight type.",
    )

    parser.add_argument(
        "-e",
        "--execution_provider",
        required=True,
        choices=["cpu", "cuda", "dml", "webgpu", "NvTensorRtRtx"],
        help="Execution provider to target with precision of model (e.g. FP16 CUDA, INT4 CPU, INT4 WebGPU, INT8 WebGPU)",
    )

    parser.add_argument(
        "-c",
        "--cache_dir",
        required=False,
        type=str,
        default=os.path.join(".", "cache_dir"),
        help="Cache directory for Hugging Face files and temporary ONNX external data files",
    )

    parser.add_argument(
        "--disable_telemetry",
        action="store_true",
        help="Disable all Python telemetry for this process (equivalent to ORT_DISABLE_TELEMETRY=1).",
    )

    parser.add_argument(
        "--extra_options",
        required=False,
        metavar="KEY=VALUE",
        nargs="+",
        help=textwrap.dedent("""\
            Key value pairs for various options. Currently supports:
                The weight-only MatMulNBits quantization options below apply to both `--precision int4` and `--precision int8`.
                    (The former `int4_`-prefixed names, e.g. `int4_algo_config`, are deprecated aliases that still work but will be removed in a future release.)
                accuracy_level = 1/2/3/4: Specify the minimum accuracy level for activation of MatMul in int4/int8 weight-only (MatMulNBits) quantization.
                    4 is int8, which means input A of int4 quantized MatMul is quantized to int8 and input B is upcasted to int8 for computation.
                    3 is bf16.
                    2 is fp16.
                    1 is fp32.
                    Default is 4 for the CPU EP and 0 for non-CPU EPs.
                block_size = 16/32/64/128/256: Specify the block size for int4/int8 weight-only (MatMulNBits) quantization.
                    Default value is 32.
                qmoe_block_size = <=0/16/32/64/128/256: Specify the block size for QMoE expert weights quantization.
                    Set <= 0 for per-channel quantization. Default is 128 for TRT-RTX, 32 for others.
                    CPU, CUDA, and WebGPU block-wise QMoE support 32/64/128 only; TRT-RTX also accepts 16/256.
                    WebGPU requires hidden_size and moe_intermediate_size to be divisible by qmoe_block_size.
                    Raw block-wise INT4 QMoE requires both dimensions to be even.
                    Supported EPs: CPU, CUDA, WebGPU, TRT-RTX.
                qmoe_weights_prepacked = -1/0/1: CUDA integer QMoE defaults to -1 (offline CUTLASS layout).
                    0 selects raw integer weights; 1 selects packed weights. Other EPs keep their original layouts.
                    NVFP4: -1/0 selects legacy N-packed bytes; explicit 1 selects K-packed bytes and requires newer ORT.
                matmulnbits_weights_prepacked = 0/1/2: Default 0 (raw). CUDA-only target layout:
                    1 for SM80, 2 for exact SM90 (not Blackwell). Requires FP16/BF16 inputs without g_idx.
                    Unsupported shapes, non-default zero points, and shared weight buffers stay raw.
                use_device_allocator_for_initializers = true/false: Default false; opt into device allocation.
                    Paged Qwen3.8 sessions enable this automatically.
                gated_delta_net_bf16_precision = bf16/fp16/fp32: Internal KDA prefill tensor-core precision.
                    Bailing CUDA BF16 paged-attention exports only; explicit use elsewhere is rejected.
                    Default bf16 uses native BF16 tiles; fp16 uses runtime range safeguards;
                    fp32 uses the higher-accuracy multi-slice path. Model I/O and FP32 recurrent states are unchanged.
                    Example: -p bf16 -e cuda --extra_options use_paged_attention=true gated_delta_net_bf16_precision=fp32
                is_symmetric = Quantize the weights symmetrically. Default is true.
                    If true, quantization is done to int4/int8. If false, quantization is done to uint4/uint8.
                op_types_to_quantize = MatMul/Gather: Specify op types to target for int4/int8 weight-only quantization.
                    Use this option when you want to quantize specific ops.
                    Separate the op types with a '/' when passing them here (e.g. op_types_to_quantize=MatMul/Gather)
                nodes_to_exclude = Specify nodes to exclude from int4/int8 weight-only quantization.
                    Use this option when you want to exclude certain nodes from being quantized.
                    Separate the node names with a ',' when passing them here (e.g. nodes_to_exclude=/lm_head/MatMul,/model/embed_tokens/Gather)
                algo_config = Base method for int4/int8 weight-only quantization. Default is 'default'.
                    Currently supported base methods are: 'default', 'rtn', 'k_quant'.
                    - default = algo_config passed to MatMulNBitsQuantizer is None. Quantizer uses default RTN algorithm. All MatMuls are quantized to the requested bit width. Uses different node naming conventions to `rtn`.
                    - rtn = RTN algorithm for weight-only quantization.
                    - k_quant = k_quant algorithm for weight-only quantization.
                    The following legacy compound values are still accepted as aliases (base method + matmul_mixed_precision):
                    - rtn_last = rtn + matmul_mixed_precision=last_matmul:int8.
                    - k_quant_last = k_quant + matmul_mixed_precision=last_matmul:int8.
                    - k_quant_mixed = k_quant + matmul_mixed_precision=last_matmul:int8,mixed_layers:int8.
                    - k_quant_linear = k_quant + matmul_mixed_precision=last_matmul:int8,linear_attn:int8.
                matmul_mixed_precision = Quantize selected MatMul groups with a different quant type than the int4 body.
                    Format is a comma-separated list of 'selector:quant_type' pairs, e.g.
                    matmul_mixed_precision=last_matmul:int8,mixed_layers:int8,linear_attn:int4
                    Selectors:
                    - last_matmul = the last MatMul (e.g. /lm_head/MatMul), the single largest, output-sensitive weight.
                    - mixed_layers = the most quantization-sensitive MatMuls (llama.cpp mixed strategy: first/last eighth of layers plus every third layer's qkv_proj/v_proj/down_proj).
                    - linear_attn = linear-attention projections and their MLPs (for hybrid attention models like Qwen3.5).
                    Quant types:
                    - 'int4'
                    - 'int8'
                    Using a quant-type name (not a bare bit count) lets new schemes (e.g. fp8/fp4) be added without a new option.
                    Orthogonal to algo_config; can be combined with any base method ('default', 'rtn', 'k_quant').
                num_hidden_layers = Manually specify the number of layers in your ONNX model.
                    Used for unit testing purposes.
                filename = Filename for ONNX model (default is 'model.onnx').
                    For models with multiple components, each component is exported to its own ONNX model.
                config_only = Generate config and pre/post processing files only.
                    Use this option when you already have your optimized and/or quantized ONNX model.
                text_only = Export only the text component of any supported multi-modal model.
                    The text component may consist of one or more ONNX models, including auxiliary
                    text models where applicable; non-text components are omitted.
                hf_token = false/token: Use this to manage authentication with Hugging Face.
                    Default behavior is to use the authentication token stored by `huggingface-cli login`.
                    If false, authentication with Hugging Face will be disabled.
                    If token, you can provide a custom authentication token that differs from the one stored in your environment.
                    If you have already authenticated via `huggingface-cli login`, you do not need to use this flag because Hugging Face has already stored your authentication token for you.
                hf_remote = Use this to manage trusting remote code in Hugging Face repos.
                    Default behavior is set to false. When false, transformers `from_pretrained()`
                    calls will refuse to import or execute custom Python code shipped inside
                    a Hugging Face repository (`trust_remote_code=False`).
                    Set to true to opt in to executing repository-supplied code; only do this
                    for repositories you fully trust because it is equivalent to running
                    arbitrary code from that repository as the current user.
                exclude_embeds = Remove embedding layer from your ONNX model.
                    Use this option when you want to remove the embedding layer from within your ONNX model.
                    Instead of `input_ids`, you will have `inputs_embeds` as the input to your ONNX model.
                    For LFM2-VL models (Lfm2VlForConditionalGeneration) and LFM3-VL models
                    (Lfm3VlForConditionalGeneration, which need hf_remote=true), the builder also writes the embedding
                    model (embeddings.onnx), the vision model (vision.onnx) and processor_config.json.
                    For LFM3-Audio models (Lfm3AudioForConditionalGeneration, which need hf_remote=true), the builder
                    also writes the embedding model (embeddings.onnx) and the speech encoder (audio_encoder.onnx).
                exclude_lm_head = Remove language modeling head from your ONNX model.
                    Use this option when you want to remove the language modeling head from within your ONNX model.
                    Instead of `logits`, you will have `hidden_states` as the output to your ONNX model.
                exclude_mtp = Skip the MTP head for a checkpoint that declares one. Default is false.
                    The exported MTP workflow requires per-token logits from the main LM head, so this is
                    how a checkpoint with `mtp_num_hidden_layers > 0` is built with prune_lm_head or
                    exclude_lm_head. A block drafter (dflash2_path/dspark_path) already supersedes the head
                    and does not need this option.
                prune_lm_head = Prune the LM head to only compute last-token logits during prefill. Default is false.
                    When enabled for standard models, takes each row's last real token (the last 1 in
                    attention_mask), so padded batches work, and the MatMul input is [B,1,H] instead of [B,S,H].
                    Pruned models exported by older builders take the last column instead, which is wrong for
                    the shorter rows of a right-padded batch, so export them again if you run padded batches.
                    For paged-attention models, gathers the final packed hidden state for each sequence so the
                    MatMul input is [B,H] instead of [num_tokens,H].
                    Ignored when exclude_lm_head is true.
                include_hidden_states = Include hidden states as output from your ONNX model.
                    Use this option when you want to have the hidden states as an output from your ONNX model.
                    In addition to `logits`, you will have `hidden_states` as an output to your ONNX model.
                aux_hidden_state_layers = Comma-separated decoder layer indices whose incoming residual
                    streams are concatenated into an extra `aux_hidden_states` output, for a speculative
                    block drafter such as EAGLE3 or DFlash. Entry `i` is the residual stream entering
                    layer i, so indices must lie in [1, num_hidden_layers). Default is empty (disabled).
                dflash2_path = Path to a DFlash 2 draft checkpoint. Exports an auxiliary `dflash2.onnx`
                    block drafter beside the target model and adds a `dflash2` section to
                    genai_config.json. Requires use_paged_attention=true. SpecForge taps each target
                    layer's output, so aux_hidden_state_layers must be the drafter's
                    `target_layer_ids` each plus one. Default is unset (disabled).
                dflash2_num_draft_tokens = Override the number of draft tokens the DFlash 2 block
                    drafter proposes per step. Must be positive and no greater than the draft checkpoint's
                    block size minus its anchor token. That checkpoint limit is the default.
                max_draft_tokens = Write `speculative.max_draft_tokens` into genai_config.json, capping how
                    many drafted tokens the engine verifies per step. Must be between 1 and 16. Unlike
                    dflash2_num_draft_tokens this does not change the exported drafter, so a model built
                    once can be re-tuned by editing the config. Default is unset, which leaves the runtime
                    default of 4 in effect.
                dflash2_precision = Weight precision for the DFlash 2 drafter body: bf16 (default),
                    int4, or int8. bf16 keeps every projection dense. int4/int8 emit `MatMulNBits`
                    at the target's block size for the attention and MLP projections, leaving the
                    small dynamic-convolution and candidate-selector projections dense. The body
                    uses the target's automatic hardware-specific packing policy. CUDA emits
                    the corresponding fpA-intB layout for
                    projections the kernel supports (N %% 64 for int4, N %% 32 for int8); other
                    projections stay raw, and the drafter session disables fpA-intB selection for them.
                    CUDA body activations and KV caches default to bf16. WebGPU uses FP16,
                    with FP32 residual/skip normalization and convolution-finish accumulation for FP16
                    models. Finish outputs stay FP32 until after normalization; normalized outputs
                    return to FP16. This option does not quantize the drafter's KV cache.
                    When the target LM head uses a reproducible symmetric default
                    layout, the drafter head uses its actual bit width, block size, initializer names,
                    and prepack mode when eligible so `share_initializers` can fold it onto the target's
                    copy. Dense or unsupported target LM-head layouts keep the drafter head dense.
                dspark_path = Path to a DSpark draft checkpoint. Exports an auxiliary `dspark.onnx`
                    block drafter beside the target model and adds a `dspark` section to
                    genai_config.json. Mutually exclusive with dflash2_path. Requires
                    use_paged_attention=true. Unsupported on WebGPU because the drafter requires BF16.
                    SpecForge taps each target layer's output, so
                    aux_hidden_state_layers must be the drafter's `target_layer_ids` each plus one.
                dspark_num_draft_tokens = Override the number of draft tokens the DSpark block
                    drafter proposes per step. Must be at least 2 and no greater than the draft checkpoint's
                    block size. Default is the draft checkpoint's block size.
                dspark_top_k = Candidates the DSpark lattice keeps per block slot. Must be a positive integer no
                    greater than the drafter vocabulary size. Default is 16. Memory and host-transfer costs grow
                    quadratically with this value, so larger values should be benchmarked carefully.
                mtp_quant_config = JSON object/file: Configure MTP I/O, dense weights, MoE, and runtime using the
                    structured QuantConfig schema independently from the main model.
                state_update_capacity = Number of compact Qwen3.5/3.8 state updates to capture. Default is 0 (disabled).
                    Must be an integer from 0 through 8 and requires use_paged_attention=true. Engine compact
                    replay supports CPU, CUDA, and WebGPU; WebGPU stages partial-acceptance replay through CPU.
                state_window = Configure hybrid Qwen recurrent/conv state history. Default is 0 (disabled).
                    Must be a non-negative integer. For MTP verification, W must be at least num_speculative_tokens + 1.
                    GatedDeltaNet accepts 0 or 2..9. A nonzero window sets state_update_capacity=W-1;
                    an explicit capacity must agree. Dense CPU/DML/TRT-RTX retain LinearAttention.
                    Requires ONNX Runtime kernels that implement this attribute.
                enable_cuda_fpa_intb_gemm = Select the CUDA fpA_intB MatMulNBits kernel family
                    for weights exported in the default raw blockwise layout. Default is false.
                    Writes ep.cuda.fpa_intb_gemm=1 to the decoder session options and only
                    applies to the CUDA EP. Prepacked exports enable this automatically.
                use_paged_attention = Build the model with PagedAttention for the continuous-batching engine. Default is false.
                    Replaces GroupQueryAttention with the PagedAttention contrib op, packs all sequences into a single
                    flattened token axis (`input_ids` becomes 1D), stores the KV-cache in paged
                    [num_blocks, block_size, num_kv_heads, head_size] buffers, and removes the `attention_mask` input.
                    It also removes `position_ids` when RoPE is fused; architectures with external MRoPE retain packed
                    position IDs (for example, Qwen3.5/3.8 uses [3, num_tokens]). The block_table,
                    cumulative_sequence_lengths, and past_sequence_lengths metadata inputs are added. With
                    prune_lm_head=true, adds a logits_indices input that selects the packed hidden states consumed
                    by generation or draft verification, so the model outputs [num_logits, vocab_size] logits.
                    By default, the model outputs [num_tokens, vocab_size] logits.
                    Supports CUDA with fp16 or bf16 precision. WebGPU supports fp16 only for causal, full-context
                    attention with zero softcap, FP16 KV caches, and no Q/K normalization inputs; for example,
                    Gemma2's non-zero attention softcap is unsupported. Cannot be combined with exclude_lm_head.
                    exclude_embeds is supported only for complete Qwen3.5/Qwen4-Exp vision composites, exporting a pure CPU lookup
                    and a separate vision encoder; it cannot be combined with text_only.
                paged_block_size = 16/32/64/128/256/...: Paged KV-cache block size used when use_paged_attention is set.
                    Must be a power of two and at least 16, which is what the ONNX Runtime PagedAttention op
                    accepts. Default is 256. Also written to the `engine.dynamic_batching` section of
                    genai_config.json. The vendored FlashAttention paged kernel additionally needs the block
                    to be a multiple of its tile (256 for head_size <= 64, 128 for head_size <= 128, else 64);
                    a smaller block is still valid but makes ORT fall back to another attention backend. A
                    quantized KV cache is exempt from the tile requirement alone: FlashAttention still serves
                    it, through a dense dequantized path that has no page alignment to satisfy. A block
                    drafter (dflash2_path/dspark_path) shares this block size and usually has a smaller head
                    size, so it reaches its tile at a larger block than the target does.
                paged_chunk_size = Prefill chunk size written to `search.chunk_size` in genai_config.json.
                    Applies only when use_paged_attention is set; it is ignored otherwise. Caps the
                    prompt tokens ONE request contributes to a
                    step, where max_scheduled_tokens caps the whole step, so a value at or above
                    max_scheduled_tokens has no effect and a smaller one lets concurrent prefills
                    interleave instead of running one request at a time. Models whose sliding-window
                    layers are served from a ring of blocks hold only `paged_chunk_size +
                    window_size - 1` positions, so they require chunking and default to
                    paged_block_size. Must be a positive integer. Default is unset otherwise.
                windowed_kv_cache = Use a reduced KV cache for sliding-window layers. Default is true.
                    With paged attention, eligible local layers use a ring of blocks while at least one full-context
                    layer remains. Without paged attention, supported execution providers use their windowed-cache
                    mode. Set to false to give every layer a full-length KV cache for comparison or compatibility.
                    LFM3 has window-sized KV caches only in text exports for CPU and CUDA without paged attention or
                    enable_cuda_graph; other exports keep full-length caches. An older onnxruntime-genai fails on
                    LFM3 exports with window-sized caches on CUDA, and the WebGPU provider does not load them.
                gpu_utilization_factor = Fraction of available GPU memory used for the paged KV-cache. Default is 0.6.
                    Must be greater than 0 and at most 1.
                max_batch_size = Maximum number of requests in a dynamic batch. Default is 100.
                    Must be a positive integer no greater than 256.
                max_scheduled_tokens = Maximum number of tokens the engine schedules into one forward pass.
                    Must be a positive integer and requires use_paged_attention=true. Written to the
                    `engine.dynamic_batching` section of genai_config.json. Bounds the peak prefill
                    activation, which is the largest transient in a long-context deployment.
                    Default is unset, which lets the runtime pick.
                num_blocks = Pin the paged KV-cache to an exact number of blocks instead of deriving it from
                    free GPU memory. Must be a positive integer, requires use_paged_attention=true, and is
                    mutually exclusive with gpu_utilization_factor. Written to the `engine.dynamic_batching`
                    section of genai_config.json. The reachable context is num_blocks * paged_block_size
                    tokens. Default is unset.
                shared_embeddings = Enable weight sharing between embedding and LM head layers. Default is false.
                    Use this option to share weights and reduce model size by eliminating duplicate weights.
                    Shares quantized weights using GatherBlockQuantized and shares unquantized weights using Gather.
                    Only valid for models that tie their input and output embeddings (tie_word_embeddings=true in
                    config.json). Setting shared_embeddings=true for a model with tie_word_embeddings=false raises a ValueError.
                embedding_quant_type = Quantization type for an independent token embedding: int4 or int8.
                    Defaults to model precision. int4 currently requires int4 model precision; int8 requires symmetric weights.
                    Explicit precision conflicts with embedding exclusions are rejected, not silently ignored.
                    This does not tie the token embedding to the LM head. Defaults to the model precision.
                enable_cuda_graph = Enable CUDA graph capture during inference. Default is false.
                    If enabled, all nodes being placed on the CUDA EP is the prerequisite for the CUDA graph to be used correctly.
                    It is not guaranteed that CUDA graph be enabled as it depends on the model and the graph structure.
                    LFM3 exports with this option keep full-length KV caches, since the runtime refuses graph capture with
                    window-sized ones.
                enable_dml_graph = Enable DML graph capture during inference. Default is true.
                    If enabled, the model structure will be optimized for DML graph execution.
                    DML EP uses graph capture by default for best performance.
                enable_webgpu_graph = Enable WebGPU graph capture during inference. Default is false.
                    If enabled, the model structure will be optimized for WebGPU graph execution.
                    This affects attention mask reformatting and position IDs handling.
                use_qdq = Use the QDQ decomposition for ops.
                    Use this option when you want to use quantize-dequantize ops. For example, you will have a quantized MatMul op instead of the MatMulNBits op.
                moe_quant_type = int2/int4/int8/mxfp4/nvfp4: Quantization scheme for MoE (QMoE) layers. Default is int4.
                    int2 = 2-bit integer QMoE weights on CUDA. Requires qmoe_block_size=64 or 128.
                    int4 = 4-bit integer QMoE weights (expert_weight_bits=4, quant_type="int").
                    int8 = 8-bit integer QMoE weights (expert_weight_bits=8, quant_type="int").
                    mxfp4 = MXFP4 QMoE weights on the CUDA EP (quant_type="fp4", expert_weight_bits=4, block_size=32):
                        4-bit e2m1 weights with ue8m0 (float8e8m0) block scales and a per-expert float32 global scale.
                        Requires an ONNX Runtime build with onnxruntime_USE_FP4_QMOE=ON, precision=int4 or int8 with
                        symmetric integer quantization, and is only supported on the CUDA EP.
                    nvfp4 = NVFP4 QMoE weights on the CUDA EP (quant_type="nvfp4", expert_weight_bits=4, block_size=16):
                        4-bit e2m1 weights with FP8-E4M3 block scales and a per-expert float32 global scale.
                        Requires an ONNX Runtime build with NVFP4 QMoE support. The graph precision controls
                        unquantized tensors and model I/O; the expert weights remain NVFP4.
                    This single option replaces the older per-type flags so new schemes can be added without a new flag.
                use_8bits_moe = [DEPRECATED] Use 'moe_quant_type=int8' instead. Use 8-bit quantization for MoE layers. Default is false.
                    If true, the QMoE op will use 8-bit quantization. If false, the QMoE op will use 4-bit quantization.
                kv_cache_quant_scheme = Quantization scheme for the KV cache. Default is 'none' (no quantization).
                    Supported values: none, int8_per_tensor, int8_per_channel, int8_per_token, int4_per_tensor, int4_per_channel, int4_per_token, fp8_per_tensor, fp8_per_channel.
                    The `int8`/`int4`/`fp8` prefix selects the KV cache bit width and the `per_tensor`/`per_channel` suffix selects the scale granularity.
                    Quantized KV cache is only supported for the CPU and CUDA execution providers.
                    Per-token schemes require CUDA PagedAttention and use dynamic FP16 scale caches, without calibration.
                    Paged INT4 requires an ORT build with onnxruntime_USE_INT4_KV_CACHE=ON.
                kv_cache_rotation = none (default) or hadamard. CUDA PagedAttention only, with head size 16, 32, 64, 128, or 256.
                    Rotates Q/K after norm and RoPE, rotates V, and inversely rotates the output. Not compatible with per-channel scales.
                kv_cache_scale_file = Path to calibrated per-layer KV cache scales. Required for static quantized schemes; forbidden for per-token schemes.
                    Format: {"scales": {"k_scales": [...per layer...], "v_scales": [...per layer...]}, "layer_ids": [...optional model layer IDs...]}.
                    Each per-layer entry is a scalar (per_tensor) or a length-(num_kv_heads * head_size) vector (per_channel).
                    An optional "qmax" records the divisor the file was calibrated with (128 for int8, 8 for int4, 448 for fp8);
                    the builder then rescales to the requested scheme, so one file can serve several bit widths.
                use_webgpu_fp32 = Use FP32 I/O precision for WebGPU EP.
                    Use this option to enable GPUs that do not support FP16 on WebGPU (e.g. GTX 10xx).
                use_cuda_bf16 = Use BF16 I/O precision in quantized ONNX models for CUDA EP.
                    Use this option to create quantized ONNX models that use BF16 precision.
                adapter_path = Path to folder on disk containing the adapter files (adapter_config.json and adapter model weights).
                    Use this option for LoRA models.
            """),
    )

    parser.add_argument(
        "--builder_config_version",
        type=int,
        default=None,
        help="Structured model-builder configuration version. Version 2 enables the shared configuration envelope.",
    )
    parser.add_argument(
        "--target_options",
        default=None,
        help="Target export options as an inline JSON object or JSON file path.",
    )
    parser.add_argument(
        "--component_options",
        default=None,
        help=(
            "Optional hidden-state backbone plus generic pre-built heads or one "
            "pinned model_source, as inline JSON or a JSON file. Generic heads "
            "require unique safe names/files and valid graph bindings; "
            "model_source requires artifact_revision and base_revision. "
            "Cannot be combined with drafter_options; omitted by default."
        ),
    )
    parser.add_argument(
        "--drafter_options",
        default=None,
        help="Drafter export options as an inline JSON object or JSON file path.",
    )
    parser.add_argument(
        "--speculative_options",
        default=None,
        help="Speculative graph options as an inline JSON object or JSON file path.",
    )
    parser.add_argument(
        "--runtime_config",
        default=None,
        help="Runtime configuration fragment as an inline JSON object or JSON file path.",
    )
    parser.add_argument(
        "--search",
        default=None,
        help="Legacy search settings as an inline JSON object or JSON file path.",
    )

    args = parser.parse_args()
    print(
        "Valid precision + execution provider combinations are: FP32 CPU, FP32 CUDA, FP16 CUDA, FP16 DML, FP16 TRT-RTX, BF16 CUDA, BF16 TRT-RTX, INT8 CPU, INT8 CUDA, INT8 WebGPU, INT4 CPU, INT4 CUDA, INT4 DML, INT4 WebGPU"
    )
    return args


if __name__ == "__main__":
    args = get_args()
    extra_options = parse_extra_options(
        args.model_name,
        args.input,
        args.output,
        args.precision,
        args.execution_provider,
        args.cache_dir,
        args.extra_options,
        builder_config_version=args.builder_config_version,
        target_options=args.target_options,
        component_options=args.component_options,
        drafter_options=args.drafter_options,
        speculative_options=args.speculative_options,
        runtime_config=args.runtime_config,
        search=args.search,
    )
    create_model(
        args.model_name,
        args.input,
        args.output,
        args.precision,
        args.execution_provider,
        args.cache_dir,
        disable_telemetry=args.disable_telemetry,
        **extra_options,
    )
