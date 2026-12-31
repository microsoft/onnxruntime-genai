# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License

import copy
import json
import os

import onnx_ir as ir
from builder_config import serialize_genai_config
from huggingface_hub import snapshot_download
from transformers import CONFIG_MAPPING, PretrainedConfig

from ..mtp import BlockDrafterModel
from .embedding import Qwen4ExpEmbeddingModel
from .engram import Qwen4ExpEngramModel
from .mtp import Qwen4ExpMTPTextModel
from .text import Qwen4ExpTextModel
from .vision import Qwen4ExpVisionModel, save_image_processor


class Qwen4ExpModel(BlockDrafterModel):
    """Composite builder that emits Qwen4-Exp vision, embedding, and text graphs."""

    @classmethod
    def load_config(cls, model_name_or_path, **kwargs):
        try:
            config_dict, _ = PretrainedConfig.get_config_dict(model_name_or_path, **kwargs)
        except Exception:
            return None
        if config_dict.get("model_type") != "qwen4_moe":
            return None
        if "qwen4_exp" not in CONFIG_MAPPING:
            return None
        config_class = CONFIG_MAPPING["qwen4_exp"]
        config = copy.deepcopy(config_dict)
        config["model_type"] = "qwen4_exp"
        if isinstance(config.get("text_config"), dict):
            config["text_config"]["model_type"] = "qwen4_exp_text"
        if isinstance(config.get("vision_config"), dict):
            config["vision_config"]["model_type"] = "qwen4_exp"
        resolved = config_class.from_dict(config)
        resolved.name_or_path = model_name_or_path
        return resolved

    def __init__(self, config, io_dtype, onnx_dtype, ep, cache_dir, extra_options):
        super().__init__()
        self.config = config
        self.extra_options = copy.deepcopy(extra_options)
        self.text_only = self.extra_options.get("text_only", False)
        decoder_options = self.make_mtp_init(config, self.extra_options)
        self.decoder = Qwen4ExpTextModel(copy.deepcopy(config), io_dtype, onnx_dtype, ep, cache_dir, decoder_options)
        self.decoder.model_type = "qwen4_exp_text" if self.text_only else "qwen3_5"
        # Implicit exclusion serves the legacy merge graph, not a standalone lookup.
        self.decoder.embed_attrs["emit_component"] = self.decoder.use_paged_attention and self.extra_options.get(
            "exclude_embeds", False
        )
        if self.is_packed_vision():
            self.decoder.model_type = "qwen4_exp"
            if config.vision_config.out_hidden_size != self.decoder.hidden_size:
                raise ValueError("The Qwen4-Exp vision output width must match the decoder embedding width.")
            if self.mtp_attrs["build"]:
                raise ValueError("Packed Qwen4-Exp vision does not support MTP; set exclude_mtp=true.")
            if any(self.extra_options.get(option) for option in self.block_drafter_options):
                raise ValueError("Packed Qwen4-Exp vision does not support block drafters.")
        self.mtp = None
        if self.mtp_attrs["build"]:
            self.decoder.hyper_connection_attrs["emit_pre_final_hidden_states"] = True
            self.decoder.output_shapes["hidden_states"] = self.decoder.make_hidden_state_shape(
                last_dim=self.decoder.hyper_connection_attrs["hidden_size"]
            )
            self.make_mtp_model(config, io_dtype, onnx_dtype, ep, cache_dir, decoder_options)
        self.make_dflash2_init(io_dtype, self.extra_options)
        self.input_path = None
        self.vision = None
        self.vision_config = getattr(config, "vision_config", None)

        text_config = config.text_config
        self.bos_token_id = text_config.bos_token_id
        self.eos_token_id = text_config.eos_token_id
        self.pad_token_id = text_config.pad_token_id
        self.vocab_size = self.decoder.vocab_size
        self.hf_token = self.decoder.hf_token
        self.hf_remote = self.decoder.hf_remote
        self.context_length = self.decoder.context_length
        self.exclude_embeds = self.decoder.exclude_embeds
        self.model_type = self.decoder.model_type

    def is_packed_vision(self):
        # Qwen4-Exp also excludes decoder embeddings implicitly for its legacy merge export.
        return (
            not self.text_only
            and self.extra_options.get("use_paged_attention", False)
            and self.extra_options.get("exclude_embeds", False)
        )

    def make_mtp_init(self, config, extra_options):
        decoder_options = super().make_mtp_init(config, extra_options)
        block_drafter = self.requested_block_drafter(extra_options)
        if block_drafter and self.is_packed_vision():
            raise ValueError("Packed Qwen4-Exp vision does not support block drafters.")
        if block_drafter and (not self.text_only or block_drafter != "dflash2_path"):
            raise ValueError("Qwen4 block drafter export supports only text-only DFlash 2.")
        num_mtp_layers = getattr(config.text_config, "mtp_num_hidden_layers", 0) or 0
        self.mtp_attrs["build"] = num_mtp_layers > 0 and not (block_drafter or extra_options.get("exclude_mtp", False))
        self.mtp_attrs["shared_initializer_names"] = {"model.embed_tokens.weight"}
        self.mtp_attrs["shared_initializer_prefixes"] = ("model.embed_tokens.weight_", "lm_head.MatMul.")
        self.mtp_attrs["multimodal_rotary"] = not extra_options.get("text_only", False)
        if not self.mtp_attrs["build"]:
            return decoder_options
        if num_mtp_layers != 1:
            raise ValueError(f"Qwen4-Exp MTP export requires exactly one MTP layer, got {num_mtp_layers}.")
        if extra_options.get("use_paged_attention", False) and int(extra_options.get("max_draft_tokens", 7)) > 7:
            raise ValueError("Paged Qwen3.8 main/MTP index sharing supports max_draft_tokens between 1 and 7.")
        incompatible_options = [option for option in ("exclude_lm_head",) if extra_options.get(option, False)]
        if extra_options.get("prune_lm_head", False) and not extra_options.get("use_paged_attention", False):
            incompatible_options.append("prune_lm_head")
        if incompatible_options:
            raise ValueError("Qwen4-Exp MTP export cannot be combined with " + ", ".join(incompatible_options) + ".")
        decoder_options["include_hidden_states"] = True
        return decoder_options

    def make_dflash2_init(self, io_dtype, extra_options):
        super().make_dflash2_init(io_dtype, extra_options)
        if self.dflash2_path:
            with open(os.path.join(self.dflash2_path, "config.json"), encoding="utf-8") as handle:
                if not json.load(handle).get("is_causal", False):
                    raise ValueError("Qwen4 DFlash 2 export requires a causal drafter trained on premix features.")

    def make_mtp_model(self, config, io_dtype, onnx_dtype, ep, cache_dir, extra_options):
        self.mtp_attrs["io_dtype"] = io_dtype
        self.mtp_attrs["onnx_dtype"] = onnx_dtype
        self.mtp_attrs["extra_options"] = copy.deepcopy(extra_options)
        if (
            getattr(self.decoder, "quant_type", None) in {"modelopt", "compressed-tensors", "fp8"}
            and "mtp_quant_config" not in extra_options
        ):
            if getattr(self.decoder, "compact_fp8_export", False):
                self.mtp_attrs["extra_options"]["_quant_config"] = copy.deepcopy(self.decoder.quant_config)
                self.mtp_attrs["onnx_dtype"] = onnx_dtype
            else:
                mtp_quant_config = copy.deepcopy(self.decoder.quant_config)
                mtp_quant_config.weights.type = "none"
                mtp_quant_config.moe.type = "none"
                self.mtp_attrs["extra_options"]["_quant_config"] = mtp_quant_config
                self.mtp_attrs["onnx_dtype"] = io_dtype
        self.resolve_mtp_model_config(extra_options)
        mtp_options = self.mtp_attrs["extra_options"]
        for option in (
            "use_paged_attention",
            "prune_lm_head",
            "paged_block_size",
            "enable_webgpu_graph",
            "gpu_utilization_factor",
            "max_batch_size",
            "state_update_capacity",
            "max_draft_tokens",
        ):
            if option in extra_options:
                mtp_options[option] = copy.deepcopy(extra_options[option])
        mtp_options["text_only"] = True
        mtp_options["filename"] = "mtp.onnx"
        mtp_options.pop("include_hidden_states", None)
        mtp_options.pop("exclude_lm_head", None)
        mtp_options.pop("aux_hidden_state_layers", None)
        mtp_options.pop("dflash2_path", None)
        mtp_options.pop("dflash2_num_draft_tokens", None)
        mtp_options.pop("dspark_path", None)
        mtp_options.pop("dspark_num_draft_tokens", None)
        mtp_options.pop("dspark_top_k", None)
        self.mtp = Qwen4ExpMTPTextModel(
            copy.deepcopy(config),
            self.mtp_attrs["io_dtype"],
            self.mtp_attrs["onnx_dtype"],
            ep,
            cache_dir,
            mtp_options,
            multimodal_rotary=self.mtp_attrs.get("multimodal_rotary", False),
        )
        if extra_options.get("use_paged_attention", False):
            self.mtp_attrs["index_share"] = self.mtp.sparse_indexer_attrs["index_share"]

    def make_model(self, input_path):
        if self.is_packed_vision() and self.decoder.adapter_path:
            from peft.utils.save_and_load import load_peft_weights  # noqa: PLC0415

            adapter = load_peft_weights(
                self.decoder.adapter_path, device="cpu", cache_dir=self.decoder.cache_dir, token=self.hf_token
            )
            if any("visual" in name.split(".") for name in adapter):
                raise ValueError(
                    "Packed Qwen4-Exp vision does not support vision-targeted adapters; export a merged checkpoint."
                )
        if self.decoder.quant_type == "fp8" and not os.path.isdir(input_path):
            input_path = snapshot_download(
                repo_id=self.decoder.model_name_or_path,
                cache_dir=self.decoder.cache_dir,
                token=self.decoder.hf_token,
                allow_patterns=["*.json", "*.safetensors"],
            )
        self.input_path = input_path
        self.decoder.make_model(input_path)
        if self.mtp is not None:
            print("Building Qwen4-Exp MTP (multi-token prediction) head -> mtp.onnx")
            self.mtp.make_model(input_path)
        if getattr(self, "dflash2_path", None):
            self.make_dflash2_model(input_path)

    def save_model(self, output_dir):
        if self.input_path is None:
            raise RuntimeError("make_model must be called before save_model.")
        if len(self.decoder.ple_attrs["layer_ids"]) != 1:
            raise ValueError(
                f"Qwen4-Exp Engram export requires exactly one PLE layer, got {sorted(self.decoder.ple_attrs['layer_ids'])}."
            )
        ple_layer_id = next(iter(self.decoder.ple_attrs["layer_ids"]))
        if getattr(self.decoder, "compact_fp8_export", False) and hasattr(self.decoder, "engram_weights"):
            ple = self.decoder.engram_weights
        else:
            weights = self.decoder.load_weights(self.input_path)
            language_model = weights.model.language_model
            ple = (
                weights.load_ple(ple_layer_id)
                if hasattr(weights, "load_ple")
                else language_model.layers[ple_layer_id].ple
            )
        engram_model = Qwen4ExpEngramModel(
            ple,
            self.config.text_config,
            self.decoder.io_dtype,
            scale_dtype=ir.DataType.FLOAT,
        )
        engram_model.save_model(output_dir)
        del engram_model, ple
        self.decoder.save_model(output_dir)
        if getattr(self, "dflash2", None) is not None:
            self.save_dflash2_model(output_dir)
        if self.mtp is not None:
            self.mtp.save_model(output_dir)
            self.mtp_attrs["shared_initializers"] = self.share_initializers(
                output_dir, self.decoder.filename, self.mtp.filename
            )
        if getattr(self.decoder, "compact_fp8_export", False) and hasattr(self.decoder, "engram_weights"):
            del self.decoder.engram_weights
        if self.text_only:
            return
        if not self.is_packed_vision():
            embedding_model = Qwen4ExpEmbeddingModel(
                self.config, language_model.embed_tokens.weight.detach().cpu(), self.decoder.io_dtype
            )
            embedding_model.save_model(output_dir)
        vision_config = self.config.vision_config
        if vision_config.out_hidden_size != self.decoder.hidden_size:
            raise ValueError(
                "Qwen4-Exp vision output size must match the text embedding size: "
                f"{vision_config.out_hidden_size} != {self.decoder.hidden_size}."
            )
        visual = weights.load_visual() if hasattr(weights, "load_visual") else weights.model.visual
        vision_model = Qwen4ExpVisionModel(vision_config, visual, self.decoder.io_dtype)
        vision_model.save_model(output_dir)

    def configure_paged_sessions(self, genai_config):
        if self.decoder.ep not in {"cuda", "webgpu"} or not getattr(self.decoder, "use_paged_attention", False):
            return
        model_config = genai_config["model"]
        decoder_options = model_config["decoder"].get("session_options", {})
        ep = self.decoder.ep
        inherited_provider_options = next(
            (provider[ep] for provider in decoder_options.get("provider_options", []) if ep in provider),
            {},
        )
        for section in ("decoder", "mtp"):
            if section not in model_config:
                continue
            options = model_config[section].setdefault("session_options", {})
            providers = options.setdefault("provider_options", [])
            provider_options = next((provider[ep] for provider in providers if ep in provider), None)
            if provider_options is None:
                provider_options = {}
                providers.append({ep: provider_options})
            provider_options.update(copy.deepcopy(inherited_provider_options))
            options["session.use_device_allocator_for_initializers"] = "1"
            if ep != "cuda":
                continue
            options.update(
                {
                    "ep.cuda.fpa_intb_gemm": "1",
                    "ep.cuda.qmoe_skip_nvfp4_gemv_profiling": "1",
                    "ep.cuda.sparse_paged_attention_grouped": "1",
                    "ep.cuda.sparse_paged_attention_grouped_tile_size": "8",
                    "ep.cuda.sparse_paged_attention_grouped_vectorized": "1",
                    "session.use_device_allocator_for_initializers": "1",
                }
            )

    def make_genai_config(self, config, extra_kwargs, out_dir):
        self.decoder.make_genai_config(config.text_config, extra_kwargs, out_dir)
        config_path = os.path.join(out_dir, "genai_config.json")
        with open(config_path) as config_file:
            genai_config = json.load(config_file)

        model_config = genai_config["model"]
        if (
            self.decoder.ep == "cuda"
            and self.decoder.moe_attrs.get("quant_type") == "nvfp4"
            and self.decoder.moe_attrs.get("weights_prepacked", -1) != 1
        ):
            model_config["decoder"].setdefault("session_options", {})["session.disable_prepacking"] = "1"
        decoder_inputs = model_config["decoder"]["inputs"]
        decoder_inputs["engram_embeddings"] = "engram_embeddings"
        if not self.text_only:
            model_config["image_token_id"] = config.image_token_id
            model_config["vision_start_token_id"] = config.vision_start_token_id
            decoder_inputs["inputs_embeds"] = "inputs_embeds"
            if self.is_packed_vision():
                model_config.setdefault(
                    "embedding",
                    {
                        "filename": "embedding.onnx",
                        "session_options": {"intra_op_num_threads": 1},
                        "inputs": {"input_ids": "input_ids"},
                        "outputs": {"inputs_embeds": "inputs_embeds"},
                    },
                )
            else:
                model_config["type"] = "qwen3_5"
                decoder_inputs["input_ids"] = "input_ids"
                model_config["embedding"] = {
                    "filename": "embedding.onnx",
                    "inputs": {"input_ids": "input_ids", "image_features": "image_features"},
                    "outputs": {"inputs_embeds": "inputs_embeds"},
                }
            model_config["vision"] = {
                "filename": "vision.onnx",
                "spatial_merge_size": config.vision_config.spatial_merge_size,
                "inputs": {"pixel_values": "pixel_values", "image_grid_thw": "image_grid_thw"},
                "outputs": {"image_features": "image_features"},
            }
            if self.is_packed_vision():
                model_config["vision"]["patch_size"] = config.vision_config.patch_size
        ple_layer_id = config.text_config.ple_layer_ids[0] - 1
        engram_session_options = {
            "provider_options": [{"cuda" if self.decoder.ep == "cuda" else "cpu": {}}],
        }
        if self.decoder.ep == "cuda":
            engram_session_options["session.layer_assignment_settings"] = (
                f"cpu(={Qwen4ExpEngramModel.CPU_EMBEDDING_ANNOTATION})"
            )
        model_config["engram"] = {
            "filename": "engram.onnx",
            "cache_capacity": 4096,
            "session_options": engram_session_options,
            "inputs": {
                "input_ids": "input_ids",
                "past_ple_token_names": f"past.{ple_layer_id}.ple_tokens",
            },
            "outputs": {
                "embeddings": "engram_embeddings",
                "present_ple_token_names": f"present.{ple_layer_id}.ple_tokens",
            },
        }
        self.configure_paged_sessions(genai_config)
        with open(config_path, "w") as config_file:
            config_file.write(serialize_genai_config(genai_config))
        if self.mtp is not None:
            self.add_mtp_to_genai_config(out_dir)
        if getattr(self, "dflash2", None) is not None:
            self.add_dflash2_to_genai_config(out_dir)
            self.make_block_drafter_search_defaults(out_dir)

    def add_mtp_to_genai_config(self, out_dir):
        config_path = os.path.join(out_dir, "genai_config.json")
        with open(config_path) as config_file:
            genai_config = json.load(config_file)

        decoder_outputs = genai_config["model"]["decoder"].setdefault("outputs", {})
        decoder_outputs["hidden_states"] = "hidden_states"
        genai_config["model"]["mtp"] = {
            "filename": "mtp.onnx",
            "num_hidden_layers": 1,
            "num_key_value_heads": self.decoder.num_kv_heads,
            "head_size": self.decoder.head_size,
            "main_hidden_states": "hidden_states",
            "inputs": {
                "input_ids": "input_ids",
                "hidden_states": "hidden_states",
                "attention_mask": "attention_mask",
                "position_ids": "position_ids",
                "past_key_names": "past_key_values.%d.key",
                "past_value_names": "past_key_values.%d.value",
                "past_indexer_names": "past.%d.indexer_key",
                "past_sequence_length": "past_sequence_length",
            },
            "outputs": {
                "logits": "logits",
                "hidden_states": "hidden_states_out",
                "present_key_names": "present.%d.key",
                "present_value_names": "present.%d.value",
                "present_indexer_names": "present.%d.indexer_key",
            },
            "session_options": {
                name: value
                for name, value in genai_config["model"]["decoder"].get("session_options", {}).items()
                if name in ("ep.cuda.fpa_intb_gemm", "session.use_device_allocator_for_initializers")
            },
        }
        if self.mtp.use_paged_attention and self.mtp.prune_lm_head:
            genai_config["model"]["mtp"]["inputs"]["logits_indices"] = "logits_indices"
        if self.mtp_attrs.get("multimodal_rotary", False):
            genai_config["model"]["mtp"]["inputs"]["rotary_position_ids"] = "rotary_position_ids"
        self.add_shared_initializers_to_genai_config(genai_config)
        if "index_share" in self.mtp_attrs:
            metadata = self.mtp_attrs["index_share"]
            mtp_config = genai_config["model"]["mtp"]
            mtp_config["base_capacity"] = metadata["base_capacity"]
            mtp_config["inputs"]["past_indices"] = "past_indices"
            mtp_config["inputs"]["past_counts"] = "past_counts"
            mtp_config["outputs"]["present_indices"] = metadata["indices_output"]
            mtp_config["outputs"]["present_counts"] = metadata["counts_output"]
            mtp_config["outputs"]["indexer_status"] = metadata["status_output"]
            speculative = genai_config.setdefault("speculative", {})
            requested = speculative.get("max_draft_tokens", metadata["max_draft_tokens"])
            if not 1 <= requested <= metadata["max_draft_tokens"]:
                raise ValueError(
                    f"max_draft_tokens={requested} exceeds the exported IndexShare capacity "
                    f"{metadata['max_draft_tokens']}."
                )
            speculative["max_draft_tokens"] = requested
        self.configure_paged_sessions(genai_config)
        with open(config_path, "w") as config_file:
            config_file.write(serialize_genai_config(genai_config))

    def save_processing(self, model_name_or_path, extra_kwargs, out_dir):
        self.decoder.save_processing(model_name_or_path, extra_kwargs, out_dir)
        if not getattr(self, "text_only", False):
            save_image_processor(model_name_or_path, extra_kwargs, out_dir, self.hf_token)
