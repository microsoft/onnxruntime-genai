# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License

import copy
import json
import os

from builder_config import serialize_genai_config
from loaders.vision import load_qwen35_visual

from ..mtp import BlockDrafterModel
from ..qwen4.vision import Qwen4ExpVisionModel, save_image_processor
from .mtp import Qwen35DenseMTPModel, Qwen35MTPModel
from .text import Qwen35MoETextModel, Qwen35TextModel


class Qwen35MoEModel(BlockDrafterModel):
    """Composite Qwen3.5 MoE builder for the decoder and optional MTP graph."""

    def get_decoder_model_class(self):
        return Qwen35MoETextModel

    def get_mtp_model_class(self):
        return Qwen35MTPModel

    def __init__(self, config, io_dtype, onnx_dtype, ep, cache_dir, extra_options):
        super().__init__()
        decoder_options = self.make_mtp_init(config, extra_options)
        self.decoder = self.get_decoder_model_class()(
            copy.deepcopy(config), io_dtype, onnx_dtype, ep, cache_dir, decoder_options
        )
        self.mtp = None
        if self.mtp_attrs["build"]:
            self.make_mtp_model(config, io_dtype, onnx_dtype, ep, cache_dir, decoder_options)

        self.make_dflash2_init(io_dtype, extra_options)
        self.make_dspark_init(io_dtype, extra_options)

        self.vocab_size = self.decoder.vocab_size
        self.hf_token = self.decoder.hf_token
        self.hf_remote = self.decoder.hf_remote
        self.context_length = self.decoder.context_length
        self.exclude_embeds = self.decoder.exclude_embeds
        self.model_type = self.decoder.model_type
        self.vision = None
        self.vision_config = getattr(config, "vision_config", None)
        if self.is_packed_vision():
            if self.vision_config is None:
                raise ValueError("The Qwen3.5 packed vision export requires vision configuration.")
            if self.vision_config.out_hidden_size != self.decoder.hidden_size:
                raise ValueError("The Qwen3.5 vision output width must match the decoder embedding width.")
        if self.decoder.use_paged_attention and self.decoder.exclude_embeds and self.mtp is not None:
            mode = "vision" if self.is_packed_vision() else "with separate text embeddings"
            raise ValueError(
                f"Packed Qwen3.5 {mode} does not support MTP; set exclude_mtp=true or select a block drafter."
            )

    def is_packed_vision(self):
        return (
            self.decoder.use_paged_attention
            and self.decoder.exclude_embeds
            and not self.decoder.extra_options.get("text_only", False)
        )

    def make_mtp_init(self, config, extra_options):
        decoder_options = super().make_mtp_init(config, extra_options)
        text_config = getattr(config, "text_config", config)
        num_mtp_layers = getattr(text_config, "mtp_num_hidden_layers", None)
        if num_mtp_layers is None:
            num_mtp_layers = getattr(config, "mtp_num_hidden_layers", 0)
        self.mtp_attrs["build"] = (num_mtp_layers or 0) > 0
        self.mtp_attrs["shared_initializer_names"] = {"model.embed_tokens.weight"}
        # `_` catches the quantized table's `weight_Q4` / `weight_scales` pair.
        self.mtp_attrs["shared_initializer_prefixes"] = ("lm_head.MatMul.", "model.embed_tokens.weight_")

        block_drafter = self.requested_block_drafter(extra_options)
        if self.mtp_attrs["build"] and block_drafter:
            print(f"Skipping the MTP head: {block_drafter} supersedes it.")
            self.mtp_attrs["build"] = False

        if self.mtp_attrs["build"] and extra_options.get("exclude_mtp", False):
            print("Skipping the MTP head: exclude_mtp is set.")
            self.mtp_attrs["build"] = False

        quant_method = getattr(config, "quantization_config", {}).get("quant_method", "")
        if self.mtp_attrs["build"] and quant_method == "quark":
            print("Skipping the MTP head: Quark pre-quantized checkpoints do not include MTP weights.")
            self.mtp_attrs["build"] = False

        if not self.mtp_attrs["build"]:
            return decoder_options

        incompatible_options = [
            option for option in ("exclude_lm_head", "prune_lm_head") if extra_options.get(option, False)
        ]
        if incompatible_options:
            raise ValueError("Qwen3.5 MTP export cannot be combined with " + ", ".join(incompatible_options) + ".")
        decoder_options["include_hidden_states"] = True
        return decoder_options

    def make_mtp_model(self, config, io_dtype, onnx_dtype, ep, cache_dir, extra_options):
        self.mtp_attrs["io_dtype"] = io_dtype
        self.mtp_attrs["onnx_dtype"] = onnx_dtype
        self.mtp_attrs["extra_options"] = copy.deepcopy(extra_options)
        self.resolve_mtp_model_config(extra_options)

        mtp_options = self.mtp_attrs["extra_options"]
        self.drop_unusable_mtp_kv_scales(mtp_options)
        mtp_options["exclude_embeds"] = False
        mtp_options["filename"] = "mtp.onnx"
        mtp_options.pop("include_hidden_states", None)
        mtp_options.pop("exclude_lm_head", None)
        # The head is one layer deep and drafts for itself, so it never taps the target's
        # residual streams; inheriting the target's tap set would fail its layer-range check.
        mtp_options.pop("aux_hidden_state_layers", None)
        # A block drafter reads the target's aux hidden states, so it is never nested in the head.
        mtp_options.pop("dflash2_path", None)
        mtp_options.pop("dflash2_num_draft_tokens", None)
        mtp_options.pop("dspark_path", None)
        mtp_options.pop("dspark_num_draft_tokens", None)
        mtp_options.pop("dspark_top_k", None)
        self.mtp = self.get_mtp_model_class()(
            copy.deepcopy(config),
            self.mtp_attrs["io_dtype"],
            self.mtp_attrs["onnx_dtype"],
            ep,
            cache_dir,
            mtp_options,
        )

    def drop_unusable_mtp_kv_scales(self, mtp_options):
        scale_file = mtp_options.get("kv_cache_scale_file")
        if not scale_file:
            return
        try:
            with open(scale_file, encoding="utf-8") as handle:
                has_mtp_section = "mtp" in json.load(handle)
        except (OSError, ValueError):
            return
        if not has_mtp_section:
            mtp_options.pop("kv_cache_quant_scheme", None)
            mtp_options.pop("kv_cache_scale_file", None)

    def make_model(self, input_path):
        if self.is_packed_vision() and self.decoder.adapter_path:
            from peft.utils.save_and_load import load_peft_weights  # noqa: PLC0415

            adapter = load_peft_weights(
                self.decoder.adapter_path, device="cpu", cache_dir=self.decoder.cache_dir, token=self.hf_token
            )
            if any("visual" in name.split(".") for name in adapter):
                raise ValueError(
                    "Packed Qwen3.5 vision does not support vision-targeted adapters; export a merged checkpoint."
                )
        self.decoder.make_model(input_path)
        if self.is_packed_vision():
            visual = load_qwen35_visual(
                self.decoder.resolve_transformers_class("Qwen3_5VisionModel"),
                self.vision_config,
                input_path if os.path.isdir(input_path) else self.decoder.model_name_or_path,
                cache_dir=self.decoder.cache_dir,
                token=self.hf_token,
                revision=getattr(self.decoder, "revision", None),
            )
            self.vision = Qwen4ExpVisionModel(self.vision_config, visual, self.decoder.io_dtype)
        if self.mtp is not None:
            print("Building MTP (multi-token prediction) head -> mtp.onnx")
            self.mtp.make_model(input_path)
        self.make_dflash2_model(input_path)
        self.make_dspark_model(input_path)

    def save_model(self, output_dir):
        self.decoder.save_model(output_dir)
        if self.vision is not None:
            self.vision.save_model(output_dir)
        if self.mtp is not None:
            self.mtp.save_model(output_dir)
            self.mtp_attrs["shared_initializers"] = self.share_initializers(
                output_dir, self.decoder.filename, self.mtp.filename
            )
        self.save_dflash2_model(output_dir)
        self.save_dspark_model(output_dir)

    def make_genai_config(self, config, extra_kwargs, out_dir):
        self.decoder.model_type = self.model_type
        self.decoder.make_genai_config(config, extra_kwargs, out_dir)
        if self.decoder.use_paged_attention and self.decoder.exclude_embeds:
            self.add_packed_components_to_genai_config(config, out_dir)
        if self.mtp is not None:
            self.add_mtp_to_genai_config(out_dir)
        if self.dflash2 is not None:
            self.add_dflash2_to_genai_config(out_dir)
        if self.dspark is not None:
            self.add_dspark_to_genai_config(out_dir)
        if self.dflash2 is not None or self.dspark is not None:
            self.make_block_drafter_search_defaults(out_dir)

    def add_packed_components_to_genai_config(self, config, out_dir):
        config_path = os.path.join(out_dir, "genai_config.json")
        with open(config_path) as config_file:
            genai_config = json.load(config_file)
        model_config = genai_config["model"]
        if self.is_packed_vision():
            model_config["image_token_id"] = config.image_token_id
            model_config["vision_start_token_id"] = config.vision_start_token_id
            model_config["vision"] = {
                "filename": "vision.onnx",
                "spatial_merge_size": config.vision_config.spatial_merge_size,
                "patch_size": config.vision_config.patch_size,
                "inputs": {"pixel_values": "pixel_values", "image_grid_thw": "image_grid_thw"},
                "outputs": {"image_features": "image_features"},
            }
        # Configuration-only exports do not construct the lookup graph.
        model_config.setdefault(
            "embedding",
            {
                "filename": "embedding.onnx",
                "session_options": {"intra_op_num_threads": 1},
                "inputs": {"input_ids": "input_ids"},
                "outputs": {"inputs_embeds": "inputs_embeds"},
            },
        )
        with open(config_path, "w") as config_file:
            config_file.write(serialize_genai_config(genai_config))

    def add_mtp_to_genai_config(self, out_dir):
        config_path = os.path.join(out_dir, "genai_config.json")
        with open(config_path) as config_file:
            genai_config = json.load(config_file)

        decoder_outputs = genai_config["model"]["decoder"].setdefault("outputs", {})
        decoder_outputs.setdefault("hidden_states", "hidden_states")
        genai_config["model"]["mtp"] = {
            "enabled": True,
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
            },
            "outputs": {
                "logits": "logits",
                "hidden_states": "hidden_states_out",
                "present_key_names": "present.%d.key",
                "present_value_names": "present.%d.value",
            },
        }
        dynamic_batching = genai_config.get("engine", {}).get("dynamic_batching")
        if dynamic_batching is not None:
            dynamic_batching.setdefault("prefix_caching", False)
        self.add_shared_initializers_to_genai_config(genai_config)

        with open(config_path, "w") as config_file:
            config_file.write(serialize_genai_config(genai_config))
        print("Added 'mtp' section to genai_config.json")

    def save_processing(self, model_name_or_path, extra_kwargs, out_dir):
        self.decoder.save_processing(model_name_or_path, extra_kwargs, out_dir)
        if self.is_packed_vision():
            save_image_processor(model_name_or_path, extra_kwargs, out_dir, self.hf_token)


class Qwen35Model(Qwen35MoEModel):
    """Composite dense Qwen3.5/Qwen3.8 builder with an optional MTP graph."""

    def get_decoder_model_class(self):
        return Qwen35TextModel

    def get_mtp_model_class(self):
        return Qwen35DenseMTPModel
