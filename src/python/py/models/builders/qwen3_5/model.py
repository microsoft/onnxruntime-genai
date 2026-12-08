# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License

import copy
import json
import os

import onnx_ir as ir
from builder_config import serialize_genai_config
from loaders.vision import load_qwen35_visual

from ..block_drafter import (
    BLOCK_DRAFTER_EXTRA_OPTIONS,
    BLOCK_DRAFTER_PATH_OPTIONS,
    resolve_block_drafter_builder_class,
    resolve_block_drafter_spec_class,
)
from ..mtp import MTPModel
from ..qwen3_8.vision import Qwen4ExpVisionModel, save_image_processor
from .mtp import Qwen35DenseMTPModel, Qwen35MTPModel
from .text import Qwen35MoETextModel, Qwen35TextModel


class Qwen35MoEModel(MTPModel):
    """Composite Qwen3.5 MoE builder for the decoder and optional MTP or block-drafter graph."""

    # Extra options naming a block drafter. The Engine drives one drafter per model, so any of
    # these supersedes the MTP head rather than shipping beside it.
    block_drafter_options = BLOCK_DRAFTER_PATH_OPTIONS

    def requested_block_drafter(self, extra_options):
        requested = [name for name in self.block_drafter_options if extra_options.get(name)]
        if len(requested) > 1:
            raise ValueError("Block drafter options are mutually exclusive: " + ", ".join(requested) + ".")
        return requested[0] if requested else None

    def get_decoder_model_class(self):
        return Qwen35MoETextModel

    def get_mtp_model_class(self):
        return Qwen35MTPModel

    def __init__(self, config, io_dtype, onnx_dtype, ep, cache_dir, extra_options):
        super().__init__()
        self.split_cpu_embedding = bool(extra_options.get("split_cpu_embedding", False))
        if self.split_cpu_embedding:
            extra_options = copy.deepcopy(extra_options)
            extra_options["exclude_embeds"] = True
            extra_options.setdefault("text_only", True)
        decoder_options = self.make_mtp_init(config, extra_options)
        self.decoder = self.get_decoder_model_class()(
            copy.deepcopy(config), io_dtype, onnx_dtype, ep, cache_dir, decoder_options
        )
        if self.split_cpu_embedding:
            self.decoder.embed_attrs["emit_component"] = True
        self.mtp = None
        if self.mtp_attrs["build"]:
            self.make_mtp_model(config, io_dtype, onnx_dtype, ep, cache_dir, decoder_options)

        self.drafter = None
        self.drafter_kind = None
        self.drafter_path = None
        self.drafter_attrs = None
        self.drafter_shared_initializers = []
        self.make_drafter_init(io_dtype, extra_options)

        self.vocab_size = self.decoder.vocab_size
        self.hf_token = self.decoder.hf_token
        self.hf_remote = self.decoder.hf_remote
        self.context_length = self.decoder.context_length
        self.exclude_embeds = self.decoder.exclude_embeds
        self.model_type = self.decoder.model_type
        self.vision = None
        self.vision_config = getattr(config, "vision_config", None)
        self.export_packed_vision = (
            self.decoder.use_paged_attention
            and self.decoder.exclude_embeds
            and not self.split_cpu_embedding
        )
        if self.export_packed_vision:
            if self.vision_config is None or self.decoder.extra_options.get("text_only", False):
                raise ValueError(
                    "The Qwen3.5 packed embedding export requires vision configuration and cannot use text_only."
                )
            if self.vision_config.out_hidden_size != self.decoder.hidden_size:
                raise ValueError("The Qwen3.5 vision output width must match the decoder embedding width.")
            if self.mtp is not None:
                raise ValueError(
                    "Packed Qwen3.5 vision does not support MTP; set exclude_mtp=true or select a block drafter."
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
        for option in BLOCK_DRAFTER_EXTRA_OPTIONS:
            mtp_options.pop(option, None)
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
        if self.export_packed_vision and self.decoder.adapter_path:
            from peft.utils.save_and_load import load_peft_weights  # noqa: PLC0415

            adapter = load_peft_weights(
                self.decoder.adapter_path, device="cpu", cache_dir=self.decoder.cache_dir, token=self.hf_token
            )
            if any("visual" in name.split(".") for name in adapter):
                raise ValueError(
                    "Packed Qwen3.5 vision does not support vision-targeted adapters; export a merged checkpoint."
                )
        self.decoder.make_model(input_path)
        if self.export_packed_vision:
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
        self.make_drafter_model(input_path)

    def save_model(self, output_dir):
        self.decoder.save_model(output_dir)
        if self.vision is not None:
            self.vision.save_model(output_dir)
        if self.mtp is not None:
            self.mtp.save_model(output_dir)
            self.mtp_attrs["shared_initializers"] = self.share_initializers(
                output_dir, self.decoder.filename, self.mtp.filename
            )
        self.save_drafter_model(output_dir)

    def make_genai_config(self, config, extra_kwargs, out_dir):
        self.decoder.model_type = self.model_type
        self.decoder.make_genai_config(config, extra_kwargs, out_dir)
        if self.export_packed_vision:
            self.add_vision_to_genai_config(config, out_dir)
        if self.mtp is not None:
            self.add_mtp_to_genai_config(out_dir)
        if getattr(self, "drafter", None) is not None:
            self.add_drafter_to_genai_config(out_dir)
            self.make_block_drafter_search_defaults(out_dir)

    def make_block_drafter_search_defaults(self, out_dir):
        """Ship greedy search defaults alongside a block drafter.

        ``Engine::PrepareDflash2Feeds`` sets ``wants_drafts = greedy && ...``, so a checkpoint
        whose ``generation_config.json`` asks for sampling would decode with zero drafts and no
        error. Only ``do_sample`` is cleared; ``top_k``/``top_p``/``temperature`` stay as the
        checkpoint declared them, so a caller who opts back into sampling per turn still gets them.
        """
        config_path = os.path.join(out_dir, "genai_config.json")
        with open(config_path) as config_file:
            genai_config = json.load(config_file)

        if not genai_config["search"].get("do_sample", False):
            return
        genai_config["search"]["do_sample"] = False
        with open(config_path, "w") as config_file:
            config_file.write(serialize_genai_config(genai_config))
        print("Set search.do_sample to false: a block drafter only proposes drafts for greedy turns.")

    def add_vision_to_genai_config(self, config, out_dir):
        config_path = os.path.join(out_dir, "genai_config.json")
        with open(config_path) as config_file:
            genai_config = json.load(config_file)
        model_config = genai_config["model"]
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
        if self.export_packed_vision:
            save_image_processor(model_name_or_path, extra_kwargs, out_dir, self.hf_token)

    def require_specforge_aux_taps(self, target_layer_ids, drafter_name):
        if not target_layer_ids:
            raise ValueError(f"The {drafter_name} checkpoint must define at least one target_layer_ids entry.")

        aux_layers = [layer_id + 1 for layer_id in target_layer_ids]
        untappable = [layer_id - 1 for layer_id in aux_layers if not 1 <= layer_id < self.decoder.num_layers]
        if untappable:
            raise ValueError(
                f"The {drafter_name} checkpoint targets decoder layers {untappable}, whose outputs the exporter "
                f"cannot expose; target_layer_ids must lie in [0, {self.decoder.num_layers - 1})."
            )

        expected = ",".join(str(layer_id) for layer_id in aux_layers)
        actual = ",".join(str(layer_id) for layer_id in self.decoder.aux_hidden_state_layers)
        if actual != expected:
            raise ValueError(
                f"The {drafter_name} drafter needs aux_hidden_state_layers={expected} on the main model, "
                f"got '{actual}'."
            )

    def block_drafter_precision(self, extra_options, option_name):
        precision = str(extra_options.get(option_name, "bf16")).lower()
        allowed = {"bf16", "int4", "int8"}
        if extra_options.get("_drafter_quant_config") is not None:
            allowed.add("int2")
        if precision not in allowed:
            raise ValueError(f"{option_name} must be one of {sorted(allowed)}, got '{precision}'.")
        return precision

    def block_drafter_quant(self, precision, quant_config=None):
        """Resolve weight-only quantization for a block-drafter body, or ``None`` to keep it dense."""
        if precision == "bf16":
            return None
        bits = int(precision.removeprefix("int"))
        block_size = int(
            quant_config.weights.block_size
            if quant_config is not None
            else self.decoder.quant_attrs["matmul_block_size"]
        )
        prepack = self.decoder.matmul_attrs["weights_prepacked"] if self.decoder.ep == "cuda" and bits != 2 else 0
        return {"bits": bits, "block_size": block_size, "prepack": prepack}

    def block_drafter_lm_head_quant(self):
        """Resolve how a block drafter gets its LM head, or ``None`` to keep it dense.

        The drafter's LM head *is* the target's, so it reuses the target's initializers rather
        than quantizing a second copy (see ``adopt_target_tensors``). Only the 4-bit
        symmetric/``default`` ``MatMulNBits`` convention is wired up here; any other algorithm,
        bit width or output format leaves the head dense instead of guessing at initializer names.
        """
        decoder = self.decoder
        if decoder.exclude_lm_head or not decoder.is_lm_head_quantized():
            return None
        if decoder.quant_attrs["use_qdq"]:
            print(
                "Leaving the block drafter's LM head dense: use_qdq makes the target write a "
                "DequantizeLinear/MatMul pair instead of the MatMulNBits this exporter can reuse."
            )
            return None
        # decoder.make_model has already dropped its weights, so this predicts the to_nbits names.
        head_bits, head_block_size, weight_name, scales_name, zero_point_name = (
            decoder.make_tied_quantized_embedding_input_names(None)
        )
        if head_bits != 4:
            print(
                f"Leaving the block drafter's LM head dense: only a 4-bit target LM head is reused, "
                f"and the target's is {head_bits}-bit."
            )
            return None
        shareable = (
            weight_name == f"lm_head.MatMul.weight_Q{head_bits}"
            and scales_name == "lm_head.MatMul.weight_scales"
            and not zero_point_name
        )
        if not shareable:
            print(
                f"Leaving the block drafter's LM head dense: the target writes '{weight_name}', "
                "which this exporter does not know how to reuse."
            )
            return None
        prepack = int(decoder.matmul_attrs["weights_prepacked"]) if decoder.ep == "cuda" else 0
        if decoder.tied_quantized_embeddings:
            # The prepack pass leaves a weight the tied embedding also reads in the raw layout.
            prepack = 0
        adopt_target = not (prepack and decoder.io_dtype != ir.DataType.FLOAT16)
        if not adopt_target:
            print(
                "Keeping a private raw quantized block-drafter LM head because its BF16 layout "
                "cannot adopt the target's prepacked quantized weight."
            )
            prepack = 0
        return {
            "bits": head_bits,
            "block_size": head_block_size,
            "prepack": prepack,
            "adopt_target": adopt_target,
        }

    def block_drafter_embed_quant(self):
        """Resolve the target's quantized embedding table, or ``None`` if the drafter keeps a dense one.

        The drafter embeds with the target's table, so when the target quantizes it the drafter has
        to emit the same ``GatherBlockQuantized`` over the same initializers. Emitting a dense
        ``Gather`` instead costs a second, unshareable copy of the largest tensor in either graph.
        """
        decoder = self.decoder
        if decoder.exclude_embeds or decoder.onnx_dtype not in {ir.DataType.INT4, ir.DataType.UINT4}:
            return None
        if "Gather" not in decoder.quant_attrs["op_types_to_quantize"]:
            return None
        if "/model/embed_tokens/Gather" in decoder.quant_attrs["nodes_to_exclude"]:
            return None
        if decoder.tied_quantized_embeddings:
            # Tied embeddings gather from a reshape of the quantized LM head rather than from a
            # table of their own, so there is no `model.embed_tokens.weight_Q4` to adopt.
            print(
                "Leaving the block drafter's embedding dense: shared_embeddings makes the target "
                "gather from its LM head weight, which this exporter does not know how to reuse."
            )
            return None
        if decoder.quant_attrs.get("embedding_bits", 4) != 4:
            # embedding_quant_type=int8 writes its own model.embed_tokens.weight_Q8, which this exporter does not reuse.
            print("Leaving the block drafter's embedding dense: the target's embedding table is not 4-bit.")
            return None
        # Only the symmetric/`default` convention names the table `*.weight_Q4` / `*.weight_scales`.
        if decoder.quantization_algo != "default" or not decoder.quant_attrs["is_symmetric"]:
            print(
                f"Leaving the block drafter's embedding dense: the target quantizes it with "
                f"'{decoder.quantization_algo}', whose initializer names this exporter does not know how to reuse."
            )
            return None
        return {"bits": 4, "block_size": int(decoder.quant_attrs["matmul_block_size"])}

    def make_drafter_init(self, io_dtype, extra_options):
        """Initialize the configured block drafter (DFlash 2, DSpark, or DSpine), if any."""
        option_name = self.requested_block_drafter(extra_options)
        if not option_name:
            return
        kind = option_name.removesuffix("_path")
        existing_kind = getattr(self, "drafter_kind", None)
        existing_path = getattr(self, "drafter_path", None)
        if existing_path and existing_kind and existing_kind != kind:
            raise ValueError(f"{option_name} and {existing_kind}_path are mutually exclusive.")

        spec_cls = resolve_block_drafter_spec_class(kind)
        attrs = spec_cls.parse_export_options(self, io_dtype, extra_options)
        self.drafter_kind = kind
        self.drafter_path = extra_options[option_name]
        self.drafter_attrs = attrs

    def make_drafter_model(self, input_path):
        """Build the configured ``BlockDrafterBuilder`` instance into ``self.drafter``."""
        draft_path = getattr(self, "drafter_path", None)
        kind = getattr(self, "drafter_kind", None)
        if not draft_path or not kind:
            return
        spec_cls = resolve_block_drafter_spec_class(kind)
        builder_cls = resolve_block_drafter_builder_class(kind)
        display_name = spec_cls.display_name
        default_filename = spec_cls.default_filename
        requires_local = spec_cls.requires_local_target_snapshot
        print(f"Building {display_name} draft model -> {default_filename}")
        if input_path and os.path.isdir(input_path):
            target_dir = input_path
        elif requires_local:
            from huggingface_hub import snapshot_download  # noqa: PLC0415

            target_dir = snapshot_download(
                self.decoder.model_name_or_path,
                cache_dir=self.decoder.cache_dir,
                token=self.decoder.hf_token,
            )
        else:
            target_dir = self.decoder.model_name_or_path

        kwargs = spec_cls.build_constructor_kwargs(self, self.drafter_attrs)
        self.drafter = builder_cls(
            draft_path,
            target_dir,
            self.drafter_attrs["io_dtype"],
            self.decoder.attention_attrs["paged_block_size"],
            self.decoder.context_length,
            **kwargs,
        )
        self.drafter.make_model()

    def save_drafter_model(self, output_dir):
        """Save ``self.drafter`` and record shared initializers with the target model."""
        drafter = getattr(self, "drafter", None)
        if drafter is None:
            return
        kind = getattr(self, "drafter_kind", None) or getattr(drafter, "config_section_name", "") or "dflash2"
        display_name = getattr(drafter, "display_name", None) or {
            "dflash2": "DFlash 2",
            "dspark": "DSpark",
            "dspine": "DSpine",
        }.get(kind, kind)
        attrs = getattr(self, "drafter_attrs", None) or {}
        policies = attrs.get("shared_weight_policies")
        if policies is None and kind != "dspark":
            policies = {"embedding": "auto", "lm_head": "auto"}
        self.drafter_shared_initializers = self.save_block_drafter_model(
            drafter,
            output_dir,
            display_name,
            policies,
        )

    def save_block_drafter_model(self, drafter, output_dir, drafter_name, shared_weight_policies=None):
        """Save model-owned data and describe matching target tensors for runtime sharing."""
        if hasattr(drafter, "adopt_target_tensors"):
            target_path = os.path.join(output_dir, self.decoder.filename)
            embedding_model = getattr(self.decoder, "embedding_model", None)
            if embedding_model is not None:
                drafter.adopt_target_tensors(
                    target_path,
                    embedding_model_path=os.path.join(output_dir, embedding_model.filename),
                )
            else:
                drafter.adopt_target_tensors(target_path)
        drafter.save_model(output_dir)

        initializer_names = set(getattr(getattr(drafter, "graph", None), "initializers", {}))
        embedding_initializers = (
            drafter.embedding_initializers()
            if hasattr(drafter, "embedding_initializers")
            else frozenset(name for name in initializer_names if name.startswith("model.embed_tokens."))
        )
        head_initializers = frozenset(name for name in initializer_names if name.startswith("lm_head.MatMul."))
        embedding = getattr(drafter, "embed_quant", None)
        if not embedding_initializers and not getattr(drafter, "exclude_embeds", False):
            embedding_initializers = (
                frozenset(
                    {
                        f"model.embed_tokens.weight_Q{embedding['bits']}",
                        "model.embed_tokens.weight_scales",
                    }
                )
                if embedding is not None
                else frozenset({"model.embed_tokens.weight"})
            )
        head = getattr(drafter, "lm_head_quant", None)
        if not head_initializers:
            head_initializers = (
                frozenset({f"lm_head.MatMul.weight_Q{head['bits']}", "lm_head.MatMul.weight_scales"})
                if head is not None
                else frozenset({"lm_head.MatMul.weight"})
            )
        # A head the drafter had to quantize itself must keep its private copy; an adopted one is
        # the target's own tensor and has to fold back onto it.
        adopted = set(head_initializers if head is not None and head["adopt_target"] else ())
        required = set(adopted)
        private = set(head_initializers - adopted) if head is not None else set()

        if shared_weight_policies is not None:
            if embedding_initializers & head_initializers and set(shared_weight_policies.values()) == {"required", "off"}:
                raise ValueError("A tied embedding and LM head cannot have conflicting required/off sharing policies.")
            for tensor_name, initializers in (
                ("embedding", embedding_initializers),
                ("lm_head", head_initializers),
            ):
                policy = shared_weight_policies[tensor_name]
                if policy == "off":
                    adopted.difference_update(initializers)
                    required.difference_update(initializers)
                    private.update(initializers)
                elif policy == "required":
                    if tensor_name == "lm_head" and head is not None and not head["adopt_target"]:
                        raise ValueError("required LM-head sharing is incompatible with the drafter's private layout")
                    adopted.update(initializers)
                    required.update(initializers)
                    private.difference_update(initializers)

        shared = self.share_initializers(
            output_dir,
            self.decoder.filename,
            drafter.filename,
            adopt_source_initializers=adopted,
            required_source_initializers=required,
            excluded_source_initializers=private,
        )
        shared_names = {entry["name"] for entry in shared}
        missing = required - shared_names
        if missing:
            raise ValueError("Required shared initializers are unavailable: " + ", ".join(sorted(missing)))
        self.warn_unshared_lm_head(
            drafter,
            shared,
            drafter_name,
            shared_weight_policies.get("lm_head", "auto") if shared_weight_policies is not None else "auto",
        )
        return shared

    def warn_unshared_lm_head(self, drafter, shared, drafter_name, sharing_policy="auto"):
        """Report a drafter head that stayed a separate copy instead of folding onto the target's.

        The drafter adopts the target's own initializers, so the two are identical by
        construction and this should never fire. If it does, the bytes on disk diverged
        somewhere after ``adopt_target_tensors``, which costs both a duplicated copy and the
        guarantee that the drafter scores with the head the target verifies with.
        """
        head = drafter.lm_head_quant
        if sharing_policy == "off" or head is None or not head["adopt_target"]:
            return
        weight_name = f"lm_head.MatMul.weight_Q{head['bits']}"
        if any(entry["name"] == weight_name for entry in shared):
            return
        print(
            f"WARNING: the {drafter_name} LM head adopted the target's '{weight_name}' but did not "
            "share it. The two copies may no longer agree."
        )

    def add_drafter_to_genai_config(self, out_dir):
        """Write ``model.<drafter_section>`` into ``genai_config.json`` for ``self.drafter``."""
        drafter = getattr(self, "drafter", None)
        if drafter is None:
            return
        config_path = os.path.join(out_dir, "genai_config.json")
        with open(config_path) as config_file:
            genai_config = json.load(config_file)

        decoder = genai_config["model"]["decoder"]
        decoder.setdefault("outputs", {}).setdefault("aux_hidden_states", "aux_hidden_states")

        section = drafter.genai_config_section()
        section["aux_hidden_state_layers"] = list(self.decoder.aux_hidden_state_layers)
        section_name = (
            getattr(drafter, "config_section_name", None)
            or getattr(self, "drafter_kind", None)
            or os.path.splitext(os.path.basename(section.get("filename", "dflash2.onnx")))[0]
        )
        shared_initializers = getattr(self, "drafter_shared_initializers", None)
        if shared_initializers:
            existing = decoder.get("shared_initializers", [])
            known = {json.dumps(entry, sort_keys=True) for entry in existing}
            for entry in shared_initializers:
                if json.dumps(entry, sort_keys=True) not in known:
                    existing.append(entry)
            decoder["shared_initializers"] = existing
            section["shared_initializers"] = shared_initializers
        genai_config["model"][section_name] = section

        dynamic_batching = genai_config.get("engine", {}).get("dynamic_batching")
        if dynamic_batching is not None:
            if hasattr(drafter, "disables_prefix_caching_by_default"):
                disable_prefix_caching = drafter.disables_prefix_caching_by_default(section)
            else:
                builder_cls = resolve_block_drafter_builder_class(section_name)
                disable_prefix_caching = builder_cls.disables_prefix_caching_by_default(section)
            if disable_prefix_caching:
                dynamic_batching.setdefault("prefix_caching", False)

        with open(config_path, "w") as config_file:
            config_file.write(serialize_genai_config(genai_config))
        print(f"Added '{section_name}' section to genai_config.json")

    # Compatibility delegates for existing DFlash 2 / DSpark unit-test fixtures; all state lives on
    # `self.drafter` and the generic `make_drafter_*` / `save_drafter_model` / `add_drafter_to_genai_config` methods.
    @property
    def dflash2(self):
        return getattr(self, "drafter", None) if getattr(self, "drafter_kind", None) in (None, "dflash2") else None

    @dflash2.setter
    def dflash2(self, value):
        self.drafter = value
        self.drafter_kind = "dflash2" if value is not None else None

    @property
    def dspark(self):
        return getattr(self, "drafter", None) if getattr(self, "drafter_kind", None) == "dspark" else None

    @dspark.setter
    def dspark(self, value):
        self.drafter = value
        self.drafter_kind = "dspark" if value is not None else None

    @property
    def dflash2_path(self):
        return getattr(self, "drafter_path", None) if getattr(self, "drafter_kind", None) == "dflash2" else None

    @dflash2_path.setter
    def dflash2_path(self, value):
        self.drafter_path = value
        self.drafter_kind = "dflash2" if value else None

    @property
    def dspark_path(self):
        return getattr(self, "drafter_path", None) if getattr(self, "drafter_kind", None) == "dspark" else None

    @dspark_path.setter
    def dspark_path(self, value):
        self.drafter_path = value
        self.drafter_kind = "dspark" if value else None

    @property
    def dflash2_attrs(self):
        return getattr(self, "drafter_attrs", None) if getattr(self, "drafter_kind", None) == "dflash2" else None

    @dflash2_attrs.setter
    def dflash2_attrs(self, value):
        self.drafter_attrs = value
        if value is not None:
            self.drafter_kind = "dflash2"

    @property
    def dspark_attrs(self):
        return getattr(self, "drafter_attrs", None) if getattr(self, "drafter_kind", None) == "dspark" else None

    @dspark_attrs.setter
    def dspark_attrs(self, value):
        self.drafter_attrs = value
        if value is not None:
            self.drafter_kind = "dspark"

    @property
    def dflash2_shared_initializers(self):
        return getattr(self, "drafter_shared_initializers", [])

    @dflash2_shared_initializers.setter
    def dflash2_shared_initializers(self, value):
        self.drafter_shared_initializers = value

    @property
    def dspark_shared_initializers(self):
        return getattr(self, "drafter_shared_initializers", [])

    @dspark_shared_initializers.setter
    def dspark_shared_initializers(self, value):
        self.drafter_shared_initializers = value

    @property
    def dflash2_shared_weight_policies(self):
        attrs = getattr(self, "drafter_attrs", None) or {}
        return attrs.get("shared_weight_policies", {"embedding": "auto", "lm_head": "auto"})

    @dflash2_shared_weight_policies.setter
    def dflash2_shared_weight_policies(self, value):
        if getattr(self, "drafter_attrs", None) is None:
            self.drafter_attrs = {}
        self.drafter_attrs["shared_weight_policies"] = value

    def make_dflash2_init(self, io_dtype, extra_options):
        if extra_options.get("dflash2_path"):
            self.make_drafter_init(io_dtype, extra_options)
        else:
            self.dflash2_path = None

    def make_dflash2_model(self, input_path):
        if self.dflash2_path:
            self.make_drafter_model(input_path)

    def save_dflash2_model(self, output_dir):
        if self.dflash2 is not None:
            self.save_drafter_model(output_dir)

    def add_dflash2_to_genai_config(self, out_dir):
        if self.dflash2 is not None:
            self.add_drafter_to_genai_config(out_dir)

    def make_dspark_init(self, io_dtype, extra_options):
        if extra_options.get("dspark_path"):
            self.make_drafter_init(io_dtype, extra_options)
        elif getattr(self, "drafter_kind", None) == "dspark":
            self.dspark_path = None

    def make_dspark_model(self, input_path):
        if self.dspark_path:
            self.make_drafter_model(input_path)

    def save_dspark_model(self, output_dir):
        if self.dspark is not None:
            self.save_drafter_model(output_dir)

    def add_dspark_to_genai_config(self, out_dir):
        if self.dspark is not None:
            self.add_drafter_to_genai_config(out_dir)


class Qwen35Model(Qwen35MoEModel):
    """Composite dense Qwen3.5/Qwen3.8 builder with an optional MTP graph."""

    def get_decoder_model_class(self):
        return Qwen35TextModel

    def get_mtp_model_class(self):
        return Qwen35DenseMTPModel
