# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.  See License.txt in the project root for
# license information.
# -------------------------------------------------------------------------

import copy
import json
import os
import shutil

import onnx_ir as ir
from builder_config import serialize_genai_config
from quantization import QuantConfig

from .base import Model


class MTPModel(Model):
    """Base class for composite models with an optional MTP graph."""

    def __init__(self):
        super().__init__(graph_name="mtp_package")

    def make_mtp_init(self, config, extra_options):
        self.mtp_attrs = {
            "build": False,  # Whether the source checkpoint declares an MTP graph.
            "shared_initializers": [],  # Initializers shared by the decoder and MTP graph after saving.
            "shared_initializer_names": set(),  # Exact initializer names eligible for sharing.
            "shared_initializer_prefixes": (),  # Initializer name prefixes eligible for sharing.
            "io_dtype": None,  # MTP graph I/O dtype, independently configurable.
            "onnx_dtype": None,  # MTP graph weight dtype, independently configurable.
            "extra_options": None,  # Builder options inherited or overridden for MTP.
        }
        return copy.deepcopy(extra_options)

    def resolve_mtp_model_config(self, extra_options):
        mtp_quant_config_value = extra_options.get("mtp_quant_config")
        if mtp_quant_config_value is None:
            return

        inherited_options = {
            key: copy.deepcopy(extra_options[key])
            for key in ("hf_token", "hf_remote", "shared_embeddings")
            if key in extra_options
        }
        quant_config = (
            copy.deepcopy(mtp_quant_config_value)
            if isinstance(mtp_quant_config_value, QuantConfig)
            else QuantConfig.from_json(mtp_quant_config_value)
        )
        if (
            quant_config.weights.type == "int2"
            or quant_config.moe.type == "int2"
            or any(override.type == "int2" for override in quant_config.weights.overrides)
        ):
            raise ValueError("MTP quant_config does not support int2; use DFlash2")
        self.mtp_attrs["io_dtype"], self.mtp_attrs["onnx_dtype"] = quant_config.to_onnx_dtypes()
        inherited_options["_quant_config"] = quant_config
        self.mtp_attrs["extra_options"] = inherited_options

    def is_shared_initializer(self, name):
        return name in self.mtp_attrs["shared_initializer_names"] or name.startswith(
            self.mtp_attrs["shared_initializer_prefixes"]
        )

    def make_external_tensor(self, tensor, location, offset, length):
        return ir.ExternalTensor(
            location,
            offset,
            length,
            tensor.dtype,
            shape=tensor.shape,
            name=tensor.name,
            doc_string=tensor.doc_string,
            metadata_props=tensor.metadata_props,
            base_dir=tensor.base_dir,
        )

    def external_data_equal(self, path_a, offset_a, path_b, offset_b, length, chunk_size=1 << 22):
        with open(path_a, "rb") as file_a, open(path_b, "rb") as file_b:
            file_a.seek(offset_a)
            file_b.seek(offset_b)
            remaining = length
            while remaining:
                read_size = min(chunk_size, remaining)
                data_a = file_a.read(read_size)
                data_b = file_b.read(read_size)
                if len(data_a) != read_size or data_a != data_b:
                    return False
                remaining -= read_size
        return True

    def find_shared_initializers(
        self,
        source_model,
        target_model,
        source_data,
        target_data,
        adopt_source_initializers=frozenset(),
        excluded_source_initializers=frozenset(),
    ):
        source_data_name = os.path.basename(source_data)
        target_data_name = os.path.basename(target_data)
        source_data_size = os.path.getsize(source_data)
        target_data_size = os.path.getsize(target_data)
        source_info = {}
        for name, initializer in source_model.graph.initializers.items():
            tensor = initializer.const_value
            if (
                isinstance(tensor, ir.ExternalTensor)
                and os.fspath(tensor.location) == source_data_name
                and tensor.offset is not None
                and tensor.length is not None
                and tensor.offset >= 0
                and tensor.length >= 0
                and tensor.offset <= source_data_size
                and tensor.length <= source_data_size - tensor.offset
                and name not in excluded_source_initializers
                and self.is_shared_initializer(name)
            ):
                source_info[name] = (tensor.dtype.value, tuple(tensor.shape), tensor.offset, tensor.length)

        shared = {}
        for name, (data_type, dims, source_offset, source_length) in source_info.items():
            target_initializer = target_model.graph.initializers.get(name)
            if target_initializer is None:
                continue
            target_tensor = target_initializer.const_value
            if (
                not isinstance(target_tensor, ir.ExternalTensor)
                or os.fspath(target_tensor.location) != target_data_name
                or target_tensor.offset is None
                or target_tensor.length is None
                or target_tensor.offset < 0
                or target_tensor.length < 0
                or target_tensor.offset > target_data_size
                or target_tensor.length > target_data_size - target_tensor.offset
                or target_tensor.dtype.value != data_type
                or tuple(target_tensor.shape) != dims
                or target_tensor.length != source_length
            ):
                continue
            if name in adopt_source_initializers or self.external_data_equal(
                source_data, source_offset, target_data, target_tensor.offset, source_length
            ):
                shared[name] = (source_offset, source_length, target_tensor.offset)
        return source_info, shared

    def stage_shared_initializers(self, target_model, source_data, target_data, shared):
        # Preserve offsets for every tensor, including attributes and subgraphs.
        # Runtime sharing is configured separately; graph references remain private.
        staged_data = target_data + ".tmp"
        target_data_size = os.path.getsize(target_data)
        tensors = [
            initializer.const_value
            for graph in target_model.graphs()
            for initializer in graph.initializers.values()
        ]
        for graph in target_model.graphs():
            for node in graph:
                for attribute in node.attributes.values():
                    if not attribute.is_ref() and attribute.type == ir.AttributeType.TENSOR:
                        tensors.append(attribute.as_tensor())
                    elif not attribute.is_ref() and attribute.type == ir.AttributeType.TENSORS:
                        tensors.extend(attribute.as_tensors())
        for tensor in tensors:
            if isinstance(tensor, ir.ExternalTensor) and os.fspath(tensor.location) == os.path.basename(target_data):
                if (
                    tensor.offset is None or tensor.length is None
                    or tensor.offset < 0 or tensor.length < 0
                    or tensor.offset > target_data_size
                    or tensor.length > target_data_size - tensor.offset
                ):
                    raise EOFError(f"Invalid external tensor range in {target_data}: {tensor.name}")
        shutil.copyfile(target_data, staged_data)
        with open(source_data, "rb") as source_file, open(staged_data, "r+b") as target_file:
            for name, (source_offset, length, target_offset) in shared.items():
                source_file.seek(source_offset)
                target_file.seek(target_offset)
                remaining = length
                while remaining:
                    data = source_file.read(min(1 << 22, remaining))
                    if not data:
                        raise EOFError(f"Unexpected end of {source_data} while copying initializer '{name}'.")
                    target_file.write(data)
                    remaining -= len(data)
        return staged_data

    def replace_shared_initializer_files(self, target_model_path, target_data, staged_model, staged_data):
        backup_model = target_model_path + ".bak"
        backup_data = target_data + ".bak"
        try:
            os.replace(target_data, backup_data)
            os.replace(target_model_path, backup_model)
            os.replace(staged_data, target_data)
            os.replace(staged_model, target_model_path)
        except Exception as exc:
            rollback_errors = []
            for backup_path, original_path in ((backup_data, target_data), (backup_model, target_model_path)):
                if os.path.exists(backup_path):
                    try:
                        os.replace(backup_path, original_path)
                    except Exception as rollback_exc:
                        rollback_errors.append(rollback_exc)
            for staged_path in (staged_data, staged_model):
                if os.path.exists(staged_path):
                    os.remove(staged_path)
            if rollback_errors:
                raise RuntimeError("Failed to restore auxiliary model files after replacement failure.") from exc
            return False

        os.remove(backup_data)
        os.remove(backup_model)
        return True

    def make_shared_initializer_config(self, source_info, shared, source_data_name):
        return [
            {
                "name": name,
                "data_file": source_data_name,
                "offset": str(source_offset),
                "length": str(length),
                "data_type": source_info[name][0],
                "shape": list(source_info[name][1]),
            }
            for name, (source_offset, length, _) in shared.items()
        ]

    def share_initializers(
        self,
        output_dir,
        source_file,
        target_file,
        adopt_source_initializers=frozenset(),
        required_source_initializers=frozenset(),
        excluded_source_initializers=frozenset(),
    ):
        """Configure runtime sharing while keeping each serialized graph self-contained.

        Initializers normally share only when their bytes match. Names in
        ``adopt_source_initializers`` instead use the source tensor whenever dtype, shape, and
        byte length match; callers must establish that those tensors are semantically identical.
        Names in ``excluded_source_initializers`` always keep the auxiliary model's private copy.
        """
        source_model_path = os.path.join(output_dir, source_file)
        target_model_path = os.path.join(output_dir, target_file)
        source_data = source_model_path + ".data"
        target_data = target_model_path + ".data"
        required_paths = (source_model_path, target_model_path, source_data, target_data)
        if not all(os.path.exists(path) for path in required_paths):
            return []

        staged_model = target_model_path + ".tmp"
        staged_data = target_data + ".tmp"
        try:
            source_model = ir.load(source_model_path)
            target_model = ir.load(target_model_path)
            source_info, shared = self.find_shared_initializers(
                source_model,
                target_model,
                source_data,
                target_data,
                adopt_source_initializers,
                excluded_source_initializers,
            )
            missing = required_source_initializers - shared.keys()
            if missing:
                raise ValueError("Required shared initializers are unavailable: " + ", ".join(sorted(missing)))
            if not shared:
                return []
            self.stage_shared_initializers(target_model, source_data, target_data, shared)
            ir.save(target_model, staged_model)
        except Exception as exc:
            for staged_path in (staged_data, staged_model):
                if os.path.exists(staged_path):
                    os.remove(staged_path)
            print(
                f"Warning: could not share auxiliary initializers ({exc}); duplicated copies remain in {target_data}."
            )
            return []

        if not self.replace_shared_initializer_files(target_model_path, target_data, staged_model, staged_data):
            print(
                f"Warning: could not commit shared auxiliary initializers; duplicated copies remain in {target_data}."
            )
            return []

        shared_size_mb = sum(length for _, length, _ in shared.values()) / 1e6
        print(f"Configured {shared_size_mb:.0f} MB of runtime initializer sharing; {target_data} remains self-contained.")
        return self.make_shared_initializer_config(source_info, shared, os.path.basename(source_data))

    def add_shared_initializers_to_genai_config(self, genai_config):
        if not self.mtp_attrs["shared_initializers"]:
            return
        genai_config["model"]["decoder"]["shared_initializers"] = self.mtp_attrs["shared_initializers"]
        genai_config["model"]["mtp"]["shared_initializers"] = self.mtp_attrs["shared_initializers"]


class BlockDrafterModel(MTPModel):
    """Base class for composite models with optional MTP and block-drafter graphs."""

    # Extra options naming a block drafter. The Engine drives one drafter per model, so any of
    # these supersedes the MTP head rather than shipping beside it.
    block_drafter_options = ("dflash2_path", "dspark_path")

    def __init__(self):
        super().__init__()
        self.dflash2 = None
        self.dflash2_shared_initializers = []
        self.dspark = None
        self.dspark_shared_initializers = []

    def requested_block_drafter(self, extra_options):
        requested = [name for name in self.block_drafter_options if extra_options.get(name)]
        if len(requested) > 1:
            raise ValueError("Block drafter options are mutually exclusive: " + ", ".join(requested) + ".")
        return requested[0] if requested else None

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

    def make_dflash2_init(self, io_dtype, extra_options):
        """DFlash 2 block drafter, exported as an auxiliary ``dflash2.onnx``.

        ``dflash2_path`` points at the draft checkpoint. The drafter has no embedding and no
        LM head of its own, so both come from the target source; sharing on disk is conditional. SpecForge taps
        the output of each ``target_layer_ids`` entry, which is the residual stream entering the
        following layer.
        """
        self.dflash2_path = extra_options.get("dflash2_path")
        if not self.dflash2_path:
            return
        if not self.decoder.use_paged_attention:
            raise ValueError("dflash2_path requires use_paged_attention=true.")

        self.dflash2_shared_weight_policies = copy.deepcopy(
            extra_options.get("_shared_weight_policies", {"embedding": "auto", "lm_head": "auto"})
        )
        drafter_quant_config = extra_options.get("_drafter_quant_config")
        drafter_io_dtype = (
            drafter_quant_config.to_onnx_dtypes()[0]
            if drafter_quant_config is not None
            else io_dtype
            if self.decoder.ep == "webgpu"
            else ir.DataType.BFLOAT16
        )
        if self.decoder.ep == "webgpu" and drafter_io_dtype != ir.DataType.FLOAT16:
            raise ValueError("WebGPU DFlash2 requires FP16 body activations and KV caches.")

        num_draft_tokens = None
        if "dflash2_num_draft_tokens" in extra_options:
            try:
                num_draft_tokens = int(extra_options["dflash2_num_draft_tokens"])
            except (TypeError, ValueError) as e:
                raise ValueError("dflash2_num_draft_tokens must be a positive integer.") from e
            if num_draft_tokens < 1:
                raise ValueError("dflash2_num_draft_tokens must be a positive integer.")

        self.dflash2_attrs = {
            "io_dtype": io_dtype,
            "compute_dtype": drafter_io_dtype,
            "num_draft_tokens": num_draft_tokens,
            "precision": self.block_drafter_precision(extra_options, "dflash2_precision"),
            "quant_config": drafter_quant_config,
        }

        with open(os.path.join(self.dflash2_path, "config.json"), encoding="utf-8") as handle:
            draft_config = json.load(handle)
        dflash_config = draft_config["dflash_config"]
        checkpoint_draft_limit = int(dflash_config["block_size"]) - 1
        if num_draft_tokens is not None and num_draft_tokens > checkpoint_draft_limit:
            raise ValueError(
                f"dflash2_num_draft_tokens must not exceed the drafter checkpoint limit ({checkpoint_draft_limit})."
            )
        target_layer_ids = dflash_config["target_layer_ids"]
        self.require_specforge_aux_taps(target_layer_ids, "DFlash 2")

    def make_dflash2_model(self, input_path):
        if not self.dflash2_path:
            return
        from .dflash2 import DFlash2Builder  # noqa: PLC0415

        print("Building DFlash 2 draft model -> dflash2.onnx")
        if input_path and os.path.isdir(input_path):
            target_dir = input_path
        else:
            from huggingface_hub import snapshot_download  # noqa: PLC0415

            target_dir = snapshot_download(
                self.decoder.model_name_or_path,
                cache_dir=self.decoder.cache_dir,
                token=self.decoder.hf_token,
            )
        self.dflash2 = DFlash2Builder(
            self.dflash2_path,
            target_dir,
            self.dflash2_attrs["io_dtype"],
            self.decoder.attention_attrs["paged_block_size"],
            self.decoder.context_length,
            num_draft_tokens=self.dflash2_attrs["num_draft_tokens"],
            quant=self.block_drafter_quant(self.dflash2_attrs["precision"], self.dflash2_attrs["quant_config"]),
            lm_head_quant=self.block_drafter_lm_head_quant(),
            embed_quant=self.block_drafter_embed_quant(),
            ep=self.decoder.ep,
            compute_dtype=self.dflash2_attrs["compute_dtype"],
            target_model=(self.decoder.embedding_model if self.decoder.exclude_embeds else self.decoder).model,
            exclude_embeds=self.decoder.exclude_embeds,
        )
        self.dflash2.make_model()

    def save_dflash2_model(self, output_dir):
        if self.dflash2 is None:
            return
        self.dflash2_shared_initializers = self.save_block_drafter_model(
            self.dflash2,
            output_dir,
            "DFlash 2",
            getattr(self, "dflash2_shared_weight_policies", {"embedding": "auto", "lm_head": "auto"}),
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
            if embedding_initializers & head_initializers and set(shared_weight_policies.values()) == {
                "required",
                "off",
            }:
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

    def add_dflash2_to_genai_config(self, out_dir):
        config_path = os.path.join(out_dir, "genai_config.json")
        with open(config_path) as config_file:
            genai_config = json.load(config_file)

        decoder = genai_config["model"]["decoder"]
        decoder.setdefault("outputs", {}).setdefault("aux_hidden_states", "aux_hidden_states")

        section = self.dflash2.genai_config_section()
        section["aux_hidden_state_layers"] = list(self.decoder.aux_hidden_state_layers)
        if self.dflash2_shared_initializers:
            existing = decoder.get("shared_initializers", [])
            known = {json.dumps(entry, sort_keys=True) for entry in existing}
            for entry in self.dflash2_shared_initializers:
                if json.dumps(entry, sort_keys=True) not in known:
                    existing.append(entry)
            decoder["shared_initializers"] = existing
            section["shared_initializers"] = self.dflash2_shared_initializers
        genai_config["model"]["dflash2"] = section
        dynamic_batching = genai_config.get("engine", {}).get("dynamic_batching")
        if dynamic_batching is not None and section.get("sliding_window", 0) <= 0:
            dynamic_batching.setdefault("prefix_caching", False)

        with open(config_path, "w") as config_file:
            config_file.write(serialize_genai_config(genai_config))
        print("Added 'dflash2' section to genai_config.json")

    def make_dspark_init(self, io_dtype, extra_options):
        """DSpark block drafter, exported as an auxiliary ``dspark.onnx``.

        ``dspark_path`` points at the draft checkpoint. SpecForge taps the *output* of each
        ``target_layer_ids`` entry (``hidden_states[layer_id + 1]``), which is the residual stream
        entering layer ``layer_id + 1`` -- the tensor aux_hidden_state_layers names. Getting that
        off by one leaves acceptance at exactly 1.0.
        """
        self.dspark_path = extra_options.get("dspark_path")
        if not self.dspark_path:
            return
        if self.dflash2_path:
            raise ValueError("dspark_path and dflash2_path are mutually exclusive.")
        if not self.decoder.use_paged_attention:
            raise ValueError("dspark_path requires use_paged_attention=true.")
        if self.decoder.ep == "webgpu":
            raise ValueError(
                "dspark_path is not supported on WebGPU: the DSpark drafter requires "
                "BF16 activations and KV caches, but WebGPU PagedAttention supports only FP16."
            )

        num_draft_tokens = None
        if "dspark_num_draft_tokens" in extra_options:
            try:
                num_draft_tokens = int(extra_options["dspark_num_draft_tokens"])
            except (TypeError, ValueError) as error:
                raise ValueError("dspark_num_draft_tokens must be between 2 and the checkpoint block size.") from error

        try:
            top_k = int(extra_options.get("dspark_top_k", 16))
        except (TypeError, ValueError) as error:
            raise ValueError("dspark_top_k must be a positive integer.") from error
        if top_k < 1:
            raise ValueError("dspark_top_k must be a positive integer.")

        with open(os.path.join(self.dspark_path, "config.json"), encoding="utf-8") as handle:
            draft_config = json.load(handle)
        checkpoint_block_size = int(draft_config["block_size"])
        if num_draft_tokens is not None and not 2 <= num_draft_tokens <= checkpoint_block_size:
            raise ValueError(
                "dspark_num_draft_tokens must be between 2 and the drafter checkpoint block size "
                f"({checkpoint_block_size})."
            )
        vocab_size = int(draft_config["vocab_size"])
        if top_k > vocab_size:
            raise ValueError(f"dspark_top_k must not exceed the drafter vocabulary size ({vocab_size}).")

        self.dspark_attrs = {
            "io_dtype": io_dtype,
            "num_draft_tokens": num_draft_tokens,
            "top_k": top_k,
        }

        target_layer_ids = draft_config["dflash_config"]["target_layer_ids"]
        self.require_specforge_aux_taps(target_layer_ids, "DSpark")

    def make_dspark_model(self, input_path):
        if not self.dspark_path:
            return
        from .dspark import DSparkBuilder  # noqa: PLC0415

        print("Building DSpark draft model -> dspark.onnx")
        target_dir = input_path if input_path and os.path.isdir(input_path) else self.decoder.model_name_or_path
        self.dspark = DSparkBuilder(
            self.dspark_path,
            target_dir,
            self.dspark_attrs["io_dtype"],
            self.decoder.attention_attrs["paged_block_size"],
            self.decoder.context_length,
            num_draft_tokens=self.dspark_attrs["num_draft_tokens"],
            top_k=self.dspark_attrs["top_k"],
            ep=self.decoder.ep,
            embed_quant=self.block_drafter_embed_quant(),
            target_model=self.decoder.model,
            exclude_embeds=self.decoder.exclude_embeds,
            lm_head_quant=self.block_drafter_lm_head_quant(),
        )
        self.dspark.make_model()

    def save_dspark_model(self, output_dir):
        if self.dspark is None:
            return
        self.dspark_shared_initializers = self.save_block_drafter_model(self.dspark, output_dir, "DSpark")

    def add_dspark_to_genai_config(self, out_dir):
        config_path = os.path.join(out_dir, "genai_config.json")
        with open(config_path) as config_file:
            genai_config = json.load(config_file)

        decoder = genai_config["model"]["decoder"]
        decoder.setdefault("outputs", {}).setdefault("aux_hidden_states", "aux_hidden_states")

        section = self.dspark.genai_config_section()
        section["aux_hidden_state_layers"] = list(self.decoder.aux_hidden_state_layers)
        if self.dspark_shared_initializers:
            existing = decoder.get("shared_initializers", [])
            known = {json.dumps(entry, sort_keys=True) for entry in existing}
            for entry in self.dspark_shared_initializers:
                if json.dumps(entry, sort_keys=True) not in known:
                    existing.append(entry)
            decoder["shared_initializers"] = existing
            section["shared_initializers"] = self.dspark_shared_initializers
        genai_config["model"]["dspark"] = section
        genai_config["engine"]["dynamic_batching"].setdefault("prefix_caching", False)

        with open(config_path, "w") as config_file:
            config_file.write(serialize_genai_config(genai_config))
        print("Added 'dspark' section to genai_config.json")
