# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License

import copy
import glob
import os
from types import SimpleNamespace

from .base import QuantizedDecoderLayer, TensorModule


class Qwen4MTPLoader:
    def load_mtp(self):
        try:
            mtp = self.make_namespace("mtp")
            if not hasattr(mtp, "layers"):
                raise ValueError("The Qwen3.8 checkpoint has no MTP head.")
            layers = []
            for layer_id in range(self.text_config.get("mtp_num_hidden_layers", 0)):
                source = getattr(mtp.layers, str(layer_id))
                layer = QuantizedDecoderLayer(layer_id)
                layer.__dict__.update(vars(source))
                for expert_id in range(self.num_experts):
                    expert = getattr(layer.mlp.experts, str(expert_id))
                    for name in ("gate_proj", "up_proj", "down_proj"):
                        self.validate_fp8_blocks(getattr(expert, name))
                if self.quant_attrs.get("compact_fp8_to_int4", False):
                    layer.mlp.experts = self.pack_compact_experts(layer.mlp.experts, self.num_experts)
                else:
                    layer.mlp.experts.quant_type = "fp8_block"
                layers.append(layer)
            mtp.layers = layers
            mtp.embedding = self.embedding
            mtp.lm_head = self.lm_head
            return mtp
        finally:
            self.close()


class QwenMTPModel:
    @classmethod
    def from_pretrained(
        cls,
        quant_type,
        input_path,
        model_dir,
        layer_config,
        preserve_quantization=False,
        load_quantized_model=None,
        is_moe=True,
        cache_dir=None,
        token=None,
    ):
        if quant_type in {"modelopt", "compressed-tensors", "fp8"}:
            if load_quantized_model is None:
                raise ValueError("A quantized model loader is required for ModelOpt/compressed-tensors MTP weights.")
            model = load_quantized_model(input_path)
            return cls.from_modelopt(model, layer_config, preserve_quantization, is_moe)
        if not os.path.isdir(model_dir):
            try:
                from huggingface_hub import snapshot_download  # noqa: PLC0415
            except ImportError as exc:
                raise RuntimeError(
                    "huggingface_hub is required to resolve a Hugging Face repository ID for MTP weight loading."
                ) from exc
            model_dir = snapshot_download(model_dir, cache_dir=cache_dir, token=token)
        return cls.from_safetensors(model_dir, layer_config, is_moe)

    @classmethod
    def from_modelopt(cls, model, layer_config, preserve_quantization, is_moe=True):
        if model.mtp is None:
            raise ValueError("The ModelOpt checkpoint has no MTP head.")
        lm_head = model.lm_head
        if getattr(lm_head, "weight", None) is None:
            if not getattr(layer_config, "tie_word_embeddings", False):
                raise ValueError("The ModelOpt checkpoint has no LM-head weight and does not tie word embeddings.")
            lm_head = model.embedding
        if preserve_quantization:
            return SimpleNamespace(
                embedding=model.embedding,
                lm_head=lm_head,
                fc=model.mtp.fc,
                pre_fc_norm_embedding=model.mtp.pre_fc_norm_embedding,
                pre_fc_norm_hidden=model.mtp.pre_fc_norm_hidden,
                norm=model.mtp.norm,
                layers=model.mtp.layers,
            )

        mtp_state = model.dequantize_state(model.mtp.state)
        if lm_head is model.embedding:
            lm_head_weight = model.embedding.weight
        else:
            lm_head_weight = model.dequantize_tensor(
                lm_head.weight,
                lm_head.weight_scale,
                lm_head.weight_scale_2,
                "lm_head.weight",
            )
        return cls.from_state(mtp_state, model.embedding.weight, lm_head_weight, layer_config, is_moe)

    @classmethod
    def from_safetensors(cls, model_dir, layer_config, is_moe=True):
        import safetensors.torch as safetensors_torch  # noqa: PLC0415

        shards = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
        if not shards:
            raise FileNotFoundError(f"No .safetensors files found in '{model_dir}' for MTP weight loading.")

        mtp_state = {}
        embed_weight = None
        lm_head_weight = None
        embed_keys = {"model.embed_tokens.weight", "model.language_model.embed_tokens.weight"}
        for shard in shards:
            with safetensors_torch.safe_open(shard, framework="pt") as safetensors_file:
                for key in safetensors_file.keys():  # noqa: SIM118 - safe_open exposes keys(), not Mapping iteration
                    if key.startswith("mtp."):
                        mtp_state[key] = safetensors_file.get_tensor(key)
                    elif key in embed_keys:
                        embed_weight = safetensors_file.get_tensor(key)
                    elif key == "lm_head.weight":
                        lm_head_weight = safetensors_file.get_tensor(key)

        if not mtp_state:
            raise ValueError(f"No 'mtp.*' weights found in '{model_dir}'; this model has no MTP head.")
        if embed_weight is None:
            raise ValueError(
                "Could not find the token embedding weight "
                "('model.embed_tokens.weight' or 'model.language_model.embed_tokens.weight') "
                "for the MTP head embedding."
            )
        if lm_head_weight is None and getattr(layer_config, "tie_word_embeddings", False):
            lm_head_weight = embed_weight
        if lm_head_weight is None:
            raise ValueError("Could not find 'lm_head.weight' for the MTP head LM head.")
        return cls.from_state(mtp_state, embed_weight, lm_head_weight, layer_config, is_moe)

    @classmethod
    def from_state(cls, mtp_state, embed_weight, lm_head_weight, layer_config, is_moe=True):
        try:
            if is_moe:
                from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (  # noqa: PLC0415
                    Qwen3_5MoeDecoderLayer as DecoderLayer,
                )
            else:
                from transformers.models.qwen3_5.modeling_qwen3_5 import (  # noqa: PLC0415
                    Qwen3_5DecoderLayer as DecoderLayer,
                )
        except ImportError as exc:
            model_name = "qwen3_5_moe" if is_moe else "qwen3_5"
            raise ImportError(
                f"Building the Qwen3.6 MTP head requires the '{model_name}' modeling code in transformers."
            ) from exc

        mtp_layer = DecoderLayer(layer_config, layer_idx=0)
        layer_state = {
            key[len("mtp.layers.0.") :]: value for key, value in mtp_state.items() if key.startswith("mtp.layers.0.")
        }
        missing, unexpected = mtp_layer.load_state_dict(layer_state, strict=False)
        if missing or unexpected:
            details = []
            if missing:
                details.append(f"missing={missing}")
            if unexpected:
                details.append(f"unexpected={unexpected}")
            raise ValueError("Invalid MTP decoder-layer weights: " + ", ".join(details))
        mtp_layer.eval()

        return SimpleNamespace(
            embedding=TensorModule(embed_weight),
            lm_head=TensorModule(lm_head_weight),
            fc=TensorModule(mtp_state["mtp.fc.weight"]),
            pre_fc_norm_embedding=TensorModule(mtp_state["mtp.pre_fc_norm_embedding.weight"]),
            pre_fc_norm_hidden=TensorModule(mtp_state["mtp.pre_fc_norm_hidden.weight"]),
            norm=TensorModule(mtp_state["mtp.norm.weight"]),
            layers=[mtp_layer],
        )


class Qwen4ExpMTPModel(QwenMTPModel):
    @classmethod
    def from_modelopt(cls, model, layer_config, preserve_quantization, is_moe=True):
        if not preserve_quantization:
            raise ValueError(
                "Qwen3.8 MTP checkpoint_policy=requantize is not supported; use checkpoint_policy=preserve."
            )
        return model.load_mtp()

    @classmethod
    def from_state(cls, mtp_state, embed_weight, lm_head_weight, layer_config, is_moe=True):
        try:
            from transformers.models.qwen4_exp.modeling_qwen4_exp import (  # noqa: PLC0415
                Qwen4ExpTextDecoderLayer,
                Qwen4ExpTextGatedResidual,
            )
        except ImportError as exc:
            raise ImportError(
                "Building the Qwen4-Exp MTP head requires Qwen4-Exp modeling support in transformers."
            ) from exc

        mtp_config = copy.deepcopy(layer_config)
        mtp_config.num_hidden_layers = 1
        mtp_config.layer_types = ["indexed_attention"]
        mtp_config.ple_layer_ids = []

        mtp_layer = Qwen4ExpTextDecoderLayer(mtp_config, layer_idx=0)
        layer_state = {
            key[len("mtp.layers.0.") :]: value for key, value in mtp_state.items() if key.startswith("mtp.layers.0.")
        }
        missing, unexpected = mtp_layer.load_state_dict(layer_state, strict=False)
        if missing or unexpected:
            details = []
            if missing:
                details.append(f"missing={missing}")
            if unexpected:
                details.append(f"unexpected={unexpected}")
            raise ValueError("Invalid Qwen4-Exp MTP decoder-layer weights: " + ", ".join(details))
        mtp_layer.eval()

        hyper_connection_mixer = Qwen4ExpTextGatedResidual(mtp_config, use_combine=False)
        mixer_state = {
            key[len("mtp.hyper_connection_mixer.") :]: value
            for key, value in mtp_state.items()
            if key.startswith("mtp.hyper_connection_mixer.")
        }
        missing, unexpected = hyper_connection_mixer.load_state_dict(mixer_state, strict=False)
        if missing or unexpected:
            details = []
            if missing:
                details.append(f"missing={missing}")
            if unexpected:
                details.append(f"unexpected={unexpected}")
            raise ValueError("Invalid Qwen4-Exp MTP final mixer weights: " + ", ".join(details))
        hyper_connection_mixer.eval()

        required = (
            "mtp.fc_embedding.weight",
            "mtp.fc_hidden.weight",
            "mtp.pre_fc_norm_embedding.weight",
            "mtp.pre_fc_norm_hidden.weight",
        )
        missing = [name for name in required if name not in mtp_state]
        if missing:
            raise ValueError(f"Missing Qwen4-Exp MTP weights: {missing}.")

        return SimpleNamespace(
            embedding=TensorModule(embed_weight),
            lm_head=TensorModule(lm_head_weight),
            fc_embedding=TensorModule(mtp_state["mtp.fc_embedding.weight"]),
            fc_hidden=TensorModule(mtp_state["mtp.fc_hidden.weight"]),
            pre_fc_norm_embedding=TensorModule(mtp_state["mtp.pre_fc_norm_embedding.weight"]),
            pre_fc_norm_hidden=TensorModule(mtp_state["mtp.pre_fc_norm_hidden.weight"]),
            hyper_connection_mixer=hyper_connection_mixer,
            layers=[mtp_layer],
        )
