# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.  See License.txt in the project root for
# license information.
# --------------------------------------------------------------------------

import glob
import json
import os
from types import SimpleNamespace

import onnx_ir as ir
import torch
from safetensors import safe_open

from .base import QuantizedDecoderLayer, QuantizedExperts, QuantizedModel, TensorModule


class ModeloptModel(QuantizedModel):
    """Loader for ModelOpt and compressed-tensors NVFP4 + FP8 checkpoints.

    The base initializes the module surface the builder walks without running its
    eager integer-checkpoint loading path. This loader instead streams tensors on
    demand and prepacks routed NVFP4 experts for native QMoE export.
    """

    def __init__(self, quant_type, input_path, quant_attrs, q_size, kv_size, intermediate_size, num_layers):
        with open(os.path.join(input_path, "config.json")) as f:
            cfg = json.load(f)
        text_config = cfg.get("text_config", cfg)
        num_layers = num_layers or text_config.get("num_hidden_layers")
        self.num_experts = text_config.get("num_experts", text_config.get("num_local_experts"))
        super().__init__(
            quant_type,
            input_path,
            quant_attrs,
            q_size,
            kv_size,
            intermediate_size,
            num_layers,
            load_weights=False,
            lm_head=TensorModule(),
        )
        self.input_path = input_path
        self.handles = {}
        self.handle_keys = {}

        index_path = os.path.join(input_path, "model.safetensors.index.json")
        if os.path.exists(index_path):
            with open(index_path) as f:
                self.weight_map = json.load(f)["weight_map"]
            self.single_file = None
        else:
            self.weight_map = None
            candidates = sorted(f for f in os.listdir(input_path) if f.endswith(".safetensors"))
            if len(candidates) != 1:
                raise ValueError(
                    f"'{input_path}' has no 'model.safetensors.index.json', so it must contain exactly one "
                    f".safetensors file, but found {len(candidates)}: {candidates}."
                )
            self.single_file = candidates[0]

        try:
            self.layers.extend(self.make_layer(layer_id) for layer_id in range(num_layers))

            # Globals: embeddings + final norm are BF16; lm_head retains its native NVFP4 tensors.
            self.embedding.weight = self.get_tensor("model.language_model.embed_tokens.weight")
            self.final_norm.weight = self.get_tensor("model.language_model.norm.weight")
            if self.make_linear_module("lm_head", self.lm_head) is None and text_config.get(
                "tie_word_embeddings", False
            ):
                # Keep a distinct module so the builder visits both the embedding and LM head,
                # while reusing the checkpoint's single tied weight tensor.
                self.lm_head.weight = self.embedding.weight
            self.mtp = self.make_mtp()
        finally:
            # Every tensor is materialized above; do not hold file descriptors open for
            # the rest of the export. get_tensor re-opens lazily if it is called again.
            self.close()

    def close(self):
        """Release the cached safetensors file handles."""
        for handle in self.handles.values():
            handle.__exit__(None, None, None)
        self.handles.clear()
        self.handle_keys.clear()

    def __del__(self):
        if getattr(self, "handles", None):
            self.close()

    def get_tensor(self, name):
        if self.weight_map is not None:
            fname = self.weight_map.get(name)
            files = [fname] if fname is not None else []
        else:
            files = [self.single_file]
        for fname in files:
            handle = self.handles.get(fname)
            if handle is None:
                handle = safe_open(os.path.join(self.input_path, fname), framework="pt", device="cpu")
                self.handles[fname] = handle
                self.handle_keys[fname] = set(handle.keys())
            if name in self.handle_keys[fname]:
                return handle.get_tensor(name)
        return None

    def validate_positive_scalar(self, tensor, name):
        if tensor is None or tensor.numel() != 1:
            shape = None if tensor is None else tuple(tensor.shape)
            raise ValueError(f"ModelOpt tensor '{name}' must be a scalar, got shape {shape}.")
        value = tensor.float()
        if not torch.isfinite(value).item() or value.item() <= 0:
            raise ValueError(f"ModelOpt tensor '{name}' must be finite and positive, got {value.item()}.")

    def validate_positive_weight_scale(self, tensor, name, out_features):
        if tensor is None:
            raise ValueError(f"ModelOpt tensor '{name}' is missing.")
        if self.quant_type == "modelopt" and tensor.numel() != 1:
            raise ValueError(f"ModelOpt tensor '{name}' must be a scalar, got shape {tuple(tensor.shape)}.")
        if tensor.numel() not in {1, out_features}:
            raise ValueError(
                f"ModelOpt tensor '{name}' must be a scalar or hold {out_features} per-channel values, "
                f"got shape {tuple(tensor.shape)}."
            )
        value = tensor.float()
        if not torch.isfinite(value).all().item() or (value <= 0).any().item():
            raise ValueError(f"ModelOpt tensor '{name}' must be finite and positive.")

    def validate_linear(self, module, base):
        if module.weight_scale_2 is not None:
            if module.weight.dtype != torch.uint8 or module.weight.ndim != 2 or module.weight.shape[1] % 8 != 0:
                raise ValueError(
                    f"ModelOpt tensor '{base}.weight' must be packed uint8 [N, K/2] with K divisible by 16, "
                    f"got dtype={module.weight.dtype} shape={tuple(module.weight.shape)}."
                )
            expected_shape = (int(module.weight.shape[0]), int(module.weight.shape[1]) // 8)
            if module.weight_scale is None:
                raise ValueError(
                    f"NVFP4 tensor '{base}' has 'weight_scale_2' but no 'weight_scale' "
                    "(FP8-E4M3 block scales). The Model Optimizer checkpoint is incomplete."
                )
            if module.weight_scale.dtype not in {torch.uint8, torch.float8_e4m3fn}:
                raise ValueError(
                    f"ModelOpt tensor '{base}.weight_scale' must contain E4M3 bytes, got {module.weight_scale.dtype}."
                )
            if tuple(module.weight_scale.shape) != expected_shape:
                raise ValueError(
                    f"ModelOpt tensor '{base}.weight_scale' has shape {tuple(module.weight_scale.shape)}, "
                    f"expected {expected_shape}."
                )
            self.validate_positive_scalar(module.weight_scale_2, f"{base}.weight_scale_2")
            module.quant_type = "nvfp4"
            module.can_reuse_as_embedding = False
            module.weight_scale = module.weight_scale.view(torch.uint8).contiguous()
        elif module.weight.dtype == torch.float8_e4m3fn:
            self.validate_positive_weight_scale(
                module.weight_scale, f"{base}.weight_scale", int(module.weight.shape[0])
            )
            if module.input_scale is not None:
                self.validate_positive_scalar(module.input_scale, f"{base}.input_scale")
            module.quant_type = "fp8"
            module.can_reuse_as_embedding = False

    def make_linear_module(self, base, module=None):
        weight = self.get_tensor(f"{base}.weight")
        if weight is None:
            weight = self.get_tensor(f"{base}.weight_packed")
        if weight is None:
            return None
        module = module if module is not None else TensorModule()
        module.weight = weight
        module.weight_scale = self.get_tensor(f"{base}.weight_scale")
        module.weight_scale_2 = self.get_tensor(f"{base}.weight_scale_2")
        if module.weight_scale_2 is None:
            weight_global_scale = self.get_tensor(f"{base}.weight_global_scale")
            if weight_global_scale is not None:
                module.weight_scale_2 = torch.reciprocal(weight_global_scale)
        if ".self_attn." in base:
            module.input_scale = self.get_tensor(f"{base}.input_scale")
        self.validate_linear(module, base)
        bias = self.get_tensor(f"{base}.bias")
        if bias is not None:
            module.bias = bias
        return module

    def make_dense_linear_module(self, base):
        module = self.make_linear_module(base)
        if module.quant_type == "none":
            return module
        weight = self.dequantize_tensor(module.weight, module.weight_scale, module.weight_scale_2, f"{base}.weight")
        return TensorModule(weight=weight, bias=module.bias)

    def make_tensor_module(self, name):
        module = TensorModule()
        module.weight = self.get_tensor(name)
        return module

    def make_gate_module(self, base, dense=False):
        module = self.make_dense_linear_module(base) if dense else self.make_tensor_module(f"{base}.weight")
        module.exclude_from_quantization = True
        return module

    def prepare_qmoe_experts(self, experts):
        weights_prepacked = int(self.quant_attrs.get("qmoe_weights_prepacked", 0) == 1)

        def pack_weight(weight):
            if weights_prepacked == 1:
                return weight.reshape(weight.shape[1] * 2, weight.shape[0] // 2)
            codes = torch.stack((weight & 15, weight >> 4), dim=-1).reshape(weight.shape[0], -1).transpose(0, 1)
            return (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()

        def scale_bytes(projection):
            return projection.weight_scale.view(torch.uint8).contiguous()

        gate_up_weights, gate_up_scales, gate_up_globals = [], [], []
        down_weights, down_scales, down_globals = [], [], []
        for expert_id, expert in enumerate(experts):
            gate_weight = expert.gate_proj.weight
            up_weight = expert.up_proj.weight
            if gate_weight.shape != up_weight.shape:
                raise ValueError(
                    f"ModelOpt expert {expert_id} gate/up weights must have matching shapes, "
                    f"got {tuple(gate_weight.shape)} and {tuple(up_weight.shape)}."
                )

            intermediate_size = gate_weight.shape[0]
            fused_weight = torch.stack((gate_weight, up_weight), dim=1).reshape(2 * intermediate_size, -1)
            gate_up_weights.append(pack_weight(fused_weight))
            gate_up_scales.append(
                torch.stack((scale_bytes(expert.gate_proj), scale_bytes(expert.up_proj)), dim=1).reshape(
                    2 * intermediate_size, -1
                )
            )

            gate_global = expert.gate_proj.weight_scale_2.float().reshape(())
            up_global = expert.up_proj.weight_scale_2.float().reshape(())
            if gate_global.item() != up_global.item():
                raise ValueError(
                    f"ModelOpt expert {expert_id} gate/up global scales must match for fused QMoE, "
                    f"got {gate_global.item()} and {up_global.item()}."
                )
            gate_up_globals.append(gate_global)

            down_weight = expert.down_proj.weight
            if down_weight.shape[0] % 2 != 0:
                raise ValueError(f"NVFP4 QMoE packing requires an even N={down_weight.shape[0]} for nibble packing.")
            down_weights.append(pack_weight(down_weight))
            down_scales.append(scale_bytes(expert.down_proj))
            down_globals.append(expert.down_proj.weight_scale_2.float().reshape(()))

        prepared = QuantizedExperts()
        prepared.quant_type = "nvfp4"
        prepared.weights_prepacked = weights_prepacked
        prepared.block_size = 16
        prepared.scale_dtype = ir.DataType.FLOAT8E4M3FN
        prepared.scales_raw = True
        prepared.gate_up_qweight = torch.stack(gate_up_weights)
        prepared.gate_up_scales = torch.stack(gate_up_scales)
        prepared.gate_up_global_scales = torch.stack(gate_up_globals)
        prepared.down_qweight = torch.stack(down_weights)
        prepared.down_scales = torch.stack(down_scales)
        prepared.down_global_scales = torch.stack(down_globals)
        return prepared

    def make_layer(self, layer_id, prefix=None):
        prefix = prefix or f"model.language_model.layers.{layer_id}"
        layer = QuantizedDecoderLayer(layer_id)
        layer.input_layernorm.weight = self.get_tensor(f"{prefix}.input_layernorm.weight")
        layer.post_attention_layernorm.weight = self.get_tensor(f"{prefix}.post_attention_layernorm.weight")
        layer.self_attn = None
        layer.linear_attn = None

        if self.get_tensor(f"{prefix}.linear_attn.in_proj_qkv.weight") is not None:
            la = SimpleNamespace()
            la.in_proj_qkv = self.make_linear_module(f"{prefix}.linear_attn.in_proj_qkv")
            la.in_proj_z = self.make_linear_module(f"{prefix}.linear_attn.in_proj_z")
            la.in_proj_a = self.make_gate_module(f"{prefix}.linear_attn.in_proj_a", dense=True)
            la.in_proj_b = self.make_gate_module(f"{prefix}.linear_attn.in_proj_b", dense=True)
            la.out_proj = self.make_linear_module(f"{prefix}.linear_attn.out_proj")
            la.conv1d = self.make_tensor_module(f"{prefix}.linear_attn.conv1d.weight")
            la.A_log = self.get_tensor(f"{prefix}.linear_attn.A_log")
            la.dt_bias = self.get_tensor(f"{prefix}.linear_attn.dt_bias")
            la.norm = self.make_tensor_module(f"{prefix}.linear_attn.norm.weight")
            layer.linear_attn = la
        elif self.get_tensor(f"{prefix}.self_attn.q_proj.weight") is not None:
            sa = SimpleNamespace()
            sa.q_proj = self.make_linear_module(f"{prefix}.self_attn.q_proj")
            sa.k_proj = self.make_linear_module(f"{prefix}.self_attn.k_proj")
            sa.v_proj = self.make_linear_module(f"{prefix}.self_attn.v_proj")
            sa.o_proj = self.make_linear_module(f"{prefix}.self_attn.o_proj")
            sa.q_norm = self.make_tensor_module(f"{prefix}.self_attn.q_norm.weight")
            sa.k_norm = self.make_tensor_module(f"{prefix}.self_attn.k_norm.weight")
            layer.self_attn = sa
        else:
            raise ValueError(
                f"Layer {layer_id} has neither '{prefix}.linear_attn.in_proj_qkv.weight' nor "
                f"'{prefix}.self_attn.q_proj.weight', so its attention variant cannot be determined. "
                "The Model Optimizer checkpoint is incomplete or uses unsupported weight names."
            )

        mlp = SimpleNamespace()
        if self.get_tensor(f"{prefix}.mlp.gate.weight") is not None:
            mlp.gate = self.make_gate_module(f"{prefix}.mlp.gate")
            shared = SimpleNamespace()
            shared.gate_proj = self.make_linear_module(f"{prefix}.mlp.shared_expert.gate_proj")
            shared.up_proj = self.make_linear_module(f"{prefix}.mlp.shared_expert.up_proj")
            shared.down_proj = self.make_linear_module(f"{prefix}.mlp.shared_expert.down_proj")
            mlp.shared_expert = shared
            mlp.shared_expert_gate = self.make_gate_module(f"{prefix}.mlp.shared_expert_gate")
            mlp.experts = []
            for expert_id in range(self.num_experts):
                expert_prefix = f"{prefix}.mlp.experts.{expert_id}"
                expert = SimpleNamespace()
                expert.gate_proj = self.make_linear_module(f"{expert_prefix}.gate_proj")
                expert.up_proj = self.make_linear_module(f"{expert_prefix}.up_proj")
                expert.down_proj = self.make_linear_module(f"{expert_prefix}.down_proj")
                mlp.experts.append(expert)
            mlp.experts = self.prepare_qmoe_experts(mlp.experts)
        else:
            mlp.gate_proj = self.make_linear_module(f"{prefix}.mlp.gate_proj")
            mlp.up_proj = self.make_linear_module(f"{prefix}.mlp.up_proj")
            mlp.down_proj = self.make_linear_module(f"{prefix}.mlp.down_proj")
        layer.mlp = mlp
        return layer

    def make_mtp(self):
        fc = self.make_linear_module("mtp.fc")
        if fc is None:
            return None
        tensor_names = self.weight_map if self.weight_map is not None else self.handle_keys[self.single_file]
        state = {name: self.get_tensor(name) for name in tensor_names if name.startswith("mtp.")}
        return SimpleNamespace(
            fc=fc,
            pre_fc_norm_embedding=self.make_tensor_module("mtp.pre_fc_norm_embedding.weight"),
            pre_fc_norm_hidden=self.make_tensor_module("mtp.pre_fc_norm_hidden.weight"),
            norm=self.make_tensor_module("mtp.norm.weight"),
            layers=[self.make_layer(0, "mtp.layers.0")],
            state=state,
        )

    def dequantize_tensor(self, weight, weight_scale, weight_scale_2, name):
        if weight_scale_2 is not None:
            if weight_scale is None:
                raise ValueError(f"ModelOpt NVFP4 tensor '{name}' is missing its weight_scale.")
            if weight_scale_2.numel() != 1:
                raise ValueError(f"ModelOpt NVFP4 tensor '{name}' weight_scale_2 must be a scalar.")
            if weight_scale.dtype == torch.uint8:
                weight_scale = weight_scale.view(torch.float8_e4m3fn)
            elif weight_scale.dtype != torch.float8_e4m3fn:
                raise ValueError(
                    f"ModelOpt NVFP4 tensor '{name}' weight_scale must be float8_e4m3fn or uint8, "
                    f"got {weight_scale.dtype}."
                )
            # Decode both E2M1 values with one index per packed byte, low nibble first.
            levels = torch.tensor(
                [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
                device=weight.device,
                dtype=torch.float32,
            )
            pairs = torch.stack((levels.repeat(16), levels.repeat_interleave(16)), dim=1)
            values = pairs.index_select(0, weight.to(torch.uint8).flatten().int()).reshape(weight.shape[0], -1)
            block_scales = weight_scale.float()
            if (
                block_scales.ndim != 2
                or block_scales.shape[0] != values.shape[0]
                or block_scales.shape[1] == 0
                or values.shape[1] % block_scales.shape[1] != 0
            ):
                raise ValueError(
                    f"ModelOpt NVFP4 tensor '{name}' has incompatible weight/scale shapes "
                    f"{tuple(weight.shape)} and {tuple(weight_scale.shape)}."
                )
            values.view(*block_scales.shape, -1).mul_(block_scales.unsqueeze(-1))
            return values.mul_(float(weight_scale_2.float().item())).to(torch.bfloat16)
        if weight.dtype == torch.float8_e4m3fn:
            self.validate_positive_weight_scale(
                weight_scale, f"{name.removesuffix('.weight')}.weight_scale", weight.shape[0]
            )
            scale = weight_scale.float()
            if scale.numel() != 1:
                scale = scale.reshape(-1, 1)
            return (weight.float() * scale).to(torch.bfloat16)
        if weight.dtype == torch.uint8 and weight.ndim == 3 and weight.shape[-1] == 34:
            return self.dequantize_q8_0(weight, name)
        return weight

    def unpack_q8_0(self, blocks, name="weight"):
        """Unpack ggml Q8_0 ``uint8 [N, K/32, 34]`` blocks into MatMulNBits ``(qweight, scales)``."""
        if blocks.dtype != torch.uint8 or blocks.ndim != 3 or blocks.shape[-1] != 34:
            raise ValueError(
                f"Q8_0 tensor '{name}' must be uint8 [N, K/32, 34], "
                f"got dtype={blocks.dtype} shape={tuple(blocks.shape)}."
            )
        scales = blocks[..., :2].contiguous().view(torch.float16).squeeze(-1)
        qweight = (blocks[..., 2:].contiguous().view(torch.int8).to(torch.int16) + 128).to(torch.uint8)
        return qweight, scales

    def dequantize_q8_0(self, blocks, name="weight"):
        """Dequantize ggml Q8_0 ``uint8 [N, K/32, 34]`` blocks to a dense ``[N, K]`` bfloat16 tensor."""
        qweight, scales = self.unpack_q8_0(blocks, name)
        weight = (qweight.to(torch.float32) - 128.0) * scales.to(torch.float32).unsqueeze(-1)
        return weight.reshape(blocks.shape[0], -1).to(torch.bfloat16)

    @classmethod
    def load_lilicorr_weights(cls, draft_dir, target_dir, dequantize_lm_head=False):
        """Load and decode a ModelOpt LiLiCorr drafter checkpoint plus the target's embedding and LM head."""
        loader = cls.__new__(cls)
        loader.quant_type = "modelopt"

        draft_state = {}
        for shard in sorted(glob.glob(os.path.join(draft_dir, "*.safetensors"))):
            with safe_open(shard, framework="pt", device="cpu") as handle:
                for key in handle.keys():  # noqa: SIM118
                    draft_state[key] = handle.get_tensor(key)
        weights = loader.dequantize_state(draft_state)
        if "fc.weight" not in weights or "lilicorr.token_proj.weight" not in weights:
            raise ValueError(f"'{draft_dir}' does not look like a LiLiCorr draft checkpoint.")

        embed_candidates = (
            "language_model.backbone.embeddings.weight",
            "model.embed_tokens.weight",
            "model.language_model.embed_tokens.weight",
        )
        head_candidates = ("language_model.lm_head.weight", "lm_head.weight")
        index_path = os.path.join(target_dir, "model.safetensors.index.json")
        if os.path.exists(index_path):
            with open(index_path) as f:
                weight_map = json.load(f)["weight_map"]
            embed_key = next((key for key in embed_candidates if key in weight_map), None)
            head_key = next((key for key in head_candidates if key in weight_map), None)
            if embed_key is None or head_key is None:
                raise ValueError(f"Could not find embedding and LM head weights in '{target_dir}'.")
            for key, name in ((embed_key, "embed_tokens.weight"), (head_key, "lm_head.weight")):
                shard_path = os.path.join(target_dir, weight_map[key])
                with safe_open(shard_path, framework="pt", device="cpu") as handle:
                    weights[name] = handle.get_tensor(key)
        else:
            for shard in sorted(glob.glob(os.path.join(target_dir, "*.safetensors"))):
                with safe_open(shard, framework="pt", device="cpu") as handle:
                    keys = set(handle.keys())
                    for key in embed_candidates:
                        if key in keys and "embed_tokens.weight" not in weights:
                            weights["embed_tokens.weight"] = handle.get_tensor(key)
                    for key in head_candidates:
                        if key in keys and "lm_head.weight" not in weights:
                            weights["lm_head.weight"] = handle.get_tensor(key)
            if "embed_tokens.weight" not in weights or "lm_head.weight" not in weights:
                raise ValueError(f"Could not find embedding and LM head weights in '{target_dir}'.")

        lm_head = weights["lm_head.weight"]
        if lm_head.dtype == torch.uint8 and lm_head.ndim == 3:
            if dequantize_lm_head:
                weights["lm_head.weight"] = loader.dequantize_q8_0(lm_head, "lm_head.weight")
            else:
                qweight, scales = loader.unpack_q8_0(lm_head, "lm_head.weight")
                weights["lm_head.qweight"] = qweight
                weights["lm_head.scales"] = scales
                del weights["lm_head.weight"]
        return weights

    def dequantize_state(self, state):
        result = {}
        metadata_suffixes = (".weight_scale", ".weight_scale_2", ".weight_global_scale", ".input_scale")
        for name, tensor in state.items():
            if name.endswith(metadata_suffixes):
                continue
            if name.endswith(".weight_packed"):
                prefix = name.removesuffix(".weight_packed")
                output_name = f"{prefix}.weight"
            elif name.endswith(".weight"):
                prefix = name.removesuffix(".weight")
                output_name = name
            else:
                result[name] = tensor
                continue
            weight_scale_2 = state.get(f"{prefix}.weight_scale_2")
            if weight_scale_2 is None:
                weight_global_scale = state.get(f"{prefix}.weight_global_scale")
                if weight_global_scale is not None:
                    weight_scale_2 = torch.reciprocal(weight_global_scale)
            result[output_name] = self.dequantize_tensor(
                tensor,
                state.get(f"{prefix}.weight_scale"),
                weight_scale_2,
                output_name,
            )
        return result
