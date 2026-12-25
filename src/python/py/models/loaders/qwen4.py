import json
import math
import os
from types import SimpleNamespace

import torch

try:
    from quantization.cuda_quantizer import CudaQuantizer
except ImportError:
    from ..quantization.cuda_quantizer import CudaQuantizer

from .base import QuantizedExperts, TensorModule
from .engram import Qwen4EngramLoader
from .modelopt import ModeloptModel
from .mtp import Qwen4MTPLoader
from .vision import Qwen4VisionLoader


def unpack_block_fp8(projection):
    rows, cols = projection.weight.shape
    scales = projection.weight_scale_inv.float().repeat_interleave(128, 0)[:rows]
    scales = scales.repeat_interleave(128, 1)[:, :cols]
    return projection.weight.float() * scales


def pack_fp8_experts_int4(experts, num_experts, block_size, scale_dtype=torch.float16):
    f32_eps = torch.finfo(torch.float32).eps
    smallest_subnormal = float(
        torch.nextafter(torch.tensor(0.0, dtype=scale_dtype), torch.tensor(1.0, dtype=scale_dtype)).item()
    )
    min_scale = max(smallest_subnormal, torch.finfo(torch.float32).tiny)

    def pack(weight):
        if weight.shape[-1] % block_size:
            raise ValueError("Qwen4 expert input width must be divisible by the INT4 block size.")
        if not torch.isfinite(weight).all():
            raise ValueError("Qwen4 expert weights must be finite.")
        qweight, scale = CudaQuantizer.matmulnbits_blockwise_quantize(weight, 4, block_size, abs_scales=False)
        n, k = weight.shape
        num_blocks = k // block_size
        blocked = weight.reshape(n, num_blocks, block_size)
        # Preserve small nonzero blocks whose signed scale is representable in `scale_dtype`
        # even though `CudaQuantizer` clamps scales below `f32_eps` (~1.19e-7).
        small_mask = (scale == f32_eps) & (blocked.abs().amax(dim=2) > 0)
        if small_mask.any():
            small_blocks = blocked[small_mask]
            argmax = small_blocks.abs().argmax(dim=1, keepdim=True)
            signed_max = small_blocks.gather(1, argmax).squeeze(1)
            raw_scale = signed_max / -8.0
            eff_scale = torch.where(
                raw_scale.abs() < min_scale,
                torch.copysign(torch.full_like(raw_scale, min_scale), raw_scale),
                raw_scale,
            ).to(scale_dtype)
            scale = scale.clone()
            scale[small_mask] = eff_scale.float()
        cast_scale = scale.to(scale_dtype)
        underflow_mask = (cast_scale == 0) & (blocked.abs().amax(dim=2) > 0)
        if underflow_mask.any():
            underflow_blocks = blocked[underflow_mask]
            argmax = underflow_blocks.abs().argmax(dim=1, keepdim=True)
            signed_max = underflow_blocks.gather(1, argmax).squeeze(1)
            raw_scale = signed_max / -8.0
            cast_scale = cast_scale.clone()
            cast_scale[underflow_mask] = torch.copysign(
                torch.full_like(raw_scale, min_scale), raw_scale
            ).to(scale_dtype)
        if not torch.isfinite(cast_scale).all():
            max_scale = float(scale.abs().max().item())
            raise ValueError(
                f"Qwen4 expert INT4 block scale overflows {scale_dtype} (max |scale|={max_scale:g})."
            )
        # Re-round nibbles whenever clamping or casting to `scale_dtype` altered a block's scale.
        changed_mask = small_mask | underflow_mask | (cast_scale.float() != scale)
        if changed_mask.any():
            eff_f32 = cast_scale[changed_mask].float()
            quantized = (
                torch.round(blocked[changed_mask] / eff_f32.unsqueeze(1)).clamp(-8, 7).to(torch.int16) + 8
            ).to(torch.uint8)
            packed_changed = (quantized[:, 0::2] & 0xF) | ((quantized[:, 1::2] & 0xF) << 4)
            qweight = qweight.reshape(n, num_blocks, block_size // 2).clone()
            qweight[changed_mask] = packed_changed
            qweight = qweight.reshape(n, -1)
        return qweight, cast_scale

    gate_up_weights, gate_up_scales, down_weights, down_scales = [], [], [], []
    for index in range(num_experts):
        expert = getattr(experts, str(index))
        gate, up = (unpack_block_fp8(proj) for proj in (expert.gate_proj, expert.up_proj))
        gate_up = torch.stack((gate, up), dim=1).flatten(0, 1)
        weight, scale = pack(gate_up)
        gate_up_weights.append(weight)
        gate_up_scales.append(scale)
        weight, scale = pack(unpack_block_fp8(expert.down_proj))
        down_weights.append(weight)
        down_scales.append(scale)
    packed = QuantizedExperts()
    packed.quant_type = "int"
    packed.block_size = block_size
    packed.weights_prepacked = 0
    packed.gate_up_qweight = torch.stack(gate_up_weights)
    packed.gate_up_scales = torch.stack(gate_up_scales)
    packed.down_qweight = torch.stack(down_weights)
    packed.down_scales = torch.stack(down_scales)
    return packed


class Qwen4ModeloptModel(Qwen4EngramLoader, Qwen4MTPLoader, Qwen4VisionLoader, ModeloptModel):
    """Load native Qwen3.8 NVFP4 or official block-FP8 tensors without HF quantizers."""

    def __init__(self, quant_type, input_path, **kwargs):
        with open(os.path.join(input_path, "config.json")) as config_file:
            config = json.load(config_file)
        self.text_config = config.get("text_config", config)
        required = {"num_hidden_layers", "eos_token_id", "num_experts"}
        missing = required - self.text_config.keys()
        if missing:
            raise ValueError(f"Qwen3.8 text configuration is missing required fields: {sorted(missing)}.")
        self.vision_config = config.get("vision_config")
        if quant_type == "fp8":
            quantization = config["quantization_config"]
            if quantization.get("weight_block_size") != [128, 128]:
                raise ValueError("Native Qwen3.8 FP8 export requires weight_block_size=[128, 128].")
            if quantization.get("activation_scheme") != "dynamic":
                raise ValueError("Native Qwen3.8 FP8 export requires dynamic activation quantization.")
        super().__init__(
            quant_type, input_path, defer_layers=kwargs["quant_attrs"].get("compact_fp8_to_int4", False), **kwargs
        )
        try:
            language_model = SimpleNamespace(
                embed_tokens=self.embedding,
                layers=self.layers,
                hyper_connection_mixer=self.make_namespace("model.language_model.hyper_connection_mixer"),
            )
            self.model = SimpleNamespace(language_model=language_model)
        finally:
            self.close()

    def convert_fp8_linear(self, module, base):
        self.validate_fp8_blocks(module)
        module.can_reuse_as_embedding = False
        if self.quant_attrs.get("compact_fp8_to_int4", False):
            unpacked = unpack_block_fp8(module)
            if not torch.isfinite(unpacked).all():
                raise ValueError(f"Qwen4 FP8 linear weight '{base}' must be finite.")
            module.weight = unpacked
            module.weight_scale_inv = None
            module.quant_type = "none"
        else:
            # Dense FP8 MatMul expects one scale row per output channel.
            module.quant_type = "fp8"
            module.block_size = 128
            module.weight_scale = (
                module.weight_scale_inv.float().repeat_interleave(128, dim=0)[: module.weight.shape[0]].contiguous()
            )

    def pack_compact_experts(self, experts, num_experts):
        return pack_fp8_experts_int4(
            experts,
            num_experts,
            self.quant_attrs["compact_moe_block_size"],
            scale_dtype=self.quant_attrs.get("compact_moe_scale_dtype", torch.float16),
        )

    def validate_linear(self, module, base):
        if self.quant_type != "fp8":
            return super().validate_linear(module, base)
        if module.weight.dtype == torch.float8_e4m3fn:
            module.weight_scale_inv = self.get_tensor(f"{base}.weight_scale_inv")
            if ".experts." in base:
                self.validate_fp8_blocks(module)
                module.quant_type = "fp8_block"
                module.can_reuse_as_embedding = False
            else:
                self.convert_fp8_linear(module, base)
        elif module.weight_scale is not None or module.weight_scale_2 is not None:
            raise ValueError(f"Unexpected quantization metadata for native Qwen3.8 FP8 tensor '{base}'.")
        return None

    def make_linear_module(self, base, module=None):
        if self.quant_type == "fp8" and self.get_tensor(f"{base}.weight_global_scale") is not None:
            raise ValueError(f"Native Qwen3.8 FP8 tensor '{base}' must not require scale inversion.")
        return super().make_linear_module(base, module)

    def make_dense_linear_module(self, base):
        if self.quant_type == "fp8":
            return self.make_linear_module(base)
        return super().make_dense_linear_module(base)

    def make_gate_module(self, base, dense=False):
        module = super().make_gate_module(base, dense)
        module.exclude_from_quantization = False
        return module

    def dequantize_tensor(self, weight, weight_scale, weight_scale_2, name):
        if self.quant_type == "fp8":
            raise ValueError(f"Native Qwen3.8 FP8 export must not dequantize '{name}'.")
        return super().dequantize_tensor(weight, weight_scale, weight_scale_2, name)

    def prepare_qmoe_experts(self, experts):
        if self.quant_type != "fp8":
            return super().prepare_qmoe_experts(experts)
        prepared = SimpleNamespace(quant_type="fp8_block")
        for expert_id, expert in enumerate(experts):
            for name in ("gate_proj", "up_proj", "down_proj"):
                self.validate_fp8_blocks(getattr(expert, name))
            setattr(prepared, str(expert_id), expert)
        if self.quant_attrs.get("compact_fp8_to_int4", False):
            return self.pack_compact_experts(prepared, len(experts))
        return prepared

    def tensor_names(self):
        if self.weight_map is not None:
            return self.weight_map
        self.get_tensor("lm_head.weight")
        return self.handle_keys[self.single_file]

    def make_namespace(self, prefix):
        root = SimpleNamespace()
        for name in self.tensor_names():
            if not name.startswith(f"{prefix}."):
                continue
            parts = name[len(prefix) + 1 :].split(".")
            owner = root
            for part in parts[:-1]:
                if not hasattr(owner, part):
                    setattr(owner, part, SimpleNamespace())
                owner = getattr(owner, part)
            setattr(owner, parts[-1], self.get_tensor(name))

        def convert(module, path):
            for name, child in vars(module).copy().items():
                if isinstance(child, SimpleNamespace):
                    setattr(module, name, convert(child, f"{path}.{name}"))
            if not hasattr(module, "weight"):
                return module
            result = TensorModule(module.weight, getattr(module, "bias", None))
            result.__dict__.update(vars(module))
            if result.weight.ndim == 2:
                result.out_features = result.weight.shape[0]
                result.in_features = result.weight.shape[1]
            if (
                self.quant_type == "fp8"
                and result.weight.dtype == torch.float8_e4m3fn
                and getattr(result, "weight_scale_inv", None) is not None
            ):
                if ".experts." in path:
                    self.validate_fp8_blocks(result)
                    result.quant_type = "fp8_block"
                    result.can_reuse_as_embedding = False
                else:
                    self.convert_fp8_linear(result, path)
            return result

        return convert(root, prefix)

    def make_layer(self, layer_id, prefix=None):
        prefix = prefix or f"model.language_model.layers.{layer_id}"
        layer = super().make_layer(layer_id, prefix)
        layer.attn_hyper_connection = self.make_namespace(f"{prefix}.attn_hyper_connection")
        layer.mlp_hyper_connection = self.make_namespace(f"{prefix}.mlp_hyper_connection")
        if layer.self_attn is not None:
            layer.self_attn.indexer = self.make_namespace(f"{prefix}.self_attn.indexer")
        if layer_id + 1 in self.text_config.get("ple_layer_ids", []):
            layer.ple = self.make_ple(f"{prefix}.ple")
        return layer

    def load_ple(self, layer_id):
        if layer_id < len(self.layers):
            return self.layers[layer_id].ple
        try:
            return self.make_ple(f"model.language_model.layers.{layer_id}.ple")
        finally:
            self.close()

    def make_mtp(self):
        return None

    def validate_fp8_blocks(self, projection):
        weight = projection.weight
        if weight.dtype != torch.float8_e4m3fn:
            raise ValueError("Qwen3.8 experts require native FP8 E4M3 weights.")
        scale = getattr(projection, "weight_scale_inv", None)
        expected = tuple(math.ceil(size / 128) for size in weight.shape)
        if scale is None or tuple(scale.shape) != expected:
            raise ValueError(f"Qwen3.8 FP8 scale must have shape {expected}.")
        if not torch.isfinite(scale.float()).all() or (scale <= 0).any():
            raise ValueError("Qwen3.8 FP8 scales must be finite and positive.")

    def modules(self):
        yield self.embedding
        if self.quant_attrs.get("compact_fp8_to_int4", False):
            try:
                # The builder stages each packed expert bank before pulling the next layer.
                for layer_id in range(self.num_layers):
                    yield self.make_layer(layer_id)
            finally:
                self.close()
        else:
            yield from self.layers
        yield self.lm_head
