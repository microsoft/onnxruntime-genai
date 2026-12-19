# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License

"""Unified model-builder quantization config.

This module implements the *option surface* proposed in the model-builder
quantization design: a single, structured ``QuantConfig`` (loadable from JSON /
``dict``) plus a back-compat adapter that desugars today's flat ``extra_options``
into the same structure. It is intentionally **pure data + validation**: it does
not touch the ONNX graph or import any quantizer. The builder can consume a
resolved ``QuantConfig`` later without changing this file.

Scope note: this covers the targets the model builder implements today — dense
``weights`` (MatMul), ``moe`` (QMoE) experts, and layout-only ``runtime`` knobs —
together with per-node/per-layer ``overrides`` (used for mixed precision). The
KV cache is out of scope. Auxiliary models such as MTP consume an independent
``QuantConfig`` instance rather than adding an auxiliary-model target here.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Optional

import onnx_ir as ir

# ---------------------------------------------------------------------------
# 1. Unified quant-dtype vocabulary
# ---------------------------------------------------------------------------
#
# A dtype string names a storage/quantization scheme. It resolves to a descriptor
# with a ``kind``, bit-width, and (for integers) a default signedness. Adding a
# dtype is a single row here — no new option name is introduced.


@dataclass(frozen=True)
class DtypeDescriptor:
    name: str
    kind: str  # "float" | "int" | "mx"
    bits: int
    signed: Optional[bool] = None  # int only: True == symmetric int*, False == uint*
    block_size: Optional[int] = None  # fixed block size for mx dtypes (else None)

    @property
    def is_quantized(self) -> bool:
        """A float pass-through dtype (fp32/fp16/bf16) does not quantize weights."""
        return self.kind != "float"


# Only the dtypes the builder supports today. Float dtypes are I/O pass-through
# (no weight quantization). The microscaling FP4 dtypes are MoE-only and fix their
# block size: ``mxfp4`` -> 32 (ue8m0 block scales), ``nvfp4`` -> 16 (FP8-E4M3 block
# scales + per-expert FP32 global scale).
_DTYPES: dict[str, DtypeDescriptor] = {
    "fp32": DtypeDescriptor("fp32", "float", 32),
    "fp16": DtypeDescriptor("fp16", "float", 16),
    "bf16": DtypeDescriptor("bf16", "float", 16),
    "int8": DtypeDescriptor("int8", "int", 8, signed=True),
    "uint8": DtypeDescriptor("uint8", "int", 8, signed=False),
    "int2": DtypeDescriptor("int2", "int", 2, signed=True),
    "int4": DtypeDescriptor("int4", "int", 4, signed=True),
    "uint4": DtypeDescriptor("uint4", "int", 4, signed=False),
    "uint2": DtypeDescriptor("uint2", "int", 2, signed=False),
    "mxfp4": DtypeDescriptor("mxfp4", "mx", 4, block_size=32),
    "nvfp4": DtypeDescriptor("nvfp4", "mx", 4, block_size=16),
    "none": DtypeDescriptor("none", "float", 0),  # explicit "do not quantize this target"
}

IO_DTYPES = ("fp16", "bf16", "fp32")

# Accepted values for the `kv_cache_quant_scheme` extra option: a bit width plus a scale
# granularity. The KV cache is not part of `QuantConfig` yet (see the scope note above), so
# this stays a standalone vocabulary that both `check_extra_options()` and the builder read.
KV_CACHE_QUANT_SCHEMES = frozenset(
    {"none", "int4_per_token", "int8_per_token"}
    | {
        f"{bit_width}_{granularity}"
        for bit_width in ("int8", "int4", "fp8")
        for granularity in ("per_tensor", "per_channel")
    }
)

# Divisor used to turn a calibrated threshold into a stored scale: scale = threshold / qmax.
# Signed integers use the full 2^(bits-1) range; fp8 e4m3 uses its largest finite magnitude.
# A calibration file that declares its own `qmax` can therefore be retargeted to another bit
# width by the ratio of the two values.
KV_CACHE_CALIBRATION_QMAX = {"int8": 128.0, "int4": 8.0, "fp8": 448.0}


def kv_cache_calibration_factor(file_qmax, quant_scheme: str) -> float:
    """Retarget threshold/qmax scales to the requested cache representation."""
    if file_qmax is None:
        return 1.0
    if not isinstance(file_qmax, (int, float)) or isinstance(file_qmax, bool):
        raise ValueError("kv_cache_scale_file qmax must be a number.")
    if not math.isfinite(file_qmax) or file_qmax <= 0:
        raise ValueError("kv_cache_scale_file qmax must be finite and positive.")
    return float(file_qmax) / KV_CACHE_CALIBRATION_QMAX[quant_scheme.split("_", 1)[0]]


def resolve_dtype(name: str) -> DtypeDescriptor:
    """Resolve a dtype string to its descriptor. Raises ``ValueError`` if unknown."""
    if not isinstance(name, str):
        raise ValueError(f"quant dtype must be a string, got {type(name).__name__}")
    key = name.strip().lower()
    if key not in _DTYPES:
        raise ValueError(f"unknown quant dtype '{name}'. Supported: {sorted(_DTYPES)}")
    return _DTYPES[key]


# ---------------------------------------------------------------------------
# 2. Per-node / per-layer overrides
# ---------------------------------------------------------------------------
#
# Each weight-bearing target accepts an ordered ``overrides`` list. Each entry has
# a ``match`` and the fields to apply (``type`` or ``exclude``). First match wins.

# Named node groups preserved from the current ``matmul_mixed_precision`` surface.
MATCH_PRESETS = ("last_matmul", "mixed_layers", "linear_attn")
# Supported match keys (a subset of the full design; enough for today's presets +
# explicit exclusions). Multiple keys in one match are ANDed.
MATCH_KEYS = ("name", "name_regex", "layers", "role", "op_type", "preset")


@dataclass
class Override:
    match: dict[str, Any]
    type: Optional[str] = None
    exclude: bool = False

    def __post_init__(self):
        if not isinstance(self.match, dict) or not self.match:
            raise ValueError("override 'match' must be a non-empty object")
        for key in self.match:
            if key not in MATCH_KEYS:
                raise ValueError(f"override match key must be one of {list(MATCH_KEYS)}, got '{key}'")
        preset = self.match.get("preset")
        if preset is not None and preset not in MATCH_PRESETS:
            raise ValueError(f"override match preset must be one of {list(MATCH_PRESETS)}, got '{preset}'")
        if not self.exclude and self.type is None:
            raise ValueError("override must set either 'type' or 'exclude: true'")
        if self.exclude and self.type is not None:
            raise ValueError("override cannot set both 'type' and 'exclude'")
        if self.exclude and set(self.match) != {"name"}:
            raise ValueError("exclusion overrides currently require an exact node name")
        if self.type is not None:
            resolve_dtype(self.type)  # validate

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Override":
        unknown = set(data) - {"match", "type", "exclude"}
        if unknown:
            raise ValueError(f"unknown override field(s): {sorted(unknown)}")
        return cls(
            match=data["match"],
            type=data.get("type"),
            exclude=require_bool(data.get("exclude", False), "override.exclude"),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"match": dict(self.match)}
        if self.exclude:
            out["exclude"] = True
        if self.type is not None:
            out["type"] = self.type
        return out


# ---------------------------------------------------------------------------
# 3. Targets
# ---------------------------------------------------------------------------


def _normalize_block_size(value: Any) -> int:
    """Normalize a block size. ``0`` / ``"per_channel"`` both mean per-channel."""
    if isinstance(value, str):
        if value.strip().lower() == "per_channel":
            return 0
        value = int(value)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"block_size must be an int or 'per_channel', got {value!r}")
    if value < 0:
        raise ValueError(f"block_size must be >= 0 (0 == per_channel), got {value}")
    return value


def normalize_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if value in ("true", "True", "1", 1):
        return True
    if value in ("false", "False", "0", 0):
        return False
    raise ValueError(f"{field_name} must be a boolean, got {value!r}")


def require_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ValueError(f"{field_name} must be a boolean, got {value!r}")


@dataclass
class WeightsConfig:
    """Dense (non-MoE) weight quantization."""

    type: str = "none"
    block_size: int = 32
    symmetric: Optional[bool] = None
    method: str = "default"  # default | rtn | k_quant
    accuracy_level: int = 0
    op_types: tuple[str, ...] = ("MatMul",)
    overrides: list[Override] = field(default_factory=list)

    METHODS = ("default", "rtn", "k_quant")

    def __post_init__(self):
        descriptor = resolve_dtype(self.type)
        if self.symmetric is None:
            self.symmetric = descriptor.signed is not False
        else:
            self.symmetric = require_bool(self.symmetric, "weights.symmetric")
            if descriptor.signed is False and self.symmetric:
                raise ValueError(f"weights.type={self.type} requires weights.symmetric=false")
        if self.method not in self.METHODS:
            raise ValueError(f"weights.method must be one of {list(self.METHODS)}, got '{self.method}'")
        if type(self.accuracy_level) is not int or self.accuracy_level not in range(5):
            raise ValueError(f"weights.accuracy_level must be an integer from 0 to 4, got {self.accuracy_level!r}")
        self.block_size = _normalize_block_size(self.block_size)
        if descriptor.kind == "mx" and self.block_size not in (0, descriptor.block_size):
            raise ValueError(
                f"weights.type={self.type} fixes block_size={descriptor.block_size}; got {self.block_size}"
            )
        self.op_types = tuple(self.op_types)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WeightsConfig":
        unknown = set(data) - {"type", "block_size", "symmetric", "method", "accuracy_level", "op_types", "overrides"}
        if unknown:
            raise ValueError(f"unknown weights field(s): {sorted(unknown)}")
        op_types = data.get("op_types", ["MatMul"])
        if not isinstance(op_types, list) or not op_types or any(
            op_type not in ("MatMul", "Gather") for op_type in op_types
        ):
            raise ValueError("weights.op_types must be a non-empty array of supported operator names: MatMul, Gather")
        overrides = [Override.from_dict(o) for o in data.get("overrides", [])]
        symmetric = None if "symmetric" not in data else require_bool(data["symmetric"], "weights.symmetric")
        return cls(
            type=data.get("type", "none"),
            block_size=data.get("block_size", 32),
            symmetric=symmetric,
            method=data.get("method", "default"),
            accuracy_level=data.get("accuracy_level", 0),
            op_types=tuple(op_types),
            overrides=overrides,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "block_size": self.block_size,
            "symmetric": self.symmetric,
            "method": self.method,
            "accuracy_level": self.accuracy_level,
            "op_types": list(self.op_types),
            "overrides": [o.to_dict() for o in self.overrides],
        }


@dataclass
class MoEConfig:
    """MoE expert (QMoE) weight quantization."""

    type: str = "int4"
    fc1_type: Optional[str] = None
    fc2_type: Optional[str] = None
    block_size: int = 32
    weights_prepacked: int = -1  # CUDA QMoE layout: -1 auto | 0 raw | 1 prepacked

    def __post_init__(self):
        descriptor = resolve_dtype(self.type)
        for field_name in ("fc1_type", "fc2_type"):
            projection_type = getattr(self, field_name)
            if projection_type is None:
                continue
            projection_descriptor = resolve_dtype(projection_type)
            if descriptor.kind != "int" or projection_descriptor.kind != "int":
                raise ValueError(f"moe.{field_name} is only supported for integer QMoE types")
            if projection_descriptor.signed is not True or projection_descriptor.bits not in (2, 4, 8):
                raise ValueError(f"moe.{field_name} must be int2, int4, or int8, got {projection_type}")
        self.block_size = _normalize_block_size(self.block_size)
        if descriptor.kind == "mx":
            # Microscaling FP4 mandates a fixed block size (mxfp4 -> 32, nvfp4 -> 16).
            self.block_size = descriptor.block_size
        if type(self.weights_prepacked) is not int or self.weights_prepacked not in (-1, 0, 1):
            raise ValueError(f"moe.weights_prepacked must be -1, 0, or 1, got {self.weights_prepacked}")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MoEConfig":
        unknown = set(data) - {"type", "fc1_type", "fc2_type", "block_size", "weights_prepacked"}
        if unknown:
            raise ValueError(f"unknown moe field(s): {sorted(unknown)}")
        return cls(
            type=data.get("type", "int4"),
            fc1_type=data.get("fc1_type"),
            fc2_type=data.get("fc2_type"),
            block_size=data.get("block_size", 32),
            weights_prepacked=data.get("weights_prepacked", -1),
        )

    def to_dict(self) -> dict[str, Any]:
        result = {
            "type": self.type,
            "block_size": self.block_size,
            "weights_prepacked": self.weights_prepacked,
        }
        if self.fc1_type is not None:
            result["fc1_type"] = self.fc1_type
        if self.fc2_type is not None:
            result["fc2_type"] = self.fc2_type
        return result


@dataclass
class RuntimeConfig:
    """Layout / emission knobs (not numeric)."""

    use_qdq: bool = False
    matmulnbits_weights_prepacked: int = 0  # CUDA fpA_intB layout: 0 off | 1 SM80 | 2 SM90

    def __post_init__(self):
        if type(self.matmulnbits_weights_prepacked) is not int or self.matmulnbits_weights_prepacked not in (0, 1, 2):
            raise ValueError(
                f"runtime.matmulnbits_weights_prepacked must be 0, 1, or 2, got {self.matmulnbits_weights_prepacked}"
            )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RuntimeConfig":
        unknown = set(data) - {"use_qdq", "matmulnbits_weights_prepacked"}
        if unknown:
            raise ValueError(f"unknown runtime field(s): {sorted(unknown)}")
        return cls(
            use_qdq=require_bool(data.get("use_qdq", False), "format.use_qdq"),
            matmulnbits_weights_prepacked=data.get("matmulnbits_weights_prepacked", 0),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "use_qdq": self.use_qdq,
            "matmulnbits_weights_prepacked": self.matmulnbits_weights_prepacked,
        }


# ---------------------------------------------------------------------------
# 4. Top-level config
# ---------------------------------------------------------------------------

# Legacy compound ``algo_config`` values -> (base method, mixed-precision presets).
# This is the single source of truth for the alias desugaring shared by the builder
# (via ``desugar_algo_config``) and ``QuantConfig``.
_LEGACY_ALGO_ALIASES: dict[str, tuple[str, dict[str, str]]] = {
    "rtn_last": ("rtn", {"last_matmul": "int8"}),
    "k_quant_last": ("k_quant", {"last_matmul": "int8"}),
    "k_quant_mixed": ("k_quant", {"last_matmul": "int8", "mixed_layers": "int8"}),
    "k_quant_linear": ("k_quant", {"last_matmul": "int8", "linear_attn": "int8"}),
}

# ``--precision`` -> weights.type. Float precisions do not quantize weights.
# int2 quantizes dense weights to 2-bit MatMulNBits (asymmetric uint2, matching the Quark export).
_PRECISION_TO_WEIGHTS_TYPE = {
    "int2": "uint2",
    "int4": "int4",
    "int8": "int8",
    "fp16": "none",
    "bf16": "none",
    "fp32": "none",
}


def default_io_dtype(precision: str, execution_provider: str, extra_options: dict[str, Any]) -> str:
    cpu_quant = precision in {"int2", "int4", "int8"} and execution_provider == "cpu"
    fp32_webgpu = execution_provider == "webgpu" and normalize_bool(
        extra_options.get("use_webgpu_fp32", False), "use_webgpu_fp32"
    )
    bf16_cuda = precision == "int4" and execution_provider in {"cuda", "trt-rtx"} and normalize_bool(
        extra_options.get("use_cuda_bf16", False), "use_cuda_bf16"
    )
    if precision == "fp32" or cpu_quant or fp32_webgpu:
        return "fp32"
    if precision == "bf16" or bf16_cuda:
        return "bf16"
    return "fp16"


def desugar_algo_config(extra_options: dict[str, Any]) -> tuple[str, dict[str, str]]:
    """Desugar the flat weight-only quant options into ``(base_method, {preset: quant_type})``.

    Expands ``algo_config`` (including the legacy compound aliases) and merges the
    explicit ``matmul_mixed_precision`` entries on top. The base method is **not** validated
    here — the builder defers rejecting an unknown method to algo-config creation, and
    ``WeightsConfig`` validates it for the structured surface. This is the single source of
    truth for the desugaring shared by the builder and ``QuantConfig``.
    """
    algo = extra_options.get("algo_config", "default")
    base_method = algo
    placement: dict[str, str] = {}
    if algo in _LEGACY_ALGO_ALIASES:
        base_method, implied = _LEGACY_ALGO_ALIASES[algo]
        placement.update(implied)
    placement.update(_normalize_mixed_precision(extra_options.get("matmul_mixed_precision", {})))
    return base_method, placement


@dataclass
class QuantConfig:
    io_dtype: str = "fp16"
    weights: WeightsConfig = field(default_factory=WeightsConfig)
    moe: MoEConfig = field(default_factory=MoEConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    checkpoint_policy: str = "preserve"
    legacy_nodes_to_exclude: frozenset[str] = field(default_factory=frozenset, repr=False, compare=False)

    def __post_init__(self):
        if self.io_dtype not in IO_DTYPES:
            raise ValueError(f"io_dtype must be one of {list(IO_DTYPES)}, got '{self.io_dtype}'")
        if self.checkpoint_policy not in ("preserve", "requantize"):
            raise ValueError(
                "checkpoint_policy must be 'preserve' or 'requantize', "
                f"got '{self.checkpoint_policy}'"
            )

    @property
    def format(self) -> RuntimeConfig:
        """Graph-format settings; ``runtime`` remains the compatibility attribute."""
        return self.runtime

    def to_onnx_dtypes(self) -> tuple[ir.DataType, ir.DataType]:
        io_dtype = {
            "fp16": ir.DataType.FLOAT16,
            "bf16": ir.DataType.BFLOAT16,
            "fp32": ir.DataType.FLOAT,
        }[self.io_dtype]
        weights = resolve_dtype(self.weights.type)
        if weights.kind == "mx":
            raise ValueError(
                f"Dense weights.type={weights.name} is not supported; use int4/int8/none for dense weights "
                "and select mxfp4/nvfp4 independently through moe.type"
            )
        if weights.kind != "int":
            return io_dtype, io_dtype

        signed = weights.signed is not False and self.weights.symmetric
        if weights.bits == 8:
            return io_dtype, ir.DataType.INT8 if signed else ir.DataType.UINT8
        return io_dtype, ir.DataType.INT4 if signed else ir.DataType.UINT4

    # -- Loading -----------------------------------------------------------

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QuantConfig":
        """Load a structured ``quantization`` object (the value of the ``quantization`` key)."""
        if not isinstance(data, dict):
            raise ValueError("quantization config must be an object")
        # Allow either the bare object or a wrapper with a top-level "quantization" key.
        if "quantization" in data and isinstance(data["quantization"], dict):
            data = data["quantization"]
        unknown = set(data) - {"io_dtype", "checkpoint_policy", "weights", "moe", "format", "runtime"}
        if unknown:
            raise ValueError(f"unknown quantization field(s): {sorted(unknown)}")
        format_data = data.get("format")
        runtime_data = data.get("runtime")
        if format_data is not None and runtime_data is not None and format_data != runtime_data:
            raise ValueError("quantization format and compatibility alias runtime conflict")
        return cls(
            io_dtype=data.get("io_dtype", "fp16"),
            weights=WeightsConfig.from_dict(data.get("weights", {})),
            moe=MoEConfig.from_dict(data.get("moe", {})),
            runtime=RuntimeConfig.from_dict(format_data if format_data is not None else runtime_data or {}),
            checkpoint_policy=data.get("checkpoint_policy", "preserve"),
        )

    @classmethod
    def from_json(cls, text_or_path: str) -> "QuantConfig":
        """Load from an inline JSON string or a path to a JSON file."""
        stripped = text_or_path.strip()
        if stripped.startswith("{"):
            data = json.loads(stripped)
        else:
            with open(text_or_path, encoding="utf-8") as handle:
                data = json.load(handle)
        return cls.from_dict(data)

    # -- Back-compat adapter ----------------------------------------------

    @classmethod
    def from_extra_options(
        cls,
        extra_options: dict[str, Any],
        precision: ir.DataType | str = ir.DataType.INT4,
        execution_provider: str = "cuda",
    ) -> "QuantConfig":
        """Desugar today's flat ``extra_options`` (+ ``precision``) into a ``QuantConfig``.

        This is the §9 back-compat mapping, scoped to the weights / moe / runtime
        targets the builder implements. It intentionally mirrors the desugaring in
        ``Model`` (``resolve_quant_config`` / ``moe_quant_type`` handling) so the
        two surfaces stay in lock-step.
        """
        precision = onnx_dtype_to_precision(precision)
        extra_options = dict(extra_options or {})

        weights_type = _PRECISION_TO_WEIGHTS_TYPE.get(precision, "none")

        # --- weights: method + mixed-precision placement -----------------
        base_method, placement = desugar_algo_config(extra_options)

        # Legacy `nodes_to_exclude` is unconditional, so it must precede the generated
        # preset rules that ordered first-match resolution would otherwise apply first.
        overrides: list[Override] = [
            Override(match={"name": node}, exclude=True)
            for node in extra_options.get("nodes_to_exclude", []) or []
        ]
        overrides.extend(
            Override(match={"preset": selector}, type=quant_type) for selector, quant_type in placement.items()
        )

        # When the user does not force symmetry, let WeightsConfig derive it from the dtype's
        # signedness: signed int4/int8 default symmetric, unsigned uint2 defaults asymmetric.
        is_symmetric = (
            normalize_bool(extra_options["is_symmetric"], "is_symmetric")
            if "is_symmetric" in extra_options
            else None
        )
        weights = WeightsConfig(
            type=weights_type,
            block_size=int(extra_options.get("block_size", 32)),
            symmetric=is_symmetric,
            method=base_method,
            accuracy_level=int(
                extra_options.get("accuracy_level", 4 if execution_provider in ("cpu", "webgpu") else 0)
            ),
            op_types=tuple(extra_options.get("op_types_to_quantize", ("MatMul",))),
            overrides=overrides,
        )

        # --- moe ---------------------------------------------------------
        moe_quant_type = extra_options.get("moe_quant_type")
        if moe_quant_type is None:
            # Match the model precision unless the MoE target is configured independently.
            if precision == "int8" or extra_options.get("use_8bits_moe", False):
                moe_quant_type = "int8"
            elif precision == "int2":
                # int2 quantizes MoE experts to 2-bit (asymmetric uint2 QMoE), matching the dense weights.
                moe_quant_type = "uint2"
            elif precision in IO_DTYPES:
                moe_quant_type = "none"
            else:
                moe_quant_type = "int4"
        # QMoE default block size: 128 on TRT-RTX, 32 elsewhere (mxfp4 is pinned to 32 in MoEConfig).
        default_moe_block = 128 if execution_provider == "trt-rtx" else 32
        moe = MoEConfig(
            type=moe_quant_type,
            block_size=int(extra_options.get("qmoe_block_size", default_moe_block)),
            weights_prepacked=int(extra_options.get("qmoe_weights_prepacked", -1)),
        )

        # --- runtime -----------------------------------------------------
        runtime = RuntimeConfig(
            use_qdq=normalize_bool(extra_options.get("use_qdq", False), "use_qdq"),
            matmulnbits_weights_prepacked=int(extra_options.get("matmulnbits_weights_prepacked", 0)),
        )

        io_dtype = default_io_dtype(precision, execution_provider, extra_options)
        return cls(
            io_dtype=io_dtype,
            weights=weights,
            moe=moe,
            runtime=runtime,
            checkpoint_policy="preserve",
            legacy_nodes_to_exclude=frozenset(extra_options.get("nodes_to_exclude", []) or []),
        )

    # -- Serialization -----------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialize using the compatibility shape consumed by existing callers."""
        return {
            "io_dtype": self.io_dtype,
            "weights": self.weights.to_dict(),
            "moe": self.moe.to_dict(),
            "runtime": self.runtime.to_dict(),
        }


def _normalize_mixed_precision(value: Any) -> dict[str, str]:
    """Normalize a ``matmul_mixed_precision`` value into a ``{preset: quant_type}`` dict.

    Accepts an already-parsed dict or a ``"selector:quant_type[,...]"`` string. This is the
    single source of truth for ``matmul_mixed_precision`` parsing shared by the builder
    (via ``desugar_algo_config``) and ``QuantConfig``.
    """
    if not value:
        return {}
    if isinstance(value, dict):
        items = list(value.items())
    else:
        items = []
        for entry in str(value).split(","):
            entry = entry.strip()
            if not entry:
                continue
            if ":" not in entry:
                raise ValueError(f"matmul_mixed_precision entries must be 'selector:quant_type', got '{entry}'.")
            selector, quant_type = entry.split(":", 1)
            items.append((selector.strip(), quant_type.strip()))

    normalized: dict[str, str] = {}
    for selector, quant_type in items:
        if selector not in MATCH_PRESETS:
            raise ValueError(f"matmul_mixed_precision selector must be one of {list(MATCH_PRESETS)}, got '{selector}'.")
        resolve_dtype(quant_type)  # validate the quant type name
        normalized[selector] = quant_type
    return normalized


def onnx_dtype_to_precision(onnx_dtype: ir.DataType | str) -> str:
    """Map the resolved ONNX weight dtype to a `QuantConfig` precision string.

    Only used to seed the QuantConfig's `weights.type` / `io_dtype`; the builder's numeric
    quantization knobs are read from the resolved config, not from this precision.
    """
    if isinstance(onnx_dtype, str):
        return onnx_dtype.lower()
    return {
        ir.DataType.INT4: "int4",
        ir.DataType.UINT4: "int4",
        ir.DataType.INT8: "int8",
        ir.DataType.UINT8: "int8",
        ir.DataType.BFLOAT16: "bf16",
        ir.DataType.FLOAT16: "fp16",
        ir.DataType.FLOAT: "fp32",
    }.get(onnx_dtype, "fp16")
