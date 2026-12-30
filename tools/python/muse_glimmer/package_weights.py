# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""The weights and KV cache scales that a package ships, for the PyTorch references of the parity scripts.

Everything is read from the ONNX graphs: the stored codes and scales of each MatMulNBits node, dequantized in the type of
its activations and split back into the Hugging Face modules. A parity difference then comes from the runtime. A reference
that quantized the checkpoint again would add the differences between two quantizations.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto
from onnx_graph import BF16, F16, F32
from quant_utils import dequantize_blockwise, swiglu_block4_order, unpack_sm80

TORCH_TYPES = {BF16: torch.bfloat16, F16: torch.float16, F32: torch.float32, TensorProto.UINT8: torch.uint8}

# The projections of a decoder layer and the Hugging Face modules whose rows they hold, in order.
DECODER_PROJECTIONS = {
    "attn.qkvg_proj": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj"),
    "attn.qkv_proj": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "attn.gate_proj": ("self_attn.gate_proj",),
    "attn.o_proj": ("self_attn.o_proj",),
    "mlp.gate_up_proj": ("mlp.gate_proj", "mlp.up_proj"),
    "mlp.down_proj": ("mlp.down_proj",),
}
# The same for a drafter layer (build_dflash2.py).
DRAFTER_PROJECTIONS = {
    "self_attn.qkv_proj": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "self_attn.o_proj": ("self_attn.o_proj",),
    "mlp.gate_up": ("mlp.gate_proj", "mlp.up_proj"),
    "mlp.down_proj": ("mlp.down_proj",),
}


class GraphWeights:
    def __init__(self, path: Path):
        graph = onnx.load(str(path), load_external_data=False).graph
        self.path = path
        self.tensors = {t.name: t for t in graph.initializer}
        self.nodes = {n.name: n for n in graph.node}

    def attributes(self, node: str) -> dict:
        return {a.name: onnx.helper.get_attribute_value(a) for a in self.nodes[node].attribute}

    def tensor(self, name: str) -> torch.Tensor:
        proto = self.tensors[name]
        if proto.data_location == TensorProto.EXTERNAL:
            where = {e.key: e.value for e in proto.external_data}
            offset, length = int(where.get("offset", 0)), int(where["length"])
            raw = np.fromfile(self.path.parent / where["location"], np.uint8, count=length, offset=offset)
        else:
            raw = np.frombuffer(proto.raw_data, np.uint8).copy()
        return torch.from_numpy(raw).view(TORCH_TYPES[proto.data_type]).reshape(tuple(proto.dims))

    def has(self, projection: str) -> bool:
        return f"{projection}.qweight" in self.tensors or f"{projection}.weight_t" in self.tensors

    def weight(self, projection: str, device="cpu") -> torch.Tensor:
        """The [N, K] weight that `projection` applies, in the type of its activations."""
        if f"{projection}.weight_t" in self.tensors:
            return self.tensor(f"{projection}.weight_t").to(device).t().contiguous()
        attrs = self.attributes(next(n.name for n in self.nodes.values() if f"{projection}.qweight" in n.input))
        n, k, bits = attrs["N"], attrs["K"], attrs["bits"]
        codes = self.tensor(f"{projection}.qweight").to(device)
        if attrs.get("weight_prepacked", 0):  # the builders only write the SM80 layout
            codes = unpack_sm80(codes, n, k, bits)
        scales = self.tensor(f"{projection}.scales").to(device).reshape(n, k // attrs["block_size"])
        weight = dequantize_blockwise(codes, scales, bits).to(scales.dtype)
        if attrs.get("activation", b"") == b"swiglu":
            plain = torch.empty_like(weight)
            plain[swiglu_block4_order(n).to(device)] = weight
            weight = plain
        return weight


def module_weights(
    graph: GraphWeights, prefix: str, projections: dict[str, tuple[str, ...]], rows: dict[str, int], device="cpu"
) -> Iterator[tuple[str, torch.Tensor]]:
    """(module, weight) of every module in `rows` (its output size) of one layer, whose projections start with `prefix`."""
    found = set()
    for projection, modules in projections.items():
        if not graph.has(f"{prefix}{projection}"):
            continue
        weight = graph.weight(f"{prefix}{projection}", device)
        yield from zip(modules, weight.split([rows[m] for m in modules]), strict=True)
        found.update(modules)
    if found != rows.keys():
        raise ValueError(f"{graph.path}: no projection for {prefix}{', '.join(sorted(rows.keys() - found))}")


def kv_cache_scales(graph: GraphWeights, layer: int, device="cpu") -> tuple[torch.Tensor, torch.Tensor, int] | None:
    """(K scales, V scales, bits) of the package's quantized cache of a decoder layer, or None for a BF16 cache. The
    scales are [heads, 1, head size], one per channel."""
    name = f"/model/layers.{layer}/attn"
    if f"{name}.k_scale" not in graph.tensors:
        return None
    bits = 4 if graph.attributes(f"{name}/PagedAttention").get("k_cache_dtype") == b"int4" else 8
    return graph.tensor(f"{name}.k_scale").to(device), graph.tensor(f"{name}.v_scale").to(device), bits


def round_to_cache(x: torch.Tensor, scale: torch.Tensor, bits: int) -> torch.Tensor:
    """What PagedAttention reads back after it stored `x` [..., heads, tokens, head size] in a signed `bits` cache."""
    limit = 1 << (bits - 1)
    return (torch.clamp(torch.round(x.float() / scale), -limit, limit - 1) * scale).to(x.dtype)
