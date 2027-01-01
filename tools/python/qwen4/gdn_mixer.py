# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Fuse each Gated DeltaNet token mixer of a Qwen3.8 graph into com.microsoft.GatedDeltaNetMixer.

The mixer of a linear-attention layer is CausalConvWithState -> GatedDeltaNet -> (head transpose) -> GatedRMSNorm. The
fused op computes the same values in one CUDA kernel for a speculative verify window, so a package that uses it needs an
ONNX Runtime with that op. The pass reads the projections where the graph produces them: when one Split cuts the query,
key and value projection and the output gate z out of a single tensor, or the raw decay and the beta logits out of one,
the op reads that tensor and the Split is removed.
"""

from __future__ import annotations

import heapq
import os
from pathlib import Path

import onnx
from onnx import external_data_helper, helper, numpy_helper

_MS = "com.microsoft"


def _attrs(node: onnx.NodeProto) -> dict:
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def _str_attr(attrs: dict, name: str, default: str) -> str:
    value = attrs.get(name, default)
    return value.decode() if isinstance(value, bytes) else value


class _Graph:
    def __init__(self, graph: onnx.GraphProto, base_dir: Path | None = None):
        self.graph = graph
        self.base_dir = Path(base_dir) if base_dir is not None else None
        self.producer: dict[str, onnx.NodeProto] = {}
        self.consumers: dict[str, list[onnx.NodeProto]] = {}
        for node in graph.node:
            for out in node.output:
                if out:
                    self.producer[out] = node
            for inp in node.input:
                if inp:
                    self.consumers.setdefault(inp, []).append(node)
        self.initializers = {t.name: t for t in graph.initializer}
        self.graph_outputs = {o.name for o in graph.output}
        self.value_dims: dict[str, list] = {}
        for vi in list(graph.input) + list(graph.output) + list(graph.value_info):
            if vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
                self.value_dims[vi.name] = [
                    d.dim_value if d.HasField("dim_value") else None for d in vi.type.tensor_type.shape.dim
                ]

    def dims(self, name: str) -> list | None:
        if name in self.initializers:
            return list(self.initializers[name].dims)
        return self.value_dims.get(name)

    def const_ints(self, name: str) -> list[int] | None:
        tensor = self.initializers.get(name)
        if tensor is None:
            return None
        if external_data_helper.uses_external_data(tensor):
            if self.base_dir is None:
                return None
            try:
                arr = numpy_helper.to_array(tensor, base_dir=str(self.base_dir))
            except (OSError, ValueError):
                return None
        else:
            arr = numpy_helper.to_array(tensor)
        return [int(x) for x in arr.reshape(-1)]

    def sole_consumer(self, name: str) -> onnx.NodeProto | None:
        users = self.consumers.get(name, [])
        if len(users) != 1 or name in self.graph_outputs:
            return None
        return users[0]

    def private(self, name: str, user: onnx.NodeProto) -> bool:
        return name not in self.graph_outputs and all(c is user for c in self.consumers.get(name, []))


def _split_sizes(g: _Graph, split: onnx.NodeProto) -> list[int] | None:
    attrs = _attrs(split)
    if attrs.get("axis", 0) not in (-1, 2):
        return None
    if len(split.input) > 1 and split.input[1]:
        return g.const_ints(split.input[1])
    return list(attrs["split"]) if "split" in attrs else None


def _combined_input(g: _Graph, parts: list[str], sizes: list[int], users: set[int]) -> str | None:
    """The tensor a two-way Split cuts into `parts` with `sizes`, if the Split has no other outputs or users."""
    split = g.producer.get(parts[0])
    if split is None or split.op_type != "Split" or list(split.output) != parts:
        return None
    if _split_sizes(g, split) != sizes:
        return None
    if any(c is not None and id(c) not in users for p in parts for c in g.consumers.get(p, [])):
        return None
    if any(p in g.graph_outputs for p in parts):
        return None
    return split.input[0]


def _walk_reshapes_back(g: _Graph, name: str, removable: list[onnx.NodeProto]) -> str:
    """Follow Reshapes back to the tensor they reshape, marking only private tail Reshapes removable."""
    chain: list[onnx.NodeProto] = []
    while True:
        node = g.producer.get(name)
        if node is None or node.op_type != "Reshape":
            break
        chain.append(node)
        name = node.input[0]
    # Walk from the norm side back toward the root; once a Reshape output is a graph output or has another consumer,
    # that node and every Reshape feeding it must remain in the graph.
    for node in chain:
        out = node.output[0]
        if out in g.graph_outputs or len(g.consumers.get(out, [])) != 1:
            break
        removable.append(node)
    return name


def _is_valid_restore_shape(g: _Graph, shape_name: str) -> bool:
    """Reject dynamic or input-relative (0-valued) Reshape targets that would copy dimensions from the 3-D mixer output."""
    vals = g.const_ints(shape_name)
    if vals is None or not vals:
        return False
    if any(d == 0 or d < -1 for d in vals) or vals.count(-1) > 1:
        return False
    return True


def _depends_on_removed(g: _Graph, input_names: list[str], removed_ids: set[int]) -> bool:
    """True when any tensor in `input_names` is produced transitively by a node in `removed_ids`."""
    visited: set[int] = set()
    stack: list[onnx.NodeProto] = []
    for name in input_names:
        if not name:
            continue
        prod = g.producer.get(name)
        if prod is not None and id(prod) not in visited:
            visited.add(id(prod))
            stack.append(prod)
    while stack:
        node = stack.pop()
        if id(node) in removed_ids:
            return True
        for inp in node.input:
            if not inp:
                continue
            prod = g.producer.get(inp)
            if prod is not None and id(prod) not in visited:
                visited.add(id(prod))
                stack.append(prod)
    return False


def _topological_sort(graph: onnx.GraphProto, nodes: list[onnx.NodeProto]) -> list[onnx.NodeProto]:
    """Stable topological sort preserving original relative order whenever dependencies permit."""
    producer: dict[str, int] = {}
    for i, node in enumerate(nodes):
        for out in node.output:
            if out:
                producer[out] = i
    indegree = [0] * len(nodes)
    dependents: list[list[int]] = [[] for _ in range(len(nodes))]
    for i, node in enumerate(nodes):
        seen_preds: set[int] = set()
        for inp in node.input:
            if not inp:
                continue
            pred = producer.get(inp)
            if pred is not None and pred not in seen_preds:
                seen_preds.add(pred)
                dependents[pred].append(i)
                indegree[i] += 1
    ready = [i for i, deg in enumerate(indegree) if deg == 0]
    heapq.heapify(ready)
    ordered: list[onnx.NodeProto] = []
    while ready:
        i = heapq.heappop(ready)
        ordered.append(nodes[i])
        for dep in dependents[i]:
            indegree[dep] -= 1
            if indegree[dep] == 0:
                heapq.heappush(ready, dep)
    if len(ordered) != len(nodes):
        raise ValueError(f"Rewritten graph {graph.name!r} contains a dependency cycle")
    return ordered


def _fuse_one(g: _Graph, gdn: onnx.NodeProto) -> tuple[list[onnx.NodeProto], list[onnx.NodeProto]] | None:
    """Returns (nodes to remove, nodes that replace gdn), or None when the layer does not match."""
    gdn_attrs = _attrs(gdn)
    if (
        _str_attr(gdn_attrs, "update_rule", "gated_delta") != "gated_delta"
        or _str_attr(gdn_attrs, "gate_activation", "none") not in ("softplus", "qwen")
        or _str_attr(gdn_attrs, "beta_activation", "none") != "sigmoid"
        or int(gdn_attrs.get("qk_l2_norm", 0)) != 1
    ):
        return None
    inputs = list(gdn.input) + [""] * (14 - len(gdn.input))
    if any(inputs[i] for i in (1, 2, 3, 10, 11, 12)) or not all(inputs[i] for i in (0, 4, 5, 6, 7, 8)):
        return None
    tree_parents = inputs[13]
    capacity = int(gdn_attrs.get("state_update_capacity", 0))

    conv = g.producer.get(inputs[0])
    if conv is None or conv.op_type != "CausalConvWithState" or g.sole_consumer(inputs[0]) is not gdn:
        return None
    conv_attrs = _attrs(conv)
    weight_dims = g.dims(conv.input[1])
    if weight_dims is None or len(weight_dims) != 3:
        return None
    conv_channels = weight_dims[0]
    if (
        _str_attr(conv_attrs, "activation", "none") not in ("silu", "swish")
        or int(conv_attrs.get("channels_last", 0)) != 1
        or int(conv_attrs.get("state_channels_last", -1)) != 0
        or int(conv_attrs.get("dilation", 1)) != 1
        or int(conv_attrs.get("ndim", 1)) != 1
        or int(conv_attrs.get("state_window", 0)) != 0
        or int(conv_attrs.get("input_channel_offset", 0)) != 0
        or int(conv_attrs.get("input_channels", 0)) not in (0, conv_channels)
        or int(conv_attrs.get("state_update_capacity", 0)) != capacity
        or len(conv.input) < 4
        or not conv.input[3]
        or "".join(conv.input[4:]) != tree_parents
    ):
        return None
    qkv = conv.input[0]
    qkv_dims = g.dims(qkv)
    if qkv_dims is not None and qkv_dims[-1] not in (None, conv_channels):
        return None

    state_dims = g.dims(inputs[6])
    if state_dims is None or len(state_dims) != 4 or None in state_dims[1:]:
        return None
    num_heads_v, head_size_v, head_size_qk = state_dims[1], state_dims[2], state_dims[3]
    value_width = num_heads_v * head_size_v
    key_width = (conv_channels - value_width) // 2
    num_heads_qk = key_width // head_size_qk
    if num_heads_qk <= 0 or num_heads_v % num_heads_qk:
        return None
    group = num_heads_v // num_heads_qk

    # The recurrence output reaches GatedRMSNorm through Reshapes and at most one head Transpose.
    removed: list[onnx.NodeProto] = [conv, gdn]
    transpose = False
    last_shape = None
    name = gdn.output[0]
    norm = None
    while True:
        user = g.sole_consumer(name)
        if user is None:
            return None
        if user.op_type == "GatedRMSNorm" and user.domain == _MS and user.input[0] == name:
            norm = user
            break
        if user.op_type == "Reshape":
            last_shape = user.input[1]
        elif user.op_type == "Transpose" and not transpose:
            perm = list(_attrs(user).get("perm", []))
            in_dims = g.const_ints(g.producer[name].input[1]) if g.producer[name].op_type == "Reshape" else None
            # [.., num_heads_qk, G, head_size_v] -> [.., G, num_heads_qk, head_size_v].
            if (
                in_dims is None
                or len(perm) != len(in_dims)
                or in_dims[-3:] != [num_heads_qk, group, head_size_v]
                or perm != [*range(len(perm) - 3), len(perm) - 2, len(perm) - 3, len(perm) - 1]
            ):
                return None
            transpose = True
            # Require a post-transpose Reshape so last_shape reflects the norm's actual input shape.
            last_shape = None
        else:
            return None
        removed.append(user)
        name = user.output[0]
    if last_shape is None or not _is_valid_restore_shape(g, last_shape):
        return None
    norm_attrs = _attrs(norm)
    z = _walk_reshapes_back(g, norm.input[2], removed)
    z_dims = g.dims(z)
    if z_dims is not None and z_dims[-1] not in (None, value_width):
        return None
    removed.append(norm)

    users = {id(n) for n in removed}
    projected = _combined_input(g, [qkv, z], [conv_channels, value_width], users)
    decay_beta = _combined_input(g, [inputs[4], inputs[5]], [num_heads_v, num_heads_v], users)
    if projected is not None:
        removed.append(g.producer[qkv])
    if decay_beta is not None:
        removed.append(g.producer[inputs[4]])

    mixer_inputs = [
        projected or qkv,
        "" if projected else z,
        decay_beta or inputs[4],
        "" if decay_beta else inputs[5],
        conv.input[1],
        conv.input[2] if len(conv.input) > 2 else "",
        conv.input[3],
        inputs[6],
        inputs[7],
        inputs[8],
        norm.input[1],
        inputs[9],
    ]
    if tree_parents:
        mixer_inputs += ["", "", "", tree_parents]  # after the inputs of the deferred state updates
    if _depends_on_removed(g, mixer_inputs + [last_shape], {id(n) for n in removed}):
        return None

    mixer_out = f"{norm.output[0]}/mixer"
    outputs = [mixer_out, conv.output[1], gdn.output[1]]
    if capacity > 0:
        outputs += [conv.output[2] if len(conv.output) > 2 else "", gdn.output[2] if len(gdn.output) > 2 else ""]
    mixer = helper.make_node(
        "GatedDeltaNetMixer",
        mixer_inputs,
        outputs,
        name=gdn.name.replace("GatedDeltaNet", "GatedDeltaNetMixer"),
        domain=_MS,
        state_length=int(conv_attrs.get("state_length", 0)),
        state_update_capacity=capacity,
        scale=float(gdn_attrs.get("scale", 0.0)),
        epsilon=float(norm_attrs.get("epsilon", 1e-5)),
        norm_activation=_str_attr(norm_attrs, "activation", "silu"),
        transpose_value_heads=int(transpose),
    )
    # The op writes [batch, sequence, num_heads_v * head_size_v]; restore the shape the norm produced.
    restore = helper.make_node("Reshape", [mixer_out, last_shape], [norm.output[0]], name=f"{mixer.name}/Reshape")
    return removed, [mixer, restore]


def fuse_gated_delta_net_mixer(model: onnx.ModelProto, base_dir: Path | str | None = None) -> int:
    """Rewrites every matching Gated DeltaNet mixer in place and returns how many were fused."""
    g = _Graph(model.graph, base_dir=Path(base_dir) if base_dir is not None else None)
    replacements: dict[int, list[onnx.NodeProto]] = {}
    removed: set[int] = set()
    for node in list(model.graph.node):
        if node.op_type != "GatedDeltaNet" or node.domain != _MS:
            continue
        fused = _fuse_one(g, node)
        if fused is None:
            continue
        old, new = fused
        removed.update(id(n) for n in old)
        replacements[id(node)] = new
    if not replacements:
        return 0
    nodes = []
    for node in model.graph.node:
        if id(node) in replacements:
            nodes.extend(replacements[id(node)])
        elif id(node) not in removed:
            nodes.append(node)
    nodes = _topological_sort(model.graph, nodes)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    used = {name for node in nodes for name in node.input if name} | {o.name for o in model.graph.output if o.name}
    kept = [t for t in model.graph.initializer if t.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    return len(replacements)


def apply_gdn_mixer_to_package(package_dir: Path) -> int:
    """Fuses the mixers of every decoder graph of package_dir in place: model.onnx and its variants model_*.onnx
    (model_int8kv.onnx, context tiers). Their external data is not touched. Returns the count fused in model.onnx."""
    package_dir = Path(package_dir)
    fused = 0
    for path in [package_dir / "model.onnx", *sorted(package_dir.glob("model_*.onnx"))]:
        model = onnx.load(str(path), load_external_data=False)
        count = fuse_gated_delta_net_mixer(model, base_dir=path.parent)
        if count:
            tmp = path.with_name(f"{path.name}.gdn_mixer.tmp.{os.getpid()}")
            try:
                onnx.save_model(model, str(tmp), save_as_external_data=False)
                # The graph may be a hard link shared with another package: atomic replace swaps the directory entry
                # without writing through the link or leaving the package missing its decoder on failure.
                tmp.replace(path)
            finally:
                if tmp.exists():
                    tmp.unlink()
        if path.name == "model.onnx":
            fused = count
    return fused
