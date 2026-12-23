# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Rewrite a Qwen4 CUDA package for the fused kernels of ONNX Runtime.

    python fuse_package.py <package> <output>

Target graph (model_int8kv.onnx by default):
  * GatedDeltaNetMixer: the state updates of a verify step become inputs of the next one (deferred state updates), so the
    engine does not replay them.
  * QMoE: takes over the second projection and the gate of the shared expert (MatMulNBits and GatedAdd).
  * The recurrence's gate projection runs before the large projection that shares its input, which then directly precedes
    the mixer: the mixer loads its states while that projection runs.
  * A sparse-attention projection that is split right after it becomes one MatMulNBits per part. The kernels cost the same
    and prompts save the copy.

Drafter graph (dflash2.onnx): everything between two projections of a sublayer becomes one ShiftMixTransition.

Weights that change layout go to new files; the other files of the package are hard-linked. A rewrite whose pattern is
absent, or already applied, leaves the graph alone. The result needs an ONNX Runtime with these operators and inputs.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import onnx
from gdn_mixer import _topological_sort
from onnx import TensorProto, helper, numpy_helper

_MS = "com.microsoft"
_ALIGNMENT = 4096


def _attributes(node):
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def _set_int(node, name, value):
    next(a for a in node.attribute if a.name == name).i = value


class _Index:
    """Producers, consumers and initializers of a graph."""

    def __init__(self, graph):
        self.producer = {o: n for n in graph.node for o in n.output if o}
        self.consumers = {}
        for node in graph.node:
            for name in node.input:
                if name:
                    self.consumers.setdefault(name, []).append(node)
        self.initializers = {t.name: t for t in graph.initializer}

    def only_consumer(self, name):
        consumers = self.consumers.get(name, [])
        return consumers[0] if len(consumers) == 1 else None

    def ints(self, name):
        tensor = self.initializers.get(name)
        if tensor is None or tensor.data_location == TensorProto.EXTERNAL:
            return None
        return numpy_helper.to_array(tensor).tolist()


def _replace_nodes(graph, nodes):
    nodes = _topological_sort(graph, nodes)
    del graph.node[:]
    graph.node.extend(nodes)


def _remove_unused_initializers(graph):
    used = {name for node in graph.node for name in node.input} | {o.name for o in graph.output}
    kept = [t for t in graph.initializer if t.name in used]
    del graph.initializer[:]
    graph.initializer.extend(kept)


def _dims(value_info):
    return [d.dim_value or d.dim_param for d in value_info.type.tensor_type.shape.dim]


def defer_state_updates(model, capacity=8):
    """Adds pending_<state update> inputs and pending_state_update_count to every GatedDeltaNetMixer.

    A deferred step needs room for all rows of a verify step, one more than the replay of a rejected one does.
    """
    graph = model.graph
    mixers = [n for n in graph.node if n.op_type == "GatedDeltaNetMixer" and len(n.input) <= 12 and len(n.output) >= 5]
    count = next((i for i in graph.input if i.name == "state_update_capture_count"), None)
    if not mixers or count is None:
        return 0
    old = _attributes(mixers[0])["state_update_capacity"]
    for node in graph.node:
        if _attributes(node).get("state_update_capacity") == old:
            _set_int(node, "state_update_capacity", capacity)
    outputs = {}
    for output in graph.output:
        if not output.name.startswith("state_update."):
            continue
        dim = output.type.tensor_type.shape.dim[1]
        if dim.dim_value % old != 0:
            raise ValueError(f"{output.name} does not hold {old} updates: {_dims(output)}")
        dim.dim_value = dim.dim_value // old * capacity
        outputs[output.name] = output
    for node in mixers:
        node.input.extend([""] * (12 - len(node.input)))
        for name in node.output[3:5]:
            output = outputs[name]
            graph.input.append(
                helper.make_tensor_value_info(f"pending_{name}", output.type.tensor_type.elem_type, _dims(output))
            )
            node.input.append(f"pending_{name}")
        node.input.append("pending_state_update_count")
    graph.input.append(helper.make_tensor_value_info("pending_state_update_count", TensorProto.INT32, _dims(count)))
    return len(mixers)


def fuse_shared_experts(model):
    """GatedAdd(QMoE(x), MatMulNBits(activation), x, gate_weight) -> QMoE with the shared expert inputs."""
    graph = model.graph
    index = _Index(graph)
    dead = set()
    for add in graph.node:
        if add.op_type != "GatedAdd" or len(add.input) < 4:
            continue
        moe, dense = index.producer.get(add.input[0]), index.producer.get(add.input[1])
        if moe is None or dense is None or moe.op_type != "QMoE" or dense.op_type != "MatMulNBits":
            continue
        attributes = _attributes(dense)
        if (
            moe.input[0] != add.input[2]
            or len(moe.input) > 21
            or len(dense.input) != 3
            or (attributes["bits"], attributes["block_size"], attributes.get("weight_prepacked", 0)) != (8, 32, 1)
            or index.only_consumer(moe.output[0]) is None
            or index.only_consumer(dense.output[0]) is None
        ):
            continue
        moe.input.extend([""] * (21 - len(moe.input)))
        moe.input.extend([*dense.input, add.input[3]])
        moe.output[0] = add.output[0]
        moe.attribute.extend(
            [
                helper.make_attribute("shared_expert_weight_bits", 8),
                helper.make_attribute("shared_expert_block_size", 32),
                helper.make_attribute("shared_expert_weight_prepacked", 1),
            ]
        )
        dead |= {id(add), id(dense)}
    if dead:
        _replace_nodes(graph, [n for n in graph.node if id(n) not in dead])
    return len(dead) // 2


def order_gate_projections(model):
    """Moves the decay/beta MatMul of a mixer before the MatMulNBits right in front of it that reads the same tensor."""
    graph = model.graph
    index = _Index(graph)
    nodes = list(graph.node)
    moved = 0
    for i in range(1, len(nodes)):
        projection, gate = nodes[i - 1], nodes[i]
        if gate.op_type != "MatMul" or projection.op_type != "MatMulNBits" or gate.input[0] != projection.input[0]:
            continue
        mixer = index.only_consumer(gate.output[0])
        if mixer is not None and mixer.op_type == "GatedDeltaNetMixer" and mixer.input[2] == gate.output[0]:
            nodes[i - 1], nodes[i] = gate, projection
            moved += 1
    del graph.node[:]
    graph.node.extend(nodes)
    return moved


class _Weights:
    """The external weights of a package and the new ones of the rewritten graph."""

    def __init__(self, directory):
        self.directory, self.new = Path(directory), {}

    def rows(self, tensor, dtype):
        if tensor.name in self.new:
            return self.new[tensor.name]
        entries = {e.key: e.value for e in tensor.external_data}
        offset = int(entries.get("offset", 0))
        path = self.directory / entries["location"]
        return np.fromfile(path, dtype, int(np.prod(tensor.dims)), offset=offset).reshape(tensor.dims[0], -1)

    def add(self, graph, name, rows, data_type, dims):
        self.new[name] = rows
        tensor = TensorProto(name=name, data_type=data_type, data_location=TensorProto.EXTERNAL)
        tensor.dims.extend(dims)
        graph.initializer.append(tensor)
        return name

    def save(self, graph, directory, location):
        """Writes the new weights the graph uses."""
        tensors = [t for t in graph.initializer if t.name in self.new]
        if not tensors:
            return
        with open(Path(directory) / location, "wb") as file:
            for tensor in tensors:
                file.write(b"\0" * (-file.tell() % _ALIGNMENT))
                offset, data = file.tell(), np.ascontiguousarray(self.new[tensor.name]).tobytes()
                file.write(data)
                for key, value in (("location", location), ("offset", offset), ("length", len(data))):
                    entry = tensor.external_data.add()
                    entry.key, entry.value = key, str(value)


def separate_split_projections(model, weights):
    """Replaces a prepacked INT4 MatMulNBits whose output is only split by one MatMulNBits per part.

    The parts are consecutive columns, or a per-head interleaving behind a Reshape to [.., heads, width]. A part may be split
    again, so call this until it returns 0.
    """
    graph = model.graph
    index = _Index(graph)
    replacement, dead = {}, set()
    for split in graph.node:
        if split.op_type != "Split" or len(split.input) != 2:
            continue
        sizes = index.ints(split.input[1])
        source = index.producer.get(split.input[0])
        reshape, heads = None, 1
        if source is not None and source.op_type == "Reshape":
            reshape, shape = source, index.ints(source.input[1])
            source = index.producer.get(reshape.input[0])
            if shape is None or len(shape) < 2:
                continue
            heads = shape[-2]
        if sizes is None or source is None or source.op_type != "MatMulNBits" or len(source.input) != 3:
            continue
        attributes = _attributes(source)
        columns = attributes["N"]
        if (
            (attributes["bits"], attributes.get("weight_prepacked", 0)) != (4, 1)
            or heads * sum(sizes) != columns
            or any(size % 4 for size in sizes)
            or index.only_consumer(source.output[0]) is None
            or index.only_consumer(split.input[0]) is not split
        ):
            continue
        consumers = [index.only_consumer(o) for o in split.output]
        if reshape is not None and any(c is None or c.op_type != "Reshape" for c in consumers):
            continue
        weight, scales = (index.initializers[name] for name in source.input[1:3])
        # The SM80 layout packs four columns together; the scales are [columns, blocks].
        weight_rows = weights.rows(weight, np.uint8).reshape(columns // 4, -1)
        scale_rows = weights.rows(scales, np.uint16)
        order = np.arange(columns).reshape(heads, -1)
        nodes, start = [], 0
        for part, (output, size) in enumerate(zip(split.output, sizes, strict=True)):
            chosen = order[:, start : start + size].reshape(-1)
            start += size
            name = f".part{part}"
            node = helper.make_node(
                "MatMulNBits",
                [
                    source.input[0],
                    weights.add(
                        graph,
                        weight.name + name,
                        weight_rows[chosen[::4] // 4].reshape(len(chosen), -1),
                        weight.data_type,
                        [len(chosen), *weight.dims[1:]],
                    ),
                    weights.add(
                        graph, scales.name + name, scale_rows[chosen], scales.data_type, [len(chosen), *scales.dims[1:]]
                    ),
                ],
                # Behind a Reshape to heads the consumers flatten the heads again, which the part already is.
                [output if reshape is None else consumers[part].output[0]],
                name=f"{source.name}/part{part}",
                domain=_MS,
                **{**attributes, "N": len(chosen)},
            )
            nodes.append(node)
        replacement[id(source)] = nodes
        dead |= {id(split)} | ({id(reshape)} | {id(c) for c in consumers} if reshape is not None else set())
    if replacement:
        nodes = []
        for node in graph.node:
            if id(node) in replacement:
                nodes += replacement[id(node)]
            elif id(node) not in dead:
                nodes.append(node)
        del graph.node[:]
        graph.node.extend(nodes)
        _remove_unused_initializers(graph)
    return len(replacement)


def fuse_draft_transitions(model, block_length=8):
    """Fuses norm, mix projection and shifted gating between the projections of a DFlash2 drafter."""
    graph = model.graph
    index = _Index(graph)
    consumer = lambda name: index.consumers[name][0]  # noqa: E731
    mixes = [n for n in graph.node if n.op_type == "MatMul" and "kernel_projection" in n.input[1]]
    if not mixes:
        return 0
    first = index.producer[mixes[0].input[0]]
    norms = [first] + [n for n in graph.node if n.op_type == "SkipSimplifiedLayerNormalization"]
    if first.op_type != "SimplifiedLayerNormalization":
        raise ValueError(f"unexpected start of the drafter: {first.op_type}")
    fused, previous_mix = {}, ""
    for position, norm in enumerate(norms):
        block_output, outputs = "", [norm.output[0], "", ""]
        if position > 0:
            # The end of the previous sublayer: Add(Mul(block_output, F0), Mul(shift(block_output), F1)).
            block_output = index.producer[index.producer[norm.input[1]].input[0]].input[0]
            outputs[1] = norm.output[3] if len(norm.output) > 3 else ""
        inputs = [block_output, previous_mix, norm.input[0], norm.input[1 if position == 0 else 2]]
        projection = next(
            (n for n in index.consumers[norm.output[0]] if n.op_type == "MatMul" and "kernel_projection" in n.input[1]),
            None,
        )
        previous_mix = ""
        if projection is not None:
            # projection -> Reshape -> Add(base) -> mask -> Reshape -> Split -> the gates of the next projection's input.
            add = consumer(consumer(projection.output[0]).output[0])
            base = next(name for name in add.input if name in index.initializers)
            split = consumer(consumer(consumer(add.output[0]).output[0]).output[0])
            if split.op_type != "Split":
                raise ValueError(f"unexpected mix projection layout at {split.name}")
            gated = consumer(consumer(split.output[0]).output[0])
            result = consumer(gated.output[0])
            if result.op_type != "Add":
                raise ValueError(f"unexpected gating layout at {result.name}")
            previous_mix = f"shift_mix.{position}.finish_mix"
            inputs += [projection.input[1], base]
            outputs = [result.output[0], outputs[1], previous_mix]
        while not outputs[-1]:
            outputs.pop()
        fused[id(norm)] = helper.make_node(
            "ShiftMixTransition",
            inputs,
            outputs,
            name=f"shift_mix.{position}",
            domain=_MS,
            epsilon=_attributes(norms[-1])["epsilon"],
            block_length=block_length,
        )
    produced = {o for node in fused.values() for o in node.output if o}
    nodes = [fused.get(id(n), n) for n in graph.node if id(n) in fused or not any(o in produced for o in n.output if o)]
    needed, live = {o.name for o in graph.output}, []
    for node in reversed(nodes):
        if any(o in needed for o in node.output if o):
            live.append(node)
            needed.update(name for name in node.input if name)
    del graph.node[:]
    graph.node.extend(reversed(live))
    _remove_unused_initializers(graph)
    del graph.value_info[:]
    return len(fused)


def fuse_package(source, output, target="model_int8kv.onnx", drafter="dflash2.onnx"):
    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve():
        raise ValueError("the output must be another directory than the package")
    output.mkdir(parents=True, exist_ok=True)
    rewritten = {target, drafter}
    for file in source.iterdir():
        copy = output / file.name
        copy.unlink(missing_ok=True)
        if file.name in rewritten:
            continue
        if file.suffix in (".json", ".jinja", ".txt", ".md"):
            shutil.copy(file, copy)
        else:
            os.link(file.resolve(), copy)
    counts = {}
    model = onnx.load(source / target, load_external_data=False)
    counts["deferred mixers"] = defer_state_updates(model)
    counts["shared experts"] = fuse_shared_experts(model)
    counts["gate projections"] = order_gate_projections(model)
    weights = _Weights(source)
    counts["separated projections"] = 0
    while separated := separate_split_projections(model, weights):
        counts["separated projections"] += separated
    weights.save(model.graph, output, "separated_projections.data")
    onnx.save(model, output / target)
    if (source / drafter).exists():
        model = onnx.load(source / drafter, load_external_data=False)
        counts["draft transitions"] = fuse_draft_transitions(model)
        onnx.save(model, output / drafter)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--target", default="model_int8kv.onnx")
    parser.add_argument("--drafter", default="dflash2.onnx")
    args = parser.parse_args()
    for name, count in fuse_package(args.package, args.output, args.target, args.drafter).items():
        print(f"{name}: {count}")


if __name__ == "__main__":
    main()
