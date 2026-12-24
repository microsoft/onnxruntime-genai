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

`build_package.py --clean-from <package> --fused-kernels --hf-dir <checkpoint>` runs apply_fused_kernels() instead: the same
rewrites after the steps they build on (INT4 dense projections, a smaller drafter head, fused mixers).
"""

from __future__ import annotations

import argparse
import copy
import os
import re
import shutil
from pathlib import Path

import numpy as np
import onnx
from gdn_mixer import _topological_sort, fuse_gated_delta_net_mixer
from onnx import TensorProto, helper, numpy_helper

_MS = "com.microsoft"
_ALIGNMENT = 4096

# Output projections of the sparse-attention layers that stay INT8. Like the recurrence output projections and the shared
# experts, which stay INT8 in all layers, they are the most sensitive dense weights of Qwen4-35B-A3B.
INT8_ATTENTION_OUTPUT_LAYERS = (11, 15, 19)
# Rows of the drafter's LM head that are kept: the most frequent tokens, which have the lowest IDs, and the special tokens.
DRAFT_HEAD_TOKENS = 98304
DRAFT_HEAD_SPECIAL_TOKENS = 320

FUSED_SESSION_OPTIONS = {
    "ep.cuda.fpa_intb_short_gemm": "1",  # the INT4 decode kernels
    "ep.cuda.fpa_intb_large_m_reuse_min_m": "2048",  # no tuning stall in the first long prompt
}
# With one slot the engine defers the state updates and queues the next draft early; with more it does neither. The
# eligibility matches no device, so the profile applies only when ORTGENAI_ENABLE_RUNTIME_PROFILE names it.
SINGLE_REQUEST_PROFILE = {
    "id": "gpu-single-request",
    "eligibility": {"minimum_total_device_memory_bytes": 3, "maximum_total_device_memory_bytes": 4},
    "overlay": {
        "model": {
            "decoder": {"session_options": {"session.moe.offload.mode": "disabled"}},
            "qwen4_graph": {"prefill": {"max_chunk": 8192}},
        },
        "engine": {"dynamic_batching": {"num_blocks": 1028, "max_batch_size": 1, "max_scheduled_tokens": 8192}},
    },
}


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


def _set_external(tensor, location, offset, length):
    del tensor.external_data[:]
    for key, value in (("location", location), ("offset", offset), ("length", length)):
        entry = tensor.external_data.add()
        entry.key, entry.value = key, str(value)


class _Weights:
    """The external weights of a package and the new ones of the rewritten graph."""

    def __init__(self, directory):
        self.directory, self.new = Path(directory), {}
        self.replaced = {}  # (location, offset) of a replaced weight -> its name

    def rows(self, tensor, dtype):
        if tensor.name in self.new:
            return self.new[tensor.name]
        if tensor.data_location != TensorProto.EXTERNAL:
            return np.frombuffer(tensor.raw_data, dtype).reshape(tensor.dims[0], -1)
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

    def replace(self, tensor, rows, dims):
        """Gives a weight new contents under the same name."""
        entries = {e.key: e.value for e in tensor.external_data}
        if entries:
            self.replaced[entries["location"], int(entries.get("offset", 0))] = tensor.name
        self.new[tensor.name] = rows
        del tensor.dims[:], tensor.external_data[:]
        tensor.ClearField("raw_data")
        tensor.data_location = TensorProto.EXTERNAL
        tensor.dims.extend(dims)

    def update_pool(self, graph, path):
        """Points the pools of weights_pool.txt whose weight was replaced to the saved one."""
        tensors = {t.name: t for t in graph.initializer}
        lines = path.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            # pool <id> <type> <offset> <length> <rank> <dims..> <file>
            parts = line.split()
            name = self.replaced.get((parts[-1], int(parts[3]))) if parts and parts[0] == "pool" else None
            if name is not None:
                tensor = tensors[name]
                entries = {e.key: e.value for e in tensor.external_data}
                dims = [str(d) for d in tensor.dims]
                parts[3:] = [entries["offset"], entries["length"], str(len(dims)), *dims, entries["location"]]
                lines[i] = " ".join(parts)
        path.unlink()  # the file may be a hard link
        path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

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
                _set_external(tensor, location, offset, len(data))


def _dense_sources(name, full_attention_interval):
    """The checkpoint weights stacked in a dense weight that becomes INT4, or None (see build_target_non_qmoe_from_hf)."""
    prefix = "model.language_model.layers"
    if name == "lm_head.weight_t":
        return ["lm_head.weight"]
    if match := re.fullmatch(r"model\.layers\.(\d+)\.self_attn\.o_proj\.weight_t", name):
        layer = int(match[1])
        return None if layer in INT8_ATTENTION_OUTPUT_LAYERS else [f"{prefix}.{layer}.self_attn.o_proj.weight"]
    match = re.fullmatch(r"merged_proj\.(\d+)\.weight_t", name)
    if match is None or int(match[1]) == 2:  # 2: the projections of the n-gram table
        return None
    layer = max(0, (int(match[1]) - 1) // 2)
    if layer % full_attention_interval != full_attention_interval - 1:
        return [f"{prefix}.{layer}.linear_attn.in_proj_{part}.weight" for part in ("qkv", "z", "b", "a")]
    parts = ("indexer.index_qk_proj", "q_proj", "k_proj", "v_proj")
    return [f"{prefix}.{layer}.self_attn.{part}.weight" for part in parts]


def requantize_dense_projections(model, weights, quantize, full_attention_interval):
    """Replaces the INT8 weights of the dense projections that tolerate it by INT4 ones, without the columns nothing reads.

    quantize(names, bits, search_scales) stacks checkpoint weights and returns their prepacked blocks and BF16 scales. The
    INT8 result has to be the weight of the package: this is how a wrong checkpoint is noticed.
    """
    graph = model.graph
    index = _Index(graph)
    outputs = {o.name for o in graph.output}
    resized, count = set(), 0
    for node in graph.node:
        attributes = _attributes(node) if node.op_type == "MatMulNBits" else {}
        if attributes.get("bits") != 8 or attributes.get("weight_prepacked", 0) != 1 or len(node.input) != 3:
            continue
        names = _dense_sources(node.input[1].removesuffix(".qweight"), full_attention_interval)
        if names is None:
            continue
        weight, scales = (index.initializers[name] for name in node.input[1:3])
        expected = quantize(names, 8, False)
        for tensor, dtype, rows in ((weight, np.uint8, expected[0]), (scales, np.uint16, expected[1])):
            if not np.array_equal(weights.rows(tensor, dtype), rows.reshape(rows.shape[0], -1)):
                raise ValueError(f"{tensor.name} was not quantized from the weights of this checkpoint: {names}")
        blocks, block_scales = quantize(names, 4, True)
        split = index.only_consumer(node.output[0])
        sizes = index.ints(split.input[1]) if split is not None and split.op_type == "Split" else None
        if sizes is not None:
            used = [name in index.consumers or name in outputs for name in split.output]
            if not all(used) and all(size % 4 == 0 for size in sizes):
                kept = np.repeat(used, sizes)
                # The SM80 layout packs four columns together.
                blocks = blocks.reshape(len(kept) // 4, -1)[kept[::4]].reshape(kept.sum(), *blocks.shape[1:])
                block_scales = block_scales[kept]
                name = f"{split.name or split.output[0]}.used_sizes"
                kept_sizes = np.array([size for size, keep in zip(sizes, used, strict=True) if keep], dtype=np.int64)
                graph.initializer.append(numpy_helper.from_array(kept_sizes, name))
                split.input[1] = name
                kept_outputs = [output for output, keep in zip(split.output, used, strict=True) if keep]
                del split.output[:]
                split.output.extend(kept_outputs)
                resized.add(node.output[0])
        weights.replace(weight, blocks, blocks.shape)
        weights.replace(scales, block_scales, block_scales.shape)
        _set_int(node, "bits", 4)
        _set_int(node, "N", blocks.shape[0])
        count += 1
    values = [v for v in graph.value_info if v.name not in resized]
    del graph.value_info[:]
    graph.value_info.extend(values)
    _remove_unused_initializers(graph)
    return count


def order_decay_before_beta(model, weights):
    """Swaps the halves of a merged beta/decay projection: GatedDeltaNetMixer reads such a tensor as [decay, beta]."""
    graph = model.graph
    index = _Index(graph)
    count = 0
    for node in graph.node:
        if node.op_type != "GatedDeltaNet":
            continue
        decay, beta = node.input[4:6]
        split = index.producer.get(decay)
        projection = index.producer.get(split.input[0]) if split is not None and split.op_type == "Split" else None
        if (
            projection is None
            or projection.op_type != "MatMul"
            or list(split.output) != [beta, decay]
            or index.only_consumer(projection.output[0]) is None
        ):
            continue
        weight = index.initializers[projection.input[1]]
        first, second = np.split(weights.rows(weight, np.uint16), 2, axis=1)
        weights.replace(weight, np.concatenate([second, first], axis=1), list(weight.dims))
        split.output[0], split.output[1] = decay, beta
        count += 1
    return count


def use_active_verify_rows(model):
    """A verify step computes only the rows of the tokens that were drafted."""
    nodes = [n for n in model.graph.node if n.op_type == "SpeculativePrefixCommit"]
    for node in nodes:
        if "use_active_verify_rows" in _attributes(node):
            _set_int(node, "use_active_verify_rows", 1)
        else:
            node.attribute.append(helper.make_attribute("use_active_verify_rows", 1))
    return len(nodes)


def shrink_draft_head(model, weights, tokens=DRAFT_HEAD_TOKENS, special_tokens=DRAFT_HEAD_SPECIAL_TOKENS):
    """Keeps the LM head rows of the first `tokens` and the last `special_tokens` token IDs of a drafter.

    The drafter then never proposes the other tokens. This lowers the acceptance a little and does not change the output.
    """
    graph = model.graph
    index = _Index(graph)
    top_k = next((n for n in graph.node if n.op_type == "TopK"), None)
    head = top_k
    while head is not None and head.op_type != "MatMulNBits":
        head = index.producer.get(head.input[0])
    if head is None or len(head.input) != 3 or index.only_consumer(head.output[0]) is None:
        return 0
    vocabulary = _attributes(head)["N"]
    if tokens + special_tokens >= vocabulary:
        return 0
    if tokens % 4 or special_tokens % 4 or vocabulary % 4:
        raise ValueError("the token counts of the drafter head must be multiples of 4")
    kept = np.r_[:tokens, vocabulary - special_tokens : vocabulary]
    for name, dtype, columns in ((head.input[1], np.uint8, 4), (head.input[2], np.uint16, 1)):
        tensor = index.initializers[name]
        if index.only_consumer(name) is None:
            raise ValueError(f"the drafter head weight {name} has another reader")
        groups = weights.rows(tensor, dtype).reshape(vocabulary // columns, -1)[kept[::columns] // columns]
        weights.replace(tensor, groups.reshape(len(kept), -1), [len(kept), *tensor.dims[1:]])
    _set_int(head, "N", len(kept))
    graph.initializer.append(numpy_helper.from_array(kept.astype(np.int64), "draft_head.token_ids"))
    token_ids, top_k.output[1] = top_k.output[1], "draft_head.rows"
    gather = helper.make_node(
        "Gather", ["draft_head.token_ids", "draft_head.rows"], [token_ids], "draft_head/token_ids"
    )
    graph.node.insert(list(graph.node).index(top_k) + 1, gather)
    del graph.value_info[:]
    return 1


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


def _replace_model(model, path):
    path.unlink()  # the file may be a hard link
    onnx.save(model, path)


def apply_fused_kernels(package, config, quantize, full_attention_interval):
    """Rewrites the package in place, and its config, for the fused CUDA kernels. Weight files are only added.

    Raises ValueError when a part of the package does not have the expected form, so that the result is never half fused.
    """
    package = Path(package)
    targets = sorted(p for p in package.glob("model*.onnx"))
    drafter = package / "dflash2.onnx"
    if len(targets) != 1 or not drafter.is_file():
        raise ValueError("the fused kernels need a package with one target graph and a DFlash2 drafter")
    counts = {}
    weights = _Weights(package)
    model = onnx.load(targets[0], load_external_data=False)
    counts["INT4 dense projections"] = requantize_dense_projections(model, weights, quantize, full_attention_interval)
    order_decay_before_beta(model, weights)
    counts["fused mixers"] = fuse_gated_delta_net_mixer(model, base_dir=package)
    counts["active verify rows"] = use_active_verify_rows(model)
    counts["deferred mixers"] = defer_state_updates(model)
    counts["shared experts"] = fuse_shared_experts(model)
    order_gate_projections(model)
    counts["separated projections"] = 0
    while separated := separate_split_projections(model, weights):
        counts["separated projections"] += separated

    draft_weights = _Weights(package)
    draft_model = onnx.load(drafter, load_external_data=False)
    counts["draft heads"] = shrink_draft_head(draft_model, draft_weights)
    counts["draft transitions"] = fuse_draft_transitions(draft_model)
    if missing := [name for name, count in counts.items() if count == 0]:
        raise ValueError(f"the package has no {', '.join(missing)}; is it a Qwen4 package without fused kernels?")

    weights.save(model.graph, package, "fused_target.data")
    _replace_model(model, targets[0])
    if (package / "weights_pool.txt").is_file():
        weights.update_pool(model.graph, package / "weights_pool.txt")
    draft_weights.save(draft_model.graph, package, "fused_drafter.data")
    _replace_model(draft_model, drafter)

    config["model"]["decoder"]["session_options"].update(FUSED_SESSION_OPTIONS)
    profiles = config.setdefault("runtime_profiles", [])
    if all(profile["id"] != SINGLE_REQUEST_PROFILE["id"] for profile in profiles):
        profiles.append(copy.deepcopy(SINGLE_REQUEST_PROFILE))
    return counts


def share_pooled_drafter_weights(package):
    """Drops the drafter's copies of the weights that weights_pool.txt shares with the target graph.

    The drafter graph then refers to the pool's file, and its own weight file is written again without them. Returns the
    number of shared weights.
    """
    package = Path(package)
    drafter, manifest = package / "dflash2.onnx", package / "weights_pool.txt"
    data = package / "dflash2.onnx.data"
    if not manifest.is_file() or not data.is_file():
        return 0
    lines = [line.split() for line in manifest.read_text(encoding="utf-8").splitlines()]
    pools = {p[1]: (p[-1], int(p[3]), int(p[4])) for p in lines if p and p[0] == "pool"}
    sessions = {(p[1], p[2]): p[3] for p in lines if p and p[0] == "session"}

    def read(location, offset, length):
        return np.fromfile(package / location, np.uint8, length, offset=offset)

    model = onnx.load(drafter, load_external_data=False)
    owned, shared = [], 0
    for tensor in model.graph.initializer:
        entries = {e.key: e.value for e in tensor.external_data}
        if entries.get("location") != data.name:
            continue
        source = (data.name, int(entries.get("offset", 0)), int(entries["length"]))
        pool = sessions.get(("dflash2", tensor.name))
        if pool is None or pool != sessions.get(("target", tensor.name)) or pools[pool][0] == data.name:
            owned.append((tensor, source))
            continue
        if not np.array_equal(read(*source), read(*pools[pool])):
            raise ValueError(f"{tensor.name} of the drafter differs from the shared weight")
        _set_external(tensor, *pools[pool])
        shared += 1
    if shared:
        new_data = data.with_name(f"{data.name}.tmp")
        written = {}
        with open(new_data, "wb") as file:
            for tensor, source in owned:
                if source not in written:
                    file.write(b"\0" * (-file.tell() % _ALIGNMENT))
                    written[source] = file.tell()
                    file.write(read(*source).tobytes())
                _set_external(tensor, data.name, written[source], source[2])
        new_data.replace(data)
        _replace_model(model, drafter)
    return shared


def fuse_package(source, output, target="model_int8kv.onnx", drafter="dflash2.onnx"):
    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve():
        raise ValueError("the output must be another directory than the package")
    output.mkdir(parents=True, exist_ok=True)
    rewritten = {target, drafter}
    for file in source.iterdir():
        target_file = output / file.name
        target_file.unlink(missing_ok=True)
        if file.name in rewritten:
            continue
        if file.suffix in (".json", ".jinja", ".txt", ".md"):
            shutil.copy(file, target_file)
        else:
            os.link(file.resolve(), target_file)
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
