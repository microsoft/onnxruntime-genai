# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Graph rewrites of `build_package.py --fused-kernels`: a Qwen4 CUDA package for the fused kernels of ONNX Runtime.

Target graph:
  * GatedDeltaNetMixer: the state updates of a verify step become inputs of the next one (deferred state updates), so the
    engine does not replay them.
  * QMoE: takes over the second projection and the gate of the shared expert (MatMulNBits and GatedAdd).
  * A verify step of a chain computes only the rows of the tokens that were drafted. A target that verifies trees decides on
    the rows of every step itself.
  * The recurrence's gate projection runs before the large projection that shares its input, which then directly precedes
    the mixer: the mixer loads its states while that projection runs.
  * The projections of a sparse-attention layer run before its indexer: they load their weights while the hyper connection
    in front of them runs, and the attention starts its loads next to the indexer.
  * EngramInjection: everything that adds the n-gram embeddings to the streams after the first layer.
  * With --int4-dense, the dense projections that tolerate it become INT4, without the columns nothing reads. A
    sparse-attention projection that is split right after it becomes one MatMulNBits per part: the kernels cost the same and
    prompts save the copy.

Drafter graph (dflash2.onnx): the LM head keeps the frequent tokens only, and everything between two projections of a
sublayer becomes one ShiftMixTransition. DraftCandidateScores computes everything behind the LM head.

Weights that change go to new files. The result needs an ONNX Runtime with these operators and inputs.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path, PurePosixPath

import numpy as np
import onnx
from gdn_mixer import _topological_sort, fuse_gated_delta_net_mixer
from onnx import TensorProto, helper, numpy_helper
from package_io import package_relative_name, resolve_inside_root, write_text_replacing
from tree_package import TREE_INPUT

_MS = "com.microsoft"
_ALIGNMENT = 4096

# Output projections of the sparse-attention layers that stay INT8. Like the recurrence output projections and the shared
# experts, which stay INT8 in all layers, they are the most sensitive dense weights of Qwen4-35B-A3B.
INT8_ATTENTION_OUTPUT_LAYERS = (11, 15, 19)
# Rows of the drafter's LM head that are kept: the most frequent tokens, which have the lowest IDs, and the special tokens.
DRAFT_HEAD_TOKENS = 98304
DRAFT_HEAD_SPECIAL_TOKENS = 320

FUSED_SESSION_OPTIONS = {
    "enable_mem_pattern": False,  # with it, the buffers of a prompt are allocated twice once a length repeats
    "ep.cuda.fpa_intb_short_gemm": "1",  # the tensor-core kernels for the rows of a verify step
    "ep.cuda.fpa_intb_large_m_reuse_min_m": "2048",  # no tuning stall in the first long prompt
}
INT4_SESSION_OPTIONS = {
    "ep.cuda.matmul_nbits_w8a8_prefill": "2",  # INT4 weights take the INT8 prompt kernel of SM 12.0 like INT8 ones
}
# Every run that a larger chunk saves makes a prompt 10 to 20 ms faster. The engine takes smaller chunks when a long
# context needs the memory of their buffers, and moves the snapshot of a prompt to host memory rather than using up the
# headroom. With one slot it splits a prompt into runs of about equal length, so a chunk above 8,192 tokens avoids a run
# for many prompts; with more slots it would let the other requests wait longer.
PROMPT_CHUNKS = {"max_chunk": 8192, "min_chunk": 2048}
SINGLE_SLOT_PROMPT_CHUNKS = {"chunk": 10240, "max_chunk": 10240, "min_chunk": 2048}
SNAPSHOT_MEMORY = {
    "device_memory_headroom_bytes": 1 << 30,
    "max_snapshots": 1,
    "snapshot_cache": {"vram_bytes": 4 << 30, "ram_bytes": 4 << 30},
}
# With one slot the engine verifies only the drafts that are worth their row. A row costs 0.042 of a step with one row on
# an RTX 5090. The rule for the selectors of a chain that do not have 16 candidates takes their probabilities as they are,
# which are too high; the higher cost makes up for it.
VERIFY_ROW_COST = 0.045
RAW_VERIFY_ROW_COST = 0.08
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


def adapt_resident_profiles(config):
    """Sets the prompt chunks in the runtime profiles that keep every expert and the whole KV cache on the GPU, and in those
    with one slot also the cost of a verify row and the memory settings of snapshots, unless they have their own. Returns
    the IDs of the profiles."""
    adapted = []
    base = config.get("engine", {}).get("dynamic_batching", {})
    drafter = config["model"].get("dflash2", {})
    calibrated = drafter.get("tree_budget", 0) > 0 or drafter.get("selector_top_k", 16) == 16
    for profile in config.get("runtime_profiles", []):
        overlay = profile.get("overlay", {})
        options = overlay.get("model", {}).get("decoder", {}).get("session_options", {})
        if options.get("session.moe.offload.mode") != "disabled" or "ep.cuda.dsa_kv_hot_cache_tokens" in options:
            continue
        batching = overlay.setdefault("engine", {}).setdefault("dynamic_batching", {})
        single_slot = batching.get("max_batch_size", base.get("max_batch_size")) == 1
        chunks = SINGLE_SLOT_PROMPT_CHUNKS if single_slot else PROMPT_CHUNKS
        overlay["model"].setdefault("qwen4_graph", {}).setdefault("prefill", {}).update(chunks)
        batching["max_scheduled_tokens"] = max(batching.get("max_scheduled_tokens", 0), chunks["max_chunk"])
        if single_slot:
            cost = VERIFY_ROW_COST if calibrated else RAW_VERIFY_ROW_COST
            overlay["model"]["qwen4_graph"].setdefault("verify_row_cost", cost)
            for name, value in SNAPSHOT_MEMORY.items():
                batching.setdefault(name, copy.deepcopy(value))
        adapted.append(profile["id"])
    return adapted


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
        self.outputs = {o.name for o in graph.output}

    def only_consumer(self, name):
        consumers = self.consumers.get(name, [])
        return consumers[0] if len(consumers) == 1 and name not in self.outputs else None

    def tensor(self, name):
        tensor = self.initializers.get(name)
        if tensor is None and name in self.producer and self.producer[name].op_type == "Constant":
            tensor = _attributes(self.producer[name]).get("value")
        return tensor

    def ints(self, name):
        tensor = self.tensor(name)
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


def defer_state_updates(model, capacity):
    """Adds pending_<state update> inputs and pending_state_update_count to every GatedDeltaNetMixer.

    A deferred step needs room for all rows of a verify step (capacity), one more than the replay of a rejected one does;
    a target that verifies trees has it already. The engine defers the recurrent states of all layers or of none.
    """
    graph = model.graph
    mixers = [
        n for n in graph.node if n.op_type == "GatedDeltaNetMixer" and not any(n.input[12:15]) and len(n.output) >= 5
    ]
    count = next((i for i in graph.input if i.name == "state_update_capture_count"), None)
    if not mixers or count is None:
        return 0
    old = _attributes(mixers[0])["state_update_capacity"]
    capacity = max(capacity, old)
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
        node.input.extend([""] * (15 - len(node.input)))
        for i, name in enumerate(node.output[3:5]):
            output = outputs[name]
            graph.input.append(
                helper.make_tensor_value_info(f"pending_{name}", output.type.tensor_type.elem_type, _dims(output))
            )
            node.input[12 + i] = f"pending_{name}"
        node.input[14] = "pending_state_update_count"
    graph.input.append(helper.make_tensor_value_info("pending_state_update_count", TensorProto.INT32, _dims(count)))
    inputs = {i.name for i in graph.input}
    if kept := [n for n in outputs if n.endswith(".recurrent_capsule") and f"pending_{n}" not in inputs]:
        raise ValueError(f"no GatedDeltaNetMixer computes {', '.join(kept)}")
    return len(mixers)


def _has_nvfp4_experts(node):
    return node.op_type == "QMoE" and _attributes(node).get("quant_type") == b"nvfp4"


def fuse_shared_experts(model):
    """GatedAdd(QMoE(x), MatMulNBits(activation), x, gate_weight) -> QMoE with the shared expert inputs.

    Only for NVFP4 experts: the kernels of other experts gain nothing, and INT4 experts decode 1% slower.
    """
    graph = model.graph
    index = _Index(graph)
    dead = set()
    for add in graph.node:
        if add.op_type != "GatedAdd" or len(add.input) < 4:
            continue
        moe, dense = index.producer.get(add.input[0]), index.producer.get(add.input[1])
        if moe is None or dense is None or not _has_nvfp4_experts(moe) or dense.op_type != "MatMulNBits":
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


def order_attention_projections(model):
    """Moves the projections of a sparse-attention layer, and what follows them, behind the indexer that reads their input.

    ONNX Runtime runs the producers of a node beginning with the last one of the graph, so the projections then run before
    the indexer."""
    graph = model.graph
    index = _Index(graph)
    position = {id(node): i for i, node in enumerate(graph.node)}
    order = {i: (i, 0) for i in range(len(position))}
    moved = 0
    for attention in (n for n in graph.node if n.op_type == "DynamicSparseAttention"):
        indexer = index.producer.get(attention.input[7])
        if indexer is None or indexer.op_type != "PackedSparseAttentionIndexer":
            continue
        # The query, the output gate, the key and the value.
        for name in (attention.input[i] for i in (0, 20, 1, 2) if i < len(attention.input)):
            path, node = [], index.producer.get(name)
            while node is not None and node.op_type != "HyperConnectionLowRankMix":
                path.append(position[id(node)])
                node = index.producer.get(node.input[0])
            for i in reversed(path):
                if i < position[id(indexer)] and order[i] == (i, 0):
                    moved += 1
                    order[i] = (position[id(indexer)], moved)
    nodes = [graph.node[i] for i in sorted(order, key=order.get)]
    del graph.node[:]
    graph.node.extend(nodes)
    return moved


def _remove_dead_nodes(graph):
    """Removes the nodes that no output of the graph needs, and the initializers only they read."""
    needed, live = {o.name for o in graph.output}, []
    for node in reversed(graph.node):
        if any(o in needed for o in node.output if o):
            live.append(node)
            needed.update(name for name in node.input if name)
    del graph.node[:]
    graph.node.extend(reversed(live))
    _remove_unused_initializers(graph)


class _Pattern:
    """Follows a subgraph from its end to its beginning. Every step raises ValueError when the graph looks different."""

    def __init__(self, graph, what):
        self.index, self.what = _Index(graph), what

    def check(self, condition, name):
        if not condition:
            raise ValueError(f"unexpected {self.what} at {name}")

    def producer(self, name, *op_types):
        """The node behind a chain of single-input steps: producer(x, "Cast", "TopK") is the TopK in front of the Cast."""
        node = None
        for op_type in op_types:
            node = self.index.producer.get(name if node is None else node.input[0])
            self.check(node is not None and node.op_type == op_type, name)
        return node

    def operands(self, node, first):
        """The two inputs of a commutative node, the one that `first` produces before the other."""
        a, b = node.input
        found = self.index.producer.get(a)
        if found is None or found.op_type != first:
            a, b = b, a
        self.producer(a, first)
        return a, b

    def reader(self, name, op_type):
        nodes = [n for n in self.index.consumers.get(name, []) if n.op_type == op_type]
        self.check(len(nodes) == 1, name)
        return nodes[0]

    def value(self, name):
        """A small constant. CastLike and Reshape of it count as well."""
        node = self.index.producer.get(name)
        while node is not None and node.op_type in ("CastLike", "Reshape"):
            name = node.input[0]
            node = self.index.producer.get(name)
        tensor = self.index.initializers.get(name)
        if tensor is None and node is not None and node.op_type == "Constant":
            tensor = _attributes(node).get("value")
        self.check(tensor is not None and tensor.data_location != TensorProto.EXTERNAL, name)
        return numpy_helper.to_array(tensor)


def fuse_engram_injection(model):
    """Replaces everything between the projection of the n-gram embeddings and the streams they are added to by one
    EngramInjection, and with it the end of the hyper connection of the layer in front of it."""
    graph = model.graph
    nodes = {}
    for conv in graph.node:
        attributes = _attributes(conv)
        if conv.op_type != "CausalConvWithState" or attributes.get("state_channels_last") != 0:
            continue
        p = _Pattern(graph, "n-gram embedding")
        expected = {"activation": b"silu", "channels_last": 1, "input_channel_offset": 0, "ndim": 1}
        p.check(all(attributes.get(k) == v for k, v in expected.items()) and not conv.input[2], conv.name)
        value_norm = p.producer(conv.input[0], "BranchwiseRMSNorm")
        gate_name, value_name = p.operands(p.producer(value_norm.input[0], "Reshape", "Mul"), "Sigmoid")
        split = p.producer(value_name, "Unsqueeze", "Split")
        sign, root = p.operands(p.producer(gate_name, "Sigmoid", "Mul"), "Sign")
        clamp = p.producer(root, "Sqrt", "Max")
        magnitude, score_epsilon = p.operands(clamp, "Abs")
        score = p.producer(sign, "Sign", "Div")
        p.check(p.producer(magnitude, "Abs", "Div") is score, magnitude)
        product = p.producer(score.input[0], "ReduceSum", "Mul")
        norms = [p.producer(name, "Reshape", "BranchwiseRMSNorm") for name in product.input]
        if norms[0].input[0] != split.output[0]:
            norms.reverse()
        key_norm, query_norm = norms
        p.check(
            key_norm.input[0] == split.output[0] and value_name in p.reader(split.output[1], "Unsqueeze").output,
            split.name,
        )
        norm_attributes = [_attributes(n) for n in (key_norm, query_norm, value_norm)]
        p.check(norm_attributes[0] == norm_attributes[1] == norm_attributes[2], value_norm.name)
        x = query_norm.input[0]
        added = p.reader(conv.output[0], "Add")
        p.check(value_norm.input[0] in added.input, added.name)
        total = p.reader(added.output[0], "Add")
        p.check(x in total.input, total.name)
        # streams + gate * block_output, the end of the hyper connection in front of it
        streams, block_output, post_gate = x, "", ""
        reshape = p.index.producer.get(x)
        if reshape is not None and reshape.op_type == "Reshape" and p.index.producer[reshape.input[0]].op_type == "Add":
            product, base = p.operands(p.index.producer[reshape.input[0]], "Mul")
            gate, block = p.producer(product, "Mul").input
            gate, block = p.producer(gate, "Unsqueeze"), p.producer(block, "Unsqueeze")
            p.check(p.value(gate.input[1]).tolist() == [-1] and p.value(block.input[1]).tolist() == [-2], gate.name)
            streams, block_output = p.producer(base, "Reshape").input[0], block.input[0]
            post_gate = gate.input[0]
        nodes[id(total)] = helper.make_node(
            "EngramInjection",
            [
                streams,
                block_output,
                post_gate,
                split.input[0],
                key_norm.input[1],
                query_norm.input[1],
                value_norm.input[1],
                conv.input[1],
                *conv.input[3:5],
            ],
            [total.output[0], *conv.output[1:]],
            name=conv.name.replace("CausalConvWithState", "EngramInjection"),
            domain=_MS,
            score_divisor=float(p.value(score.input[1])),
            score_epsilon=float(p.value(score_epsilon)),
            **norm_attributes[0],
            **{k: attributes[k] for k in ("dilation", "state_length", "state_update_capacity") if k in attributes},
        )
        nodes[id(conv)] = None
    if nodes:
        kept = [nodes.get(id(n), n) for n in graph.node]
        _replace_nodes(graph, [n for n in kept if n is not None])
        _remove_dead_nodes(graph)
        del graph.value_info[:]
    return len(nodes) // 2


def fuse_draft_scores(model):
    """Replaces everything between the LM head of a drafter and its candidates and scores by one DraftCandidateScores."""
    graph = model.graph
    outputs = [o.name for o in graph.output if o.name in ("draft_candidate_ids", "draft_scores")]
    if len(outputs) != 2 or any(n.op_type == "DraftCandidateScores" for n in graph.node):
        return 0
    p = _Pattern(graph, "draft selector")
    ids = p.producer("draft_candidate_ids", "Cast", "Reshape")
    source = p.index.producer.get(ids.input[0])
    token_ids = ""
    if source is not None and source.op_type == "Gather":
        token_ids, rows = source.input
        source = p.producer(rows, "TopK")
    p.check(source is not None and source.op_type == "TopK", ids.name)
    top_k = int(p.value(source.input[1])[0])
    logits = p.producer(source.input[0], "Cast").input[0]

    scaled, other = p.producer("draft_scores", "Add").input
    pair, unary = (p.producer(name, "Mul") for name in (scaled, other))
    if p.index.producer.get(pair.input[0]) is None or p.index.producer[pair.input[0]].op_type != "Cast":
        pair, unary = unary, pair
    p.check(p.producer(unary.input[0], "Reshape", "Reshape").input[0] == source.output[0], unary.name)
    product = p.producer(pair.input[0], "Cast", "MatMul")
    successor = p.producer(product.input[1], "Transpose", "Gather")
    left = p.producer(product.input[0], "Mul")
    predecessor = p.producer(left.input[0], "Gather")
    hidden = p.producer(left.input[1], "Reshape", "MatMul")
    previous = p.producer(predecessor.input[1], "Concat")
    anchor = p.producer(previous.input[0], "Tile", "Reshape", "Slice", "Reshape")
    p.check(
        successor.input[1] == ids.output[0] and p.producer(previous.input[1], "Slice").input[0] == ids.output[0],
        previous.name,
    )
    fused = helper.make_node(
        "DraftCandidateScores",
        [
            logits,
            hidden.output[0],
            anchor.input[0],
            predecessor.input[0],
            successor.input[0],
            unary.input[1],
            pair.input[1],
            token_ids,
        ],
        ["draft_candidate_ids", "draft_scores"],
        name="draft_candidate_scores",
        domain=_MS,
        top_k=top_k,
    )
    kept = [n for n in graph.node if not set(n.output) & {"draft_candidate_ids", "draft_scores"} and n is not hidden]
    # ONNX Runtime runs the producers of a node beginning with the last one: the projection overlaps the kernels in front
    # of the LM head that way, and nothing has to wait for it behind the LM head.
    kept.append(hidden)
    kept.append(fused)
    del graph.node[:]
    graph.node.extend(kept)
    _remove_dead_nodes(graph)
    del graph.value_info[:]
    return 1


def _set_external(tensor, location, offset, length):
    del tensor.external_data[:]
    for key, value in (("location", location), ("offset", offset), ("length", length)):
        entry = tensor.external_data.add()
        entry.key, entry.value = key, str(value)


class _Weights:
    """The external weights of a package and the new ones of the rewritten graph."""

    def __init__(self, directory, *, package_root=None):
        self.directory, self.new = Path(directory), {}
        self.package_root = Path(package_root).resolve() if package_root is not None else None
        self.replaced = {}  # (location, offset) of a replaced weight -> its name

    def rows(self, tensor, dtype):
        if tensor.name in self.new:
            return self.new[tensor.name]
        if tensor.data_location != TensorProto.EXTERNAL:
            return np.frombuffer(tensor.raw_data, dtype).reshape(tensor.dims[0], -1)
        entries = {e.key: e.value for e in tensor.external_data}
        location = entries.get("location", "")
        label = f"external data of {tensor.name!r}"
        rel_location = package_relative_name(location, label)
        if self.package_root is not None:
            graph_dir = self.directory.resolve()
            if not graph_dir.is_relative_to(self.package_root):
                raise ValueError(f"graph directory {graph_dir} escapes package root {self.package_root}")
            base_rel = graph_dir.relative_to(self.package_root).as_posix()
            combined = rel_location if base_rel == "." else (PurePosixPath(base_rel) / rel_location).as_posix()
            path = resolve_inside_root(self.package_root, package_relative_name(combined, label), label)
        else:
            path = resolve_inside_root(self.directory, rel_location, label)
        if not path.is_file():
            raise FileNotFoundError(f"Missing external data file for {tensor.name!r}: {rel_location}")
        if any(d < 0 for d in tensor.dims):
            raise ValueError(f"External tensor {tensor.name!r} has negative dimension")
        offset = int(entries.get("offset", 0))
        if offset < 0:
            raise ValueError(f"External tensor {tensor.name!r} has negative offset {offset}")
        count = int(np.prod(tensor.dims))
        nbytes = count * np.dtype(dtype).itemsize
        file_size = path.stat().st_size
        if "length" in entries:
            length = int(entries["length"])
            if length < 0 or nbytes > length or offset + length > file_size:
                raise ValueError(
                    f"External tensor {tensor.name!r} range [{offset}, {offset + length}) exceeds {rel_location} "
                    f"({file_size} bytes)"
                )
        if offset + nbytes > file_size:
            raise ValueError(
                f"External tensor {tensor.name!r} read [{offset}, {offset + nbytes}) exceeds {rel_location} "
                f"({file_size} bytes)"
            )
        return np.fromfile(path, dtype, count, offset=offset).reshape(tensor.dims[0], -1)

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

    def update_pool(self, graph, path, package_root=None):
        """Points the pools of a weights_pool manifest whose weight was replaced to the saved one."""
        root = Path(package_root).resolve() if package_root is not None else Path(path).resolve().parent
        replaced = {(_package_rel(self.directory, loc, root), off): name for (loc, off), name in self.replaced.items()}
        tensors = {t.name: t for t in graph.initializer}
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            # pool <id> <type> <offset> <length> <rank> <dims..> <file>
            parts = line.split()
            if not parts or parts[0] != "pool" or len(parts) < 8:
                continue
            name = replaced.get((_package_rel(root, parts[-1], root), int(parts[3])))
            if name is not None:
                tensor = tensors.get(name)
                if tensor is None:
                    raise ValueError(f"pooled weight {name!r} is no longer present in the graph")
                entries = {e.key: e.value for e in tensor.external_data}
                dims = [str(d) for d in tensor.dims]
                location = _package_rel(self.directory, entries["location"], root)
                parts[3:] = [entries["offset"], entries["length"], str(len(dims)), *dims, location]
                lines[i] = " ".join(parts)
        write_text_replacing(path, "\n".join(lines) + "\n")

    def save(self, graph, directory, location):
        """Writes the new weights the graph uses to a new file: an existing one may be a hard link to the source package."""
        tensors = [t for t in graph.initializer if t.name in self.new]
        if not tensors:
            return
        with open(Path(directory) / location, "xb") as file:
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


def _package_rel(base, location, root):
    resolved = (Path(base) / location).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"weight path {location!r} escapes package root {root}")
    return resolved.relative_to(root).as_posix()


def _pooled_weight_names(graph, weights, manifests, package_root):
    """Returns graph initializer names referenced (originally or currently) by any pool manifest entry."""
    root = Path(package_root).resolve()
    locations = set()
    for manifest in manifests:
        if not manifest.is_file():
            continue
        for line in Path(manifest).read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if parts and parts[0] == "pool" and len(parts) >= 8:
                locations.add((_package_rel(root, parts[-1], root), int(parts[3])))
    if not locations:
        return set()
    names = {
        name
        for (loc, off), name in weights.replaced.items()
        if (_package_rel(weights.directory, loc, root), off) in locations
    }
    for tensor in graph.initializer:
        if tensor.data_location == TensorProto.EXTERNAL:
            entries = {e.key: e.value for e in tensor.external_data}
            loc = entries.get("location")
            if loc and (_package_rel(weights.directory, loc, root), int(entries.get("offset", 0))) in locations:
                names.add(tensor.name)
    return names


def _tensor_rank(graph, name):
    """Returns the tensor rank declared in the graph for `name`, or None if unknown."""
    for vi in (*graph.value_info, *graph.input, *graph.output):
        if vi.name == name and vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
            dims = vi.type.tensor_type.shape.dim
            if dims:
                return len(dims)
    return None


def _projection_rank(graph, source):
    """Returns the established rank of a MatMulNBits output, or None if unknown or inconsistent."""
    out_rank = _tensor_rank(graph, source.output[0])
    in_rank = _tensor_rank(graph, source.input[0])
    if out_rank is not None and in_rank is not None and out_rank != in_rank:
        return None
    return out_rank if out_rank is not None else in_rank


def _is_last_axis(split, rank=None):
    """Returns True when `split` operates on the last (feature) axis."""
    axis = _attributes(split).get("axis", 0)
    return axis == -1 or (rank is not None and axis == rank - 1)


def dense_projections(graph, full_attention_interval=4):
    """Yields every MatMulNBits node that --int4-dense converts, with the checkpoint weights stacked in its weight.

    A package whose projections are not all INT8 is rejected, because the ones that must stay INT8 would then be INT4 too.
    """
    for node in graph.node:
        if node.op_type != "MatMulNBits":
            continue
        names = _dense_sources(node.input[1].removesuffix(".qweight"), full_attention_interval)
        if names is None:
            continue
        attributes = _attributes(node)
        if attributes.get("bits") != 8 or attributes.get("weight_prepacked", 0) != 1 or len(node.input) != 3:
            raise ValueError(f"{node.input[1]} is not a prepacked INT8 weight; INT4 projections need an INT8 package")
        yield node, names


def requantize_dense_projections(model, weights, quantize, full_attention_interval, moments=None):
    """Replaces the INT8 weights of the dense projections that tolerate it by INT4 ones, without the columns nothing reads.

    quantize(names, bits, search_scales, moments) stacks checkpoint weights and returns their prepacked blocks and BF16
    scales. The INT8 result has to be the weight of the package: this is how a wrong checkpoint is noticed. moments, the
    InputMoments of the package, let it compensate the rounding errors.
    """
    graph = model.graph
    index = _Index(graph)
    outputs = {o.name for o in graph.output}
    resized, count = set(), 0
    for node, names in dense_projections(graph, full_attention_interval):
        weight, scales = (index.initializers[name] for name in node.input[1:3])
        expected = quantize(names, 8, False)
        for tensor, dtype, rows in ((weight, np.uint8, expected[0]), (scales, np.uint16, expected[1])):
            if not np.array_equal(weights.rows(tensor, dtype), rows.reshape(rows.shape[0], -1)):
                raise ValueError(f"{tensor.name} was not quantized from the weights of this checkpoint: {names}")
        matrix = moments.matrix(weight.name.removesuffix(".qweight"), *expected) if moments is not None else None
        blocks, block_scales = quantize(names, 4, True, matrix)
        split = index.only_consumer(node.output[0])
        sizes = (
            index.ints(split.input[1])
            if split is not None
            and split.op_type == "Split"
            and len(split.input) == 2
            and _is_last_axis(split, _tensor_rank(graph, node.output[0]))
            else None
        )
        if sizes is not None and len(sizes) == len(split.output) and sum(sizes) == blocks.shape[0]:
            used = [name in index.consumers or name in outputs for name in split.output]
            if not all(used) and all(size > 0 and size % 4 == 0 for size in sizes):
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
        dtype = {TensorProto.BFLOAT16: np.uint16, TensorProto.FLOAT16: np.uint16, TensorProto.FLOAT: np.uint32}
        if weight.data_type not in dtype:
            raise ValueError(f"{weight.name} is not a floating-point weight")
        first, second = np.split(weights.rows(weight, dtype[weight.data_type]), 2, axis=1)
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


def separate_split_projections(model, weights, skip_weights=(), skipped=None):
    """Replaces a prepacked INT4 MatMulNBits whose output is only split by one MatMulNBits per part.

    The parts are consecutive columns, or a per-head interleaving behind a Reshape to [.., heads, width]. A part may be split
    again, so call this until it returns 0. Initializers in `skip_weights` (e.g. pooled weights) are left intact.
    """
    graph = model.graph
    index = _Index(graph)
    replacement, dead = {}, set()
    for split in graph.node:
        if split.op_type != "Split" or len(split.input) != 2:
            continue
        sizes = index.ints(split.input[1])
        source = index.producer.get(split.input[0])
        reshape, shape, heads = None, None, 1
        if source is not None and source.op_type == "Reshape":
            reshape, shape = source, index.ints(source.input[1])
            source = index.producer.get(reshape.input[0])
            if (
                shape is None
                or len(shape) < 2
                or _attributes(reshape).get("allowzero", 0) != 0
                or any(d != 0 for d in shape[:-2])
                or shape[-2] <= 0
            ):
                continue
            heads = shape[-2]
        source_rank = (
            _projection_rank(graph, source) if source is not None and source.op_type == "MatMulNBits" else None
        )
        rank = len(shape) if shape is not None else (_tensor_rank(graph, split.input[0]) or source_rank)
        if (
            sizes is None
            or len(sizes) != len(split.output)
            or not _is_last_axis(split, rank)
            or source is None
            or source.op_type != "MatMulNBits"
            or len(source.input) != 3
        ):
            continue
        if reshape is not None and (source_rank is None or source_rank != len(shape) - 1):
            continue
        attributes = _attributes(source)
        columns = attributes["N"]
        if (
            (attributes["bits"], attributes.get("weight_prepacked", 0)) != (4, 1)
            or heads * sum(sizes) != columns
            or (shape is not None and shape[-1] not in (-1, sum(sizes)))
            or any(size <= 0 or size % 4 for size in sizes)
            or index.only_consumer(source.output[0]) is None
            or index.only_consumer(split.input[0]) is not split
        ):
            continue
        consumers = [index.only_consumer(o) for o in split.output]
        if reshape is not None:
            valid_consumers = True
            for c, size in zip(consumers, sizes, strict=True):
                out_shape = index.ints(c.input[1]) if c is not None and c.op_type == "Reshape" else None
                if (
                    out_shape is None
                    or _attributes(c).get("allowzero", 0) != 0
                    or len(out_shape) != len(shape) - 1
                    or out_shape[:-1] != shape[:-2]
                    or out_shape[-1] not in (-1, heads * size)
                ):
                    valid_consumers = False
                    break
            if not valid_consumers:
                continue
        if source.input[1] in skip_weights or source.input[2] in skip_weights:
            if skipped is not None:
                skipped.add(source.name or source.output[0])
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


def _float_values(tensor, weights=None):
    """Returns a float32 array for a floating-point tensor (inline or external), or None if unreadable."""
    shape = list(tensor.dims)
    dtype = tensor.data_type
    if dtype == TensorProto.BFLOAT16:
        if tensor.data_location == TensorProto.EXTERNAL:
            if weights is None:
                return None
            u16 = weights.rows(tensor, np.uint16).reshape(shape)
        elif tensor.raw_data:
            u16 = np.frombuffer(tensor.raw_data, dtype=np.uint16).reshape(shape)
        else:
            u16 = np.array(tensor.int32_data, dtype=np.uint16).reshape(shape)
        return (u16.astype(np.uint32) << 16).view(np.float32)
    np_dtypes = {TensorProto.FLOAT: np.float32, TensorProto.FLOAT16: np.float16, TensorProto.DOUBLE: np.float64}
    if dtype not in np_dtypes:
        return None
    if tensor.data_location == TensorProto.EXTERNAL:
        if weights is None:
            return None
        return weights.rows(tensor, np_dtypes[dtype]).reshape(shape).astype(np.float32)
    return numpy_helper.to_array(tensor).reshape(shape).astype(np.float32)


def fuse_draft_transitions(model, block_length, *, weights=None):
    """Fuses norm, mix projection and shifted gating between the projections of a DFlash2 drafter.

    A sublayer is norm -> prepare mix -> projections -> finish mix, where mix(x, a, b) = x * a + (x one row down) * b. One
    projection of the normalized rows gives the factors a and b of both mixes. Any other layout raises ValueError.
    """
    graph = model.graph
    index = _Index(graph)
    expected_mask = np.ones((1, block_length, 4, 1, 1), dtype=np.float32)
    expected_mask[0, 0, 1, 0, 0] = 0.0
    expected_mask[0, 0, 3, 0, 0] = 0.0

    def unexpected(name):
        return ValueError(f"unexpected drafter layout at {name}")

    def reader(name, op_type):
        node = index.only_consumer(name)
        if node is None or node.op_type != op_type:
            raise unexpected(name)
        return node

    def other_input(node, name):
        return node.input[1] if node.input[0] == name else node.input[0]

    def mix(factors):
        """The names of x and of mix(x, *factors)."""
        a, b = (reader(factor, "Reshape").output[0] for factor in factors)
        term_a, term_b = reader(a, "Mul"), reader(b, "Mul")
        total = reader(term_a.output[0], "Add")
        x, shifted = other_input(term_a, a), other_input(term_b, b)
        concat = index.producer.get(shifted)
        rows = (
            index.producer.get(concat.input[1])
            if concat is not None and concat.op_type == "Concat" and len(concat.input) == 2
            else None
        )
        zero = index.tensor(concat.input[0]) if rows is not None else None
        zero_values = _float_values(zero, weights) if zero is not None else None
        slice_args = [index.ints(name) for name in rows.input[1:]] if rows is not None else None
        if (
            rows is None
            or rows.op_type != "Slice"
            or rows.input[0] != x
            or slice_args not in ([[0], [-1], [0]], [[0], [-1], [0], [1]])
            or _attributes(concat).get("axis") != 0
            or zero_values is None
            or zero_values.ndim != 2
            or zero_values.shape[0] != 1
            or zero_values.shape[1] <= 0
            or not np.all(zero_values == 0)
            or reader(rows.output[0], "Concat") is not concat
            or reader(shifted, "Mul") is not term_b
            or reader(term_b.output[0], "Add") is not total
        ):
            raise unexpected(total.output[0])
        return x, total.output[0]

    mixes = [n for n in graph.node if n.op_type == "MatMul" and "kernel_projection" in n.input[1]]
    if not mixes:
        return 0
    first = index.producer.get(mixes[0].input[0])
    if first is None or first.op_type != "SimplifiedLayerNormalization":
        raise unexpected(mixes[0].input[0])
    fused, finish = {}, None
    for position, norm in enumerate(
        [first, *(n for n in graph.node if n.op_type == "SkipSimplifiedLayerNormalization")]
    ):
        outputs = [norm.output[0], "", ""]
        if position == 0:
            inputs = ["", "", *norm.input[:2]]
        else:
            if finish is None or norm.input[1] != finish[1] or index.only_consumer(finish[1]) is not norm:
                raise unexpected(norm.output[0])
            inputs = [finish[0], f"shift_mix.{position - 1}.finish_mix", norm.input[0], norm.input[2]]
            outputs[1] = norm.output[3] if len(norm.output) > 3 else ""
        finish = None
        readers = index.consumers.get(norm.output[0], [])
        projection = next((n for n in readers if any(n is m for m in mixes)), None)
        if projection is not None:
            factors = reader(projection.output[0], "Reshape").output[0]
            add = reader(factors, "Add")
            mask = reader(add.output[0], "Mul")
            split = reader(reader(mask.output[0], "Reshape").output[0], "Split")
            base = index.initializers.get(other_input(add, factors))
            first_rows = index.tensor(other_input(mask, add.output[0]))
            split_sizes = index.ints(split.input[1]) if len(split.input) == 2 else None
            if (
                base is None
                or first_rows is None
                or len(split.output) != 4
                or _attributes(split).get("axis", 0) != 1
                or (len(split.input) == 2 and split_sizes != [1, 1, 1, 1])
                or len(readers) != 3
            ):
                raise unexpected(split.output[0])
            if list(first_rows.dims[:3]) != [1, block_length, 4]:
                raise ValueError(f"the drafter does not compute blocks of {block_length} rows")
            mask_values = _float_values(first_rows, weights)
            if (
                list(first_rows.dims) != [1, block_length, 4, 1, 1]
                or mask_values is None
                or not np.array_equal(mask_values, expected_mask)
            ):
                raise unexpected(first_rows.name)
            normalized, prepared = mix(split.output[:2])
            finish = mix(split.output[2:])
            if normalized != norm.output[0] or norm.output[0] in index.outputs:
                raise unexpected(norm.output[0])
            inputs += [projection.input[1], base.name]
            outputs = [prepared, outputs[1], f"shift_mix.{position}.finish_mix"]
        while not outputs[-1]:
            outputs.pop()
        fused[id(norm)] = helper.make_node(
            "ShiftMixTransition",
            inputs,
            outputs,
            name=f"shift_mix.{position}",
            domain=_MS,
            epsilon=_attributes(norm)["epsilon"],
            block_length=block_length,
        )
    if finish is not None or sum(len(node.input) == 6 for node in fused.values()) != len(mixes):
        raise unexpected(mixes[-1].output[0])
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


def _graph_files(package, config):
    """The target and the drafter graph of a package that has one of each, which every runtime profile uses.

    The other graphs that the runtime can select, such as those of a context tier, are in the package too.
    """
    models = [config["model"], *(p.get("overlay", {}).get("model", {}) for p in config.get("runtime_profiles", []))]
    target, drafter, embedding = (
        {(package / m[name]["filename"]).resolve() for m in models if m.get(name, {}).get("filename")}
        for name in ("decoder", "dflash2", "embedding")
    )
    others = {p.resolve() for p in package.rglob("*.onnx")} - drafter - embedding
    if len(target) != 1 or others != target or len(drafter) != 1:
        raise ValueError("the fused kernels need a package with one target graph and a DFlash2 drafter")
    return target.pop(), drafter.pop()


def _unbind_pooled_weights(manifest, session, names):
    """Makes a graph load weights that no longer equal those of the pool from its own file."""
    if not manifest.is_file():
        return
    lines = manifest.read_text(encoding="utf-8").splitlines()
    kept = [line for line in lines if line.split()[:2] != ["session", session] or line.split()[2] not in names]
    if kept != lines:
        write_text_replacing(manifest, "\n".join(kept) + "\n")


_DISABLED_PIPELINE_DEVICES = {"", "off", "none", "single"}


def _reject_split_pipeline_devices(config):
    """Rejects configs whose pipeline_devices would split the target across GPUs at load time."""
    models = [
        ("base config", config["model"]),
        *(
            (f"runtime profile {p.get('id', '?')!r}", p.get("overlay", {}).get("model", {}))
            for p in config.get("runtime_profiles", [])
        ),
    ]
    for source, model_sec in models:
        for key in ("qwen4_graph", "qwen38_graph"):
            section = model_sec.get(key)
            if not isinstance(section, dict) or "pipeline_devices" not in section:
                continue
            spec = section["pipeline_devices"]
            if spec is None:
                continue
            if not isinstance(spec, str) or spec.strip().lower() not in _DISABLED_PIPELINE_DEVICES:
                raise ValueError(
                    f"{source} sets {key}.pipeline_devices={spec!r}; "
                    "the engine cannot defer state updates on a split target"
                )


def _weight_pool_manifests(package, config):
    """Returns configured weights_pool manifest paths (or weights_pool.txt if none is configured)."""
    root = package.resolve()
    models = [config["model"], *(p.get("overlay", {}).get("model", {}) for p in config.get("runtime_profiles", []))]
    manifests = []
    for model_sec in models:
        for key in ("qwen4_graph", "qwen38_graph"):
            section = model_sec.get(key)
            prefill = section.get("prefill") if isinstance(section, dict) else None
            name = prefill.get("weights_pool") if isinstance(prefill, dict) else None
            if isinstance(name, str) and name.strip():
                path = (root / name.strip()).resolve()
                if not path.is_relative_to(root):
                    raise ValueError(f"weights_pool path escapes package directory: {name!r}")
                if path not in manifests:
                    manifests.append(path)
    if not manifests:
        default_manifest = root / "weights_pool.txt"
        if default_manifest.is_file():
            manifests.append(default_manifest)
    return manifests


def apply_fused_kernels(package, config, quantize=None, full_attention_interval=4, moments=None):
    """Rewrites the package in place, and its config, for the fused CUDA kernels. Weight files are only added.

    With quantize, and optionally moments, the dense projections that tolerate it also become INT4 (see
    requantize_dense_projections).

    Raises ValueError when a part of the package does not have the expected form, so that the result is never half fused.
    """
    package = Path(package)
    _reject_split_pipeline_devices(config)
    manifests = _weight_pool_manifests(package, config)
    target, drafter = _graph_files(package, config)
    rows = config["model"]["dflash2"]["block_size"]
    counts = {}
    weights = _Weights(target.parent, package_root=package)
    model = onnx.load(target, load_external_data=False)
    if quantize is not None:
        counts["INT4 dense projections"] = requantize_dense_projections(
            model, weights, quantize, full_attention_interval, moments
        )
    order_decay_before_beta(model, weights)
    counts["fused mixers"] = fuse_gated_delta_net_mixer(model, base_dir=target.parent)
    if not any(i.name == TREE_INPUT for i in model.graph.input):
        counts["active verify rows"] = use_active_verify_rows(model)
    counts["deferred mixers"] = defer_state_updates(model, rows)
    if any(_has_nvfp4_experts(node) for node in model.graph.node):
        counts["shared experts"] = fuse_shared_experts(model)
    order_gate_projections(model)
    order_attention_projections(model)
    counts["n-gram embeddings"] = fuse_engram_injection(model)
    skipped_pooled = set()
    if quantize is not None:
        pooled_names = _pooled_weight_names(model.graph, weights, manifests, package)
        counts["separated projections"] = 0
        while separated := separate_split_projections(model, weights, pooled_names, skipped_pooled):
            counts["separated projections"] += separated

    draft_weights = _Weights(drafter.parent, package_root=package)
    draft_model = onnx.load(drafter, load_external_data=False)
    counts["draft heads"] = shrink_draft_head(draft_model, draft_weights)
    counts["draft transitions"] = fuse_draft_transitions(draft_model, rows, weights=draft_weights)
    counts["draft scores"] = fuse_draft_scores(draft_model)
    if missing := [
        name
        for name, count in counts.items()
        if count == 0 and not (name == "separated projections" and skipped_pooled)
    ]:
        raise ValueError(f"the package has no {', '.join(missing)}; is it a Qwen4 package without fused kernels?")

    weights.save(model.graph, target.parent, "fused_target.data")
    _replace_model(model, target)
    draft_weights.save(draft_model.graph, drafter.parent, "fused_drafter.data")
    _replace_model(draft_model, drafter)
    for manifest in manifests:
        if manifest.is_file():
            weights.update_pool(model.graph, manifest, package)
        _unbind_pooled_weights(manifest, "dflash2", draft_weights.new)

    options = FUSED_SESSION_OPTIONS if quantize is None else {**FUSED_SESSION_OPTIONS, **INT4_SESSION_OPTIONS}
    config["model"]["decoder"]["session_options"].update(options)
    return counts
