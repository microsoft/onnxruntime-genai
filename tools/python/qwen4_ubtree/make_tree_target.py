"""Migrates a Qwen4 chain target graph that was exported before ``build_package.py --tree-budget`` to tree verification.

New packages do not need this: the exporter emits the tree inputs and capture rows itself
(``graph_builder.build_target_model_proto(tree_verify=True)``). This tool gives an already exported graph the same
contract. The graph gains an int32 input ``tree_parent_ids`` of shape ``[total_tokens]`` (``batch * sequence_length``)
that feeds

- every ``GatedDeltaNet`` (input 13): per-row recurrent states follow the parent rows;
- every ``CausalConvWithState`` (input 4): the GDN convolutions and the dilated PLE convolution read ancestor rows;
- every QSA ``PackedSparseAttentionIndexer`` (input 22, plus the flattened ``position_ids`` at input 11): each row
  selects as the linear sequence along its ancestor path and emits the cache rows of the path tokens.

``DynamicSparseAttention`` needs nothing: it attends to the indexer's selected cache rows and rotates with
``position_ids`` (``committed length + depth`` for tree rows). A linear run passes -2 for every row. Compact capture
rows stay in row order, so the runtime commits an accepted root-to-leaf path by compacting the rows into path order and
replaying them (see the Qwen4 plane tree commit). The graph verifies, captures and scores ``tree budget + 1`` rows.

The graph keeps its external-data references, so the new file can live next to a hard link of the original data file.

  python make_tree_target.py --source <pkg>/model_int8kv.onnx --out <new pkg>/model_int8kv.onnx --tree-budget 7
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import onnx_ir as ir

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "qwen4"))

from tree_package import HIDDEN_STATES, MAX_TREE_BUDGET, MIN_TREE_BUDGET, TREE_INPUT, TREE_POSITIONS

# The inputs a tree target sets: the tree parents, last, and the flattened positions of the indexer.
TREE_INPUTS = {"GatedDeltaNet": (13,), "CausalConvWithState": (4,), "PackedSparseAttentionIndexer": (11, 22)}


def _attribute(node: ir.Node, name: str, default=None):
    attribute = node.attributes.get(name)
    return default if attribute is None else attribute.value


def _capture_nodes(graph: ir.Graph) -> list[ir.Node]:
    return [node for node in graph if _attribute(node, "state_update_capacity", 0) > 0]


def _lm_head_start(graph: ir.Graph) -> ir.Value:
    """The start of the Slice that gives the LM head the last rows of the hidden states: minus the verify rows."""
    starts = [node.inputs[1] for node in graph if node.op_type == "Slice" and node.inputs[0].name == HIDDEN_STATES]
    if len(starts) != 1 or not starts[0].is_initializer() or len(starts[0].uses()) != 1:
        raise ValueError(f"target needs one Slice of {HIDDEN_STATES} for its LM head, with a constant start of its own")
    return starts[0]


def check_chain_target(graph: ir.Graph) -> int:
    """Rejects a graph that is not a folded Qwen4 chain target with compact captures; returns its capture rows."""
    inputs = {value.name: value for value in graph.inputs}
    if TREE_INPUT in inputs:
        raise ValueError(f"{TREE_INPUT} already present: the target verifies trees")
    if "position_ids" not in inputs:
        raise ValueError("target has no position_ids input")
    for name, value in inputs.items():
        if name.endswith((".index_key", ".index_buffer")) and value.dtype != ir.DataType.FLOAT:
            raise ValueError(f"{name}: tree verification re-pools float32 QSA index caches only")
    counts = Counter(node.op_type for node in graph)
    for node in graph:
        if node.op_type == "GatedDeltaNetMixer":
            raise ValueError(
                f"{node.name}: the target already has fused GatedDeltaNetMixer nodes; build the source package without "
                "--gdn-mixer and fuse the mixers of the tree package (build_package.py --clean-from ... --fused-kernels)"
            )
        if node.op_type == "PackedSparseAttentionIndexer":
            policy = _attribute(node, "policy_mode", "qsa")
            if policy != "qsa":
                raise ValueError(f"{node.name}: tree verification supports policy_mode 'qsa' only, not {policy!r}")
        for index in TREE_INPUTS.get(node.op_type, ()):
            if index < len(node.inputs) and node.inputs[index] is not None:
                raise ValueError(f"{node.name}: input {index} is already {node.inputs[index].name!r}")
    missing = [op_type for op_type in (*TREE_INPUTS, "SpeculativePrefixCommit") if not counts[op_type]]
    if missing:
        raise ValueError(f"target has no {', '.join(missing)} node: not a folded Qwen4 graph")
    _lm_head_start(graph)
    capacities = {_attribute(node, "state_update_capacity") for node in _capture_nodes(graph)}
    if len(capacities) != 1:
        raise ValueError(f"target needs one compact state_update capacity, found {sorted(capacities)}")
    return capacities.pop()


def set_verify_rows(graph: ir.Graph, old: int, rows: int) -> None:
    """Captures `rows` rows per step instead of `old` (a tree of `rows` rows can accept a path that ends at its last row),
    and sets the LM head and the folded SpeculativePrefixCommit (head_rows) to as many verify rows. The runtime binds one
    next token per verify row, also to a prompt chunk that is longer."""
    for node in graph:
        if node.op_type == "SpeculativePrefixCommit":
            node.attributes.add(ir.AttrInt64("head_rows", rows))
    start = _lm_head_start(graph)
    start.const_value = ir.tensor(np.array([-rows], dtype=np.int64), name=start.name)
    for node in _capture_nodes(graph):
        node.attributes.add(ir.AttrInt64("state_update_capacity", rows))
    for output in graph.outputs:
        if not output.name.startswith("state_update."):
            continue
        dims = list(output.shape)
        if output.name.endswith(".recurrent_capsule"):  # [batch, capacity * transition width]
            width, rest = divmod(int(dims[1]), old)
            if rest:
                raise ValueError(f"{output.name}: {dims[1]} is not a multiple of {old}")
            dims[1] = rows * width
        else:  # [batch, capacity, width]
            if dims[1] != old:
                raise ValueError(f"{output.name}: capture rows {dims[1]} != {old}")
            dims[1] = rows
        output.shape = ir.Shape(dims)


def wire_tree_inputs(graph: ir.Graph) -> Counter:
    parents = ir.Value(name=TREE_INPUT, type=ir.TensorType(ir.DataType.INT32), shape=ir.Shape(["total_tokens"]))
    graph.inputs.append(parents)
    shape = ir.tensor(np.array([-1], dtype=np.int64), name="tree.position_ids_flat_shape")
    flat_shape = ir.Value(name=shape.name, type=ir.TensorType(shape.dtype), shape=shape.shape, const_value=shape)
    graph.register_initializer(flat_shape)
    positions = next(value for value in graph.inputs if value.name == "position_ids")
    flatten = ir.node("Reshape", [positions, flat_shape], name="tree/FlattenPositionIds")
    flatten.outputs[0].name = TREE_POSITIONS
    graph.insert_before(graph[0], flatten)

    counts: Counter = Counter()
    for node in graph:
        if node.op_type not in TREE_INPUTS:
            continue
        *positions_index, parents_index = TREE_INPUTS[node.op_type]
        node.resize_inputs(max(len(node.inputs), parents_index + 1))
        node.replace_input_with(parents_index, parents)
        for index in positions_index:
            node.replace_input_with(index, flatten.outputs[0])
        counts[node.op_type] += 1
    return counts


def migrate(model: ir.Model, tree_budget: int) -> Counter:
    """Gives a chain target the tree contract of the exporter for trees of `tree_budget` drafts."""
    if not MIN_TREE_BUDGET <= tree_budget <= MAX_TREE_BUDGET:
        raise ValueError(f"tree budget {tree_budget} must lie in [{MIN_TREE_BUDGET}, {MAX_TREE_BUDGET}]")
    old = check_chain_target(model.graph)
    counts = wire_tree_inputs(model.graph)
    set_verify_rows(model.graph, old, tree_budget + 1)
    counts["capture_rows"] = f"{old} -> {tree_budget + 1}"
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--tree-budget", type=int, default=MAX_TREE_BUDGET, help="tree nodes per step (verify rows - 1)"
    )
    args = parser.parse_args()
    if args.out.exists() and args.out.samefile(args.source):
        parser.error("--out must not overwrite --source")
    model = ir.load(args.source)
    counts = migrate(model, args.tree_budget)
    ir.save(model, args.out)
    print(dict(counts))


if __name__ == "__main__":
    main()
