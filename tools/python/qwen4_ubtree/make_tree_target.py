"""Adds speculative-tree verification to a Qwen4 qwen4_graph target graph.

The graph gains an int32 input ``tree_parent_ids`` of shape ``[total_tokens]`` (``batch * sequence_length``) that feeds

- every ``GatedDeltaNet`` (input 13): per-row recurrent states follow the parent rows;
- every ``CausalConvWithState`` (input 4): the GDN convolutions and the dilated PLE convolution read ancestor rows;
- every QSA ``PackedSparseAttentionIndexer`` (input 22, plus the flattened ``position_ids`` at input 11): each row
  selects as the linear sequence along its ancestor path and emits the cache rows of the path tokens.

``DynamicSparseAttention`` needs nothing: it attends to the indexer's selected cache rows and rotates with
``position_ids`` (``committed length + depth`` for tree rows). A linear run passes -2 for every row. Compact capture
rows stay in row order, so the runtime commits an accepted root-to-leaf path by compacting the rows into path order and
replaying them (see the Qwen4 plane tree commit).

The graph keeps its external-data references, so the new file can live next to a hard link of the original data file.

  python make_tree_target.py --source <pkg>/model_int8kv.onnx --out <new pkg>/model_int8kv_tree.onnx
"""

from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

TREE_INPUT = "tree_parent_ids"
FLAT_POSITIONS = "tree.position_ids_flat"


# The folded SpeculativePrefixCommit serves 3..8 verify rows, so a tree has 2..7 nodes besides its root.
MIN_CAPTURE_CAPACITY = 3
MAX_CAPTURE_CAPACITY = 8
MIN_TREE_BUDGET = MIN_CAPTURE_CAPACITY - 1
MAX_TREE_BUDGET = MAX_CAPTURE_CAPACITY - 1


def set_capture_capacity(model: onnx.ModelProto, capacity: int) -> int:
    """Captures `capacity` rows per step (a tree of `capacity` rows can accept a path that ends at its last row) and
    sets the folded SpeculativePrefixCommit to as many verify rows (head_rows)."""
    if not MIN_CAPTURE_CAPACITY <= capacity <= MAX_CAPTURE_CAPACITY:
        raise ValueError(f"capture capacity {capacity} must lie in [{MIN_CAPTURE_CAPACITY}, {MAX_CAPTURE_CAPACITY}]")
    graph = model.graph
    for node in graph.node:
        if node.op_type != "SpeculativePrefixCommit":
            continue
        head_rows = next((a for a in node.attribute if a.name == "head_rows"), None)
        if head_rows is None:
            node.attribute.append(helper.make_attribute("head_rows", capacity))
        else:
            head_rows.i = capacity
    old = None
    for node in graph.node:
        for attribute in node.attribute:
            if attribute.name == "state_update_capacity" and attribute.i > 0:
                if old is not None and attribute.i != old:
                    raise ValueError("mixed state_update_capacity values")
                old = attribute.i
                attribute.i = capacity
    if old is None:
        raise ValueError("target has no compact state_update capture")
    for output in graph.output:
        if not output.name.startswith("state_update."):
            continue
        dims = output.type.tensor_type.shape.dim
        if output.name.endswith(".recurrent_capsule"):  # [batch, capacity * transition width]
            width, rest = divmod(dims[1].dim_value, old)
            if rest:
                raise ValueError(f"{output.name}: {dims[1].dim_value} is not a multiple of {old}")
            dims[1].dim_value = capacity * width
        else:  # [batch, capacity, width]
            if dims[1].dim_value != old:
                raise ValueError(f"{output.name}: capture rows {dims[1].dim_value} != {old}")
            dims[1].dim_value = capacity
    return old


def patch(model: onnx.ModelProto) -> Counter:
    graph = model.graph
    if any(i.name == TREE_INPUT for i in graph.input):
        raise ValueError(f"{TREE_INPUT} already present")
    if not any(i.name == "position_ids" for i in graph.input):
        raise ValueError("target has no position_ids input")
    graph.input.append(helper.make_tensor_value_info(TREE_INPUT, TensorProto.INT32, ["total_tokens"]))
    shape_name = "tree.position_ids_flat_shape"
    graph.initializer.append(numpy_helper.from_array(np.array([-1], dtype=np.int64), shape_name))
    graph.node.insert(
        0, helper.make_node("Reshape", ["position_ids", shape_name], [FLAT_POSITIONS], name="tree/FlattenPositionIds")
    )

    counts: Counter = Counter()

    def set_inputs(node: onnx.NodeProto, size: int, assignments: dict[int, str]) -> None:
        inputs = list(node.input) + [""] * max(0, size - len(node.input))
        for index, name in assignments.items():
            if inputs[index] not in ("", name):
                raise ValueError(f"{node.name}: input {index} is already {inputs[index]!r}")
            inputs[index] = name
        del node.input[:]
        node.input.extend(inputs)

    for node in graph.node:
        if node.domain != "com.microsoft":
            continue
        if node.op_type == "GatedDeltaNetMixer":
            raise ValueError(
                f"{node.name}: the fused GatedDeltaNetMixer takes no tree parents and would verify siblings as a "
                "chain; build the source package without --gdn-mixer"
            )
        if node.op_type == "GatedDeltaNet":
            set_inputs(node, 14, {13: TREE_INPUT})
        elif node.op_type == "CausalConvWithState":
            set_inputs(node, 5, {4: TREE_INPUT})
        elif node.op_type == "PackedSparseAttentionIndexer":
            policy = next((helper.get_attribute_value(a) for a in node.attribute if a.name == "policy_mode"), b"qsa")
            if policy not in (b"qsa", "qsa"):
                raise ValueError(f"{node.name}: tree verification supports policy_mode 'qsa' only")
            set_inputs(node, 23, {11: FLAT_POSITIONS, 22: TREE_INPUT})
        else:
            continue
        counts[node.op_type] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--capture-capacity",
        type=int,
        default=8,
        help="compact capture rows per step (= tree rows, so any accepted path can be replayed)",
    )
    args = parser.parse_args()
    model = onnx.load(args.source, load_external_data=False)
    counts = patch(model)
    old_capacity = set_capture_capacity(model, args.capture_capacity)
    counts["capture_capacity"] = f"{old_capacity}->{args.capture_capacity}"
    onnx.save(model, args.out)
    print(dict(counts))


if __name__ == "__main__":
    main()
