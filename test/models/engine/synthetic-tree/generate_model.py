# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.  See License.txt in the project root for
# license information.
# --------------------------------------------------------------------------
"""Generate the paged decoder that runs a draft tree on CPU.

Each packed row caches key = token + 1 and value = (position + 1) * (token + 3) at slot past + row offset, like
PagedAttention. Its next token is a hash of key * value summed over the request's cached rows, the row and its
ancestors: the tree_parent_ids chain for a tree request, every earlier row of the request for a linear one (-2). A
wrong parent, position or cache compaction therefore changes the emitted tokens. So does a request whose rows are neither
all linear (-2) nor a tree (-1 for the root and only for it, a row for the others): all its rows select other tokens.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

BLOCK_SIZE = 4
VOCAB_SIZE = 64
FIRST_TOKEN = 2  # Never emit the BOS/EOS ids 0 and 1.


def value(name, data_type, shape):
    return helper.make_tensor_value_info(name, data_type, shape)


def int64(name, values):
    return numpy_helper.from_array(np.asarray(values, dtype=np.int64), name)


cache_shape = ["num_blocks", BLOCK_SIZE, 1, 1]
inputs = [
    value("input_ids", TensorProto.INT64, ["num_tokens"]),
    value("position_ids", TensorProto.INT64, ["num_tokens"]),
    value("tree_parent_ids", TensorProto.INT32, ["num_tokens"]),
    value("cumulative_sequence_lengths", TensorProto.INT32, ["batch_plus_1"]),
    value("past_sequence_lengths", TensorProto.INT32, ["batch"]),
    value("block_table", TensorProto.INT32, ["batch", "max_blocks"]),
    value("past_key_values.0.key", TensorProto.FLOAT, cache_shape),
    value("past_key_values.0.value", TensorProto.FLOAT, cache_shape),
]
outputs = [
    value("logits", TensorProto.FLOAT16, ["num_tokens", VOCAB_SIZE]),
    value("present.0.key", TensorProto.FLOAT, cache_shape),
    value("present.0.value", TensorProto.FLOAT, cache_shape),
]
initializers = [
    int64("zero", 0),
    int64("one", 1),
    int64("three", 3),
    int64("linear_row", -2),
    int64("root_row", -1),
    int64("block_size", BLOCK_SIZE),
    int64("axis0", [0]),
    int64("axis1", [1]),
    int64("axis2", [2]),
    int64("flat", [-1]),
    int64("row_slots", [0, -1]),
    int64("int64_max", [np.iinfo(np.int64).max]),
    int64("block_slots", np.arange(BLOCK_SIZE)),
    int64("first_token", FIRST_TOKEN),
    int64("token_range", VOCAB_SIZE - FIRST_TOKEN),
    int64("vocab", np.arange(VOCAB_SIZE)[None, :]),
]


def cast(source, output, data_type):
    return helper.make_node("Cast", [source], [output], to=data_type)


nodes = [
    # Request, first row and offset of every packed row.
    helper.make_node("Size", ["input_ids"], ["num_tokens"]),
    helper.make_node("Range", ["zero", "num_tokens", "one"], ["row"]),
    helper.make_node("Unsqueeze", ["row", "axis1"], ["row_col"]),
    cast("cumulative_sequence_lengths", "boundaries", TensorProto.INT64),
    helper.make_node("Slice", ["boundaries", "axis1", "int64_max", "axis0"], ["row_ends"]),
    helper.make_node("GreaterOrEqual", ["row_col", "row_ends"], ["past_end"]),
    cast("past_end", "past_end_i64", TensorProto.INT64),
    helper.make_node("ReduceSum", ["past_end_i64", "axis1"], ["request"], keepdims=0),
    helper.make_node("Gather", ["boundaries", "request"], ["request_start"]),
    helper.make_node("Sub", ["row", "request_start"], ["offset"]),
    # Cache slots of every request in token order, [batch, max_blocks * BLOCK_SIZE].
    cast("block_table", "block_table_i64", TensorProto.INT64),
    helper.make_node("Max", ["block_table_i64", "zero"], ["blocks"]),
    helper.make_node("Unsqueeze", ["blocks", "axis2"], ["blocks_col"]),
    helper.make_node("Mul", ["blocks_col", "block_size"], ["block_starts"]),
    helper.make_node("Add", ["block_starts", "block_slots"], ["slots_3d"]),
    helper.make_node("Reshape", ["slots_3d", "row_slots"], ["slots"]),
    # Write this step's rows.
    cast("past_sequence_lengths", "past", TensorProto.INT64),
    helper.make_node("Gather", ["past", "request"], ["request_past"]),
    helper.make_node("Add", ["request_past", "offset"], ["cache_index"]),
    helper.make_node("Unsqueeze", ["request", "axis1"], ["request_col"]),
    helper.make_node("Unsqueeze", ["cache_index", "axis1"], ["cache_index_col"]),
    helper.make_node("Concat", ["request_col", "cache_index_col"], ["slot_index"], axis=1),
    helper.make_node("GatherND", ["slots", "slot_index"], ["slot"]),
    helper.make_node("Unsqueeze", ["slot", "axis1"], ["slot_col"]),
    helper.make_node("Add", ["input_ids", "one"], ["key"]),
    helper.make_node("Add", ["input_ids", "three"], ["token_factor"]),
    helper.make_node("Add", ["position_ids", "one"], ["position_factor"]),
    helper.make_node("Mul", ["token_factor", "position_factor"], ["value"]),
]
for name in ("key", "value"):
    nodes += [
        cast(name, f"{name}_float", TensorProto.FLOAT),
        helper.make_node("Shape", [f"past_key_values.0.{name}"], [f"{name}_cache_shape"]),
        helper.make_node("Reshape", [f"past_key_values.0.{name}", "flat"], [f"past_{name}"]),
        helper.make_node("ScatterND", [f"past_{name}", "slot_col", f"{name}_float"], [f"present_{name}"]),
        helper.make_node("Reshape", [f"present_{name}", f"{name}_cache_shape"], [f"present.0.{name}"]),
        helper.make_node("Gather", [f"past_{name}", "slots"], [f"cached_{name}_float"]),
        cast(f"cached_{name}_float", f"cached_{name}", TensorProto.INT64),
    ]
nodes += [
    # Committed rows of each request.
    helper.make_node("Mul", ["cached_key", "cached_value"], ["cached_term"]),
    helper.make_node("Shape", ["slots"], ["slots_shape"], start=1),
    helper.make_node("Squeeze", ["slots_shape"], ["num_slots"]),
    helper.make_node("Range", ["zero", "num_slots", "one"], ["slot_position"]),
    helper.make_node("Unsqueeze", ["past", "axis1"], ["past_col"]),
    helper.make_node("Less", ["slot_position", "past_col"], ["committed"]),
    helper.make_node("Where", ["committed", "cached_term", "zero"], ["committed_term"]),
    helper.make_node("ReduceSum", ["committed_term", "axis1"], ["committed_sum"], keepdims=0),
    helper.make_node("Gather", ["committed_sum", "request"], ["past_sum"]),
    # Row and ancestors of this step: the closure of the parent relation, up to 32 rows deep.
    cast("tree_parent_ids", "tree_parent", TensorProto.INT64),
    helper.make_node("Equal", ["tree_parent", "linear_row"], ["is_linear"]),
    helper.make_node("Sub", ["offset", "one"], ["previous_row"]),
    helper.make_node("Where", ["is_linear", "previous_row", "tree_parent"], ["parent"]),
    helper.make_node("GreaterOrEqual", ["parent", "zero"], ["has_parent"]),
    helper.make_node("Add", ["parent", "request_start"], ["packed_parent"]),
    helper.make_node("Unsqueeze", ["packed_parent", "axis1"], ["packed_parent_col"]),
    helper.make_node("Unsqueeze", ["has_parent", "axis1"], ["has_parent_col"]),
    helper.make_node("Equal", ["packed_parent_col", "row"], ["is_parent_row"]),
    helper.make_node("And", ["is_parent_row", "has_parent_col"], ["parent_edge"]),
    helper.make_node("Equal", ["row_col", "row"], ["is_self"]),
    helper.make_node("Or", ["parent_edge", "is_self"], ["reach_bool"]),
    cast("reach_bool", "reach_0", TensorProto.INT64),
]
for i in range(5):
    nodes += [
        helper.make_node("MatMul", [f"reach_{i}", f"reach_{i}"], [f"paths_{i}"]),
        helper.make_node("Min", [f"paths_{i}", "one"], [f"reach_{i + 1}"]),
    ]
nodes += [
    # Requests with inconsistent sentinels; the first row tells whether a request is linear.
    helper.make_node("Gather", ["tree_parent", "request_start"], ["first_parent"]),
    helper.make_node("Equal", ["first_parent", "linear_row"], ["request_is_linear"]),
    helper.make_node("Xor", ["is_linear", "request_is_linear"], ["is_mixed"]),
    helper.make_node("Equal", ["offset", "zero"], ["is_first"]),
    helper.make_node("Equal", ["tree_parent", "root_row"], ["is_root"]),
    helper.make_node("Xor", ["is_first", "is_root"], ["is_misplaced"]),
    helper.make_node("Not", ["request_is_linear"], ["request_is_tree"]),
    helper.make_node("And", ["is_misplaced", "request_is_tree"], ["is_bad_root"]),
    helper.make_node("Or", ["is_mixed", "is_bad_root"], ["is_bad_row"]),
    cast("is_bad_row", "bad_row", TensorProto.INT64),
    helper.make_node("Equal", ["request_col", "request"], ["same_request"]),
    cast("same_request", "same_request_i64", TensorProto.INT64),
    helper.make_node("MatMul", ["same_request_i64", "bad_row"], ["bad_rows"]),
    helper.make_node("Min", ["bad_rows", "one"], ["token_shift"]),
    helper.make_node("Mul", ["key", "value"], ["term"]),
    helper.make_node("MatMul", ["reach_5", "term"], ["step_sum"]),
    helper.make_node("Add", ["past_sum", "step_sum"], ["path_sum"]),
    helper.make_node("Add", ["path_sum", "token_shift"], ["score"]),
    helper.make_node("Mod", ["score", "token_range"], ["score_mod"]),
    helper.make_node("Add", ["score_mod", "first_token"], ["next_token"]),
    helper.make_node("Unsqueeze", ["next_token", "axis1"], ["next_token_col"]),
    helper.make_node("Equal", ["next_token_col", "vocab"], ["is_next_token"]),
    cast("is_next_token", "logits", TensorProto.FLOAT16),
]

model = helper.make_model(
    helper.make_graph(nodes, "synthetic-tree", inputs, outputs, initializers),
    opset_imports=[helper.make_opsetid("", 17)],
    ir_version=9,
)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, Path(__file__).with_name("decoder.onnx"))
