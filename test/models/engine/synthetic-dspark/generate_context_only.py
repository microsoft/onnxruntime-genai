# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.  See License.txt in the project root for
# license information.
# --------------------------------------------------------------------------
"""A DFlash 2 drafter graph that accepts steps without a query block (model.dflash2.context_only_steps).

Every request of a step brings CONTEXT_ROWS context rows, and either all of them have a query block or none does. The key
cache holds, at the position of each step's last context row, the sum of all context rows the request has ingested so
far. A query block drafts [anchor token, that sum with this step, K/V length], so its drafts show whether every earlier
step, with or without a query block, ingested its rows.

A CUDA session can capture the graph:
- it writes by position, so the warmup runs that ONNX Runtime adds before a capture do not change its result;
- no node copies between the CPU and the device;
- it uses every input that the drafter binds on the device (ONNX Runtime copies an unused one to the CPU in each run).
"""

from pathlib import Path

import onnx
from onnx import TensorProto, helper

BLOCK = 4  # rows of a query block, and positions of a K/V block
CONTEXT_ROWS = 2


def value(name, data_type, shape):
    return helper.make_tensor_value_info(name, data_type, shape)


def int64s(name, values):
    return helper.make_tensor(name, TensorProto.INT64, [len(values)], values)


def int32(name, number):
    return helper.make_tensor(name, TensorProto.INT32, [], [number])


inputs = [
    value("aux_hidden_states", TensorProto.FLOAT, ["context_rows", 1]),
    value("input_ids", TensorProto.INT64, ["block_rows"]),
    value("qkv_row_map", TensorProto.INT32, ["packed_rows"]),
    value("block_row_index", TensorProto.INT32, ["block_rows"]),
    value("cumulative_sequence_lengths", TensorProto.INT32, ["batch_plus_1"]),
    value("past_sequence_lengths", TensorProto.INT32, ["batch"]),
    value("block_table", TensorProto.INT32, ["batch", "max_blocks"]),
    value("attention_metadata", TensorProto.INT32, [3]),
    value("past_key_values.0.key", TensorProto.FLOAT, ["num_blocks", BLOCK, 1, 1]),
    value("past_key_values.0.value", TensorProto.FLOAT, ["num_blocks", BLOCK, 1, 1]),
]

outputs = [
    value("draft_candidate_ids", TensorProto.INT32, ["query_blocks", BLOCK - 1, 2]),
    value("draft_scores", TensorProto.FLOAT, ["query_blocks", BLOCK - 1, 2, 2]),
    value("present.0.key", TensorProto.FLOAT, ["num_blocks", BLOCK, 1, 1]),
    value("present.0.value", TensorProto.FLOAT, ["num_blocks", BLOCK, 1, 1]),
]

initializers = [
    int64s("minus_one", [-1]),
    int64s("begin", [0]),
    int64s("last", [2**31 - 1]),
    int64s("axis1", [1]),
    int64s("axis2", [2]),
    int64s("axis3", [3]),
    int64s("context_shape", [-1, CONTEXT_ROWS]),
    int64s("block_shape", [-1, BLOCK]),
    int32("zero", 0),
    int32("one", 1),
    int32("last_context_row", CONTEXT_ROWS - 1),
    int32("block", BLOCK),
]


def cache_index(position, name):
    """Nodes for the key-cache index [K/V block, slot, 0, 0] of one position per request."""
    return [
        helper.make_node("Unsqueeze", [position, "axis1"], [f"{name}_position"]),
        helper.make_node("Div", [f"{name}_position", "block"], [f"{name}_column"]),
        helper.make_node("GatherElements", ["block_table", f"{name}_column"], [f"{name}_block"], axis=1),
        helper.make_node("Mod", [f"{name}_position", "block"], [f"{name}_slot"]),
        helper.make_node("Sub", [f"{name}_slot", f"{name}_slot"], [f"{name}_zero"]),
        helper.make_node(
            "Concat",
            [f"{name}_block", f"{name}_slot", f"{name}_zero", f"{name}_zero"],
            [f"{name}_index_i32"],
            axis=1,
        ),
        helper.make_node("Cast", [f"{name}_index_i32"], [f"{name}_index"], to=TensorProto.INT64),
    ]


nodes = [
    # The sum so far. A request's first step reads position 0, which no step writes.
    helper.make_node("Sub", ["past_sequence_lengths", "one"], ["previous_unclamped"]),
    helper.make_node("Max", ["previous_unclamped", "zero"], ["previous"]),
    *cache_index("previous", "read"),
    helper.make_node("GatherND", ["past_key_values.0.key", "read_index"], ["sum_before"]),
    helper.make_node("Reshape", ["aux_hidden_states", "context_shape"], ["context"]),
    helper.make_node("ReduceSum", ["context", "axis1"], ["step_sum"], keepdims=0),
    helper.make_node("Add", ["sum_before", "step_sum"], ["sum_after"]),
    helper.make_node("Add", ["past_sequence_lengths", "last_context_row"], ["current"]),
    *cache_index("current", "write"),
    helper.make_node("ScatterND", ["past_key_values.0.key", "write_index", "sum_after"], ["present.0.key"]),
    helper.make_node("Identity", ["past_key_values.0.value"], ["present.0.value"]),
    helper.make_node("Slice", ["cumulative_sequence_lengths", "begin", "minus_one"], ["row_begin"]),
    helper.make_node("Slice", ["cumulative_sequence_lengths", "axis1", "last"], ["row_end"]),
    helper.make_node("Sub", ["row_end", "row_begin"], ["row_count"]),
    helper.make_node("Add", ["past_sequence_lengths", "row_count"], ["kv_length"]),
    # The request of each query block, from its first row in the concatenated [block rows; context rows].
    helper.make_node("Gather", ["qkv_row_map", "block_row_index"], ["block_rows"], axis=0),
    helper.make_node("Reshape", ["block_rows", "block_shape"], ["blocks"]),
    helper.make_node("Slice", ["blocks", "begin", "axis1", "axis1"], ["block_begin"]),
    helper.make_node("Div", ["block_begin", "block"], ["request"]),
    helper.make_node("Reshape", ["input_ids", "block_shape"], ["block_ids"]),
    helper.make_node("Slice", ["block_ids", "begin", "axis1", "axis1"], ["anchor_i64"]),
    helper.make_node("Cast", ["anchor_i64"], ["anchor"], to=TensorProto.INT32),
    helper.make_node("Gather", ["sum_after", "request"], ["block_sum"], axis=0),
    helper.make_node("Cast", ["block_sum"], ["block_sum_i32"], to=TensorProto.INT32),
    helper.make_node("Gather", ["kv_length", "request"], ["block_kv_length"], axis=0),
    helper.make_node("Concat", ["anchor", "block_sum_i32", "block_kv_length"], ["drafts"], axis=1),
    # Two candidates per draft with equal scores: the greedy walk takes the first one.
    helper.make_node("Unsqueeze", ["drafts", "axis2"], ["candidate"]),
    helper.make_node("Sub", ["candidate", "candidate"], ["other_candidate"]),
    helper.make_node("Concat", ["candidate", "other_candidate"], ["draft_candidate_ids"], axis=2),
    helper.make_node("Sub", ["draft_candidate_ids", "draft_candidate_ids"], ["zero_candidates"]),
    helper.make_node("Cast", ["zero_candidates"], ["zero_scores"], to=TensorProto.FLOAT),
    helper.make_node("Unsqueeze", ["zero_scores", "axis3"], ["score_row"]),
    helper.make_node("Concat", ["score_row", "score_row"], ["draft_scores"], axis=3),
]

graph = helper.make_graph(nodes, "synthetic-dflash2-context-only", inputs, outputs, initializers)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
model.ir_version = 8
onnx.checker.check_model(model)
onnx.save(model, Path(__file__).with_name("dflash2_context_only.onnx"))
