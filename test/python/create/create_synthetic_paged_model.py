# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.  See License.txt in the project root for
# license information.
# --------------------------------------------------------------------------
"""Create deterministic paged models used by the Engine tests.

The graph writes packed tokens through the supplied block table and emits FP16
logits for:

    (first_prompt_token + current_token + current_length) % vocab_size
"""

import argparse
import json
import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

VOCAB_SIZE = 64
NUM_LAYERS = 6
PAGED_LAYERS = [1, 4]
BLOCK_SIZE = 4
NUM_BLOCKS = 128
MAX_BATCH_SIZE = 8
CONTEXT_LENGTH = 128
EOS_TOKEN_ID = 1
# The write layer always keeps one KV head. head_layout controls the passthrough layer:
#   uniform:  one head, like the write layer
#   mixed:    PASSTHROUGH_HEADS heads declared in the cache shape
#   symbolic: a named head dimension, so the model configuration decides its size
# Layers of one paged_kv state group must share a geometry, so the mixed layouts omit state_groups and make every
# layer of a two-layer model paged.
PASSTHROUGH_HEADS = 2
HEAD_LAYOUTS = ("uniform", "mixed", "symbolic")


def _layers(head_layout):
    """Returns (num_hidden_layers, [write layer, passthrough layer])."""
    return (NUM_LAYERS, PAGED_LAYERS) if head_layout == "uniform" else (2, [0, 1])


def _heads(layer, head_layout):
    if layer != _layers(head_layout)[1][1] or head_layout == "uniform":
        return 1
    return PASSTHROUGH_HEADS if head_layout == "mixed" else "kv_heads"


def _const(name, array):
    tensor = numpy_helper.from_array(np.asarray(array))
    tensor.name = name
    return tensor


def _decoder_graph(
    logits_per_token=False,
    scale_caches=False,
    selected_logits=False,
    num_blocks=NUM_BLOCKS,
    head_layout="uniform",
    scale_head_dim=None,
):
    i64 = lambda v: np.asarray(v, dtype=np.int64)  # noqa: E731
    _, paged_layers = _layers(head_layout)
    write_layer, passthrough_layer = paged_layers
    initializers = [
        _const("c0", i64(0)),
        _const("c1", i64(1)),
        _const("cB", i64(BLOCK_SIZE)),
        _const("cV", i64(VOCAB_SIZE)),
        _const("axis0", i64([0])),
        _const("axis1", i64([1])),
        _const("start1", i64([1])),
        _const("end_all", i64([np.iinfo(np.int64).max])),
        _const("flat", i64([-1])),
        _const("cache_shape", i64([num_blocks, BLOCK_SIZE, 1, 1])),
        _const("vocab_range", np.arange(VOCAB_SIZE, dtype=np.int64).reshape(1, VOCAB_SIZE)),
    ]

    nodes = []

    def node(op_type, inputs, outputs, **attrs):
        nodes.append(helper.make_node(op_type, inputs, outputs, **attrs))

    # Derive each packed token's request row from the cumulative boundaries.
    node("Shape", ["input_ids"], ["ids_shape"])
    node("Squeeze", ["ids_shape"], ["num_tokens"])
    node("Range", ["c0", "num_tokens", "c1"], ["token_index"])
    node("Slice", ["cumulative_sequence_lengths", "start1", "end_all", "axis0"], ["boundaries_i32"])
    node("Cast", ["boundaries_i32"], ["boundaries"], to=TensorProto.INT64)
    node("Unsqueeze", ["token_index", "axis1"], ["token_index_col"])
    node("Unsqueeze", ["boundaries", "axis0"], ["boundaries_row"])
    node("GreaterOrEqual", ["token_index_col", "boundaries_row"], ["at_or_past"])
    node("Cast", ["at_or_past"], ["at_or_past_i64"], to=TensorProto.INT64)
    node("ReduceSum", ["at_or_past_i64", "axis1"], ["row_id"], keepdims=0)

    # Compute the token's absolute position within its request.
    node("Cast", ["cumulative_sequence_lengths"], ["cum_i64"], to=TensorProto.INT64)
    node("Gather", ["cum_i64", "row_id"], ["row_start"], axis=0)
    node("Sub", ["token_index", "row_start"], ["offset_in_row"])
    node("Cast", ["past_sequence_lengths"], ["past_i64"], to=TensorProto.INT64)
    node("Gather", ["past_i64", "row_id"], ["past_of_row"], axis=0)
    node("Add", ["past_of_row", "offset_in_row"], ["pos"])

    # Map each request position to its physical cache slot.
    node("Div", ["pos", "cB"], ["block_col"])
    node("Mul", ["block_col", "cB"], ["block_col_base"])
    node("Sub", ["pos", "block_col_base"], ["slot_in_block"])
    node("Cast", ["block_table"], ["block_table_i64"], to=TensorProto.INT64)
    node("Unsqueeze", ["row_id", "axis1"], ["row_id_col"])
    node("Unsqueeze", ["block_col", "axis1"], ["block_col_col"])
    node("Concat", ["row_id_col", "block_col_col"], ["block_gather_index"], axis=1)
    node("GatherND", ["block_table_i64", "block_gather_index"], ["block_id"])
    node("Mul", ["block_id", "cB"], ["block_base"])
    node("Add", ["block_base", "slot_in_block"], ["phys"])

    # Write tokens to the key and value caches.
    node("Cast", ["input_ids"], ["token_f"], to=TensorProto.FLOAT)
    node("Cast", ["input_ids"], ["hidden_values"], to=TensorProto.FLOAT16)
    node("Unsqueeze", ["hidden_values", "axis1"], ["hidden_states"])
    node("Reshape", [f"past_key_values.{write_layer}.key", "flat"], ["past_key_flat"])
    node("Reshape", [f"past_key_values.{write_layer}.value", "flat"], ["past_value_flat"])
    node("Unsqueeze", ["phys", "axis1"], ["scatter_index"])
    node("ScatterND", ["past_key_flat", "scatter_index", "token_f"], ["present_key_flat"])
    node("ScatterND", ["past_value_flat", "scatter_index", "token_f"], ["present_value_flat"])
    node("Reshape", ["present_key_flat", "cache_shape"], [f"present.{write_layer}.key"])
    node("Reshape", ["present_value_flat", "cache_shape"], [f"present.{write_layer}.value"])
    node("Identity", [f"past_key_values.{passthrough_layer}.key"], [f"present.{passthrough_layer}.key"])
    node("Identity", [f"past_key_values.{passthrough_layer}.value"], [f"present.{passthrough_layer}.value"])

    # Read the request's first token and the current token through the cache.
    node("Gather", ["block_table_i64", "c0"], ["first_block_id"], axis=1)
    node("Mul", ["first_block_id", "cB"], ["first_slot_per_row"])
    node("Gather", ["first_slot_per_row", "row_id"], ["first_slot"], axis=0)
    node("Gather", ["present_key_flat", "first_slot"], ["first_key"], axis=0)
    node("Gather", ["present_value_flat", "phys"], ["cur_value"], axis=0)

    node("Add", ["pos", "c1"], ["current_length"])
    node("Cast", ["current_length"], ["current_length_f"], to=TensorProto.FLOAT)
    node("Add", ["first_key", "cur_value"], ["first_plus_cur"])
    node("Add", ["first_plus_cur", "current_length_f"], ["score_f"])
    node("Cast", ["score_f"], ["score"], to=TensorProto.INT64)
    node("Div", ["score", "cV"], ["score_div"])
    node("Mul", ["score_div", "cV"], ["score_floor"])
    node("Sub", ["score", "score_floor"], ["next_token"])

    node("Unsqueeze", ["next_token", "axis1"], ["next_token_col"])
    node("Equal", ["next_token_col", "vocab_range"], ["is_next_per_token"])

    if selected_logits:
        # Emit only the packed rows named by the Engine-supplied logits_indices.
        node("Gather", ["is_next_per_token", "logits_indices"], ["is_next_selected"], axis=0)
        node("Cast", ["is_next_selected"], ["logits"], to=TensorProto.FLOAT16)
        logits_shape = ["num_logits", VOCAB_SIZE]
    elif logits_per_token:
        node("Cast", ["is_next_per_token"], ["logits"], to=TensorProto.FLOAT16)
        logits_shape = ["num_tokens", VOCAB_SIZE]
    else:
        # Select each request's final packed token so the Engine exercises its
        # [batch_size, vocab_size] output allocation and row mapping. Each boundary
        # is an exclusive end offset, so subtracting one gives the final token index.
        node("Sub", ["boundaries", "c1"], ["last_token_index"])
        node("Gather", ["is_next_per_token", "last_token_index"], ["is_next_per_request"], axis=0)
        node("Cast", ["is_next_per_request"], ["logits"], to=TensorProto.FLOAT16)
        logits_shape = ["batch_size", VOCAB_SIZE]

    cache_shape = lambda layer: [num_blocks, BLOCK_SIZE, _heads(layer, head_layout), 1]  # noqa: E731
    inputs = [
        helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["num_tokens"]),
        helper.make_tensor_value_info("cumulative_sequence_lengths", TensorProto.INT32, ["batch_plus_1"]),
        helper.make_tensor_value_info("past_sequence_lengths", TensorProto.INT32, ["batch"]),
        helper.make_tensor_value_info("block_table", TensorProto.INT32, ["batch", "max_blocks"]),
        helper.make_tensor_value_info("attention_metadata", TensorProto.INT32, [3]),
        *[
            helper.make_tensor_value_info(f"past_key_values.{layer}.key", TensorProto.FLOAT, cache_shape(layer))
            for layer in paged_layers
        ],
        *[
            helper.make_tensor_value_info(f"past_key_values.{layer}.value", TensorProto.FLOAT, cache_shape(layer))
            for layer in paged_layers
        ],
    ]
    if selected_logits:
        inputs.append(helper.make_tensor_value_info("logits_indices", TensorProto.INT32, ["num_logits"]))
    outputs = [
        helper.make_tensor_value_info("logits", TensorProto.FLOAT16, logits_shape),
        helper.make_tensor_value_info("hidden_states", TensorProto.FLOAT16, ["num_tokens", 1]),
        *[
            helper.make_tensor_value_info(f"present.{layer}.key", TensorProto.FLOAT, cache_shape(layer))
            for layer in paged_layers
        ],
        *[
            helper.make_tensor_value_info(f"present.{layer}.value", TensorProto.FLOAT, cache_shape(layer))
            for layer in paged_layers
        ],
    ]
    if scale_caches:
        for layer in paged_layers:
            for side in ("key", "value"):
                input_name = f"past_key_values.{layer}.{side}_scale"
                output_name = f"present.{layer}.{side}_scale"
                # scale_head_dim overrides the passthrough layer's scale head dimension to build a mismatch.
                heads = scale_head_dim if scale_head_dim and layer == passthrough_layer else _heads(layer, head_layout)
                shape = [num_blocks, BLOCK_SIZE, heads]
                inputs.append(helper.make_tensor_value_info(input_name, TensorProto.FLOAT16, shape))
                outputs.append(helper.make_tensor_value_info(output_name, TensorProto.FLOAT16, shape))
                node("Identity", [input_name], [output_name])
    return helper.make_graph(nodes, "synthetic_paged_decoder", inputs, outputs, initializer=initializers)


def create_decoder(
    output_dir,
    logits_per_token=False,
    scale_caches=False,
    selected_logits=False,
    num_blocks=NUM_BLOCKS,
    head_layout="uniform",
    scale_head_dim=None,
):
    model = helper.make_model(
        _decoder_graph(logits_per_token, scale_caches, selected_logits, num_blocks, head_layout, scale_head_dim),
        opset_imports=[helper.make_operatorsetid("", 17)],
        ir_version=9,
        producer_name="onnxruntime-genai",
        producer_version="0.0.0",
    )
    onnx.checker.check_model(model)
    path = os.path.join(output_dir, "decoder.onnx")
    onnx.save_model(model, path)


def create_config(
    output_dir,
    scale_caches=False,
    selected_logits=False,
    num_blocks=NUM_BLOCKS,
    max_batch_size=MAX_BATCH_SIZE,
    head_layout="uniform",
):
    config = {
        "model": {
            "type": "decoder",
            "bos_token_id": 0,
            "eos_token_id": EOS_TOKEN_ID,
            "pad_token_id": 0,
            "vocab_size": VOCAB_SIZE,
            "context_length": CONTEXT_LENGTH,
            "decoder": {
                "session_options": {
                    "log_id": "onnxruntime-genai",
                    "provider_options": [],
                },
                "filename": "decoder.onnx",
                "num_attention_heads": 1,
                "num_key_value_heads": PASSTHROUGH_HEADS if head_layout == "symbolic" else 1,
                "head_size": 1,
                "hidden_size": 1,
                "num_hidden_layers": _layers(head_layout)[0],
                "inputs": {
                    "input_ids": "input_ids",
                    "block_table": "block_table",
                    "cumulative_sequence_lengths": "cumulative_sequence_lengths",
                    "past_sequence_lengths": "past_sequence_lengths",
                    "attention_metadata": "attention_metadata",
                    "past_key_names": "past_key_values.%d.key",
                    "past_value_names": "past_key_values.%d.value",
                },
                "outputs": {
                    "logits": "logits",
                    "hidden_states": "hidden_states",
                    "present_key_names": "present.%d.key",
                    "present_value_names": "present.%d.value",
                },
                "state_groups": [
                    {
                        "kind": "paged_kv",
                        "layer_ids": PAGED_LAYERS,
                    }
                ],
            },
        },
        "search": {"max_length": CONTEXT_LENGTH, "do_sample": False},
        "engine": {
            "dynamic_batching": {
                "block_size": BLOCK_SIZE,
                "num_blocks": num_blocks,
                "max_batch_size": max_batch_size,
            },
        },
    }
    if head_layout != "uniform":
        del config["model"]["decoder"]["state_groups"]
    if scale_caches:
        decoder = config["model"]["decoder"]
        for side in ("key", "value"):
            decoder["inputs"][f"past_{side}_scale_names"] = f"past_key_values.%d.{side}_scale"
            decoder["outputs"][f"present_{side}_scale_names"] = f"present.%d.{side}_scale"
    if selected_logits:
        config["model"]["decoder"]["inputs"]["logits_indices"] = "logits_indices"
    path = os.path.join(output_dir, "genai_config.json")
    with open(path, "w") as f:
        json.dump(config, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_dir",
        default=os.path.join(os.path.dirname(__file__), "..", "..", "models", "engine", "synthetic-paged"),
    )
    parser.add_argument("--logits_per_token", action="store_true")
    parser.add_argument("--scale_caches", action="store_true")
    parser.add_argument("--selected_logits", action="store_true")
    parser.add_argument("--head_layout", choices=HEAD_LAYOUTS, default="uniform")
    parser.add_argument("--scale_head_dim", type=int, default=None)
    args = parser.parse_args()
    output_dir = os.path.normpath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    create_decoder(
        output_dir,
        args.logits_per_token,
        args.scale_caches,
        args.selected_logits,
        head_layout=args.head_layout,
        scale_head_dim=args.scale_head_dim,
    )
    create_config(output_dir, args.scale_caches, args.selected_logits, head_layout=args.head_layout)


if __name__ == "__main__":
    main()
