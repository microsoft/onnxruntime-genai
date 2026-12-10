#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Add per-row greedy token IDs or top-1 probabilities without rewriting weights."""

import argparse
from pathlib import Path

import onnx
from onnx import TensorProto, helper


def load_graph_for_edit(source: Path, destination: Path):
    if source.resolve().parent != destination.resolve().parent:
        raise ValueError("Write the graph alongside its source so relative external data paths remain valid.")
    if destination.exists():
        raise FileExistsError(destination)

    return onnx.load(source, load_external_data=False)


def add_greedy_output(source: Path, destination: Path, logits_name: str) -> None:
    model = load_graph_for_edit(source, destination)
    graph = model.graph
    logits = next((output for output in graph.output if output.name == logits_name), None)
    if logits is None:
        raise ValueError(f"No graph output named {logits_name!r}.")
    shape = logits.type.tensor_type.shape.dim
    if len(shape) != 3 or shape[-1].dim_value < 1:
        raise ValueError("Expected logits with shape [batch, sequence, vocabulary] and a fixed vocabulary.")
    vocab = shape[-1].dim_value
    occupied = {name for node in graph.node for name in (*node.input, *node.output)}
    occupied.update(tensor.name for tensor in graph.initializer)
    occupied.update(value.name for value in (*graph.input, *graph.output, *graph.value_info))
    if "next_tokens" in occupied or any(name.startswith("oga_greedy_") for name in occupied):
        raise ValueError("The graph already uses one of the reserved greedy output names.")

    def initializer(name, dimensions, values):
        graph.initializer.append(helper.make_tensor(name, TensorProto.INT64, dimensions, values))

    def node(op, inputs, output, **attrs):
        graph.node.append(helper.make_node(op, inputs, [output], name=output, **attrs))

    # HIP's ArgMax parallelizes over rows, not over the reduction axis.
    # Split wide vocabularies into groups to expose more parallel work.
    opset = next(op.version for op in model.opset_import if op.domain == "")
    chunk = 256
    if opset >= 18 and vocab > chunk and vocab % chunk == 0:
        groups = vocab // chunk
        initializer("oga_greedy_shape", [4], [0, 0, groups, chunk])
        initializer("oga_greedy_axis", [1], [-1])
        initializer("oga_greedy_offsets", [groups], list(range(0, vocab, chunk)))
        node("Reshape", [logits_name, "oga_greedy_shape"], "oga_greedy_chunks")
        node("ArgMax", ["oga_greedy_chunks"], "oga_greedy_local", axis=-1, keepdims=0)
        node("ReduceMax", ["oga_greedy_chunks", "oga_greedy_axis"], "oga_greedy_scores", keepdims=0)
        node("Add", ["oga_greedy_local", "oga_greedy_offsets"], "oga_greedy_global")
        node("ArgMax", ["oga_greedy_scores"], "oga_greedy_group", axis=-1, keepdims=1)
        node("GatherElements", ["oga_greedy_global", "oga_greedy_group"], "next_tokens", axis=2)
    else:
        node("ArgMax", [logits_name], "next_tokens", axis=-1, keepdims=1)

    output = graph.output.add()
    output.name = "next_tokens"
    output.type.tensor_type.elem_type = TensorProto.INT64
    for dim in shape[:2]:
        output.type.tensor_type.shape.dim.add().CopyFrom(dim)
    output.type.tensor_type.shape.dim.add().dim_value = 1
    onnx.save(model, destination)


def add_greedy_probability(source: Path, destination: Path, logits_name: str, tokens_name: str = "next_tokens") -> None:
    model = load_graph_for_edit(source, destination)
    graph = model.graph
    tokens = next((output for output in graph.output if output.name == tokens_name), None)
    if tokens is None or len(tokens.type.tensor_type.shape.dim) != 3:
        raise ValueError(f"Expected a per-row greedy token output named {tokens_name!r}.")
    opset = next(op.version for op in model.opset_import if op.domain == "")
    if opset < 18:
        raise ValueError("Adding the probability output requires ONNX opset 18 or newer.")
    occupied = {name for node in graph.node for name in (*node.input, *node.output)}
    occupied.update(tensor.name for tensor in graph.initializer)
    occupied.update(value.name for value in (*graph.input, *graph.output, *graph.value_info))
    if logits_name not in occupied:
        raise ValueError(f"No graph value named {logits_name!r}.")
    if "next_token_probability" in occupied or any(name.startswith("oga_confidence_") for name in occupied):
        raise ValueError("The graph already uses one of the reserved probability output names.")

    def node(op, inputs, output, **attrs):
        graph.node.append(helper.make_node(op, inputs, [output], name=output, **attrs))

    axes = "oga_confidence_axes"
    graph.initializer.append(helper.make_tensor(axes, TensorProto.INT64, [1], [-1]))
    # Softmax at the maximum is 1 / sum(exp(logit - max)). Compute it in fp32
    # without transferring or publishing a full-vocabulary softmax.
    node("Cast", [logits_name], "oga_confidence_logits", to=TensorProto.FLOAT)
    node("ReduceMax", ["oga_confidence_logits", axes], "oga_confidence_max", keepdims=1)
    node("Sub", ["oga_confidence_logits", "oga_confidence_max"], "oga_confidence_shifted")
    node("Exp", ["oga_confidence_shifted"], "oga_confidence_exp")
    node("ReduceSum", ["oga_confidence_exp", axes], "oga_confidence_sum", keepdims=1)
    node("Reciprocal", ["oga_confidence_sum"], "next_token_probability")
    output = graph.output.add()
    output.CopyFrom(tokens)
    output.name = "next_token_probability"
    output.type.tensor_type.elem_type = TensorProto.FLOAT
    onnx.save(model, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--logits-name", default="logits")
    parser.add_argument("--probability-only", action="store_true", help="Add confidence to a graph that already exports greedy IDs.")
    parser.add_argument("--tokens-name", default="next_tokens", help="Existing greedy ID output for --probability-only.")
    args = parser.parse_args()
    if args.probability_only:
        add_greedy_probability(args.source, args.destination, args.logits_name, args.tokens_name)
    else:
        add_greedy_output(args.source, args.destination, args.logits_name)
