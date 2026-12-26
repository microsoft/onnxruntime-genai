# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License

from pathlib import Path

import numpy as np
import onnx
import onnx_ir as ir
from onnxruntime.quantization.matmul_nbits_quantizer import (
    DefaultWeightOnlyQuantConfig,
    DefaultWeightOnlyQuantizer,
    QuantFormat,
)
from onnxruntime.quantization.onnx_model import ONNXModel


def _was_external_loaded(weight):
    return isinstance(weight, ir.ExternalTensor) and getattr(weight, "raw", None) is not None


def _release_if_loaded_here(weight, was_loaded):
    if isinstance(weight, ir.ExternalTensor) and not was_loaded:
        weight.release()


def _gather_axis(node, weight):
    axis = 0
    for attr in node.attribute:
        if attr.name == "axis":
            axis = attr.i
            break
    rank = len(weight.shape)
    if axis < 0 and rank > 0:
        axis += rank
    return axis


def _quantize_node(quantizer, node, weight, values, repack):
    component = onnx.ModelProto()
    was_loaded = _was_external_loaded(weight)
    try:
        copied = np.array(weight.numpy(), copy=True, order="C")
    finally:
        _release_if_loaded_here(weight, was_loaded)
    materialized = ir.tensor(copied, dtype=weight.dtype, name=weight.name)
    component.graph.initializer.append(ir.serde.serialize_tensor(materialized))
    component.graph.value_info.extend(values[name] for name in node.input if name in values)
    component.graph.node.extend(quantizer.quantize(node, [component.graph]))
    repack(component)
    return component.graph.node, component.graph.initializer[1:]


def _can_chunk_wide_weight(node, weight):
    shape = tuple(weight.shape)
    if len(shape) != 2 or not all(isinstance(dim, int) and dim > 0 for dim in shape):
        return False
    if node.op_type == "Gather" and (_gather_axis(node, weight) != 0 or shape[1] % 2):
        return False
    return True


def _quantize_wide_weight(quantizer, node, weight, values, repack, directory, file_prefix, chunk_bytes):
    # MatMul quantizes independent output columns; Gather quantizes independent embedding rows.
    is_gather = node.op_type == "Gather"
    axis = 0 if is_gather else 1
    was_loaded = _was_external_loaded(weight)
    data = None
    try:
        data = weight.numpy()
        width = data.shape[axis]
        stride = max(2, (chunk_bytes // (2 * max(1, data.nbytes // width))) * 2)

        totals = {}
        for start in range(0, width, stride):
            chunk = np.array(
                data[start : start + stride] if is_gather else data[:, start : start + stride],
                copy=True,
                order="C",
            )
            nodes, packed = _quantize_node(
                quantizer, node, ir.tensor(chunk, dtype=weight.dtype, name=weight.name), values, repack
            )
            for i, proto in enumerate(packed):
                tensor = ir.from_proto(proto)
                if proto.name not in totals:
                    filename = f"{file_prefix}-{i}.data"
                    totals[proto.name] = [filename, [0, *tensor.shape[1:]], tensor.dtype]
                filename, shape, _ = totals[proto.name]
                shape[0] += tensor.shape[0]
                with (Path(directory) / filename).open("ab") as stream:
                    tensor.tofile(stream)
    finally:
        data = None
        _release_if_loaded_here(weight, was_loaded)
    if not is_gather and nodes and nodes[0].op_type == "MatMulNBits":
        next(attribute for attribute in nodes[0].attribute if attribute.name == "N").i = width
    tensors = []
    for name, (filename, shape, dtype) in totals.items():
        length = (Path(directory) / filename).stat().st_size
        tensors.append(
            ir.ExternalTensor(filename, 0, length, dtype, shape=ir.Shape(shape), name=name, base_dir=directory)
        )
    return nodes, tensors


def _unique_initializer_name(base_name, suffix, existing):
    candidate = f"{base_name}.{suffix}"
    index = 1
    while candidate in existing:
        candidate = f"{base_name}.{suffix}_{index}"
        index += 1
    return candidate


def quantize_streamed(model, directory, quant_attrs, repack, *, chunk_bytes=256 << 20):
    """Run ORT's default QOperator quantizer one initializer at a time."""
    graph = model.graph
    initializers = {name: value.const_value for name, value in graph.initializers.items()}
    # Serialize the graph without materializing its dense weights.
    try:
        for name, tensor in initializers.items():
            graph.initializers[name].const_value = ir.ExternalTensor(
                "placeholder.data", 0, tensor.nbytes, tensor.dtype, shape=tensor.shape, name=name
            )
        proto = ir.to_proto(model)
    finally:
        for name, tensor in initializers.items():
            graph.initializers[name].const_value = tensor

    operators = quant_attrs["op_types_to_quantize"]
    excluded = set(quant_attrs["nodes_to_exclude"])
    quantizer = DefaultWeightOnlyQuantizer(
        DefaultWeightOnlyQuantConfig(
            bits=quant_attrs["bits"],
            block_size=quant_attrs["matmul_block_size"],
            is_symmetric=quant_attrs["is_symmetric"],
            accuracy_level=quant_attrs["accuracy_level"],
            quant_format=QuantFormat.QOperator,
            op_types_to_quantize=operators,
        )
    )
    ort_model = ONNXModel(proto)
    ort_model.set_opset_import("com.microsoft", 1)
    if "Gather" in operators:
        for opset in proto.opset_import:
            if opset.domain in ("", "ai.onnx"):
                opset.version = max(opset.version, 21)
        proto.ir_version = max(proto.ir_version, 10)

    values = {value.name: value for value in (*proto.graph.input, *proto.graph.value_info, *proto.graph.output)}
    nodes = list(proto.graph.node)
    used_names = (
        set(initializers)
        | set(values)
        | {name for graph_node in nodes for name in (*graph_node.input, *graph_node.output) if name}
    )
    proto.graph.ClearField("node")
    filename = "packed.data"
    # Cache quantized packed input rewrites per (source initializer, operator layout, gather axis) so
    # incompatible layouts (e.g. Gather vs MatMul or Gather axis=0 vs axis=1 sharing one weight) never alias.
    quantized_layouts = {}
    with (Path(directory) / filename).open("wb") as stream:
        for node_index, node in enumerate(nodes):
            index = 0 if node.op_type == "Gather" else 1
            if (
                node.name in excluded
                or node.op_type not in operators
                or node.op_type not in {"MatMul", "Gather"}
                or len(node.input) <= index
                or node.input[index] not in graph.initializers
            ):
                proto.graph.node.append(node)
                continue
            source_name = node.input[index]
            weight = initializers[source_name]
            layout_key = (source_name, node.op_type, _gather_axis(node, weight) if node.op_type == "Gather" else None)
            if layout_key in quantized_layouts:
                template_node, packed_inputs = quantized_layouts[layout_key]
                reused = onnx.NodeProto()
                reused.CopyFrom(template_node)
                reused.name = node.name
                reused.ClearField("input")
                if node.op_type == "Gather":
                    reused.input.extend([packed_inputs[0], node.input[1], *packed_inputs[1:]])
                else:
                    reused.input.extend([node.input[0], *packed_inputs])
                reused.ClearField("output")
                reused.output.extend(node.output)
                proto.graph.node.append(reused)
                continue
            if weight.nbytes > chunk_bytes and _can_chunk_wide_weight(node, weight):
                output_nodes, tensors = _quantize_wide_weight(
                    quantizer, node, weight, values, repack, directory, f"wide-{node_index}", chunk_bytes
                )
            else:
                output_nodes, tensors_proto = _quantize_node(quantizer, node, weight, values, repack)
                tensors = [ir.from_proto(result) for result in tensors_proto]
            rename_map = {}
            for result in tensors:
                tensor = result
                target_name = tensor.name
                if target_name in used_names:
                    target_name = _unique_initializer_name(target_name, node.op_type.lower(), used_names)
                used_names.add(target_name)
                if target_name != tensor.name:
                    rename_map[tensor.name] = target_name
                if not isinstance(tensor, ir.ExternalTensor):
                    offset = stream.tell()
                    tensor.tofile(stream)
                    tensor = ir.ExternalTensor(
                        filename,
                        offset,
                        stream.tell() - offset,
                        tensor.dtype,
                        shape=tensor.shape,
                        name=target_name,
                        base_dir=directory,
                    )
                elif target_name != tensor.name:
                    tensor = ir.ExternalTensor(
                        tensor.location,
                        tensor.offset,
                        tensor.length,
                        tensor.dtype,
                        shape=tensor.shape,
                        name=target_name,
                        base_dir=tensor.base_dir,
                    )
                initializers[target_name] = tensor
                proto.graph.initializer.append(ir.serde.serialize_tensor(tensor))
            if rename_map:
                for out_node in output_nodes:
                    runtime_input_idx = (
                        1
                        if out_node.op_type in {"Gather", "GatherBlockQuantized"}
                        else 0
                        if out_node.op_type in {"MatMul", "MatMulNBits"}
                        else None
                    )
                    for input_idx, input_name in enumerate(out_node.input):
                        if input_idx != runtime_input_idx and input_name in rename_map:
                            out_node.input[input_idx] = rename_map[input_name]
            if len(output_nodes) == 1 and output_nodes[0].op_type in {"MatMulNBits", "GatherBlockQuantized"}:
                first_node = output_nodes[0]
                if node.op_type == "Gather":
                    packed_inputs = [first_node.input[0], *first_node.input[2:]]
                else:
                    packed_inputs = list(first_node.input[1:])
                quantized_layouts[layout_key] = (first_node, packed_inputs)
            proto.graph.node.extend(output_nodes)
    ort_model.clean_initializers()
    result = ir.from_proto(proto)
    for name, value in result.graph.initializers.items():
        value.const_value = initializers[name]
    return result
