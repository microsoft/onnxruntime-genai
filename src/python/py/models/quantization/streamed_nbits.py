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


def _quantize_node(quantizer, node, weight, values, repack):
    component = onnx.ModelProto()
    component.graph.initializer.append(ir.serde.serialize_tensor(weight))
    component.graph.value_info.extend(values[name] for name in node.input if name in values)
    component.graph.node.extend(quantizer.quantize(node, [component.graph]))
    repack(component)
    return component.graph.node, component.graph.initializer[1:]


def _quantize_wide_weight(quantizer, node, weight, values, repack, directory, file_prefix, chunk_bytes):
    # MatMul quantizes independent output columns; Gather quantizes independent embedding rows.
    is_gather = node.op_type == "Gather"
    axis = 0 if is_gather else 1
    data = weight.numpy()
    if data.ndim != 2 or (is_gather and data.shape[1] % 2):
        raise ValueError(f"Cannot stream large {node.op_type} initializer {weight.name} with shape {data.shape}")
    width = data.shape[axis]
    stride = max(2, (chunk_bytes // (2 * (data.nbytes // width))) * 2)

    totals = {}
    for start in range(0, width, stride):
        chunk = data[start : start + stride] if is_gather else data[:, start : start + stride]
        nodes, packed = _quantize_node(
            quantizer, node, ir.tensor(np.ascontiguousarray(chunk), name=weight.name), values, repack
        )
        for i, proto in enumerate(packed):
            tensor = ir.from_proto(proto)
            if proto.name not in totals:
                filename = f"{file_prefix}-{i}.data"
                shape = [width, *tensor.shape[1:]]
                totals[proto.name] = (filename, shape, tensor.dtype)
            filename, _, _ = totals[proto.name]
            with (Path(directory) / filename).open("ab") as stream:
                tensor.tofile(stream)
    if not is_gather:
        next(attribute for attribute in nodes[0].attribute if attribute.name == "N").i = width
    tensors = []
    for name, (filename, shape, dtype) in totals.items():
        length = (Path(directory) / filename).stat().st_size
        tensors.append(
            ir.ExternalTensor(filename, 0, length, dtype, shape=ir.Shape(shape), name=name, base_dir=directory)
        )
    return nodes, tensors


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
    proto.graph.ClearField("node")
    filename = "packed.data"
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
            weight = initializers[node.input[index]]
            if weight.nbytes > chunk_bytes:
                output_nodes, tensors = _quantize_wide_weight(
                    quantizer, node, weight, values, repack, directory, f"wide-{node_index}", chunk_bytes
                )
            else:
                output_nodes, tensors_proto = _quantize_node(quantizer, node, weight, values, repack)
                tensors = [ir.from_proto(result) for result in tensors_proto]
            proto.graph.node.extend(output_nodes)
            for result in tensors:
                tensor = result
                if tensor.name in initializers:
                    continue
                if not isinstance(tensor, ir.ExternalTensor):
                    offset = stream.tell()
                    tensor.tofile(stream)
                    tensor = ir.ExternalTensor(
                        filename,
                        offset,
                        stream.tell() - offset,
                        tensor.dtype,
                        shape=tensor.shape,
                        name=tensor.name,
                        base_dir=directory,
                    )
                initializers[tensor.name] = tensor
                proto.graph.initializer.append(ir.serde.serialize_tensor(tensor))
    ort_model.clean_initializers()
    result = ir.from_proto(proto)
    for name, value in result.graph.initializers.items():
        value.const_value = initializers[name]
    return result
