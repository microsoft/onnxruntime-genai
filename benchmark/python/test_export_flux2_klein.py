# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import os
from pathlib import Path

import onnx
import pytest
import torch
from diffusers.models.upsampling import Upsample2D
from export_flux2_klein import Fp32ResizeUpsample


@torch.no_grad()
def test_vae_upsampler_matches_diffusers():
    source = Upsample2D(4, use_conv=True).eval().bfloat16()
    upsample = Fp32ResizeUpsample(source).eval()
    latent = torch.randn((1, 4, 3, 5), generator=torch.Generator().manual_seed(42), dtype=torch.bfloat16)
    torch.testing.assert_close(upsample(latent), source(latent), rtol=0, atol=0)


def test_exported_vae_uses_mixed_precision():
    package = os.environ.get("ORTGENAI_TEST_KLEIN_CUDA_PACKAGE")
    if not package:
        message = "Set ORTGENAI_TEST_KLEIN_CUDA_PACKAGE to check the exported VAE."
        if os.environ.get("ORTGENAI_REQUIRE_KLEIN_CUDA") == "1":
            pytest.fail(message)
        pytest.skip(message)

    graph = onnx.load(Path(package) / "vae_decoder.onnx", load_external_data=False).graph
    value_types = {
        value.name: value.type.tensor_type.elem_type for value in (*graph.input, *graph.value_info, *graph.output)
    }
    value_types.update({tensor.name: tensor.data_type for tensor in graph.initializer})
    resize_nodes = [node for node in graph.node if node.op_type == "Resize"]
    assert len(resize_nodes) == 3
    for node in resize_nodes:
        assert value_types[node.input[0]] == value_types[node.output[0]] == onnx.TensorProto.FLOAT, node.name
        assert next(attr.s for attr in node.attribute if attr.name == "mode") == b"nearest", node.name
    conv_nodes = [node for node in graph.node if node.op_type == "Conv"]
    assert conv_nodes
    for node in conv_nodes:
        assert value_types[node.input[0]] == value_types[node.input[1]] == onnx.TensorProto.BFLOAT16, node.name
    (output,) = (node for node in graph.node if "decoded" in node.output)
    assert output.op_type == "Cast"
    assert value_types[output.input[0]] == onnx.TensorProto.BFLOAT16
    assert value_types["decoded"] == onnx.TensorProto.FLOAT
