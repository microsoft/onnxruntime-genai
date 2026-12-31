# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import os
from pathlib import Path

import ml_dtypes
import onnx
import pytest
import torch
from diffusers.models.upsampling import Upsample2D
from export_flux2_klein import (
    FlatLinear,
    Fp32ResizeUpsample,
    Fp32Silu,
    dev_text_attention_bias,
    dev_text_fp32_attention,
)
from models.flux2_klein import DEV_REVISION, Flux2Checkpoint
from onnx.reference import ReferenceEvaluator
from reference_flux2_klein import write_references


@torch.no_grad()
def test_vae_upsampler_matches_diffusers():
    source = Upsample2D(4, use_conv=True).eval().bfloat16()
    upsample = Fp32ResizeUpsample(source).eval()
    latent = torch.randn((1, 4, 3, 5), generator=torch.Generator().manual_seed(42), dtype=torch.bfloat16)
    torch.testing.assert_close(upsample(latent), source(latent), rtol=0, atol=0)


def test_dev_text_attention_preserves_fully_masked_rows():
    actual = dev_text_attention_bias(torch.tensor([[0, 1, 1]]))
    excluded = -65536.0
    expected = torch.tensor(
        [[[[excluded, excluded, excluded], [excluded, 0, excluded], [excluded, 0, 0]]]], dtype=torch.bfloat16
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_dev_reference_rejects_cpu_before_writing_fixtures(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "reference_flux2_klein.validate_pinned_checkpoint", lambda _: Flux2Checkpoint("flux2-dev", DEV_REVISION, 15360)
    )
    destination = tmp_path / "references"
    with pytest.raises(ValueError, match="requires CUDA with cuDNN SDPA"):
        write_references(tmp_path, destination, "cpu")
    assert not destination.exists()


@torch.no_grad()
def test_dev_attention_export_retains_scores_for_padding():
    class Attention(torch.nn.Module):
        def forward(self, query, key, value, bias):
            return torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=bias)

    generator = torch.Generator().manual_seed(7)
    q, k, v = (torch.randn((1, 1, 3, 4), dtype=torch.bfloat16, generator=generator) for _ in range(3))
    bias = dev_text_attention_bias(torch.tensor([[0, 1, 1]]))
    args = (q, k, v, bias)
    model = torch.onnx.export(
        Attention().eval(),
        args,
        opset_version=23,
        dynamo=True,
        custom_translation_table={torch.ops.aten.scaled_dot_product_attention.default: dev_text_fp32_attention},
    ).model_proto
    inputs = {
        info.name: arg.float().numpy().astype(ml_dtypes.bfloat16)
        for info, arg in zip(model.graph.input, args, strict=True)
    }
    (result,) = ReferenceEvaluator(model).run(None, inputs)
    expected = Attention()(*(arg.float() for arg in args)).bfloat16().float()
    torch.testing.assert_close(torch.from_numpy(result.astype("float32")), expected, rtol=0, atol=0)


def test_dev_silu_export_preserves_bf16_rounding():
    inputs = torch.linspace(-8.0, 8.0, 257).bfloat16()
    model = torch.onnx.export(
        Fp32Silu().eval(), (inputs,), opset_version=23, input_names=["input"], dynamo=True
    ).model_proto
    result = ReferenceEvaluator(model).run(None, {"input": inputs.float().numpy().astype(ml_dtypes.bfloat16)})[0]
    torch.testing.assert_close(
        torch.from_numpy(result.astype("float32")), torch.nn.functional.silu(inputs).float(), rtol=0, atol=0
    )


@torch.no_grad()
def test_dev_projection_exports_without_transposing_weights():
    source = torch.nn.Linear(8, 4, bias=False, dtype=torch.bfloat16)
    projection = FlatLinear(source).eval()
    inputs = torch.randn((1, 16, 8), dtype=torch.bfloat16, generator=torch.Generator().manual_seed(7))
    torch.testing.assert_close(projection(inputs), source(inputs), rtol=0, atol=0)

    graph = torch.onnx.export(projection, (inputs,), opset_version=23, dynamo=True).model_proto.graph
    (gemm,) = [node for node in graph.node if node.op_type == "Gemm"]
    weights = next(tensor for tensor in graph.initializer if tensor.name == gemm.input[1])
    assert tuple(weights.dims) == (4, 8)
    assert next(attr.i for attr in gemm.attribute if attr.name == "transB") == 1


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
