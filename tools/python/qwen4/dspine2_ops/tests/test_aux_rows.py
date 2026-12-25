# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
import build_dspine2_package as builder
import pytest
import torch
from dspine2_ops.testing import GraphRunner, OpRunner
from onnx import TensorProto, helper

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

TAPS = [f"tap{i}" for i in range(7)]
SELECTIONS = [f"selection{i}" for i in range(5)]


def make_inputs(batch, sequence, capacity, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    rows = min(sequence, 8)
    inputs = {name: torch.randn(batch, sequence, 2048, device="cuda", generator=gen).bfloat16() for name in TAPS}
    inputs["h_prev"] = torch.randn(batch, rows, 2048, device="cuda", generator=gen).bfloat16()
    for name in SELECTIONS:
        selection = torch.randint(0, 262144, (batch * sequence, capacity), device="cuda", generator=gen, dtype=torch.int32)
        selection[::3, capacity // 3 :] = -1  # rows with fewer than 512 blocks
        inputs[name] = selection
    return inputs


def reference_model(inputs):
    """The same output in standard ONNX ops (append_aux_nodes)."""

    taps = builder.TargetTaps(TAPS[:5], TAPS[5:], "h_prev", SELECTIONS, "aux")
    graph = helper.make_graph(
        [],
        "aux",
        [
            helper.make_tensor_value_info(
                name, TensorProto.INT32 if name in SELECTIONS else TensorProto.BFLOAT16, list(tensor.shape)
            )
            for name, tensor in inputs.items()
        ],
        [helper.make_tensor_value_info(builder.AUX_OUTPUT, TensorProto.BFLOAT16, None)],
    )
    builder.append_aux_nodes(graph, taps)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model


@pytest.mark.parametrize("cuda_graph", [False, True])
@pytest.mark.parametrize("batch, sequence, capacity", [(1, 8, 2051), (1, 1, 2048), (1, 5, 2051), (1, 40, 2051), (2, 11, 2051)])
def test_aux_rows_match_the_onnx_nodes(batch, sequence, capacity, cuda_graph):
    inputs = make_inputs(batch, sequence, capacity, seed=sequence)
    shape = {builder.AUX_OUTPUT: ((batch, min(sequence, 8), builder.AUX_WIDTH), torch.bfloat16)}
    got = OpRunner(builder.AUX_OP, inputs, shape, cuda_graph=cuda_graph).run()[builder.AUX_OUTPUT]
    want = GraphRunner(reference_model(inputs), inputs, shape, lib=False).run()[builder.AUX_OUTPUT]
    assert torch.equal(got, want)


def test_aux_rows_time():
    inputs = make_inputs(1, 8, 2051)
    shape = {builder.AUX_OUTPUT: ((1, 8, builder.AUX_WIDTH), torch.bfloat16)}
    print(f"\nDspine2AuxRows: {OpRunner(builder.AUX_OP, inputs, shape, cuda_graph=True, repeat=50).time_us():.2f} us per op")
