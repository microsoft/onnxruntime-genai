# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
import dspine2_ops.regions.prologue as prologue  # noqa: F401  registers torch.ops.dspine2.pro_*
import pytest
import torch
from dspine2_onnx import Dspine2Onnx
from dspine2_ops.testing import GraphRunner, OpRunner, export_module, outputs_like

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

WIDTH = 21504


def make_inputs(num_rows, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    aux = torch.randn(8, WIDTH, device="cuda", generator=gen).bfloat16()
    hist = torch.randn(2, 3, 2048, device="cuda", generator=gen).bfloat16()
    valid = torch.randint(0, 2, (3,), device="cuda", generator=gen, dtype=torch.int32)
    return aux, torch.tensor([num_rows], dtype=torch.int64, device="cuda"), hist, valid


def reference(aux, num_rows, hist, valid):
    return Dspine2Onnx._gdn_history_reference(None, aux, num_rows, hist, valid)


OUTPUTS = {"hist_new": ((2, 3, 2048), torch.bfloat16), "valid_new": ((3,), torch.int32)}


@pytest.mark.parametrize("cuda_graph", [False, True])
@pytest.mark.parametrize("num_rows", range(1, 9))
def test_pro_gdn_history(num_rows, cuda_graph):
    aux, rows, hist, valid = make_inputs(num_rows, seed=num_rows)
    runner = OpRunner(
        "Dspine2ProGdnHistory",
        {"aux": aux, "num_rows": rows, "hist": hist, "hist_valid": valid},
        OUTPUTS,
        cuda_graph=cuda_graph,
    )
    got = runner.run()
    want_hist, want_valid = reference(aux, rows, hist, valid)
    assert torch.equal(got["hist_new"], want_hist)
    assert torch.equal(got["valid_new"], want_valid)
    # the eager body is the reference
    eager_hist, eager_valid = torch.ops.dspine2.pro_gdn_history(aux, rows, hist, valid)
    assert torch.equal(eager_hist, want_hist) and torch.equal(eager_valid, want_valid)


@pytest.mark.parametrize("cuda_graph", [False, True])
def test_pro_gdn_history_exported(cuda_graph):
    """The region function exported with its translation and run in ORT (a graph input of the num_rows value)."""

    class Block(torch.nn.Module):
        def forward(self, aux, num_rows, hist, valid):
            return prologue.gdn_history(None, aux, num_rows, hist, valid)

    aux, rows, hist, valid = make_inputs(3, seed=11)
    block = Block()
    want_hist, want_valid = block(aux, rows, hist, valid)
    names = ["aux", "num_rows", "hist", "valid"]
    model = export_module(block, (aux, rows, hist, valid), fused=("prologue",), input_names=names, output_names=["h", "v"])
    assert any(node.op_type == "Dspine2ProGdnHistory" for node in model.graph.node)
    runner = GraphRunner(
        model,
        dict(zip(names, (aux, rows, hist, valid))),
        outputs_like({"h": want_hist, "v": want_valid}),
        cuda_graph=cuda_graph,
    )
    got = runner.run()
    assert torch.equal(got["h"], want_hist) and torch.equal(got["v"], want_valid)
    # the num_rows of the replay is data: another value through the same session
    for num_rows in (1, 8):
        aux2, rows2, hist2, valid2 = make_inputs(num_rows, seed=20 + num_rows)
        for name, value in zip(names, (aux2, rows2, hist2, valid2)):
            runner.inputs[name].copy_(value)
        got = runner.run()
        want_hist, want_valid = reference(aux2, rows2, hist2, valid2)
        assert torch.equal(got["h"], want_hist) and torch.equal(got["v"], want_valid)


def test_pro_gdn_history_time():
    aux, rows, hist, valid = make_inputs(5)
    runner = OpRunner(
        "Dspine2ProGdnHistory",
        {"aux": aux, "num_rows": rows, "hist": hist, "hist_valid": valid},
        OUTPUTS,
        cuda_graph=True,
        repeat=50,
    )
    print(f"\nDspine2ProGdnHistory: {runner.time_us():.2f} us per op inside a 50 node graph")
