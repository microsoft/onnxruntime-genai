# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
import types

import dspine2_ops.regions.prologue as region
import pytest
import torch
from dspine2_onnx import Dspine2Onnx
from dspine2_ops.testing import GraphRunner, OpRunner, export_module, outputs_like

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

EPS = 1e-6
WIDTH = 21504
VOCAB = 4096
BF16 = torch.bfloat16


DELTAS = [f"delta_{i}" for i in range(5)]  # the per-layer context deltas are five separate [1, 2048] outputs
OUTPUTS = ["raw_e_a", "h", *DELTAS]


def randn(*shape, scale=1.0, gen=None):
    return (torch.randn(*shape, device="cuda", generator=gen) * scale).to(BF16)


def make_tensors(seed=0):
    """Random weights with the real shapes of the prologue (K scaled so that the projections stay O(1))."""

    gen = torch.Generator(device="cuda").manual_seed(seed)

    def w(*shape, fan_in):
        return randn(*shape, scale=fan_in**-0.5, gen=gen)

    def norm(*shape):
        return (1 + 0.1 * torch.randn(*shape, device="cuda", generator=gen)).to(BF16)

    return {
        "embed_w": randn(VOCAB, 2048, scale=0.5, gen=gen),
        "aux_norm_w5": norm(5, 2048),
        "aux_down_w": w(512, 10240, fan_in=10240),
        "aux_up_w": w(2048, 512, fan_in=512),
        "mtp_ew": norm(2048),
        "si_ew": norm(2048),
        "mtp_hw": norm(2048),
        "si_hw": norm(2048),
        "mtp_eh_w": w(2048, 4096, fan_in=4096),
        "si_down_w": w(3072, 4096, fan_in=4096),
        "si_up": w(6, 512, 2048, fan_in=512),
        "si_embed": randn(6, 2048, scale=0.5, gen=gen),
        "ctx_proj_w": w(2048, 12288, fan_in=12288),
        "probs_5x6_t": torch.softmax(torch.randn(6, 5, device="cuda", generator=gen), dim=0).to(BF16),
        "ctx_norm_w": norm(2048),
        "w_ctx_inject_5_t": w(5, 2048, 2048, fan_in=2048),
    }


def make_inputs(num_rows, seed=1):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    aux = (torch.randn(8, WIDTH, device="cuda", generator=gen) * 2).to(BF16)
    rows = torch.tensor([num_rows], dtype=torch.int64, device="cuda")
    anchor = torch.tensor([(7 * num_rows + 5) % VOCAB], dtype=torch.int64, device="cuda")
    return aux, rows, anchor


class FakeModel(torch.nn.Module):
    """The two attributes of Dspine2Onnx the region functions use: ``draft`` (weights) and ``params``."""

    def __init__(self, tensors):
        super().__init__()
        self.params = torch.nn.ParameterDict()
        self.draft = types.SimpleNamespace(eps=EPS)
        for name, tensor in tensors.items():
            self.params[name] = torch.nn.Parameter(tensor, requires_grad=False)
            setattr(self.draft, name, self.params[name])
        region.setup(self)

    def forward(self, aux, num_rows, anchor):
        raw_e_a, h, deltas = region.prologue(self, aux, num_rows, anchor)
        return (raw_e_a, h, *deltas)


def assert_close_bf16(got, want, max_ulps=1, max_diff_fraction=0.01, name=""):
    """Both BF16: the FP32 reduction order of the kernels differs from torch's, so a few values land on the next BF16."""

    g, w = got.float(), want.float()
    assert g.shape == w.shape and torch.isfinite(g).all(), name
    tolerance = max_ulps * 2**-7 * torch.maximum(g.abs(), w.abs())
    bad = (g - w).abs() > tolerance + 1e-30
    assert not bad.any(), f"{name}: {int(bad.sum())} values differ by more than {max_ulps} ulp, max {float((g - w).abs().max())}"
    fraction = float((g != w).float().mean())
    assert fraction <= max_diff_fraction, f"{name}: {fraction:.4f} of the values differ"


@pytest.mark.parametrize("cuda_graph", [False, True])
@pytest.mark.parametrize("num_rows", [1, 5, 8])
def test_pro_embed_norm(num_rows, cuda_graph):
    t = make_tensors()
    aux, rows, anchor = make_inputs(num_rows)
    inputs = {
        "aux": aux,
        "num_rows": rows,
        "anchor": anchor,
        "embed": t["embed_w"],
        "aux_norm_w": t["aux_norm_w5"],
        "mtp_ew": t["mtp_ew"],
        "si_ew": t["si_ew"],
    }
    want = torch.ops.dspine2.pro_embed_norm(*inputs.values(), EPS)
    runner = OpRunner(
        "Dspine2ProEmbedNorm",
        inputs,
        outputs_like(dict(zip(("x_a", "raw_e_a", "e_n"), want))),
        attrs={"epsilon": EPS},
        cuda_graph=cuda_graph,
    )
    got = runner.run()
    assert torch.equal(got["raw_e_a"], want[1])
    assert torch.equal(got["x_a"][1], want[0][1])  # raw taps and h_prev
    assert not got["x_a"][0, 10240:].any()
    assert_close_bf16(got["x_a"][0], want[0][0], name="aux norms")
    assert_close_bf16(got["e_n"], want[2], name="embedding norms")


def chain(num_rows=4):
    """All intermediates of the prologue: the eager bodies of the ops with torch GEMMs between them (the real GEMM
    weights, so the activations have the magnitudes of the real graph)."""

    t = make_tensors()
    model = FakeModel(t)
    aux, rows, anchor = make_inputs(num_rows)
    ops = torch.ops.dspine2
    c = {"t": t, "aux": aux, "rows": rows, "anchor": anchor}
    c["x_a"], c["raw_e_a"], c["e_n"] = ops.pro_embed_norm(
        aux, rows, anchor, t["embed_w"], t["aux_norm_w5"], t["mtp_ew"], t["si_ew"], EPS
    )
    c["y_a"] = torch.nn.functional.linear(c["x_a"], model.params["pro_w_a"])
    c["x_c"], c["x_e"] = ops.pro_mid(
        c["y_a"], c["x_a"], c["e_n"], t["aux_up_w"], t["mtp_hw"], t["si_hw"], t["probs_5x6_t"], t["ctx_norm_w"], EPS
    )
    c["y_c"] = torch.nn.functional.linear(c["x_c"], model.params["pro_w_c"])
    c["x_de"] = ops.pro_pack(c["y_c"], c["x_e"])
    c["y_de"] = torch.nn.functional.linear(c["x_de"], model.params["pro_w_de"])
    return c


@pytest.mark.parametrize("cuda_graph", [False, True])
def test_pro_mid(cuda_graph):
    c = chain()
    t = c["t"]
    inputs = {
        "y_a": c["y_a"],
        "x_a": c["x_a"],
        "e_n": c["e_n"],
        "aux_up": t["aux_up_w"],
        "mtp_hw": t["mtp_hw"],
        "si_hw": t["si_hw"],
        "probs": t["probs_5x6_t"],
        "ctx_norm_w": t["ctx_norm_w"],
    }
    want = (c["x_c"], c["x_e"])
    runner = OpRunner(
        "Dspine2ProMid", inputs, outputs_like(dict(zip(("x_c", "x_e"), want))), attrs={"epsilon": EPS}, cuda_graph=cuda_graph
    )
    got = runner.run()
    assert torch.equal(got["x_c"][:, :2048], want[0][:, :2048])  # the embedding norms are copied
    assert_close_bf16(got["x_c"], want[0], max_ulps=2, name="x_c")
    assert_close_bf16(got["x_e"], want[1], max_ulps=2, name="x_e")


@pytest.mark.parametrize("cuda_graph", [False, True])
def test_pro_pack(cuda_graph):
    gen = torch.Generator(device="cuda").manual_seed(3)
    y_c = randn(2, 5120, scale=3, gen=gen)
    x_e = randn(5, 2048, gen=gen)
    want = torch.ops.dspine2.pro_pack(y_c, x_e)
    runner = OpRunner("Dspine2ProPack", {"y_c": y_c, "x_e": x_e}, outputs_like({"x_de": want}), cuda_graph=cuda_graph)
    assert torch.equal(runner.run()["x_de"], want)


@pytest.mark.parametrize("cuda_graph", [False, True])
def test_pro_finish(cuda_graph):
    gen = torch.Generator(device="cuda").manual_seed(4)
    inputs = {
        "y_c": randn(2, 5120, gen=gen),
        "y_de": randn(11, 2048, gen=gen),
        "raw_e_a": randn(1, 2048, scale=0.7, gen=gen),
        "si_embed": randn(6, 2048, gen=gen),
    }
    want = torch.ops.dspine2.pro_finish(*inputs.values())
    runner = OpRunner(
        "Dspine2ProFinish", inputs, outputs_like(dict(zip(["h", *DELTAS], want))), cuda_graph=cuda_graph
    )
    got = runner.run()
    for i, name in enumerate(DELTAS):
        assert got[name].shape == (1, 2048)
        assert torch.equal(got[name], want[1 + i]), name
        assert torch.equal(got[name][0], inputs["y_de"][i]), name
    assert torch.equal(got["h"][0], want[0][0])
    assert_close_bf16(got["h"][1:], want[0][1:], name="tail")


def reference(model, aux, rows, anchor):
    return Dspine2Onnx._prologue_reference(model, aux, rows, anchor)


def assert_prologue_close(got, want):
    """The whole chain: GEMMs of ORT (split-K) against torch, and the norms in between amplify the BF16 rounding flips.
    ``got`` is (raw_e_a, h, delta_0, ..., delta_4); ``want`` the reference's (raw_e_a, h, all_ctx_deltas [5, 1, 2048])."""

    got = (got[0], got[1], torch.stack(tuple(got[2:])))
    for name, g, w in zip(("raw_e_a", "h", "all_ctx_deltas"), got, want):
        assert g.shape == w.shape, name
        scale = float(w.float().abs().mean())
        err = (g.float() - w.float()).abs()
        assert float(err.max()) <= 0.05 * float(w.float().abs().max()) + 1e-3, f"{name} max error {float(err.max())}"
        assert float(err.mean()) <= 0.004 * scale, f"{name} mean error {float(err.mean())} for scale {scale}"


@pytest.mark.parametrize("num_rows", [1, 8])
def test_prologue_eager(num_rows):
    """The region function with the eager bodies of its ops (torch GEMMs) against the reference method."""

    model = FakeModel(make_tensors())
    aux, rows, anchor = make_inputs(num_rows)
    got = model(aux, rows, anchor)
    want = reference(model, aux, rows, anchor)
    assert torch.equal(got[0], want[0])
    assert_prologue_close(got, want)


@pytest.mark.parametrize("cuda_graph", [False, True])
def test_prologue_exported(cuda_graph):
    """The region function exported with its translations (three GEMM nodes and four custom ops), run in ORT."""

    model = FakeModel(make_tensors())
    aux, rows, anchor = make_inputs(6, seed=7)
    names = ["aux", "num_rows", "anchor"]
    outputs = OUTPUTS
    want = reference(model, aux, rows, anchor)
    onnx_model = export_module(model, (aux, rows, anchor), fused=("prologue",), input_names=names, output_names=outputs)
    ops = [node.op_type for node in onnx_model.graph.node]
    assert [op for op in ops if op.startswith("Dspine2Pro")] == [
        "Dspine2ProEmbedNorm",
        "Dspine2ProMid",
        "Dspine2ProPack",
        "Dspine2ProFinish",
    ]
    print("\nprologue nodes:", ops)
    runner = GraphRunner(
        onnx_model,
        dict(zip(names, (aux, rows, anchor))),
        outputs_like(dict(zip(outputs, (want[0], want[1], *want[2])))),
        cuda_graph=cuda_graph,
    )
    got = runner.run()
    assert_prologue_close([got[n] for n in outputs], want)
    # num_rows and the token are data: other values through the same session
    for num_rows in (1, 8):
        aux2, rows2, anchor2 = make_inputs(num_rows, seed=30 + num_rows)
        for name, value in zip(names, (aux2, rows2, anchor2)):
            runner.inputs[name].copy_(value)
        got = runner.run()
        assert_prologue_close([got[n] for n in outputs], reference(model, aux2, rows2, anchor2))


def test_prologue_time():
    """Several prologues (distinct inputs, so none is shared) in one CUDA graph: the cost of one, launch gaps included."""

    repeat = 8
    model = FakeModel(make_tensors())

    class Many(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, rows, anchor, *auxes):
            outs = []
            for aux in auxes:
                raw_e_a, h, deltas = region.prologue(self.model, aux, rows, anchor)
                outs.extend((raw_e_a, h, *deltas))
            return tuple(outs)

    aux, rows, anchor = make_inputs(8)
    auxes = [aux + i for i in range(repeat)]
    names = ["rows", "anchor"] + [f"aux{i}" for i in range(repeat)]
    outputs = [f"{n}{i}" for i in range(repeat) for n in OUTPUTS]
    want = Many()(rows, anchor, *auxes)
    onnx_model = export_module(Many(), (rows, anchor, *auxes), fused=("prologue",), input_names=names, output_names=outputs)
    runner = GraphRunner(
        onnx_model, dict(zip(names, (rows, anchor, *auxes))), outputs_like(dict(zip(outputs, want))), cuda_graph=True, divisor=repeat
    )
    print(f"\nprologue: {runner.time_us():.2f} us per prologue inside an {repeat} prologue graph")


@pytest.mark.parametrize("op", ["EmbedNorm", "Mid", "Pack", "Finish"])
def test_pro_op_time(op):
    """Time per op inside a 50 node graph (launch gaps included; the weights stay in L2 across the repeats)."""

    c = chain(8)
    t = c["t"]
    cases = {
        "EmbedNorm": (
            {
                "aux": c["aux"],
                "num_rows": c["rows"],
                "anchor": c["anchor"],
                "embed": t["embed_w"],
                "aux_norm_w": t["aux_norm_w5"],
                "mtp_ew": t["mtp_ew"],
                "si_ew": t["si_ew"],
            },
            {"x_a": c["x_a"], "raw_e_a": c["raw_e_a"], "e_n": c["e_n"]},
            {"epsilon": EPS},
        ),
        "Mid": (
            {
                "y_a": c["y_a"],
                "x_a": c["x_a"],
                "e_n": c["e_n"],
                "aux_up": t["aux_up_w"],
                "mtp_hw": t["mtp_hw"],
                "si_hw": t["si_hw"],
                "probs": t["probs_5x6_t"],
                "ctx_norm_w": t["ctx_norm_w"],
            },
            {"x_c": c["x_c"], "x_e": c["x_e"]},
            {"epsilon": EPS},
        ),
        "Pack": ({"y_c": c["y_c"], "x_e": c["x_e"]}, {"x_de": c["x_de"]}, {}),
        "Finish": (
            {"y_c": c["y_c"], "y_de": c["y_de"], "raw_e_a": c["raw_e_a"], "si_embed": t["si_embed"]},
            {"h": c["x_a"].new_empty(7, 2048), **{name: c["x_a"].new_empty(1, 2048) for name in DELTAS}},
            {},
        ),
    }
    inputs, outputs, attrs = cases[op]
    runner = OpRunner(f"Dspine2Pro{op}", inputs, outputs_like(outputs), attrs=attrs, cuda_graph=True, repeat=50)
    print(f"\nDspine2Pro{op}: {runner.time_us():.2f} us per op inside a 50 node graph")
