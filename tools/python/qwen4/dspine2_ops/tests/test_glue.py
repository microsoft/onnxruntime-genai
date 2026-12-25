# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Tests of the ``glue`` region: every op against the reference math of ``Dspine2Onnx.*_reference`` (eager and as a captured
CUDA graph), the exported dispatch functions of one layer run in ORT, and micro-benchmarks (printed with ``-s``).

The kernels round exactly like the reference at every step; only the order of the fp32 reductions (norm, projections) differs
from torch / cuBLAS, so a result may differ from the reference by an occasional BF16 rounding. The tests therefore require
bit-exact results where there is no reduction and "almost always bit-exact, never more than one BF16 ulp off" elsewhere."""

import types

import dspine2_reference as ref
import pytest
import torch
import torch.nn.functional as F
from dspine2_onnx import Dspine2Onnx, silu_bf16, sublayer_conv
from dspine2_ops.regions import glue
from dspine2_ops.testing import ONNX_TYPE, GraphRunner, OpRunner, export_module, outputs_like

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

ROWS, HIDDEN, PROJ, FFN = 7, 2048, 512, 6144
BF16 = torch.bfloat16
EPS = 1e-6
MODEL = types.SimpleNamespace(draft=types.SimpleNamespace(eps=EPS))  # what the reference methods read of ``self``


def randn(gen, *shape, scale=1.0, dtype=BF16):
    return (torch.randn(*shape, generator=gen, device="cuda") * scale).to(dtype)


def make_layer(gdn: bool, seed: int = 0) -> dict:
    """The weights of one layer with the shapes and dtypes of the drafter (the MLP is the full size)."""

    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)
    lp = {
        "in_norm_w": (1.0 + randn(gen, HIDDEN, scale=0.1, dtype=torch.float32)).to(BF16),
        "post_norm_w": (1.0 + randn(gen, HIDDEN, scale=0.1, dtype=torch.float32)).to(BF16),
        "attn_conv_base": randn(gen, 2, 2, HIDDEN, scale=0.5, dtype=torch.float32),
        "attn_conv_proj": randn(gen, PROJ, HIDDEN, scale=0.02),
        "mlp_conv_base": randn(gen, 2, 2, HIDDEN, scale=0.5, dtype=torch.float32),
        "mlp_conv_proj": randn(gen, PROJ, HIDDEN, scale=0.02),
        "qsa_oadapt_down": randn(gen, 256, HIDDEN, scale=0.02),
        "qsa_oadapt_up": randn(gen, HIDDEN, 256, scale=0.05),
        "mlp_w_gu": randn(gen, 2 * FFN, HIDDEN, scale=0.02),
        "mlp_down": randn(gen, HIDDEN, FFN, scale=0.02),
        "gdn": None,
    }
    if gdn:
        lp["gdn"] = {
            "gate_base_scale": randn(gen, HIDDEN, scale=0.3, dtype=torch.float32),
            "gate_h_down_w": randn(gen, 128, HIDDEN, scale=0.02),
            "gate_s_down_w": randn(gen, 128, 32, scale=0.1, dtype=torch.float32),
            "gate_s_down_b": randn(gen, 128, scale=0.1, dtype=torch.float32),
            "gate_up_w": randn(gen, HIDDEN, 128, scale=0.1),
        }
    return lp


def make_activations(seed: int = 1) -> dict:
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)
    h = randn(gen, ROWS, HIDDEN, scale=2.0)
    h[:, [5, 700, 1999]] *= 12  # outlier channels, as the residual stream has
    return {
        "h": h,
        "ctx_delta": randn(gen, 1, HIDDEN, scale=0.5),
        "ao": randn(gen, ROWS, HIDDEN, scale=1.5),
        "go": randn(gen, ROWS, HIDDEN),
        "hn_conv": randn(gen, ROWS, HIDDEN),
        "stats": randn(gen, ROWS, 32, scale=2.0, dtype=torch.float32).abs(),
        "ak": randn(gen, ROWS, PROJ),
        "mo": randn(gen, ROWS, HIDDEN, scale=3.0),
    }


@pytest.fixture(scope="module")
def layers():
    return {False: make_layer(False), True: make_layer(True, seed=2)}


@pytest.fixture(scope="module")
def act():
    return make_activations()


def assert_almost_exact(got, want, name, max_mismatch=0.005, rel=2**-7, scale=None):
    """At most ``max_mismatch`` of the elements differ from ``want`` and none by more than ``rel`` (one BF16 ulp) of the
    larger of both values and of ``scale`` (the magnitude of the terms of a sum, whose rounding error survives a
    cancellation), plus the error of an fp32 accumulation over a K = 2048 dot product (an element that is the small
    difference of large terms is only accurate to ~2^-15 of the row's rms, whichever order the terms are summed in)."""

    assert got.shape == want.shape and got.dtype == want.dtype, name
    g, w = got.float(), want.float()
    assert torch.isfinite(g).all(), name
    magnitude = torch.maximum(g.abs(), w.abs())
    if scale is not None:
        magnitude = torch.maximum(magnitude, scale.float())
    bound = rel * magnitude + 2**-15 * w.pow(2).mean().sqrt()
    diff = (g - w).abs()
    mismatch = (g != w).float().mean().item()
    print(f"\n  {name}: {mismatch:.4%} of {g.numel()} elements differ, max abs diff {diff.max().item():.3e}", end="")
    assert diff.le(bound).all(), f"{name}: max abs diff {diff.max().item():.3e} > bound at {diff.sub(bound).argmax().item()}"
    assert mismatch <= max_mismatch, f"{name}: {mismatch:.4%} of the elements differ"


def residual_terms(residual, result):
    """Magnitude of the two terms of ``result = residual + update`` (the update is recovered from the result)."""

    return residual.float().abs() + (result.float() - residual.float()).abs()


def bf16_outputs(**shapes):
    return {name: (shape, BF16) for name, shape in shapes.items()}


# ---- single ops -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("cuda_graph", [False, True])
@pytest.mark.parametrize("delta_rows", [1, ROWS])
def test_pre(layers, act, cuda_graph, delta_rows):
    lp = layers[False]
    delta = act["ctx_delta"].expand(delta_rows, HIDDEN).contiguous() if delta_rows > 1 else act["ctx_delta"]
    want_h, want_conv, want_ak = Dspine2Onnx._attn_pre_reference(MODEL, lp, act["h"], delta)
    runner = OpRunner(
        "Dspine2GluePre",
        {
            "h": act["h"],
            "delta": delta,
            "norm_w": lp["in_norm_w"],
            "proj_w": lp["attn_conv_proj"],
            "base": lp["attn_conv_base"],
        },
        bf16_outputs(h_out=(ROWS, HIDDEN), hn_conv=(ROWS, HIDDEN), ak=(ROWS, PROJ)),
        attrs={"epsilon": EPS},
        cuda_graph=cuda_graph,
    )
    got = runner.run()
    assert torch.equal(got["h_out"], want_h)
    assert_almost_exact(got["ak"], want_ak, "ak")
    # the convolution of the kernel's own projection: isolates the norm + convolution from the projection's rounding
    hn = ref.rmsnorm(want_h, lp["in_norm_w"], EPS)
    assert_almost_exact(got["hn_conv"], sublayer_conv(hn, got["ak"], lp["attn_conv_base"], 0), "hn_conv")


@pytest.mark.parametrize("cuda_graph", [False, True])
def test_oadapt(layers, act, cuda_graph):
    lp = layers[False]
    ao = act["ao"]
    runner = OpRunner(
        "Dspine2GlueOadapt",
        {"ao": ao, "down": lp["qsa_oadapt_down"], "up": lp["qsa_oadapt_up"]},
        bf16_outputs(out=(ROWS, HIDDEN), latent=(ROWS, 256)),
        cuda_graph=cuda_graph,
    )
    got = runner.run()
    assert_almost_exact(got["latent"], silu_bf16(F.linear(ao, lp["qsa_oadapt_down"])), "latent")
    # the up projection and the residual of the kernel's own latent, then end to end (one flipped latent element moves a row)
    up = F.linear(got["latent"], lp["qsa_oadapt_up"])
    assert_almost_exact(got["out"], ao + up, "out", scale=ao.float().abs() + up.float().abs())
    want = Dspine2Onnx._attn_mix_reference(MODEL, lp, ao, None, None, None)
    assert_almost_exact(got["out"], want, "out (end to end)", max_mismatch=0.01, rel=2**-6, scale=residual_terms(ao, want))


@pytest.mark.parametrize("cuda_graph", [False, True])
def test_oadapt_gate(layers, act, cuda_graph):
    lp = layers[True]
    gd = lp["gdn"]
    ao, go = act["ao"], act["go"]
    runner = OpRunner(
        "Dspine2GlueOadaptGate",
        {
            "ao": ao,
            "go": go,
            "hn_conv": act["hn_conv"],
            "stats": act["stats"],
            "down": lp["qsa_oadapt_down"],
            "up": lp["qsa_oadapt_up"],
            "gate_h_down": gd["gate_h_down_w"],
            "gate_s_down": gd["gate_s_down_w"],
            "gate_s_bias": gd["gate_s_down_b"],
            "gate_up": gd["gate_up_w"],
            "gate_base": gd["gate_base_scale"],
        },
        bf16_outputs(out=(ROWS, HIDDEN), latent=(ROWS, 256), gate_latent=(ROWS, 128)),
        cuda_graph=cuda_graph,
    )
    got = runner.run()
    assert_almost_exact(got["latent"], silu_bf16(F.linear(ao, lp["qsa_oadapt_down"])), "latent")
    s_lat = F.linear(act["stats"], gd["gate_s_down_w"]) + gd["gate_s_down_b"]
    want_lat = F.silu(F.linear(act["hn_conv"], gd["gate_h_down_w"]).float() + s_lat).to(BF16)
    assert_almost_exact(got["gate_latent"], want_lat, "gate_latent")
    # up projection, gate and residuals of the kernel's own latents, then end to end
    up = F.linear(got["latent"], lp["qsa_oadapt_up"])
    dyn = F.linear(got["gate_latent"], gd["gate_up_w"])
    gated = (go * (gd["gate_base_scale"][None] + 0.5 * torch.tanh(dyn.float()))).to(BF16)
    terms = ao.float().abs() + up.float().abs() + gated.float().abs()
    assert_almost_exact(got["out"], (ao + up) + gated, "out", scale=terms)
    want = Dspine2Onnx._attn_mix_reference(MODEL, lp, ao, go, act["hn_conv"], act["stats"])
    assert_almost_exact(got["out"], want, "out (end to end)", max_mismatch=0.01, rel=2**-6, scale=terms)


@pytest.mark.parametrize("cuda_graph", [False, True])
@pytest.mark.parametrize("gdn", [False, True])
def test_tail_a(layers, act, cuda_graph, gdn):
    lp = layers[gdn]
    runner = OpRunner(
        "Dspine2GlueTailA",
        {
            "h": act["h"],
            "ao": act["ao"],
            "ak": act["ak"],
            "attn_base": lp["attn_conv_base"],
            "norm_w": lp["post_norm_w"],
            "proj_w": lp["mlp_conv_proj"],
            "mlp_base": lp["mlp_conv_base"],
        },
        bf16_outputs(h_out=(ROWS, HIDDEN), hn_conv=(ROWS, HIDDEN), mk=(ROWS, PROJ)),
        attrs={"epsilon": EPS},
        cuda_graph=cuda_graph,
    )
    got = runner.run()
    want_h = act["h"] + sublayer_conv(act["ao"], act["ak"], lp["attn_conv_base"], 1)
    assert torch.equal(got["h_out"], want_h)
    hn = ref.rmsnorm(want_h, lp["post_norm_w"], EPS)
    assert_almost_exact(got["mk"], F.linear(hn, lp["mlp_conv_proj"]), "mk")
    assert_almost_exact(got["hn_conv"], sublayer_conv(hn, got["mk"], lp["mlp_conv_base"], 0), "hn_conv")


@pytest.mark.parametrize("cuda_graph", [False, True])
def test_swiglu(cuda_graph):
    gu = randn(torch.Generator(device="cuda").manual_seed(3), ROWS, 2 * FFN, scale=3.0)
    gate, up = gu.float().chunk(2, dim=-1)
    want = (F.silu(gate) * up).to(BF16)
    got = OpRunner("Dspine2GlueSwiglu", {"gu": gu}, bf16_outputs(act=(ROWS, FFN)), cuda_graph=cuda_graph).run()
    assert torch.equal(got["act"], want)


@pytest.mark.parametrize("cuda_graph", [False, True])
def test_tail_c(layers, act, cuda_graph):
    lp = layers[False]
    want = act["h"] + sublayer_conv(act["mo"], act["ak"], lp["mlp_conv_base"], 1)
    got = OpRunner(
        "Dspine2GlueTailC",
        {"h2": act["h"], "mo": act["mo"], "mk": act["ak"], "mlp_base": lp["mlp_conv_base"]},
        bf16_outputs(out=(ROWS, HIDDEN)),
        cuda_graph=cuda_graph,
    ).run()
    assert torch.equal(got["out"], want)


# ---- the dispatch functions of a layer, exported and run in ORT ------------------------------------------------


class Layer(torch.nn.Module):
    """One drafter layer without the readers: pre -> (stand-in for the QSA output ``ao``) -> mix -> tail, built from the
    dispatch functions of ``fused`` (the region module) or from the reference methods."""

    def __init__(self, lp, fused):
        super().__init__()
        self.weights = torch.nn.ParameterDict(
            {k: torch.nn.Parameter(v, requires_grad=False) for k, v in lp.items() if isinstance(v, torch.Tensor)}
        )
        self.gdn = lp["gdn"] is not None
        if self.gdn:
            self.gate = torch.nn.ParameterDict({k: torch.nn.Parameter(v, requires_grad=False) for k, v in lp["gdn"].items()})
        self.fused = fused

    def lp(self):
        lp = dict(self.weights)
        lp["gdn"] = dict(self.gate) if self.gdn else None
        return lp

    def forward(self, h, ctx_delta, ao, go, stats):
        lp = self.lp()
        pre, mix, tail = (
            (glue.attn_pre, glue.attn_mix, glue.layer_tail)
            if self.fused
            else (
                Dspine2Onnx._attn_pre_reference,
                Dspine2Onnx._attn_mix_reference,
                Dspine2Onnx._layer_tail_reference,
            )
        )
        h, hn_conv, ak = pre(MODEL, lp, h, ctx_delta)
        ao = mix(MODEL, lp, ao, go if self.gdn else None, hn_conv, stats)
        return tail(MODEL, lp, h, ao, ak)


def export_layer(lp, fused):
    act = make_activations()
    inputs = (act["h"], act["ctx_delta"], act["ao"], act["go"], act["stats"])
    layer = Layer(lp, fused)
    want = layer(*inputs)
    model = export_module(
        layer,
        inputs,
        fused=("glue",) if fused else (),
        input_names=["h", "ctx_delta", "ao", "go", "stats"],
        output_names=["out"],
    )
    return model, dict(zip(["h", "ctx_delta", "ao", "go", "stats"], inputs)), want


@pytest.mark.parametrize("cuda_graph", [False, True])
@pytest.mark.parametrize("gdn", [False, True])
def test_layer_exported(layers, cuda_graph, gdn):
    lp = layers[gdn]
    model, inputs, want = export_layer(lp, fused=True)
    ops = sorted(n.op_type for n in model.graph.node if n.domain == "com.dspine2")
    expected = ["Dspine2GluePre", "Dspine2GlueSwiglu", "Dspine2GlueTailA", "Dspine2GlueTailC"]
    expected.append("Dspine2GlueOadaptGate" if gdn else "Dspine2GlueOadapt")
    assert ops == sorted(expected)
    assert not any(n.op_type in ("Tanh", "Sigmoid", "ReduceMean", "Pow") for n in model.graph.node)  # no left-overs of the glue
    got = GraphRunner(model, inputs, outputs_like({"out": want}), cuda_graph=cuda_graph).run()["out"]
    # A BF16 flip of a reduction in the glue moves a whole row through the two big GEMMs (and ORT's own kernels of the
    # reference graph deviate from eager torch the same way), so the layer is compared by its rms error, not element-wise.
    err = got.float() - want.float()
    rms = want.float().pow(2).mean().sqrt()
    print(f"\n  layer: {(got != want).float().mean().item():.2%} differ, rms error {(err.pow(2).mean().sqrt() / rms).item():.2e} of the rms, "
          f"max {(err.abs().max() / rms).item():.2e}")
    assert err.pow(2).mean().sqrt() <= 2**-6 * rms
    assert err.abs().max() <= 2**-3 * rms


# ---- micro-benchmarks (python -m pytest -s -k time) -------------------------------------------------------------


def chain_runner(op_type, make_inputs, outputs, attrs, repeat, cold):
    """``repeat`` nodes of ``op_type``; with ``cold`` every node has its own weights (the graph then streams more weight
    bytes than the L2 holds, as the 5 layers of the drafter do), otherwise all nodes share one set."""

    from dspine2_ops.testing import DOMAIN
    from onnx import helper

    inputs, nodes, graph_outputs, all_outputs = {}, [], [], {}
    for r in range(repeat):
        names = []
        for name, tensor in make_inputs(r if cold else 0).items():
            full = f"{name}__{r}" if cold and name.startswith("w_") else name
            inputs[full] = tensor
            names.append(full)
        out_names = [f"{name}__{r}" for name in outputs]
        all_outputs.update({f"{name}__{r}": spec for name, spec in outputs.items()})
        graph_outputs += [helper.make_tensor_value_info(f"{n}__{r}", ONNX_TYPE[d], list(s)) for n, (s, d) in outputs.items()]
        nodes.append(helper.make_node(op_type, names, out_names, domain=DOMAIN, **attrs))
    graph = helper.make_graph(
        nodes,
        "bench",
        [helper.make_tensor_value_info(n, ONNX_TYPE[t.dtype], list(t.shape)) for n, t in inputs.items()],
        graph_outputs,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid(DOMAIN, 1)])
    model.ir_version = 10
    return GraphRunner(model, inputs, all_outputs, cuda_graph=True, divisor=repeat)


def test_time_ops(act, capsys):
    repeat = 40
    gen = torch.Generator(device="cuda")
    gen.manual_seed(5)
    cases = []

    def pre_inputs(i):
        gen.manual_seed(100 + i)
        return {
            "h": act["h"],
            "delta": act["ctx_delta"],
            "w_norm": (1 + randn(gen, HIDDEN, scale=0.1, dtype=torch.float32)).to(BF16),
            "w_proj": randn(gen, PROJ, HIDDEN, scale=0.02),
            "w_base": randn(gen, 2, 2, HIDDEN, dtype=torch.float32),
        }

    def tail_a_inputs(i):
        gen.manual_seed(200 + i)
        return {
            "h": act["h"],
            "ao": act["ao"],
            "ak": act["ak"],
            "w_attn_base": randn(gen, 2, 2, HIDDEN, dtype=torch.float32),
            "w_norm": (1 + randn(gen, HIDDEN, scale=0.1, dtype=torch.float32)).to(BF16),
            "w_proj": randn(gen, PROJ, HIDDEN, scale=0.02),
            "w_base": randn(gen, 2, 2, HIDDEN, dtype=torch.float32),
        }

    def oadapt_inputs(i):
        gen.manual_seed(300 + i)
        return {
            "ao": act["ao"],
            "w_down": randn(gen, 256, HIDDEN, scale=0.02),
            "w_up": randn(gen, HIDDEN, 256, scale=0.05),
        }

    def gate_inputs(i):
        gen.manual_seed(400 + i)
        return {
            "ao": act["ao"],
            "go": act["go"],
            "hn_conv": act["hn_conv"],
            "stats": act["stats"],
            "w_down": randn(gen, 256, HIDDEN, scale=0.02),
            "w_up": randn(gen, HIDDEN, 256, scale=0.05),
            "w_gate_h": randn(gen, 128, HIDDEN, scale=0.02),
            "w_gate_s": randn(gen, 128, 32, scale=0.1, dtype=torch.float32),
            "w_gate_b": randn(gen, 128, scale=0.1, dtype=torch.float32),
            "w_gate_up": randn(gen, HIDDEN, 128, scale=0.1),
            "w_gate_base": randn(gen, HIDDEN, scale=0.3, dtype=torch.float32),
        }

    gu = randn(gen, ROWS, 2 * FFN, scale=3.0)

    def swiglu_inputs(i):
        return {"gu": gu}

    def tail_c_inputs(i):
        gen.manual_seed(500 + i)
        return {"h": act["h"], "mo": act["mo"], "mk": act["ak"], "w_base": randn(gen, 2, 2, HIDDEN, dtype=torch.float32)}

    bf = lambda **kw: bf16_outputs(**kw)  # noqa: E731
    cases = [
        ("Dspine2GluePre", pre_inputs, bf(h_out=(ROWS, HIDDEN), hn_conv=(ROWS, HIDDEN), ak=(ROWS, PROJ)), {"epsilon": EPS}),
        ("Dspine2GlueOadapt", oadapt_inputs, bf(out=(ROWS, HIDDEN), latent=(ROWS, 256)), {}),
        (
            "Dspine2GlueOadaptGate",
            gate_inputs,
            bf(out=(ROWS, HIDDEN), latent=(ROWS, 256), gate_latent=(ROWS, 128)),
            {},
        ),
        (
            "Dspine2GlueTailA",
            tail_a_inputs,
            bf(h_out=(ROWS, HIDDEN), hn_conv=(ROWS, HIDDEN), mk=(ROWS, PROJ)),
            {"epsilon": EPS},
        ),
        ("Dspine2GlueSwiglu", swiglu_inputs, bf(act=(ROWS, FFN)), {}),
        ("Dspine2GlueTailC", tail_c_inputs, bf(out=(ROWS, HIDDEN)), {}),
    ]
    with capsys.disabled():
        print()
        for op_type, make_inputs, outputs, attrs in cases:
            warm = chain_runner(op_type, make_inputs, outputs, attrs, repeat, cold=False).time_us()
            cold = chain_runner(op_type, make_inputs, outputs, attrs, repeat, cold=True).time_us()
            print(f"{op_type:24s} {warm:6.2f} us (shared weights)  {cold:6.2f} us (distinct weights per node)")


@pytest.mark.parametrize("gdn", [False, True])
def test_time_layer(layers, gdn, capsys):
    """The glue of one layer, fused vs reference, in a captured graph (the QSA / GDN readers are not part of it)."""

    lp = layers[gdn]
    times = {}
    for fused in (False, True):
        model, inputs, want = export_layer(lp, fused)
        runner = GraphRunner(model, inputs, outputs_like({"out": want}), cuda_graph=True)
        times[fused] = runner.time_us()
        runner.session = None
    with capsys.disabled():
        print(f"\nlayer glue (gdn={gdn}): reference graph {times[False]:.1f} us, fused {times[True]:.1f} us")
