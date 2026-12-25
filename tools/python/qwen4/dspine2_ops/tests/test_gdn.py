# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Tests of the ``gdn`` region (gated-delta-net reader): every kernel against the eager torch op that defines it, the whole
reader against ``Dspine2Onnx._gdn_reference`` (the original ~75-node chain), the exported dispatch function run in ORT
(eager and as a captured CUDA graph) and micro-benchmarks (printed with ``-s``).

The prep kernel is bit-exact (a bf16 add). The core kernels sum in a different fp32 order than cuBLAS / torch, so a result may
differ from the reference by an occasional BF16 rounding: the tests require "never more than one BF16 ulp off, almost
always bit-exact". The end-to-end check on the real drafter and real states is ``devkit.py check --fused gdn``."""

import types

import pytest
import torch
import torch.nn.functional as F
from dspine2_onnx import Dspine2Onnx
from dspine2_ops.regions import gdn as G
from dspine2_ops.testing import GraphRunner, OpRunner, export_module, outputs_like

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

BF16 = torch.bfloat16
EPS = 1e-6
ROWS, HIDDEN, HEADS, HEAD = 7, 2048, 32, 128
K_DIM, V_DIM = 16 * HEAD, HEADS * HEAD
VALID = {"all": (1, 1, 1), "none": (0, 0, 0), "mixed": (0, 1, 1), "gap": (1, 0, 1)}


def make_layer(readonly: bool, seed: int = 0) -> dict:
    """The tensors of one GDN layer (``lp``) with the shapes, dtypes and rough magnitudes of the real drafter."""

    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)

    def rnd(*shape, scale=1.0, dtype=BF16):
        return (torch.randn(*shape, generator=gen, device="cuda") * scale).to(dtype)

    def uniform(low, high):
        return (low + (high - low) * torch.rand(HEADS, generator=gen, device="cuda")).float()

    gd = {
        "mode": "readonly" if readonly else "inblock_wy",
        "w_q": rnd(K_DIM, HIDDEN, scale=0.02),
        "conv_w": rnd(K_DIM if readonly else 2 * K_DIM + V_DIM, 4, scale=0.4),
        "norm_w": (1.0 + 0.4 * torch.rand(HEAD, generator=gen, device="cuda")).to(BF16),
        "out_proj": rnd(HIDDEN, V_DIM, scale=0.02),
    }
    if readonly:
        gd["w_z"] = rnd(V_DIM, HIDDEN, scale=0.02)
    else:
        gd["w_kvzab"] = rnd(K_DIM + 2 * V_DIM + 2 * HEADS, HIDDEN, scale=0.02)
        gd["w_qkv_bnd"] = torch.cat((gd["w_q"], gd["w_kvzab"][: K_DIM + V_DIM]))
        gd["A_log"] = uniform(-3.5, 2.0)  # decay = -exp(A_log) softplus(a + dt_bias): cumulative sums down to about -20
        gd["dt_bias"] = uniform(-9.0, 1.0)
    return {"qsa_lid": 31 if readonly else 35, "gdn": gd}


def make_inputs(seed: int = 1) -> dict:
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)
    state = torch.randn(HEADS, HEAD, HEAD, generator=gen, device="cuda") * 0.01
    state += (torch.rand_like(state) < 1e-3) * torch.randn(state.shape, generator=gen, device="cuda")  # heavy tail
    return {
        "hn_conv": (torch.randn(ROWS, HIDDEN, generator=gen, device="cuda") * 0.45).to(BF16),
        "q_steer": (torch.randn(ROWS, HIDDEN, generator=gen, device="cuda") * 0.1).to(BF16),
        "tap_rows": (torch.randn(3, HIDDEN, generator=gen, device="cuda") * 0.6).to(BF16),
        "state": state,
    }


@pytest.fixture(scope="module")
def layers():
    return {"readonly": make_layer(True), "inblock_wy": make_layer(False)}


def valid_tensor(pattern: str) -> torch.Tensor:
    return torch.tensor(VALID[pattern], dtype=torch.int32, device="cuda")


def w_all_of(gd) -> torch.Tensor:
    return torch.cat((gd["w_q"], gd["w_z"] if gd["mode"] == "readonly" else gd["w_kvzab"]))


def reference_model():
    """What ``Dspine2Onnx._gdn_reference`` reads of ``self``."""

    model = types.SimpleNamespace(
        draft=types.SimpleNamespace(eps=EPS),
        eye=torch.eye(ROWS, device="cuda"),
        head_norm_w=torch.full((HEAD,), HEAD**-0.5, device="cuda"),
    )
    model._normalize_head = types.MethodType(Dspine2Onnx._normalize_head, model)
    return model


def assert_within_one_ulp(got, want, max_flipped=2e-3):
    """Equal up to a BF16 rounding flip, and such flips are rare."""

    torch.testing.assert_close(got.float(), want.float(), rtol=2**-7, atol=1e-5)
    assert (got != want).float().mean() <= max_flipped, f"{(got != want).float().mean().item():.2%} of the elements differ"


# ---- the kernels against their torch definition -------------------------------------------------------------------


@pytest.mark.parametrize("cuda_graph", [False, True])
@pytest.mark.parametrize("has_steer", [True, False])
def test_prep(has_steer, cuda_graph):
    t = make_inputs()
    runner = OpRunner(
        "Dspine2GdnPrep",
        t,
        {"x": ((G.PROJ_ROWS, HIDDEN), BF16)},
        attrs={"has_steer": int(has_steer)},
        cuda_graph=cuda_graph,
    )
    got = runner.run()["x"]
    want = torch.ops.dspine2.gdn_prep(t["hn_conv"], t["q_steer"], t["tap_rows"], t["state"], has_steer)
    assert torch.equal(got, want)
    if not has_steer:
        assert torch.equal(got[:ROWS], t["hn_conv"])  # the steer input is ignored


def run_core(layer, y, valid, state, cuda_graph, repeat=1):
    gd = layer["gdn"]
    if gd["mode"] == "readonly":
        op, extra = "Dspine2GdnCoreRo", {}
    else:
        op, extra = "Dspine2GdnCoreWy", {"a_log": gd["A_log"], "dt_bias": gd["dt_bias"]}
    inputs = {"y": y, "valid": valid, "state": state, "conv_w": gd["conv_w"], "norm_w": gd["norm_w"], **extra}
    return OpRunner(op, inputs, {"out": ((ROWS, V_DIM), BF16)}, attrs={"eps": EPS}, cuda_graph=cuda_graph, repeat=repeat)


def core_reference(layer, y, valid, state):
    gd = layer["gdn"]
    if gd["mode"] == "readonly":
        return torch.ops.dspine2.gdn_core_ro(y, valid, state, gd["conv_w"], gd["norm_w"], EPS)
    return torch.ops.dspine2.gdn_core_wy(y, valid, state, gd["conv_w"], gd["norm_w"], gd["A_log"], gd["dt_bias"], EPS)


@pytest.mark.parametrize("cuda_graph", [False, True])
@pytest.mark.parametrize("valid", list(VALID))
@pytest.mark.parametrize("mode", ["readonly", "inblock_wy"])
def test_core(layers, mode, valid, cuda_graph):
    layer, t = layers[mode], make_inputs(seed=3)
    x = torch.ops.dspine2.gdn_prep(t["hn_conv"], t["q_steer"], t["tap_rows"], t["state"], True)
    y = F.linear(x, w_all_of(layer["gdn"]))
    valid = valid_tensor(valid)
    got = run_core(layer, y, valid, t["state"], cuda_graph).run()["out"]
    assert_within_one_ulp(got, core_reference(layer, y, valid, t["state"]))


@pytest.mark.parametrize("mode", ["readonly", "inblock_wy"])
def test_core_vs_reference_chain(layers, mode):
    """prep -> GEMM -> core -> out_proj against the original reader chain ``_gdn_reference`` (real ``lp`` layout)."""

    layer, t = layers[mode], make_inputs(seed=4)
    valid = valid_tensor("mixed")
    gd = layer["gdn"]
    x = OpRunner(
        "Dspine2GdnPrep", t, {"x": ((G.PROJ_ROWS, HIDDEN), BF16)}, attrs={"has_steer": 1}
    ).run()["x"]
    y = F.linear(x, w_all_of(gd))
    core = run_core(layer, y, valid, t["state"], cuda_graph=False).run()["out"]
    got = F.linear(core, gd["out_proj"])
    want = Dspine2Onnx._gdn_reference(reference_model(), layer, t["hn_conv"], t["q_steer"], t["tap_rows"], valid, t["state"])
    err = got.float() - want.float()
    rel = (err.norm() / want.float().norm()).item()
    print(f"\n  {mode}: relative error of the reader output {rel:.2e}, {(got != want).float().mean().item():.2%} elements differ")
    assert rel <= 2**-9


def test_core_ignores_masked_history(layers):
    """valid == 0 masks the boundary rows of the conv: their (garbage) values must not matter."""

    layer, t = layers["inblock_wy"], make_inputs(seed=5)
    x = torch.ops.dspine2.gdn_prep(t["hn_conv"], t["q_steer"], t["tap_rows"], t["state"], True)
    y = F.linear(x, w_all_of(layer["gdn"]))
    valid = valid_tensor("mixed")
    first = run_core(layer, y, valid, t["state"], cuda_graph=False).run()["out"]
    y2 = y.clone()
    y2[2 * ROWS, : 2 * K_DIM + V_DIM] = 1e4  # the oldest history row is masked by valid == (0, 1, 1)
    second = run_core(layer, y2, valid, t["state"], cuda_graph=False).run()["out"]
    assert torch.equal(first, second)


@pytest.mark.parametrize("mode", ["readonly", "inblock_wy"])
def test_core_legacy_kernel(layers, mode, monkeypatch):
    """DSPINE2_GDN_LEGACY_CORE=1 selects the one-CTA-per-head kernel (the only one below sm_90): same results as the
    default cluster kernel up to BF16 rounding flips."""

    layer, t = layers[mode], make_inputs(seed=7)
    x = torch.ops.dspine2.gdn_prep(t["hn_conv"], t["q_steer"], t["tap_rows"], t["state"], True)
    y = F.linear(x, w_all_of(layer["gdn"]))
    valid = valid_tensor("mixed")
    default = run_core(layer, y, valid, t["state"], cuda_graph=False).run()["out"]
    monkeypatch.setenv("DSPINE2_GDN_LEGACY_CORE", "1")
    legacy = run_core(layer, y, valid, t["state"], cuda_graph=True).run()["out"]
    assert_within_one_ulp(legacy, core_reference(layer, y, valid, t["state"]))
    assert_within_one_ulp(default, legacy)


# ---- the exported dispatch function -------------------------------------------------------------------------------


class Reader(torch.nn.Module):
    """One GDN layer through the dispatch of the region (``fused``) or the original reference chain. The inputs are
    ``(hn_conv, [q_steer,] tap_rows, valid, state)``: the hop steer is only an input when ``steer``."""

    _normalize_head = Dspine2Onnx._normalize_head

    def __init__(self, layer, fused, steer):
        super().__init__()
        gd = layer["gdn"]
        self.params = torch.nn.ParameterDict(
            {name: torch.nn.Parameter(v, requires_grad=False) for name, v in gd.items() if isinstance(v, torch.Tensor)}
        )
        self.lp = {"qsa_lid": layer["qsa_lid"], "gdn": {name: self.params[name] for name in self.params} | {"mode": gd["mode"]}}
        self.draft = types.SimpleNamespace(layers=[self.lp], eps=EPS)
        self.register_buffer("eye", torch.eye(ROWS, device="cuda"), persistent=False)
        self.register_buffer("head_norm_w", torch.full((HEAD,), HEAD**-0.5, device="cuda"), persistent=False)
        self.fused, self.steer = fused, steer
        if fused:
            G.setup(self)  # the repacked GEMM weight, as Dspine2Onnx.__init__ does

    def forward(self, *inputs):
        hn_conv, *rest = inputs
        q_steer, (tap_rows, valid, state) = (rest[0], rest[1:]) if self.steer else (None, rest)
        if self.fused:
            return G.gdn(self, self.lp, hn_conv, q_steer, tap_rows, valid, state)
        return Dspine2Onnx._gdn_reference(self, self.lp, hn_conv, q_steer, tap_rows, valid, state)


def reader_inputs(steer, valid="mixed", seed=6):
    t = make_inputs(seed)
    names = ["hn_conv"] + ["q_steer"] * steer + ["tap_rows", "valid", "state"]
    tensors = [t["hn_conv"]] + [t["q_steer"]] * steer + [t["tap_rows"], valid_tensor(valid), t["state"]]
    return names, tensors


def export_reader(layer, fused, steer, names, inputs):
    return export_module(
        Reader(layer, fused, steer),
        tuple(inputs),
        fused=("gdn",) if fused else (),
        input_names=names,
        output_names=["out"],
    )


EXPORT_CACHE = {}


def exported_reader(layers, mode, steer):
    if (mode, steer) not in EXPORT_CACHE:
        names, inputs = reader_inputs(steer)
        want = Reader(layers[mode], False, steer)(*inputs)
        eager = Reader(layers[mode], True, steer)(*inputs)
        model = export_reader(layers[mode], True, steer, names, inputs)
        EXPORT_CACHE[(mode, steer)] = (model, dict(zip(names, inputs)), want, eager)
    return EXPORT_CACHE[(mode, steer)]


@pytest.mark.parametrize("cuda_graph", [False, True])
@pytest.mark.parametrize("mode,steer", [("readonly", True), ("inblock_wy", False)])
def test_exported(layers, mode, steer, cuda_graph):
    model, inputs, want, eager = exported_reader(layers, mode, steer)
    ops = sorted(n.op_type for n in model.graph.node if n.domain == "com.dspine2")
    assert ops == sorted(["Dspine2GdnPrep", "Dspine2GdnCoreRo" if mode == "readonly" else "Dspine2GdnCoreWy"])
    # the reader chain is gone (two GEMMs are left) and so are the weights it used to read
    assert not any(n.op_type in ("Softplus", "Sigmoid", "Exp", "CumSum", "Where", "Pow") for n in model.graph.node)
    assert sum(n.op_type in ("MatMul", "Gemm") for n in model.graph.node) == 2
    gd = layers[mode]["gdn"]
    stored = sum(int(torch.tensor(list(i.dims)).prod()) * 2 for i in model.graph.initializer if i.data_type == 16)  # bf16
    budget = (w_all_of(gd).numel() + gd["out_proj"].numel() + gd["conv_w"].numel()) * 2 + (1 << 20)
    assert stored <= budget, f"{stored / 2**20:.1f} MB of bf16 initializers, w_all + out_proj are {budget / 2**20:.1f} MB"
    got = GraphRunner(model, inputs, outputs_like({"out": want}), cuda_graph=cuda_graph).run()["out"]
    # the eager torch ops of the region are the reference of the exported kernels ...
    assert (got.float() - eager.float()).norm() <= 2**-9 * eager.float().norm()
    # ... and the original chain is what they replace
    rel = ((got.float() - want.float()).norm() / want.float().norm()).item()
    print(f"\n  exported {mode}: relative error vs the reference chain {rel:.2e}")
    assert rel <= 2**-9


# ---- micro-benchmarks (python -m pytest -s -k time) ---------------------------------------------------------------


@pytest.mark.parametrize("mode", ["readonly", "inblock_wy"])
def test_time_ops(layers, mode, capsys):
    layer, t = layers[mode], make_inputs(seed=7)
    x = torch.ops.dspine2.gdn_prep(t["hn_conv"], t["q_steer"], t["tap_rows"], t["state"], True)
    y = F.linear(x, w_all_of(layer["gdn"]))
    prep = OpRunner(
        "Dspine2GdnPrep", t, {"x": ((G.PROJ_ROWS, HIDDEN), BF16)}, attrs={"has_steer": 1}, cuda_graph=True, repeat=50
    ).time_us()
    core = run_core(layer, y, valid_tensor("all"), t["state"], cuda_graph=True, repeat=50).time_us()
    with capsys.disabled():
        print(f"\n  gdn {mode} (inside a 50 node graph): prep {prep:.2f} us, core {core:.2f} us")


@pytest.mark.parametrize("mode", ["readonly", "inblock_wy"])
def test_time_layer(layers, mode, capsys):
    """The whole reader (prep, GEMM, core, out_proj) against the unfused chain it replaces, one layer in a CUDA graph."""

    names, inputs = reader_inputs(True, valid="all", seed=8)
    times = {}
    for fused in (False, True):
        want = Reader(layers[mode], fused, True)(*inputs)
        model = export_reader(layers[mode], fused, True, names, inputs)
        runner = GraphRunner(model, dict(zip(names, inputs)), outputs_like({"out": want}), cuda_graph=True)
        times[fused] = (runner.time_us(), len(model.graph.node))
    with capsys.disabled():
        print(
            f"\n  gdn {mode} layer in a CUDA graph: reference chain {times[False][0]:.1f} us ({times[False][1]} nodes), "
            f"fused {times[True][0]:.1f} us ({times[True][1]} nodes)"
        )
