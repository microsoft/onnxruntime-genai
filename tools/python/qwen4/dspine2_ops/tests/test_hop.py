# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Tests of the ``hop`` region: every op against its eager reference math (eager and as a captured CUDA graph), the chain of
ops of one hop against ``Dspine2Onnx._hop_reference``, the exported dispatch function run in ORT, and micro-benchmarks
(printed with ``-s``).

The kernels round exactly like the reference at every step; only the order of the fp32 reductions (and the BF16 rounding of
the core part of ``pred`` by its GEMM node, see ``regions/hop.py``) differs, so the tests require "almost always bit-exact,
never more than one BF16 ulp off" per op and an rms-error bound for the chain."""

import types

import dspine2_reference as ref
import pytest
import torch
import torch.nn.functional as F
from dspine2_onnx import Dspine2Onnx
from dspine2_ops.regions import hop as hop_region
from dspine2_ops.testing import ONNX_TYPE, GraphRunner, OpRunner, export_module, outputs_like

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

ROWS, SENDERS, HIDDEN, CORE, CLUSTERS, WIDTH = 7, 6, 2048, 8192, 1024, 512
BF16 = torch.bfloat16
EPS = 1e-6
VOCAB = 20000  # the real vocabulary has 248320 rows; the gathers do not care


def randn(gen, *shape, scale=1.0, dtype=BF16):
    return (torch.randn(*shape, generator=gen, device="cuda") * scale).to(dtype)


class HopModel(torch.nn.Module):
    """The parts of ``Dspine2Onnx`` that the region reads: ``draft`` and ``params`` (every tensor a Parameter, so that the
    exporter lifts them to initializers), ``hop_causal`` and the weights ``setup`` adds."""

    def __init__(self, hops=4, vocab=VOCAB, seed=0):
        super().__init__()
        gen = torch.Generator(device="cuda")
        gen.manual_seed(seed)
        self.params = torch.nn.ParameterDict()

        def lift(name, tensor):
            self.params[name] = torch.nn.Parameter(tensor, requires_grad=False)
            return self.params[name]

        def norm_w():
            return (1.0 + randn(gen, HIDDEN, scale=0.1, dtype=torch.float32)).to(BF16)

        qsp_hops = []
        for i in range(hops):
            hv = {
                "read_norm_w": norm_w(),
                "w_read_gd": randn(gen, 768, HIDDEN, scale=0.02),
                "read_up_w": randn(gen, HIDDEN, 384, scale=0.03),
                "router_w": randn(gen, CLUSTERS, HIDDEN, scale=0.022),
                "emb_norm_w": norm_w(),
                "state_norm_w": norm_w(),
                "w_en_all": randn(gen, 2560, HIDDEN, scale=0.02),
                "w_hn_all": randn(gen, 1536, HIDDEN, scale=0.02),
                "write_proj": randn(gen, HIDDEN, 512, scale=0.03),
                "steer_out": randn(gen, HIDDEN, 1024, scale=0.03),
                "beta": torch.tensor(3.4 + 0.3 * i, device="cuda"),
                "write_scale": torch.tensor(0.035 - 0.007 * i, device="cuda"),
                "gate_bias": randn(gen, 512, scale=0.5, dtype=torch.float32),
                "rec_bias": randn(gen, 512, scale=0.5, dtype=torch.float32),
            }
            qsp_hops.append({k: lift(f"hop{i}_{k}", v) for k, v in hv.items()})
        novel = torch.rand(CLUSTERS, 256, generator=gen, device="cuda") < 0.916
        self.draft = types.SimpleNamespace(
            eps=EPS,
            qsp_hops=qsp_hops,
            lm_head_core=lift("lm_head_core", randn(gen, CORE, HIDDEN, scale=0.022)),
            emb_core=lift("emb_core", randn(gen, CORE, HIDDEN, scale=0.01)),
            embed_w=lift("embed_w", randn(gen, vocab, HIDDEN, scale=0.01)),
            lm_head_w=lift("lm_head_w", randn(gen, vocab, HIDDEN, scale=0.022)),
            cluster_token_ids=lift("cluster_token_ids", torch.randint(0, vocab, (CLUSTERS, 256), generator=gen, device="cuda")),
            cluster_is_novel=lift("cluster_is_novel", novel),
            qsp_alibi=lift("qsp_alibi", ref.alibi(ref.HOP_HEADS, ROWS, "cuda")),
        )
        self.register_buffer("hop_causal", torch.ones(ROWS, ROWS, dtype=torch.bool).tril().cuda(), persistent=False)
        hop_region.setup(self)
        self.hop_index = 0
        self.use_prev = False

    def forward(self, h, raw_e_a, u_prev=None):
        return hop_region.hop(self, self.hop_index, h, raw_e_a, u_prev if self.use_prev else None)


def make_activations(seed=1):
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)
    h = randn(gen, ROWS, HIDDEN, scale=4.7)
    h[:, [5, 700, 1999]] *= 10  # outlier channels, as the residual stream has
    return {
        "h": h,
        "raw_e_a": randn(gen, 1, HIDDEN, scale=0.005),
        "u_prev": randn(gen, ROWS, 512, scale=3.0, dtype=torch.float32),
    }


@pytest.fixture(scope="module")
def model():
    return HopModel()


@pytest.fixture(scope="module")
def act():
    return make_activations()


def assert_almost_exact(got, want, name, max_mismatch=0.005, rel=2**-7, scale=None):
    """At most ``max_mismatch`` of the elements differ from ``want`` and none by more than ``rel`` (one BF16 ulp) of the
    larger of both values and of ``scale`` (the magnitude of the terms of a sum, whose rounding error survives a
    cancellation), plus the error of an fp32 accumulation over a K = 2048 dot product."""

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


class Chain:
    """The intermediate tensors of one hop, computed by the eager ops (= the reference math of every op)."""

    def __init__(self, model, hop, act):
        d = model.draft
        hv = d.qsp_hops[hop]
        w = model.params
        ops = torch.ops.dspine2
        self.hv, self.h, self.raw_e_a = hv, act["h"], act["raw_e_a"]
        self.u_prev = act["u_prev"] if hop else None
        self.sender, self.gd, self.flags = ops.hop_read_gd(self.h, hv["read_norm_w"], hv["w_read_gd"], EPS)
        self.h_q = ops.hop_read_up(self.sender, self.gd, hv["read_up_w"])
        self.cr = F.linear(self.h_q, w[f"hop_core_router_{hop}"])
        self.p_core, self.p_dyn, self.ids = ops.hop_route(
            self.cr, self.h_q, d.lm_head_w, d.cluster_token_ids, d.cluster_is_novel, hv["beta"], self.flags
        )
        self.pc = F.linear(self.p_core, w["hop_emb_core_t"])
        self.e_in, self.a5 = ops.hop_expect(
            self.pc, self.p_dyn, self.ids, d.embed_w, self.raw_e_a, self.h, hv["emb_norm_w"], hv["state_norm_w"], self.flags, EPS
        )
        self.g5 = F.linear(self.a5, w[f"hop_w_enhn_{hop}"])
        if hop == 0:
            self.u_next, self.a6 = ops.hop_attn0(self.g5, d.qsp_alibi, hv["gate_bias"])
        else:
            self.u_next, self.a6 = ops.hop_attn(self.g5, d.qsp_alibi, hv["gate_bias"], hv["rec_bias"], self.u_prev)
        self.g6 = F.linear(self.a6, w[f"hop_w_wpss_{hop}"])
        self.h_wb, self.q_steer = ops.hop_write(self.h, self.g6, hv["write_scale"])


@pytest.fixture(scope="module")
def chains(model, act):
    return {hop: Chain(model, hop, act) for hop in (0, 1)}


# ---- single ops -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("cuda_graph", [False, True])
def test_read_gd(model, chains, cuda_graph):
    c = chains[0]
    hv = c.hv
    runner = OpRunner(
        "Dspine2HopReadGd",
        {"h": c.h, "norm_w": hv["read_norm_w"], "w_gd": hv["w_read_gd"]},
        {"sender": ((SENDERS, HIDDEN), BF16), "gd": ((SENDERS, 768), BF16), "flags": ((64,), torch.int32)},
        attrs={"epsilon": EPS},
        cuda_graph=cuda_graph,
    )
    got = runner.run()
    assert_almost_exact(got["sender"], c.sender, "sender")
    # the projection of the kernel's own norm: isolates the GEMV from the norm's rounding
    assert_almost_exact(got["gd"], F.linear(got["sender"], hv["w_read_gd"]), "gd")
    assert not got["flags"].any()


@pytest.mark.parametrize("cuda_graph", [False, True])
def test_read_up(model, chains, cuda_graph):
    c = chains[0]
    runner = OpRunner(
        "Dspine2HopReadUp",
        {"sender": c.sender, "gd": c.gd, "w_up": c.hv["read_up_w"]},
        {"h_q": ((SENDERS, HIDDEN), BF16)},
        cuda_graph=cuda_graph,
    )
    got = runner.run()["h_q"]
    act_ = (F.silu(c.gd.float()[:, :384]) * c.gd.float()[:, 384:]).to(BF16)
    down = F.linear(act_, c.hv["read_up_w"])
    assert_almost_exact(got, c.h_q, "h_q", scale=c.sender.float().abs() + down.float().abs())


def route_inputs(model, c, cr=None, flags=None):
    d = model.draft
    return {
        "cr": c.cr if cr is None else cr,
        "h_q": c.h_q,
        "lm_head_w": d.lm_head_w,
        "cluster_ids": d.cluster_token_ids,
        "cluster_novel": d.cluster_is_novel,
        "beta": c.hv["beta"],
        "flags": torch.zeros(64, dtype=torch.int32, device="cuda") if flags is None else flags,
    }


ROUTE_OUTPUTS = {
    "p_core": ((SENDERS, CORE), BF16),
    "p_dyn": ((SENDERS, WIDTH), BF16),
    "ids": ((SENDERS, WIDTH), torch.int32),
    "dyn": ((SENDERS, 2 * WIDTH), torch.float32),
}


@pytest.mark.parametrize("cuda_graph", [False, True])
@pytest.mark.parametrize("hop", [0, 1])
def test_route(model, chains, hop, cuda_graph):
    c = chains[hop]
    inputs = route_inputs(model, c)
    got = OpRunner("Dspine2HopRoute", inputs, ROUTE_OUTPUTS, cuda_graph=cuda_graph).run()
    assert torch.equal(got["ids"], c.ids)
    assert_almost_exact(got["p_core"], c.p_core, "p_core")
    assert_almost_exact(got["p_dyn"], c.p_dyn, "p_dyn")
    assert not inputs["flags"].any(), "the kernel leaves its counters at zero"
    assert abs(got["p_core"].float().sum(-1) + got["p_dyn"].float().sum(-1) - 1).max() < 0.02


@pytest.mark.parametrize("cuda_graph", [False, True])
def test_route_ties(model, chains, cuda_graph):
    """Exact ties in the router logits (the 2nd and 3rd best, or all equal, or -0.0 against 0.0): the clusters of
    ``torch.topk`` / the stable sort of the reference body, lowest cluster index first."""

    c = chains[0]
    cr = c.cr.clone()
    router = cr[:, CORE:]
    router.fill_(-1.0)
    router[0] = 0.5  # all equal: clusters 0 and 1
    router[1, 700] = 2.0
    router[1, [10, 900, 300]] = 1.0  # tie for the 2nd place: 700 then 10
    router[2, 5] = -0.0
    router[2, 6] = 0.0
    router[2, 1000] = 3.0  # 1000 and then 5 (-0.0 == 0.0)
    router[3, 1023] = 4.0
    router[3, 1022] = 4.0  # 1022, 1023
    router[4] = torch.linspace(-3, 3, CLUSTERS, device="cuda").bfloat16()
    cr[:, CORE:] = router
    got = OpRunner("Dspine2HopRoute", route_inputs(model, c, cr=cr), ROUTE_OUTPUTS, cuda_graph=cuda_graph).run()
    want = torch.ops.dspine2.hop_route(**{k: v for k, v in route_inputs(model, c, cr=cr).items()})
    assert torch.equal(got["ids"], want[2])
    assert_almost_exact(got["p_dyn"], want[1], "p_dyn")
    assert_almost_exact(got["p_core"], want[0], "p_core")


@pytest.mark.parametrize("cuda_graph", [False, True])
@pytest.mark.parametrize("hop", [0, 1])
def test_expect(model, chains, hop, cuda_graph):
    c = chains[hop]
    d = model.draft
    hv = c.hv
    inputs = {
        "pc": c.pc,
        "p_dyn": c.p_dyn,
        "ids": c.ids,
        "embed_w": d.embed_w,
        "raw_e_a": c.raw_e_a,
        "h": c.h,
        "emb_norm_w": hv["emb_norm_w"],
        "state_norm_w": hv["state_norm_w"],
        "flags": torch.zeros(64, dtype=torch.int32, device="cuda"),
    }
    outputs = {"e_in": ((ROWS, HIDDEN), BF16), "a5": ((2 * ROWS, HIDDEN), BF16), "part": ((SENDERS, 32), torch.float32)}
    got = OpRunner("Dspine2HopExpect", inputs, outputs, attrs={"epsilon": EPS}, cuda_graph=cuda_graph).run()
    assert torch.equal(got["e_in"][0], c.raw_e_a[0])
    assert_almost_exact(got["e_in"], c.e_in, "e_in")
    # the norms of the kernel's own e_in
    assert_almost_exact(got["a5"][:ROWS], ref.rmsnorm(got["e_in"], hv["emb_norm_w"], EPS), "a5 (e_in)")
    assert_almost_exact(got["a5"][ROWS:], ref.rmsnorm(c.h, hv["state_norm_w"], EPS), "a5 (h)")
    assert not inputs["flags"].any(), "the kernel leaves its counters at zero"


@pytest.mark.parametrize("cuda_graph", [False, True])
@pytest.mark.parametrize("hop", [0, 1])
def test_attn(model, chains, hop, cuda_graph):
    c = chains[hop]
    d = model.draft
    inputs = {"g5": c.g5, "alibi": d.qsp_alibi, "gate_bias": c.hv["gate_bias"]}
    if hop:
        inputs.update(rec_bias=c.hv["rec_bias"], u_prev=c.u_prev)
    outputs = {"u_next": ((ROWS, 512), torch.float32), "a6": ((2 * ROWS, 1024), BF16)}
    got = OpRunner("Dspine2HopAttn" if hop else "Dspine2HopAttn0", inputs, outputs, cuda_graph=cuda_graph).run()
    torch.testing.assert_close(got["u_next"], c.u_next, rtol=1e-5, atol=1e-5 * c.u_next.abs().max().item())
    assert_almost_exact(got["a6"], c.a6, "a6")
    assert not got["a6"][:ROWS, 512:].any() and torch.isfinite(got["a6"].float()).all()


@pytest.mark.parametrize("cuda_graph", [False, True])
def test_write(model, chains, cuda_graph):
    c = chains[0]
    runner = OpRunner(
        "Dspine2HopWrite",
        {"h": c.h, "g6": c.g6, "write_scale": c.hv["write_scale"]},
        {"h_wb": ((ROWS, HIDDEN), BF16), "q_steer": ((ROWS, HIDDEN), BF16)},
        cuda_graph=cuda_graph,
    )
    got = runner.run()
    assert torch.equal(got["q_steer"], c.q_steer)
    assert_almost_exact(got["h_wb"], c.h_wb, "h_wb", scale=c.h.float().abs() + (c.h_wb.float() - c.h.float()).abs())


# ---- the chain of ops of a hop against the reference ------------------------------------------------------------


def rms_error(got, want):
    err = got.float() - want.float()
    scale = want.float().pow(2).mean().sqrt()
    return (err.pow(2).mean().sqrt() / scale).item(), (err.abs().max() / scale).item()


@pytest.mark.parametrize("hop", [0, 1, 3])
def test_eager_chain_vs_reference(model, act, hop):
    """The eager ops of the region (cuBLAS GEMMs) against ``_hop_reference``: the only deviation is the BF16 rounding of the
    core part of ``pred``. A BF16 flip anywhere moves the BF16 outputs of the GEMMs behind it (their rounding noise is the
    noise floor, ~2^-9 of the value), so the chain is compared by its rms error, not element-wise."""

    u_prev = act["u_prev"] if hop else None
    want = Dspine2Onnx._hop_reference(model, hop, act["h"], act["raw_e_a"], u_prev)
    got = hop_region.hop(model, hop, act["h"], act["raw_e_a"], u_prev)
    for name, g, w in zip(("h_wb", "e_in", "u_next", "q_steer"), got, want, strict=True):
        assert g.dtype == w.dtype and g.shape == w.shape
        rms, peak = rms_error(g, w)
        print(f"\n  hop {hop} {name}: {(g != w).float().mean().item():.2%} differ, rms error {rms:.2e}, max {peak:.2e} of the rms", end="")
        assert rms <= 2**-7 and peak <= 2**-4, name


# ---- exported dispatch function run in ORT ------------------------------------------------------------------------


@pytest.fixture(scope="module")
def exported(model, act):
    cache = {}

    def get(hop):
        if hop not in cache:
            model.hop_index, model.use_prev = hop, hop > 0
            inputs = (act["h"], act["raw_e_a"]) + ((act["u_prev"],) if hop else ())
            names = ["h", "raw_e_a"] + (["u_prev"] if hop else [])
            want = model(*inputs)
            proto = export_module(
                model, inputs, fused=("hop",), input_names=names, output_names=["h_wb", "e_in", "u_next", "q_steer"]
            )
            cache[hop] = (proto, dict(zip(names, inputs, strict=True)), want)
        return cache[hop]

    return get


@pytest.mark.parametrize("cuda_graph", [False, True])
@pytest.mark.parametrize("hop", [0, 2])
def test_hop_exported(exported, hop, cuda_graph):
    proto, inputs, want = exported(hop)
    ops = sorted(n.op_type for n in proto.graph.node if n.domain == "com.dspine2")
    expected = ["Dspine2HopReadGd", "Dspine2HopReadUp", "Dspine2HopRoute", "Dspine2HopExpect", "Dspine2HopWrite"]
    expected.append("Dspine2HopAttn" if hop else "Dspine2HopAttn0")
    assert ops == sorted(expected)
    assert sum(n.op_type in ("Gemm", "MatMul") for n in proto.graph.node) == 4
    assert not any(n.op_type in ("Softmax", "TopK", "Gather", "Tanh", "Sigmoid", "ReduceMean") for n in proto.graph.node)
    names = ["h_wb", "e_in", "u_next", "q_steer"]
    got = GraphRunner(proto, inputs, outputs_like(dict(zip(names, want, strict=True))), cuda_graph=cuda_graph).run()
    for name, w in zip(names, want, strict=True):
        rms, peak = rms_error(got[name], w)
        print(f"\n  hop {hop} {name}: {(got[name] != w).float().mean().item():.2%} differ, rms error {rms:.2e}, max {peak:.2e}", end="")
        assert rms <= 2**-7 and peak <= 2**-4, name


# ---- micro-benchmarks (python -m pytest -s -k time) -------------------------------------------------------------


def chain_runner(op_type, make_inputs, outputs, attrs, repeat):
    """``repeat`` nodes of ``op_type`` in one CUDA graph; ``make_inputs(r)`` gives the inputs of node ``r`` (tensors with the
    same name are shared), so that the nodes gather different rows, as the 4 hops of the drafter do."""

    from dspine2_ops.testing import DOMAIN
    from onnx import helper

    inputs, nodes, graph_outputs, all_outputs = {}, [], [], {}
    for r in range(repeat):
        names = []
        for name, tensor in make_inputs(r).items():
            full = f"{name}__{r}" if name in ("cr", "h_q", "pc", "p_dyn", "ids", "g5", "g6", "gd", "sender") else name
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
    proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid(DOMAIN, 1)])
    proto.ir_version = 10
    return GraphRunner(proto, inputs, all_outputs, cuda_graph=True, divisor=repeat)


@pytest.fixture(scope="module")
def big_model():
    """The tables at their real size (the gathers then miss the L2 like in the drafter)."""

    return HopModel(vocab=248320, seed=3)


def test_time_ops(big_model, capsys):
    repeat = 40
    model = big_model
    d = model.draft
    results = {}
    acts = [make_activations(seed=10 + r) for r in range(repeat)]
    chains = [Chain(model, r % 2, acts[r]) for r in range(repeat)]
    hv = d.qsp_hops[1]
    zeros = torch.zeros(64, dtype=torch.int32, device="cuda")

    def run(name, op_type, make_inputs, outputs, attrs=None):
        results[name] = chain_runner(op_type, make_inputs, outputs, attrs or {}, repeat).time_us()

    run(
        "read_gd",
        "Dspine2HopReadGd",
        lambda r: {"h": acts[r]["h"], "norm_w": chains[r].hv["read_norm_w"], "w_gd": chains[r].hv["w_read_gd"]},
        {"sender": ((SENDERS, HIDDEN), BF16), "gd": ((SENDERS, 768), BF16), "flags": ((64,), torch.int32)},
        {"epsilon": EPS},
    )
    run(
        "read_up",
        "Dspine2HopReadUp",
        lambda r: {"sender": chains[r].sender, "gd": chains[r].gd, "w_up": chains[r].hv["read_up_w"]},
        {"h_q": ((SENDERS, HIDDEN), BF16)},
    )
    run(
        "route",
        "Dspine2HopRoute",
        lambda r: {
            "cr": chains[r].cr,
            "h_q": chains[r].h_q,
            "lm_head_w": d.lm_head_w,
            "cluster_ids": d.cluster_token_ids,
            "cluster_novel": d.cluster_is_novel,
            "beta": chains[r].hv["beta"],
            "flags": zeros,
        },
        ROUTE_OUTPUTS,
    )
    run(
        "expect",
        "Dspine2HopExpect",
        lambda r: {
            "pc": chains[r].pc,
            "p_dyn": chains[r].p_dyn,
            "ids": chains[r].ids,
            "embed_w": d.embed_w,
            "raw_e_a": acts[r]["raw_e_a"],
            "h": acts[r]["h"],
            "emb_norm_w": chains[r].hv["emb_norm_w"],
            "state_norm_w": chains[r].hv["state_norm_w"],
            "flags": zeros,
        },
        {"e_in": ((ROWS, HIDDEN), BF16), "a5": ((2 * ROWS, HIDDEN), BF16), "part": ((SENDERS, 32), torch.float32)},
        {"epsilon": EPS},
    )
    run(
        "attn",
        "Dspine2HopAttn",
        lambda r: {
            "g5": chains[r].g5,
            "alibi": d.qsp_alibi,
            "gate_bias": hv["gate_bias"],
            "rec_bias": hv["rec_bias"],
            "u_prev": acts[r]["u_prev"],
        },
        {"u_next": ((ROWS, 512), torch.float32), "a6": ((2 * ROWS, 1024), BF16)},
    )
    run(
        "write",
        "Dspine2HopWrite",
        lambda r: {"h": acts[r]["h"], "g6": chains[r].g6, "write_scale": hv["write_scale"]},
        {"h_wb": ((ROWS, HIDDEN), BF16), "q_steer": ((ROWS, HIDDEN), BF16)},
    )
    with capsys.disabled():
        print("\n  us per op in a chain of 40 (cuda graph): " + ", ".join(f"{k} {v:.2f}" for k, v in results.items()))
        print(f"  custom ops of one hop: {sum(results.values()):.1f} us")


def test_time_hop(model, act, exported, capsys):
    """The exported hop as one CUDA graph (4 GEMMs + 6 custom ops)."""

    out = {}
    for hop in (0, 1):
        proto, inputs, want = exported(hop)
        runner = GraphRunner(
            proto, inputs, outputs_like(dict(zip(["h_wb", "e_in", "u_next", "q_steer"], want, strict=True))), cuda_graph=True
        )
        out[hop] = runner.time_us(runs=100)
    with capsys.disabled():
        print("\n  exported hop as one CUDA graph: " + ", ".join(f"hop {k}: {v:.1f} us" for k, v in out.items()))
