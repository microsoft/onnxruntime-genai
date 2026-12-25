# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Region ``qsa``: the QSA reader kernels against the reference math (the eager bodies of the torch ops)."""

import os
import types

import dspine2_onnx as onx
import dspine2_ops.regions.qsa as qsa_region
import dspine2_reference as ref
import pytest
import torch
import torch.nn.functional as F
from dspine2_ops.testing import GraphRunner, OpRunner, export_module, outputs_like

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

ROWS, LAYERS, SLOTS = 7, 5, 2048
PARTIALS = (2, 56, SLOTS // 64 + 1, 264)  # scratch of the split-KV reduction of Dspine2QsaCore
LAYER_IDS = ref.QSA_LAYERS


def make_aux(committed, num_rows=5, seed=0):
    """aux_hidden_states with random QSA block ids (-1 padded, some beyond the local window, some repeated)."""

    gen = torch.Generator().manual_seed(seed)
    top = max(committed // 4 + 8, 2)
    aux = torch.zeros((onx.MAX_AUX_ROWS, onx.AUX_WIDTH), dtype=torch.bfloat16)
    for row in range(onx.MAX_AUX_ROWS):
        groups = torch.randint(-1, top, (LAYERS, 512), generator=gen)
        groups[:, 400:] = torch.where(torch.rand(LAYERS, 112, generator=gen) < 0.5, -1, groups[:, 400:])
        ids = (groups + 1).clamp_min(0)
        halves = torch.stack((ids // 256, ids % 256), dim=-1).flatten().to(torch.bfloat16)
        aux[row, onx.BLOCK_ID_COL :] = halves
    return aux.cuda(), torch.tensor([num_rows], dtype=torch.int64, device="cuda"), torch.tensor([committed], dtype=torch.int64, device="cuda")


def make_reader(committed, seed=0, q_gain=1.0):
    """Layer constants and an INT8 cache of real shape (``capacity`` rows)."""

    gen = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape):
        return torch.randn(shape, generator=gen, device="cuda")

    capacity = committed + 320
    key = (randn(1, 2, capacity, 256) * 35).round().clamp(-127, 127).to(torch.int8)
    value = (randn(1, 2, capacity, 256) * 30).round().clamp(-127, 127).to(torch.int8)
    return types.SimpleNamespace(
        key=key,
        value=value,
        q_norm=(0.5 + torch.rand(256, generator=gen, device="cuda")) * q_gain,
        k_norm=0.5 + torch.rand(256, generator=gen, device="cuda"),
        q_scale=0.5 + torch.rand(16, 256, generator=gen, device="cuda"),
        sink=randn(16) * 2,
        k_scale=0.002 + 0.1 * torch.rand(2, 1, 256, generator=gen, device="cuda"),
        v_scale=0.01 + 0.6 * torch.rand(2, 1, 256, generator=gen, device="cuda"),
        inv_freq=1.0 / (1e7 ** (torch.arange(0, 64, 2, device="cuda", dtype=torch.float32) / 64)),
        w_qkv=(randn(9216, 2048) * 0.02).bfloat16(),
        w_o=(randn(2048, 4096) * 0.02).bfloat16(),
    )


def core_inputs(reader, qkv, pos_list, counts, committed):
    return {
        "qkv": qkv,
        "pos_list": pos_list,
        "counts": counts,
        "committed": committed,
        "inv_freq": reader.inv_freq,
        "key": reader.key,
        "value": reader.value,
        "q_norm": reader.q_norm,
        "k_norm": reader.k_norm,
        "q_scale": reader.q_scale,
        "sink": reader.sink,
        "k_scale": reader.k_scale,
        "v_scale": reader.v_scale,
    }


def assert_attention_close(got_out, want_out, got_stats, want_stats):
    # the kernel keeps FP32 scores but rounds P to FP16 for the PV product: at most one BF16 ulp, rarely two
    scale = want_out.float().abs().max().item()
    torch.testing.assert_close(got_out.float(), want_out.float(), rtol=2**-6, atol=2**-8 * scale)
    flips = (got_out != want_out).float().mean().item()
    assert flips < 0.15, f"{flips:.3f} of the output elements differ from the reference"
    torch.testing.assert_close(got_stats, want_stats, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("cuda_graph", [False, True])
@pytest.mark.parametrize("committed", [8604, 2049, 2048, 700, 3, 1])
def test_qsa_prepare(committed, cuda_graph):
    aux, num_rows, committed_t = make_aux(committed, num_rows=5, seed=committed)
    runner = OpRunner(
        "Dspine2QsaPrepare",
        {"aux": aux, "num_rows": num_rows, "committed": committed_t},
        {"pos_list": ((LAYERS, SLOTS), torch.int32), "counts": ((LAYERS,), torch.int32)},
        cuda_graph=cuda_graph,
    )
    got = runner.run()
    want_pos, want_counts = qsa_region.qsa_prepare(aux, num_rows, committed_t)
    assert torch.equal(got["counts"], want_counts)
    assert torch.equal(got["pos_list"], want_pos)


@pytest.mark.parametrize("cuda_graph", [False, True])
@pytest.mark.parametrize("committed", [8604, 2049, 2048, 700, 70, 3, 1])
@pytest.mark.parametrize("layer, kv_row", [(0, 0), (3, 7)])
def test_qsa_core(committed, layer, kv_row, cuda_graph):
    torch.manual_seed(committed + layer)
    aux, num_rows, committed_t = make_aux(committed, num_rows=3, seed=committed)
    pos_list, counts = qsa_region.qsa_prepare(aux, num_rows, committed_t)
    reader = make_reader(committed, seed=layer)
    qkv = (torch.randn(ROWS + kv_row, 9216, device="cuda") * 3).bfloat16()
    inputs = core_inputs(reader, qkv, pos_list, counts, committed_t)
    runner = OpRunner(
        "Dspine2QsaCore",
        inputs,
        {"out": ((ROWS, 4096), torch.bfloat16), "stats": ((ROWS, 32), torch.float32), "partials": (PARTIALS, torch.float32)},
        attrs={"layer": layer, "kv_row": kv_row, "epsilon": 1e-6},
        cuda_graph=cuda_graph,
    )
    runner.out_tensors["partials"].fill_(torch.nan)  # slots the kernels do not write must never be read
    got = runner.run()
    want_out, want_stats = qsa_region.qsa_core(*inputs.values(), layer, kv_row, 1e-6)
    assert_attention_close(got["out"], want_out, got["stats"], want_stats)


def test_qsa_core_peaked():
    """Sharp softmax (large scores): the max subtraction and the sink weight must stay accurate."""

    committed = 8604
    aux, num_rows, committed_t = make_aux(committed, num_rows=8, seed=1)
    pos_list, counts = qsa_region.qsa_prepare(aux, num_rows, committed_t)
    reader = make_reader(committed, seed=5, q_gain=6.0)
    qkv = (torch.randn(ROWS, 9216, device="cuda") * 3).bfloat16()
    inputs = core_inputs(reader, qkv, pos_list, counts, committed_t)
    runner = OpRunner(
        "Dspine2QsaCore",
        inputs,
        {"out": ((ROWS, 4096), torch.bfloat16), "stats": ((ROWS, 32), torch.float32), "partials": (PARTIALS, torch.float32)},
        attrs={"layer": 4, "kv_row": 0, "epsilon": 1e-6},
    )
    runner.out_tensors["partials"].fill_(torch.nan)
    got = runner.run()
    want_out, want_stats = qsa_region.qsa_core(*inputs.values(), 4, 0, 1e-6)
    assert_attention_close(got["out"], want_out, got["stats"], want_stats)


@pytest.mark.parametrize("cuda_graph", [False, True])
def test_qsa_inputs(cuda_graph):
    torch.manual_seed(2)
    hn = (torch.randn(ROWS, 2048, device="cuda") * 4).bfloat16()
    steer = torch.randn(ROWS, 2048, device="cuda").bfloat16()
    runner = OpRunner(
        "Dspine2QsaInputs", {"hn": hn, "steer": steer}, {"x_cat": ((2 * ROWS, 2048), torch.bfloat16)}, cuda_graph=cuda_graph
    )
    assert torch.equal(runner.run()["x_cat"], qsa_region.qsa_inputs(hn, steer))


class Reader(torch.nn.Module):
    """The dispatch of region ``qsa`` over parameters of real shapes, as the drafter exports it."""

    def __init__(self, reader, layer_index):
        super().__init__()
        self.layer_index = layer_index
        names = ("w_qkv", "w_o", "q_norm", "k_norm", "q_scale", "sink", "k_scale", "v_scale", "inv_freq")
        for name in names:
            setattr(self, name, torch.nn.Parameter(getattr(reader, name), requires_grad=False))

    def forward(self, aux, num_rows, committed, hn, steer, key, value):
        lp = {
            "qsa_lid": LAYER_IDS[self.layer_index],
            "qsa_w_qkv": self.w_qkv,
            "qsa_o_proj": self.w_o,
            "qsa_q_norm_1p": self.q_norm,
            "qsa_k_norm_1p": self.k_norm,
            "qsa_q_scale_1p": self.q_scale,
            "qsa_sink": self.sink,
        }
        model = types.SimpleNamespace(
            draft=types.SimpleNamespace(rope_inv_freq=self.inv_freq, eps=1e-6),
            kv_scale_names={LAYER_IDS[self.layer_index]: (self.k_scale, self.v_scale)},
        )
        ctx = qsa_region.prepare(model, aux, num_rows, committed)
        return qsa_region.qsa(model, lp, hn, steer, ctx, key, value, self.layer_index)


@pytest.mark.parametrize("cuda_graph", [False, True])
@pytest.mark.parametrize("layer_index", [0, 2])
def test_qsa_exported(layer_index, cuda_graph):
    """prepare + qsa of the dispatch module, exported with the translation table and run in ORT."""

    committed = 5000
    torch.manual_seed(7)
    aux, num_rows, committed_t = make_aux(committed, num_rows=6, seed=3)
    reader = make_reader(committed, seed=layer_index)
    hn = (torch.randn(ROWS, 2048, device="cuda") * 3).bfloat16()
    steer = None if layer_index == 0 else (torch.randn(ROWS, 2048, device="cuda") * 0.5).bfloat16()
    module = Reader(reader, layer_index)
    names = ["aux", "num_rows", "committed", "hn", "steer", "key", "value"]
    example = (aux, num_rows, committed_t, hn, steer, reader.key, reader.value)
    inputs = dict(zip(names, example))
    if steer is None:
        # export_module needs tensors only: the layer without a steer has no such input
        names.remove("steer")
        inputs.pop("steer")
        module.forward = lambda aux, num_rows, committed, hn, key, value, _f=module.forward: _f(aux, num_rows, committed, hn, None, key, value)
        example = tuple(inputs.values())
    want_ao, want_stats = module(*example)
    model = export_module(module, example, fused=("qsa",), input_names=names, output_names=["ao", "stats"])
    kinds = {node.op_type for node in model.graph.node if node.domain == "com.dspine2"}
    assert {"Dspine2QsaPrepare", "Dspine2QsaCore"} <= kinds
    assert ("Dspine2QsaInputs" in kinds) == (steer is not None)
    runner = GraphRunner(model, inputs, outputs_like({"ao": want_ao, "stats": want_stats}), cuda_graph=cuda_graph)
    got = runner.run()
    scale = want_ao.float().abs().max().item()
    torch.testing.assert_close(got["ao"].float(), want_ao.float(), rtol=2**-5, atol=2**-6 * scale)
    torch.testing.assert_close(got["stats"], want_stats, rtol=1e-3, atol=1e-4)


def test_qsa_time():
    """Cost of every op inside a 50 node CUDA graph, at the sizes of an 8k context."""

    committed = 8604
    aux, num_rows, committed_t = make_aux(committed, num_rows=8, seed=4)
    pos_list, counts = qsa_region.qsa_prepare(aux, num_rows, committed_t)
    reader = make_reader(committed, seed=1)
    hn = (torch.randn(ROWS, 2048, device="cuda") * 3).bfloat16()
    qkv = F.linear(torch.cat((hn, hn)), reader.w_qkv)
    outs = {"out": ((ROWS, 4096), torch.bfloat16), "stats": ((ROWS, 32), torch.float32), "partials": (PARTIALS, torch.float32)}
    times = {
        "Dspine2QsaPrepare": OpRunner(
            "Dspine2QsaPrepare",
            {"aux": aux, "num_rows": num_rows, "committed": committed_t},
            {"pos_list": ((LAYERS, SLOTS), torch.int32), "counts": ((LAYERS,), torch.int32)},
            cuda_graph=True,
            repeat=50,
        ).time_us(),
        "Dspine2QsaInputs": OpRunner(
            "Dspine2QsaInputs", {"hn": hn, "steer": hn}, {"x_cat": ((2 * ROWS, 2048), torch.bfloat16)}, cuda_graph=True, repeat=50
        ).time_us(),
        "Dspine2QsaCore": OpRunner(
            "Dspine2QsaCore",
            core_inputs(reader, qkv, pos_list, counts, committed_t),
            outs,
            attrs={"layer": 2, "kv_row": 7, "epsilon": 1e-6},
            cuda_graph=True,
            repeat=50,
        ).time_us(),
    }
    print("\n" + ", ".join(f"{name}: {us:.2f} us" for name, us in times.items()) + " per op inside a 50 node graph")


@pytest.fixture(scope="module")
def real_points():
    """The six saved decode points of the real drafter: arguments and results of the reference ``_qsa_prepare`` / ``_qsa``."""

    devkit = pytest.importorskip("devkit", reason="needs the harness in /tmp/dspine_work")
    if not os.path.exists(os.path.join(devkit.WORK, devkit.STATES[0])):
        pytest.skip("the saved decode points are missing")
    module = devkit.load_module()
    points = []
    for state, index in devkit.POINTS:
        inputs, _ = devkit.point_inputs(state, index)
        calls = devkit.capture_regions(module, inputs)
        points.append((calls["_qsa_prepare"][0], calls["_qsa"]))
    return module, points


@pytest.mark.parametrize("point", range(6))
def test_qsa_real_decode_points(real_points, point):
    """Real weights, INT8 caches and block ids: both kernels against the unfused reference of the drafter."""

    module, points = real_points
    prepare_call, qsa_calls = points[point]
    aux, num_rows, committed = prepare_call["args"]
    positions, masks = prepare_call["out"][:2]
    prepared = OpRunner(
        "Dspine2QsaPrepare",
        {"aux": aux, "num_rows": num_rows, "committed": committed},
        {"pos_list": ((LAYERS, SLOTS), torch.int32), "counts": ((LAYERS,), torch.int32)},
    ).run()
    pos_list, counts = prepared["pos_list"], prepared["counts"]
    for layer in range(LAYERS):
        valid = masks[layer, :, : positions.shape[1]]
        assert (valid == valid[:1]).all(), "the validity of a history key must not depend on the query"
        assert counts[layer].item() == valid[0].sum().item()
        got = torch.sort(pos_list[layer, : counts[layer]].long()).values
        assert torch.equal(got, torch.sort(positions[layer][valid[0]]).values)

    worst_out, worst_stats = 0.0, 0.0
    for call in qsa_calls:
        lp, hn, steer, _ctx, key, value, li = call["args"]
        want_ao, want_stats = call["out"]
        k_scale, v_scale = module.kv_scale_names[lp["qsa_lid"]]
        if steer is None:
            qkv, kv_row = F.linear(hn, lp["qsa_w_qkv"]), 0
        else:
            qkv, kv_row = F.linear(qsa_region.qsa_inputs(hn, steer), lp["qsa_w_qkv"]), ROWS
        reader = types.SimpleNamespace(
            key=key,
            value=value,
            q_norm=lp["qsa_q_norm_1p"],
            k_norm=lp["qsa_k_norm_1p"],
            q_scale=lp["qsa_q_scale_1p"],
            sink=lp["qsa_sink"],
            k_scale=k_scale,
            v_scale=v_scale,
            inv_freq=module.draft.rope_inv_freq,
        )
        runner = OpRunner(
            "Dspine2QsaCore",
            core_inputs(reader, qkv, pos_list, counts, committed),
            {"out": ((ROWS, 4096), torch.bfloat16), "stats": ((ROWS, 32), torch.float32), "partials": (PARTIALS, torch.float32)},
            attrs={"layer": li, "kv_row": kv_row, "epsilon": float(module.draft.eps)},
        )
        runner.out_tensors["partials"].fill_(torch.nan)
        got = runner.run()
        got_ao = F.linear(got["out"], lp["qsa_o_proj"])
        scale = want_ao.float().abs().max().item()
        worst_out = max(worst_out, (got_ao.float() - want_ao.float()).abs().max().item() / scale)
        worst_stats = max(worst_stats, (got["stats"] - want_stats).abs().max().item())
    print(f"\nreal point {point}: o_proj output max |diff| / max |ref| {worst_out:.2e}, stats max |diff| {worst_stats:.2e}")
    assert worst_out < 2**-6
    assert worst_stats < 1e-3
