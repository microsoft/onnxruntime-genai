# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
import os

import dspine2_ops.regions.shortlist as shortlist  # noqa: F401  registers torch.ops.dspine2.sl_topk
import dspine2_reference as ref
import onnx
import onnxruntime as ort
import pytest
import torch
from dspine2_ops.testing import DEFAULT_LIB, DOMAIN, ONNX_TYPE, GraphRunner, cuda_ep_device, export_module, outputs_like
from onnx import helper

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

VOCAB = 248320


def sl_runner(logits, cuda_graph=False, repeat=1):
    """``repeat`` instances of the node pair Dspine2SlTile -> Dspine2SlSelect over ``logits`` (distinct outputs); the
    survivors between the two nodes are a scratch tensor planned by ORT, as in the drafter graph."""

    rows, vocab = logits.shape
    nodes, outputs = [], {}
    for r in range(repeat):
        survivors, candidates = f"survivors__{r}", f"candidates__{r}"
        nodes.append(helper.make_node("Dspine2SlTile", ["logits"], [survivors], domain=DOMAIN))
        nodes.append(helper.make_node("Dspine2SlSelect", [survivors], [candidates], domain=DOMAIN))
        outputs[candidates] = ((rows, 1024), torch.int32)
    graph = helper.make_graph(
        nodes,
        "sl_test",
        [helper.make_tensor_value_info("logits", ONNX_TYPE[logits.dtype], [rows, vocab])],
        [helper.make_tensor_value_info(n, ONNX_TYPE[t], list(s)) for n, (s, t) in outputs.items()],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid(DOMAIN, 1)])
    model.ir_version = 10
    return GraphRunner(model, {"logits": logits}, outputs, cuda_graph=cuda_graph, divisor=repeat, report=["candidates__0"])


def heavy_lanes(x, coarse, gen):
    """Adds large values to random tokens of up to three lanes of every tile. A warp of kernel 1 handles one tile and holds
    the tokens ``(g * tiles + t) * 4 + j`` (g % 32 == lane) of it, so the best keys of such a tile concentrate in a few
    lanes: more than the four per lane that the fast path keeps (the general path), or fewer (the fast path), by tile."""

    rows, vocab = x.shape
    tiles = (vocab + 1023) // 1024
    token = torch.arange(tiles * 1024, device=x.device)
    lane, tile = (token // 4 // tiles) % 32, token // 4 % tiles
    chosen = torch.randint(0, 32, (rows, tiles, 3), device=x.device, generator=gen)
    density = torch.rand(rows, tiles, device=x.device, generator=gen) * 0.4 + 0.02
    heavy = (chosen[:, tile] == lane[None, :, None]).any(-1)
    heavy &= torch.rand(rows, tiles * 1024, device=x.device, generator=gen) < density[:, tile]
    bump = 20 + torch.randn(rows, tiles * 1024, device=x.device, generator=gen)
    if coarse:
        bump = (bump / 4).round() * 4
    return x + torch.where(heavy, bump, torch.zeros_like(bump))[:, :vocab]


def make_logits(kind, rows, vocab, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, vocab, device="cuda", generator=gen)
    if kind == "normal":  # BF16 rounding makes plenty of ties around the 1024th value
        x = x * 3
    elif kind == "wide":  # survivor keys spread over thousands of BF16 codes: the second radix level
        x = x * torch.exp(3 * torch.randn(rows, vocab, device="cuda", generator=gen))
    elif kind == "negative":
        x = -x.abs() - 1
    elif kind == "coarse":  # a handful of distinct values: ties everywhere
        x = (x * 2).round() / 2
    elif kind == "equal":
        x = torch.full_like(x, 1.5)
    elif kind == "lanes":
        x = heavy_lanes(x * 3, False, gen)
    elif kind == "lanes-coarse":
        x = heavy_lanes((x * 2).round() / 2, True, gen)
    return x.bfloat16()


def shape_ok(got, rows, vocab):
    assert got.shape == (rows, 1024) and got.dtype == torch.int32
    assert int(got.min()) >= 0 and int(got.max()) < vocab
    for r in range(rows):
        assert got[r].unique().numel() == 1024  # distinct tokens


def assert_same_selection(logits, got):
    """Ties make the token set ambiguous, the multiset of the selected values is not: compare it with the reference."""

    want = ref.tencent_vocab_topk(logits, 1024)
    got_values = logits.gather(1, got.long()).float().sort(dim=1, descending=True).values
    want_values = logits.gather(1, want.long()).float().sort(dim=1, descending=True).values
    assert torch.equal(got_values, want_values)


@pytest.mark.parametrize("cuda_graph", [False, True])
@pytest.mark.parametrize("kind", ["normal", "wide", "negative", "coarse", "equal", "lanes", "lanes-coarse"])
def test_sl_topk(kind, cuda_graph):
    rows = 7
    logits = make_logits(kind, rows, VOCAB)
    got = sl_runner(logits, cuda_graph).run()["candidates__0"]
    shape_ok(got, rows, VOCAB)
    assert_same_selection(logits, got)
    # the eager implementation breaks ties exactly like the kernel
    assert torch.equal(got, torch.ops.dspine2.sl_topk(logits))


@pytest.mark.parametrize("rows,vocab", [(1, VOCAB), (3, 248321), (2, 131074), (7, 140003)])
def test_sl_topk_shapes(rows, vocab):
    """Other row counts, vocabularies that are not a multiple of 4 (scalar loads) and with a padded last tile."""

    logits = make_logits("normal", rows, vocab, seed=3)
    got = sl_runner(logits).run()["candidates__0"]
    shape_ok(got, rows, vocab)
    assert_same_selection(logits, got)
    assert torch.equal(got, torch.ops.dspine2.sl_topk(logits))


class Steps(torch.nn.Module):
    """The shortlist and the per-step row gathers of the candidates, as the tail of the drafter indexes them."""

    def forward(self, logits):
        candidates = torch.ops.dspine2.sl_topk(logits)
        return tuple(candidates[s].long() for s in range(7))


@pytest.mark.parametrize("cuda_graph", [False, True])
def test_sl_topk_exported(cuda_graph):
    """The torch op exported with its translation and run in ORT."""

    class Block(torch.nn.Module):
        def forward(self, logits):
            return torch.ops.dspine2.sl_topk(logits)

    logits = make_logits("normal", 7, VOCAB, seed=5)
    block = Block()
    want = block(logits)
    model = export_module(block, (logits,), fused=("shortlist",), input_names=["logits"], output_names=["candidates"])
    assert [node.op_type for node in model.graph.node] == ["Dspine2SlTile", "Dspine2SlSelect"]
    runner = GraphRunner(model, {"logits": logits}, outputs_like({"candidates": want}), cuda_graph=cuda_graph)
    assert torch.equal(runner.run()["candidates"], want)


def test_sl_topk_gathers_fuse_into_split(tmp_path):
    """ORT merges the seven row Gathers of the candidates into one Split only if their producer has a single output
    (a scratch output next to the candidates would cost ~10 us of Gather kernels in the drafter graph)."""

    logits = make_logits("normal", 7, VOCAB, seed=6)
    steps = Steps()
    model = export_module(steps, (logits,), fused=("shortlist",), input_names=["logits"])
    options = ort.SessionOptions()
    options.register_custom_ops_library(os.path.abspath(DEFAULT_LIB))
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    options.optimized_model_filepath = str(tmp_path / "optimized.onnx")
    options.log_severity_level = 3
    options.add_provider_for_devices([cuda_ep_device()], {})
    ort.InferenceSession(model.SerializeToString(), options)
    op_types = [node.op_type for node in onnx.load(options.optimized_model_filepath).graph.node]
    assert "Split" in op_types and "Gather" not in op_types, op_types


def test_sl_topk_time():
    logits = make_logits("normal", 7, VOCAB)
    runner = sl_runner(logits, cuda_graph=True, repeat=50)
    print(f"\nDspine2SlTile + Dspine2SlSelect: {runner.time_us():.2f} us per pair inside a 50 pair graph")
