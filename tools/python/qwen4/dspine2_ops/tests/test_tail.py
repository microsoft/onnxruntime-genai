# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Tests of ``Dspine2TailSteps``, the persistent kernel of the seven sequential tail steps (region ``tail``), and of its
INT4 variant ``Dspine2TailStepsQ4``.

The reference is ``regions.tail.reference_steps`` (the math of ``Dspine2Onnx._tail_steps_reference``) over the same
weights (the dequantised ones for the INT4 op). The chain is autoregressive, so the tokens are compared with teacher
forcing: the reference is replayed with the kernel's tokens and must find each of them at (or, for a near tie of the
logits, next to) its own maximum. The activations the kernel leaves in its scratch output (q|k|v of every step, ``x`` of
the last one) are compared as well."""

import functools
import os

import dspine2_quantize as dq
import dspine2_reference as ref
import numpy as np
import pytest
import torch
from dspine2_ops.regions import tail
from dspine2_ops.testing import GraphRunner, OpRunner, export_module, outputs_like

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

EPS = 1e-6
HIDDEN = 2048
CANDIDATES = 1024
SMALL_VOCAB, FULL_VOCAB = 4096, 248320  # token ids of the full vocabulary need 18 bits
OUTPUTS = {
    "tokens": ((tail.ROWS,), torch.int32),
    "scratch": ((tail.SCRATCH_ELEMS,), torch.bfloat16),
    "sync": ((tail.SYNC_WORDS,), torch.int32),
}
Q4_OUTPUTS = {
    "tokens": ((tail.ROWS,), torch.int32),
    "parents": ((tail.ROWS,), torch.int32),
    "log_probs": ((tail.ROWS,), torch.float32),
    "scratch": ((tail.SCRATCH_ELEMS_Q4,), torch.bfloat16),
    "sync": ((tail.SYNC_WORDS,), torch.int32),
}
DYNAMIC = ("h_raw", "candidates", "e_in_last", "u_spine", "anchor")
WEIGHTS = (
    "embed_w", "lm_head_w", "innov_norm_w", "spine_norm_w", "innov_down_w", "innov_up_w", "hn_w", "en_w", "ln_w", "w_gu",
    "w_down", "pfx_norm_w", "w_qkv", "w_o", "alibi",
)  # fmt: skip

# the logit of a token chosen by the kernel may trail the reference maximum by this fraction of the largest |logit|
NEAR_TIE = 5e-3
# elementwise error of the activations, relative to their largest magnitude (BF16 rounding of a long chain)
ACTIVATION_TOL = 0.02


@functools.lru_cache(maxsize=2)
def make_weights(vocab):
    """Synthetic weights of the real shapes (variance preserving, so the activations stay of order one)."""

    g = torch.Generator(device="cuda").manual_seed(1234)

    def randn(*shape, scale=1.0):
        return torch.randn(*shape, device="cuda", generator=g, dtype=torch.bfloat16) * scale

    def linear(rows, cols):
        return randn(rows, cols, scale=cols**-0.5)

    def norm(n):
        return 1.0 + 0.1 * randn(n)

    return {
        "embed_w": randn(vocab, HIDDEN, scale=0.05),
        "lm_head_w": randn(vocab, HIDDEN, scale=0.05),
        "innov_norm_w": norm(HIDDEN),
        "spine_norm_w": norm(512),
        "innov_down_w": linear(384, HIDDEN + 512),
        "innov_up_w": linear(HIDDEN, 384),
        "hn_w": norm(HIDDEN),
        "en_w": norm(HIDDEN),
        "ln_w": norm(HIDDEN),
        "w_gu": linear(2 * HIDDEN, 3 * HIDDEN),
        "w_down": linear(HIDDEN, HIDDEN),
        "pfx_norm_w": norm(HIDDEN),
        "w_qkv": linear(3 * HIDDEN, HIDDEN) * 2,
        "w_o": linear(HIDDEN, HIDDEN),
        "alibi": ref.alibi(ref.TAIL_HEADS, tail.ROWS, "cuda"),
    }


def make_dynamic(seed, vocab):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return {
        "h_raw": (torch.randn(tail.ROWS, HIDDEN, device="cuda", generator=g) * 2).bfloat16(),
        "candidates": torch.stack(
            [torch.randperm(vocab, device="cuda", generator=g)[:CANDIDATES] for _ in range(tail.ROWS)]
        ).int(),
        "e_in_last": (torch.randn(tail.ROWS, HIDDEN, device="cuda", generator=g) * 0.05).bfloat16(),
        "u_spine": torch.randn(tail.ROWS, 512, device="cuda", generator=g),
        "anchor": torch.full((1,), vocab - 1, device="cuda", dtype=torch.int64),  # the last row of the tables
    }


def make_inputs(seed, vocab):
    return {**make_dynamic(seed, vocab), **make_weights(vocab)}


def assert_near(got, want, what):
    err = (got.float() - want.float()).abs().max().item()
    scale = want.float().abs().max().item()
    assert err <= ACTIVATION_TOL * scale, f"{what}: max error {err:.4g} vs max magnitude {scale:.4g}"


def assert_matches_reference(inputs, got, eps=EPS, activations=True):
    """``got``: the outputs of the kernel (``tokens``, and ``scratch`` when ``activations``)."""

    tokens = got["tokens"]
    assert tokens.dtype == torch.int32 and tokens.shape == (tail.ROWS,)
    trace = []
    free_running = tail.reference_steps(*inputs.values(), eps)
    tail.reference_steps(*inputs.values(), eps, forced=tokens, trace=trace)
    candidates = inputs["candidates"].long()
    for s in range(tail.ROWS):
        logits = trace[s]["logits"]
        chosen = logits[candidates[s] == tokens[s].long()]
        assert chosen.numel() == 1, f"step {s}: token {tokens[s].item()} is not one of the candidates"
        gap = (logits.max() - chosen[0]).item()
        assert gap <= NEAR_TIE * logits.abs().max().item(), (
            f"step {s}: token {tokens[s].item()} (reference {free_running[s].item()}) trails the best logit by {gap:.4g}"
        )
    if activations:
        scratch = got["scratch"]
        assert_near(scratch[tail.SCRATCH_QKV : tail.SCRATCH_ELEMS].view(tail.ROWS, -1), torch.stack([t["qkv"] for t in trace]), "q|k|v")
        assert_near(scratch[tail.SCRATCH_X : tail.SCRATCH_X + HIDDEN], trace[-1]["x"], "x of the last step")


def make_runner(inputs, eps=EPS, cuda_graph=False, repeat=1):
    return OpRunner("Dspine2TailSteps", inputs, OUTPUTS, attrs={"epsilon": eps}, cuda_graph=cuda_graph, repeat=repeat)


@pytest.mark.parametrize("cuda_graph", [False, True])
@pytest.mark.parametrize("vocab", [SMALL_VOCAB, FULL_VOCAB])
def test_tail_steps(vocab, cuda_graph):
    inputs = make_inputs(0, vocab)
    got = make_runner(inputs, cuda_graph=cuda_graph).run()
    assert_matches_reference(inputs, got)
    # the free-running reference picks the same tokens unless a near tie flipped one (checked above)
    want = tail.reference_steps(*inputs.values(), EPS)
    assert (got["tokens"] != want).sum().item() <= 1


def test_tail_steps_reuse():
    """The runner binds the tensors by pointer: new inputs are copied in place and the persistent kernel (grid barrier,
    argmax words) must start from a clean state every time; identical inputs give bitwise identical results."""

    inputs = make_inputs(1, SMALL_VOCAB)
    runner = make_runner(inputs, cuda_graph=True)
    first = runner.run()
    assert_matches_reference(inputs, first)
    for seed in (2, 3):
        for name, value in make_dynamic(seed, SMALL_VOCAB).items():
            inputs[name].copy_(value)
        assert_matches_reference(inputs, runner.run())
    for name, value in make_dynamic(1, SMALL_VOCAB).items():
        inputs[name].copy_(value)
    again = runner.run()
    assert torch.equal(again["tokens"], first["tokens"])
    assert torch.equal(again["scratch"], first["scratch"])


def test_tail_steps_exact_tie():
    """Equal logits of two different tokens: the lower candidate index wins, like ``argmax``."""

    inputs = make_inputs(4, SMALL_VOCAB)
    inputs["lm_head_w"] = inputs["lm_head_w"].clone()
    first = tail.reference_steps(*inputs.values(), EPS)[0].item()
    position = (inputs["candidates"][0] == first).nonzero().item()
    twin = inputs["candidates"][0, position + 5].item() if position < CANDIDATES - 5 else None
    if twin is None:
        pytest.skip("the winner sits at the end of the shortlist")
    inputs["lm_head_w"][twin] = inputs["lm_head_w"][first]
    got = make_runner(inputs).run()
    assert got["tokens"][0].item() == first
    assert_matches_reference(inputs, got)
    assert (got["tokens"] != tail.reference_steps(*inputs.values(), EPS)).sum().item() <= 1


@pytest.mark.parametrize("cuda_graph", [False, True])
def test_tail_steps_exported(cuda_graph):
    """The pattern of every region: a module calling the torch op, exported with the translation table, run in ORT."""

    import dspine2_ops.regions.tail  # noqa: F401  registers torch.ops.dspine2.tail_steps

    class Block(torch.nn.Module):
        def forward(
            self, h_raw, candidates, e_in_last, u_spine, anchor, embed_w, lm_head_w, innov_norm_w, spine_norm_w,
            innov_down_w, innov_up_w, hn_w, en_w, ln_w, w_gu, w_down, pfx_norm_w, w_qkv, w_o, alibi,
        ):  # fmt: skip
            return torch.ops.dspine2.tail_steps(
                h_raw, candidates, e_in_last, u_spine, anchor, embed_w, lm_head_w, innov_norm_w, spine_norm_w,
                innov_down_w, innov_up_w, hn_w, en_w, ln_w, w_gu, w_down, pfx_norm_w, w_qkv, w_o, alibi, EPS,
            )  # fmt: skip

    inputs = make_inputs(5, SMALL_VOCAB)
    want = Block()(*inputs.values())
    model = export_module(Block(), tuple(inputs.values()), fused=("tail",), input_names=list(inputs), output_names=["tokens"])
    assert any(node.op_type == "Dspine2TailSteps" and node.domain == "com.dspine2" for node in model.graph.node)
    runner = GraphRunner(model, inputs, outputs_like({"tokens": want}), cuda_graph=cuda_graph)
    got = runner.run()
    assert_matches_reference(inputs, got, activations=False)
    assert (got["tokens"] != want).sum().item() <= 1


def test_tail_steps_time():
    runner = make_runner(make_inputs(6, FULL_VOCAB), cuda_graph=True, repeat=50)
    print(f"\nDspine2TailSteps: {runner.time_us():.1f} us per op inside a 50 node graph")


@pytest.fixture(scope="module")
def real_points():
    """The six saved decode points of the real drafter: the arguments and the tokens of the reference ``_tail_steps``."""

    devkit = pytest.importorskip("devkit", reason="needs the harness in /tmp/dspine_work")
    if not os.path.exists(os.path.join(devkit.WORK, devkit.STATES[0])):
        pytest.skip("the saved decode points are missing")
    module = devkit.load_module()
    draft = module.draft
    attrs = {
        "embed_w": "embed_w", "lm_head_w": "lm_head_w", "innov_norm_w": "innov_norm_w", "spine_norm_w": "spine_norm_w",
        "innov_down_w": "innov_down_w", "innov_up_w": "innov_up_w", "hn_w": "tail_hn_w", "en_w": "tail_en_w",
        "ln_w": "tail_ln_w", "w_gu": "tail_w_gu", "w_down": "tail_down_w", "pfx_norm_w": "tail_pfx_norm_w",
        "w_qkv": "tail_w_qkv", "w_o": "tail_pfx_o_w", "alibi": "tail_alibi",
    }  # fmt: skip
    weights = {name: getattr(draft, attr) for name, attr in attrs.items()}
    points = []
    for state, index in devkit.POINTS:
        inputs, _ = devkit.point_inputs(state, index)
        call = devkit.capture_regions(module, inputs)["_tail_steps"][0]
        points.append((dict(zip(DYNAMIC, (a.detach().contiguous() for a in call["args"]))), call["out"].detach().view(-1)))
    return weights, float(draft.eps), points


def test_tail_steps_real_decode_points(real_points):
    """Real weights and real decode states: the tokens of the reference (0 mismatches of 42, as of the whole drafter)."""

    weights, eps, points = real_points
    inputs = {**{name: value.clone() for name, value in points[0][0].items()}, **weights}
    runner = make_runner(inputs, eps, cuda_graph=True)
    bad = 0
    for dynamic, want in points:
        for name, value in dynamic.items():
            inputs[name].copy_(value)
        got = runner.run()
        bad += (got["tokens"] != want).sum().item()
        assert_matches_reference(inputs, got, eps)
    assert bad <= 1, f"{bad} of {tail.ROWS * len(points)} tokens differ from the reference"
    print(f"\nreal decode points: {bad}/{tail.ROWS * len(points)} token mismatches; {runner.time_us(50):.1f} us per op")


# ---- Dspine2TailStepsQ4: the six big weights as symmetric INT4 (group 32), packed by tail.pack_tail_weights -------------

Q4_INPUTS = {  # input of the BF16 op -> packed input of Dspine2TailStepsQ4, in the order of tail.Q4_KEYS
    "innov_down_w": "innov_down_q", "innov_up_w": "innov_up_q", "w_gu": "w_gu_q", "w_down": "w_down_q",
    "w_qkv": "w_qkv_q", "w_o": "w_o_q",
}  # fmt: skip


def quantize_inputs(inputs):
    """``(inputs of Dspine2TailStepsQ4, inputs of the BF16 op over the dequantised weights)`` of the BF16 inputs."""

    packed = tail.pack_tail_weights(*(inputs[name] for name in Q4_INPUTS))
    dequantised = tail.unpack_tail_weights(packed)
    q4, fake = {}, {}
    for name, value in inputs.items():
        if name in Q4_INPUTS:
            key = tail.Q4_KEYS[list(Q4_INPUTS).index(name)]
            q4[Q4_INPUTS[name]], fake[name] = packed[key], dequantised[key]
        else:
            q4[name] = fake[name] = value
    return q4, fake


@functools.lru_cache(maxsize=2)
def make_q4_weights(vocab):
    return quantize_inputs(make_weights(vocab))


def with_guesses(inputs, p1_logits=None):
    """The inputs of the INT4 op: ``inputs`` with the logits of the first pass behind the anchor (default: no preference)."""

    if p1_logits is None:
        p1_logits = torch.zeros(tail.ROWS, inputs["lm_head_w"].shape[0], device="cuda", dtype=torch.bfloat16)
    out = {}
    for name, value in inputs.items():
        out[name] = value
        if name == "anchor":
            out["p1_logits"] = p1_logits
    return out


def make_q4_runner(inputs, eps=EPS, cuda_graph=False, repeat=1, tree_temperature=0.0, p1_logits=None):
    attrs = {"epsilon": eps, "tree_temperature": tree_temperature}
    inputs = with_guesses(inputs, p1_logits)
    return OpRunner("Dspine2TailStepsQ4", inputs, Q4_OUTPUTS, attrs=attrs, cuda_graph=cuda_graph, repeat=repeat)


def assert_tree_matches_reference(inputs, got, temperature, eps=EPS, noise=None):
    """``got``: tokens, parents and log_probs of the kernel. The reference rebuilds the kernel's own tree: each node must be
    one the best-first search could pick there (or a near tie of it), with the same path probability."""

    tokens, parents = got["tokens"], got["parents"].tolist()
    trace = []
    _, _, want_logp = tail.reference_tree(*inputs.values(), eps, temperature, forced=(tokens, parents), trace=trace, noise=noise)
    spread = max(t["logits"].abs().max().item() for t in trace) / temperature
    depth = [0]
    for node, parent in enumerate(parents):
        assert 0 <= parent <= node, f"node {node + 1} has parent {parent}"
        depth.append(depth[parent] + 1)
        assert depth[-1] <= tail.ROWS
        siblings = [m for m in range(node) if parents[m] == parent]
        assert all(tokens[m] != tokens[node] for m in siblings), f"node {node + 1} repeats a sibling"
        gap = trace[node]["frontier"] - want_logp[node].item()
        assert gap <= 2 * depth[-1] * NEAR_TIE * spread, f"node {node + 1} trails the frontier by {gap:.4g}"
    assert (got["log_probs"] - want_logp).abs().max().item() <= 2 * tail.ROWS * NEAR_TIE * spread
    return depth[1:]


def test_tail_pack_roundtrip():
    """The packed bytes are exactly the INT4 codes and scales of ``quantize_weight(w, 4, "mse")``."""

    weights = make_weights(SMALL_VOCAB)
    packed = tail.pack_tail_weights(*(weights[name] for name in Q4_INPUTS))
    dequantised = tail.unpack_tail_weights(packed)
    for name, key in zip(Q4_INPUTS, tail.Q4_KEYS):
        assert packed[key].dtype == torch.uint8 and packed[key].shape == (tail.q4_packed_bytes(key),)
        assert packed[key].device == weights[name].device
        assert torch.equal(dequantised[key], dq.fake_quantize(weights[name], 4, "mse")), key


@pytest.mark.parametrize("cuda_graph", [False, True])
@pytest.mark.parametrize("vocab", [SMALL_VOCAB, FULL_VOCAB])
def test_tail_steps_q4(vocab, cuda_graph):
    """Against the reference over the dequantised weights, and against the BF16 op fed with them."""

    q4_weights, fake_weights = make_q4_weights(vocab)
    dynamic = make_dynamic(0, vocab)
    fake = {**dynamic, **fake_weights}
    got = make_q4_runner({**dynamic, **q4_weights}, cuda_graph=cuda_graph).run()
    assert_matches_reference(fake, got, activations=False)
    bf16 = make_runner(fake, cuda_graph=cuda_graph).run()
    # a flipped near tie (accepted above) changes the rest of the chain: the first steps must agree
    assert torch.equal(got["tokens"][:3], bf16["tokens"][:3])
    assert got["parents"].tolist() == list(range(tail.ROWS))  # temperature 0: the chain


def test_tail_steps_q4_reuse():
    """CUDA graph replays with new inputs bound by pointer; identical inputs give bitwise identical results."""

    q4_weights, fake_weights = make_q4_weights(SMALL_VOCAB)
    inputs = {**make_dynamic(1, SMALL_VOCAB), **q4_weights}
    fake = {**{name: inputs[name] for name in DYNAMIC}, **fake_weights}  # shares the dynamic tensors
    runner = make_q4_runner(inputs, cuda_graph=True)
    first = runner.run()
    assert_matches_reference(fake, first, activations=False)
    for seed in (2, 3):
        for name, value in make_dynamic(seed, SMALL_VOCAB).items():
            inputs[name].copy_(value)
        assert_matches_reference(fake, runner.run(), activations=False)
    for name, value in make_dynamic(1, SMALL_VOCAB).items():
        inputs[name].copy_(value)
    again = runner.run()
    assert torch.equal(again["tokens"], first["tokens"])
    assert torch.equal(again["log_probs"], first["log_probs"])


@pytest.mark.parametrize("cuda_graph", [False, True])
def test_tail_tree_q4(cuda_graph):
    """Best-first trees from bushy (high temperature) to a chain (low temperature), one graph per temperature."""

    q4_weights, fake_weights = make_q4_weights(FULL_VOCAB)
    shapes = {}
    for temperature in (0.05, 1.0, 1.75, 8.0):
        inputs = {**make_dynamic(0, FULL_VOCAB), **q4_weights}
        fake = {**{name: inputs[name] for name in DYNAMIC}, **fake_weights}  # shares the dynamic tensors
        runner = make_q4_runner(inputs, cuda_graph=cuda_graph, tree_temperature=temperature)
        depths = []
        for seed in range(4):
            for name, value in make_dynamic(seed, FULL_VOCAB).items():
                inputs[name].copy_(value)
            got = runner.run()
            depths.append(assert_tree_matches_reference(fake, got, temperature))
        shapes[temperature] = max(max(d) for d in depths)
    assert shapes[0.05] > shapes[8.0], f"the depth of the trees should fall with the temperature: {shapes}"


def gumbel_noise(key, position, tokens):
    """``Qwen4GumbelNoise`` of src/qwen4_plane/qwen4_sample_noise.h."""

    def mix(x):
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))

    golden = np.uint64(0x9E3779B97F4A7C15)
    with np.errstate(over="ignore"):
        position_key = mix(np.array([key], np.uint64) + golden * np.uint64(position + 1))
        bits = mix(position_key + golden * (tokens.cpu().numpy().astype(np.uint64) + np.uint64(1)))
    v = ((bits >> np.uint64(32)).astype(np.float64) + 0.5) * 2.0**-32
    return torch.tensor(-np.log(-np.log1p(-v)), dtype=torch.float32, device=tokens.device)


@pytest.mark.parametrize("cuda_graph", [False, True])
def test_tail_tree_q4_with_noise(cuda_graph):
    """The candidates are ranked by logit * edge_scale + noise_scale * noise, at temperature 1; zeros mean no noise."""

    q4_weights, fake_weights = make_q4_weights(FULL_VOCAB)
    inputs = {**make_dynamic(0, FULL_VOCAB), **q4_weights, "noise": torch.zeros(4, device="cuda", dtype=torch.int64)}
    fake = {**{name: inputs[name] for name in DYNAMIC}, **fake_weights}
    plain = make_q4_runner({name: value for name, value in inputs.items() if name != "noise"}, tree_temperature=1.75).run()
    runner = make_q4_runner(inputs, cuda_graph=cuda_graph, tree_temperature=1.75)
    quiet = runner.run()
    assert all(torch.equal(quiet[name], plain[name]) for name in ("tokens", "parents", "log_probs"))
    edge_scale, noise_scale = 0.7, 0.5
    scales = int.from_bytes(np.array([edge_scale, noise_scale], np.float32).tobytes(), "little")
    for seed in range(4):
        key, anchor = 0x7123456789ABCDEF + seed, 100000 + seed
        inputs["noise"].copy_(torch.tensor([key, anchor, scales, 0], dtype=torch.int64))
        for name, value in make_dynamic(seed, FULL_VOCAB).items():
            inputs[name].copy_(value)

        def noise(row, ids, logits, key=key, anchor=anchor):
            return logits * edge_scale + noise_scale * gumbel_noise(key, anchor + row + 1, ids)

        assert_tree_matches_reference(fake, runner.run(), 1.0, noise=noise)


@pytest.mark.parametrize("tree_temperature", [0.0, 0.3, 1.75])
def test_tail_q4_guesses_change_only_the_rounds(tree_temperature):
    """The logits of the first pass decide which nodes a round evaluates: useless, misleading and perfect guesses give the
    same proposals, and perfect ones take fewer rounds than seven."""

    q4_weights, _ = make_q4_weights(FULL_VOCAB)
    for seed in range(3):
        dynamic = make_dynamic(seed, FULL_VOCAB)
        want = make_q4_runner({**dynamic, **q4_weights}, tree_temperature=tree_temperature).run()
        g = torch.Generator(device="cuda").manual_seed(seed)
        misleading = torch.randn(tail.ROWS, FULL_VOCAB, device="cuda", generator=g).bfloat16() * 4
        got = make_q4_runner({**dynamic, **q4_weights}, tree_temperature=tree_temperature, p1_logits=misleading).run()
        assert all(torch.equal(got[name], want[name]) for name in ("tokens", "parents", "log_probs"))

        depth, rows = [0], {s: [] for s in range(tail.ROWS)}
        for token, parent in zip(want["tokens"].tolist(), want["parents"].tolist()):
            depth.append(depth[parent] + 1)
            if token not in rows[depth[-1] - 1]:
                rows[depth[-1] - 1].append(token)
        perfect = torch.full((tail.ROWS, FULL_VOCAB), -20.0, device="cuda", dtype=torch.bfloat16)
        candidates = dynamic["candidates"].clone()
        for s, tokens in rows.items():  # the tokens of the tree lead the shortlist
            best = torch.tensor(tokens[:4], device="cuda", dtype=torch.int32)
            others = candidates[s][~torch.isin(candidates[s], best)]
            candidates[s] = torch.cat((best, others))
            perfect[s, best.long()] = -torch.arange(best.numel(), device="cuda").bfloat16()
        inputs = {**dynamic, "candidates": candidates, **q4_weights}
        got = make_q4_runner(inputs, tree_temperature=tree_temperature, p1_logits=perfect).run()
        assert torch.equal(got["tokens"], want["tokens"]) and torch.equal(got["parents"], want["parents"])
        assert got["sync"][1].item() < tail.ROWS, "perfect guesses should save rounds"
        assert want["sync"][1].item() <= tail.ROWS


@pytest.mark.parametrize("tree_temperature", [0.0, 1.75])
@pytest.mark.parametrize("cuda_graph", [False, True])
def test_tail_steps_q4_exported(cuda_graph, tree_temperature):
    """A module calling ``dspine2::tail_steps_q4``, exported with the translation table, run in ORT."""

    class Block(torch.nn.Module):
        def forward(
            self, h_raw, candidates, e_in_last, u_spine, anchor, p1_logits, embed_w, lm_head_w, innov_norm_w, spine_norm_w,
            innov_down_q, innov_up_q, hn_w, en_w, ln_w, w_gu_q, w_down_q, pfx_norm_w, w_qkv_q, w_o_q, alibi,
        ):  # fmt: skip
            return torch.ops.dspine2.tail_steps_q4(
                h_raw, candidates, e_in_last, u_spine, anchor, p1_logits, embed_w, lm_head_w, innov_norm_w, spine_norm_w,
                innov_down_q, innov_up_q, hn_w, en_w, ln_w, w_gu_q, w_down_q, pfx_norm_w, w_qkv_q, w_o_q, alibi, EPS,
                tree_temperature,
            )  # fmt: skip

    q4_weights, fake_weights = make_q4_weights(SMALL_VOCAB)
    dynamic = make_dynamic(5, SMALL_VOCAB)
    inputs, fake = with_guesses({**dynamic, **q4_weights}), {**dynamic, **fake_weights}
    names = ["tokens", "parents", "log_probs"]
    want = dict(zip(names, Block()(*inputs.values())))  # eager: the reference over the dequantised weights
    if not tree_temperature:
        assert torch.equal(want["tokens"], tail.reference_steps(*fake.values(), EPS))
    model = export_module(Block(), tuple(inputs.values()), fused=("tail",), input_names=list(inputs), output_names=names)
    assert any(node.op_type == "Dspine2TailStepsQ4" and node.domain == "com.dspine2" for node in model.graph.node)
    got = GraphRunner(model, inputs, outputs_like(want), cuda_graph=cuda_graph).run()
    # a flipped near tie (accepted by the kernel tests) changes the rest of the tree: the first nodes must agree
    assert torch.equal(got["tokens"][:3], want["tokens"][:3]) and torch.equal(got["parents"][:3], want["parents"][:3])


def test_tail_setup_and_dispatch_int4():
    """``setup`` adds the packed weights as ``tail_q4_*`` only for ``options["tail_weights"] == "int4"`` and the
    dispatch function then calls the Q4 op with the same arguments (eager: bitwise the BF16 dispatch over the
    dequantised weights)."""

    from types import SimpleNamespace

    weights = make_weights(SMALL_VOCAB)
    draft = SimpleNamespace(
        embed_w=weights["embed_w"], lm_head_w=weights["lm_head_w"], innov_norm_w=weights["innov_norm_w"],
        spine_norm_w=weights["spine_norm_w"], innov_down_w=weights["innov_down_w"], innov_up_w=weights["innov_up_w"],
        tail_hn_w=weights["hn_w"], tail_en_w=weights["en_w"], tail_ln_w=weights["ln_w"], tail_w_gu=weights["w_gu"],
        tail_down_w=weights["w_down"], tail_pfx_norm_w=weights["pfx_norm_w"], tail_w_qkv=weights["w_qkv"],
        tail_pfx_o_w=weights["w_o"], tail_alibi=weights["alibi"], eps=EPS,
    )  # fmt: skip
    model = SimpleNamespace(draft=draft, options={}, params={})
    tail.setup(model)
    assert not model.params
    dynamic = (*make_dynamic(7, SMALL_VOCAB).values(), torch.zeros(tail.ROWS, SMALL_VOCAB, device="cuda", dtype=torch.bfloat16))
    bf16 = tail.tail_steps(model, *dynamic)
    model.options = {"tail_weights": "int4"}
    tail.setup(model)
    assert sorted(model.params) == sorted(f"tail_q4_{key}" for key in tail.Q4_KEYS)
    for key in tail.Q4_KEYS:
        param = model.params[f"tail_q4_{key}"]
        assert param.dtype == torch.uint8 and param.shape == (tail.q4_packed_bytes(key),) and not param.requires_grad
    q4 = tail.tail_steps(model, *dynamic)
    fake_draft = SimpleNamespace(**vars(draft))
    for attr, key in zip(
        ("innov_down_w", "innov_up_w", "tail_w_gu", "tail_down_w", "tail_w_qkv", "tail_pfx_o_w"), tail.Q4_KEYS
    ):
        setattr(fake_draft, attr, dq.fake_quantize(getattr(draft, attr), 4, "mse"))
    want = tail.tail_steps(SimpleNamespace(draft=fake_draft, options={}, params={}), *dynamic)
    assert torch.equal(q4, want)
    assert bf16.shape == q4.shape == (tail.ROWS,)


def test_tail_steps_q4_real_decode_points(real_points):
    """Real weights and real decode states: the tokens of the reference over the dequantised weights."""

    weights, eps, points = real_points
    q4_weights, fake_weights = quantize_inputs(weights)
    inputs = {**{name: value.clone() for name, value in points[0][0].items()}, **q4_weights}
    fake = {**{name: inputs[name] for name in DYNAMIC}, **fake_weights}  # shares the dynamic tensors
    runner = make_q4_runner(inputs, eps, cuda_graph=True)
    bad = 0
    for dynamic, _ in points:
        for name, value in dynamic.items():
            inputs[name].copy_(value)
        got = runner.run()
        bad += (got["tokens"] != tail.reference_steps(*fake.values(), eps)).sum().item()
        assert_matches_reference(fake, got, eps)
    assert bad <= 1, f"{bad} of {tail.ROWS * len(points)} tokens differ from the reference"
    print(f"\nreal decode points (INT4): {bad}/{tail.ROWS * len(points)} token mismatches; {runner.time_us(50):.1f} us per op")


def test_tail_int4_whole_drafter_export(tmp_path):
    """The package builder's path: ``Dspine2Onnx(fused=("tail",), options={"tail_weights": "int4"})`` exported whole has
    ONE ``Dspine2TailStepsQ4`` fed by the ``tail_q4_*`` initialisers (the BF16 tail weights are pruned), and ORT (CUDA
    graph) reproduces the tokens of the eager module (the reference over the dequantised weights)."""

    devkit = pytest.importorskip("devkit", reason="needs the harness in /tmp/dspine_work")
    if not os.path.exists(os.path.join(devkit.WORK, devkit.STATES[0])):
        pytest.skip("the saved decode points are missing")
    import onnx
    from dspine2_ops import testing

    onx, _, _, target_kv_scales, build, _ = devkit._imports()
    scales = devkit._cache.setdefault("scales", target_kv_scales())
    module = onx.Dspine2Onnx(
        build(torch.device("cuda")), kv_scales=scales, debug_outputs=True, fused=("tail",), options={"tail_weights": "int4"}
    )
    module = module.cuda().eval()
    inputs, _ = devkit.point_inputs(devkit.STATES[0], 0)
    with torch.no_grad():
        want = module(**inputs)[0].view(-1).tolist()
    path = str(tmp_path / "drafter.onnx")
    devkit.export(module, path)
    del module
    graph = onnx.load(path, load_external_data=False).graph
    names = {init.name for init in graph.initializer}
    assert [node.op_type for node in graph.node if node.op_type.startswith("Dspine2Tail")] == ["Dspine2TailStepsQ4"]
    assert {f"tail_q4_{key}" for key in tail.Q4_KEYS} <= names
    bf16_names = {"innov_down_w", "innov_up_w", "tail_w_gu", "tail_down_w", "tail_w_qkv", "tail_pfx_o_w"}
    assert not names & bf16_names, "the BF16 weights of the INT4 tail must be pruned from the package"
    got = devkit.OrtDrafter(path, testing.DEFAULT_LIB, inputs, cuda_graph=True).run(inputs)
    assert got["draft_candidate_ids"].view(-1).tolist() == want


def test_tail_steps_q4_time():
    q4_weights, _ = make_q4_weights(FULL_VOCAB)
    for temperature in (0.0, 1.75):
        inputs = {**make_dynamic(6, FULL_VOCAB), **q4_weights}
        runner = make_q4_runner(inputs, cuda_graph=True, repeat=50, tree_temperature=temperature)
        print(f"\nDspine2TailStepsQ4, tree temperature {temperature}: {runner.time_us():.1f} us per op inside a 50 node graph")
