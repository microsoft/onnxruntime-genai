# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Region ``tail``: the seven sequential tail steps over the candidate shortlist (work package C).

Dispatch function called by :class:`dspine2_onnx.Dspine2Onnx` when ``"tail"`` is in ``fused``:

* ``tail_steps(model, h_raw, candidates, e_in_last, u_spine, anchor_token)`` -> tokens [7] int32

The whole chain (embedding gathers, innovation correction, tail block with its seven-step ALiBi attention, exact logits
of the shortlist and the argmax) is ONE persistent kernel, ``Dspine2TailSteps`` (``ops/tail_steps.cu``): the M = 1 GEMVs
of the steps are streamed through shared memory by the bulk copy engine and separated by software grid barriers, so
neither the kernel launches nor the weight streams of the sequential steps leave gaps.

``dspine2::tail_steps`` is a custom op whose eager implementation is the reference math of
``Dspine2Onnx._tail_steps_reference`` over explicit weights (so eager runs, tracing and the exporter see the reference
behaviour), with a fake implementation for the exporter and a translation to the kernel.

INT4 variant: with ``Dspine2Onnx(options={"tail_weights": "int4"})`` the six big GEMV weights (``innov_down_w``,
``innov_up_w``, ``tail_w_gu``, ``tail_down_w``, ``tail_w_qkv``, ``tail_pfx_o_w``) are quantised to symmetric 4 bits
(group of 32 inputs, BF16 scale, ``dspine2_quantize.quantize_weight(w, 4, "mse")``) and packed by
:func:`pack_tail_weights` into uint8 initialisers ``tail_q4_<name>`` (:func:`setup`, called by the exporter) that feed
``Dspine2TailStepsQ4`` (``ops/tail_steps_q4.cu``, torch op ``dspine2::tail_steps_q4``) instead of the BF16 op. The
BF16 weights are left to the other consumers (the embedding and lm_head tables are still gathered from the BF16
initialisers), and without the option nothing changes.

Tree: the INT4 op also drafts a best-first tree of seven nodes for the cost of the chain (``options["tree_temperature"]``
> 0, see :func:`reference_tree`); ``tail_steps`` then returns the parents and path probabilities of the nodes as well."""

import dspine2_quantize as dq
import dspine2_reference as ref
import torch
import torch.nn.functional as F

from dspine2_ops.schema import ATTR, custom_op

ROWS = 7

# the scratch output of the kernel (BF16 elements; ``ops/tail_steps.cu`` keeps the activations passed between its
# phases there): lat [384], h_base, act, m, x [2048 each], then q|k|v of every step [7, 6144]
SCRATCH_X = 384 + 3 * 2048
SCRATCH_QKV = SCRATCH_X + 2048
SCRATCH_ELEMS = SCRATCH_QKV + ROWS * 6144
# of the INT4 kernel: the activations of the 4 nodes of a round, their candidate logits (float) and q|k|v of up to 28 nodes
SCRATCH_ELEMS_Q4 = 4 * (384 + 6 * 2048 + 2 * 1024) + 4 * ROWS * 6144
SYNC_WORDS = 64  # grid barrier counter and the packed argmax keys of the steps

# ---- torch op: eager = reference math ----------------------------------------------------------------------------


def reference_step(
    s, token, path, qkv_nodes, h_raw, candidates, e_in_last, spine, embed_w, lm_head_w, innov_norm_w, innov_down_w,
    innov_up_w, hn_w, en_w, ln_w, w_gu, w_down, pfx_norm_w, w_qkv, w_o, alibi, eps,
):  # fmt: skip
    """The tail step of ``token`` [1] in block row ``s``: ``(x [1, 2048], logits [1024])`` of ``candidates[s]``. ``path``
    lists the ``s`` earlier nodes the step attends to besides itself (indices into ``qkv_nodes``, the q|k|v [1, 6144] of the
    nodes so far, to which the step appends its own)."""

    e, w = F.embedding(token, embed_w), F.embedding(token, lm_head_w)
    diff = ref.rmsnorm(e - e_in_last[s : s + 1], innov_norm_w, eps)
    in_lat = F.silu(F.linear(torch.cat((diff, spine[s : s + 1]), dim=-1), innov_down_w).float()).bfloat16()
    h_base = h_raw[s : s + 1] + F.linear(in_lat, innov_up_w)
    joint = torch.cat((ref.rmsnorm(h_base, hn_w, eps), ref.rmsnorm(e, en_w, eps), ref.rmsnorm(w, ln_w, eps)), dim=-1)
    m = h_base + ref.swiglu(joint, w_gu, w_down)
    qkv_nodes.append(F.linear(ref.rmsnorm(m, pfx_norm_w, eps), w_qkv))
    visible = torch.stack([qkv_nodes[node] for node in (*path, len(qkv_nodes) - 1)])  # [s + 1, 1, 6144]
    q, k, v = visible.view(s + 1, 3, ref.TAIL_HEADS, ref.TAIL_HEAD_DIM).float().permute(1, 2, 0, 3).unbind(0)
    scores = torch.matmul(q[:, -1:], k.transpose(1, 2)) * ref.TAIL_HEAD_DIM**-0.5
    probs = (scores + alibi[:, s : s + 1, : s + 1]).softmax(-1)
    x = m + F.linear(torch.matmul(probs, v).reshape(1, -1).bfloat16(), w_o)
    logits = torch.matmul(x.float(), F.embedding(candidates[s].long(), lm_head_w).float().t())
    return x, logits.reshape(-1)


def reference_steps(
    h_raw, candidates, e_in_last, u_spine, anchor_token, embed_w, lm_head_w, innov_norm_w, spine_norm_w, innov_down_w,
    innov_up_w, hn_w, en_w, ln_w, w_gu, w_down, pfx_norm_w, w_qkv, w_o, alibi, eps, forced=None, trace=None,
):  # fmt: skip
    """The reference math of ``Dspine2Onnx._tail_steps_reference`` over explicit weights. ``forced`` (tokens [7]) feeds
    those tokens back instead of the arguments of the maxima (teacher forcing) and ``trace`` (a list) receives, per step,
    ``{"qkv": [6144], "x": [2048], "logits": [1024]}`` -- both for the tests of the kernel."""

    weights = (embed_w, lm_head_w, innov_norm_w, innov_down_w, innov_up_w, hn_w, en_w, ln_w, w_gu, w_down, pfx_norm_w,
               w_qkv, w_o, alibi, eps)  # fmt: skip
    cur_tok = anchor_token
    out_toks, qkv_nodes = [], []
    spine = ref.rmsnorm(u_spine.bfloat16(), spine_norm_w, eps)
    for s in range(ROWS):
        x, logits = reference_step(s, cur_tok, range(s), qkv_nodes, h_raw, candidates, e_in_last, spine, *weights)
        chosen = candidates[s].long()[logits.argmax(-1, keepdim=True)]
        cur_tok = chosen if forced is None else forced[s : s + 1].long()
        out_toks.append(chosen)
        if trace is not None:
            trace.append({"qkv": qkv_nodes[-1].reshape(-1), "x": x.reshape(-1), "logits": logits})
    return torch.cat(out_toks).int()


def reference_tree(
    h_raw, candidates, e_in_last, u_spine, anchor_token, embed_w, lm_head_w, innov_norm_w, spine_norm_w, innov_down_w,
    innov_up_w, hn_w, en_w, ln_w, w_gu, w_down, pfx_norm_w, w_qkv, w_o, alibi, eps, temperature, forced=None, trace=None,
    noise=None,
):  # fmt: skip
    """The best-first tree of ``Dspine2TailStepsQ4`` (see ``DSpine2Draft.tail_tree``): ``(tokens, parents, log_probs)`` [7]
    of the seven proposals, node 0 being the anchor. ``temperature`` 0 is the greedy chain of :func:`reference_steps`.
    ``forced`` (tokens [7], parents [7]) builds that tree instead, and ``trace`` (a list) receives per step the node's
    ``{"path", "qkv", "x", "logits", "log_probs" [1024], "frontier"}``: the frontier is the best log probability of a node
    that could have been picked. ``noise(row, ids, logits)`` replaces the logits of a block row's candidates, see the input
    ``noise`` of the op."""

    weights = (embed_w, lm_head_w, innov_norm_w, innov_down_w, innov_up_w, hn_w, en_w, ln_w, w_gu, w_down, pfx_norm_w,
               w_qkv, w_o, alibi, eps)  # fmt: skip
    spine = ref.rmsnorm(u_spine.bfloat16(), spine_norm_w, eps)
    qkv_nodes, paths = [], [()]
    tokens, parents, path_logp = [anchor_token.view(1).long()], [], [0.0]
    children = []  # per evaluated node: the log probabilities [1024] of its candidates that are not in the tree yet
    for node in range(ROWS):
        s = len(paths[node])
        x, logits = reference_step(s, tokens[node], paths[node], qkv_nodes, h_raw, candidates, e_in_last, spine, *weights)
        if noise is not None:
            logits = noise(s, candidates[s], logits)
        logq = (logits / (temperature or 1.0)).log_softmax(-1)
        children.append(logq.clone())
        best = [path_logp[n] + float(children[n].max()) for n in range(node + 1)]
        parent = max(range(node + 1), key=lambda n: (best[n], -n)) if temperature else node
        if trace is not None:
            trace.append({"path": (*paths[node], node), "qkv": qkv_nodes[-1].reshape(-1), "x": x.reshape(-1),
                          "logits": logits, "log_probs": logq, "frontier": max(best) if temperature else best[node]})  # fmt: skip
        ids = candidates[len(paths[parent])].long()
        unit = children[parent].argmax(-1, keepdim=True)
        if forced is not None:
            parent = int(forced[1][node])
            ids = candidates[len(paths[parent])].long()
            unit = (ids == int(forced[0][node])).nonzero().view(-1)[:1]
        path_logp.append(path_logp[parent] + float(children[parent][unit]))
        children[parent][unit] = -torch.inf
        tokens.append(ids[unit])
        parents.append(parent)
        paths.append((*paths[parent], parent))
    device = h_raw.device
    return (
        torch.cat(tokens[1:]).int(),
        torch.tensor(parents, dtype=torch.int32, device=device),
        torch.tensor(path_logp[1:], dtype=torch.float32, device=device),
    )


@torch.library.custom_op("dspine2::tail_steps", mutates_args=())
def tail_steps_op(
    h_raw: torch.Tensor,
    candidates: torch.Tensor,
    e_in_last: torch.Tensor,
    u_spine: torch.Tensor,
    anchor_token: torch.Tensor,
    embed_w: torch.Tensor,
    lm_head_w: torch.Tensor,
    innov_norm_w: torch.Tensor,
    spine_norm_w: torch.Tensor,
    innov_down_w: torch.Tensor,
    innov_up_w: torch.Tensor,
    hn_w: torch.Tensor,
    en_w: torch.Tensor,
    ln_w: torch.Tensor,
    w_gu: torch.Tensor,
    w_down: torch.Tensor,
    pfx_norm_w: torch.Tensor,
    w_qkv: torch.Tensor,
    w_o: torch.Tensor,
    alibi: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """``h_raw`` [7, 2048] BF16, ``candidates`` [7, 1024] int32, ``e_in_last`` [7, 2048] BF16, ``u_spine`` [7, 512] FP32 and
    the anchor token [1] int64 -> the 7 chosen tokens [7] int32 (see ``Dspine2Onnx._tail_steps_reference``)."""

    return reference_steps(
        h_raw, candidates, e_in_last, u_spine, anchor_token, embed_w, lm_head_w, innov_norm_w, spine_norm_w,
        innov_down_w, innov_up_w, hn_w, en_w, ln_w, w_gu, w_down, pfx_norm_w, w_qkv, w_o, alibi, eps,
    )  # fmt: skip


@tail_steps_op.register_fake
def _(h_raw, candidates, e_in_last, u_spine, anchor_token, *weights_and_eps):
    return h_raw.new_empty(ROWS, dtype=torch.int32)


# ---- ONNX translation ---------------------------------------------------------------------------------------------

# the activations passed between the phases of the kernel (BF16 scratch) and its grid barrier / argmax words (int32) are
# scratch outputs, dropped by the translation
_steps_node = custom_op(
    "Dspine2TailSteps",
    [
        "h_raw", "candidates", "e_in_last", "u_spine", "anchor", "embed_w", "lm_head_w", "innov_norm_w", "spine_norm_w",
        "innov_down_w", "innov_up_w", "hn_w", "en_w", "ln_w", "w_gu", "w_down", "pfx_norm_w", "w_qkv", "w_o", "alibi",
    ],
    ["tokens", "scratch", "sync"],
    {"epsilon": ATTR.FLOAT},
)  # fmt: skip


def _translate_steps(*args):
    *tensors, eps = args
    tokens, _, _ = _steps_node(*tensors, epsilon=eps, _outputs=3)
    return tokens


# ---- INT4 weights: Dspine2TailStepsQ4 -----------------------------------------------------------------------------

Q4_KEYS = ("innov_down", "innov_up", "w_gu", "w_down", "w_qkv", "w_o")  # the packed weights, in the order of the kernel
Q4_GROUP = 32  # inputs per quantisation group = the unit of the layout
Q4_TILE = 16  # output rows of a tensor core tile
Q4_BLOCK_WORDS = 72  # one (tile, group) block = 288 B: 32 lanes x 2 k16 steps of codes + 8 words of scales
Q4_CTAS = 128  # the layout assigns the tiles to the 128 CTAs of the kernel (a GPU with >= 128 SMs, sm_90)
# per weight: shape [n, k], CTAs that own tiles, chunks (one bulk copy of a warp each) per CTA, tiles per chunk, warps
# that split the k groups of a chunk (the layout is [cta][chunk][warp][tile][group of the warp][block])
Q4_SPECS = {
    "innov_down": dict(n=384, k=2560, ctas=24, chunks=1, tpc=1, warps=16),
    "innov_up": dict(n=2048, k=384, ctas=128, chunks=1, tpc=1, warps=12),
    "w_gu": dict(n=4096, k=6144, ctas=128, chunks=2, tpc=1, warps=16),  # chunk 0 = gate tile c, chunk 1 = up tile 128 + c
    "w_down": dict(n=2048, k=2048, ctas=128, chunks=1, tpc=1, warps=16),
    "w_qkv": dict(n=6144, k=2048, ctas=128, chunks=1, tpc=3, warps=16),
    "w_o": dict(n=2048, k=2048, ctas=128, chunks=1, tpc=1, warps=16),
}


def q4_packed_bytes(name):
    s = Q4_SPECS[name]
    return s["ctas"] * s["chunks"] * s["warps"] * s["tpc"] * (s["k"] // Q4_GROUP // s["warps"]) * Q4_BLOCK_WORDS * 4


def _q4_tile_index(name):
    """[ctas, chunks, tiles per chunk] -> the row tile (16 rows) of the weight"""
    s = Q4_SPECS[name]
    c = torch.arange(s["ctas"]).view(-1, 1, 1)
    ch = torch.arange(s["chunks"]).view(1, -1, 1)
    j = torch.arange(s["tpc"]).view(1, 1, -1)
    return c + Q4_CTAS * ch + 0 * j if name == "w_gu" else c * s["tpc"] + j + 0 * ch


def _q4_slot_shifts(device):
    # nibble slot i = pair + 4 e (pair = half + 2 kk of the MMA registers a0..a3, e = low / high element of the pair) sits
    # at bit 3 + 4 i of the (cyclic) 32-bit word: a rotation by 4 pair puts both elements of a pair on the mantissa bits
    # 3..6 of the two BF16 halves
    half = torch.arange(2, device=device).view(2, 1, 1)
    kk = torch.arange(2, device=device).view(1, 2, 1)
    e = torch.arange(2, device=device).view(1, 1, 2)
    return 3 + 4 * (half + 2 * kk + 4 * e)  # [half, kk, e]


def _q4_pack_weight(name, weight, method="mse"):
    s = Q4_SPECS[name]
    n, k = s["n"], s["k"]
    if tuple(weight.shape) != (n, k):
        raise ValueError(f"{name}: expected shape {(n, k)}, got {tuple(weight.shape)}")
    device = weight.device
    codes, scales = dq.quantize_weight(weight, 4, method)  # [n, k/32, 16] bytes (two nibbles, value m - 8), [n, k/32] BF16
    codes, scales = codes.to(device), scales.to(device)
    bits = scales.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    if bool((bits & 3).any()):
        raise ValueError("the scales must be 'short' (two zero mantissa bits): 16 s and 24 s are exact in BF16")
    nib = torch.stack((codes & 15, codes >> 4), dim=-1).reshape(n, k).to(torch.int64)
    tiles, groups = n // Q4_TILE, k // Q4_GROUP
    x = nib.view(tiles, 2, 8, groups, 2, 2, 4, 2)  # [tile, half, g, group, ks, kk, t, e]
    v = (x << _q4_slot_shifts(device).view(1, 2, 1, 1, 1, 2, 1, 2)).sum(dim=(1, 5, 7))  # [tile, g, group, ks, t]
    word = (v & 0xFFFFFFFF) | (v >> 32)  # the slot at bits 31..34 wraps around
    word = word.permute(0, 2, 1, 4, 3).reshape(tiles, groups, 32, 2)  # [tile, group, lane = 4 g + t, ks]
    s16 = (scales.float() * 16).to(torch.bfloat16).contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    s16 = s16.view(tiles, 2, 8, groups)
    scale_words = (s16[:, 0] | (s16[:, 1] << 16)).permute(0, 2, 1)  # [tile, group, g]: 16 s of the rows g | g + 8
    blocks = torch.cat((word.reshape(tiles, groups, 64), scale_words), dim=-1)  # [tile, group, 72] (uint32 in int64)
    sel = blocks[_q4_tile_index(name).to(device)]  # [ctas, chunks, tpc, group, 72]
    per_warp = groups // s["warps"]
    sel = sel.view(s["ctas"], s["chunks"], s["tpc"], s["warps"], per_warp, Q4_BLOCK_WORDS).permute(0, 1, 3, 2, 4, 5)
    words = sel.reshape(-1)
    return torch.stack([(words >> (8 * i)) & 255 for i in range(4)], dim=-1).to(torch.uint8).reshape(-1)


def _q4_unpack_weight(name, packed):
    """The BF16 weight [n, k] that the packed bytes represent (the fake-quantised weight)."""

    s = Q4_SPECS[name]
    n, k = s["n"], s["k"]
    device = packed.device
    tiles, groups = n // Q4_TILE, k // Q4_GROUP
    per_warp = groups // s["warps"]
    b = packed.view(-1, 4).to(torch.int64)
    words = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16) | (b[:, 3] << 24)
    sel = words.view(s["ctas"], s["chunks"], s["warps"], s["tpc"], per_warp, Q4_BLOCK_WORDS).permute(0, 1, 3, 2, 4, 5)
    sel = sel.reshape(s["ctas"], s["chunks"], s["tpc"], groups, Q4_BLOCK_WORDS)
    blocks = torch.zeros(tiles, groups, Q4_BLOCK_WORDS, dtype=torch.int64, device=device)
    blocks[_q4_tile_index(name).to(device)] = sel
    word = blocks[..., :64].reshape(tiles, groups, 8, 4, 2)  # [tile, group, g, t, ks]
    scale_words = blocks[..., 64:]  # [tile, group, g]
    sh = _q4_slot_shifts(device).view(1, 1, 1, 1, 1, 2, 2, 2)  # [..., half, kk, e]
    w = word.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
    rot = ((w >> sh) | (w << (32 - sh))) & 15  # [tile, group, g, t, ks, half, kk, e]
    # element (row = 16 tile + 8 half + g, k = 32 group + 16 ks + 8 kk + 2 t + e)
    nib = rot.permute(0, 5, 2, 1, 4, 6, 3, 7).reshape(n, k)
    lo = (scale_words & 0xFFFF).to(torch.int16)  # BF16 bits of 16 * scale of the row g
    hi = ((scale_words >> 16) & 0xFFFF).to(torch.int16)  # ... of the row g + 8
    sc16 = torch.stack((lo, hi), dim=1).permute(0, 1, 3, 2).reshape(n, groups)
    scale = sc16.view(torch.bfloat16).float() / 16
    return ((nib.float() - 8).view(n, groups, Q4_GROUP) * scale.unsqueeze(-1)).reshape(n, k).to(torch.bfloat16)


def pack_tail_weights(innov_down_w, innov_up_w, w_gu, w_down, w_qkv, w_o, method="mse"):
    """The six big weights of the tail ([384, 2560], [2048, 384], [4096, 6144], [2048, 2048], [6144, 2048], [2048, 2048],
    BF16, ``F.linear`` layout) as the uint8 [bytes] tensors of ``Dspine2TailStepsQ4``: a dict ``name -> tensor`` over
    :data:`Q4_KEYS` on the device of the weights (``q4_packed_bytes(name)`` bytes each, 29.9 MB in all). The codes and
    scales are those of ``dspine2_quantize.quantize_weight(w, 4, method)``."""

    weights = dict(zip(Q4_KEYS, (innov_down_w, innov_up_w, w_gu, w_down, w_qkv, w_o)))
    return {name: _q4_pack_weight(name, w.detach(), method) for name, w in weights.items()}


def unpack_tail_weights(packed):
    """The inverse of :func:`pack_tail_weights`: the BF16 (fake-quantised) weights ``name -> [n, k]``."""

    return {name: _q4_unpack_weight(name, packed[name]) for name in Q4_KEYS}


@torch.library.custom_op("dspine2::tail_steps_q4", mutates_args=())
def tail_steps_q4_op(
    h_raw: torch.Tensor,
    candidates: torch.Tensor,
    e_in_last: torch.Tensor,
    u_spine: torch.Tensor,
    anchor_token: torch.Tensor,
    p1_logits: torch.Tensor,
    embed_w: torch.Tensor,
    lm_head_w: torch.Tensor,
    innov_norm_w: torch.Tensor,
    spine_norm_w: torch.Tensor,
    innov_down_q: torch.Tensor,
    innov_up_q: torch.Tensor,
    hn_w: torch.Tensor,
    en_w: torch.Tensor,
    ln_w: torch.Tensor,
    w_gu_q: torch.Tensor,
    w_down_q: torch.Tensor,
    pfx_norm_w: torch.Tensor,
    w_qkv_q: torch.Tensor,
    w_o_q: torch.Tensor,
    alibi: torch.Tensor,
    eps: float,
    tree_temperature: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The inputs of :func:`tail_steps_op` with the six big weights as the packed uint8 tensors of
    :func:`pack_tail_weights` -> ``(tokens, parents, log_probs)`` [7] of :func:`reference_tree` (eager: the reference math
    over the dequantised weights). ``p1_logits`` [7, vocab] BF16 are the logits of the first pass, whose best four tokens
    lead every row of ``candidates``: the kernel evaluates several nodes at once and guesses with them which ones it will
    need, so they decide how many rounds it takes and not what it returns."""

    w = unpack_tail_weights(
        dict(zip(Q4_KEYS, (innov_down_q, innov_up_q, w_gu_q, w_down_q, w_qkv_q, w_o_q)))
    )
    return reference_tree(
        h_raw, candidates, e_in_last, u_spine, anchor_token, embed_w, lm_head_w, innov_norm_w, spine_norm_w,
        w["innov_down"], w["innov_up"], hn_w, en_w, ln_w, w["w_gu"], w["w_down"], pfx_norm_w, w["w_qkv"], w["w_o"], alibi, eps,
        tree_temperature,
    )  # fmt: skip


@tail_steps_q4_op.register_fake
def _(h_raw, candidates, e_in_last, u_spine, anchor_token, p1_logits, *weights_and_attributes):
    return (
        h_raw.new_empty(ROWS, dtype=torch.int32),
        h_raw.new_empty(ROWS, dtype=torch.int32),
        h_raw.new_empty(ROWS, dtype=torch.float32),
    )


_steps_q4_node = custom_op(
    "Dspine2TailStepsQ4",
    [
        "h_raw", "candidates", "e_in_last", "u_spine", "anchor", "p1_logits", "embed_w", "lm_head_w", "innov_norm_w", "spine_norm_w",
        "innov_down_q", "innov_up_q", "hn_w", "en_w", "ln_w", "w_gu_q", "w_down_q", "pfx_norm_w", "w_qkv_q", "w_o_q", "alibi",
    ],
    ["tokens", "parents", "log_probs", "scratch", "sync"],
    {"epsilon": ATTR.FLOAT, "tree_temperature": ATTR.FLOAT},
)  # fmt: skip


def _translate_steps_q4(*args):
    *tensors, eps, tree_temperature = args
    return _steps_q4_node(*tensors, epsilon=eps, tree_temperature=tree_temperature, _outputs=5)[:3]


# aten-level op -> translation, merged into the exporter's custom_translation_table
TRANSLATIONS = {
    torch.ops.dspine2.tail_steps.default: _translate_steps,
    torch.ops.dspine2.tail_steps_q4.default: _translate_steps_q4,
}


# ---- exporter hook and dispatch function -------------------------------------------------------------------------


def _int4(model):
    return getattr(model, "options", {}).get("tail_weights") == "int4"


def tree_temperature(model) -> float:
    """``options["tree_temperature"]``: the softmax temperature that ranks the nodes of a draft tree, 0 for a chain."""

    return float(getattr(model, "options", {}).get("tree_temperature", 0.0))


def setup(model):
    """With ``options["tail_weights"] == "int4"``: adds the packed INT4 weights of :func:`pack_tail_weights` to
    ``model.params`` as ``tail_q4_innov_down``, ``tail_q4_innov_up``, ``tail_q4_w_gu``, ``tail_q4_w_down``,
    ``tail_q4_w_qkv`` and ``tail_q4_w_o`` (uint8 [bytes]; they become the initialisers of the same names). The scale
    search of ``dspine2_quantize.quantize_weight`` is ``options.get("tail_quant_method", "mse")`` (``"mse"`` or ``"max"``)."""

    if not _int4(model):
        if tree_temperature(model):
            raise ValueError("the draft tree needs the 4-bit tail (options['tail_weights'] = 'int4')")
        return
    d = model.draft
    method = model.options.get("tail_quant_method", "mse")
    packed = pack_tail_weights(
        d.innov_down_w, d.innov_up_w, d.tail_w_gu, d.tail_down_w, d.tail_w_qkv, d.tail_pfx_o_w, method=method
    )
    for name, tensor in packed.items():
        model.params[f"tail_q4_{name}"] = torch.nn.Parameter(tensor.contiguous(), requires_grad=False)


def tail_steps(model, h_raw, candidates, e_in_last, u_spine, anchor_token, p1_logits):
    """tokens [7] of the chain, or ``(tokens, parents, log_probs)`` [7] of the tree when the model drafts trees."""

    d = model.draft
    if _int4(model):
        q = {name: model.params[f"tail_q4_{name}"] for name in Q4_KEYS}
        nodes = torch.ops.dspine2.tail_steps_q4(
            h_raw, candidates, e_in_last, u_spine, anchor_token, p1_logits, d.embed_w, d.lm_head_w, d.innov_norm_w, d.spine_norm_w,
            q["innov_down"], q["innov_up"], d.tail_hn_w, d.tail_en_w, d.tail_ln_w, q["w_gu"], q["w_down"],
            d.tail_pfx_norm_w, q["w_qkv"], q["w_o"], d.tail_alibi, d.eps, tree_temperature(model),
        )  # fmt: skip
        return nodes if tree_temperature(model) else nodes[0]
    return torch.ops.dspine2.tail_steps(
        h_raw,
        candidates,
        e_in_last,
        u_spine,
        anchor_token,
        d.embed_w,
        d.lm_head_w,
        d.innov_norm_w,
        d.spine_norm_w,
        d.innov_down_w,
        d.innov_up_w,
        d.tail_hn_w,
        d.tail_en_w,
        d.tail_ln_w,
        d.tail_w_gu,
        d.tail_down_w,
        d.tail_pfx_norm_w,
        d.tail_w_qkv,
        d.tail_pfx_o_w,
        d.tail_alibi,
        d.eps,
    )
