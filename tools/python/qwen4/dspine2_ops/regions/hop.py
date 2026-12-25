# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Region ``hop``: the QSP bridge hop after each of the first four layers (work package E).

Dispatch function called by :class:`dspine2_onnx.Dspine2Onnx` when ``"hop"`` is in ``fused``:

* ``hop(model, hop, h, raw_e_a, u_prev)`` -> (h_wb [7, 2048] bf16, e_in [7, 2048] bf16, u_next [7, 512] fp32,
  q_steer [7, 2048] bf16)

One hop is 4 GEMM nodes (weights are initializers: they stay GEMM nodes for the later INT4 conversion) and 6 custom ops
``dspine2::hop_<name>`` (the eager implementation is the reference math of ``Dspine2Onnx._hop_reference``, so eager
runs, tracing and the exporter see the reference behaviour; the kernels ``ops/hop_*.cu`` are ``Dspine2Hop<Name>``):

    hop_read_gd   RMS norm of the 6 sender rows + gate/up projection of the read MLP (also zeroes the flag buffer)
    hop_read_up   SwiGLU, down projection and residual of the read MLP -> h_q
    GEMM          [lm_head_core; router_w] (weights concatenated by ``setup``) -> core logits + router logits
    hop_route     top-2 clusters, candidate gather + dot products, softmax over core + dynamic slots -> p_core, p_dyn, ids
    GEMM          p_core @ emb_core
    hop_expect    candidate embedding gather + weighted sum, e_in, RMS norms of e_in and h
    GEMM          [w_en_all; w_hn_all] -> k/v/adjacent/gate/steer of e_in and q/gate/context of h
    hop_attn0/hop_attn  causal 8-head attention over the 7 rows, gate, spine update (hops > 0), u_mod and steer inputs
    GEMM          [write_proj (zero padded to K=1024); steer_out] -> write projection + steer projection
    hop_write     write-back of ``h`` (RMS scaled) and the steer projection

Deviations from the reference (which runs the core part of ``pred`` as an FP32 matmul):

* ``pred``: the core part ``p_core @ emb_core`` comes from a BF16 GEMM node, so it is rounded to BF16 before the dynamic
  part is added (the sum is rounded to BF16 again, like the reference).
* The read-MLP kernels stream ``w_read_gd`` / ``read_up_w`` (2 x 3 MB) themselves instead of GEMM nodes.
* ``setup`` adds ``hop_core_router_<i>`` (the core head is duplicated per hop), ``hop_w_enhn_<i>``, ``hop_w_wpss_<i>`` and
  ``hop_emb_core_t`` to ``model.params`` (about 285 MB): GEMMs that share their input are merged into one node.

Everything else rounds exactly like the reference (only the order of the FP32 reductions differs)."""

import dspine2_reference as ref
import torch
import torch.nn.functional as F

from dspine2_ops.schema import ATTR, custom_op

ROWS = 7
SENDERS = ROWS - 1
TOP_CLUSTERS = 2
EN_WIDTH = 5 * ref.HOP_HEADS * ref.HOP_HEAD_DIM  # k, v, adjacent, gate_e, steer

# ---- torch ops: eager = reference math -------------------------------------------------------------------------


@torch.library.custom_op("dspine2::hop_read_gd", mutates_args=())
def hop_read_gd(
    h: torch.Tensor, norm_w: torch.Tensor, w_gd: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``h`` [7, 2048] BF16 -> (``sender`` [6, 2048] the RMS norm of the first 6 rows, ``gd`` [6, 768] its projection by
    ``w_gd`` [768, 2048] (gate = first 384 columns, up = last 384), ``flags`` [64] int32 zeros: the counters the later
    kernels of the hop synchronise their CTAs with)."""

    sender = ref.rmsnorm(h[:SENDERS], norm_w, eps)
    return sender, F.linear(sender, w_gd), torch.zeros(64, dtype=torch.int32, device=h.device)


@hop_read_gd.register_fake
def _(h, norm_w, w_gd, eps):
    return h.new_empty(SENDERS, h.shape[1]), h.new_empty(SENDERS, w_gd.shape[0]), h.new_empty(64, dtype=torch.int32)


@torch.library.custom_op("dspine2::hop_read_up", mutates_args=())
def hop_read_up(sender: torch.Tensor, gd: torch.Tensor, w_up: torch.Tensor) -> torch.Tensor:
    """The query ``h_q`` [6, 2048] = ``sender + down(silu(gate) * up)`` (activation product in FP32 rounded to BF16, BF16
    down projection ``w_up`` [2048, 384] and residual)."""

    gate, up = gd.float().chunk(2, dim=-1)
    return sender + F.linear((F.silu(gate) * up).to(sender.dtype), w_up)


@hop_read_up.register_fake
def _(sender, gd, w_up):
    return torch.empty_like(sender)


@torch.library.custom_op("dspine2::hop_route", mutates_args=())
def hop_route(
    cr: torch.Tensor,
    h_q: torch.Tensor,
    lm_head_w: torch.Tensor,
    cluster_ids: torch.Tensor,
    cluster_novel: torch.Tensor,
    beta: torch.Tensor,
    flags: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``cr`` [6, 8192 + clusters] BF16 = ``h_q`` times [lm_head_core; router_w] (core logits, router logits), ``h_q``
    [6, 2048], the full LM head ``lm_head_w`` [vocab, 2048], the cluster token table ``cluster_ids`` [clusters, 256]
    int64 and its novelty mask ``cluster_novel`` bool, ``beta`` 0-d FP32 temperature, ``flags`` the counters of
    :func:`hop_read_gd` -> (``p_core`` [6, 8192], ``p_dyn`` [6, 512] BF16: softmax over the core logits and the logits
    of the tokens of the 2 best clusters of each sender (``h_q . lm_head_w[id]``, -1e9 for the non novel ones) times
    ``beta``, ``ids`` [6, 512] int32: the candidate tokens)."""

    vocab_core = cr.shape[1] - cluster_ids.shape[0]
    width = TOP_CLUSTERS * cluster_ids.shape[1]
    # the stable sort breaks ties like the kernel (lowest cluster first); torch.topk selects the same set
    order = cr[:, vocab_core:].float().sort(dim=-1, descending=True, stable=True).indices
    clusters = order[:, :TOP_CLUSTERS].flatten()
    ids = cluster_ids.index_select(0, clusters).view(h_q.shape[0], width)
    novel = cluster_novel.index_select(0, clusters).view(h_q.shape[0], width)
    dynamic = torch.matmul(h_q.float().unsqueeze(1), F.embedding(ids, lm_head_w).float().transpose(1, 2)).squeeze(1)
    dynamic = dynamic.masked_fill(~novel, -1.0e9)
    logits = torch.cat((cr[:, :vocab_core].float(), dynamic), dim=-1) * beta
    probs = logits.softmax(-1).bfloat16()
    return probs[:, :vocab_core].contiguous(), probs[:, vocab_core:].contiguous(), ids.int()


@hop_route.register_fake
def _(cr, h_q, lm_head_w, cluster_ids, cluster_novel, beta, flags):
    vocab_core = cr.shape[1] - cluster_ids.shape[0]
    width = TOP_CLUSTERS * cluster_ids.shape[1]
    return (
        cr.new_empty(h_q.shape[0], vocab_core),
        cr.new_empty(h_q.shape[0], width),
        cr.new_empty(h_q.shape[0], width, dtype=torch.int32),
    )


@torch.library.custom_op("dspine2::hop_expect", mutates_args=())
def hop_expect(
    pc: torch.Tensor,
    p_dyn: torch.Tensor,
    ids: torch.Tensor,
    embed_w: torch.Tensor,
    raw_e_a: torch.Tensor,
    h: torch.Tensor,
    emb_norm_w: torch.Tensor,
    state_norm_w: torch.Tensor,
    flags: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The expected embedding of the 6 sender rows: ``pc`` [6, 2048] BF16 (the core part ``p_core @ emb_core``) plus
    ``p_dyn`` [6, 512] times the embeddings ``embed_w`` [vocab, 2048] of the candidate tokens ``ids`` [6, 512] int32
    -> (``e_in`` [7, 2048] BF16: ``raw_e_a`` [1, 2048] followed by the 6 rounded sums, ``a5`` [14, 2048]: the RMS
    norms of ``e_in`` (``emb_norm_w``) and of ``h`` [7, 2048] (``state_norm_w``), the input of the ``en``/``hn``
    projections). ``flags``: counters of :func:`hop_read_gd`."""

    dynamic = torch.matmul(p_dyn.float().unsqueeze(1), F.embedding(ids.long(), embed_w).float()).squeeze(1)
    e_in = torch.cat((raw_e_a, (pc.float() + dynamic).bfloat16()), dim=0)
    return e_in, torch.cat((ref.rmsnorm(e_in, emb_norm_w, eps), ref.rmsnorm(h, state_norm_w, eps)), dim=0)


@hop_expect.register_fake
def _(pc, p_dyn, ids, embed_w, raw_e_a, h, emb_norm_w, state_norm_w, flags, eps):
    return h.new_empty(ROWS, h.shape[1]), h.new_empty(2 * ROWS, h.shape[1])


def _spine(g5, alibi, gate_bias, rec_bias, u_prev):
    """The attention over the 7 rows of ``g5`` [14, 4096] (``en_all`` = columns 0..2559 of the first 7 rows, ``hn_all`` =
    columns 2560.. of the last 7 rows) -> (``u_next`` [7, 512] FP32, ``a6`` [14, 1024] BF16: the inputs of the write and
    steer projections ``[u_mod | 0]`` and ``[steer | u_next]`` of the first and last 7 rows)."""

    q, gate_q, context = g5[ROWS:, EN_WIDTH:].float().chunk(3, dim=-1)
    k, v, adjacent, gate_e, steer = g5[:ROWS, :EN_WIDTH].chunk(5, dim=-1)

    def heads(x):
        return x.view(ROWS, ref.HOP_HEADS, ref.HOP_HEAD_DIM).transpose(0, 1)

    causal = torch.ones(ROWS, ROWS, dtype=torch.bool, device=g5.device).tril()
    scores = torch.matmul(heads(q), heads(k.float()).transpose(1, 2)) * 0.125 + alibi
    probs = scores.masked_fill(~causal, -torch.inf).softmax(-1)
    prefix = torch.matmul(probs, heads(v.float())).transpose(0, 1).reshape(ROWS, -1)
    gate = torch.sigmoid(gate_q + gate_e.float() + gate_bias)
    u_next = gate * (prefix + adjacent.float())
    if rec_bias is not None:
        u_next = rec_bias.sigmoid() * u_prev + u_next
    u_mod = (u_next * (1.0 + context.tanh())).bfloat16()
    a6 = torch.cat((F.pad(u_mod, (0, u_mod.shape[1])), torch.cat((steer, u_next.bfloat16()), dim=-1)), dim=0)
    return u_next, a6


@torch.library.custom_op("dspine2::hop_attn0", mutates_args=())
def hop_attn0(g5: torch.Tensor, alibi: torch.Tensor, gate_bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The attention of hop 0 (no spine input); ``alibi`` [8, 7, 7] FP32, ``gate_bias`` [512] FP32: see :func:`_spine`."""

    return _spine(g5, alibi, gate_bias, None, None)


@hop_attn0.register_fake
def _(g5, alibi, gate_bias):
    return g5.new_empty(ROWS, gate_bias.shape[0], dtype=torch.float32), g5.new_empty(2 * ROWS, 2 * gate_bias.shape[0])


@torch.library.custom_op("dspine2::hop_attn", mutates_args=())
def hop_attn(
    g5: torch.Tensor, alibi: torch.Tensor, gate_bias: torch.Tensor, rec_bias: torch.Tensor, u_prev: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The attention of the hops > 0: as :func:`hop_attn0` plus the spine ``sigmoid(rec_bias) * u_prev`` ([7, 512] FP32)."""

    return _spine(g5, alibi, gate_bias, rec_bias, u_prev)


@hop_attn.register_fake
def _(g5, alibi, gate_bias, rec_bias, u_prev):
    return g5.new_empty(ROWS, gate_bias.shape[0], dtype=torch.float32), g5.new_empty(2 * ROWS, 2 * gate_bias.shape[0])


@torch.library.custom_op("dspine2::hop_write", mutates_args=())
def hop_write(h: torch.Tensor, g6: torch.Tensor, write_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``h`` [7, 2048] and ``g6`` [14, 4096] (the write projection ``wproj`` = columns 0..2047 of the first 7 rows, the steer
    projection = columns 2048.. of the last 7 rows), ``write_scale`` 0-d FP32 -> (``h_wb`` [7, 2048] BF16: ``h`` plus
    ``rms(h) * write_scale * wproj``, the steer projection ``q_steer`` [7, 2048])."""

    width = h.shape[1]
    wproj = g6[:ROWS, :width]
    h_wb = (h.float() + ref.rms(h, 1e-30) * write_scale * wproj.float()).to(torch.bfloat16)
    return h_wb, g6[ROWS:, width:].contiguous()


@hop_write.register_fake
def _(h, g6, write_scale):
    return torch.empty_like(h), torch.empty_like(h)


# ---- ONNX translations ------------------------------------------------------------------------------------------

_read_gd_node = custom_op(
    "Dspine2HopReadGd", ["h", "norm_w", "w_gd"], ["sender", "gd", "flags"], {"epsilon": ATTR.FLOAT}
)
_read_up_node = custom_op("Dspine2HopReadUp", ["sender", "gd", "w_up"], ["h_q"])
# ``dyn`` (the dynamic logits passed between the CTAs of the kernel) and ``part`` (the partial sums of squares of ``e_in``)
# are scratch outputs, dropped by the translations
_route_node = custom_op(
    "Dspine2HopRoute",
    ["cr", "h_q", "lm_head_w", "cluster_ids", "cluster_novel", "beta", "flags"],
    ["p_core", "p_dyn", "ids", "dyn"],
)
_expect_node = custom_op(
    "Dspine2HopExpect",
    ["pc", "p_dyn", "ids", "embed_w", "raw_e_a", "h", "emb_norm_w", "state_norm_w", "flags"],
    ["e_in", "a5", "part"],
    {"epsilon": ATTR.FLOAT},
)
_attn0_node = custom_op("Dspine2HopAttn0", ["g5", "alibi", "gate_bias"], ["u_next", "a6"])
_attn_node = custom_op("Dspine2HopAttn", ["g5", "alibi", "gate_bias", "rec_bias", "u_prev"], ["u_next", "a6"])
_write_node = custom_op("Dspine2HopWrite", ["h", "g6", "write_scale"], ["h_wb", "q_steer"])


def _translate_read_gd(h, norm_w, w_gd, eps: float):
    return _read_gd_node(h, norm_w, w_gd, epsilon=eps, _outputs=3)


def _translate_read_up(sender, gd, w_up):
    return _read_up_node(sender, gd, w_up)


def _translate_route(cr, h_q, lm_head_w, cluster_ids, cluster_novel, beta, flags):
    p_core, p_dyn, ids, _ = _route_node(cr, h_q, lm_head_w, cluster_ids, cluster_novel, beta, flags, _outputs=4)
    return p_core, p_dyn, ids


def _translate_expect(pc, p_dyn, ids, embed_w, raw_e_a, h, emb_norm_w, state_norm_w, flags, eps: float):
    e_in, a5, _ = _expect_node(
        pc, p_dyn, ids, embed_w, raw_e_a, h, emb_norm_w, state_norm_w, flags, epsilon=eps, _outputs=3
    )
    return e_in, a5


def _translate_attn0(g5, alibi, gate_bias):
    return _attn0_node(g5, alibi, gate_bias, _outputs=2)


def _translate_attn(g5, alibi, gate_bias, rec_bias, u_prev):
    return _attn_node(g5, alibi, gate_bias, rec_bias, u_prev, _outputs=2)


def _translate_write(h, g6, write_scale):
    return _write_node(h, g6, write_scale, _outputs=2)


# aten-level op -> translation, merged into the exporter's custom_translation_table
TRANSLATIONS = {
    torch.ops.dspine2.hop_read_gd.default: _translate_read_gd,
    torch.ops.dspine2.hop_read_up.default: _translate_read_up,
    torch.ops.dspine2.hop_route.default: _translate_route,
    torch.ops.dspine2.hop_expect.default: _translate_expect,
    torch.ops.dspine2.hop_attn0.default: _translate_attn0,
    torch.ops.dspine2.hop_attn.default: _translate_attn,
    torch.ops.dspine2.hop_write.default: _translate_write,
}


# ---- weights and dispatch ---------------------------------------------------------------------------------------


def setup(model):
    """Add the merged GEMM weights of the hops to ``model.params`` (GEMMs that share their input are one node):

    * ``hop_core_router_<i>`` [core vocab + clusters, 2048]: the core LM head followed by the router of the hop,
    * ``hop_emb_core_t`` [2048, core vocab]: the transposed core embedding (``p_core @ emb_core`` as ``F.linear``),
    * ``hop_w_enhn_<i>`` [4096, 2048]: ``w_en_all`` followed by ``w_hn_all``,
    * ``hop_w_wpss_<i>`` [4096, 1024]: ``write_proj`` zero padded to 1024 input columns, followed by ``steer_out``."""

    d = model.draft

    def add(name, tensor):
        model.params[name] = torch.nn.Parameter(tensor.detach().contiguous(), requires_grad=False)

    add("hop_emb_core_t", d.emb_core.t())
    for i, hv in enumerate(d.qsp_hops):
        add(f"hop_core_router_{i}", torch.cat((d.lm_head_core, hv["router_w"]), dim=0))
        add(f"hop_w_enhn_{i}", torch.cat((hv["w_en_all"], hv["w_hn_all"]), dim=0))
        padded = F.pad(hv["write_proj"], (0, hv["steer_out"].shape[1] - hv["write_proj"].shape[1]))
        add(f"hop_w_wpss_{i}", torch.cat((padded, hv["steer_out"]), dim=0))


def hop(model, hop, h, raw_e_a, u_prev):
    d = model.draft
    hv = d.qsp_hops[hop]
    w = model.params
    ops = torch.ops.dspine2
    sender, gd, flags = ops.hop_read_gd(h, hv["read_norm_w"], hv["w_read_gd"], d.eps)
    h_q = ops.hop_read_up(sender, gd, hv["read_up_w"])
    cr = F.linear(h_q, w[f"hop_core_router_{hop}"])
    p_core, p_dyn, ids = ops.hop_route(cr, h_q, d.lm_head_w, d.cluster_token_ids, d.cluster_is_novel, hv["beta"], flags)
    pc = F.linear(p_core, w["hop_emb_core_t"])
    e_in, a5 = ops.hop_expect(pc, p_dyn, ids, d.embed_w, raw_e_a, h, hv["emb_norm_w"], hv["state_norm_w"], flags, d.eps)
    g5 = F.linear(a5, w[f"hop_w_enhn_{hop}"])
    if hop == 0:
        u_next, a6 = ops.hop_attn0(g5, d.qsp_alibi, hv["gate_bias"])
    else:
        u_next, a6 = ops.hop_attn(g5, d.qsp_alibi, hv["gate_bias"], hv["rec_bias"], u_prev)
    g6 = F.linear(a6, w[f"hop_w_wpss_{hop}"])
    h_wb, q_steer = ops.hop_write(h, g6, hv["write_scale"])
    return h_wb, e_in, u_next, q_steer
