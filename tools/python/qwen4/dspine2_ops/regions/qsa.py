# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Region ``qsa``: the QSA reader over the INT8 target KV cache (work package A).

Dispatch functions called by :class:`dspine2_onnx.Dspine2Onnx` when ``"qsa"`` is in ``fused``:

* ``prepare(model, aux_hidden_states, num_rows, committed_length)`` -> opaque context for ``qsa``
* ``qsa(model, lp, hn_conv, q_steer, qsa_ctx, key, value, li)`` -> (ao [7, 2048] bf16, stats [7, 32] fp32)

Custom ops (kernels in ``ops/qsa_prepare.cu``, ``ops/qsa_inputs.cu`` and ``ops/qsa_core.cu``; the eager implementations are the
reference math of ``Dspine2Onnx._qsa_prepare_reference`` / ``_qsa_reference`` on a compacted key list):

* ``dspine2::qsa_prepare(aux, num_rows, committed)`` -> ``pos_list`` [5, 2048] int32, ``counts`` [5] int32: per QSA layer the
  cache positions it reads (selected blocks then local window, or the whole short history), valid ones first. Attention does
  not depend on the order of the keys, so the validity mask of the reference becomes a count.
* ``dspine2::qsa_inputs(hn_conv, q_steer)`` -> ``x_cat`` [14, 2048] = ``[hn + q_steer; hn + 0.5 * q_steer]`` (the layers with
  a hop steer): one GEMM against the whole qkv weight gives the q part (rows 0..6) and the kv part (rows 7..13).
* ``dspine2::qsa_core(qkv, ...)`` -> ``out`` [7, 4096] bf16 (gated attention output, the ``o_proj`` input), ``stats`` [7, 32]
  fp32: q / k rms norms, rotary embedding, attention over the INT8 cache rows + the 7 block keys + the sink, output gate.

The GEMMs (qkv projection and ``o_proj``) stay ``F.linear`` nodes of the graph."""

import dspine2_onnx as onx
import dspine2_reference as ref
import torch
import torch.nn.functional as F

from dspine2_ops.schema import ATTR, custom_op

ROWS = onx.ROWS
Q_HEADS = ref.QSA_Q_HEADS
KV_HEADS = ref.QSA_KV_HEADS
GROUP = onx.QSA_GROUP
HEAD_DIM = ref.QSA_HEAD_DIM
LAYERS = len(ref.QSA_LAYERS)
SLOTS = ref.K_SEL  # at most N_SPARSE selected + W_LOC window keys, or a history of at most K_SEL tokens
Q_WIDTH = Q_HEADS * 512

_prepare_node = custom_op("Dspine2QsaPrepare", ["aux", "num_rows", "committed"], ["pos_list", "counts"])
_inputs_node = custom_op("Dspine2QsaInputs", ["hn", "steer"], ["x_cat"])
_core_node = custom_op(
    "Dspine2QsaCore",
    [
        "qkv",
        "pos_list",
        "counts",
        "committed",
        "inv_freq",
        "key",
        "value",
        "q_norm",
        "k_norm",
        "q_scale",
        "sink",
        "k_scale",
        "v_scale",
    ],
    ["out", "stats", "partials"],
    {"layer": ATTR.INT, "kv_row": ATTR.INT, "epsilon": ATTR.FLOAT},
)


# ---- qsa_prepare ---------------------------------------------------------------------------------------------------
@torch.library.custom_op("dspine2::qsa_prepare", mutates_args=())
def qsa_prepare(aux: torch.Tensor, num_rows: torch.Tensor, committed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compacted key positions [5, 2048] int32 (zero padded) and the number of valid ones [5] int32 of the QSA layers."""

    row = aux.index_select(0, num_rows - 1)
    halves = row[:, onx.BLOCK_ID_COL :].float().view(LAYERS, 2, onx.GROUPS)
    groups = (halves[:, 0] * 256.0 + halves[:, 1]).long() - 1
    positions, masks = onx.Dspine2Onnx.kv_positions(groups, committed)
    order = torch.sort((~masks).to(torch.int8), dim=1, stable=True).indices[:, :SLOTS]
    compact = positions.gather(1, order) * masks.gather(1, order)
    return compact.to(torch.int32), masks.sum(1).to(torch.int32)


@qsa_prepare.register_fake
def _(aux, num_rows, committed):
    return aux.new_empty((LAYERS, SLOTS), dtype=torch.int32), aux.new_empty((LAYERS,), dtype=torch.int32)


def _translate_prepare(aux, num_rows, committed):
    return _prepare_node(aux, num_rows, committed, _outputs=2)


# ---- qsa_inputs ----------------------------------------------------------------------------------------------------
@torch.library.custom_op("dspine2::qsa_inputs", mutates_args=())
def qsa_inputs(hn: torch.Tensor, steer: torch.Tensor) -> torch.Tensor:
    """``[hn + steer; hn + 0.5 * steer]`` of two [7, 2048] bf16 tensors, each sum rounded to bf16."""

    return torch.cat((hn + steer, hn + 0.5 * steer), dim=0)


@qsa_inputs.register_fake
def _(hn, steer):
    return hn.new_empty((2 * hn.shape[0], hn.shape[1]))


def _translate_inputs(hn, steer):
    return _inputs_node(hn, steer)


# ---- qsa_core ------------------------------------------------------------------------------------------------------
@torch.library.custom_op("dspine2::qsa_core", mutates_args=())
def qsa_core(
    qkv: torch.Tensor,
    pos_list: torch.Tensor,
    counts: torch.Tensor,
    committed: torch.Tensor,
    inv_freq: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    q_scale: torch.Tensor,
    sink: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    layer: int,
    kv_row: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gated attention output [7, 4096] bf16 and stats [7, 32] fp32 of the QSA layer ``layer`` (row of ``pos_list`` /
    ``counts``): ``qkv`` [rows, 9216] bf16 holds the q part (16 heads of [256 q | 256 gate]) in rows 0..6 and the kv part (k
    and v of the two KV heads) in rows ``kv_row`` .. ``kv_row`` + 6."""

    device = qkv.device
    q_raw = qkv[:ROWS, :Q_WIDTH].reshape(ROWS, Q_HEADS, 512)
    kv_src = qkv[kv_row : kv_row + ROWS, Q_WIDTH:]
    q_vec = q_raw[..., :HEAD_DIM].float()
    gate = q_raw[..., HEAD_DIM:]
    k_vec, v_blk = kv_src.reshape(ROWS, 2, KV_HEADS, HEAD_DIM).unbind(1)
    q_normed = ref.rmsnorm(q_vec, q_norm, eps).to(torch.bfloat16)
    k_normed = ref.rmsnorm(k_vec, k_norm, eps)

    angles = (committed + torch.arange(ROWS, device=device)).float()[:, None] * inv_freq
    cos, sin = angles.cos().unsqueeze(-2), angles.sin().unsqueeze(-2)
    heads = torch.cat((q_normed, k_normed), dim=1)
    x1, x2 = heads[..., : ref.QSA_ROTARY_DIM].float().chunk(2, dim=-1)
    rotated = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(torch.bfloat16)
    flat = torch.cat((rotated, heads[..., ref.QSA_ROTARY_DIM :]), dim=-1).reshape(ROWS, -1)
    q_flat, k_flat = flat.split((Q_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM), dim=-1)
    q = (q_flat.view(ROWS, Q_HEADS, HEAD_DIM).float() * q_scale[None]).to(torch.bfloat16)
    k_blk = k_flat.reshape(ROWS, KV_HEADS, HEAD_DIM).float()

    pos = pos_list[layer].long()
    k_all = torch.cat((onx.cache_rows(key, pos, k_scale), k_blk.permute(1, 0, 2)), dim=1)
    v_all = torch.cat((onx.cache_rows(value, pos, v_scale), v_blk.float().permute(1, 0, 2)), dim=1)
    q2 = q.view(ROWS, KV_HEADS, GROUP, HEAD_DIM).permute(1, 0, 2, 3)
    q2 = q2.reshape(KV_HEADS, ROWS * GROUP, HEAD_DIM).float() * 0.0625
    rows = torch.arange(ROWS * GROUP, device=device) // GROUP
    history = (torch.arange(SLOTS, device=device) < counts[layer]).expand(ROWS * GROUP, SLOTS)
    block = torch.arange(ROWS, device=device)[None, :] <= rows[:, None]
    mask = torch.cat((history, block), dim=1)
    scores = torch.matmul(q2, k_all.transpose(1, 2)).masked_fill(~mask, -torch.inf)

    peak = scores.max(-1, keepdim=True).values
    exps = (scores - peak).exp()
    total = exps.sum(-1)
    peak = peak.squeeze(-1)
    lse = peak + total.log()  # logsumexp of history and block, the sink excluded
    sink_f = sink.float().view(KV_HEADS, 1, GROUP).expand(-1, ROWS, -1).reshape(KV_HEADS, -1)
    probs = exps / (total + (sink_f - peak).exp()).unsqueeze(-1)
    mixed = torch.matmul(probs, v_all)
    mixed = mixed.view(KV_HEADS, ROWS, GROUP, HEAD_DIM).permute(1, 0, 2, 3).reshape(ROWS, Q_HEADS, HEAD_DIM)
    out = (mixed * gate.float().sigmoid()).bfloat16().reshape(ROWS, -1)
    lse = lse.view(KV_HEADS, ROWS, GROUP).permute(1, 0, 2).reshape(ROWS, Q_HEADS)
    sink_row = sink.float()
    return out, torch.cat(((sink_row - lse).sigmoid(), (0.1 * lse).tanh()), dim=-1)


@qsa_core.register_fake
def _(qkv, pos_list, counts, committed, inv_freq, key, value, q_norm, k_norm, q_scale, sink, k_scale, v_scale, layer, kv_row, eps):
    return qkv.new_empty((ROWS, Q_HEADS * HEAD_DIM)), qkv.new_empty((ROWS, 2 * Q_HEADS), dtype=torch.float32)


def _translate_core(
    qkv, pos_list, counts, committed, inv_freq, key, value, q_norm, k_norm, q_scale, sink, k_scale, v_scale, layer, kv_row, eps
):
    out, stats, _partials = _core_node(
        qkv,
        pos_list,
        counts,
        committed,
        inv_freq,
        key,
        value,
        q_norm,
        k_norm,
        q_scale,
        sink,
        k_scale,
        v_scale,
        layer=layer,
        kv_row=kv_row,
        epsilon=eps,
        _outputs=3,
    )
    return out, stats


# aten-level op -> translation, merged into the exporter's custom_translation_table
TRANSLATIONS = {
    torch.ops.dspine2.qsa_prepare.default: _translate_prepare,
    torch.ops.dspine2.qsa_inputs.default: _translate_inputs,
    torch.ops.dspine2.qsa_core.default: _translate_core,
}


# ---- dispatch ------------------------------------------------------------------------------------------------------
def prepare(model, aux_hidden_states, num_rows, committed_length):
    pos_list, counts = torch.ops.dspine2.qsa_prepare(aux_hidden_states, num_rows, committed_length)
    return pos_list, counts, committed_length


def qsa(model, lp, hn_conv, q_steer, qsa_ctx, key, value, li):
    pos_list, counts, committed = qsa_ctx
    layer = lp["qsa_lid"]
    if layer not in model.kv_scale_names or key.dtype != torch.int8:
        raise NotImplementedError("region 'qsa' reads the INT8 target KV cache (it needs the kv scales)")
    k_scale, v_scale = model.kv_scale_names[layer]
    if q_steer is None:
        qkv, kv_row = F.linear(hn_conv, lp["qsa_w_qkv"]), 0
    else:
        qkv, kv_row = F.linear(torch.ops.dspine2.qsa_inputs(hn_conv, q_steer), lp["qsa_w_qkv"]), ROWS
    out, stats = torch.ops.dspine2.qsa_core(
        qkv,
        pos_list,
        counts,
        committed,
        model.draft.rope_inv_freq,
        key,
        value,
        lp["qsa_q_norm_1p"],
        lp["qsa_k_norm_1p"],
        lp["qsa_q_scale_1p"],
        lp["qsa_sink"],
        k_scale,
        v_scale,
        li,
        kv_row,
        float(model.draft.eps),
    )
    return F.linear(out, lp["qsa_o_proj"]), stats
