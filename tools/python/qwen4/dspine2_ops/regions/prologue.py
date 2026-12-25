# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Region ``prologue``: the rolling GDN tap history and the initialisation of the block states (work package D).

Dispatch functions called by :class:`dspine2_onnx.Dspine2Onnx` when ``"prologue"`` is in ``fused`` (each replaces the
``*_reference`` method of the same name with ``model`` as the first argument):

* ``gdn_history(model, aux_hidden_states, num_rows, gdn_hist, gdn_hist_valid)`` -> (hist_new [2, 3, 2048] bf16,
  hist_valid_new [3], dtype of ``gdn_hist_valid``): the op ``dspine2::pro_gdn_history`` (one kernel).
* ``prologue(model, aux_hidden_states, num_rows, anchor_token)`` -> (raw_e_a [1, 2048] bf16, h [7, 2048] bf16,
  all_ctx_deltas: a tuple of five [1, 2048] bf16 tensors, one per layer, indexed by ``all_ctx_deltas[li]`` like the
  [5, 1, 2048] tensor of the reference): four ops between three GEMM nodes (``ops/pro_prologue.cu``)::

      pro_embed_norm   aux norms of the last accepted row, anchor embedding, its two norms   -> x_a, raw_e_a, e_n
      y_a  = x_a  @ pro_w_a^T    [aux_down | ctx_proj], aux_down padded to the K = 12288 of ctx_proj      [2, 2560]
      pro_mid          silu, aux_up, h_fused, the h norms, context projection residual + norms -> x_c, x_e
      y_c  = x_c  @ pro_w_c^T    [mtp_eh ; si_down]                                                      [2, 5120]
      pro_pack         block diagonal GEMM input of the context injection and the tail up projection -> x_de
      y_de = x_de @ pro_w_de^T   [w_ctx_inject | si_up] (rows 0-4: 5 layers, rows 5-10: the 6 tail slots) [11, 2048]
      pro_finish       anchor row, tail rows (anchor rms * (si_embed + delta)), context deltas   -> h, 5 x delta [1, 2048]

  The GEMM weights are repacked once by :func:`setup` (``model.params['pro_w_a' | 'pro_w_c' | 'pro_w_de']``; the
  originals ``aux_down_w``, ``ctx_proj_w``, ``mtp_eh_w``, ``si_down_w``, ``w_ctx_inject_5_t``, ``si_up`` are then unused
  by the graph); the activations of the GEMMs are BF16 [rows, K] and the weights plain ``F.linear`` weights, so they can
  be quantised like any other projection. Rounding follows ``Dspine2Onnx._prologue_reference`` at every step."""

import dspine2_reference as ref
import torch
import torch.nn.functional as F
from dspine2_onnx import BLOCK_ID_COL, FEATURE_COLS, GDN_COL, H_PREV_COL, HIDDEN, MAX_AUX_ROWS, ROWS

from dspine2_ops.schema import ATTR, custom_op

KEEP_ROWS = 3  # rows of the GDN tap history
TAPS = 5  # aux feature taps = context layers
LATENT = 512  # aux latent and tail latent width
TAPS_COLS = (TAPS + 1) * HIDDEN  # aux taps + h_prev: the reduction width of GEMM A
TAIL_ROWS = ROWS - 1
DE_COLS = TAPS * HIDDEN + TAIL_ROWS * LATENT  # reduction width of GEMM DE

_gdn_history_node = custom_op("Dspine2ProGdnHistory", ["aux", "num_rows", "hist", "hist_valid"], ["hist_new", "valid_new"])
_embed_norm_node = custom_op(
    "Dspine2ProEmbedNorm",
    ["aux", "num_rows", "anchor", "embed", "aux_norm_w", "mtp_ew", "si_ew"],
    ["x_a", "raw_e_a", "e_n"],
    {"epsilon": ATTR.FLOAT},
)
_mid_node = custom_op(
    "Dspine2ProMid",
    ["y_a", "x_a", "e_n", "aux_up", "mtp_hw", "si_hw", "probs", "ctx_norm_w"],
    ["x_c", "x_e"],
    {"epsilon": ATTR.FLOAT},
)
_pack_node = custom_op("Dspine2ProPack", ["y_c", "x_e"], ["x_de"])
_finish_node = custom_op(
    "Dspine2ProFinish", ["y_c", "y_de", "raw_e_a", "si_embed"], ["h"] + [f"delta_{i}" for i in range(TAPS)]
)


# ---- torch ops: eager = the reference math of the kernel, fake = shapes for the exporter ------------------------------


@torch.library.custom_op("dspine2::pro_gdn_history", mutates_args=())
def pro_gdn_history(
    aux: torch.Tensor, num_rows: torch.Tensor, hist: torch.Tensor, hist_valid: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The rolling GDN tap history after this step: rows ``num_rows .. num_rows + 2`` of ``hist`` [2, 3, 2048] followed by
    the eight GDN tap rows of ``aux`` [8, 21504] (and of ``hist_valid`` [3] int32 followed by ones) -> (``hist_new``
    [2, 3, 2048] bf16, ``valid_new`` [3] int32)."""

    fresh = aux[:, GDN_COL:H_PREV_COL].view(MAX_AUX_ROWS, len(ref.GDN_LAYERS), HIDDEN).permute(1, 0, 2)
    select = num_rows + torch.arange(KEEP_ROWS, device=aux.device)
    hist_new = torch.cat((hist, fresh), dim=1).index_select(1, select)
    valid = torch.cat((hist_valid, torch.ones(MAX_AUX_ROWS, dtype=hist_valid.dtype, device=aux.device)))
    return hist_new, valid.index_select(0, select)


@pro_gdn_history.register_fake
def _(aux, num_rows, hist, hist_valid):
    return torch.empty_like(hist), torch.empty_like(hist_valid)


@torch.library.custom_op("dspine2::pro_embed_norm", mutates_args=())
def pro_embed_norm(
    aux: torch.Tensor,
    num_rows: torch.Tensor,
    anchor: torch.Tensor,
    embed: torch.Tensor,
    aux_norm_w: torch.Tensor,
    mtp_ew: torch.Tensor,
    si_ew: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The inputs of GEMM A from the last accepted row of ``aux`` [8, 21504] (row ``num_rows - 1``) and the anchor token
    -> (``x_a`` [2, 12288]: row 0 the five per-tap RMS norms of the feature taps (``aux_norm_w`` [5, 2048]) followed by
    zeros, row 1 the raw taps and ``h_prev`` (taps6); ``raw_e_a`` [1, 2048] the anchor embedding; ``e_n`` [2, 2048] its
    norms with ``mtp_ew`` and ``si_ew``)."""

    row = aux.index_select(0, num_rows - 1)  # [1, W]
    aux_prev = row[:, :FEATURE_COLS].view(TAPS, HIDDEN)
    raw_e_a = F.embedding(anchor, embed)
    x_a = torch.zeros(2, TAPS_COLS, dtype=aux.dtype, device=aux.device)
    x_a[0, :FEATURE_COLS] = ref.rmsnorm(aux_prev, aux_norm_w, eps).reshape(-1)
    x_a[1, :FEATURE_COLS] = aux_prev.reshape(-1)
    x_a[1, FEATURE_COLS:] = row[0, H_PREV_COL:BLOCK_ID_COL]
    return x_a, raw_e_a, torch.cat((ref.rmsnorm(raw_e_a, mtp_ew, eps), ref.rmsnorm(raw_e_a, si_ew, eps)))


@pro_embed_norm.register_fake
def _(aux, num_rows, anchor, embed, aux_norm_w, mtp_ew, si_ew, eps):
    return aux.new_empty(2, TAPS_COLS), aux.new_empty(1, HIDDEN), aux.new_empty(2, HIDDEN)


@torch.library.custom_op("dspine2::pro_mid", mutates_args=())
def pro_mid(
    y_a: torch.Tensor,
    x_a: torch.Tensor,
    e_n: torch.Tensor,
    aux_up: torch.Tensor,
    mtp_hw: torch.Tensor,
    si_hw: torch.Tensor,
    probs: torch.Tensor,
    ctx_norm_w: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The middle of the prologue from the output ``y_a`` [2, 2560] of GEMM A (row 0 the aux_down projection, row 1 the
    context projection ``base_ctx``) -> (``x_c`` [2, 4096] the input of GEMM C: ``[mtp_e | h_mtp]`` and ``[si_e | h_si]``
    with ``h_fused = h_prev + silu(y_a[0, :512]) @ aux_up^T``; ``x_e`` [5, 2048] the normalised context rows
    ``base_ctx + taps6^T @ probs``)."""

    aux_lat = F.silu(y_a[0:1, :LATENT].float()).to(y_a.dtype)
    h_fused = (x_a[1:2, FEATURE_COLS:].float() + F.linear(aux_lat, aux_up).float()).to(y_a.dtype)
    h_mtp = ref.rmsnorm(h_fused, mtp_hw, eps)
    h_si = ref.rmsnorm(h_fused, si_hw, eps)
    x_c = torch.cat((torch.cat((e_n[0:1], h_mtp), dim=1), torch.cat((e_n[1:2], h_si), dim=1)))
    taps6 = x_a[1].view(1, TAPS + 1, HIDDEN)
    res_ctx_5 = torch.matmul(taps6.permute(0, 2, 1), probs).permute(2, 0, 1)  # [5, 1, 2048]
    raw_ctx_5 = (y_a[1:2, LATENT:].unsqueeze(0) + res_ctx_5).view(TAPS, HIDDEN)
    return x_c, ref.rmsnorm(raw_ctx_5, ctx_norm_w, eps)


@pro_mid.register_fake
def _(y_a, x_a, e_n, aux_up, mtp_hw, si_hw, probs, ctx_norm_w, eps):
    return y_a.new_empty(2, 2 * HIDDEN), y_a.new_empty(TAPS, HIDDEN)


@torch.library.custom_op("dspine2::pro_pack", mutates_args=())
def pro_pack(y_c: torch.Tensor, x_e: torch.Tensor) -> torch.Tensor:
    """The block diagonal input ``x_de`` [11, 13312] of GEMM DE: row ``i < 5`` the context row ``x_e[i]`` in the columns
    ``2048 i ..``, row ``5 + g`` the SiLU (rounded to BF16) of the tail latent ``g`` of ``y_c[1, 2048:]`` (the output of
    GEMM C, [2, 5120]) in the columns ``10240 + 512 g ..``; zeros elsewhere."""

    x_de = torch.zeros(TAPS + TAIL_ROWS, DE_COLS, dtype=x_e.dtype, device=x_e.device)
    latent = F.silu(y_c[1, HIDDEN:].float()).to(x_e.dtype).view(TAIL_ROWS, LATENT)
    for i in range(TAPS):
        x_de[i, i * HIDDEN : (i + 1) * HIDDEN] = x_e[i]
    for g in range(TAIL_ROWS):
        x_de[TAPS + g, TAPS * HIDDEN + g * LATENT : TAPS * HIDDEN + (g + 1) * LATENT] = latent[g]
    return x_de


@pro_pack.register_fake
def _(y_c, x_e):
    return x_e.new_empty(TAPS + TAIL_ROWS, DE_COLS)


@torch.library.custom_op("dspine2::pro_finish", mutates_args=())
def pro_finish(
    y_c: torch.Tensor, y_de: torch.Tensor, raw_e_a: torch.Tensor, si_embed: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The block states and the context deltas from the GEMM outputs ``y_c`` [2, 5120] (row 0, columns < 2048: mtp_delta)
    and ``y_de`` [11, 2048] (rows 0-4: the context deltas, rows 5-10: tail_delta) -> (``h`` [7, 2048]: the anchor row
    ``raw_e_a + mtp_delta`` and ``bf16(rms(raw_e_a) * (si_embed + tail_delta))``; then the five context deltas, one
    [1, 2048] tensor per layer: ORT fuses the per-layer indexing of one [5, 1, 2048] output into a Split kernel only
    when the producer has a single output, separate outputs cost nothing)."""

    anchor = raw_e_a + y_c[0:1, :HIDDEN]
    anc_rms = ref.rms(raw_e_a, 1e-6)
    tail = (anc_rms * (si_embed.float() + y_de[TAPS:].float())).to(raw_e_a.dtype)
    return (torch.cat((anchor, tail)), *(y_de[i : i + 1].clone() for i in range(TAPS)))


@pro_finish.register_fake
def _(y_c, y_de, raw_e_a, si_embed):
    return (raw_e_a.new_empty(ROWS, HIDDEN), *(raw_e_a.new_empty(1, HIDDEN) for _ in range(TAPS)))


# ---- translations: aten-level op -> com.dspine2 custom op (merged into the exporter's custom_translation_table) -------


def _translate_gdn_history(aux, num_rows, hist, hist_valid):
    return _gdn_history_node(aux, num_rows, hist, hist_valid, _outputs=2)


def _translate_embed_norm(aux, num_rows, anchor, embed, aux_norm_w, mtp_ew, si_ew, eps: float):
    return _embed_norm_node(aux, num_rows, anchor, embed, aux_norm_w, mtp_ew, si_ew, epsilon=eps, _outputs=3)


def _translate_mid(y_a, x_a, e_n, aux_up, mtp_hw, si_hw, probs, ctx_norm_w, eps: float):
    return _mid_node(y_a, x_a, e_n, aux_up, mtp_hw, si_hw, probs, ctx_norm_w, epsilon=eps, _outputs=2)


def _translate_pack(y_c, x_e):
    return _pack_node(y_c, x_e)


def _translate_finish(y_c, y_de, raw_e_a, si_embed):
    return _finish_node(y_c, y_de, raw_e_a, si_embed, _outputs=1 + TAPS)


TRANSLATIONS = {
    torch.ops.dspine2.pro_gdn_history.default: _translate_gdn_history,
    torch.ops.dspine2.pro_embed_norm.default: _translate_embed_norm,
    torch.ops.dspine2.pro_mid.default: _translate_mid,
    torch.ops.dspine2.pro_pack.default: _translate_pack,
    torch.ops.dspine2.pro_finish.default: _translate_finish,
}


# ---- region functions --------------------------------------------------------------------------------------------------


def setup(model):
    """Repacks the weights of the three GEMMs of :func:`prologue` into ``model.params``:

    * ``pro_w_a`` [2560, 12288] = ``aux_down_w`` (512 rows, K padded from 10240 to 12288 with a copy of real weights: the
      activations there are zero, and zero columns would give all-zero quantisation groups) over ``ctx_proj_w``;
    * ``pro_w_c`` [5120, 4096] = ``mtp_eh_w`` over ``si_down_w``;
    * ``pro_w_de`` [2048, 13312] = ``[w_ctx_inject | si_up]`` with the weights of layer / slot ``i`` in the columns of
      block ``i`` (``w_ctx_inject_5_t`` [5, K, N] and ``si_up`` [6, K, N] transposed to ``N x (blocks K)``)."""

    d = model.draft
    pad = d.ctx_proj_w[:LATENT, FEATURE_COLS:]
    w_a = torch.cat((torch.cat((d.aux_down_w, pad), dim=1), d.ctx_proj_w), dim=0)
    w_c = torch.cat((d.mtp_eh_w, d.si_down_w), dim=0)
    w_e = d.w_ctx_inject_5_t.permute(2, 0, 1).reshape(HIDDEN, TAPS * HIDDEN)
    w_d = d.si_up.permute(2, 0, 1).reshape(HIDDEN, TAIL_ROWS * LATENT)
    w_de = torch.cat((w_e, w_d), dim=1)
    for name, weight in (("pro_w_a", w_a), ("pro_w_c", w_c), ("pro_w_de", w_de)):
        model.params[name] = torch.nn.Parameter(weight.detach().contiguous(), requires_grad=False)


def gdn_history(model, aux_hidden_states, num_rows, gdn_hist, gdn_hist_valid):
    # the kernel handles the int32 validity flags of the production interface; other dtypes are converted around the op
    hist_new, valid_new = torch.ops.dspine2.pro_gdn_history(
        aux_hidden_states, num_rows.long(), gdn_hist, gdn_hist_valid.int()
    )
    return hist_new, valid_new.to(gdn_hist_valid.dtype)


def prologue(model, aux_hidden_states, num_rows, anchor_token):
    d = model.draft
    w = model.params
    num_rows = num_rows.long()
    x_a, raw_e_a, e_n = torch.ops.dspine2.pro_embed_norm(
        aux_hidden_states, num_rows, anchor_token.long(), d.embed_w, d.aux_norm_w5, d.mtp_ew, d.si_ew, d.eps
    )
    y_a = F.linear(x_a, w["pro_w_a"])
    x_c, x_e = torch.ops.dspine2.pro_mid(y_a, x_a, e_n, d.aux_up_w, d.mtp_hw, d.si_hw, d.probs_5x6_t, d.ctx_norm_w, d.eps)
    y_c = F.linear(x_c, w["pro_w_c"])
    x_de = torch.ops.dspine2.pro_pack(y_c, x_e)
    y_de = F.linear(x_de, w["pro_w_de"])
    h, *all_ctx_deltas = torch.ops.dspine2.pro_finish(y_c, y_de, raw_e_a, d.si_embed)
    return raw_e_a, h, tuple(all_ctx_deltas)
