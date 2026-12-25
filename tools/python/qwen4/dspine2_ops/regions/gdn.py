# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Region ``gdn``: the gated-delta-net reader over the committed recurrent state (work package B).

Dispatch function called by :class:`dspine2_onnx.Dspine2Onnx` when ``"gdn"`` is in ``fused``:

* ``gdn(model, lp, hn_conv, q_steer, tap_rows, bnd_valid, state)`` -> [7, 2048] bf16

The ~75 nodes of ``_gdn_reference`` per layer become two custom kernels around two GEMMs::

    x = gdn_prep(hn_conv, q_steer, tap_rows, state)      # [17, 2048] = [bf16(hn + steer); hn; tap]   (also warms L2)
    y = F.linear(x, w_all)                               # w_all = cat(w_q, w_z) / cat(w_q, w_kvzab)  ONE weight pass
    out = gdn_core_ro / gdn_core_wy(y, valid, state, ...)   # conv, normalisation, state reads, delta rule, norm * gate
    F.linear(out, out_proj)

The ``w_all`` weights are repacked once by :func:`setup` (``w_qkv_bnd`` = cat(w_q, w_kv) is not needed any more: the three
tap rows go through the same weights as the block rows). Every op below is the torch definition of the fused kernel
(its eager body is the reference math, so eager parity runs need no kernel); ``TRANSLATIONS`` maps them to the
``com.dspine2`` kernels of ``ops/gdn_prep.cu`` / ``ops/gdn_core.cu``."""

import dspine2_reference as ref
import torch
import torch.nn.functional as F

from dspine2_ops.schema import ATTR, custom_op

ROWS = ref.NUM_PROPOSALS
HEAD = ref.GDN_HEAD_DIM
K_DIM = ref.GDN_K_HEADS * HEAD
V_DIM = ref.GDN_V_HEADS * HEAD
TAP_ROWS = 3
PROJ_ROWS = 2 * ROWS + TAP_ROWS
HIDDEN = K_DIM
SCALE = HEAD**-0.5

_prep_node = custom_op("Dspine2GdnPrep", ["hn_conv", "q_steer", "tap_rows", "state"], ["x"], {"has_steer": ATTR.INT})
_core_ro_node = custom_op("Dspine2GdnCoreRo", ["y", "valid", "state", "conv_w", "norm_w"], ["out"], {"eps": ATTR.FLOAT})
_core_wy_node = custom_op(
    "Dspine2GdnCoreWy", ["y", "valid", "state", "conv_w", "norm_w", "a_log", "dt_bias"], ["out"], {"eps": ATTR.FLOAT}
)


@torch.library.custom_op("dspine2::gdn_prep", mutates_args=())
def gdn_prep(hn_conv: torch.Tensor, q_steer: torch.Tensor, tap_rows: torch.Tensor, state: torch.Tensor, has_steer: bool) -> torch.Tensor:
    """The rows of the reader GEMM: ``[hn_conv + q_steer (hn_conv if not has_steer); hn_conv; tap_rows]`` [17, 2048] bf16.
    ``state`` only lets the kernel warm the L2 cache with the recurrent state."""

    first = hn_conv + q_steer if has_steer else hn_conv
    return torch.cat((first, hn_conv, tap_rows), dim=0)


@gdn_prep.register_fake
def _(hn_conv, q_steer, tap_rows, state, has_steer):
    return hn_conv.new_empty((PROJ_ROWS, HIDDEN))


def _normalize_head(x: torch.Tensor) -> torch.Tensor:
    # x * rsqrt(sum(x^2) + 1e-6) over the 128 channels of every head (Dspine2Onnx._normalize_head)
    return ref.rmsnorm(x, torch.full((HEAD,), HEAD**-0.5, device=x.device), 1e-6 / HEAD)


def _core_reference(y, valid, state, conv_w, norm_w, a_log, dt_bias, eps: float, wy: bool) -> torch.Tensor:
    """``Dspine2Onnx._gdn_reference`` from the projection ``y`` [17, N] up to (excluding) the output projection."""

    from dspine2_onnx import gdn_conv  # not at import time: dspine2_onnx imports the regions lazily as well

    repeat = ref.GDN_V_HEADS // ref.GDN_K_HEADS
    block, tap = slice(ROWS, 2 * ROWS), slice(2 * ROWS, PROJ_ROWS)
    if wy:
        conv_in = torch.cat((y[:ROWS, :K_DIM], y[block, K_DIM : 2 * K_DIM + V_DIM]), dim=-1)
        boundary = y[tap, : 2 * K_DIM + V_DIM]
        z = y[block, 2 * K_DIM + V_DIM : 2 * K_DIM + 2 * V_DIM]
        a = y[block, 2 * K_DIM + 2 * V_DIM : 2 * K_DIM + 2 * V_DIM + ref.GDN_V_HEADS]
        b = y[block, 2 * K_DIM + 2 * V_DIM + ref.GDN_V_HEADS :]
        decay = -a_log.exp() * F.softplus(a.float() + dt_bias)
        beta = b.float().sigmoid()
    else:
        conv_in, boundary, z = y[:ROWS, :K_DIM], y[tap, :K_DIM], y[block, K_DIM : K_DIM + V_DIM]
    projected = gdn_conv(conv_in, boundary, valid, conv_w)
    q = _normalize_head(projected[:, :K_DIM].view(ROWS, ref.GDN_K_HEADS, HEAD))
    q = q.repeat_interleave(repeat, dim=1).transpose(0, 1)  # [32, rows, 128]
    state_t = state.transpose(1, 2)  # [32, K, V]
    r_q = torch.matmul(q, state_t)
    if not wy:
        o_s = r_q * SCALE
    else:
        eye = torch.eye(ROWS, device=y.device)
        k = _normalize_head(projected[:, K_DIM : 2 * K_DIM].view(ROWS, ref.GDN_K_HEADS, HEAD))
        k = k.repeat_interleave(repeat, dim=1).transpose(0, 1)
        v = projected[:, 2 * K_DIM :].view(ROWS, ref.GDN_V_HEADS, HEAD).transpose(0, 1)
        r_k = torch.matmul(k, state_t)
        cumulative = decay.cumsum(0)  # [rows, 32]
        diff = cumulative.t()
        pd = (diff[:, :, None] - diff[:, None, :]).exp().tril(-1)
        kk = torch.matmul(k, k.transpose(1, 2))
        qk = torch.matmul(q * SCALE, k.transpose(1, 2))
        beta_h = beta.t()
        lower = kk * beta_h[:, :, None] * pd
        lower2 = lower @ lower
        lower4 = lower2 @ lower2
        inverse = (eye - lower) @ (eye + lower2) @ (eye + lower4)
        exp_h = cumulative.exp().t()[:, :, None]
        rhs = (v - r_k * exp_h) * beta_h[:, :, None]
        delta = inverse @ rhs
        intra = (qk * (pd + eye)) @ delta
        o_s = (r_q * SCALE) * exp_h + intra
    o_s = o_s.transpose(0, 1)  # [rows, 32, 128]
    z = z.reshape(ROWS, ref.GDN_V_HEADS, HEAD)
    out = ref.rmsnorm(o_s, norm_w, eps) * z.float().sigmoid()
    return out.to(torch.bfloat16).flatten(1)


@torch.library.custom_op("dspine2::gdn_core_ro", mutates_args=())
def gdn_core_ro(y: torch.Tensor, valid: torch.Tensor, state: torch.Tensor, conv_w: torch.Tensor, norm_w: torch.Tensor, eps: float) -> torch.Tensor:
    """Read-only GDN reader from ``y`` [17, 6144] = ``F.linear(gdn_prep(...), cat(w_q, w_z))``: conv, q normalisation,
    ``q @ state^T``, gated RMSNorm -> [7, 4096] bf16 (the input of ``out_proj``)."""

    return _core_reference(y, valid, state, conv_w, norm_w, None, None, eps, wy=False)


@gdn_core_ro.register_fake
def _(y, valid, state, conv_w, norm_w, eps):
    return y.new_empty((ROWS, V_DIM))


@torch.library.custom_op("dspine2::gdn_core_wy", mutates_args=())
def gdn_core_wy(
    y: torch.Tensor,
    valid: torch.Tensor,
    state: torch.Tensor,
    conv_w: torch.Tensor,
    norm_w: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """In-block (WY delta rule) GDN reader from ``y`` [17, 12352] = ``F.linear(gdn_prep(...), cat(w_q, w_kvzab))``:
    conv, q / k normalisation, gates, the 7x7 unit lower-triangular solve, state reads, gated RMSNorm -> [7, 4096] bf16."""

    return _core_reference(y, valid, state, conv_w, norm_w, a_log, dt_bias, eps, wy=True)


@gdn_core_wy.register_fake
def _(y, valid, state, conv_w, norm_w, a_log, dt_bias, eps):
    return y.new_empty((ROWS, V_DIM))


def _translate_prep(hn_conv, q_steer, tap_rows, state, has_steer: bool):
    return _prep_node(hn_conv, q_steer, tap_rows, state, has_steer=int(has_steer))


def _translate_core_ro(y, valid, state, conv_w, norm_w, eps: float):
    return _core_ro_node(y, valid, state, conv_w, norm_w, eps=eps)


def _translate_core_wy(y, valid, state, conv_w, norm_w, a_log, dt_bias, eps: float):
    return _core_wy_node(y, valid, state, conv_w, norm_w, a_log, dt_bias, eps=eps)


# aten-level op -> translation, merged into the exporter's custom_translation_table
TRANSLATIONS = {
    torch.ops.dspine2.gdn_prep.default: _translate_prep,
    torch.ops.dspine2.gdn_core_ro.default: _translate_core_ro,
    torch.ops.dspine2.gdn_core_wy.default: _translate_core_wy,
}


def _w_all_name(lp) -> str:
    return f"gdn_w_all_{lp['qsa_lid']}"


def setup(model):
    """Repacks the projection weights of every GDN layer into the single GEMM weight ``w_all`` (rows: q | z for the
    read-only layer, q | k | v | z | a | b for the in-block layers)."""

    for lp in model.draft.layers:
        gd = lp["gdn"]
        if gd is None:
            continue
        parts = (gd["w_q"], gd["w_z"]) if gd["mode"] == "readonly" else (gd["w_q"], gd["w_kvzab"])
        model.params[_w_all_name(lp)] = torch.nn.Parameter(torch.cat(parts, dim=0).detach(), requires_grad=False)


def gdn(model, lp, hn_conv, q_steer, tap_rows, bnd_valid, state):
    gd = lp["gdn"]
    eps = model.draft.eps
    has_steer = q_steer is not None
    x = torch.ops.dspine2.gdn_prep(hn_conv, q_steer if has_steer else hn_conv, tap_rows, state, has_steer)
    y = F.linear(x, model.params[_w_all_name(lp)])
    if gd["mode"] == "readonly":
        out = torch.ops.dspine2.gdn_core_ro(y, bnd_valid, state, gd["conv_w"], gd["norm_w"], eps)
    else:
        out = torch.ops.dspine2.gdn_core_wy(y, bnd_valid, state, gd["conv_w"], gd["norm_w"], gd["A_log"], gd["dt_bias"], eps)
    return F.linear(out, gd["out_proj"])
