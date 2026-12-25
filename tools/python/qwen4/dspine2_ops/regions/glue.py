# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Region ``glue``: the per-layer pieces around the attention readers (work package F).

Dispatch functions called by :class:`dspine2_onnx.Dspine2Onnx` when ``"glue"`` is in ``fused`` (each replaces the
``*_reference`` method of the same name with ``model`` as the first argument):

* ``attn_pre(model, lp, h, ctx_delta)``: residual with the context delta, RMS norm, kernel projection of the attention
  convolution and its prepare half -> ``glue_pre``.
* ``attn_mix(model, lp, ao, go, hn_conv, qsa_stats)``: o-adapter residual (+ the gated GDN output in the GDN layers)
  -> ``glue_oadapt`` / ``glue_oadapt_gate``.
* ``layer_tail(model, lp, h, ao, ak)``: finish half of the attention convolution, post norm, MLP kernel projection and
  prepare half -> ``glue_tail_a``; the gate/up projection (GEMM node); SwiGLU -> ``glue_swiglu``; the down projection (GEMM
  node); finish half of the MLP convolution and residual -> ``glue_tail_c``.

Every op is a custom op ``dspine2::glue_<name>`` whose eager implementation is the reference math of
``Dspine2Onnx.*_reference`` (so eager runs, tracing and the exporter see the reference behaviour), with a fake
implementation for the exporter and a translation to the ``com.dspine2`` kernel ``Dspine2Glue<Name>`` of ``ops/glue_*.cu``.
The kernels round exactly like the reference at every step (only the order of the reductions differs).
The large GEMMs (MLP gate/up and down projections) stay GEMM nodes of the graph."""

import dspine2_reference as ref
import torch
import torch.nn.functional as F
from dspine2_onnx import silu_bf16, sublayer_conv

from dspine2_ops.schema import ATTR, custom_op

# ---- torch ops: eager = reference math -------------------------------------------------------------------------


@torch.library.custom_op("dspine2::glue_pre", mutates_args=())
def glue_pre(
    h: torch.Tensor, ctx_delta: torch.Tensor, norm_w: torch.Tensor, conv_proj: torch.Tensor, conv_base: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``h`` [7, 2048] and ``ctx_delta`` [1, 2048] BF16 -> (``h + ctx_delta``, the prepare half of the attention convolution
    of its RMS norm ``hn_conv`` [7, 2048], the kernel projection ``ak`` [7, 512] of ``conv_proj`` [512, 2048])."""

    h = h + ctx_delta
    hn = ref.rmsnorm(h, norm_w, eps)
    ak = F.linear(hn, conv_proj)
    return h, sublayer_conv(hn, ak, conv_base, 0), ak


@glue_pre.register_fake
def _(h, ctx_delta, norm_w, conv_proj, conv_base, eps):
    return torch.empty_like(h), torch.empty_like(h), h.new_empty(h.shape[0], conv_proj.shape[0])


@torch.library.custom_op("dspine2::glue_oadapt", mutates_args=())
def glue_oadapt(ao: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor) -> torch.Tensor:
    """The o-adapter residual ``ao + up(silu(down(ao)))`` of the layers without a GDN reader (BF16 rounding after every
    step): ``ao`` [7, 2048], ``w_down`` [256, 2048], ``w_up`` [2048, 256]."""

    return ao + F.linear(silu_bf16(F.linear(ao, w_down)), w_up)


@glue_oadapt.register_fake
def _(ao, w_down, w_up):
    return torch.empty_like(ao)


@torch.library.custom_op("dspine2::glue_oadapt_gate", mutates_args=())
def glue_oadapt_gate(
    ao: torch.Tensor,
    go: torch.Tensor,
    hn_conv: torch.Tensor,
    stats: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    gate_h_down: torch.Tensor,
    gate_s_down: torch.Tensor,
    gate_s_bias: torch.Tensor,
    gate_up: torch.Tensor,
    gate_base: torch.Tensor,
) -> torch.Tensor:
    """The o-adapter residual of :func:`glue_oadapt` plus the gated GDN output ``go`` [7, 2048]: the gate latent is
    ``silu(hn_conv @ gate_h_down^T + stats @ gate_s_down^T + gate_s_bias)`` (``stats`` [7, 32] FP32) and the gate
    ``gate_base + 0.5 * tanh(latent @ gate_up^T)``."""

    s_lat = F.linear(stats, gate_s_down) + gate_s_bias
    ao = ao + F.linear(silu_bf16(F.linear(ao, w_down)), w_up)
    lat = F.silu(F.linear(hn_conv, gate_h_down).float() + s_lat).to(torch.bfloat16)
    dyn = F.linear(lat, gate_up)
    gated = (go * (gate_base[None] + 0.5 * torch.tanh(dyn.float()))).to(torch.bfloat16)
    return (ao + gated).to(torch.bfloat16)


@glue_oadapt_gate.register_fake
def _(ao, go, hn_conv, stats, w_down, w_up, gate_h_down, gate_s_down, gate_s_bias, gate_up, gate_base):
    return torch.empty_like(ao)


@torch.library.custom_op("dspine2::glue_tail_a", mutates_args=())
def glue_tail_a(
    h: torch.Tensor,
    ao: torch.Tensor,
    ak: torch.Tensor,
    attn_base: torch.Tensor,
    norm_w: torch.Tensor,
    mlp_proj: torch.Tensor,
    mlp_base: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """First half of the layer tail: ``h`` plus the finish half of the attention convolution of ``ao`` ([7, 2048]), its RMS
    norm, the MLP kernel projection ``mk`` [7, 512] and the prepare half of the MLP convolution ``hn_conv`` [7, 2048]
    -> (h, hn_conv, mk)."""

    h = h + sublayer_conv(ao, ak, attn_base, 1)
    hn = ref.rmsnorm(h, norm_w, eps)
    mk = F.linear(hn, mlp_proj)
    return h, sublayer_conv(hn, mk, mlp_base, 0), mk


@glue_tail_a.register_fake
def _(h, ao, ak, attn_base, norm_w, mlp_proj, mlp_base, eps):
    return torch.empty_like(h), torch.empty_like(h), h.new_empty(h.shape[0], mlp_proj.shape[0])


@torch.library.custom_op("dspine2::glue_swiglu", mutates_args=())
def glue_swiglu(gu: torch.Tensor) -> torch.Tensor:
    """``silu(gate) * up`` of the gate/up projection output ``gu`` [7, 12288] (gate = first half) in FP32, rounded to BF16."""

    gate, up = gu.float().chunk(2, dim=-1)
    return (F.silu(gate) * up).to(gu.dtype)


@glue_swiglu.register_fake
def _(gu):
    return gu.new_empty(gu.shape[0], gu.shape[1] // 2)


@torch.library.custom_op("dspine2::glue_tail_c", mutates_args=())
def glue_tail_c(h: torch.Tensor, mo: torch.Tensor, mk: torch.Tensor, mlp_base: torch.Tensor) -> torch.Tensor:
    """``h`` plus the finish half of the MLP convolution of the down projection output ``mo`` ([7, 2048]; ``mk`` [7, 512])."""

    return h + sublayer_conv(mo, mk, mlp_base, 1)


@glue_tail_c.register_fake
def _(h, mo, mk, mlp_base):
    return torch.empty_like(h)


# ---- ONNX translations ------------------------------------------------------------------------------------------

_pre_node = custom_op(
    "Dspine2GluePre", ["h", "delta", "norm_w", "proj_w", "base"], ["h_out", "hn_conv", "ak"], {"epsilon": ATTR.FLOAT}
)
# the latents of the o-adapter and of the gate are scratch outputs (dropped by the translation): the first kernel of the
# op writes them, the second one reads them
_oadapt_node = custom_op("Dspine2GlueOadapt", ["ao", "down", "up"], ["out", "latent"])
_oadapt_gate_node = custom_op(
    "Dspine2GlueOadaptGate",
    ["ao", "go", "hn_conv", "stats", "down", "up", "gate_h_down", "gate_s_down", "gate_s_bias", "gate_up", "gate_base"],
    ["out", "latent", "gate_latent"],
)
_tail_a_node = custom_op(
    "Dspine2GlueTailA",
    ["h", "ao", "ak", "attn_base", "norm_w", "proj_w", "mlp_base"],
    ["h_out", "hn_conv", "mk"],
    {"epsilon": ATTR.FLOAT},
)
_swiglu_node = custom_op("Dspine2GlueSwiglu", ["gu"], ["act"])
_tail_c_node = custom_op("Dspine2GlueTailC", ["h", "mo", "mk", "mlp_base"], ["out"])


def _translate_pre(h, ctx_delta, norm_w, conv_proj, conv_base, eps: float):
    return _pre_node(h, ctx_delta, norm_w, conv_proj, conv_base, epsilon=eps, _outputs=3)


def _translate_oadapt(ao, w_down, w_up):
    out, _ = _oadapt_node(ao, w_down, w_up, _outputs=2)
    return out


def _translate_oadapt_gate(*args):
    out, _, _ = _oadapt_gate_node(*args, _outputs=3)
    return out


def _translate_tail_a(h, ao, ak, attn_base, norm_w, mlp_proj, mlp_base, eps: float):
    return _tail_a_node(h, ao, ak, attn_base, norm_w, mlp_proj, mlp_base, epsilon=eps, _outputs=3)


def _translate_swiglu(gu):
    return _swiglu_node(gu)


def _translate_tail_c(h, mo, mk, mlp_base):
    return _tail_c_node(h, mo, mk, mlp_base)


# aten-level op -> translation, merged into the exporter's custom_translation_table
TRANSLATIONS = {
    torch.ops.dspine2.glue_pre.default: _translate_pre,
    torch.ops.dspine2.glue_oadapt.default: _translate_oadapt,
    torch.ops.dspine2.glue_oadapt_gate.default: _translate_oadapt_gate,
    torch.ops.dspine2.glue_tail_a.default: _translate_tail_a,
    torch.ops.dspine2.glue_swiglu.default: _translate_swiglu,
    torch.ops.dspine2.glue_tail_c.default: _translate_tail_c,
}


# ---- dispatch functions ---------------------------------------------------------------------------------------


def attn_pre(model, lp, h, ctx_delta):
    return torch.ops.dspine2.glue_pre(
        h, ctx_delta, lp["in_norm_w"], lp["attn_conv_proj"], lp["attn_conv_base"], model.draft.eps
    )


def attn_mix(model, lp, ao, go, hn_conv, qsa_stats):
    gd = lp["gdn"]
    if gd is None:
        return torch.ops.dspine2.glue_oadapt(ao, lp["qsa_oadapt_down"], lp["qsa_oadapt_up"])
    return torch.ops.dspine2.glue_oadapt_gate(
        ao,
        go,
        hn_conv,
        qsa_stats,
        lp["qsa_oadapt_down"],
        lp["qsa_oadapt_up"],
        gd["gate_h_down_w"],
        gd["gate_s_down_w"],
        gd["gate_s_down_b"],
        gd["gate_up_w"],
        gd["gate_base_scale"],
    )


def layer_tail(model, lp, h, ao, ak):
    h, hn_conv, mk = torch.ops.dspine2.glue_tail_a(
        h, ao, ak, lp["attn_conv_base"], lp["post_norm_w"], lp["mlp_conv_proj"], lp["mlp_conv_base"], model.draft.eps
    )
    gu = F.linear(hn_conv, lp["mlp_w_gu"])
    mo = F.linear(torch.ops.dspine2.glue_swiglu(gu), lp["mlp_down"])
    return torch.ops.dspine2.glue_tail_c(h, mo, mk, lp["mlp_conv_base"])
