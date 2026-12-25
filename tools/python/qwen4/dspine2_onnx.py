# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Static-shape, ONNX-exportable form of the Qwen4 DSpine2 b8 drafter (single request).

:class:`Dspine2Onnx` wraps the eager reference (:mod:`dspine2_reference`) and replaces everything that is data
dependent with fixed-shape tensor algebra so that one CUDA graph covers every draft step:

* the selected QSA positions are masked instead of compacted (attention is permutation invariant),
* the QSA reader is one joint softmax over ``history + block + sink`` per layer instead of eight per-row passes,
* the last committed row and the three-row GDN tap history are picked with a device-side ``num_rows`` index,
* the INT8 target KV cache is gathered and dequantized inside the graph,
* there is no Einsum (it allocates during CUDA graph capture), RMSNorm is one ``SimplifiedLayerNormalization``
  node and the vocabulary shortlist is Tencent's tiled top-k.

Interface (all tensors on the device, no host round trip)::

    aux_hidden_states [8, 21504] bf16   rows of the last verify step, left aligned
        cols [0, 10240)      feature taps (target layers 20/24/28/32/36 attention input mixes)
        cols [10240, 14336)  GDN taps (target layers 34 / 38)
        cols [14336, 16384)  h_prev, the lm_head input of the row
        cols [16384, 21504)  QSA block ids of the five QSA layers, (id + 1) as exact hi / lo byte pairs
    num_rows [1] int64          number of valid rows in ``aux_hidden_states`` (1..8)
    anchor_token [1] int64      the first token of the block (the pending token)
    committed_length [1] int64  number of committed tokens, i.e. the position of the anchor (>= 1)
    gdn_hist [2, 3, 2048] bf16, gdn_hist_valid [3] int32  rolling GDN tap history carried between steps
    key_N / value_N [1, 2, capacity, 256]  target KV of QSA layers N = 23 .. 39 (INT8 with per-channel scales or BF16)
    gdn_state_34 / gdn_state_38 [1, 32, 128, 128] fp32  committed recurrent state

and returns ``draft_candidate_ids [1, 7, 1]``, ``draft_scores [1, 7, 1, 1]`` and the updated history. With the option
``tree_temperature`` the drafts are the nodes of a best-first tree, best first: ``draft_parents [1, 7, 1]`` int32 is the node
before each of them (0 is the anchor, i + 1 draft i) and the scores are the log-probabilities of the paths.
"""

import dspine2_reference as ref
import torch
import torch.nn.functional as F

ROWS = ref.NUM_PROPOSALS  # block rows: the anchor plus six tail slots
HIDDEN = 2048
MAX_AUX_ROWS = 8
FEATURE_COLS = 5 * HIDDEN
GDN_COL = FEATURE_COLS
H_PREV_COL = GDN_COL + len(ref.GDN_LAYERS) * HIDDEN
BLOCK_ID_COL = H_PREV_COL + HIDDEN
GROUPS = ref.K_SEL // ref.COMPRESS_RATIO
AUX_WIDTH = BLOCK_ID_COL + len(ref.QSA_LAYERS) * 2 * GROUPS
KV_SLOTS = ref.K_SEL + ref.W_LOC
ONNX_FLOAT = 1
SHORTLIST_TILE = 1024
SHORTLIST_KEEP = 8
QSA_GROUP = ref.QSA_Q_HEADS // ref.QSA_KV_HEADS
# regions that can run as fused com.dspine2 custom ops, see Dspine2Onnx and dspine2_ops/README.md
FUSED_REGIONS = ("qsa", "gdn", "hop", "tail", "shortlist", "prologue", "glue")


def fused_region(name: str):
    """The module ``dspine2_ops.regions.<name>`` (imported on demand: it needs the custom-op registrations)."""

    import importlib

    return importlib.import_module(f"dspine2_ops.regions.{name}")


@torch.library.custom_op("dspine2::rmsnorm", mutates_args=())
def _rmsnorm_op(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return ref.rmsnorm(x, weight, eps)


@_rmsnorm_op.register_fake
def _(x, weight, eps):
    return torch.empty_like(x)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """:func:`dspine2_reference.rmsnorm` as one graph op (``x`` and ``weight`` of any floating dtype)."""

    return torch.ops.dspine2.rmsnorm(x, weight, eps)


def onnx_translation_table(fused=()) -> dict:
    """Maps ``dspine2::rmsnorm`` to the ORT ``SimplifiedLayerNormalization`` kernel (default domain) and the ops of the
    ``fused`` regions (``dspine2_ops.regions.<region>.TRANSLATIONS``) to their ``com.dspine2`` custom ops.

    The kernel output has the scale dtype and BF16 activations only have a BF16-scale kernel. The DSpine2 ``1 + w``
    scales are FP32 and cannot be held in BF16, so those norms run in FP32 and round back, like the reference."""

    import onnx
    import onnxscript
    from onnxscript import opset21 as op

    param, attr = onnx.defs.OpSchema.FormalParameter, onnx.defs.OpSchema.AttrType
    floats = ["tensor(float)", "tensor(float16)", "tensor(bfloat16)"]
    schema = onnx.defs.OpSchema(
        "SimplifiedLayerNormalization",
        "",
        1,
        inputs=[param("X", "T"), param("scale", "V")],
        outputs=[param("Y", "V")],
        type_constraints=[("T", floats, ""), ("V", floats, "")],
        attributes=[
            onnx.defs.OpSchema.Attribute(name, kind, "", required=False)
            for name, kind in (("axis", attr.INT), ("epsilon", attr.FLOAT), ("stash_type", attr.INT))
        ],
    )
    layer_norm = onnxscript.values.Op(onnxscript.values.Opset("", 21), "SimplifiedLayerNormalization", schema)

    def translate(x, weight, eps: float):
        if x.dtype == weight.dtype:
            return layer_norm(x, weight, axis=-1, epsilon=eps, stash_type=1)
        wide = x if x.dtype == ONNX_FLOAT else op.Cast(x, to=ONNX_FLOAT)
        scale = weight if weight.dtype == ONNX_FLOAT else op.Cast(weight, to=ONNX_FLOAT)
        out = layer_norm(wide, scale, axis=-1, epsilon=eps, stash_type=1)
        return out if x.dtype == ONNX_FLOAT else op.Cast(out, to=int(x.dtype))

    table = {torch.ops.dspine2.rmsnorm.default: translate}
    for region in fused:
        table.update(fused_region(region).TRANSLATIONS)
    return table


def pack_aux_rows(taps: torch.Tensor, h_prev: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
    """Build ``aux_hidden_states`` rows from harness data (testing helper).

    ``taps`` [n, 7, 2048] in :data:`ref.AUX_LAYERS` order, ``h_prev`` [n, 2048], ``groups`` [5, 512] block ids
    (-1 padded) of the QSA layers; the block ids are replicated on every row.
    """

    rows = taps.shape[0]
    out = torch.zeros((MAX_AUX_ROWS, AUX_WIDTH), dtype=torch.bfloat16, device=taps.device)
    out[:rows, :FEATURE_COLS] = taps[:, list(ref.FEATURE_AUX_INDICES)].flatten(1)
    out[:rows, GDN_COL:H_PREV_COL] = taps[:, [ref.GDN_AUX_INDICES[layer] for layer in ref.GDN_LAYERS]].flatten(1)
    out[:rows, H_PREV_COL:BLOCK_ID_COL] = h_prev
    ids = (groups.long() + 1).clamp_min(0)
    halves = torch.stack((ids // 256, ids % 256), dim=1).flatten().to(torch.bfloat16)
    out[:rows, BLOCK_ID_COL:] = halves
    return out


def cache_rows(cache: torch.Tensor, pos: torch.Tensor, scale: torch.Tensor | None) -> torch.Tensor:
    """Gather the selected positions of a ``[1, 2, capacity, 256]`` cache as fp32 ``[2, slots, 256]``."""

    rows = cache.index_select(2, pos).view(ref.QSA_KV_HEADS, pos.shape[0], ref.QSA_HEAD_DIM).float()
    return rows if scale is None else rows * scale


def sublayer_conv(x: torch.Tensor, projection: torch.Tensor, base: torch.Tensor, side: int) -> torch.Tensor:
    """The prepare (``side`` 0) or finish (1) half of a DFlash2 sub-layer kernel over the seven rows: a two-tap
    grouped convolution with coefficients ``base + projection`` whose shift does not leave the block."""

    groups = HIDDEN // ref.CONV_GROUP_SIZE
    delta = projection.view(ROWS, 2, ref.CONV_TAPS, groups)[:, side].float()
    kernel = base.view(2, ref.CONV_TAPS, groups, ref.CONV_GROUP_SIZE)[side]
    coefficients = kernel + delta.unsqueeze(-1)
    blocks = x.float().view(ROWS, groups, ref.CONV_GROUP_SIZE)
    shifted = torch.cat((torch.zeros_like(blocks[:1]), blocks[:-1]), dim=0)
    out = coefficients[:, 0] * blocks + coefficients[:, 1] * shifted
    return out.to(x.dtype).view(ROWS, HIDDEN)


def silu_bf16(x: torch.Tensor) -> torch.Tensor:
    """``F.silu`` of a BF16 tensor: computed in FP32 and rounded once, as PyTorch does."""

    return F.silu(x.float()).to(x.dtype)


def gdn_conv(x: torch.Tensor, boundary: torch.Tensor, valid: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """:func:`dspine2_reference.gdn_conv` for one request: ``x`` [7, C], ``boundary`` [3, C], ``valid`` [3]."""

    history = torch.where(valid.bool()[:, None], boundary, torch.zeros_like(boundary))
    rows = torch.cat((history, x), dim=0).float()
    w = weight.float()
    out = rows[3:] * w[:, 3]
    for tap in (2, 1, 0):
        out = out + rows[tap : tap + ROWS] * w[:, tap]
    return F.silu(out)


class Dspine2Onnx(torch.nn.Module):
    """The drafter as a static graph. ``fused`` names the regions that run as fused ``com.dspine2`` custom ops
    (:data:`FUSED_REGIONS`, implemented in ``dspine2_ops/regions/<region>.py``); every other region, and each region
    without ``fused``, is the plain tensor algebra of its ``*_reference`` method, which also defines the fused ops."""

    def __init__(
        self,
        draft: ref.DSpine2Draft,
        kv_scales: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
        debug_outputs: bool = False,
        fused: tuple[str, ...] | list[str] | frozenset[str] = (),
        options: dict | None = None,
    ) -> None:
        super().__init__()
        unknown = set(fused) - set(FUSED_REGIONS)
        if unknown:
            raise ValueError(f"unknown fused regions {sorted(unknown)}; choose from {FUSED_REGIONS}")
        self.fused = frozenset(fused)
        self.options = dict(options or {})  # tunables of the fused regions, e.g. the weight format of the p1 projection
        self.drafts_trees = float(self.options.get("tree_temperature", 0.0)) > 0
        if self.drafts_trees and "tail" not in self.fused:
            raise ValueError("draft trees (options['tree_temperature']) need the fused region 'tail'")
        self.draft = draft
        self.kv_scales = kv_scales
        self.debug_outputs = debug_outputs
        self.exact_topk = draft.topk is ref.exact_vocab_topk
        self.params = torch.nn.ParameterDict()
        seen: dict[int, str] = {}

        def lift(tensor: torch.Tensor, name: str) -> torch.Tensor:
            key = id(tensor)
            if key not in seen:
                clean = name.replace(".", "_").replace("[", "_").replace("]", "")
                self.params[clean] = torch.nn.Parameter(tensor.detach(), requires_grad=False)
                seen[key] = clean
            return self.params[seen[key]]

        def convert(obj, name: str):
            if isinstance(obj, torch.Tensor):
                return lift(obj, name)
            if isinstance(obj, dict):
                for key, value in list(obj.items()):
                    obj[key] = convert(value, f"{name}_{key}")
                return obj
            if isinstance(obj, list):
                for index, value in enumerate(obj):
                    obj[index] = convert(value, f"{name}_{index}")
                return obj
            return obj

        for attribute, value in list(vars(draft).items()):
            if attribute in ("spec", "device", "topk"):
                continue
            setattr(draft, attribute, convert(value, attribute))
        self.kv_scale_names: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        if kv_scales is not None:
            # lift() keys on id(), which temporaries recycle, so the scales are registered directly
            for layer, (key_scale, value_scale) in kv_scales.items():
                for kind, scale in (("k", key_scale), ("v", value_scale)):
                    shaped = scale.detach().float().reshape(ref.QSA_KV_HEADS, 1, ref.QSA_HEAD_DIM).clone()
                    self.params[f"kv_scale_{kind}_{layer}"] = torch.nn.Parameter(shaped, requires_grad=False)
                self.kv_scale_names[layer] = (
                    self.params[f"kv_scale_k_{layer}"],
                    self.params[f"kv_scale_v_{layer}"],
                )
        n = torch.arange(ROWS)
        rows = torch.arange(ROWS * QSA_GROUP) // QSA_GROUP
        self.register_buffer("block_causal", n[None, :] <= rows[:, None], persistent=False)
        self.register_buffer("hop_causal", torch.ones(ROWS, ROWS, dtype=torch.bool).tril(), persistent=False)
        self.register_buffer("eye", torch.eye(ROWS), persistent=False)
        self.register_buffer("head_norm_w", torch.full((ref.GDN_HEAD_DIM,), ref.GDN_HEAD_DIM**-0.5), persistent=False)
        for region in sorted(self.fused):
            setup = getattr(fused_region(region), "setup", None)
            if setup is not None:
                setup(self)  # a region may add parameters (e.g. repacked weights) to self.params

    # ---- positions of the keys the QSA layers read ------------------------------------------------------
    @staticmethod
    def kv_positions(groups: torch.Tensor, committed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``groups`` [layers, 512] block ids (-1 padded), ``committed`` [1] -> positions and validity of the 2560
        slots per layer: the first 1536 selected tokens older than the local window plus the last 512 committed
        tokens, or every committed token of a history of at most 2048 tokens."""

        layers = groups.shape[0]
        device = groups.device
        columns = torch.arange(ref.K_SEL, device=device)
        tail_start = committed - ref.W_LOC
        cand = (groups[:, :, None] * ref.COMPRESS_RATIO + torch.arange(ref.COMPRESS_RATIO, device=device)).flatten(1)
        valid = (cand >= 0) & (cand < tail_start)
        keep = valid & (valid.long().cumsum(1) <= ref.N_SPARSE)
        use_long = committed > ref.K_SEL
        pos_a = torch.where(use_long, cand, columns)
        mask_a = (use_long & keep) | (~use_long & (columns < committed))
        window = tail_start + torch.arange(ref.W_LOC, device=device)
        pos = torch.cat((pos_a, window.expand(layers, -1)), dim=1)
        mask = torch.cat((mask_a, use_long.expand(layers, ref.W_LOC)), dim=1)
        return torch.where(mask, pos, torch.zeros_like(pos)), mask

    def shortlist(self, logits: torch.Tensor) -> torch.Tensor:
        """[rows, 1024] token ids of the candidate shortlist of the p1 ``logits`` [rows, vocab] (region ``shortlist``)."""

        if "shortlist" in self.fused:
            return fused_region("shortlist").shortlist(self, logits)
        return self.shortlist_reference(logits)

    def shortlist_reference(self, logits: torch.Tensor) -> torch.Tensor:
        """Top ``pass1_topk_cand`` token ids per row: Tencent's tiled selection (keep 8 of each strided tile of
        1024 tokens, then the best 1024 of the survivors) or the exact top-k of the reference."""

        rows, vocab = logits.shape
        wide = logits.float()
        if self.exact_topk:
            return wide.topk(ref.PASS1_TOPK).indices
        tiles = (vocab + SHORTLIST_TILE - 1) // SHORTLIST_TILE
        padded = F.pad(wide, (0, tiles * SHORTLIST_TILE - vocab), value=-torch.inf)
        blocks = padded.view(rows, SHORTLIST_TILE // 4, tiles, 4).transpose(1, 2).reshape(rows, tiles, SHORTLIST_TILE)
        values, lanes = blocks.topk(SHORTLIST_KEEP, dim=-1)
        survivors = tiles * SHORTLIST_KEEP
        selected = values.reshape(rows, survivors).topk(ref.PASS1_TOPK, dim=-1).indices
        lane = lanes.reshape(rows, survivors).gather(1, selected)
        return ((lane // 4) * tiles + selected // SHORTLIST_KEEP) * 4 + lane % 4

    # ---- QSA reader over the target KV cache --------------------------------------------------------------
    def _qsa_prepare(self, aux_hidden_states, num_rows, committed_length):
        """Everything of the QSA readers that depends on the block position only: the QSA block ids of the last accepted
        row of ``aux_hidden_states`` become the key positions / validity of the 2560 slots of each layer, plus the rotary
        tables. Opaque to the caller, consumed by :meth:`_qsa` (region ``qsa``)."""

        if "qsa" in self.fused:
            return fused_region("qsa").prepare(self, aux_hidden_states, num_rows, committed_length)
        return self._qsa_prepare_reference(aux_hidden_states, num_rows, committed_length)

    def _qsa_prepare_reference(self, aux_hidden_states, num_rows, committed_length):
        row = aux_hidden_states.index_select(0, num_rows - 1)  # [1, W]
        halves = row[:, BLOCK_ID_COL:].float().view(len(ref.QSA_LAYERS), 2, GROUPS)
        groups = (halves[:, 0] * 256.0 + halves[:, 1]).long() - 1  # [5, 512]
        positions, masks = self.kv_positions(groups, committed_length)
        full_masks = torch.cat(
            (masks[:, None, :].expand(-1, ROWS * QSA_GROUP, -1), self.block_causal[None].expand(masks.shape[0], -1, -1)),
            dim=2,
        )
        position = committed_length + torch.arange(ROWS, device=groups.device)
        angles = position.float()[:, None] * self.draft.rope_inv_freq
        return positions, full_masks, angles.cos().unsqueeze(-2), angles.sin().unsqueeze(-2)

    def _qsa(self, lp, hn_conv, q_steer, qsa_ctx, key, value, li):
        """The QSA reader of layer ``li``: ``hn_conv`` [7, 2048] (plus the hop ``q_steer`` of layers >= 1) ->
        (attention output after ``o_proj`` [7, 2048] bf16, stats [7, 32] fp32) (region ``qsa``)."""

        if "qsa" in self.fused:
            return fused_region("qsa").qsa(self, lp, hn_conv, q_steer, qsa_ctx, key, value, li)
        return self._qsa_reference(lp, hn_conv, q_steer, qsa_ctx, key, value, li)

    def _qsa_reference(self, lp, hn_conv, q_steer, qsa_ctx, key, value, li):
        positions, full_masks, cos, sin = qsa_ctx
        pos, mask, layer = positions[li], full_masks[li], lp["qsa_lid"]
        d = self.draft
        eps = d.eps
        split = (ref.QSA_Q_HEADS * 512, ref.QSA_KV_HEADS * 512)
        if q_steer is None:
            q_src, kv_src = F.linear(hn_conv, lp["qsa_w_qkv"]).split(split, dim=-1)
        else:
            w_q, w_kv = lp["qsa_w_qkv"].split(split)
            q_src = F.linear(hn_conv + q_steer, w_q)
            kv_src = F.linear(hn_conv + 0.5 * q_steer, w_kv)
        q_raw = q_src.view(ROWS, ref.QSA_Q_HEADS, 512)
        q_vec = q_raw[..., : ref.QSA_HEAD_DIM].float()
        gate = q_raw[..., ref.QSA_HEAD_DIM :]
        k_vec, v_blk = kv_src.view(ROWS, 2, ref.QSA_KV_HEADS, ref.QSA_HEAD_DIM).unbind(1)
        q_norm = rmsnorm(q_vec, lp["qsa_q_norm_1p"], eps).to(torch.bfloat16)
        k_norm = rmsnorm(k_vec, lp["qsa_k_norm_1p"], eps)

        heads = torch.cat((q_norm, k_norm), dim=1)  # [rows, 16 + 2, 256]
        x1, x2 = heads[..., : ref.QSA_ROTARY_DIM].float().chunk(2, dim=-1)
        rotated = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(torch.bfloat16)
        # split q / k on the flat last axis: an unequal split over a middle axis is not CUDA-graph capturable
        flat = torch.cat((rotated, heads[..., ref.QSA_ROTARY_DIM :]), dim=-1).reshape(ROWS, -1)
        q_flat, k_flat = flat.split((ref.QSA_Q_HEADS * ref.QSA_HEAD_DIM, ref.QSA_KV_HEADS * ref.QSA_HEAD_DIM), dim=-1)
        q = (q_flat.view(ROWS, ref.QSA_Q_HEADS, ref.QSA_HEAD_DIM).float() * lp["qsa_q_scale_1p"][None]).to(torch.bfloat16)
        k_blk = k_flat.reshape(ROWS, ref.QSA_KV_HEADS, ref.QSA_HEAD_DIM).float()
        v_blk = v_blk.float()

        scales = self.kv_scale_names.get(layer, (None, None))
        k_all = torch.cat((cache_rows(key, pos, scales[0]), k_blk.permute(1, 0, 2)), dim=1)  # [2, 2560 + 7, 256]
        v_all = torch.cat((cache_rows(value, pos, scales[1]), v_blk.permute(1, 0, 2)), dim=1)
        # the 1/16 score scale is a power of two, so it folds into the query exactly
        q2 = q.view(ROWS, ref.QSA_KV_HEADS, QSA_GROUP, ref.QSA_HEAD_DIM).permute(1, 0, 2, 3)
        q2 = q2.reshape(ref.QSA_KV_HEADS, ROWS * QSA_GROUP, ref.QSA_HEAD_DIM).float() * 0.0625
        scores = torch.matmul(q2, k_all.transpose(1, 2)).masked_fill(~mask, -torch.inf)

        # ArgMax + gather is much faster than ReduceMax, which runs through cuDNN
        peak = scores.gather(-1, scores.argmax(-1, keepdim=True))
        exps = (scores - peak).exp()
        total = exps.sum(-1)
        peak = peak.squeeze(-1)
        lse = peak + total.log()  # logsumexp of history and block, the sink excluded
        sink = lp["qsa_sink"].float().view(ref.QSA_KV_HEADS, 1, QSA_GROUP).expand(-1, ROWS, -1).reshape(ref.QSA_KV_HEADS, -1)
        probs = exps / (total + (sink - peak).exp()).unsqueeze(-1)
        mixed = torch.matmul(probs, v_all)
        mixed = mixed.view(ref.QSA_KV_HEADS, ROWS, QSA_GROUP, ref.QSA_HEAD_DIM).permute(1, 0, 2, 3)
        mixed = mixed.reshape(ROWS, ref.QSA_Q_HEADS, ref.QSA_HEAD_DIM)
        out = (mixed * gate.float().sigmoid()).bfloat16()
        ao = F.linear(out.reshape(ROWS, -1), lp["qsa_o_proj"])
        kv = lse.view(ref.QSA_KV_HEADS, ROWS, QSA_GROUP).permute(1, 0, 2).reshape(ROWS, ref.QSA_Q_HEADS)
        sink_row = lp["qsa_sink"].float()
        stats = torch.cat(((sink_row - kv).sigmoid(), (0.1 * kv).tanh()), dim=-1)
        return ao, stats

    # ---- GDN reader (committed state of target layers 34 / 38) -----------------------------------------
    def _normalize_head(self, x: torch.Tensor) -> torch.Tensor:
        # x * rsqrt(sum(x^2) + 1e-6) written as an RMSNorm over the 128 head channels
        return rmsnorm(x, self.head_norm_w, 1e-6 / ref.GDN_HEAD_DIM)

    def _gdn(self, lp, hn_conv, q_steer, tap_rows, bnd_valid, state):
        """The GDN reader of a layer: ``hn_conv`` [7, 2048] (plus the hop ``q_steer``), the last three committed rows
        ``tap_rows`` [3, 2048] of the target GDN layer with their validity ``bnd_valid`` [3] and the committed recurrent
        ``state`` [32, 128, 128] fp32 -> the output projection result [7, 2048] bf16 (region ``gdn``)."""

        if "gdn" in self.fused:
            return fused_region("gdn").gdn(self, lp, hn_conv, q_steer, tap_rows, bnd_valid, state)
        return self._gdn_reference(lp, hn_conv, q_steer, tap_rows, bnd_valid, state)

    def _gdn_reference(self, lp, hn_conv, q_steer, tap_rows, bnd_valid, state):
        gd = lp["gdn"]
        k_dim, v_dim = ref.GDN_K_HEADS * ref.GDN_HEAD_DIM, ref.GDN_V_HEADS * ref.GDN_HEAD_DIM
        repeat = ref.GDN_V_HEADS // ref.GDN_K_HEADS
        readonly = gd["mode"] == "readonly"
        q = F.linear(hn_conv if q_steer is None else hn_conv + q_steer, gd["w_q"])
        if readonly:
            z = F.linear(hn_conv, gd["w_z"])
            qkv_bnd = F.linear(tap_rows, gd["w_q"])
        else:
            kv, z, a, b = F.linear(hn_conv, gd["w_kvzab"]).split((k_dim + v_dim, v_dim, ref.GDN_V_HEADS, ref.GDN_V_HEADS), dim=-1)
            q = torch.cat((q, kv), dim=-1)
            qkv_bnd = F.linear(tap_rows, gd["w_qkv_bnd"])
            decay = -gd["A_log"].exp() * F.softplus(a.float() + gd["dt_bias"])
            beta = b.float().sigmoid()
        projected = gdn_conv(q, qkv_bnd, bnd_valid, gd["conv_w"])
        q = self._normalize_head(projected[:, :k_dim].view(ROWS, ref.GDN_K_HEADS, ref.GDN_HEAD_DIM))
        q = q.repeat_interleave(repeat, dim=1).transpose(0, 1)  # [32, rows, 128]
        scale = ref.GDN_HEAD_DIM**-0.5
        state_t = state.transpose(1, 2)  # [32, K, V]
        r_q = torch.matmul(q, state_t)
        if readonly:
            o_s = r_q * scale
        else:
            k = self._normalize_head(projected[:, k_dim : 2 * k_dim].view(ROWS, ref.GDN_K_HEADS, ref.GDN_HEAD_DIM))
            k = k.repeat_interleave(repeat, dim=1).transpose(0, 1)
            v = projected[:, 2 * k_dim :].view(ROWS, ref.GDN_V_HEADS, ref.GDN_HEAD_DIM).transpose(0, 1)
            r_k = torch.matmul(k, state_t)
            cumulative = decay.cumsum(0)  # [rows, 32]
            diff = cumulative.t()
            pd = (diff[:, :, None] - diff[:, None, :]).exp().tril(-1)
            kk = torch.matmul(k, k.transpose(1, 2))
            qk = torch.matmul(q * scale, k.transpose(1, 2))
            beta_h = beta.t()
            lower = kk * beta_h[:, :, None] * pd
            lower2 = lower @ lower
            lower4 = lower2 @ lower2
            inverse = (self.eye - lower) @ (self.eye + lower2) @ (self.eye + lower4)
            exp_h = cumulative.exp().t()[:, :, None]
            rhs = (v - r_k * exp_h) * beta_h[:, :, None]
            delta = inverse @ rhs
            intra = (qk * (pd + self.eye)) @ delta
            o_s = (r_q * scale) * exp_h + intra
        o_s = o_s.transpose(0, 1)  # [rows, 32, 128]
        z = z.view(ROWS, ref.GDN_V_HEADS, ref.GDN_HEAD_DIM)
        out = rmsnorm(o_s, gd["norm_w"], self.draft.eps) * z.float().sigmoid()
        return F.linear(out.to(torch.bfloat16).flatten(1), gd["out_proj"])

    # ---- QSP bridge hop -----------------------------------------------------------------------------------
    def _hop(self, hop, h, raw_e_a, u_prev):
        """The bridge hop after layer ``hop``: block states ``h`` [7, 2048], the anchor embedding ``raw_e_a`` [1, 2048] and
        the spine ``u_prev`` [7, 512] fp32 of the previous hop (None for hop 0) -> (h_wb [7, 2048] bf16, e_in [7, 2048]
        bf16, u_next [7, 512] fp32, q_steer [7, 2048] bf16) (region ``hop``)."""

        if "hop" in self.fused:
            return fused_region("hop").hop(self, hop, h, raw_e_a, u_prev)
        return self._hop_reference(hop, h, raw_e_a, u_prev)

    def _hop_reference(self, hop, h, raw_e_a, u_prev):
        d = self.draft
        eps = d.eps
        hv = d.qsp_hops[hop]
        senders = ROWS - 1
        sender = rmsnorm(h[:senders], hv["read_norm_w"], eps)
        h_q = sender + ref.swiglu(sender, hv["w_read_gd"], hv["read_up_w"])
        core = F.linear(h_q, d.lm_head_core)
        clusters = F.linear(h_q, hv["router_w"]).float().topk(2).indices.flatten()
        width = 2 * d.cluster_token_ids.shape[1]
        ids = d.cluster_token_ids.index_select(0, clusters).view(senders, width)
        novel = d.cluster_is_novel.index_select(0, clusters).view(senders, width)
        dynamic = torch.matmul(h_q.float().unsqueeze(1), F.embedding(ids, d.lm_head_w).float().transpose(1, 2)).squeeze(1)
        dynamic = dynamic.masked_fill(~novel, -1.0e9)
        logits = torch.cat((core.float(), dynamic), dim=-1) * hv["beta"]
        probs = logits.softmax(-1).bfloat16().float()
        p_core, p_dyn = probs.split((core.size(-1), width), dim=-1)
        pred = p_core @ d.emb_core.float()
        pred = pred + torch.matmul(p_dyn.unsqueeze(1), F.embedding(ids, d.embed_w).float()).squeeze(1)
        e_in = torch.cat((raw_e_a, pred.bfloat16()), dim=0)

        en_all = F.linear(rmsnorm(e_in, hv["emb_norm_w"], eps), hv["w_en_all"])
        hn_all = F.linear(rmsnorm(h, hv["state_norm_w"], eps), hv["w_hn_all"])
        q, gate_q, context = hn_all.float().chunk(3, dim=-1)
        k, v, adjacent, gate_e, steer = en_all.chunk(5, dim=-1)

        def heads(x):
            return x.view(ROWS, ref.HOP_HEADS, ref.HOP_HEAD_DIM).transpose(0, 1)

        scores = torch.matmul(heads(q), heads(k.float()).transpose(1, 2)) * 0.125 + d.qsp_alibi
        probs = scores.masked_fill(~self.hop_causal, -torch.inf).softmax(-1)
        prefix = torch.matmul(probs, heads(v.float())).transpose(0, 1).reshape(ROWS, -1)
        gate = torch.sigmoid(gate_q + gate_e.float() + hv["gate_bias"])
        u_next = gate * (prefix + adjacent.float())
        if hop > 0:
            u_next = hv["rec_bias"].sigmoid() * u_prev + u_next
        u_mod = (u_next * (1.0 + context.tanh())).bfloat16()
        steer_in = torch.cat((steer, u_next.bfloat16()), dim=-1)
        wproj = F.linear(u_mod, hv["write_proj"])
        h_wb = (h.float() + ref.rms(h, 1e-30) * hv["write_scale"] * wproj.float()).to(torch.bfloat16)
        q_steer = F.linear(steer_in, hv["steer_out"])
        return h_wb, e_in, u_next, q_steer

    # ---- history and block initialisation, then the per-layer norms / convolutions / gates (region glue) -------
    def _gdn_history(self, aux_hidden_states, num_rows, gdn_hist, gdn_hist_valid):
        """The rolling GDN tap history after this step: the last three rows of ``gdn_hist`` followed by the valid rows of
        ``aux_hidden_states`` -> (hist_new [2, 3, 2048] bf16, hist_valid_new [3], same dtype as ``gdn_hist_valid``)
        (region ``prologue``)."""

        if "prologue" in self.fused:
            return fused_region("prologue").gdn_history(self, aux_hidden_states, num_rows, gdn_hist, gdn_hist_valid)
        return self._gdn_history_reference(aux_hidden_states, num_rows, gdn_hist, gdn_hist_valid)

    def _gdn_history_reference(self, aux_hidden_states, num_rows, gdn_hist, gdn_hist_valid):
        device = aux_hidden_states.device
        fresh = aux_hidden_states[:, GDN_COL:H_PREV_COL].view(MAX_AUX_ROWS, len(ref.GDN_LAYERS), HIDDEN).permute(1, 0, 2)
        history = torch.cat((gdn_hist, fresh), dim=1)
        select = num_rows + torch.arange(3, device=device)
        hist_new = history.index_select(1, select)
        valid_cat = torch.cat((gdn_hist_valid, torch.ones(MAX_AUX_ROWS, dtype=gdn_hist_valid.dtype, device=device)))
        return hist_new, valid_cat.index_select(0, select)

    def _prologue(self, aux_hidden_states, num_rows, anchor_token):
        """Initial block states from the last accepted row of ``aux_hidden_states`` and the anchor token ->
        (raw_e_a [1, 2048] bf16, the anchor embedding; h [7, 2048] bf16, the block states before layer 0;
        all_ctx_deltas, the per-layer context injections: [5, 1, 2048] bf16 in the reference, a tuple of five [1, 2048]
        tensors in the fused region; both are indexed by the layer) (region ``prologue``)."""

        if "prologue" in self.fused:
            return fused_region("prologue").prologue(self, aux_hidden_states, num_rows, anchor_token)
        return self._prologue_reference(aux_hidden_states, num_rows, anchor_token)

    def _prologue_reference(self, aux_hidden_states, num_rows, anchor_token):
        d = self.draft
        eps = d.eps
        row = aux_hidden_states.index_select(0, num_rows - 1)  # [1, W]
        aux_prev = row[:, :FEATURE_COLS].view(5, HIDDEN)
        h_prev = row[:, H_PREV_COL:BLOCK_ID_COL]

        raw_e_a = F.embedding(anchor_token, d.embed_w)
        aux_cat = ref.rmsnorm(aux_prev, d.aux_norm_w5, eps).reshape(1, 5 * HIDDEN)
        aux_lat = F.silu(F.linear(aux_cat, d.aux_down_w).float()).to(torch.bfloat16)
        h_fused = (h_prev.float() + F.linear(aux_lat, d.aux_up_w).float()).to(torch.bfloat16)
        mtp_e = rmsnorm(raw_e_a, d.mtp_ew, eps)
        si_e = rmsnorm(raw_e_a, d.si_ew, eps)
        h_mtp = rmsnorm(h_fused, d.mtp_hw, eps)
        h_si = rmsnorm(h_fused, d.si_hw, eps)
        mtp_delta = F.linear(torch.cat((mtp_e, h_mtp), dim=-1), d.mtp_eh_w)
        si_lat = F.silu(F.linear(torch.cat((si_e, h_si), dim=-1), d.si_down_w).float()).to(torch.bfloat16)
        tail_delta = torch.bmm(si_lat.view(1, ROWS - 1, 512).transpose(0, 1), d.si_up).transpose(0, 1)

        anc_rms = ref.rms(raw_e_a, 1e-6)
        taps6 = torch.cat((aux_prev.view(1, 5, HIDDEN), h_prev[:, None]), dim=1)
        base_ctx = F.linear(taps6.reshape(1, 6 * HIDDEN), d.ctx_proj_w)
        res_ctx_5 = torch.matmul(taps6.permute(0, 2, 1), d.probs_5x6_t).permute(2, 0, 1)
        raw_ctx_5 = (base_ctx.unsqueeze(0) + res_ctx_5).view(5, HIDDEN)
        ctx5_n = rmsnorm(raw_ctx_5, d.ctx_norm_w, eps).view(5, 1, HIDDEN)
        all_ctx_deltas = torch.bmm(ctx5_n, d.w_ctx_inject_5_t)

        anchor = raw_e_a + mtp_delta
        slots = d.si_embed.float() + tail_delta.float()
        tail = (anc_rms[:, None] * slots).bfloat16()
        h = torch.cat((anchor, tail.view(ROWS - 1, HIDDEN)), dim=0)
        return raw_e_a, h, all_ctx_deltas

    def _attn_pre(self, lp, h, ctx_delta):
        """Start of a layer: ``h`` [7, 2048] plus the context injection ``ctx_delta`` [1, 2048], the input norm, the
        attention convolution kernel projection and the prepare half of the convolution ->
        (h [7, 2048] bf16, hn_conv [7, 2048] bf16, ak [7, 4 * 128] bf16) (region ``glue``)."""

        if "glue" in self.fused:
            return fused_region("glue").attn_pre(self, lp, h, ctx_delta)
        return self._attn_pre_reference(lp, h, ctx_delta)

    def _attn_pre_reference(self, lp, h, ctx_delta):
        h = h + ctx_delta
        hn = rmsnorm(h, lp["in_norm_w"], self.draft.eps)
        ak = F.linear(hn, lp["attn_conv_proj"])
        return h, sublayer_conv(hn, ak, lp["attn_conv_base"], 0), ak

    def _attn_mix(self, lp, ao, go, hn_conv, qsa_stats):
        """Combines the attention readers of a layer: the o-adapter residual on the QSA output ``ao`` [7, 2048] and, in
        the GDN layers, the gated GDN output ``go`` [7, 2048] (None otherwise; ``qsa_stats`` [7, 32] feeds the gate)
        -> [7, 2048] bf16 (region ``glue``)."""

        if "glue" in self.fused:
            return fused_region("glue").attn_mix(self, lp, ao, go, hn_conv, qsa_stats)
        return self._attn_mix_reference(lp, ao, go, hn_conv, qsa_stats)

    def _attn_mix_reference(self, lp, ao, go, hn_conv, qsa_stats):
        gd = lp["gdn"]
        if gd is not None:
            s_lat = F.linear(qsa_stats, gd["gate_s_down_w"]) + gd["gate_s_down_b"]
        ao = ao + F.linear(silu_bf16(F.linear(ao, lp["qsa_oadapt_down"])), lp["qsa_oadapt_up"])
        if gd is not None:
            lat_g = F.silu(F.linear(hn_conv, gd["gate_h_down_w"]).float() + s_lat).to(torch.bfloat16)
            dyn_g = F.linear(lat_g, gd["gate_up_w"])
            gated = (go * (gd["gate_base_scale"][None] + 0.5 * torch.tanh(dyn_g.float()))).to(torch.bfloat16)
            ao = (ao + gated).to(torch.bfloat16)
        return ao

    def _layer_tail(self, lp, h, ao, ak):
        """End of a layer: the finish half of the attention convolution with its residual, the post norm and the MLP
        block (kernel projection, convolution, SwiGLU, convolution, residual): ``h`` [7, 2048], the mixed attention
        output ``ao`` and the kernel projection ``ak`` of :meth:`_attn_pre` -> h [7, 2048] bf16 (region ``glue``)."""

        if "glue" in self.fused:
            return fused_region("glue").layer_tail(self, lp, h, ao, ak)
        return self._layer_tail_reference(lp, h, ao, ak)

    def _layer_tail_reference(self, lp, h, ao, ak):
        h = h + sublayer_conv(ao, ak, lp["attn_conv_base"], 1)
        hn = rmsnorm(h, lp["post_norm_w"], self.draft.eps)
        mk = F.linear(hn, lp["mlp_conv_proj"])
        hn_conv = sublayer_conv(hn, mk, lp["mlp_conv_base"], 0)
        mo = ref.swiglu(hn_conv, lp["mlp_w_gu"], lp["mlp_down"])
        return h + sublayer_conv(mo, mk, lp["mlp_conv_base"], 1)

    # ---- final norm, p1 projection and vocabulary shortlist ---------------------------------------------------
    def _p1_shortlist(self, h):
        """The final norm of the block states ``h`` [7, 2048], the p1 lm_head projection and the shortlist ->
        (h_raw [7, 2048] bf16, candidates [7, 1024] int32, p1 logits [7, vocab] bf16) (region ``shortlist``). The best
        four candidates of a row come first (the 4-bit tail speculates along them)."""

        if "shortlist" in self.fused:
            return fused_region("shortlist").p1_shortlist(self, h)
        return self._p1_shortlist_reference(h)

    def _p1_shortlist_reference(self, h):
        d = self.draft
        h_raw = rmsnorm(h, d.final_norm_w, d.eps)
        logits = F.linear(h_raw, d.lm_head_w)
        return h_raw, self.shortlist_reference(logits).int(), logits

    # ---- tail: seven sequential steps over the candidate shortlist --------------------------------------------
    def _tail_steps(self, h_raw, candidates, e_in_last, u_spine, anchor_token, p1_logits):
        """The sequential tail: step ``s`` embeds the previous token (the anchor for ``s = 0``), corrects ``h_raw[s]`` with it
        and the spine, runs the tail block and picks the best of ``candidates[s]`` by the exact lm_head logits ->
        tokens [7] int32 (region ``tail``). ``e_in_last`` [7, 2048] bf16 and ``u_spine`` [7, 512] fp32 come from the last
        hop. A model that drafts trees returns ``(tokens, parents, log_probs)`` [7] instead. ``p1_logits`` [7, vocab] only
        guide the speculation of the 4-bit kernel."""

        if "tail" in self.fused:
            return fused_region("tail").tail_steps(self, h_raw, candidates, e_in_last, u_spine, anchor_token, p1_logits)
        return self._tail_steps_reference(h_raw, candidates, e_in_last, u_spine, anchor_token)

    def _tail_steps_reference(self, h_raw, candidates, e_in_last, u_spine, anchor_token):
        d = self.draft
        eps = d.eps
        cur_tok = anchor_token
        out_toks = []
        k_steps, v_steps = [], []
        spine = rmsnorm(u_spine.bfloat16(), d.spine_norm_w, eps)
        for s in range(ROWS):
            e, w = F.embedding(cur_tok, d.embed_w), F.embedding(cur_tok, d.lm_head_w)
            diff = rmsnorm(e - e_in_last[s : s + 1], d.innov_norm_w, eps)
            in_lat = F.silu(F.linear(torch.cat((diff, spine[s : s + 1]), dim=-1), d.innov_down_w).float()).bfloat16()
            h_base = h_raw[s : s + 1] + F.linear(in_lat, d.innov_up_w)
            joint = torch.cat(
                (rmsnorm(h_base, d.tail_hn_w, eps), rmsnorm(e, d.tail_en_w, eps), rmsnorm(w, d.tail_ln_w, eps)), dim=-1
            )
            m = h_base + ref.swiglu(joint, d.tail_w_gu, d.tail_down_w)
            mn = rmsnorm(m, d.tail_pfx_norm_w, eps)
            q_t, k_t, v_t = F.linear(mn, d.tail_w_qkv).view(3, ref.TAIL_HEADS, 1, ref.TAIL_HEAD_DIM).float().unbind(0)
            k_steps.append(k_t)
            v_steps.append(v_t)
            k_all = torch.cat(k_steps, dim=1)  # [heads, s + 1, 128]
            v_all = torch.cat(v_steps, dim=1)
            scores = torch.matmul(q_t, k_all.transpose(1, 2)) * ref.TAIL_HEAD_DIM**-0.5
            probs = (scores + d.tail_alibi[:, s : s + 1, : s + 1]).softmax(-1)
            ao_t = torch.matmul(probs, v_all).reshape(1, -1).bfloat16()
            x = m + F.linear(ao_t, d.tail_pfx_o_w)
            ids = candidates[s].long()  # int64 keeps the indexing on CUDA kernels (GatherND has none for int32)
            logits = torch.matmul(x.float(), F.embedding(ids, d.lm_head_w).float().t())
            cur_tok = ids[logits.argmax(-1)]
            out_toks.append(cur_tok)
        return torch.cat(out_toks).int()

    def forward(
        self,
        aux_hidden_states,
        num_rows,
        anchor_token,
        committed_length,
        gdn_hist,
        gdn_hist_valid,
        key_23,
        value_23,
        key_27,
        value_27,
        key_31,
        value_31,
        key_35,
        value_35,
        key_39,
        value_39,
        gdn_state_34,
        gdn_state_38,
    ):
        d = self.draft
        caches = (
            (key_23, value_23),
            (key_27, value_27),
            (key_31, value_31),
            (key_35, value_35),
            (key_39, value_39),
        )
        # a reshape aliases the input, while indexing the batch axis would copy the 2 MB state
        state_shape = (ref.GDN_V_HEADS, ref.GDN_HEAD_DIM, ref.GDN_HEAD_DIM)
        states = {34: gdn_state_34.view(state_shape), 38: gdn_state_38.view(state_shape)}

        qsa_ctx = self._qsa_prepare(aux_hidden_states, num_rows, committed_length)
        hist_new, hist_valid_new = self._gdn_history(aux_hidden_states, num_rows, gdn_hist, gdn_hist_valid)
        raw_e_a, h, all_ctx_deltas = self._prologue(aux_hidden_states, num_rows, anchor_token)

        q_steer = u_spine = e_in_last = None
        for li, lp in enumerate(d.layers):
            h, hn_conv, ak = self._attn_pre(lp, h, all_ctx_deltas[li])
            key, value = caches[li]
            ao, qsa_stats = self._qsa(lp, hn_conv, q_steer, qsa_ctx, key, value, li)
            gd, go = lp["gdn"], None
            if gd is not None:
                target = gd["target_lid"]
                go = self._gdn(
                    lp, hn_conv, q_steer, hist_new[ref.GDN_LAYERS.index(target)], hist_valid_new, states[target]
                )
            ao = self._attn_mix(lp, ao, go, hn_conv, qsa_stats)
            h = self._layer_tail(lp, h, ao, ak)
            if li < ref.NUM_HOPS:
                h, e_in_last, u_spine, q_steer = self._hop(li, h, raw_e_a, u_spine)

        h_raw, candidates, p1_logits = self._p1_shortlist(h)
        nodes = self._tail_steps(h_raw, candidates, e_in_last, u_spine, anchor_token, p1_logits)
        if self.drafts_trees:
            tokens, parents, log_probs = nodes
            outputs = (tokens.view(1, ROWS, 1), log_probs.view(1, ROWS, 1, 1), hist_new, hist_valid_new, parents.view(1, ROWS, 1))
        else:
            candidate_ids = nodes.int().view(1, ROWS, 1)
            # derived from the tokens so the graph output is a computed tensor (an initializer output breaks CUDA graph capture)
            scores_out = candidate_ids.float().view(1, ROWS, 1, 1) * 0.0
            outputs = (candidate_ids, scores_out, hist_new, hist_valid_new)
        if self.debug_outputs:
            outputs += (candidates.int(),)
        return outputs


def export_onnx(module: Dspine2Onnx, example_inputs: dict[str, torch.Tensor], path: str, opset: int = 21) -> None:
    """Export ``module`` with the dynamo exporter (needs ``onnxscript``) to ``path`` plus external data.

    The KV capacity stays a dynamic axis. Opset 21 avoids the opset-23 RMSNorm fusion, which produces BF16
    inputs with FP32 scales; the large initializers shared by the embedding / lm_head users are deduplicated."""

    from onnx_ir.passes import common

    names = list(example_inputs)
    capacity = torch.export.Dim("capacity", min=ref.K_SEL + 1, max=1 << 20)
    dynamic: dict[str, object] = {name: None for name in names}
    for layer in ref.QSA_LAYERS:
        dynamic[f"key_{layer}"] = {2: capacity}
        dynamic[f"value_{layer}"] = {2: capacity}
    outputs = ["draft_candidate_ids", "draft_scores", "gdn_hist_out", "gdn_hist_valid_out"]
    if module.drafts_trees:
        outputs.append("draft_parents")
    if module.debug_outputs:
        outputs.append("shortlist")
    with torch.no_grad():
        program = torch.onnx.export(
            module,
            (),
            kwargs=example_inputs,
            dynamo=True,
            input_names=names,
            output_names=outputs,
            dynamic_shapes=dynamic,
            opset_version=opset,
            external_data=True,
            optimize=True,
            custom_translation_table=onnx_translation_table(module.fused),
        )
    common.DeduplicateHashedInitializersPass(size_limit=1 << 40)(program.model)
    name_initializers(program.model, module)
    program.save(path, external_data=True)


def name_initializers(model, module: Dspine2Onnx) -> int:
    """Rename the exporter's ``lifted_tensor_N`` initializers to the parameter names of ``module`` (``embed_w``,
    ``layers_0_mlp_w_gu`` ...), found through the storage they share, so that a post-export pass (see
    ``dspine2_quantize``) can select weights by name. Returns the number of renamed initializers; initializers
    the exporter derived (folded constants, shape values) keep their names."""

    by_ptr: dict[int, list[tuple[str, torch.Tensor]]] = {}
    for name, param in module.params.items():
        by_ptr.setdefault(param.data_ptr(), []).append((name, param))
    renamed = 0
    for init in list(model.graph.initializers.values()):
        raw = getattr(init.const_value, "raw", None)
        found = by_ptr.get(raw.data_ptr()) if isinstance(raw, torch.Tensor) else None
        if not found or len(found) != 1:
            continue
        name, param = found[0]
        if name not in model.graph.initializers and raw.shape == param.shape and raw.dtype == param.dtype:
            init.name = name
            renamed += 1
    return renamed
