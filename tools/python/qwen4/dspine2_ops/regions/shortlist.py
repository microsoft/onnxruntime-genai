# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Region ``shortlist``: final norm, p1 lm_head projection and the vocabulary shortlist (work package D).

Dispatch functions called by :class:`dspine2_onnx.Dspine2Onnx` when ``"shortlist"`` is in ``fused``:

* ``p1_shortlist(model, h)`` -> (h_raw [7, 2048] bf16, candidates [7, 1024] int32, p1 logits [7, vocab] bf16)
* ``shortlist(model, logits)`` -> [rows, 1024] token ids (only used by tools that project the logits themselves)

The lm_head projection stays an ``F.linear`` of the p1 weight (a plain MatMul node of the graph, so that it can be
quantised later); the tiled top-k that followed it (a cast, a pad, a transpose, two RadixTopK kernels and ~30 elementwise
kernels of the index arithmetic) is the torch op ``dspine2::sl_topk`` that is exported as two nodes, ``Dspine2SlTile`` (a
warp per tile selects its best 8 tokens) and ``Dspine2SlSelect`` (a radix select of the best 1024 survivors per row;
``ops/sl_topk.cu``). Production uses the tiled selection of ``dspine2_reference.tencent_vocab_topk``;
a drafter built with the exact top-k keeps the plain ``topk`` (it has no tiles to fuse)."""

import dspine2_reference as ref
import torch
import torch.nn.functional as F

from dspine2_ops.schema import custom_op

TILE = 1024  # tokens per tile of the tiled selection
KEEP = 8  # survivors per tile
FRONT = 4  # candidates that lead the shortlist, best first
CANDIDATES = ref.PASS1_TOPK  # shortlist size

_sl_tile_node = custom_op("Dspine2SlTile", ["logits"], ["survivors"])
_sl_select_node = custom_op("Dspine2SlSelect", ["survivors"], ["candidates"])


@torch.library.custom_op("dspine2::sl_topk", mutates_args=())
def sl_topk(logits: torch.Tensor) -> torch.Tensor:
    """Tencent's tiled shortlist of ``logits`` [rows, vocab] (bf16): the best 8 of every tile of 1024 strided tokens, then
    the best 1024 of those survivors -> [rows, 1024] int32 token ids.

    Ties are resolved like the kernel does: higher value first, then the lower lane of the tile, then the lower survivor
    position. The ids are in the kernel's order: the best four survivors, best first, then the other ones above the 1024th
    value in survivor order, then the ones equal to it in survivor order (a stable sort of the survivors would order them by
    value)."""

    rows, vocab = logits.shape
    tiles = (vocab + TILE - 1) // TILE
    survivors = tiles * KEEP
    padded = F.pad(logits.float(), (0, tiles * TILE - vocab), value=-torch.inf)
    blocks = padded.view(rows, TILE // 4, tiles, 4).transpose(1, 2).reshape(rows, tiles, TILE)
    values, lanes = blocks.sort(dim=-1, descending=True, stable=True)
    values = values[..., :KEEP].reshape(rows, survivors)
    lanes = lanes[..., :KEEP].reshape(rows, survivors)
    kth = values.topk(CANDIDATES, dim=-1).values[:, -1:]
    front = values.sort(dim=-1, descending=True, stable=True).indices[:, :FRONT]
    rest = torch.ones_like(values, dtype=torch.bool).scatter_(1, front, False)
    better = (values > kth) & rest
    tie = (values == kth) & rest
    n_first = FRONT + better.sum(1, keepdim=True)
    tie_rank = tie.cumsum(1) - 1
    keep = better | (tie & (tie_rank < CANDIDATES - n_first)) | ~rest
    slot = torch.where(better, FRONT + better.cumsum(1) - 1, n_first + tie_rank)
    slot.scatter_(1, front, torch.arange(FRONT, device=logits.device).expand(rows, -1))
    position = torch.arange(survivors, device=logits.device)
    token = ((lanes // 4) * tiles + position // KEEP) * 4 + lanes % 4
    out = torch.empty(rows, CANDIDATES + 1, dtype=torch.int64, device=logits.device)
    out.scatter_(1, torch.where(keep, slot, CANDIDATES), token)  # column 1024 swallows the dropped survivors
    return out[:, :CANDIDATES].int()


@sl_topk.register_fake
def _(logits):
    return logits.new_empty((logits.shape[0], CANDIDATES), dtype=torch.int32)


def _translate_sl_topk(logits):
    # two single-output nodes (the survivors are the scratch between them): the Gathers that index the candidates row by
    # row are fused into one Split by ORT only when their producer has a single output
    return _sl_select_node(_sl_tile_node(logits))


# aten-level op -> translation, merged into the exporter's custom_translation_table
TRANSLATIONS = {torch.ops.dspine2.sl_topk.default: _translate_sl_topk}


def _candidates(model, logits):
    """[rows, 1024] int32 token ids of the shortlist of ``logits``."""

    if model.exact_topk:
        return logits.float().topk(CANDIDATES).indices.int()
    return torch.ops.dspine2.sl_topk(logits)


def p1_shortlist(model, h):
    d = model.draft
    h_raw = torch.ops.dspine2.rmsnorm(h, d.final_norm_w, d.eps)
    logits = F.linear(h_raw, d.lm_head_w)
    return h_raw, _candidates(model, logits), logits


def shortlist(model, logits):
    return _candidates(model, logits).long()
