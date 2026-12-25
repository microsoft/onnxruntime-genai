# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Eager PyTorch reference of the Qwen4 DSpine2 b8 block drafter.

DSpine2 is not a DFlash2-style drafter. It keeps no draft KV cache: each draft step reads

* the target state at the last committed row (``h_prev`` and the five feature taps ``aux_prev``),
* up to 2048 selected rows of the target's own QSA key/value cache for the five QSA layers 23/27/31/35/39,
* the committed gated-delta-net (GDN) states of target layers 34 and 38 and the last three committed rows
  of their layer inputs,

and proposes the next seven tokens of the block (anchor plus seven proposals) with a greedy causal tail walk.
The proposals are a point mass, so lossless verification at any temperature accepts a proposal exactly when the
target's own sample equals it.

Target taps use the ``hc_mix`` convention: the mixed, normalized input of the attention stage of target layer
``L`` for ``L`` in :data:`AUX_LAYERS` (the ``target_layer_ids`` plus one for the features, and the two GDN
layers). ``h_prev`` is the output of the final hyper-connection mixer, the input of the lm_head.

The numerics follow the public Tencent DSpine2 plugin and its vLLM / SGLang ports (BF16 activations, FP32
accumulation where they use it). Everything is plain PyTorch, batched over ``c`` requests.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

NUM_PROPOSALS = 7
K_SEL = 2048
W_LOC = 512
N_SPARSE = K_SEL - W_LOC
COMPRESS_RATIO = 4
QSA_HEAD_DIM = 256
QSA_ROTARY_DIM = 64
QSA_Q_HEADS = 16
QSA_KV_HEADS = 2
GDN_HEAD_DIM = 128
GDN_K_HEADS = 16
GDN_V_HEADS = 32
HOP_HEADS = 8
HOP_HEAD_DIM = 64
TAIL_HEADS = 16
TAIL_HEAD_DIM = 128
CONV_TAPS = 2
CONV_GROUP_SIZE = 16

NUM_LAYERS = 5
QSA_LAYERS = (23, 27, 31, 35, 39)
GDN_LAYER_MAP = (None, None, 34, 34, 38)
GDN_MODES = ("none", "none", "readonly", "inblock_wy", "inblock_wy")
GDN_LAYERS = (34, 38)
TARGET_LAYER_IDS = (19, 23, 27, 31, 35)
FEATURE_LAYERS = tuple(i + 1 for i in TARGET_LAYER_IDS)
AUX_LAYERS = tuple(sorted(set(FEATURE_LAYERS) | set(GDN_LAYERS)))
FEATURE_AUX_INDICES = tuple(AUX_LAYERS.index(i) for i in FEATURE_LAYERS)
GDN_AUX_INDICES = {layer: AUX_LAYERS.index(layer) for layer in GDN_LAYERS}
NUM_HOPS = 4
PASS1_TOPK = 1024


@dataclass(frozen=True)
class DSpine2Spec:
    hidden_size: int
    vocab_size: int
    eps: float
    rope_theta: float


def load_spec(path: str | Path) -> DSpine2Spec:
    """Read ``config.json`` and check the structural constants this module hard-codes."""

    config = json.loads((Path(path) / "config.json").read_text())
    spec = config["dspine2_config"]
    expected = {
        "version": 2,
        "block_size": NUM_PROPOSALS + 1,
        "num_proposals": NUM_PROPOSALS,
        "target_layer_ids": list(TARGET_LAYER_IDS),
        "qsa_target_layers": list(QSA_LAYERS),
        "gdn_layer_map": list(GDN_LAYER_MAP),
        "gdn_modes": list(GDN_MODES),
        "k_sel": K_SEL,
        "w_loc": W_LOC,
        "pass1_topk_cand": PASS1_TOPK,
        "qsa_head_dim": QSA_HEAD_DIM,
        "qsa_num_heads": QSA_Q_HEADS,
        "qsa_num_kv_heads": QSA_KV_HEADS,
        "qsp_num_heads": HOP_HEADS,
        "tail_num_heads": TAIL_HEADS,
    }
    for key, value in expected.items():
        if spec.get(key) != value:
            raise ValueError(f"unsupported dspine2_config[{key!r}] = {spec.get(key)!r}, expected {value!r}")
    if config.get("partial_rotary_factor") != 0.25 or config.get("head_dim") != QSA_HEAD_DIM:
        raise ValueError("unsupported rotary / head configuration")
    return DSpine2Spec(
        hidden_size=int(config["hidden_size"]),
        vocab_size=int(config["vocab_size"]),
        eps=float(config.get("rms_norm_eps", 1e-6)),
        rope_theta=float(config.get("rope_theta", 1e7)),
    )


def load_checkpoint(path: str | Path) -> dict[str, torch.Tensor]:
    """All tensors of ``model.safetensors`` keyed without the ``model.`` prefix, on the CPU."""

    from safetensors import safe_open

    out: dict[str, torch.Tensor] = {}
    with safe_open(str(Path(path) / "model.safetensors"), framework="pt", device="cpu") as handle:
        for name in handle.keys():  # noqa: SIM118 - safetensors handles are not mappings
            out[name.removeprefix("model.")] = handle.get_tensor(name)
    return out


def validate_codebook(raw: Mapping[str, torch.Tensor], vocab_size: int, hidden_size: int) -> None:
    core_ids = raw["bridge.core_ids"]
    cluster_ids = raw["bridge.cluster_token_ids"]
    if core_ids.dtype != torch.int64 or core_ids.shape != (8192,):
        raise ValueError("bridge.core_ids must be int64[8192]")
    if (core_ids < 0).any() or (core_ids >= vocab_size).any() or torch.unique(core_ids).numel() != 8192:
        raise ValueError("bridge.core_ids must be 8192 unique ids inside the vocabulary")
    if cluster_ids.shape != (1024, 256) or cluster_ids.dtype != torch.int32 or (cluster_ids >= vocab_size).any():
        raise ValueError("bridge.cluster_token_ids must be int32[1024, 256] inside the vocabulary")
    valid = cluster_ids >= 0
    if not torch.equal(raw["bridge.cluster_valid_mask"].bool(), valid):
        raise ValueError("bridge.cluster_valid_mask must equal cluster_token_ids >= 0")
    novel = valid & ~torch.isin(cluster_ids.clamp_min(0).long(), core_ids)
    if not torch.equal(raw["bridge.cluster_is_novel"].bool(), novel):
        raise ValueError("bridge.cluster_is_novel must equal valid & ~in_core")
    for name in ("bridge.centroids_raw", "bridge.centroids_unit"):
        if raw[name].shape != (1024, hidden_size) or not torch.isfinite(raw[name].float()).all():
            raise ValueError(f"{name} is malformed")


# --------------------------------------------------------------------------------------------------
# Numerical helpers


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``x * rsqrt(mean(x^2) + eps) * w`` in FP32, rounded to ``x.dtype``."""

    xf = x.float()
    out = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * weight.float()
    return out.to(x.dtype)


def swiglu(x: torch.Tensor, gate_up: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
    """SwiGLU with the activation product in FP32 and a BF16 down projection."""

    gate, up = F.linear(x, gate_up).float().chunk(2, dim=-1)
    return F.linear((F.silu(gate) * up).to(x.dtype), down)


def rms(states: torch.Tensor, min_variance: float = torch.finfo(torch.float32).tiny) -> torch.Tensor:
    return states.float().square().mean(-1, keepdim=True).clamp_min(min_variance).sqrt()


def candidate_logits(states: torch.Tensor, weight: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    return torch.einsum("...kh,...jh->...kj", states.float(), weight[ids].float())


def grouped_conv(x: torch.Tensor, delta: torch.Tensor, base: torch.Tensor, block: int) -> torch.Tensor:
    """Two-tap grouped convolution of the DFlash2 sub-layers: ``x`` [n, hidden] bf16 in blocks of ``block``
    rows, ``delta`` [n, taps, groups] and ``base`` [taps, hidden]; shifts never cross a block."""

    n, hidden = x.shape
    groups = hidden // CONV_GROUP_SIZE
    blocks = x.unflatten(-1, (groups, CONV_GROUP_SIZE))
    coefficients = base.view(1, CONV_TAPS, groups, CONV_GROUP_SIZE) + delta.unsqueeze(-1)
    out = coefficients[:, 0] * blocks
    position = torch.arange(n, device=x.device) % block
    for tap in range(1, CONV_TAPS):
        shifted = F.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
        out += coefficients[:, tap] * shifted * (position >= tap).view(-1, 1, 1)
    return out.flatten(-2)


def sublayer_conv(x: torch.Tensor, projection: torch.Tensor, base: torch.Tensor, side: int) -> torch.Tensor:
    """The prepare (``side`` 0) or finish (1) half of a DFlash2 sub-layer kernel over the proposal rows."""

    _, width, hidden = x.shape
    groups = hidden // CONV_GROUP_SIZE
    delta = projection.reshape(-1, 2, CONV_TAPS, groups)[:, side]
    kernel = base.view(2, CONV_TAPS, hidden)[side]
    return grouped_conv(x.flatten(0, 1), delta, kernel, width).to(x.dtype).view_as(x)


def gdn_conv(x: torch.Tensor, boundary: torch.Tensor, valid: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Causal four-tap convolution + SiLU over projected GDN channels; ``boundary`` [c, 3, C] holds the
    projections of the last three committed rows (zero where ``valid`` is false)."""

    history = torch.where(valid.bool().unsqueeze(-1), boundary, torch.zeros_like(boundary))
    rows = torch.cat((history, x), dim=1).float()
    w = weight.float()
    out = rows[:, 3:] * w[:, 3]
    for tap in (2, 1, 0):
        out += rows[:, tap : tap + x.shape[1]] * w[:, tap]
    return F.silu(out)


def normalize_head(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + 1e-6)


def alibi(heads: int, positions: int, device) -> torch.Tensor:
    index = torch.arange(positions, device=device)
    dist = (index[:, None] - index).clamp_min(0).float()
    slopes = torch.tensor([-0.25 * 2 ** (i / (heads - 1)) for i in range(heads)], device=device, dtype=torch.float32)
    return slopes[:, None, None] * dist


def tencent_vocab_topk(logits: torch.Tensor, k_cand: int) -> torch.Tensor:
    """Tencent's tiled shortlist (tile 1024, groups of four tokens interleaved across tiles, 8 kept per tile)."""

    rows, vocab = logits.shape
    tile = 1024
    tiles = (vocab + tile - 1) // tile
    keep = 6 if k_cand <= 512 else 8 if k_cand <= 1024 else 12
    if k_cand > tiles * keep:
        return logits.topk(k_cand).indices.int()
    out = logits.new_empty((rows, k_cand), dtype=torch.int32)
    for chunk, result in zip(logits.split(16), out.split(16), strict=True):
        padded = F.pad(chunk.float(), (0, tiles * tile - vocab), value=-torch.inf)
        blocks = padded.unflatten(1, (tile // 4, tiles, 4)).transpose(1, 2).flatten(2)
        values, lanes = blocks.sort(dim=-1, descending=True, stable=True)
        selected = values[..., :keep].flatten(1).topk(k_cand).indices
        lane = lanes[..., :keep].flatten(1).gather(1, selected)
        result.copy_(((lane // 4 * tiles + selected // keep) * 4 + lane % 4).int())
    return out


def exact_vocab_topk(logits: torch.Tensor, k_cand: int) -> torch.Tensor:
    return logits.topk(k_cand).indices.int()


def normalize_qsa_positions(raw_groups: torch.Tensor, committed_len: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Turn the target indexer's selected groups [c, 512] (-1 padded, best first) into at most 2048 key/value
    positions per request: the first 1536 selected tokens older than the local window, followed by the
    contiguous last 512 committed positions. Histories of at most 2048 tokens are read whole."""

    columns = torch.arange(K_SEL, device=raw_groups.device)
    tail_start = committed_len - W_LOC
    cand = raw_groups.long().repeat_interleave(COMPRESS_RATIO, dim=1)
    cand = cand * COMPRESS_RATIO + columns % COMPRESS_RATIO
    valid = (cand >= 0) & (cand < tail_start[:, None])
    order = torch.where(valid, columns, K_SEL).argsort(dim=1)
    long_out = cand.masked_fill(~valid, -1).gather(1, order)
    long_out[:, N_SPARSE:] = -1
    n_sparse = valid.sum(dim=1).clamp_max(N_SPARSE)
    offsets = columns[:W_LOC]
    long_out.scatter_(1, n_sparse[:, None] + offsets, tail_start[:, None] + offsets)
    use_long = committed_len > K_SEL
    short = torch.where(columns < committed_len[:, None], columns, -1)
    out = torch.where(use_long[:, None], long_out, short)
    count = torch.where(use_long, n_sparse + W_LOC, committed_len.clamp_min(0))
    return out.int(), count.int()


# --------------------------------------------------------------------------------------------------
# Model


KvReader = Callable[[int, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


@dataclass(frozen=True)
class TailContext:
    """What the tail walk reads: ``h_raw``, ``e_in`` and ``spine`` [c, 7, 2048] BF16, ``candidates`` [c, 7, 1024]."""

    h_raw: torch.Tensor
    candidates: torch.Tensor
    e_in: torch.Tensor
    spine: torch.Tensor


@dataclass(frozen=True)
class TailTree:
    """Nodes in creation order: node 0 is the anchor and parents precede their children."""

    tokens: list[int]
    parents: list[int]
    depths: list[int]
    path_logp: list[float]


class DSpine2Draft:
    """Packed weights plus :meth:`forward`; the embedding and lm_head come from the target."""

    def __init__(
        self,
        spec: DSpine2Spec,
        raw: Mapping[str, torch.Tensor],
        embed_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        device: torch.device | str,
        vocab_topk: str = "tencent",
    ) -> None:
        self.spec = spec
        self.device = torch.device(device)
        self.eps = spec.eps
        hidden = spec.hidden_size
        expected = (spec.vocab_size, hidden)
        if tuple(embed_weight.shape) != expected or tuple(lm_head_weight.shape) != expected:
            raise ValueError(f"embedding / lm_head must be {expected}")
        validate_codebook(raw, spec.vocab_size, hidden)
        self.topk = {"tencent": tencent_vocab_topk, "exact": exact_vocab_topk}[vocab_topk]
        dev = self.device
        used: set[str] = set()

        def take(name: str) -> torch.Tensor:
            used.add(name)
            return raw[name].to(dev)

        def bf16(name: str) -> torch.Tensor:
            return take(name).to(torch.bfloat16).contiguous()

        def packed(prefix: str, *projections: str) -> torch.Tensor:
            return torch.cat([bf16(f"{prefix}.{proj}.weight") for proj in projections])

        def scaled(name: str, scale: torch.Tensor) -> torch.Tensor:
            return (take(name).float() * scale.float()).bfloat16().contiguous()

        self.embed_w = embed_weight.to(dev, torch.bfloat16).contiguous()
        self.lm_head_w = lm_head_weight.to(dev, torch.bfloat16).contiguous()
        core_ids = take("bridge.core_ids")
        self.emb_core = self.embed_w.index_select(0, core_ids)
        self.lm_head_core = self.lm_head_w.index_select(0, core_ids)
        self.cluster_token_ids = take("bridge.cluster_token_ids").clamp_min(0).long()
        self.cluster_is_novel = take("bridge.cluster_is_novel").bool()
        for name in ("bridge.cluster_valid_mask", "bridge.centroids_raw", "bridge.centroids_unit"):
            used.add(name)

        self.aux_norm_w5 = torch.stack([bf16(f"aux_fusion.norms.{i}.weight") for i in range(5)])
        self.aux_down_w = bf16("aux_fusion.down.weight")
        self.aux_up_w = bf16("aux_fusion.up.weight")
        self.mtp_ew = bf16("mtp_slot0.enorm.weight")
        self.mtp_hw = bf16("mtp_slot0.hnorm.weight")
        self.mtp_eh_w = scaled("mtp_slot0.eh_proj.weight", take("mtp_slot0.gate")[:, None])
        self.si_ew = bf16("slot_init.enorm.weight")
        self.si_hw = bf16("slot_init.hnorm.weight")
        self.si_down_w = bf16("slot_init.down.weight")
        self.si_up = bf16("slot_init.up")
        self.si_embed = bf16("slot_init.slot_embed")
        self.ctx_proj_w = bf16("context_proj.weight")
        self.ctx_norm_w = bf16("context_norm.weight")
        self.probs_5x6_t = F.softmax(take("layer_fusion_weights").float(), dim=-1).t().to(torch.bfloat16).contiguous()
        self.w_ctx_inject_5_t = torch.stack(
            [scaled(f"layers.{i}.ctx_inject_proj.weight", take(f"layers.{i}.ctx_inject_gate")[:, None]).t() for i in range(5)]
        )
        frequencies = torch.arange(0, QSA_ROTARY_DIM, 2, device=dev, dtype=torch.float32) / QSA_ROTARY_DIM
        self.rope_inv_freq = 1.0 / (spec.rope_theta**frequencies)

        self.layers: list[dict] = []
        for li in range(NUM_LAYERS):
            p = f"layers.{li}"
            qp = f"{p}.qsa_reader"
            wq, wk, wv = (bf16(f"{qp}.{n}_proj.weight") for n in "qkv")
            gdn = None
            mode = GDN_MODES[li]
            if mode != "none":
                gp, cp = f"{p}.gdn_reader", f"{p}.clsm_gate"
                gq, gz = bf16(f"{gp}.q_proj.weight"), bf16(f"{gp}.in_proj_z.weight")
                conv_q = bf16(f"{gp}.conv_q_weight")
                gdn = {
                    "mode": mode,
                    "target_lid": GDN_LAYER_MAP[li],
                    "w_q": gq,
                    "norm_w": bf16(f"{gp}.norm.weight"),
                    "out_proj": bf16(f"{gp}.out_proj.weight"),
                    "gate_base_scale": take(f"{cp}.base_scale").float(),
                    "gate_h_down_w": bf16(f"{cp}.h_down.weight"),
                    "gate_s_down_w": take(f"{cp}.s_down.weight").float(),
                    "gate_s_down_b": take(f"{cp}.s_down.bias").float(),
                    "gate_up_w": bf16(f"{cp}.gate_up.weight"),
                }
                if mode == "readonly":
                    gdn["w_z"] = gz
                    gdn["conv_w"] = conv_q
                else:
                    gkv = bf16(f"{gp}.kv_proj.weight")
                    ga, gb = bf16(f"{gp}.in_proj_a.weight"), bf16(f"{gp}.in_proj_b.weight")
                    gdn["w_kvzab"] = torch.cat((gkv, gz, ga, gb))
                    gdn["w_qkv_bnd"] = torch.cat((gq, gkv))
                    gdn["conv_w"] = torch.cat((conv_q, bf16(f"{gp}.conv_kv_weight")))
                    gdn["dt_bias"] = take(f"{gp}.dt_bias").float()
                    gdn["A_log"] = take(f"{gp}.A_log").float()
            self.layers.append(
                {
                    "qsa_lid": QSA_LAYERS[li],
                    "in_norm_w": bf16(f"{p}.input_layernorm.weight"),
                    "post_norm_w": bf16(f"{p}.post_attention_layernorm.weight"),
                    "attn_conv_base": bf16(f"{p}.attn_conv.base_kernel").float(),
                    "attn_conv_proj": bf16(f"{p}.attn_conv.kernel_projection.weight"),
                    "mlp_conv_base": bf16(f"{p}.mlp_conv.base_kernel").float(),
                    "mlp_conv_proj": bf16(f"{p}.mlp_conv.kernel_projection.weight"),
                    "qsa_w_qkv": torch.cat((wq, wk, wv)),
                    "qsa_o_proj": bf16(f"{qp}.o_proj.weight"),
                    "qsa_q_norm_1p": 1 + take(f"{qp}.q_norm.weight").float(),
                    "qsa_k_norm_1p": 1 + take(f"{qp}.k_norm.weight").float(),
                    "qsa_q_scale_1p": 1 + take(f"{qp}.q_scale").view(QSA_Q_HEADS, QSA_HEAD_DIM).float(),
                    "qsa_sink": take(f"{qp}.sink_logits").float(),
                    "qsa_oadapt_down": bf16(f"{qp}.o_adapt_down.weight"),
                    "qsa_oadapt_up": bf16(f"{qp}.o_adapt_up.weight"),
                    "gdn": gdn,
                    "mlp_w_gu": packed(f"{p}.mlp", "gate_proj", "up_proj"),
                    "mlp_down": bf16(f"{p}.mlp.down_proj.weight"),
                }
            )
        self.final_norm_w = bf16("norm.weight")
        self.qsp_alibi = alibi(HOP_HEADS, NUM_PROPOSALS, dev)

        def scaled_hop(proj: str, scales: str, hop: int) -> torch.Tensor:
            return scaled(f"bridge.{proj}.{hop}.weight", take(f"bridge.{scales}")[hop])

        self.qsp_hops: list[dict] = []
        for hop in range(NUM_HOPS):
            self.qsp_hops.append(
                {
                    "read_norm_w": bf16(f"bridge.read_norms.{hop}.weight"),
                    "w_read_gd": packed("bridge", f"read_gate.{hop}", f"read_down.{hop}"),
                    "read_up_w": scaled_hop("read_up", "read_res_scales", hop),
                    "router_w": bf16(f"bridge.cluster_routers.{hop}.weight"),
                    "beta": 0.5 + 11.5 * take("bridge.raw_inv_temp")[hop].float().sigmoid(),
                    "emb_norm_w": bf16(f"bridge.emb_norms.{hop}.weight"),
                    "state_norm_w": bf16(f"bridge.state_norms.{hop}.weight"),
                    "w_hn_all": packed("bridge", "pfx_q", "gate_q", f"ctx_mods.{hop}"),
                    "w_en_all": packed("bridge", "pfx_k", "pfx_v", "adj_v", "gate_e", f"steer_e_projs.{hop}"),
                    "gate_bias": take("bridge.gate_biases")[hop].float().contiguous(),
                    "rec_bias": take("bridge.rec_gate_biases")[max(0, hop - 1)].float().contiguous(),
                    "write_proj": bf16(f"bridge.write_projs.{hop}.weight"),
                    "write_scale": take("bridge.write_scales")[hop].float(),
                    "steer_out": scaled_hop("steer_out_projs", "steer_scales", hop),
                }
            )
        self.innov_norm_w = bf16("bridge.innov_norm.weight")
        self.spine_norm_w = bf16("bridge.spine_norm.weight")
        self.innov_down_w = bf16("bridge.innov_down.weight")
        self.innov_up_w = bf16("bridge.innov_up.weight")
        self.tail_hn_w = bf16("tail_corrector.h_norm.weight")
        self.tail_en_w = bf16("tail_corrector.embed_norm.weight")
        self.tail_ln_w = bf16("tail_corrector.lm_norm.weight")
        self.tail_w_gu = packed("tail_corrector", "gate_proj", "up_proj")
        self.tail_down_w = bf16("tail_corrector.down_proj.weight")
        self.tail_pfx_norm_w = bf16("tail_corrector.pfx_norm.weight")
        self.tail_w_qkv = packed("tail_corrector", "pfx_q", "pfx_k", "pfx_v")
        self.tail_pfx_o_w = bf16("tail_corrector.pfx_o.weight")
        self.tail_alibi = alibi(TAIL_HEADS, NUM_PROPOSALS, dev)

        leftover = sorted(set(raw) - used)
        if leftover:
            raise ValueError(f"unused DSpine2 checkpoint tensors: {leftover}")

    # ---- QSA reader over the target KV ---------------------------------------------------------------
    def _qsa_attention(self, lp, hn_conv, q_steer, anc_pos, positions, counts, kv_reader):
        c, rows, _ = hn_conv.shape
        n_rows = c * rows
        w_q, w_kv = lp["qsa_w_qkv"].split((QSA_Q_HEADS * 512, QSA_KV_HEADS * 512))
        if q_steer is None:
            q_src, kv_src = F.linear(hn_conv, lp["qsa_w_qkv"]).split((QSA_Q_HEADS * 512, QSA_KV_HEADS * 512), dim=-1)
        else:
            q_src = F.linear(hn_conv + q_steer, w_q)
            kv_src = F.linear(hn_conv + 0.5 * q_steer, w_kv)
        q_raw = q_src.reshape(n_rows, QSA_Q_HEADS, 512)
        q_vec = q_raw[..., :QSA_HEAD_DIM].float()
        gate = q_raw[..., QSA_HEAD_DIM:].to(torch.bfloat16)
        k_vec, v_blk = kv_src.reshape(n_rows, 2, QSA_KV_HEADS, QSA_HEAD_DIM).unbind(1)
        q_norm = rmsnorm(q_vec, lp["qsa_q_norm_1p"], self.eps).to(torch.bfloat16)
        k_norm = rmsnorm(k_vec, lp["qsa_k_norm_1p"], self.eps).to(torch.bfloat16)

        pos = (anc_pos[:, None] + torch.arange(rows, device=anc_pos.device)).reshape(n_rows)
        angles = pos.float()[:, None] * self.rope_inv_freq
        cos, sin = angles.cos().unsqueeze(-2), angles.sin().unsqueeze(-2)
        for states in (q_norm, k_norm):
            x1, x2 = states[..., :QSA_ROTARY_DIM].float().chunk(2, dim=-1)
            rotated = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
            states[..., :QSA_ROTARY_DIM] = rotated.to(states.dtype)
        q = (q_norm.float() * lp["qsa_q_scale_1p"][None]).to(torch.bfloat16).reshape(c, rows, QSA_Q_HEADS, QSA_HEAD_DIM)
        k_blk = k_norm.reshape(c, rows, QSA_KV_HEADS, QSA_HEAD_DIM).float()
        v_blk = v_blk.reshape(c, rows, QSA_KV_HEADS, QSA_HEAD_DIM).float()
        gate = gate.reshape(c, rows, QSA_Q_HEADS, QSA_HEAD_DIM)

        k_hist, v_hist = kv_reader(lp["qsa_lid"], positions, counts)
        k_hist, v_hist = k_hist.float(), v_hist.float()
        padding = torch.arange(k_hist.shape[1], device=q.device) >= counts[:, None, None, None]
        sink = lp["qsa_sink"].float()
        group = QSA_Q_HEADS // QSA_KV_HEADS

        def attend(query, keys, values, mask=None):
            scores = torch.einsum("chgd,ckhd->chgk", query, keys) * 0.0625
            if mask is not None:
                scores.masked_fill_(mask, -torch.inf)
            lse = scores.logsumexp(-1)
            probs = scores.softmax(-1).masked_fill_(lse.isneginf()[..., None], 0)
            return torch.einsum("chgk,ckhd->chgd", probs, values).flatten(1, 2), lse.flatten(1, 2)

        outputs, stats = [], []
        for i in range(rows):
            query = q[:, i].view(c, QSA_KV_HEADS, group, QSA_HEAD_DIM).float()
            history, pre = attend(query, k_hist, v_hist, padding)
            local, block = attend(query, k_blk[:, : i + 1], v_blk[:, : i + 1])
            kv = torch.logaddexp(pre, block)
            total = torch.logaddexp(kv, sink)
            mixed = (pre - total).exp()[..., None] * history + (block - total).exp()[..., None] * local
            outputs.append((mixed * gate[:, i].float().sigmoid()).bfloat16())
            stats.append(torch.cat(((sink - kv).sigmoid(), (0.1 * kv).tanh()), dim=-1))
        ao = F.linear(torch.stack(outputs, dim=1).flatten(2), lp["qsa_o_proj"])
        return ao, torch.stack(stats, dim=1).flatten(0, 1)

    # ---- GDN reader (committed state of target layers 34 / 38) ---------------------------------------
    def _gdn_reader(self, lp, hn_conv, q_steer, qkv_bnd, bnd_valid, state):
        gd = lp["gdn"]
        c, rows, _ = hn_conv.shape
        k_dim, v_dim = GDN_K_HEADS * GDN_HEAD_DIM, GDN_V_HEADS * GDN_HEAD_DIM
        mode = gd["mode"]
        q = F.linear(hn_conv if q_steer is None else hn_conv + q_steer, gd["w_q"])
        decay = beta = None
        if mode == "readonly":
            z = F.linear(hn_conv, gd["w_z"])
        else:
            kv, z, a, b = F.linear(hn_conv, gd["w_kvzab"]).split((k_dim + v_dim, v_dim, GDN_V_HEADS, GDN_V_HEADS), dim=-1)
            q = torch.cat((q, kv), dim=-1)
            decay = -gd["A_log"].exp() * F.softplus(a.float() + gd["dt_bias"])
            beta = b.float().sigmoid()
        projected = gdn_conv(q, qkv_bnd, bnd_valid, gd["conv_w"])
        q = normalize_head(projected[..., :k_dim].unflatten(-1, (GDN_K_HEADS, GDN_HEAD_DIM)))
        q = q.repeat_interleave(GDN_V_HEADS // GDN_K_HEADS, dim=2)  # [c, rows, 32, 128]
        z = z.unflatten(-1, (GDN_V_HEADS, GDN_HEAD_DIM))
        scale = GDN_HEAD_DIM**-0.5
        r_q = torch.einsum("cshk,chvk->cshv", q, state)
        if mode == "readonly":
            o_s = r_q * scale
        else:
            k = normalize_head(projected[..., k_dim : 2 * k_dim].unflatten(-1, (GDN_K_HEADS, GDN_HEAD_DIM)))
            k = k.repeat_interleave(GDN_V_HEADS // GDN_K_HEADS, dim=2)
            v = projected[..., 2 * k_dim :].unflatten(-1, (GDN_V_HEADS, GDN_HEAD_DIM))
            r_k = torch.einsum("cshk,chvk->cshv", k, state)
            cg = decay.cumsum(dim=1)  # [c, rows, 32]
            exp_cg = cg.exp()
            diff = cg.permute(0, 2, 1)  # [c, 32, rows]
            pd = (diff[..., :, None] - diff[..., None, :]).exp().tril(-1)
            eye = torch.eye(rows, device=hn_conv.device, dtype=torch.float32)
            kk = torch.einsum("cihk,cjhk->chij", k, k)
            qk = torch.einsum("cihk,cjhk->chij", q * scale, k)
            beta_h = beta.permute(0, 2, 1)  # [c, 32, rows]
            lower = kk * beta_h[..., :, None] * pd
            lower2 = lower @ lower
            lower4 = lower2 @ lower2
            inverse = (eye - lower) @ (eye + lower2) @ (eye + lower4)
            exp_h = exp_cg.permute(0, 2, 1)[..., None]  # [c, 32, rows, 1]
            rhs = (v.permute(0, 2, 1, 3) - r_k.permute(0, 2, 1, 3) * exp_h) * beta_h[..., None]
            delta = inverse @ rhs
            intra = (qk * (pd + eye)) @ delta
            o_s = (r_q * scale).permute(0, 2, 1, 3) * exp_h + intra
            o_s = o_s.permute(0, 2, 1, 3)
        out = o_s.float().square().mean(-1, keepdim=True)
        out = o_s.float() * torch.rsqrt(out + self.eps) * gd["norm_w"].float() * z.float().sigmoid()
        return F.linear(out.to(torch.bfloat16).flatten(-2), gd["out_proj"])

    # ---- QSP bridge hop -------------------------------------------------------------------------------
    def _qsp_hop(self, hop, h, raw_e_a, u_prev):
        hv = self.qsp_hops[hop]
        c, rows, hidden = h.shape
        senders = rows - 1
        sender = rmsnorm(h[:, :-1], hv["read_norm_w"], self.eps).reshape(c * senders, hidden)
        h_q = sender + swiglu(sender, hv["w_read_gd"], hv["read_up_w"])
        core = F.linear(h_q, self.lm_head_core)
        clusters = F.linear(h_q, hv["router_w"]).float().topk(2).indices
        ids = self.cluster_token_ids[clusters].flatten(1)
        novel = self.cluster_is_novel[clusters].flatten(1)
        dynamic = candidate_logits(h_q[:, None], self.lm_head_w, ids).squeeze(1)
        dynamic.masked_fill_(~novel, -1.0e9)
        logits = torch.cat((core.float(), dynamic), dim=-1) * hv["beta"]
        probs = logits.softmax(-1).bfloat16().float()
        p_core, p_dyn = probs.split((core.size(-1), ids.size(-1)), dim=-1)
        pred = p_core @ self.emb_core.float()
        pred += torch.einsum("nk,nkh->nh", p_dyn, self.embed_w[ids].float())
        e_in = torch.cat((raw_e_a[:, None], pred.view(c, senders, hidden).bfloat16()), dim=1)

        en_all = F.linear(rmsnorm(e_in, hv["emb_norm_w"], self.eps), hv["w_en_all"])
        hn_all = F.linear(rmsnorm(h, hv["state_norm_w"], self.eps), hv["w_hn_all"])
        q, gate_q, context = hn_all.float().chunk(3, dim=-1)
        k, v, adjacent, gate_e, steer = en_all.chunk(5, dim=-1)
        q = q.view(c, rows, HOP_HEADS, HOP_HEAD_DIM)
        k = k.float().view_as(q)
        v = v.float().view_as(q)
        scores = torch.einsum("cihd,cjhd->chij", q, k) * 0.125 + self.qsp_alibi
        causal = torch.ones(rows, rows, dtype=torch.bool, device=h.device).tril()
        probs = scores.masked_fill(~causal, -torch.inf).softmax(-1)
        prefix = torch.einsum("chij,cjhd->cihd", probs, v).flatten(-2)
        gate = torch.sigmoid(gate_q + gate_e.float() + hv["gate_bias"])
        u_next = gate * (prefix + adjacent.float())
        if hop > 0:
            u_next = hv["rec_bias"].sigmoid() * u_prev + u_next
        u_mod = (u_next * (1.0 + context.tanh())).bfloat16()
        steer_in = torch.cat((steer, u_next.bfloat16()), dim=-1)
        wproj = F.linear(u_mod, hv["write_proj"])
        h_wb = (h.float() + rms(h, 1e-30) * hv["write_scale"] * wproj.float()).to(torch.bfloat16)
        q_steer = F.linear(steer_in, hv["steer_out"])
        return h_wb, e_in, u_next, q_steer

    # ---- one draft step ---------------------------------------------------------------------------------
    @torch.no_grad()
    def trunk(
        self,
        *,
        anc_tok: torch.Tensor,
        anc_pos: torch.Tensor,
        valid_prev: torch.Tensor,
        h_prev: torch.Tensor,
        aux_prev: torch.Tensor,
        qsa_positions: Mapping[int, torch.Tensor],
        qsa_counts: Mapping[int, torch.Tensor],
        qsa_kv_reader: KvReader,
        gdn_states: Mapping[int, torch.Tensor],
        gdn_bnd_x: Mapping[int, torch.Tensor],
        gdn_bnd_valid: torch.Tensor,
    ) -> TailContext:
        """Everything before the tail walk: the block states and the shortlist of the seven proposal rows.

        ``anc_tok``/``anc_pos`` [c]: the bonus token and its position (the committed length); ``h_prev``
        [c, 2048] and ``aux_prev`` [c, 5, 2048] (BF16): the target state of the last committed row;
        ``gdn_states[L]`` [c, 32, 128(V), 128(K)] FP32 and ``gdn_bnd_x[L]`` [c, 3, 2048] BF16: the committed
        state and the last three committed layer inputs of target GDN layer ``L``, ``gdn_bnd_valid`` [c, 3]
        flags which of those rows exist."""

        c = anc_tok.shape[0]
        rows = NUM_PROPOSALS
        hidden = self.spec.hidden_size
        eps = self.eps
        n_rows = c * rows
        valid = valid_prev.bool()

        raw_e_a = F.embedding(anc_tok.long(), self.embed_w)
        aux_cat = rmsnorm(aux_prev, self.aux_norm_w5, eps).reshape(c, 5 * hidden)
        aux_cat = torch.where(valid[:, None], aux_cat, torch.zeros_like(aux_cat))
        aux_lat = F.silu(F.linear(aux_cat, self.aux_down_w).float()).to(torch.bfloat16)
        h_fused = (h_prev.float() + F.linear(aux_lat, self.aux_up_w).float()).to(torch.bfloat16)
        mtp_e = rmsnorm(raw_e_a, self.mtp_ew, eps)
        si_e = rmsnorm(raw_e_a, self.si_ew, eps)
        h_mtp = rmsnorm(h_fused, self.mtp_hw, eps)
        h_si = rmsnorm(h_fused, self.si_hw, eps)
        h_mtp = torch.where(valid[:, None], h_mtp, torch.zeros_like(h_mtp))
        h_si = torch.where(valid[:, None], h_si, torch.zeros_like(h_si))
        mtp_delta = F.linear(torch.cat((mtp_e, h_mtp), dim=-1), self.mtp_eh_w)
        si_lat = F.silu(F.linear(torch.cat((si_e, h_si), dim=-1), self.si_down_w).float()).to(torch.bfloat16)
        tail_delta = torch.bmm(si_lat.view(c, 6, 512).transpose(0, 1), self.si_up).transpose(0, 1).contiguous()

        anc_rms = rms(raw_e_a, 1e-6)
        taps6 = torch.cat((aux_prev, h_prev[:, None]), dim=1) * valid[:, None, None]
        base_ctx = F.linear(taps6.reshape(c, 6 * hidden), self.ctx_proj_w)
        res_ctx_5 = torch.matmul(taps6.permute(0, 2, 1), self.probs_5x6_t).permute(2, 0, 1)
        raw_ctx_5 = (base_ctx.unsqueeze(0) + res_ctx_5).contiguous().view(5 * c, hidden)
        ctx5_n = rmsnorm(raw_ctx_5, self.ctx_norm_w, eps).view(5, c, hidden)
        all_ctx_deltas = torch.bmm(ctx5_n, self.w_ctx_inject_5_t)

        anchor = torch.where(valid[:, None], raw_e_a + mtp_delta, raw_e_a)
        slot_emb = self.si_embed.float()
        slots = torch.where(valid[:, None, None], slot_emb + tail_delta.float(), slot_emb)
        tail = (anc_rms[:, None] * slots).bfloat16()
        h = torch.cat((anchor[:, None], tail), dim=1)

        q_steer = u_spine = e_in_last = None
        for li, lp in enumerate(self.layers):
            h = torch.where(valid[:, None, None], h + all_ctx_deltas[li, :, None], h)
            hn = rmsnorm(h, lp["in_norm_w"], eps)
            ak = F.linear(hn, lp["attn_conv_proj"])
            hn_conv = sublayer_conv(hn, ak, lp["attn_conv_base"], 0)
            lid = lp["qsa_lid"]
            ao, qsa_stats = self._qsa_attention(
                lp, hn_conv, q_steer, anc_pos, qsa_positions[lid], qsa_counts[lid], qsa_kv_reader
            )
            gd = lp["gdn"]
            if gd is not None:
                target = gd["target_lid"]
                qkv_bnd = F.linear(gdn_bnd_x[target], gd["w_q"] if gd["mode"] == "readonly" else gd["w_qkv_bnd"])
                state = torch.where(valid[:, None, None, None], gdn_states[target].float(), 0.0)
                go = self._gdn_reader(lp, hn_conv, q_steer, qkv_bnd, gdn_bnd_valid, state)
                s_lat = F.linear(qsa_stats, gd["gate_s_down_w"]) + gd["gate_s_down_b"]
            ao = ao + F.linear(F.silu(F.linear(ao, lp["qsa_oadapt_down"])), lp["qsa_oadapt_up"])
            if gd is not None:
                lat_g = F.silu(F.linear(hn_conv.reshape(n_rows, hidden), gd["gate_h_down_w"]).float() + s_lat).to(torch.bfloat16)
                dyn_g = F.linear(lat_g, gd["gate_up_w"]).view(c, rows, hidden)
                gated = (go * (gd["gate_base_scale"][None] + 0.5 * torch.tanh(dyn_g.float()))).to(torch.bfloat16)
                ao = (ao + gated).to(torch.bfloat16)
            h = h + sublayer_conv(ao, ak, lp["attn_conv_base"], 1)
            hn = rmsnorm(h, lp["post_norm_w"], eps)
            mk = F.linear(hn, lp["mlp_conv_proj"])
            hn_conv = sublayer_conv(hn, mk, lp["mlp_conv_base"], 0)
            mo = swiglu(hn_conv, lp["mlp_w_gu"], lp["mlp_down"])
            h = h + sublayer_conv(mo, mk, lp["mlp_conv_base"], 1)
            if li < NUM_HOPS:
                h, e_in_last, u_spine, q_steer = self._qsp_hop(li, h, raw_e_a, u_spine)

        h_raw = rmsnorm(h, self.final_norm_w, eps)
        p1_logits = F.linear(h_raw.reshape(n_rows, hidden), self.lm_head_w)
        candidates = self.topk(p1_logits, PASS1_TOPK).view(c, rows, PASS1_TOPK)

        return TailContext(h_raw, candidates, e_in_last, rmsnorm(u_spine.bfloat16(), self.spine_norm_w, eps))

    # ---- causal tail walk -------------------------------------------------------------------------------
    def tail_buffers(self, c: int, nodes: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Empty key / value buffers [c, 16, nodes, 128] FP32 of a tail walk."""

        shape = (c, TAIL_HEADS, nodes, TAIL_HEAD_DIM)
        return torch.empty(shape, device=self.device), torch.empty(shape, device=self.device)

    def tail_step(self, context: TailContext, s: int, token, node: int, path, k_tail, v_tail) -> torch.Tensor:
        """Scores [c, 1024] FP32 of the shortlist of block row ``s`` after ``token`` [c]. ``node`` is the key/value
        slot the step writes, ``path`` [c, s + 1] the slots of its ancestors, root first and itself last."""

        eps = self.eps
        c = token.shape[0]
        e, w = self.embed_w[token], self.lm_head_w[token]
        diff = rmsnorm(e - context.e_in[:, s], self.innov_norm_w, eps)
        in_lat = F.silu(F.linear(torch.cat((diff, context.spine[:, s]), dim=-1), self.innov_down_w).float()).bfloat16()
        h_base = context.h_raw[:, s] + F.linear(in_lat, self.innov_up_w)
        joint = torch.cat(
            (rmsnorm(h_base, self.tail_hn_w, eps), rmsnorm(e, self.tail_en_w, eps), rmsnorm(w, self.tail_ln_w, eps)),
            dim=-1,
        )
        m = h_base + swiglu(joint, self.tail_w_gu, self.tail_down_w)
        mn = rmsnorm(m, self.tail_pfx_norm_w, eps)
        q_t, k_t, v_t = F.linear(mn, self.tail_w_qkv).view(c, 3, TAIL_HEADS, TAIL_HEAD_DIM).float().unbind(1)
        k_tail[:, :, node] = k_t
        v_tail[:, :, node] = v_t
        index = path[:, None, :, None].expand(-1, TAIL_HEADS, -1, TAIL_HEAD_DIM)
        scores = torch.einsum("chd,chjd->chj", q_t, k_tail.gather(2, index)) * TAIL_HEAD_DIM**-0.5
        probs = (scores + self.tail_alibi[:, s, : s + 1]).softmax(-1)
        ao_t = torch.einsum("chj,chjd->chd", probs, v_tail.gather(2, index)).flatten(1).bfloat16()
        x = m + F.linear(ao_t, self.tail_pfx_o_w)
        return candidate_logits(x[:, None], self.lm_head_w, context.candidates[:, s].long()).squeeze(1)

    @torch.no_grad()
    def tail_chain(self, context: TailContext, anchor: torch.Tensor) -> torch.Tensor:
        """The greedy chain: seven proposals ``[c, 7]`` after ``anchor`` [c]."""

        c = anchor.shape[0]
        cur_tok = anchor.long()
        out_toks = torch.empty((c, NUM_PROPOSALS), device=anchor.device, dtype=torch.int64)
        k_tail, v_tail = self.tail_buffers(c, NUM_PROPOSALS)
        for s in range(NUM_PROPOSALS):
            path = torch.arange(s + 1, device=anchor.device).expand(c, -1)
            scores = self.tail_step(context, s, cur_tok, s, path, k_tail, v_tail)
            cur_tok = context.candidates[:, s].long().gather(1, scores.argmax(-1, keepdim=True)).squeeze(1)
            out_toks[:, s] = cur_tok
        return out_toks

    @torch.no_grad()
    def tail_tree(self, context: TailContext, anchor: torch.Tensor, budget: int = NUM_PROPOSALS, temperature: float = 1.0) -> TailTree:
        """Best-first tree of ``budget`` nodes under the tail's own conditional distribution (one request).

        Path probability only decreases along a path, so taking the most probable frontier child ``budget``
        times yields the subtree with the largest expected number of accepted tokens under that distribution
        (the softmax of the tail scores at ``temperature``). Every node but the last one is evaluated once:
        ``budget`` tail steps, as many as a chain of that length."""

        if anchor.shape[0] != 1:
            raise ValueError("the tail tree drafts one request at a time")
        device = anchor.device
        k_tail, v_tail = self.tail_buffers(1, budget)
        tokens, parents, depths = [int(anchor[0])], [-1], [0]
        path_logp, paths = [0.0], [[0]]
        ranked: list[tuple[list[float], list[int]]] = []  # per evaluated node: descending log probabilities, tokens
        taken: list[int] = []  # children already in the tree
        for node in range(budget):
            s = depths[node]
            logs, ids = [], []
            if s < NUM_PROPOSALS:
                path = torch.tensor([paths[node]], device=device)
                token = torch.tensor([tokens[node]], device=device)
                scores = self.tail_step(context, s, token, node, path, k_tail, v_tail)
                top = (scores[0] / temperature).log_softmax(-1).topk(budget)
                logs, ids = top.values.tolist(), context.candidates[0, s].long()[top.indices].tolist()
            ranked.append((logs, ids))
            taken.append(0)
            open_nodes = [n for n in range(node + 1) if taken[n] < len(ranked[n][0])]
            parent = max(open_nodes, key=lambda n: (path_logp[n] + ranked[n][0][taken[n]], -n))
            rank = taken[parent]
            taken[parent] += 1
            paths.append([*paths[parent], len(tokens)])
            tokens.append(ranked[parent][1][rank])
            parents.append(parent)
            depths.append(depths[parent] + 1)
            path_logp.append(path_logp[parent] + ranked[parent][0][rank])
        return TailTree(tokens, parents, depths, path_logp)

    def forward(self, *, anc_tok: torch.Tensor, **inputs) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the seven chain proposals ``[c, 7]`` and the shortlist ``[c, 7, 1024]`` (inputs of :meth:`trunk`)."""

        context = self.trunk(anc_tok=anc_tok, **inputs)
        return self.tail_chain(context, anc_tok), context.candidates
