# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License

import json
import math
import types

import numpy as np
import onnx_ir as ir
import onnxruntime as ort
import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from models.builders.block_drafter import (
    BLOCK_DRAFTER_PATH_OPTIONS,
    BlockDrafterBuilder,
    resolve_block_drafter_builder_class,
)
from models.builders.dflash2 import DFlash2Builder
from models.builders.dspark import DSparkBuilder
from models.builders.dspine import DSpineBuilder
from models.builders.qwen3_5.model import Qwen35MoEModel


def _make_tiny_dspine_checkpoint(
    tmp_path,
    *,
    hidden_size=64,
    num_layers=2,
    num_heads=4,
    num_kv_heads=2,
    head_dim=16,
    intermediate_size=128,
    vocab_size=96,
    code_size=32,
    rank=16,
    block_size=6,
    head_topk=4,
    sliding_window=32,
):
    torch.manual_seed(1234)
    target_layer_ids = [0, 2]
    aux_hidden_size = hidden_size * len(target_layer_ids)

    draft_dir = tmp_path / "dspine_draft"
    target_dir = tmp_path / "target"
    draft_dir.mkdir()
    target_dir.mkdir()

    cfg = {
        "architectures": ["DSpineDraftModel"],
        "attention_bias": False,
        "block_size": block_size,
        "code_bridge_second_pass": {
            "first_exact": num_layers - 1,
            "head_topk": head_topk,
            "mode": "serial_table",
        },
        "dflash_config": {
            "draft_block_causal": True,
            "mask_token_id": vocab_size - 1,
            "selected_prefix_code_bridge": {
                "code_size": code_size,
                "eps": 1e-6,
                "kappa": 10.0,
                "rank": rank,
            },
            "selected_prefix_decode_mode": "serial",
            "selected_prefix_feature_gt_training": True,
            "selected_prefix_feature_layers": list(range(1, num_layers + 1)),
            "selected_prefix_feature_write_mode": "independent",
            "selected_prefix_feature_writes": True,
            "selected_prefix_last_write_refine": {
                "head_topk": head_topk,
                "kind": "exact_sender",
                "version": 1,
                "weight": 1.0,
            },
            "selected_prefix_terminal": False,
            "target_layer_ids": target_layer_ids,
        },
        "draft_vocab_size": vocab_size,
        "head_dim": head_dim,
        "hidden_act": "silu",
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "is_causal": True,
        "layer_types": ["sliding_attention"] * num_layers,
        "max_position_embeddings": 256,
        "max_window_layers": num_layers,
        "model_type": "qwen3",
        "num_attention_heads": num_heads,
        "num_hidden_layers": num_layers,
        "num_key_value_heads": num_kv_heads,
        "num_target_layers": 4,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "rope_scaling": None,
        "rope_theta": 10000.0,
        "sliding_window": sliding_window,
        "tie_word_embeddings": False,
        "use_sliding_window": True,
        "vocab_size": vocab_size,
    }
    (draft_dir / "config.json").write_text(json.dumps(cfg))

    def bf16_rand(*shape, scale=0.08):
        return (torch.randn(*shape, dtype=torch.float32) * scale).to(torch.bfloat16)

    draft_tensors = {
        "draft_block_causal_version": torch.tensor(1, dtype=torch.int64),
        "last_write_refine_version": torch.tensor(1, dtype=torch.int64),
        "fc.weight": bf16_rand(hidden_size, aux_hidden_size),
        "hidden_norm.weight": (1.0 + 0.1 * torch.randn(hidden_size)).to(torch.bfloat16),
        "norm.weight": (1.0 + 0.1 * torch.randn(hidden_size)).to(torch.bfloat16),
        "selected_prefix_bridge.codebook": bf16_rand(vocab_size, code_size, scale=0.2),
        "selected_prefix_bridge.read_weight": bf16_rand(code_size, hidden_size),
        "selected_prefix_bridge.early_read_weights": bf16_rand(num_layers - 1, code_size, hidden_size),
        "selected_prefix_bridge.feature_write_weights": bf16_rand(num_layers, hidden_size, rank),
        "selected_prefix_bridge.gate.weight": bf16_rand(rank, code_size),
        "selected_prefix_bridge.gate.bias": bf16_rand(rank),
        "selected_prefix_bridge.predecessor_gate.weight": bf16_rand(rank, code_size),
        "selected_prefix_bridge.prev.weight": bf16_rand(rank, code_size),
        "selected_prefix_bridge.out.weight": torch.zeros(code_size, rank, dtype=torch.bfloat16),
        "selected_prefix_bridge.independent_write_version": torch.tensor(1, dtype=torch.int64),
        "selected_prefix_bridge.terminal_disabled_version": torch.tensor(1, dtype=torch.int64),
    }
    for i in range(num_layers):
        draft_tensors[f"layers.{i}.input_layernorm.weight"] = (1.0 + 0.1 * torch.randn(hidden_size)).to(torch.bfloat16)
        draft_tensors[f"layers.{i}.post_attention_layernorm.weight"] = (1.0 + 0.1 * torch.randn(hidden_size)).to(
            torch.bfloat16
        )
        draft_tensors[f"layers.{i}.self_attn.q_proj.weight"] = bf16_rand(num_heads * head_dim, hidden_size)
        draft_tensors[f"layers.{i}.self_attn.k_proj.weight"] = bf16_rand(num_kv_heads * head_dim, hidden_size)
        draft_tensors[f"layers.{i}.self_attn.v_proj.weight"] = bf16_rand(num_kv_heads * head_dim, hidden_size)
        draft_tensors[f"layers.{i}.self_attn.o_proj.weight"] = bf16_rand(hidden_size, num_heads * head_dim)
        draft_tensors[f"layers.{i}.self_attn.q_norm.weight"] = (1.0 + 0.1 * torch.randn(head_dim)).to(torch.bfloat16)
        draft_tensors[f"layers.{i}.self_attn.k_norm.weight"] = (1.0 + 0.1 * torch.randn(head_dim)).to(torch.bfloat16)
        draft_tensors[f"layers.{i}.mlp.gate_proj.weight"] = bf16_rand(intermediate_size, hidden_size)
        draft_tensors[f"layers.{i}.mlp.up_proj.weight"] = bf16_rand(intermediate_size, hidden_size)
        draft_tensors[f"layers.{i}.mlp.down_proj.weight"] = bf16_rand(hidden_size, intermediate_size)

    save_file(draft_tensors, str(draft_dir / "model.safetensors"))

    target_tensors = {
        "model.language_model.embed_tokens.weight": bf16_rand(vocab_size, hidden_size, scale=0.2),
        "lm_head.weight": bf16_rand(vocab_size, hidden_size, scale=0.2),
    }
    save_file(target_tensors, str(target_dir / "model.safetensors"))
    return str(draft_dir), str(target_dir), cfg, draft_tensors, target_tensors


def _rms_norm_bf16(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    y = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).to(torch.bfloat16)
    return (y.float() * w.float()).to(torch.bfloat16)


def _apply_neox_rope(x: torch.Tensor, pos: torch.Tensor, theta: float) -> torch.Tensor:
    # x: [B, H, L, D], pos: [L]
    d = x.shape[-1]
    inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float64, device=x.device) / d))
    freqs = pos.to(torch.float64)[:, None] * inv_freq[None, :]
    cos = torch.cos(freqs).to(torch.bfloat16).float()[None, None, :, :]
    sin = torch.sin(freqs).to(torch.bfloat16).float()[None, None, :, :]
    xf = x.float()
    x1, x2 = xf[..., : d // 2], xf[..., d // 2 :]
    out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return out.to(torch.bfloat16)


def _pytorch_dspine_reference(cfg, dw, tw, aux_hidden, block_ids):
    """Exact PyTorch reference forward + refinement tail matching Tencent/DSpine."""
    bs, t_blk = block_ids.shape
    ctx_len = aux_hidden.shape[1]
    h = cfg["hidden_size"]
    n_heads = cfg["num_attention_heads"]
    n_kv = cfg["num_key_value_heads"]
    head_dim = cfg["head_dim"]
    eps = cfg["rms_norm_eps"]
    theta = cfg["rope_theta"]
    bridge_cfg = cfg["dflash_config"]["selected_prefix_code_bridge"]
    c_size = bridge_cfg["code_size"]
    rank = bridge_cfg["rank"]
    b_eps = bridge_cfg["eps"]
    top_k = cfg["code_bridge_second_pass"]["head_topk"]

    emb_w = tw["model.language_model.embed_tokens.weight"]
    lm_w = tw["lm_head.weight"]

    ctx = _rms_norm_bf16(F.linear(aux_hidden.to(torch.bfloat16), dw["fc.weight"]), dw["hidden_norm.weight"], eps)
    x = F.embedding(block_ids, emb_w)
    residual = x
    x_in = _rms_norm_bf16(x, dw["layers.0.input_layernorm.weight"], eps)

    packed_w = torch.cat(
        [
            dw["selected_prefix_bridge.gate.weight"],
            dw["selected_prefix_bridge.predecessor_gate.weight"],
            dw["selected_prefix_bridge.prev.weight"],
        ],
        dim=0,
    )

    ctx_pos = torch.arange(ctx_len, device=x.device)
    blk_pos = torch.arange(ctx_len, ctx_len + t_blk, device=x.device)
    total_k = ctx_len + t_blk
    q_idx = torch.arange(ctx_len, total_k, device=x.device)[:, None]
    k_idx = torch.arange(total_k, device=x.device)[None, :]
    win = cfg["sliding_window"]
    attn_mask = (k_idx <= q_idx) & (k_idx > q_idx - win)

    stash = {}
    num_layers = cfg["num_hidden_layers"]
    for i in range(num_layers):
        q = F.linear(x_in, dw[f"layers.{i}.self_attn.q_proj.weight"]).view(bs, t_blk, n_heads, head_dim)
        k_b = F.linear(x_in, dw[f"layers.{i}.self_attn.k_proj.weight"]).view(bs, t_blk, n_kv, head_dim)
        v_b = F.linear(x_in, dw[f"layers.{i}.self_attn.v_proj.weight"]).view(bs, t_blk, n_kv, head_dim)
        k_c = F.linear(ctx, dw[f"layers.{i}.self_attn.k_proj.weight"]).view(bs, ctx_len, n_kv, head_dim)
        v_c = F.linear(ctx, dw[f"layers.{i}.self_attn.v_proj.weight"]).view(bs, ctx_len, n_kv, head_dim)

        q = _apply_neox_rope(
            _rms_norm_bf16(q, dw[f"layers.{i}.self_attn.q_norm.weight"], eps).transpose(1, 2), blk_pos, theta
        )
        k_b = _apply_neox_rope(
            _rms_norm_bf16(k_b, dw[f"layers.{i}.self_attn.k_norm.weight"], eps).transpose(1, 2), blk_pos, theta
        )
        k_c = _apply_neox_rope(
            _rms_norm_bf16(k_c, dw[f"layers.{i}.self_attn.k_norm.weight"], eps).transpose(1, 2), ctx_pos, theta
        )
        k_all = torch.cat([k_c, k_b], dim=2).repeat_interleave(n_heads // n_kv, dim=1)
        v_all = torch.cat([v_c.transpose(1, 2), v_b.transpose(1, 2)], dim=2).repeat_interleave(n_heads // n_kv, dim=1)

        scores = torch.matmul(q.float(), k_all.float().transpose(-1, -2)) * (head_dim**-0.5)
        scores = scores.masked_fill(~attn_mask[None, None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        attn_out = torch.matmul(probs, v_all.float()).to(torch.bfloat16).transpose(1, 2).reshape(bs, t_blk, h)
        attn_out = F.linear(attn_out, dw[f"layers.{i}.self_attn.o_proj.weight"])

        h_post = (residual.float() + attn_out.float()).to(torch.bfloat16)
        y = _rms_norm_bf16(h_post, dw[f"layers.{i}.post_attention_layernorm.weight"], eps)
        gate_m = F.silu(F.linear(y, dw[f"layers.{i}.mlp.gate_proj.weight"]).float()).to(torch.bfloat16)
        up_m = F.linear(y, dw[f"layers.{i}.mlp.up_proj.weight"])
        mlp_out = F.linear((gate_m * up_m), dw[f"layers.{i}.mlp.down_proj.weight"])

        # Code bridge
        raw = (mlp_out.float() + h_post.float()).to(torch.bfloat16)
        f = raw.float()
        rms = f.square().mean(-1).clamp_min(torch.finfo(torch.float32).tiny).sqrt()
        norm_in = (f / (rms[..., None] + b_eps)).to(torch.bfloat16)
        read_w = (
            dw["selected_prefix_bridge.read_weight"]
            if i == num_layers - 1
            else dw["selected_prefix_bridge.early_read_weights"][i]
        )
        proj = F.linear(norm_in, read_w).float()
        codes = (math.sqrt(c_size) * proj / (proj.norm(dim=-1, keepdim=True) + b_eps)).to(torch.bfloat16)
        anchors = block_ids[:, 0]
        anchor_codes = (math.sqrt(c_size) * F.embedding(anchors, dw["selected_prefix_bridge.codebook"]).float()).to(
            torch.bfloat16
        )
        codes = torch.cat([anchor_codes[:, None, :], codes[:, 1:, :]], dim=1)
        packed = F.linear(codes, packed_w)
        if i == num_layers - 1:
            stash = {"raw": raw, "rms": rms, "packed": packed}
        q_p, s_p, v_p = packed.float().split(rank, dim=-1)
        gate_b = torch.sigmoid(q_p[:, 1:, :] + s_p[:, :-1, :] + dw["selected_prefix_bridge.gate.bias"].float())
        msg = torch.cat([torch.zeros_like(q_p[:, :1, :]), gate_b * v_p[:, :-1, :]], dim=1).to(torch.bfloat16)
        delta = F.linear(msg, dw["selected_prefix_bridge.feature_write_weights"][i]).float()
        not_anchor = (torch.arange(t_blk, device=x.device) != 0).float()[None, :, None]
        residual = (f + rms[..., None] * delta * not_anchor).to(torch.bfloat16)
        next_norm = dw["norm.weight"] if i == num_layers - 1 else dw[f"layers.{i + 1}.input_layernorm.weight"]
        x_in = _rms_norm_bf16(residual, next_norm, eps)

    # Pass 1 + Pass 2 refinement tail
    rows = x_in[:, 1:, :]
    logits = F.linear(rows, lm_w).float()
    topk_idx = torch.topk(logits, top_k, dim=-1).indices
    cand = torch.sort(topk_idx, dim=-1).values  # [B, T-1, K]

    sid = torch.cat([block_ids[:, :1, None].expand(bs, 1, top_k), cand[:, :-1, :]], dim=1)  # [B, T-1, K]
    e = math.sqrt(c_size) * dw["selected_prefix_bridge.codebook"][sid].float()
    q_tail = stash["packed"][:, 1:, :rank].float()
    pred_gate_w = dw["selected_prefix_bridge.predecessor_gate.weight"].float()
    prev_w = dw["selected_prefix_bridge.prev.weight"].float()
    gate_bias = dw["selected_prefix_bridge.gate.bias"].float()
    write_last = dw["selected_prefix_bridge.feature_write_weights"][-1].float()
    norm_w = dw["norm.weight"].float()

    gate_r = torch.sigmoid(q_tail[:, :, None, :] + torch.matmul(e, pred_gate_w.T) + gate_bias)
    val_r = torch.matmul(e, prev_w.T)
    refined = stash["raw"][:, 1:, None, :].float() + stash["rms"][:, 1:, None, None].float() * torch.matmul(
        gate_r * val_r, write_last.T
    )
    normed_r = (refined / torch.sqrt(refined.square().mean(-1, keepdim=True) + eps)) * norm_w
    head_rows = lm_w[cand].float()  # [B, T-1, K, H]
    table = torch.einsum("bskh,bsmh->bskm", normed_r, head_rows)
    return cand, table


@pytest.mark.skipif(
    "CUDAExecutionProvider" not in ort.get_available_providers() or not torch.cuda.is_available(),
    reason="CUDA device and CUDAExecutionProvider required",
)
@pytest.mark.parametrize(
    ("quant", "lm_head_quant", "codebook_quant"),
    [
        (None, None, None),
        (
            {"bits": 4, "block_size": 32, "prepack": 1},
            {"bits": 4, "block_size": 32, "prepack": 1, "adopt_target": False},
            None,
        ),
        (
            {"bits": 8, "block_size": 32, "prepack": 1},
            None,
            {"bits": 8, "block_size": 32},
        ),
    ],
)
def test_dspine_cuda_export_and_parity(tmp_path, quant, lm_head_quant, codebook_quant):
    draft_dir, target_dir, cfg, dw, tw = _make_tiny_dspine_checkpoint(
        tmp_path,
        hidden_size=128,
        num_heads=4,
        num_kv_heads=2,
        head_dim=32,
        intermediate_size=256,
        vocab_size=128,
        code_size=64,
        rank=32,
        block_size=6,
        head_topk=4,
    )
    out_dir = tmp_path / "exported"
    out_dir.mkdir()

    builder = DSpineBuilder(
        draft_dir,
        target_dir,
        io_dtype=ir.DataType.BFLOAT16 if lm_head_quant is None else ir.DataType.FLOAT16,
        compute_dtype=ir.DataType.BFLOAT16,
        paged_block_size=128,
        max_position_embeddings=256,
        quant=quant,
        codebook_quant=codebook_quant,
        lm_head_quant=lm_head_quant,
        ep="cuda",
    )
    builder.make_model()
    builder.save_model(str(out_dir))

    sess = ort.InferenceSession(str(out_dir / "dspine.onnx"), providers=["CUDAExecutionProvider"])

    bs = 2
    ctx_len = 5
    t_blk = cfg["block_size"]
    aux_dim = cfg["hidden_size"] * len(cfg["dflash_config"]["target_layer_ids"])
    torch.manual_seed(99)
    aux_t = (torch.randn(bs, ctx_len, aux_dim) * 0.5).to(torch.bfloat16)
    mask_id = cfg["dflash_config"]["mask_token_id"]
    block_ids = torch.tensor([[3] + [mask_id] * (t_blk - 1), [11] + [mask_id] * (t_blk - 1)], dtype=torch.int64)

    ref_cand, ref_table = _pytorch_dspine_reference(cfg, dw, tw, aux_t, block_ids)

    # Build packed Dflash2Drafter-style feeds: [ctx_0, blk_0, ctx_1, blk_1] over concat(block, context)
    num_block = bs * t_blk
    qkv_row_map = []
    block_row_index = []
    cu_seqlens = [0]
    for b in range(bs):
        for r in range(ctx_len):
            qkv_row_map.append(num_block + b * ctx_len + r)
        for r in range(t_blk):
            block_row_index.append(len(qkv_row_map))
            qkv_row_map.append(b * t_blk + r)
        cu_seqlens.append(len(qkv_row_map))

    ext_np_dtype = np.float16 if lm_head_quant is not None else None
    io_binding = sess.io_binding()
    if ext_np_dtype is not None:
        aux_ort = ort.OrtValue.ortvalue_from_numpy(
            aux_t.reshape(bs * ctx_len, aux_dim).float().numpy().astype(np.float16), "cuda", 0
        )
    else:
        aux_t_gpu = aux_t.reshape(bs * ctx_len, aux_dim).cuda().contiguous()
        io_binding.bind_input(
            "aux_hidden_states",
            "cuda",
            0,
            int(ir.DataType.BFLOAT16),
            list(aux_t_gpu.shape),
            aux_t_gpu.data_ptr(),
        )
        aux_ort = None

    if aux_ort is not None:
        io_binding.bind_ortvalue_input("aux_hidden_states", aux_ort)

    cpu_ort_vals = []
    for name, arr in (
        ("input_ids", block_ids.reshape(-1).numpy()),
        ("qkv_row_map", np.asarray(qkv_row_map, dtype=np.int32)),
        ("block_row_index", np.asarray(block_row_index, dtype=np.int32)),
        ("cumulative_sequence_lengths", np.asarray(cu_seqlens, dtype=np.int32)),
        ("past_sequence_lengths", np.zeros((bs,), dtype=np.int32)),
        ("block_table", np.asarray([[0], [1]], dtype=np.int32)),
    ):
        ov = ort.OrtValue.ortvalue_from_numpy(arr, "cuda", 0)
        cpu_ort_vals.append(ov)
        io_binding.bind_ortvalue_input(name, ov)

    meta_ov = ort.OrtValue.ortvalue_from_numpy(
        np.asarray([ctx_len + t_blk, ctx_len + t_blk, ctx_len + t_blk], dtype=np.int32), "cpu", 0
    )
    io_binding.bind_ortvalue_input("attention_metadata", meta_ov)

    kv_tensors = []
    for layer_id in range(cfg["num_hidden_layers"]):
        for suffix in ("key", "value"):
            kv = torch.zeros((2, 128, cfg["num_key_value_heads"], cfg["head_dim"]), dtype=torch.bfloat16, device="cuda")
            kv_tensors.append(kv)
            io_binding.bind_input(
                f"past_key_values.{layer_id}.{suffix}",
                "cuda",
                0,
                int(ir.DataType.BFLOAT16),
                list(kv.shape),
                kv.data_ptr(),
            )
            io_binding.bind_output(
                f"present.{layer_id}.{suffix}",
                "cuda",
                0,
                int(ir.DataType.BFLOAT16),
                list(kv.shape),
                kv.data_ptr(),
            )

    io_binding.bind_output("draft_candidate_ids", "cpu")
    io_binding.bind_output("draft_scores", "cpu")
    sess.run_with_iobinding(io_binding)
    ort_outputs = io_binding.get_outputs()
    ort_cand = ort_outputs[-2].numpy()
    ort_scores = ort_outputs[-1].numpy()
    assert ort_cand.shape == (bs, t_blk - 1, cfg["code_bridge_second_pass"]["head_topk"])
    assert ort_scores.shape == (
        bs,
        t_blk - 1,
        cfg["code_bridge_second_pass"]["head_topk"],
        cfg["code_bridge_second_pass"]["head_topk"],
    )
    assert np.all(np.isfinite(ort_scores))

    if quant is None and lm_head_quant is None and codebook_quant is None:
        # Run reference on CUDA so BF16 Tensor Core rounding matches ORT CUDA EP; check top-1 match and
        # exact refinement table agreement when evaluated on the same candidate IDs.
        dw_cuda = {k: v.cuda() for k, v in dw.items()}
        tw_cuda = {k: v.cuda() for k, v in tw.items()}
        ref_cand, ref_table = _pytorch_dspine_reference(cfg, dw_cuda, tw_cuda, aux_t.cuda(), block_ids.cuda())
        ref_cand_np = ref_cand.cpu().numpy()
        ref_table_np = ref_table.cpu().numpy()
        # Rows where all top-K candidate IDs agree must match the refinement table closely (fused BF16 bridge + TC tail).
        exact_rows = np.all(ort_cand == ref_cand_np, axis=-1)
        assert np.mean(exact_rows) >= 0.7, f"Expected >=70% exact candidate rows, got {exact_rows}"
        for b_idx in range(bs):
            for s_idx in range(t_blk - 1):
                if exact_rows[b_idx, s_idx] and (s_idx == 0 or exact_rows[b_idx, s_idx - 1]):
                    np.testing.assert_allclose(
                        ort_scores[b_idx, s_idx], ref_table_np[b_idx, s_idx], rtol=3e-2, atol=3e-2
                    )


def test_block_drafter_builder_polymorphic_hierarchy():
    assert BLOCK_DRAFTER_PATH_OPTIONS == ("dflash2_path", "dspark_path", "dspine_path")
    for option, expected_cls, section_name, display_name in (
        ("dflash2_path", DFlash2Builder, "dflash2", "DFlash 2"),
        ("dspark_path", DSparkBuilder, "dspark", "DSpark"),
        ("dspine_path", DSpineBuilder, "dspine", "DSpine"),
    ):
        resolved = resolve_block_drafter_builder_class(option)
        assert resolved is expected_cls
        assert issubclass(resolved, BlockDrafterBuilder)
        assert resolved.config_section_name == section_name
        assert resolved.display_name == display_name
        assert resolved.path_option_name == option
        assert resolved.default_filename == f"{section_name}.onnx"

    assert DFlash2Builder.disables_prefix_caching_by_default({"sliding_window": 0}) is True
    assert DFlash2Builder.disables_prefix_caching_by_default({"sliding_window": 2048}) is False
    assert DSparkBuilder.disables_prefix_caching_by_default({"sliding_window": 2048}) is True
    assert DSpineBuilder.disables_prefix_caching_by_default({"sliding_window": 8192}) is False
    assert DSpineBuilder.disables_prefix_caching_by_default({"sliding_window": 0}) is False
    assert DSpineBuilder.disables_prefix_caching_by_default({"sliding_window": -1}) is True


def test_composite_model_drives_dspine_via_single_drafter_member(tmp_path):
    draft_dir, target_dir, cfg, _, _ = _make_tiny_dspine_checkpoint(
        tmp_path,
        hidden_size=128,
        num_heads=4,
        num_kv_heads=2,
        head_dim=32,
        intermediate_size=256,
        vocab_size=128,
        code_size=64,
        rank=32,
        block_size=6,
        head_topk=4,
    )
    aux_layers = [layer_id + 1 for layer_id in cfg["dflash_config"]["target_layer_ids"]]

    model = object.__new__(Qwen35MoEModel)
    model.drafter = None
    model.drafter_kind = None
    model.drafter_path = None
    model.drafter_attrs = None
    model.drafter_shared_initializers = []
    assert not hasattr(model, "dspine")

    target_onnx_model = ir.Model(ir.Graph([], [], nodes=[]), ir_version=10)
    model.decoder = types.SimpleNamespace(
        use_paged_attention=True,
        aux_hidden_state_layers=aux_layers,
        num_kv_heads=2,
        head_size=32,
        num_layers=32,
        filename="model.onnx",
        exclude_embeds=False,
        exclude_lm_head=False,
        is_lm_head_quantized=lambda: False,
        onnx_dtype=ir.DataType.BFLOAT16,
        quantization_algo="default",
        tied_quantized_embeddings=False,
        quant_attrs={
            "op_types_to_quantize": ("MatMul",),
            "nodes_to_exclude": [],
            "is_symmetric": True,
            "matmul_block_size": 32,
            "use_qdq": False,
        },
        matmul_attrs={"weights_prepacked": 0},
        attention_attrs={"paged_block_size": 128},
        context_length=4096,
        original_context_length=4096,
        ep="cuda",
        model=None,
    )

    model.make_drafter_init(
        io_dtype=ir.DataType.BFLOAT16,
        extra_options={
            "dspine_path": draft_dir,
            "dspine_precision": "bf16",
            "dspine_codebook_precision": "int8",
        },
    )
    assert model.drafter_kind == "dspine"
    assert model.drafter_path == draft_dir

    model.make_drafter_model(target_dir)
    assert isinstance(model.drafter, DSpineBuilder)
    assert model.dflash2 is None
    assert model.dspark is None
    assert not hasattr(model, "dspine")

    out_dir = tmp_path / "composite_out"
    out_dir.mkdir()
    ir.save(target_onnx_model, str(out_dir / "model.onnx"))
    (out_dir / "genai_config.json").write_text(
        json.dumps({"model": {"decoder": {}}, "engine": {"dynamic_batching": {}}, "search": {"do_sample": True}})
    )
    model.save_drafter_model(str(out_dir))
    model.add_drafter_to_genai_config(str(out_dir))
    model.make_block_drafter_search_defaults(str(out_dir))

    saved_cfg = json.loads((out_dir / "genai_config.json").read_text())
    assert (out_dir / "dspine.onnx").is_file()
    assert saved_cfg["model"]["dspine"]["filename"] == "dspine.onnx"
    assert saved_cfg["model"]["dspine"]["aux_hidden_state_layers"] == aux_layers
    assert saved_cfg["search"]["do_sample"] is False
    assert "prefix_caching" not in saved_cfg["engine"]["dynamic_batching"]
