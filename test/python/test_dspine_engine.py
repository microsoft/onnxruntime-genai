# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import onnxruntime_genai as og
import pytest
import torch
from onnxruntime_genai.models.builder import create_model, parse_extra_options
from safetensors.torch import save_file


def _write_tiny_qwen35_and_dspine(tmp_path: Path):
    torch.manual_seed(7)
    vocab_size = 64
    hidden_size = 64
    intermediate_size = 128
    num_layers = 4
    draft_layers = 2
    code_size = 32
    rank = 16
    block_size = 6

    target_dir = tmp_path / "tiny_qwen35"
    draft_dir = tmp_path / "tiny_dspine"
    target_dir.mkdir()
    draft_dir.mkdir()

    target_cfg = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "image_token_id": 60,
        "vision_start_token_id": 61,
        "language_model_only": False,
        "model_type": "qwen3_5",
        "text_config": {
            "attention_bias": False,
            "attention_dropout": 0.0,
            "attn_output_gate": True,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0,
            "full_attention_interval": 2,
            "head_dim": 32,
            "hidden_act": "silu",
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "layer_types": ["linear_attention", "full_attention", "linear_attention", "full_attention"],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 32,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_value_head_dim": 32,
            "max_position_embeddings": 512,
            "model_type": "qwen3_5_text",
            "num_attention_heads": 2,
            "num_hidden_layers": num_layers,
            "num_key_value_heads": 1,
            "partial_rotary_factor": 0.5,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [4, 2, 2],
                "partial_rotary_factor": 0.5,
                "rope_theta": 10000.0,
                "rope_type": "default",
            },
            "tie_word_embeddings": False,
            "vocab_size": vocab_size,
        },
        "vision_config": {
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "out_hidden_size": hidden_size,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        },
    }
    (target_dir / "config.json").write_text(json.dumps(target_cfg))

    # Build minimal valid tokenizer files so og.Tokenizer loads cleanly
    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "WordLevel",
            "vocab": {f"t{i}": i for i in range(vocab_size)},
            "unk_token": "t0",
        },
    }
    (target_dir / "tokenizer.json").write_text(json.dumps(tok_json))
    (target_dir / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": "t1", "eos_token": "t2", "pad_token": "t0", "unk_token": "t0"})
    )

    def rbf16(*shape, scale=0.05):
        return (torch.randn(*shape, dtype=torch.float32) * scale).to(torch.bfloat16)

    t_weights = {
        "model.language_model.embed_tokens.weight": rbf16(vocab_size, hidden_size, scale=0.2),
        "model.language_model.norm.weight": torch.zeros(hidden_size, dtype=torch.bfloat16),
        "lm_head.weight": rbf16(vocab_size, hidden_size, scale=0.2),
    }
    for i, ltype in enumerate(target_cfg["text_config"]["layer_types"]):
        p = f"model.language_model.layers.{i}"
        t_weights[f"{p}.input_layernorm.weight"] = torch.zeros(hidden_size, dtype=torch.bfloat16)
        t_weights[f"{p}.post_attention_layernorm.weight"] = torch.zeros(hidden_size, dtype=torch.bfloat16)
        t_weights[f"{p}.mlp.gate_proj.weight"] = rbf16(intermediate_size, hidden_size)
        t_weights[f"{p}.mlp.up_proj.weight"] = rbf16(intermediate_size, hidden_size)
        t_weights[f"{p}.mlp.down_proj.weight"] = rbf16(hidden_size, intermediate_size)
        if ltype == "full_attention":
            # attn_output_gate=True doubles q_proj output width (2 * num_heads * head_dim)
            t_weights[f"{p}.self_attn.q_proj.weight"] = rbf16(2 * 2 * 32, hidden_size)
            t_weights[f"{p}.self_attn.k_proj.weight"] = rbf16(1 * 32, hidden_size)
            t_weights[f"{p}.self_attn.v_proj.weight"] = rbf16(1 * 32, hidden_size)
            t_weights[f"{p}.self_attn.o_proj.weight"] = rbf16(hidden_size, 2 * 32)
            t_weights[f"{p}.self_attn.q_norm.weight"] = torch.zeros(32, dtype=torch.bfloat16)
            t_weights[f"{p}.self_attn.k_norm.weight"] = torch.zeros(32, dtype=torch.bfloat16)
        else:
            conv_dim = 2 * 32 + 2 * 32 + 2 * 32  # q + k + v
            t_weights[f"{p}.linear_attn.in_proj_qkv.weight"] = rbf16(conv_dim, hidden_size)
            t_weights[f"{p}.linear_attn.in_proj_z.weight"] = rbf16(2 * 32, hidden_size)
            t_weights[f"{p}.linear_attn.in_proj_b.weight"] = rbf16(2, hidden_size)
            t_weights[f"{p}.linear_attn.in_proj_a.weight"] = rbf16(2, hidden_size)
            t_weights[f"{p}.linear_attn.conv1d.weight"] = rbf16(conv_dim, 1, 4)
            t_weights[f"{p}.linear_attn.A_log"] = torch.zeros(2, dtype=torch.float32)
            t_weights[f"{p}.linear_attn.dt_bias"] = torch.zeros(2, dtype=torch.bfloat16)
            t_weights[f"{p}.linear_attn.norm.weight"] = torch.ones(32, dtype=torch.bfloat16)
            t_weights[f"{p}.linear_attn.out_proj.weight"] = rbf16(hidden_size, 2 * 32)
    save_file(t_weights, str(target_dir / "model.safetensors"))

    draft_cfg = {
        "architectures": ["DSpineDraftModel"],
        "attention_bias": False,
        "block_size": block_size,
        "code_bridge_second_pass": {"first_exact": draft_layers - 1, "head_topk": 4, "mode": "serial_table"},
        "dflash_config": {
            "draft_block_causal": True,
            "mask_token_id": vocab_size - 1,
            "selected_prefix_code_bridge": {"code_size": code_size, "eps": 1e-6, "kappa": 10.0, "rank": rank},
            "selected_prefix_decode_mode": "serial",
            "selected_prefix_feature_gt_training": True,
            "selected_prefix_feature_layers": [1, 2],
            "selected_prefix_feature_write_mode": "independent",
            "selected_prefix_feature_writes": True,
            "selected_prefix_last_write_refine": {"head_topk": 4, "kind": "exact_sender", "version": 1, "weight": 1.0},
            "selected_prefix_terminal": False,
            "target_layer_ids": [0, 2],
        },
        "draft_vocab_size": vocab_size,
        "head_dim": 32,
        "hidden_act": "silu",
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "is_causal": True,
        "layer_types": ["sliding_attention"] * draft_layers,
        "max_position_embeddings": 512,
        "max_window_layers": draft_layers,
        "model_type": "qwen3",
        "num_attention_heads": 2,
        "num_hidden_layers": draft_layers,
        "num_key_value_heads": 1,
        "num_target_layers": num_layers,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "rope_scaling": None,
        "rope_theta": 10000.0,
        "sliding_window": 64,
        "tie_word_embeddings": False,
        "use_sliding_window": True,
        "vocab_size": vocab_size,
    }
    (draft_dir / "config.json").write_text(json.dumps(draft_cfg))

    d_weights = {
        "draft_block_causal_version": torch.tensor(1, dtype=torch.int64),
        "last_write_refine_version": torch.tensor(1, dtype=torch.int64),
        "fc.weight": rbf16(hidden_size, hidden_size * 2),
        "hidden_norm.weight": torch.ones(hidden_size, dtype=torch.bfloat16),
        "norm.weight": torch.ones(hidden_size, dtype=torch.bfloat16),
        "selected_prefix_bridge.codebook": rbf16(vocab_size, code_size, scale=0.2),
        "selected_prefix_bridge.read_weight": rbf16(code_size, hidden_size),
        "selected_prefix_bridge.early_read_weights": rbf16(draft_layers - 1, code_size, hidden_size),
        "selected_prefix_bridge.feature_write_weights": rbf16(draft_layers, hidden_size, rank),
        "selected_prefix_bridge.gate.weight": rbf16(rank, code_size),
        "selected_prefix_bridge.gate.bias": rbf16(rank),
        "selected_prefix_bridge.predecessor_gate.weight": rbf16(rank, code_size),
        "selected_prefix_bridge.prev.weight": rbf16(rank, code_size),
        "selected_prefix_bridge.out.weight": torch.zeros(code_size, rank, dtype=torch.bfloat16),
        "selected_prefix_bridge.independent_write_version": torch.tensor(1, dtype=torch.int64),
        "selected_prefix_bridge.terminal_disabled_version": torch.tensor(1, dtype=torch.int64),
    }
    for i in range(draft_layers):
        d_weights[f"layers.{i}.input_layernorm.weight"] = torch.ones(hidden_size, dtype=torch.bfloat16)
        d_weights[f"layers.{i}.post_attention_layernorm.weight"] = torch.ones(hidden_size, dtype=torch.bfloat16)
        d_weights[f"layers.{i}.self_attn.q_proj.weight"] = rbf16(2 * 32, hidden_size)
        d_weights[f"layers.{i}.self_attn.k_proj.weight"] = rbf16(1 * 32, hidden_size)
        d_weights[f"layers.{i}.self_attn.v_proj.weight"] = rbf16(1 * 32, hidden_size)
        d_weights[f"layers.{i}.self_attn.o_proj.weight"] = rbf16(hidden_size, 2 * 32)
        d_weights[f"layers.{i}.self_attn.q_norm.weight"] = torch.ones(32, dtype=torch.bfloat16)
        d_weights[f"layers.{i}.self_attn.k_norm.weight"] = torch.ones(32, dtype=torch.bfloat16)
        d_weights[f"layers.{i}.mlp.gate_proj.weight"] = rbf16(intermediate_size, hidden_size)
        d_weights[f"layers.{i}.mlp.up_proj.weight"] = rbf16(intermediate_size, hidden_size)
        d_weights[f"layers.{i}.mlp.down_proj.weight"] = rbf16(hidden_size, intermediate_size)
    save_file(d_weights, str(draft_dir / "model.safetensors"))
    return target_dir, draft_dir


@pytest.mark.skipif(
    "CUDAExecutionProvider" not in ort.get_available_providers() or not torch.cuda.is_available(),
    reason="CUDA device and CUDAExecutionProvider required",
)
def test_dspine_engine_e2e_greedy_and_sampled(tmp_path):
    target_dir, draft_dir = _write_tiny_qwen35_and_dspine(tmp_path)
    out_dir = tmp_path / "pkg"
    cache_dir = tmp_path / "cache"
    out_dir.mkdir()
    cache_dir.mkdir()

    target_options = {
        "quant_config": {
            "io_dtype": "bf16",
            "weights": {"type": "none"},
            "format": {"use_qdq": False, "matmulnbits_weights_prepacked": 0},
        },
        "attention": {"implementation": "paged", "paged": {"block_size": 128}},
    }
    drafter_options = {
        "drafter_type": "dspine",
        "path": str(draft_dir),
        "num_draft_tokens": 5,
        "quant_config": {
            "io_dtype": "bf16",
            "checkpoint_policy": "preserve",
            "weights": {"type": "none"},
            "format": {"use_qdq": False, "matmulnbits_weights_prepacked": 0},
        },
    }
    speculative_options = {"aux_hidden_state_layers": [1, 3], "state_update_capacity": 5}
    runtime_config = {
        "engine": {"dynamic_batching": {"num_blocks": 32, "max_batch_size": 2, "max_scheduled_tokens": 64}},
        "search": {"chunk_size": 8, "max_length": 256},
        "speculative": {"max_draft_tokens": 5},
    }
    extra = parse_extra_options(
        None,
        str(target_dir),
        str(out_dir),
        "bf16",
        "cuda",
        str(cache_dir),
        ["prune_lm_head=true", "text_only=true", "split_cpu_embedding=true", "hf_token=false"],
        builder_config_version=2,
        target_options=json.dumps(target_options),
        drafter_options=json.dumps(drafter_options),
        speculative_options=json.dumps(speculative_options),
        runtime_config=json.dumps(runtime_config),
    )
    create_model(None, str(target_dir), str(out_dir), "bf16", "cuda", str(cache_dir), **extra)

    def run_turns(no_drafter: bool, do_sample: bool = False):
        cfg = og.Config(str(out_dir))
        if no_drafter:
            cfg.overlay(json.dumps({"model": {"dspine": {"filename": ""}}}))
        elif do_sample:
            cfg.overlay(json.dumps({"model": {"dspine": {"sampled_proposal": "lattice"}}}))
        model = og.Model(cfg)
        eng = og.Engine(model)
        buf = eng.create_event_buffer(16)
        req = eng.create_request()
        all_tokens = []
        # Two turns + prompt > chunk_size=8 to exercise chunked prefill & multi-turn alignment
        for turn_prompt in ([3, 4, 5, 6, 7, 8, 9, 10, 11, 12], [13, 14, 15, 16]):
            to = og.TurnOptions(req)
            to.set_do_sample(do_sample)
            if do_sample:
                to.set_temperature(0.8)
                to.set_top_p(0.95)
                to.set_top_k(8)
                to.set_seed(42)
            to.set_min_generated_tokens(16)
            to.set_max_generated_tokens(16)
            req.begin_turn(np.asarray(turn_prompt, dtype=np.int32), to)
            turn_out = []
            while eng.has_pending_requests():
                for ev in eng.run(buf):
                    assert not (ev.flags & og.EngineEventFlags.FAILED), ev.error_code
                    if ev.flags & og.EngineEventFlags.TOKEN:
                        turn_out.append(int(ev.token))
            all_tokens.append(turn_out)
        req.close()
        return all_tokens, eng.get_speculative_stats()

    base_out, _ = run_turns(no_drafter=True, do_sample=False)
    dsp_out, dsp_stats = run_turns(no_drafter=False, do_sample=False)
    assert dsp_out == base_out
    assert dsp_stats["draft_tokens_proposed"] > 0
    assert dsp_stats["dflash2_failures"] == 0

    sampled_out, sampled_stats = run_turns(no_drafter=False, do_sample=True)
    assert len(sampled_out[0]) == 16 and len(sampled_out[1]) == 16
    assert sampled_stats["draft_tokens_proposed"] > 0
    assert sampled_stats["dflash2_failures"] == 0
