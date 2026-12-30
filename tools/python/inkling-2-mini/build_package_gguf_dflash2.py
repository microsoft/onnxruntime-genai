#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""
Export Unsloth Inkling-2-Mini GGUF models (`UD-Q3_K_XL`, `UD-IQ4_XS`, `UD-Q4_K_M`, etc.) with
the DFlash 2 speculative drafter (`Inkling-2-Mini-DFlash2`), dual FP16/INT8 KV target graphs,
standalone `embedding.onnx` (`GatherPacked` on CPU/GPU via GenAI deferred placement), and
hardware-adaptive 256K (`262,144`) runtime profiles matching `build_package_exl3.py`.
Exports are staged beside the destination; the previous package is replaced only after both
targets, embedding, drafter, and metadata succeed. Outputs containing inputs are rejected.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import uuid
from pathlib import Path

import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from build_package_gguf import (  # noqa: E402
    _shared_init_descriptor,
    build_cpu_embedding_onnx,
    build_target_onnx,
    check_output_dir,
    link_or_copy_file,
    replace_package_dir,
)
from dflash2_package_common import (  # noqa: E402
    DEFAULT_ROPE_MAX_POS,
    build_dflash2_onnx,
    copy_kv_scales,
    validate_rope_max_positions,
    write_genai_config,
)
from gguf_utils import MmapGgufReader  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Inkling-2-Mini GGUF + DFlash2 dual-KV ONNX package")
    parser.add_argument("--gguf", type=Path, required=True, help="Source GGUF checkpoint file")
    parser.add_argument("--dflash2-dir", type=Path, required=True, help="Inkling-2-Mini-DFlash2 directory")
    parser.add_argument(
        "--base-hf-dir", type=Path, required=True, help="Base HF Inkling-2-Mini dir (tokenizer/chat template)"
    )
    parser.add_argument("--kv-scales", type=Path, required=True, help="Per-channel INT8 KV scales JSON")
    parser.add_argument("--expert-profile", type=Path, default=None, help="Optional expert-profile.bin")
    parser.add_argument("--output", type=Path, required=True, help="Destination ONNX package directory")
    parser.add_argument("--dflash2-quant", choices=("int4", "none"), default="int4")
    parser.add_argument("--dflash2-embed-norm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--rope-max-positions", type=int, default=DEFAULT_ROPE_MAX_POS)
    args = parser.parse_args()
    validate_rope_max_positions(args.rope_max_positions)
    export_package(args)


def export_package(args) -> Path:
    out_dir = args.output.resolve()
    inputs = [args.gguf.resolve(), args.dflash2_dir.resolve(), args.base_hf_dir.resolve(), args.kv_scales.resolve()]
    if args.expert_profile is not None:
        inputs.append(args.expert_profile.resolve())
    check_output_dir(out_dir, inputs)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = out_dir.parent / f".{out_dir.name}.staging-{uuid.uuid4().hex}"
    staging.mkdir()
    try:
        _export_contents(args, staging)
        replace_package_dir(staging, out_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return out_dir


def _export_contents(args, out_dir: Path) -> None:
    t0 = time.perf_counter()
    gguf_src = args.gguf.resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    gguf_name = gguf_src.name
    link_or_copy_file(gguf_src, out_dir / gguf_name)

    print(f"=== Exporting Inkling-2-Mini GGUF ({gguf_name}) + DFlash2 -> {out_dir} ===", flush=True)
    with MmapGgufReader(out_dir / gguf_name) as gr:
        # 1. FP16-KV target (`model.onnx`) + `gguf_small_weights.data`
        shared_inits, swa_visits, info = build_target_onnx(
            gr,
            gguf_name,
            out_dir,
            device,
            cpu_embed=True,
            kv_scales=None,
            reuse_small_weights=False,
            kv_mode="fp16",
            out_filename="model.onnx",
        )
        print("  [Target] Saved model.onnx (kv=fp16)", flush=True)

        # 2. INT8-KV target (`model_int8kv.onnx`) reusing `gguf_small_weights.data`
        kv_scales_obj = json.loads(args.kv_scales.read_text(encoding="utf-8"))
        copy_kv_scales(args.kv_scales, out_dir)
        build_target_onnx(
            gr,
            gguf_name,
            out_dir,
            device,
            cpu_embed=True,
            kv_scales=kv_scales_obj,
            reuse_small_weights=True,
            kv_mode="int8",
            out_filename="model_int8kv.onnx",
        )
        print("  [Target] Saved model_int8kv.onnx (kv=int8)", flush=True)

        # 3. Standalone `embedding.onnx` (`GatherPacked` reading directly from hardlinked GGUF)
        build_cpu_embedding_onnx(info["emb_ti"], gguf_name, int(info["hidden_size"]), out_dir)
        print(f"  [Embedding] Saved embedding.onnx (GatherPacked type={info['emb_ggml_type']})", flush=True)

        # 4. DFlash 2 drafter (`dflash2.onnx` + `dflash2.onnx.data`) sharing `lm_head.gguf_weight`
        embed_norm_f32 = gr.dequant("token_embd_norm.weight", device).cpu().numpy()
        dflash2_info = build_dflash2_onnx(
            args.dflash2_dir.resolve(),
            {},
            None,
            embed_norm_f32,
            int(info["unpadded_vocab"]),
            out_dir,
            device,
            rope_max_positions=args.rope_max_positions,
            quant_mode=args.dflash2_quant,
            apply_embed_norm=args.dflash2_embed_norm,
            gguf_lm_head=(shared_inits["lm_head.gguf_weight"], int(info["lm_ggml_type"])),
        )

        # Compute MoE expert bytes for profile reclaim sizing
        expert_bytes_total = sum(
            int(ti["n_bytes"])
            for k, ti in gr.tensors.items()
            if k.endswith((".ffn_gate_up_exps.weight", ".ffn_down_exps.weight"))
        )
    # 5. Copy tokenizer, minja-compatible chat template, and expert-profile.bin
    hf_dir = args.base_hf_dir.resolve()
    for fname in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "generation_config.json",
    ):
        src_f = hf_dir / fname
        if src_f.is_file():
            if fname == "chat_template.jinja":
                tpl = src_f.read_text(encoding="utf-8")
                tpl = tpl.replace("{%- set num = eff | float -%}", "{%- set num = eff -%}")
                tpl = tpl.replace(
                    '"type": (tool.type if tool.type is defined and tool.type else "function"),',
                    '"type": (tool.type if tool.type is defined and tool.type else "function")',
                )
                (out_dir / fname).write_text(tpl, encoding="utf-8")
            else:
                shutil.copy2(src_f, out_dir / fname)
    if args.expert_profile is not None and args.expert_profile.is_file():
        shutil.copy2(args.expert_profile, out_dir / "expert-profile.bin")

    # 6. Write genai_config.json & package_manifest.json
    tcfg = {
        "unpadded_vocab_size": int(info["unpadded_vocab"]),
        "hidden_size": int(info["hidden_size"]),
        "head_dim": int(info["head_dim"]),
        "num_attention_heads": int(info["num_heads"]),
        "num_key_value_heads": int(info["num_kv_heads"]),
        "sliding_window_size": int(info["sliding_window"]),
    }
    shared_lm_inits = [_shared_init_descriptor(shared_inits["lm_head.gguf_weight"])]
    # Same rule as build_package_gguf.make_genai_config: only IQ4_XS-class hybrid CPU decode was validated with CUDA
    # graphs on the 12g/16g offload profiles.
    is_iq4_xs = "IQ4_XS" in gguf_name.upper() or 0 < gguf_src.stat().st_size <= 13_800_000_000
    write_genai_config(
        out_dir, tcfg, swa_visits, dflash2_info, shared_lm_inits, expert_bytes_total, low_vram_cuda_graph=is_iq4_xs
    )

    manifest = {
        "variant": "inkling2_gguf_dflash2",
        "format": "inkling2_gguf_dflash2",
        "gguf": gguf_name,
        "dflash2_dir": str(args.dflash2_dir.resolve()),
        "expert_bytes": expert_bytes_total,
        "has_fp16_kv": True,
        "has_int8_kv": True,
        "dflash2": dflash2_info,
    }
    (out_dir / "package_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"=== Export complete in {time.perf_counter() - t0:.1f}s: {out_dir} (MoE={expert_bytes_total / 2**30:.2f} GiB) ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
