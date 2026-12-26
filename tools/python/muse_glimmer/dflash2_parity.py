# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Parity of an exported dflash2.onnx against the PyTorch reference (dflash2_ref.py) on identical inputs.

The target's aux hidden states come from the Hugging Face BF16 model on a reasoning trace of the KLD corpus. For a few
anchor positions the drafter runs once over all context rows (no cached context), the way the Engine runs its first
draft step, and the candidate ids and lattice scores are compared with the reference drafter, whose quantizable
linears are fake-quantized like the export (INT4 MSE, block 32) and whose candidates come from the package's LM head
(the build recipe's INT4 / INT8 codes in its activation type, as the drafter's MatMulNBits computes them). Also
reports the acceptance of both drafts against the trace.

  python dflash2_parity.py --package <package with dflash2.onnx> [--positions 8]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import onnxruntime as ort
import torch
from dflash2_ref import CORPUS, QUANTIZED, GlimmerDFlash2, accepted, lattice_walk
from genai_tools import plugin_library
from onnx import TensorProto
from onnx_graph import has_short_scales
from ort_runner import _ONNX_FROM_TORCH, register_cuda_plugin
from pytorch_ref import GlimmerRef
from quant_utils import dequantize_blockwise, quantize_blockwise, quantize_int4_mse, short_scales
from safetensors.torch import load_file


def package_lm_head(package: Path, head: torch.Tensor) -> tuple[torch.Tensor, torch.dtype]:
    """The package's LM head as the drafter's MatMulNBits applies it: the build recipe's dequantized INT4 / INT8 codes
    (GPTQ codes with the scales as the package has them, or RTN of `head` with the recipe's scale type) in the head's
    activation type, and that type."""
    recipe = json.loads((package / "build_recipe.json").read_text())["recipe"]
    dtype = torch.float16 if recipe.get("lm_head_dtype", "fp16") == "fp16" else torch.bfloat16
    bits = int(recipe.get("lm_head", 8))
    if bits not in (4, 8):
        raise ValueError(f"the drafter shares an INT4 or INT8 LM head, but the package's is {bits}-bit")
    if bits == 4 and recipe.get("lm_head_codes"):
        codes = load_file(recipe["lm_head_codes"])
        packed, scales = codes["qweight"].reshape(codes["qweight"].shape[0], -1, 16), codes["scales"]
        if has_short_scales(package / "model.onnx"):
            scales = short_scales(scales)
    else:
        packed, scales = quantize_blockwise(head, bits, int(recipe.get("block_size", 32)), dtype)
    return dequantize_blockwise(packed, scales, bits).to(dtype), dtype


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--trace", default="reasoning_math")
    ap.add_argument("--positions", type=int, default=8)
    args = ap.parse_args()

    register_cuda_plugin(plugin_library())
    so = ort.SessionOptions()
    so.add_session_config_entry("ep.cuda.fpa_intb_gemm", "1")
    device = next(d for d in ort.get_ep_devices() if d.ep_name == "CUDAExecutionProvider")
    so.add_provider_for_devices([device], {})
    sess = ort.InferenceSession(str(args.package / "dflash2.onnx"), sess_options=so)
    cfg = json.loads((args.package / "genai_config.json").read_text())
    block_size = cfg["engine"]["dynamic_batching"]["block_size"]

    ref = GlimmerRef(device="cuda:0")
    raw = ref.text.embed_tokens.weight.detach()
    head, head_dtype = package_lm_head(args.package, ref.lm_head.detach())
    drafter = GlimmerDFlash2(raw, head, device="cuda:0", head_dtype=head_dtype)
    del head
    short = has_short_scales(args.package / "dflash2.onnx")
    for name in list(drafter.w):
        if name in QUANTIZED or name.split(".", 2)[-1] in QUANTIZED:
            w = drafter.w[name]
            packed, scales = quantize_int4_mse(w, short=short)
            drafter.w[name] = dequantize_blockwise(packed, scales, 4).reshape(w.shape).to(w.device, w.dtype)

    ids = json.loads((CORPUS / "corpus.json").read_text())[args.trace]
    start = json.loads((CORPUS / "score_from.json").read_text())[args.trace]
    with torch.no_grad():
        x = torch.as_tensor(ids, device="cuda:0").reshape(1, -1)
        hs = ref.text(input_ids=x, use_cache=False, output_hidden_states=True).hidden_states
        aux = torch.cat([hs[i + 1][0] for i in drafter.target_layer_ids], dim=-1).contiguous()
        del hs
        ctx_kv = drafter.context_kv(aux)
    blk = drafter.block_size
    num_blocks = (len(ids) + blk) // block_size + 2
    cache = [
        torch.zeros(num_blocks, block_size, drafter.n_kv, drafter.head_dim, dtype=torch.bfloat16, device="cuda:0")
        for _ in range(2 * drafter.n_layers)
    ]
    end = len(ids) - blk
    step = max(1, (end - start) // args.positions)
    worst = {"score": 0.0, "cand_overlap": 1.0}
    acc = {"onnx": 0, "ref": 0, "n": 0}
    for p in range(start, end, step):
        cand_ref, scores_ref, _ = drafter.draft(ctx_kv, p, ids[p])
        block_ids = torch.tensor([ids[p]] + [drafter.mask_token_id] * (blk - 1), device="cuda:0")
        emb = raw[block_ids].float()
        emb = (emb * torch.rsqrt(emb.pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)  # embedding.onnx rows
        n_tok = p + blk
        feeds = {
            "aux_hidden_states": aux[:p],
            "input_ids": block_ids.to(torch.int64),
            "inputs_embeds": emb,
            "qkv_row_map": torch.cat([torch.arange(blk, blk + p), torch.arange(blk)]).to(torch.int32).cuda(),
            "block_row_index": torch.arange(p, p + blk, dtype=torch.int32, device="cuda:0"),
            "cumulative_sequence_lengths": torch.tensor([0, n_tok], dtype=torch.int32, device="cuda:0"),
            "past_sequence_lengths": torch.zeros(1, dtype=torch.int32, device="cuda:0"),
            "block_table": torch.arange(num_blocks, dtype=torch.int32, device="cuda:0").reshape(1, -1),
        }
        io = sess.io_binding()
        for name, tensor in list(feeds.items()):
            t = feeds[name] = tensor.contiguous()
            io.bind_input(name, "cuda", 0, _ONNX_FROM_TORCH[t.dtype], list(t.shape), t.data_ptr())
        meta = torch.tensor([n_tok, n_tok, 0], dtype=torch.int32)
        io.bind_input("attention_metadata", "cpu", 0, TensorProto.INT32, [3], meta.data_ptr())
        for i in range(drafter.n_layers):
            for j, kind in enumerate(("key", "value")):
                t = cache[2 * i + j]
                io.bind_input(
                    f"past_key_values.{i}.{kind}", "cuda", 0, TensorProto.BFLOAT16, list(t.shape), t.data_ptr()
                )
                io.bind_output(f"present.{i}.{kind}", "cuda", 0, TensorProto.BFLOAT16, list(t.shape), t.data_ptr())
        cand = torch.empty(1, blk - 1, drafter.top_k, dtype=torch.int32, device="cuda:0")
        scores = torch.empty(1, blk - 1, drafter.top_k, drafter.top_k, dtype=torch.float32, device="cuda:0")
        io.bind_output("draft_candidate_ids", "cuda", 0, TensorProto.INT32, list(cand.shape), cand.data_ptr())
        io.bind_output("draft_scores", "cuda", 0, TensorProto.FLOAT, list(scores.shape), scores.data_ptr())
        # ORT reads the bound pointers on its own stream: the inputs above must be complete first.
        torch.cuda.synchronize()
        sess.run_with_iobinding(io)
        torch.cuda.synchronize()
        cand, scores = cand[0].long(), scores[0]
        overlap = sum(len(set(cand[r].tolist()) & set(cand_ref[r].tolist())) for r in range(blk - 1)) / cand.numel()
        # Row r of the lattice scores transitions from position r - 1's candidates (the anchor for row 0), so its scores
        # are comparable only where both the candidates and their predecessors agree.
        equal = (cand == cand_ref).all(dim=-1)
        same = equal.clone()
        same[1:] &= equal[:-1]
        diff = (scores[same] - scores_ref[same]).abs().max().item() if same.any() else float("nan")
        truth = ids[p + 1 : p + blk]
        a_onnx = accepted(lattice_walk(cand, scores), truth)
        a_ref = accepted(lattice_walk(cand_ref, scores_ref), truth)
        print(
            f"p={p}: candidate overlap {overlap:.3f}, max |score diff| {diff:.3f} (rows with equal candidates and "
            f"predecessors {int(same.sum())}), accepted onnx {a_onnx} ref {a_ref}",
            flush=True,
        )
        worst["score"] = max(worst["score"], 0.0 if math.isnan(diff) else diff)
        worst["cand_overlap"] = min(worst["cand_overlap"], overlap)
        acc["onnx"] += a_onnx
        acc["ref"] += a_ref
        acc["n"] += 1
    print(json.dumps({"worst": worst, "accepted_onnx": acc["onnx"] / acc["n"], "accepted_ref": acc["ref"] / acc["n"]}))


if __name__ == "__main__":
    main()
