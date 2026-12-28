# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Derive a draft-tree package from a Muse Glimmer package built with `--dflash2` (same target weights).

Draft-tree verification (the GenAI UBTree runtime; Recipe.tree in build_package.py) changes only:
  - `model.onnx`: the int32 [num_tokens] `tree_parent_ids` input wired to every PagedAttention (input 23), so the
    Engine verifies a draft tree in one target pass.
  - `genai_config.json`: the tree settings of `model.dflash2` and the decoder's `tree_parent_ids` input.

The source package's DFlash 2 drafter (`dflash2.onnx`) then drafts trees from its candidate lattice. With --drafter, a
UBTree drafter with the DFlash 2 backbone (e.g. /data/models/Muse-Glimmer-1.5-30B-UBTree) reads the same target
features instead: it is exported as `ubtree.onnx` (build_dflash2.py), shares the target's LM head and brings its trained
tree settings. Every other file is hard-linked from the source package (copied across file systems), except that the
INT4 scales of a source built before quant_utils.short_scales are rounded in a copy of `model.onnx.data`. On the 1.5 30B
target that leaves the KLD unchanged and lets the tensor-core GEMV dequantize with one FMA.

H200, SPEED-Bench c1 (greedy), geomean output tok/s: chain 303, DFlash 2 tree 317, UBTree drafter 318 (304 when it
verifies the full 15-node tree every step). The tree keeps the chain's 16 verify rows, so the target's projections stay
on the INT4 tensor-core GEMV; 31 nodes (--tree-budget 31) accept about 15% more tokens per step but run the 32-row step
through the CUTLASS GEMM at about 1.5x the step time.

  python build_ubtree_package.py --source <int4_dflash2 package> --out <tree package> \
      [--source-recipe <its build_recipe.json>] [--fp8-prefill] [--tree-budget 15] [--adaptive-tree-budget 7] \
      [--drafter /data/models/Muse-Glimmer-1.5-30B-UBTree [--candidate-k 32]]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import torch
from build_dflash2 import ADAPTIVE_TREE_BUDGET, UBTREE_CANDIDATE_K, build_dflash2
from build_package import LAYERS, Recipe, write_genai_config
from onnx_graph import HERE, MODEL, copy_new, int4_scale_tensors, resolve_block_size, write_new_text
from quant_utils import short_scales

UBTREE = Path("/data/models/Muse-Glimmer-1.5-30B-UBTree")
LINKED = (
    "model.onnx.data",
    "embedding.onnx",
    "embedding.onnx.data",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
)
DFLASH2_FILES = ("dflash2.onnx", "dflash2.onnx.data")
TREE_INPUT = 23  # PagedAttention's tree_parent_ids


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        raise FileExistsError(dst)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def shorten_scales(model_path: Path, src: Path, dst: Path) -> int:
    """Copies the external data `src` of `model_path` to `dst` with the INT4 MatMulNBits scales rounded by short_scales.

    Returns the number of scale tensors that changed; when none does, `dst` is a link to `src` instead of a copy."""
    updates = {}
    for name, data, offset, scales in int4_scale_tensors(model_path):
        short = short_scales(scales).view(torch.int16)
        if data.name == src.name and not torch.equal(scales.view(torch.int16), short):
            updates[name] = (offset, short.numpy().tobytes())
    if not updates:
        link_or_copy(src, dst)
        return 0
    if dst.exists():
        raise FileExistsError(dst)
    shutil.copyfile(src, dst)
    with dst.open("r+b") as f:
        for offset, data in updates.values():
            f.seek(offset)
            f.write(data)
    return len(updates)


def add_tree_parent_ids(src: Path, dst: Path) -> int:
    """Copies the target graph (external data references unchanged) with the tree_parent_ids input; returns the number
    of PagedAttention nodes wired to it."""
    model = onnx.load(str(src), load_external_data=False)
    graph = model.graph
    if any(i.name == "tree_parent_ids" for i in graph.input):
        raise ValueError(f"{src} already has a tree_parent_ids input")
    nodes = [n for n in graph.node if n.op_type == "PagedAttention"]
    if not nodes:
        raise ValueError(f"{src} has no PagedAttention nodes")
    for node in nodes:
        if len(node.input) > TREE_INPUT:
            raise ValueError(f"{node.name} already has {len(node.input)} inputs")
        node.input.extend([""] * (TREE_INPUT - len(node.input)) + ["tree_parent_ids"])
    tokens = next(i for i in graph.input if i.name == "inputs_embeds").type.tensor_type.shape.dim[0].dim_param
    graph.input.append(onnx.helper.make_tensor_value_info("tree_parent_ids", onnx.TensorProto.INT32, [tokens]))
    onnx.save_model(model, str(dst))
    return len(nodes)


def replace_kv_scales(path: Path, scales_file: Path) -> int:
    """Replaces the per-channel KV cache scales in the graph at `path` (kv_calibrate.py output, all layers)."""
    calibration = json.loads(scales_file.read_text())
    model = onnx.load(str(path), load_external_data=False)
    replaced = 0
    for tensor in model.graph.initializer:
        match = re.search(r"layers\.(\d+)/.*?\b([kv])_scale$", tensor.name)
        if match is None:
            continue
        values = calibration["scales"][f"{match[2]}_scales"][calibration["layer_ids"].index(int(match[1]))]
        array = np.asarray(values, dtype=np.float32).reshape(list(tensor.dims))
        tensor.CopyFrom(onnx.numpy_helper.from_array(array, tensor.name))
        replaced += 1
    if replaced != 2 * len(calibration["layer_ids"]):
        raise ValueError(f"{path} has {replaced} KV scales, {scales_file} has {2 * len(calibration['layer_ids'])}")
    path.unlink()  # may be a hard link to the source's graph
    onnx.save_model(model, str(path))
    return replaced


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", type=Path, required=True, help="package built with --dflash2 (e.g. int4_dflash2)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--source-recipe",
        type=Path,
        default=None,
        help="the source's build_recipe.json, which published packages do not ship (default: the one in --source)",
    )
    ap.add_argument(
        "--drafter",
        type=Path,
        default=None,
        help=f"UBTree drafter checkpoint (e.g. {UBTREE}); default: the source's DFlash 2 drafter",
    )
    ap.add_argument("--model", type=Path, default=MODEL, help="the Hugging Face target (UBTree factor tables)")
    ap.add_argument(
        "--candidate-k", type=int, default=None, help=f"UBTree candidates per position (default {UBTREE_CANDIDATE_K})"
    )
    ap.add_argument(
        "--tree-budget", type=int, default=None, help="draft nodes verified per step, <= 31 (default: 15, the chain's)"
    )
    ap.add_argument("--supertree-width", type=int, default=None, help="tree beam paths per depth (default: trained)")
    ap.add_argument(
        "--tail-temperature", type=float, default=None, help="sampled-tree tail temperature (default: trained)"
    )
    ap.add_argument(
        "--adaptive-tree-budget",
        type=int,
        default=ADAPTIVE_TREE_BUDGET,
        help="nodes a single request verifies when the full tree is not expected to earn its cost; 0: the full tree",
    )
    ap.add_argument(
        "--fp8-prefill", action="store_true", help="Recipe.fp8_prefill: FP8 prompts in the large-GPU profile"
    )
    ap.add_argument("--kv-scales", type=Path, default=None, help="INT8 KV scales that replace those of the source")
    ap.add_argument(
        "--quantized-prompts", action="store_true", help="Recipe.quantized_prompts: INT8 prompts in the 32 GB profile"
    )
    ap.add_argument(
        "--fused-drafter", action="store_true", help="Recipe.fused_drafter: the exported drafter uses fused operators"
    )
    ap.add_argument("--max-batch-size", type=int, default=8, help="as build_package.py")
    ap.add_argument("--kv-requests", type=int, default=None, help="as build_package.py")
    ap.add_argument("--max-scheduled-tokens", type=int, default=8192, help="as build_package.py")
    args = ap.parse_args()
    if args.tree_budget is not None and not 1 <= args.tree_budget <= 31:
        raise ValueError("--tree-budget must be in [1, 31]: the Engine verifies at most 32 tree rows")
    if args.adaptive_tree_budget < 0:
        raise ValueError("--adaptive-tree-budget must be >= 0")
    if args.drafter is None and args.candidate_k is not None:
        raise ValueError("--candidate-k applies to a UBTree drafter (--drafter) only")

    saved = json.loads((args.source_recipe or args.source / "build_recipe.json").read_text())
    if not saved.get("dflash2"):
        raise ValueError(f"{args.source} was not built with --dflash2")
    if args.drafter is not None:
        drafter_cfg = json.loads((args.drafter / "config.json").read_text())["dflash_config"]
        if "bigram_selector" not in drafter_cfg:
            raise ValueError(f"{args.drafter} is not a UBTree drafter (no dflash_config.bigram_selector)")
        if list(saved["recipe"].get("aux_layers", [])) != [int(x) for x in drafter_cfg["target_layer_ids"]]:
            raise ValueError("the source target's aux_layers differ from the drafter's target_layer_ids")
    block_size = resolve_block_size(args.source, None)

    args.out.mkdir(parents=True, exist_ok=False)
    for name in LINKED + (() if args.drafter else DFLASH2_FILES):
        if name == "model.onnx.data":
            changed = shorten_scales(args.source / "model.onnx", args.source / name, args.out / name)
            if changed:
                print(f"{name}: copied with {changed} INT4 scale tensors rounded to short scales")
        else:
            link_or_copy(args.source / name, args.out / name)
    if saved["recipe"].get("tree"):
        link_or_copy(args.source / "model.onnx", args.out / "model.onnx")
    else:
        wired = add_tree_parent_ids(args.source / "model.onnx", args.out / "model.onnx")
        print(f"model.onnx: tree_parent_ids wired to {wired} PagedAttention nodes")

    if args.kv_scales is not None:
        replace_kv_scales(args.out / "model.onnx", args.kv_scales)
        saved["recipe"]["kv_scales"] = str(args.kv_scales)
    saved["recipe"]["tree"] = True
    saved["recipe"]["fp8_prefill"] = saved["recipe"].get("fp8_prefill", False) or args.fp8_prefill
    saved["recipe"]["quantized_prompts"] = saved["recipe"].get("quantized_prompts", False) or args.quantized_prompts
    saved["recipe"]["fused_drafter"] = args.fused_drafter
    saved["block_size"] = block_size
    if args.drafter is not None:
        saved.pop("dflash2")
        # build_dflash2 checks the drafter against the package's recipe.
        write_new_text(args.out / "build_recipe.json", json.dumps(saved, indent=2))
        saved["dflash2"] = build_dflash2(args.out, args.drafter, args.model, block_size, args.candidate_k)
    overrides = {
        "tree_budget": args.tree_budget,
        "supertree_width": args.supertree_width,
        "tree_tail_temperature": args.tail_temperature,
        "adaptive_tree_budget": args.adaptive_tree_budget,
    }
    saved["dflash2"]["tree_overrides"] = {k: v for k, v in overrides.items() if v is not None}
    write_new_text(args.out / "build_recipe.json", json.dumps(saved, indent=2))

    config_args = SimpleNamespace(
        block_size=block_size,
        max_batch_size=args.max_batch_size,
        kv_requests=args.kv_requests,
        max_scheduled_tokens=args.max_scheduled_tokens,
    )
    num_layers = saved.get("max_layers") or LAYERS
    recipe = Recipe(**saved["recipe"])
    write_genai_config(args.out, recipe, config_args, num_layers, saved["dflash2"], saved.get("nvfp4", False))
    for name in ("build_package.py", "build_dflash2.py", "onnx_graph.py", "build_ubtree_package.py", "quant_utils.py"):
        copy_new(HERE / name, args.out / f"{name}.txt")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
