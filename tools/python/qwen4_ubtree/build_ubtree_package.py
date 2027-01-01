"""Builds the Qwen4-35B-A3B UBTree ONNX package (speculative tree verification) from a DFlash2 package.

  python build_ubtree_package.py --source /data/models/Qwen4-35B-A3B-ONNX/qmoe_int4_dflash2 \
      --out /data/models/Qwen4-35B-A3B-ONNX/qmoe_int4_ubtree --drafter <UBTree checkpoint> \
      --target /data/models/Qwen4-35B-A3B --tree-budget 7 --supertree-width 12

With ``--keep-source-drafter`` instead of ``--drafter`` the package verifies trees drafted by the source package's own
DFlash-2 drafter (the graph its config names, linked unchanged): its selector lattice has the same CP bigram form, so
tree verification needs no UBTree training.

The package is built in a sibling staging folder and replaces ``--out`` only when it is complete, so a failed build leaves
the previous package as it was. It keeps the target weights byte for byte (hard links) and changes

- the target graph: a source that ``build_package.py --tree-budget`` exported verifies trees already and is linked
  unchanged; an older chain target is migrated (make_tree_target.py): ``tree_parent_ids`` wired to every GatedDeltaNet,
  CausalConvWithState and QSA PackedSparseAttentionIndexer, and as many compact capture rows as verify rows;
- ``ubtree.onnx`` (+ ``ubtree.onnx.data``): the UBTree drafter, emitted by the DFlash-2 exporter
  (``graph_builder.build_dflash2_from_hf``): the backbone (causal in block, INT4 MatMulNBits prepacked in the SM80
  layout) at block ``tree budget + 1`` (a causal block's first rows compute the same
  lattice as the trained block 16, and a tree of ``budget`` nodes never reaches deeper), and the UBTree selector
  lattice ``alpha_d * logit[cand] + lambda_d * (pred[prev] o proj(h_d)) . succ[cand]`` over the materialized factor
  tables; its LM head is the source DFlash-2 drafter's INT4 copy of the target LM head (``--lm-head-bits 8`` shares
  the target's INT8 one instead, the default when the source drafter has no INT4 copy);
- ``tree_qsa_constants.{txt,bin}``: the float32 QSA key norms and indexer rotary tables the runtime re-pools the index
  blocks of an accepted path with;
- ``weights_pool.txt``: also pools the LM head for the drafter session when it shares the target's;
- ``genai_config.json``: ``model.dflash2`` points at ``ubtree.onnx`` with the tree keys (``tree_budget``,
  ``supertree_width``, the drafted block, ``selector_top_k`` = K); every runtime profile runs that drafter and serves one
  slot (``max_batch_size`` 1) with one slot's share of the KV blocks it had in the source.

A drafter that ships its factor tables (``ubtree_factor_tables.safetensors``) needs torch and safetensors only. For another
one run with the UBTree training environment and PYTHONPATH covering a checkout of
https://github.com/tianleiwu/ubtree (branch ``qwen4-ubtree``) and its ``training`` folder, which compute the tables.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath

import numpy as np
import onnx
import onnx_ir as ir

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "qwen4"))

import make_tree_target  # noqa: E402
from package_paths import make_staging_dir, publish_staged_dir, reject_output_overlap  # noqa: E402
from tree_package import (  # noqa: E402
    INT4_LM_HEAD,
    INT8_LM_HEAD,
    MAX_TREE_BUDGET,
    MIN_TREE_BUDGET,
    QSA_CONSTANTS,
    block_drafter,
    check_index_caches,
    check_tree_package,
    configure_tree,
    external_data_files,
    read_external,
    tree_rows,
    write_qsa_constants,
)

RECIPE_SOURCES = ("build_ubtree_package.py", "make_tree_target.py")
FACTOR_TABLES = "ubtree_factor_tables.safetensors"

# Files the build writes. A source that is a tree package has all of them: writing through a hard link would change it.
REPLACED = {
    "ubtree.onnx",
    "ubtree.onnx.data",
    "genai_config.json",
    "weights_pool.txt",
    "README.md",
    "build_recipe.json",
    *(f"{name}.txt" for name in RECIPE_SOURCES),
    *(f"{QSA_CONSTANTS}.{suffix}" for suffix in ("txt", "bin")),
}


def model_config(package: Path) -> dict:
    return json.loads((package / "genai_config.json").read_text())["model"]


def target_name(package: Path) -> str:
    """The target graph of the base config: the one the package verifies trees with."""
    return model_config(package)["decoder"]["filename"]


def drafter_name(package: Path) -> str:
    """The drafter graph of the base config."""
    return block_drafter(model_config(package))["filename"]


def is_target_graph(relative: Path) -> bool:
    """The target graph and its variants (``model*.onnx``, ``target/model_s*.onnx``), which the runtime can select by
    context tier, MTP width or profile."""
    if relative.suffix != ".onnx":
        return False
    return (len(relative.parts) == 1 and relative.name.startswith("model")) or (
        relative.parts[0] == "target" and relative.name.startswith("model_s")
    )


def verifies_trees(graph: Path) -> bool:
    return tree_rows(onnx.load(graph, load_external_data=False)) is not None


def drafter_files(source: Path) -> set[str]:
    """The drafter graphs that the config of ``source`` names, in its base or in a profile, and the weight files that only
    they refer to."""
    config = json.loads((source / "genai_config.json").read_text())
    models = [config["model"], *(p.get("overlay", {}).get("model", {}) for p in config.get("runtime_profiles", []))]
    drafters = {model.get(section, {}).get("filename") for model in models for section in ("dflash2", "ubtree")}
    own, shared = set(), set()
    for path in source.rglob("*.onnx"):
        name = path.relative_to(source).as_posix()
        graph = onnx.load(path, load_external_data=False).graph
        locations = {e.value for tensor in graph.initializer for e in tensor.external_data if e.key == "location"}
        files = {(PurePosixPath(name).parent / location).as_posix() for location in locations}
        if name in drafters:
            own |= {name, *files}
        else:
            shared |= files
    return own - shared


def link_unchanged(source: Path, out: Path) -> None:
    """Hard-links every unchanged asset (recursively, at its package-relative path) into ``out``. Target graphs that only
    verify chains stay behind, since the runtime could select them, and so do the drafters: the package gets one, which
    every profile runs."""
    drafters = drafter_files(source)
    for entry in sorted(source.rglob("*")):
        relative = entry.relative_to(source)
        if any(part.startswith(".") for part in relative.parts) or not entry.is_file():
            continue
        if (len(relative.parts) == 1 and entry.name in REPLACED) or relative.as_posix() in drafters:
            continue
        if is_target_graph(relative) and not verifies_trees(entry):
            continue
        target = out / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        os.link(entry, target)


def write_tree_target(source: Path, out: Path, tree_budget: int) -> onnx.ModelProto:
    """The target of the package: the source's own when it verifies trees, otherwise its migrated chain target."""
    name = target_name(source)
    if not (out / name).exists():
        model = ir.load(source / name)
        print(f"migrated {name}: {dict(make_tree_target.migrate(model, tree_budget))}")
        ir.save(model, out / name)
    target = onnx.load(out / name, load_external_data=False)
    check_index_caches(target)
    if (rows := tree_rows(target)) <= tree_budget:
        raise ValueError(
            f"{name} verifies trees of {rows - 1} drafts; --tree-budget {tree_budget} needs another export"
        )
    return target


def target_feature_taps(target: onnx.ModelProto) -> tuple[list[int], bool]:
    """The target layers behind ``aux_hidden_states``, in order, and whether their features are the mix that opens the
    next layer (causal drafters) rather than the mean of the residual branches."""
    node = next((n for n in target.graph.node if "aux_hidden_states" in n.output), None)
    if node is None or node.op_type != "Concat":
        raise ValueError("the target has no aux_hidden_states Concat to draft from")
    opening_mix = r"v_model\.layers\.(\d+)\.attn_hyper_connection\.HyperConnectionPreMix_\d+"
    mixes = [re.fullmatch(opening_mix, name) for name in node.input]
    means = [re.fullmatch(r"dflash_aux_layer_(\d+)_mean", name) for name in node.input]
    if all(mixes):
        return [int(match[1]) - 1 for match in mixes], True
    if all(means):
        return [int(match[1]) for match in means], False
    raise ValueError(f"cannot tell which target layers feed aux_hidden_states: {list(node.input)}")


def check_drafter(drafter: Path, source: Path) -> None:
    """Rejects a checkpoint that was not trained on the features and vocabulary of the source package's target."""
    config = json.loads((drafter / "config.json").read_text())
    dfl = config["dflash_config"]
    model = json.loads((source / "genai_config.json").read_text())["model"]
    taps, premix = target_feature_taps(onnx.load(source / target_name(source), load_external_data=False))
    expected = {
        "hidden_size": (config["hidden_size"], model["decoder"]["hidden_size"]),
        "vocab_size": (config["vocab_size"], model["vocab_size"]),
        "target_layer_ids": (list(dfl["target_layer_ids"]), taps),
        "is_causal": (bool(dfl.get("is_causal", config.get("is_causal", False))), premix),
    }
    problems = [f"{key} {got} (the target needs {want})" for key, (got, want) in expected.items() if got != want]
    if not config.get("sliding_window") or not config.get("use_sliding_window", True):
        problems.append("no sliding attention window")
    if problems:
        raise SystemExit(f"--drafter {drafter} does not fit the target of {source}: {'; '.join(problems)}")


def selector_tables(drafter: Path, target: Path, device: str) -> tuple[object, object, np.ndarray, np.ndarray]:
    """The selector's predecessor and successor factors of every token (BF16) and its depth scales alpha and lambda."""
    import torch  # noqa: PLC0415
    from safetensors import safe_open  # noqa: PLC0415

    if (drafter / FACTOR_TABLES).is_file():
        config = json.loads((drafter / "config.json").read_text())
        shape = (config["vocab_size"], config["dflash_config"]["bigram_selector"]["rank"])
        with safe_open(drafter / FACTOR_TABLES, "pt") as handle:
            tables = [handle.get_tensor(f"{role}_table").to(torch.bfloat16) for role in ("predecessor", "successor")]
        if any(tuple(table.shape) != shape for table in tables):
            raise ValueError(f"{drafter / FACTOR_TABLES}: expected two tables of shape {shape}")
        prefix = "bigram_selector.depth_conditioner"
        with safe_open(drafter / "model.safetensors", "pt") as handle:
            scales = [
                handle.get_tensor(f"{prefix}.{name}_log_scale").float().exp().numpy()
                for name in ("unary", "correction")
            ]
        return *tables, *scales

    # From the UBTree training repository (see the module docstring).
    from qwen4.eval.replay_eval import load_draft  # noqa: PLC0415

    draft = load_draft(str(drafter), torch.device(device))
    index = json.loads((target / "model.safetensors.index.json").read_text())
    key = next(k for k in index["weight_map"] if k.endswith("language_model.embed_tokens.weight"))
    with safe_open(target / index["weight_map"][key], "pt") as handle:
        embedding = handle.get_tensor(key).to(device, torch.bfloat16)
    with torch.no_grad():
        draft.bigram_selector.materialize_factor_cache(embedding)
        factorizer = draft.bigram_selector.tied_token_factorizer
        tables = [
            cache.to(torch.bfloat16).cpu().contiguous()
            for cache in (factorizer._predecessor_cache, factorizer._successor_cache)
        ]
        scales = [t.float().cpu().numpy() for t in draft.bigram_selector.depth_scale_values()]
    return *tables, *scales


def converted_drafter(
    drafter: Path, target: Path, workdir: Path, device: str, block: int | None = None, top_k: int | None = None
) -> tuple[Path, np.ndarray, np.ndarray]:
    """A DFlash-2-layout copy of the UBTree drafter: materialized factor tables as the selector codebooks.

    ``block`` truncates the drafted block: the drafter attends causally within its block, so the first ``block`` rows
    of a longer block compute the same lattice, and a tree of ``block - 1`` nodes never needs a deeper depth.
    ``top_k`` overrides the candidates per depth (the trained ``candidate_k`` by default).
    """
    from safetensors import safe_open  # noqa: PLC0415
    from safetensors.torch import save_file  # noqa: PLC0415

    config = json.loads((drafter / "config.json").read_text())
    dfl = config["dflash_config"]
    selector = dfl["bigram_selector"]
    predecessor, successor, alpha, lam = selector_tables(drafter, target, device)
    tables = {
        "candidate_selector.predecessor_codebook": predecessor,
        "candidate_selector.successor_codebook": successor,
    }
    weights = {}
    with safe_open(drafter / "model.safetensors", "pt") as handle:
        for name in handle.keys():  # noqa: SIM118
            if name.startswith("bigram_selector."):
                continue
            weights[name] = handle.get_tensor(name)
        weights["candidate_selector.hidden_projection.weight"] = handle.get_tensor(
            "bigram_selector.hidden_projection.weight"
        )
    weights.update(tables)
    out = workdir / "drafter"
    out.mkdir(parents=True, exist_ok=True)
    save_file(weights, str(out / "model.safetensors"))
    converted = dict(config)
    converted["dflash_config"] = {
        **{k: v for k, v in dfl.items() if k != "bigram_selector"},
        "selector_rank": int(selector["rank"]),
        "selector_top_k": int(top_k or selector["candidate_k"]),
    }
    # DFlashArchSpec reads the top-level flag only.
    converted["is_causal"] = bool(dfl.get("is_causal", config.get("is_causal", False)))
    if block is not None:
        trained = int(dfl.get("block_size", config.get("block_size", 8)))
        if not 2 <= block <= trained:
            raise ValueError(f"draft block {block} must lie in [2, {trained}] (the trained block)")
        if block < trained and not converted["is_causal"]:
            raise ValueError("only a drafter that is causal within its block can run a truncated block")
        converted["dflash_config"]["block_size"] = block
        if "block_size" in converted:
            converted["block_size"] = block
    (out / "config.json").write_text(json.dumps(converted, indent=1))
    return out, alpha, lam


def shared_locations(source: Path, lm_head_bits: int) -> dict[str, dict]:
    """Locations (in the target's data file) of the tensors the drafter shares with the target: the embedding, and the
    INT8 LM head for a drafter without an INT4 one of its own."""
    names = {"model.embed_tokens.weight", "model.embed_tokens.weight.row_scales"}
    if lm_head_bits == 8:
        names.update(INT8_LM_HEAD)
    found = {}
    for graph in (target_name(source), drafter_name(source)):
        model = onnx.load(source / graph, load_external_data=False)
        for tensor in model.graph.initializer:
            if tensor.name in names and tensor.name not in found and tensor.external_data:
                ext = {e.key: e.value for e in tensor.external_data}
                found[tensor.name] = {
                    "location": (PurePosixPath(graph).parent / ext["location"]).as_posix(),
                    "offset": int(ext["offset"]),
                    "length": int(ext["length"]),
                    "dtype": tensor.data_type,
                    "dims": list(tensor.dims),
                }
    missing = names - set(found)
    if missing:
        raise ValueError(f"shared tensors not found in {source}: {sorted(missing)}")
    return found


def source_int4_lm_head(source: Path) -> dict[str, tuple[bytes, int, list[int]]]:
    """The source DFlash-2 drafter's INT4 copy of the target LM head: the UBTree drafter scores with the same frozen target
    LM head, and the INT4 GEMV is cheaper per draft than the target's INT8 one."""
    path = source / drafter_name(source)
    model = onnx.load(path, load_external_data=False)
    found = {t.name: t for t in model.graph.initializer if t.name in INT4_LM_HEAD}
    if set(found) != set(INT4_LM_HEAD):
        raise ValueError(f"{path} has no INT4 LM head ({INT4_LM_HEAD})")
    return {name: (read_external(t, path.parent), t.data_type, list(t.dims)) for name, t in found.items()}


def default_lm_head_bits(source: Path) -> int:
    """4 when the source DFlash-2 drafter carries an INT4 copy of the LM head, otherwise 8 (share the target's)."""
    model = onnx.load(source / drafter_name(source), load_external_data=False)
    return 4 if set(INT4_LM_HEAD) <= {t.name for t in model.graph.initializer} else 8


def write_drafter(
    source: Path, out: Path, converted: Path, alpha: np.ndarray, lam: np.ndarray, lm_head_bits: int = 4
) -> dict:
    import build_package  # noqa: PLC0415
    import graph_builder as gb  # noqa: PLC0415

    arch = gb.DFlashArchSpec.from_hf_dir(converted)
    rows = onnx.load(source / drafter_name(source), load_external_data=False)
    draft_rows = next(int(t.dims[0]) for t in rows.graph.initializer if t.name == "dflash2.cos_cache")
    depths = arch.num_draft_tokens
    gb.build_dflash2_from_hf(
        converted,
        out,
        shared_locations(source, lm_head_bits),
        build_package.fast_quant_prepack_batch,
        max_position=draft_rows,
        dflash_arch=arch,
        filename="ubtree.onnx",
        int4_lm_head=source_int4_lm_head(source) if lm_head_bits == 4 else None,
        # draft_scores = alpha_d * unary + lambda_d * pair
        selector_depth_scales=(alpha[:depths], lam[:depths]),
    )
    print(
        f"drafter: block {arch.block_size}, K {arch.selector_top_k}, causal {arch.is_causal}, rows {draft_rows}, "
        f"LM head INT{lm_head_bits}"
    )
    return {
        "filename": "ubtree.onnx",
        "num_hidden_layers": arch.num_hidden_layers,
        "num_key_value_heads": arch.num_key_value_heads,
        "head_size": arch.head_dim,
        "block_size": arch.block_size,
        "num_draft_tokens": arch.num_draft_tokens,
        "selector_top_k": arch.selector_top_k,
        "mask_token_id": arch.mask_token_id,
        "sliding_window": arch.sliding_window,
    }


def keep_source_drafter(source: Path, out: Path, tree_budget: int) -> dict:
    """Links the source package's DFlash-2 drafter unchanged: the tree is built from its own selector lattice (the same
    CP bigram form as UBTree's; the runtime normalizes the raw scores per predecessor)."""
    dflash = block_drafter(model_config(source))
    name = dflash["filename"]
    if tree_budget > int(dflash["num_draft_tokens"]) * int(dflash["selector_top_k"]):
        raise ValueError(f"tree budget {tree_budget} exceeds the drafter's lattice")
    files = external_data_files(source, name, onnx.load(source / name, load_external_data=False))
    for file in (name, *files):
        target = out / file
        if not target.exists():  # a file with weights of the target is there already
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(source / file, target)
    print(f"drafter: source {name}, block {dflash['block_size']}, K {dflash['selector_top_k']}")
    return {"filename": name}


def write_weights_pool(source: Path, out: Path, share_lm_head: bool) -> None:
    lines = (source / "weights_pool.txt").read_text().splitlines()
    pool_of = {line.split()[2]: line.split()[3] for line in lines if line.startswith("session target ")}
    extra = []
    if (
        share_lm_head
        and "lm_head.weight_t.qweight" in pool_of
        and not any(line.startswith("session dflash2 lm_head.weight_t.qweight") for line in lines)
    ):
        extra.append(f"session dflash2 lm_head.weight_t.qweight {pool_of['lm_head.weight_t.qweight']}")
    (out / "weights_pool.txt").write_text("\n".join(lines + extra) + "\n")


def write_config(source: Path, out: Path, drafter: dict, args: argparse.Namespace) -> None:
    config = json.loads((source / "genai_config.json").read_text())
    configure_tree(
        config,
        tree_budget=args.tree_budget,
        supertree_width=args.supertree_width,
        sampled_proposal=args.sampled_proposal,
        tail_temperature=args.tail_temperature,
        drafter=drafter,
    )
    # A profile can select another variant of the target; those that only verify chains stay out of the package.
    for profile in config.get("runtime_profiles", []):
        decoder = profile.get("overlay", {}).get("model", {}).get("decoder", {})
        if "filename" in decoder and not (out / decoder["filename"]).is_file():
            decoder["filename"] = config["model"]["decoder"]["filename"]
    (out / "genai_config.json").write_text(json.dumps(config, indent=2) + "\n")


def write_recipe(args: argparse.Namespace, out: Path) -> None:
    """build_recipe.json (arguments, sources, GenAI commit) and snapshots of the builders next to the package."""
    here = Path(__file__).resolve().parent
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = ""
    recipe = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    recipe["genai_commit"] = commit
    (out / "build_recipe.json").write_text(json.dumps(recipe, indent=1) + "\n")
    for name in RECIPE_SOURCES:
        shutil.copy(here / name, out / f"{name}.txt")


def build(args: argparse.Namespace, out: Path, work: Path) -> None:
    """Writes the package into the empty folder ``out``; ``work`` holds intermediate files."""
    link_unchanged(args.source, out)
    write_qsa_constants(args.source, out, write_tree_target(args.source, out, args.tree_budget))
    if args.keep_source_drafter:
        drafter = keep_source_drafter(args.source, out, args.tree_budget)
    else:
        trained = json.loads((args.drafter / "config.json").read_text())
        trained_block = int(trained["dflash_config"].get("block_size", trained.get("block_size", 8)))
        block = args.draft_block or min(args.tree_budget + 1, trained_block)
        if block - 1 < args.tree_budget:
            print(f"note: draft block {block} limits tree depth to {block - 1} (budget {args.tree_budget})")
        converted, alpha, lam = converted_drafter(
            args.drafter, args.target, work, args.device, block, args.selector_top_k
        )
        drafter = write_drafter(args.source, out, converted, alpha, lam, args.lm_head_bits)
    write_weights_pool(args.source, out, share_lm_head=args.lm_head_bits == 8)
    write_config(args.source, out, drafter, args)
    if args.readme is not None:
        shutil.copy(args.readme, out / "README.md")
    write_recipe(args, out)
    check_tree_package(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="package folder; a previous package there is replaced")
    parser.add_argument(
        "--drafter", type=Path, default=None, help="UBTree checkpoint (required unless --keep-source-drafter)"
    )
    parser.add_argument(
        "--keep-source-drafter",
        action="store_true",
        help="verify trees drafted by the source package's own DFlash-2 drafter (no UBTree weights)",
    )
    parser.add_argument("--target", type=Path, default=Path("/data/models/Qwen4-35B-A3B"))
    parser.add_argument("--tree-budget", type=int, default=7, help="tree nodes per step (verify rows - 1)")
    parser.add_argument("--supertree-width", type=int, default=12)
    parser.add_argument(
        "--sampled-proposal",
        choices=("shared_noise", "greedy_path", "lattice"),
        default="shared_noise",
        help="sampled turns: tree ranked with the noise that the target samples with (shared_noise), deterministic tree "
        "(greedy_path) or hybrid sampled-tail tree (lattice)",
    )
    parser.add_argument("--tail-temperature", type=float, default=None, help="hybrid tree tail temperature factor")
    parser.add_argument(
        "--lm-head-bits",
        type=int,
        choices=(4, 8),
        default=None,
        help="drafter LM head: 4 = the source DFlash-2 drafter's INT4 copy, 8 = share the target's INT8 (default: 4 "
        "when the source drafter has the INT4 copy, otherwise 8)",
    )
    parser.add_argument(
        "--selector-top-k",
        type=int,
        default=None,
        help="candidates per depth (default: the drafter's trained candidate_k)",
    )
    parser.add_argument(
        "--draft-block",
        type=int,
        default=None,
        help="drafted block (default: tree budget + 1, capped at the trained block)",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--readme", type=Path, default=None, help="README.md to place in the package")
    args = parser.parse_args()
    if (args.drafter is None) == (not args.keep_source_drafter):
        parser.error("pass exactly one of --drafter and --keep-source-drafter")
    if args.keep_source_drafter:
        trained_only = {
            "--selector-top-k": args.selector_top_k,
            "--draft-block": args.draft_block,
            "--lm-head-bits": args.lm_head_bits,
        }
        if unused := [option for option, value in trained_only.items() if value is not None]:
            parser.error(f"--keep-source-drafter links the source drafter unchanged; remove {', '.join(unused)}")
    if not MIN_TREE_BUDGET <= args.tree_budget <= MAX_TREE_BUDGET:
        parser.error(f"--tree-budget must lie in [{MIN_TREE_BUDGET}, {MAX_TREE_BUDGET}]")
    args.out = reject_output_overlap(
        args.out,
        {"--source": args.source, "--drafter": args.drafter, "--target": args.target, "--readme": args.readme},
    )
    if args.out.exists() and any(args.out.iterdir()) and not (args.out / "genai_config.json").is_file():
        parser.error(f"--out {args.out} is not a model package; it would be replaced as a whole")
    if not args.keep_source_drafter:
        check_drafter(args.drafter, args.source)
        if args.lm_head_bits is None:
            args.lm_head_bits = default_lm_head_bits(args.source)
    staging = make_staging_dir(args.out)
    try:
        package, work = staging / "package", staging / "work"
        package.mkdir()
        work.mkdir()
        build(args, package, work)
        publish_staged_dir(package, args.out)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
