# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""The drafter of a Qwen4 package: what it shares with the target, and its replacement by another DFlash2 checkpoint."""

from __future__ import annotations

import dataclasses
import json
import re
from collections.abc import Callable
from pathlib import Path, PurePosixPath

import onnx
from tree_package import INT4_LM_HEAD, INT8_LM_HEAD, block_drafter, read_external

# The layers whose features a drafter reads: the mix that opens the next layer, or the mean of the residual branches.
OPENING_MIX, BRANCH_MEAN = "attn_mix", "hc_mean"


def target_name(package: Path) -> str:
    """The target graph of the base config."""
    return json.loads((package / "genai_config.json").read_text(encoding="utf-8"))["model"]["decoder"]["filename"]


def drafter_name(package: Path) -> str:
    """The drafter graph of the base config."""
    return block_drafter(json.loads((package / "genai_config.json").read_text(encoding="utf-8"))["model"])["filename"]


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


def check_drafter(drafter: Path, package: Path) -> None:
    """Rejects a checkpoint that was not trained on the features and vocabulary of the package's target."""
    config = json.loads((drafter / "config.json").read_text(encoding="utf-8"))
    dfl = config["dflash_config"]
    model = json.loads((package / "genai_config.json").read_text(encoding="utf-8"))["model"]
    taps, premix = target_feature_taps(onnx.load(package / target_name(package), load_external_data=False))
    features = OPENING_MIX if premix else BRANCH_MEAN
    expected = {
        "hidden_size": (config["hidden_size"], model["decoder"]["hidden_size"]),
        "vocab_size": (config["vocab_size"], model["vocab_size"]),
        "target_layer_ids": (list(dfl["target_layer_ids"]), taps),
        "is_causal": (bool(dfl.get("is_causal", config.get("is_causal", False))), premix),
        "feature_tap_mode": (dfl.get("feature_tap_mode", features), features),
    }
    problems = [f"{key} {got} (the target needs {want})" for key, (got, want) in expected.items() if got != want]
    if not config.get("sliding_window") or not config.get("use_sliding_window", True):
        problems.append("no sliding attention window")
    if problems:
        raise ValueError(f"the drafter {drafter} does not fit the target of {package}: {'; '.join(problems)}")


def shared_locations(package: Path, lm_head_bits: int) -> dict[str, dict]:
    """Locations (in the target's data file) of the tensors the drafter shares with the target: the embedding, and the
    INT8 LM head for a drafter without an INT4 one of its own."""
    names = {"model.embed_tokens.weight", "model.embed_tokens.weight.row_scales"}
    if lm_head_bits == 8:
        names.update(INT8_LM_HEAD)
    found = {}
    for graph in (target_name(package), drafter_name(package)):
        model = onnx.load(package / graph, load_external_data=False)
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
        raise ValueError(f"shared tensors not found in {package}: {sorted(missing)}")
    return found


def source_int4_lm_head(package: Path) -> dict[str, tuple[bytes, int, list[int]]]:
    """The INT4 copy of the target LM head that the package's DFlash-2 drafter has. Every drafter scores with the same
    frozen target LM head, and the INT4 GEMV is cheaper per draft than the target's INT8 one."""
    path = package / drafter_name(package)
    model = onnx.load(path, load_external_data=False)
    found = {t.name: t for t in model.graph.initializer if t.name in INT4_LM_HEAD}
    if set(found) != set(INT4_LM_HEAD):
        raise ValueError(f"{path} has no INT4 LM head ({INT4_LM_HEAD})")
    return {name: (read_external(t, path.parent), t.data_type, list(t.dims)) for name, t in found.items()}


def default_lm_head_bits(package: Path) -> int:
    """4 when the package's DFlash-2 drafter carries an INT4 copy of the LM head, otherwise 8 (share the target's)."""
    model = onnx.load(package / drafter_name(package), load_external_data=False)
    return 4 if set(INT4_LM_HEAD) <= {t.name for t in model.graph.initializer} else 8


def replace_drafter(
    source: Path, package: Path, config: dict, checkpoint: Path, quantize: Callable, top_k: int | None = None
) -> None:
    """Exports a DFlash2 checkpoint as the drafter of `package`, a copy or hard links of `source`, and updates its `config`.

    The drafts per step stay, because the target captures the state of that many rows. A checkpoint that was trained with a
    longer block drafts its first rows only, which do not depend on the others if it is causal within the block. `top_k`
    replaces the candidates per draft of the checkpoint.
    """
    import graph_builder as gb  # noqa: PLC0415

    section = config["model"]["dflash2"]
    filename = section["filename"]
    if filename != "dflash2.onnx" or "tree_budget" in section:
        raise ValueError("only the DFlash2 drafter of a package that verifies chains can be replaced")
    check_drafter(checkpoint, source)
    arch = gb.DFlashArchSpec.from_hf_dir(checkpoint)
    block = section["block_size"]
    if arch.block_size < block or (arch.block_size > block and not arch.is_causal):
        raise ValueError(f"a drafter for blocks of {arch.block_size} rows cannot draft blocks of {block}")
    arch = dataclasses.replace(
        arch, block_size=block, num_draft_tokens=block - 1, selector_top_k=top_k or arch.selector_top_k
    )
    lm_head_bits = default_lm_head_bits(source)
    shared = shared_locations(source, lm_head_bits)
    if own := sorted(name for name, tensor in shared.items() if tensor["location"] == f"{filename}.data"):
        raise ValueError(
            f"the drafter's data file holds {', '.join(own)}; use the package before its kernels were fused"
        )
    lm_head = source_int4_lm_head(source) if lm_head_bits == 4 else None
    rows = onnx.load(source / filename, load_external_data=False)
    positions = next(int(t.dims[0]) for t in rows.graph.initializer if t.name == "dflash2.cos_cache")
    for name in (filename, f"{filename}.data"):
        (package / name).unlink()
    gb.build_dflash2_from_hf(
        checkpoint, package, shared, quantize, max_position=positions, dflash_arch=arch, int4_lm_head=lm_head
    )
    section.update(
        num_hidden_layers=arch.num_hidden_layers,
        num_key_value_heads=arch.num_key_value_heads,
        head_size=arch.head_dim,
        selector_top_k=arch.selector_top_k,
        mask_token_id=arch.mask_token_id,
        sliding_window=arch.sliding_window,
    )
