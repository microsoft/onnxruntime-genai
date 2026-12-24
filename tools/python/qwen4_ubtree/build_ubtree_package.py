"""Builds the Qwen4-35B-A3B UBTree ONNX package (speculative tree verification) from a DFlash2 package.

  python build_ubtree_package.py --source /data/models/Qwen4-35B-A3B-ONNX/qmoe_int4_dflash2 \
      --out /data/models/Qwen4-35B-A3B-ONNX/qmoe_int4_ubtree --drafter <UBTree checkpoint> \
      --target /data/models/Qwen4-35B-A3B --tree-budget 7 --supertree-width 12

With ``--keep-source-drafter`` instead of ``--drafter`` the package verifies trees drafted by the source package's own
DFlash-2 drafter (``dflash2.onnx`` linked unchanged): its selector lattice has the same CP bigram form, so tree
verification needs no UBTree training.

The package keeps the target weights byte for byte (hard links) and changes

- ``model_int8kv.onnx``: the target graph with ``tree_parent_ids`` wired to every GatedDeltaNet, CausalConvWithState and
  QSA PackedSparseAttentionIndexer, and 8 compact capture rows (= verify rows) per step (make_tree_target.py);
- ``ubtree.onnx`` (+ ``ubtree.onnx.data``): the UBTree drafter: the DFlash-2 backbone (causal in block, INT4
  MatMulNBits prepacked in the SM80 layout) at block ``tree budget + 1`` (a causal block's first rows compute the same
  lattice as the trained block 16, and a tree of ``budget`` nodes never reaches deeper), and the UBTree selector
  lattice ``alpha_d * logit[cand] + lambda_d * (pred[prev] o proj(h_d)) . succ[cand]`` over the materialized factor
  tables; its LM head is the source DFlash-2 drafter's INT4 copy of the target LM head (``--lm-head-bits 8`` shares
  the target's INT8 one instead, the default when the source drafter has no INT4 copy);
- ``tree_qsa_constants.{txt,bin}``: the float32 QSA key norms and indexer rotary tables the runtime re-pools the index
  blocks of an accepted path with;
- ``weights_pool.txt``: also pools the LM head for the drafter session when it shares the target's;
- ``genai_config.json``: ``model.dflash2`` points at ``ubtree.onnx`` with the tree keys (``tree_budget``,
  ``supertree_width``, the drafted block, ``selector_top_k`` = K); every runtime profile serves one slot
  (``max_batch_size`` 1) with one slot's share of the KV blocks.

Run with the UBTree training environment (torch) and PYTHONPATH covering a checkout of
https://github.com/tianleiwu/ubtree (branch ``qwen4-ubtree``), its ``training`` folder and this folder's parent (for
qwen4/graph_builder.py); ``--keep-source-drafter`` needs only the last.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "qwen4"))

import make_tree_target  # noqa: E402
from package_paths import reject_output_overlap  # noqa: E402

REPLACED = {
    "model_int8kv.onnx",
    "dflash2.onnx",
    "dflash2.onnx.data",
    "genai_config.json",
    "weights_pool.txt",
    "README.md",
}


TREE_TARGET = "model_int8kv.onnx"
DEFAULT_SLOTS = 16  # engine.dynamic_batching.max_batch_size when the config leaves it out


def is_unpatched_target(relative: Path) -> bool:
    """Target graph variants (``model*.onnx``, ``target/model_s*.onnx``) other than the patched tree target: the
    runtime could select them (context tiers, MTP widths) and verify chains, so the package leaves them out."""
    name = relative.name
    if relative.suffix != ".onnx" or relative == Path(TREE_TARGET):
        return False
    return (len(relative.parts) == 1 and name.startswith("model")) or (
        relative.parts[0] == "target" and name.startswith("model_s")
    )


def reject_stale_targets(out: Path) -> None:
    """Refuses an output folder that holds target variants the package leaves out: the runtime could still select them."""
    stale = sorted(
        path.relative_to(out).as_posix() for path in out.rglob("*.onnx") if is_unpatched_target(path.relative_to(out))
    )
    if stale:
        raise SystemExit(
            f"--out {out} has target graphs that cannot verify trees; remove them first: {', '.join(stale)}"
        )


def link_unchanged(source: Path, out: Path) -> None:
    """Hard-links every unchanged asset (recursively, at its package-relative path) into ``out``."""
    for entry in sorted(source.rglob("*")):
        relative = entry.relative_to(source)
        if any(part.startswith(".") for part in relative.parts) or not entry.is_file():
            continue
        if (len(relative.parts) == 1 and entry.name in REPLACED) or is_unpatched_target(relative):
            continue
        target = out / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            target.unlink()
        os.link(entry, target)


def write_tree_target(source: Path, out: Path, capacity: int) -> onnx.ModelProto:
    model = onnx.load(source / TREE_TARGET, load_external_data=False)
    for graph_input in model.graph.input:
        if graph_input.name.endswith((".index_key", ".index_buffer")):
            if graph_input.type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
                raise ValueError(f"{graph_input.name}: tree verification re-pools float32 QSA index caches only")
    counts = make_tree_target.patch(model)
    old = make_tree_target.set_capture_capacity(model, capacity)
    onnx.save(model, out / TREE_TARGET)
    print(f"tree target: {dict(counts)}, capture rows {old} -> {capacity}")
    return model


def read_external(tensor: onnx.TensorProto, folder: Path) -> bytes:
    """The external data of ``tensor``, which must be a range of a file inside ``folder`` (symlinks resolved)."""
    ext = {e.key: e.value for e in tensor.external_data}
    root = folder.resolve()
    path = (root / ext.get("location", "")).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError(f"{tensor.name}: external data {ext.get('location')!r} must be a file inside {root}")
    size = path.stat().st_size
    offset = int(ext.get("offset", 0))
    length = int(ext["length"]) if "length" in ext else size - offset
    if offset < 0 or length < 0 or offset + length > size:
        raise ValueError(f"{tensor.name}: external data [{offset}, {offset + length}) exceeds {path} ({size} bytes)")
    with open(path, "rb") as handle:
        handle.seek(offset)
        return handle.read(length)


def float32_initializer(tensor: onnx.TensorProto, folder: Path) -> np.ndarray:
    """A FLOAT, FLOAT16 or BFLOAT16 initializer (inline or external data) as float32."""
    kinds = {
        onnx.TensorProto.FLOAT: np.float32,
        onnx.TensorProto.FLOAT16: np.float16,
        onnx.TensorProto.BFLOAT16: np.uint16,
    }
    if tensor.data_type not in kinds:
        raise ValueError(f"{tensor.name}: expected a float32, float16 or bfloat16 tensor")
    dtype = kinds[tensor.data_type]
    count = int(np.prod(tensor.dims, dtype=np.int64))
    if tensor.data_location == onnx.TensorProto.EXTERNAL:
        values = np.frombuffer(read_external(tensor, folder), dtype=dtype)
    elif tensor.raw_data:
        values = np.frombuffer(tensor.raw_data, dtype=dtype)
    elif tensor.data_type == onnx.TensorProto.FLOAT:
        values = np.asarray(tensor.float_data, dtype=np.float32)
    else:  # float16 / bfloat16 bit patterns stored in int32_data
        values = np.asarray(tensor.int32_data, dtype=np.uint32).astype(np.uint16).view(dtype)
    if values.size != count:
        raise ValueError(f"{tensor.name}: {values.size} values, expected {count}")
    if tensor.data_type == onnx.TensorProto.BFLOAT16:
        values = (values.astype(np.uint32) << 16).view(np.float32)
    return values.astype(np.float32).reshape(tuple(tensor.dims))


def write_qsa_constants(source: Path, out: Path, target: onnx.ModelProto) -> None:
    inits = {t.name: t for t in target.graph.initializer}
    norms: dict[int, np.ndarray] = {}
    epsilon = None
    for node in target.graph.node:
        if node.op_type != "PackedSparseAttentionIndexer":
            continue
        layer = int(node.name.split("layers.")[1].split("/")[0])
        norms[layer] = float32_initializer(inits[node.input[3]], source).reshape(128)
        epsilon = next(helper.get_attribute_value(a) for a in node.attribute if a.name == "epsilon")
        cos_name, sin_name = node.input[4], node.input[5]
    if not norms:
        raise ValueError("target has no PackedSparseAttentionIndexer")
    # The source exporter may store the norms and rotary tables in bfloat16; float32 holds them exactly.
    tables = [float32_initializer(inits[name], source) for name in (cos_name, sin_name)]
    lines = [
        "qwen4_tree_qsa_consts 1",
        "file tree_qsa_constants.bin",
        f"epsilon {epsilon:.9g}",
        f"width {tables[0].shape[1]}",
        f"rows {tables[0].shape[0]}",
    ]
    with open(out / "tree_qsa_constants.bin", "wb") as handle:
        offset = 0
        for layer in sorted(norms):
            handle.write(norms[layer].tobytes())
            lines.append(f"knorm {layer} {offset}")
            offset += norms[layer].nbytes
        for label, table in zip(("cos", "sin"), tables, strict=True):
            handle.write(np.ascontiguousarray(table).tobytes())
            lines.append(f"{label} {offset}")
            offset += table.nbytes
    (out / "tree_qsa_constants.txt").write_text("\n".join(lines) + "\n")
    print(f"QSA constants: {len(norms)} key norms, rotary {tables[0].shape}")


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
    taps, premix = target_feature_taps(onnx.load(source / TREE_TARGET, load_external_data=False))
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


def converted_drafter(
    drafter: Path, target: Path, workdir: Path, device: str, block: int | None = None, top_k: int | None = None
) -> tuple[Path, np.ndarray, np.ndarray]:
    """A DFlash-2-layout copy of the UBTree drafter: materialized factor tables as the selector codebooks.

    ``block`` truncates the drafted block: the drafter attends causally within its block, so the first ``block`` rows
    of a longer block compute the same lattice, and a tree of ``block - 1`` nodes never needs a deeper depth.
    ``top_k`` overrides the candidates per depth (the trained ``candidate_k`` by default).
    """
    import torch  # noqa: PLC0415

    # From the UBTree training repository (see the module docstring).
    from qwen4.eval.replay_eval import load_draft  # noqa: PLC0415
    from safetensors import safe_open  # noqa: PLC0415
    from safetensors.torch import save_file  # noqa: PLC0415

    config = json.loads((drafter / "config.json").read_text())
    dfl = config["dflash_config"]
    selector = dfl["bigram_selector"]
    draft = load_draft(str(drafter), torch.device(device))
    index = json.loads((target / "model.safetensors.index.json").read_text())
    key = next(k for k in index["weight_map"] if k.endswith("language_model.embed_tokens.weight"))
    with safe_open(target / index["weight_map"][key], "pt") as handle:
        embedding = handle.get_tensor(key).to(device, torch.bfloat16)
    with torch.no_grad():
        draft.bigram_selector.materialize_factor_cache(embedding)
        factorizer = draft.bigram_selector.tied_token_factorizer
        predecessor, successor = (
            cache.to(torch.bfloat16).cpu().contiguous()
            for cache in (factorizer._predecessor_cache, factorizer._successor_cache)
        )
        alpha, lam = (t.float().cpu().numpy() for t in draft.bigram_selector.depth_scale_values())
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


def shared_locations(source: Path) -> dict[str, dict]:
    """Locations (in the target's data file) of the tensors the drafter shares with the target."""
    names = {
        "model.embed_tokens.weight",
        "model.embed_tokens.weight.row_scales",
        "lm_head.weight_t.qweight",
        "lm_head.weight_t.scales",
    }
    found = {}
    for graph in ("model_int8kv.onnx", "dflash2.onnx"):
        model = onnx.load(source / graph, load_external_data=False)
        for tensor in model.graph.initializer:
            if tensor.name in names and tensor.name not in found and tensor.external_data:
                ext = {e.key: e.value for e in tensor.external_data}
                found[tensor.name] = {
                    "location": ext["location"],
                    "offset": int(ext["offset"]),
                    "length": int(ext["length"]),
                    "dtype": tensor.data_type,
                    "dims": list(tensor.dims),
                }
    missing = names - set(found)
    if missing:
        raise ValueError(f"shared tensors not found in {source}: {sorted(missing)}")
    return found


def add_depth_scales(model: onnx.ModelProto, alpha: np.ndarray, lam: np.ndarray, block: int) -> None:
    """draft_scores = alpha_d * unary + lambda_d * pair (the DFlash-2 graph adds them unscaled)."""
    graph = model.graph
    node = next(n for n in graph.node if n.name == "/dflash2/selector/scores")
    pair, unary = node.input
    depths = block - 1
    alpha, lam = alpha[:depths], lam[:depths]
    graph.initializer.extend(
        [
            numpy_helper.from_array(alpha.astype(np.float32).reshape(1, depths, 1, 1), "ubtree.depth_alpha"),
            numpy_helper.from_array(lam.astype(np.float32).reshape(1, depths, 1, 1), "ubtree.depth_lambda"),
        ]
    )
    index = list(graph.node).index(node)
    graph.node.insert(
        index,
        helper.make_node("Mul", [unary, "ubtree.depth_alpha"], ["/ubtree/unary_scaled"], name="/ubtree/unary_scale"),
    )
    graph.node.insert(
        index + 1,
        helper.make_node("Mul", [pair, "ubtree.depth_lambda"], ["/ubtree/pair_scaled"], name="/ubtree/pair_scale"),
    )
    node.input[0] = "/ubtree/pair_scaled"
    node.input[1] = "/ubtree/unary_scaled"


def use_source_int4_lm_head(model: onnx.ModelProto, source: Path, out: Path) -> None:
    """Points the drafter's LM head at the source DFlash-2 drafter's INT4 copy of the target LM head (appended to
    ubtree.onnx.data): the UBTree drafter scores with the same frozen target LM head, and the INT4 GEMV is cheaper
    per draft than the target's INT8 one."""
    names = INT4_LM_HEAD
    src = onnx.load(source / "dflash2.onnx", load_external_data=False)
    found = {t.name: t for t in src.graph.initializer if t.name in names}
    if set(found) != set(names):
        raise ValueError(f"{source / 'dflash2.onnx'} has no INT4 LM head ({names})")
    node = next(n for n in model.graph.node if n.name == "/lm_head/MatMul")
    old_inputs = set(node.input[1:3])
    data = out / "ubtree.onnx.data"
    with open(data, "ab") as sink:
        for name in names:
            tensor = found[name]
            payload = read_external(tensor, source)
            sink.write(b"\0" * (-sink.tell() % 4096))
            offset = sink.tell()
            sink.write(payload)
            copy = onnx.TensorProto()
            copy.CopyFrom(tensor)
            del copy.external_data[:]
            for key, value in (
                ("location", "ubtree.onnx.data"),
                ("offset", str(offset)),
                ("length", str(len(payload))),
            ):
                entry = copy.external_data.add()
                entry.key, entry.value = key, value
            model.graph.initializer.append(copy)
    node.input[1], node.input[2] = names
    for attr in node.attribute:
        if attr.name == "bits":
            attr.i = 4
    keep = [t for t in model.graph.initializer if t.name not in old_inputs]
    del model.graph.initializer[:]
    model.graph.initializer.extend(keep)


INT4_LM_HEAD = ("dflash2.lm_head.int4.qweight", "dflash2.lm_head.int4.scales")


def default_lm_head_bits(source: Path) -> int:
    """4 when the source DFlash-2 drafter carries an INT4 copy of the LM head, otherwise 8 (share the target's)."""
    model = onnx.load(source / "dflash2.onnx", load_external_data=False)
    return 4 if set(INT4_LM_HEAD) <= {t.name for t in model.graph.initializer} else 8


def write_drafter(
    source: Path, out: Path, converted: Path, alpha: np.ndarray, lam: np.ndarray, lm_head_bits: int = 4
) -> dict:
    import build_package  # noqa: PLC0415
    import graph_builder as gb  # noqa: PLC0415

    arch = gb.DFlashArchSpec.from_hf_dir(converted)
    rows = onnx.load(source / "dflash2.onnx", load_external_data=False)
    draft_rows = next(int(t.dims[0]) for t in rows.graph.initializer if t.name == "dflash2.cos_cache")
    with tempfile.TemporaryDirectory(dir=out) as staging_dir:
        staging = Path(staging_dir)
        gb.build_dflash2_from_hf(
            converted,
            staging,
            shared_locations(source),
            build_package.fast_quant_prepack_batch,
            max_position=draft_rows,
            dflash_arch=arch,
        )
        model = onnx.load(staging / "dflash2.onnx", load_external_data=False)
        add_depth_scales(model, alpha, lam, arch.block_size)
        for tensor in model.graph.initializer:
            for entry in tensor.external_data:
                if entry.key == "location" and entry.value == "dflash2.onnx.data":
                    entry.value = "ubtree.onnx.data"
        shutil.move(str(staging / "dflash2.onnx.data"), out / "ubtree.onnx.data")
        if lm_head_bits == 4:
            use_source_int4_lm_head(model, source, out)
        onnx.save(model, out / "ubtree.onnx")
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
    for name in ("dflash2.onnx", "dflash2.onnx.data"):
        target = out / name
        if target.exists():
            target.unlink()
        os.link(source / name, target)
    dflash = json.loads((source / "genai_config.json").read_text())["model"]["dflash2"]
    if tree_budget > int(dflash["num_draft_tokens"]) * int(dflash["selector_top_k"]):
        raise ValueError(f"tree budget {tree_budget} exceeds the drafter's lattice")
    print(f"drafter: source dflash2.onnx, block {dflash['block_size']}, K {dflash['selector_top_k']}")
    return {"filename": "dflash2.onnx"}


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


def reserved_drafter_blocks(model: dict, batching: dict) -> int:
    """The part of ``num_blocks`` the runtime sets aside for the drafter (``ResolveQwen4DflashReservedBlocks``): one KV
    ring per slot and per retained prefix snapshot, and the embedding staging, in target blocks."""
    dflash, decoder = model["dflash2"], model["decoder"]
    slots = batching.get("max_batch_size", DEFAULT_SLOTS)
    snapshots = 0
    if batching.get("prefix_caching", "sliding_window" not in decoder):
        snapshots = min(batching.get("dflash2_max_snapshots", 1), batching.get("max_snapshots", slots), slots)
    page, draft_block = 128, dflash.get("block_size", 8)
    ring_pages = -(-(dflash.get("sliding_window", 2048) + 2 * draft_block) // page) + 1
    layer_bytes = 2 * 2 * dflash.get("num_key_value_heads", 8) * dflash.get("head_size", 128)  # bfloat16 K and V
    ring_bytes = ring_pages * page * dflash.get("num_hidden_layers", 5) * layer_bytes
    staging_bytes = 3 * 2 * slots * draft_block * decoder.get("hidden_size", 2560)
    # Every fourth target layer has a KV cache: 16-bit K and V, and a 128-channel float32 index key.
    kv_layers = decoder.get("num_hidden_layers", 48) // 4 or 12
    token_bytes = 2 * 2 * decoder.get("num_key_value_heads", 2) * decoder.get("head_size", 256) + 4 * 128
    block_bytes = batching.get("block_size", 256) * kv_layers * token_bytes
    return -(-((slots + snapshots) * ring_bytes + staging_bytes) // block_bytes)


def serve_one_slot(config: dict, source: dict) -> None:
    """Tree verification serves one request slot, which owns every KV block. Cuts the pools of ``config`` to one slot of
    the ``source`` config: the slot keeps the context, and the QSA indexer the selection, that it had there."""
    source_base = source.get("engine", {}).get("dynamic_batching", {})
    base = config.get("engine", {}).get("dynamic_batching", {})

    def one_slot(batching: dict) -> int:
        slots = batching.get("max_batch_size", DEFAULT_SLOTS)
        target_blocks = (batching["num_blocks"] - reserved_drafter_blocks(source["model"], batching)) // slots
        if target_blocks < 1:
            raise ValueError(f"num_blocks {batching['num_blocks']} leaves no target block for each of {slots} slots")
        return target_blocks + reserved_drafter_blocks(config["model"], {**batching, "max_batch_size": 1})

    if base:
        if base.get("num_blocks"):
            base["num_blocks"] = one_slot(source_base)
        base["max_batch_size"] = 1
    for profile in config.get("runtime_profiles", []):
        batching = profile.get("overlay", {}).get("engine", {}).get("dynamic_batching")
        if not batching:
            continue
        effective = {**source_base, **batching}
        slots = effective.get("max_batch_size", DEFAULT_SLOTS)
        if batching.get("num_blocks"):
            batching["num_blocks"] = one_slot(effective)
            if slots > 1:
                # A batch may have traded context for slots: give the one slot the base context where the profile's
                # own budget holds it.
                floor = min(base.get("num_blocks") or 0, effective["num_blocks"])
                batching["num_blocks"] = max(batching["num_blocks"], floor)
        if not base or "max_batch_size" in batching:
            batching["max_batch_size"] = 1


def write_config(source: Path, out: Path, drafter: dict, args: argparse.Namespace) -> None:
    config = json.loads((source / "genai_config.json").read_text())
    source_config = copy.deepcopy(config)
    dflash = config["model"]["dflash2"]
    dflash.update(drafter)
    dflash["tree_budget"] = args.tree_budget
    dflash["supertree_width"] = args.supertree_width
    dflash["tree_depth_bonus"] = 0.0
    # Sampled turns verify a deterministic tree by sampling the target and following the matching child: at these
    # budgets it accepts at least as much as the hybrid (sampled-tail) tree (paired TF-EAL at T=1).
    dflash["sampled_proposal"] = args.sampled_proposal
    dflash.pop("independent_sampling", None)  # the legacy alias of a proposal that trees do not support
    # Only the patched tree target can verify trees: every profile runs it, without KV hot-cache streaming (tree
    # verification does not support it).
    decoder = config["model"]["decoder"]
    decoder["filename"] = TREE_TARGET
    decoder.setdefault("session_options", {})["ep.cuda.dsa_kv_hot_cache_tokens"] = "0"
    for profile in config.get("runtime_profiles", []):
        overlay_decoder = profile.get("overlay", {}).get("model", {}).get("decoder")
        if overlay_decoder is None:
            continue
        if "filename" in overlay_decoder:
            overlay_decoder["filename"] = TREE_TARGET
        overlay_decoder.get("session_options", {}).pop("ep.cuda.dsa_kv_hot_cache_tokens", None)
    if args.tail_temperature is not None:
        dflash["tree_tail_temperature"] = args.tail_temperature
    config.setdefault("speculative", {})["max_draft_tokens"] = args.tree_budget
    serve_one_slot(config, source_config)
    (out / "genai_config.json").write_text(json.dumps(config, indent=2) + "\n")


def write_recipe(args: argparse.Namespace) -> None:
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
    (args.out / "build_recipe.json").write_text(json.dumps(recipe, indent=1) + "\n")
    for name in ("build_ubtree_package.py", "make_tree_target.py"):
        shutil.copy(here / name, args.out / f"{name}.txt")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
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
        choices=("greedy_path", "lattice"),
        default="greedy_path",
        help="sampled turns: deterministic tree (greedy_path) or hybrid sampled-tail tree (lattice)",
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
    if not make_tree_target.MIN_TREE_BUDGET <= args.tree_budget <= make_tree_target.MAX_TREE_BUDGET:
        parser.error(
            f"--tree-budget must lie in [{make_tree_target.MIN_TREE_BUDGET}, {make_tree_target.MAX_TREE_BUDGET}]"
        )
    args.out = reject_output_overlap(
        args.out, {"--source": args.source, "--drafter": args.drafter, "--target": args.target}
    )
    reject_stale_targets(args.out)
    if not args.keep_source_drafter:
        check_drafter(args.drafter, args.source)
        if args.lm_head_bits is None:
            args.lm_head_bits = default_lm_head_bits(args.source)
    args.out.mkdir(parents=True, exist_ok=True)
    link_unchanged(args.source, args.out)
    target = write_tree_target(args.source, args.out, args.tree_budget + 1)
    write_qsa_constants(args.source, args.out, target)
    if args.keep_source_drafter:
        drafter = keep_source_drafter(args.source, args.out, args.tree_budget)
        write_weights_pool(args.source, args.out, share_lm_head=False)
        write_config(args.source, args.out, drafter, args)
        if args.readme is not None:
            shutil.copy(args.readme, args.out / "README.md")
        write_recipe(args)
        print(f"wrote {args.out}")
        return
    with tempfile.TemporaryDirectory(dir=args.out) as work:
        trained = json.loads((args.drafter / "config.json").read_text())
        trained_block = int(trained["dflash_config"].get("block_size", trained.get("block_size", 8)))
        block = args.draft_block or min(args.tree_budget + 1, trained_block)
        if block - 1 < args.tree_budget:
            print(f"note: draft block {block} limits tree depth to {block - 1} (budget {args.tree_budget})")
        converted, alpha, lam = converted_drafter(
            args.drafter, args.target, Path(work), args.device, block, args.selector_top_k
        )
        drafter = write_drafter(args.source, args.out, converted, alpha, lam, args.lm_head_bits)
    write_weights_pool(args.source, args.out, share_lm_head=args.lm_head_bits == 8)
    write_config(args.source, args.out, drafter, args)
    if args.readme is not None:
        shutil.copy(args.readme, args.out / "README.md")
    write_recipe(args)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
