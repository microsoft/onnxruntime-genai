# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""What a Qwen4 package needs besides a tree-capable target graph to verify speculative trees (UBTree).

`build_package.py --tree-budget` finishes a package whose graphs the exporter emitted for trees with it;
`qwen4_ubtree/build_ubtree_package.py` builds a tree package from a chain package with the same parts:

- `tree_qsa_constants.{txt,bin}`: the float32 QSA key norms and indexer rotary tables the runtime re-pools the index
  blocks of an accepted path with;
- the tree keys of `model.dflash2`, and one request slot in the base config and in every runtime profile.
"""

from __future__ import annotations

import copy
import json
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
import onnx
from onnx import helper, numpy_helper

MODEL_BUILDER_DIR = Path(__file__).resolve().parents[3] / "src" / "python" / "py" / "models"
if str(MODEL_BUILDER_DIR) not in sys.path:
    sys.path.append(str(MODEL_BUILDER_DIR))
from loaders.component import ComponentModelLoader  # noqa: E402

# The row parents a tree-capable target takes, and the flattened positions its QSA indexers read next to them.
TREE_INPUT = "tree_parent_ids"
TREE_POSITIONS = "tree.position_ids_flat"
# The LM head of a target gets the last rows of this output, one per verify row.
HIDDEN_STATES = "hidden_states"
# The LM head a drafter scores with: the target's INT8 one, or its own INT4 copy.
INT8_LM_HEAD = ("lm_head.weight_t.qweight", "lm_head.weight_t.scales")
INT4_LM_HEAD = ("dflash2.lm_head.int4.qweight", "dflash2.lm_head.int4.scales")
# The folded SpeculativePrefixCommit serves 3..8 verify rows, so a tree has 2..7 nodes besides its root.
MIN_TREE_BUDGET, MAX_TREE_BUDGET = 2, 7
QSA_CONSTANTS = "tree_qsa_constants"
KV_HOT_CACHE_TOKENS = "ep.cuda.dsa_kv_hot_cache_tokens"
DEFAULT_SLOTS = 16  # engine.dynamic_batching.max_batch_size when the config leaves it out


def tree_rows(target: onnx.ModelProto) -> int | None:
    """The rows of a tree step that `target` verifies and captures; None when it only verifies chains."""
    if not any(value.name == TREE_INPUT for value in target.graph.input):
        return None
    rows = {
        attribute.i
        for node in target.graph.node
        for attribute in node.attribute
        if (node.op_type, attribute.name) == ("SpeculativePrefixCommit", "head_rows")
        or (attribute.name == "state_update_capacity" and attribute.i > 0)
    }
    # The runtime binds one next token per verify row, also for a prompt chunk that is longer.
    initializers = {tensor.name: tensor for tensor in target.graph.initializer}
    rows |= {
        -int(numpy_helper.to_array(initializers[node.input[1]]).item())
        for node in target.graph.node
        if node.op_type == "Slice" and node.input[0] == HIDDEN_STATES
    }
    if len(rows) != 1:
        raise ValueError(
            "a tree target captures and scores every row it verifies, but its row counts are "
            f"{', '.join(map(str, sorted(rows)))}"
        )
    return rows.pop()


# ---- QSA constants --------------------------------------------------------------------------------------------------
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


@dataclass(frozen=True)
class QsaConstants:
    """What the QSA indexers of a target pool index blocks with: a key norm per layer, one epsilon and one pair of rotary
    tables."""

    norms: dict[int, np.ndarray]
    epsilon: float
    cos: np.ndarray
    sin: np.ndarray

    def serves(self, other: QsaConstants) -> bool:
        """Whether a target with the constants ``other`` can use these: they are equal, up to rotary rows that it lacks."""
        return (
            self.epsilon == other.epsilon
            and self.norms.keys() == other.norms.keys()
            and all(np.array_equal(self.norms[layer], norm) for layer, norm in other.norms.items())
            and all(
                np.array_equal(table[: len(needed)], needed)
                for table, needed in ((self.cos, other.cos), (self.sin, other.sin))
            )
        )


def read_qsa_constants(target: onnx.ModelProto, folder: Path) -> QsaConstants:
    """The constants of the QSA indexers of ``target``, whose external data is in ``folder``.

    The runtime pools the blocks of every layer with one epsilon and one pair of rotary tables, so the layers must agree on
    them; only the key norms are per layer.
    """
    initializers = {tensor.name: tensor for tensor in target.graph.initializer}
    arrays: dict[str, np.ndarray] = {}

    def array(name: str) -> np.ndarray:
        if name not in arrays:
            # The source exporter may store the norms and rotary tables in bfloat16; float32 holds them exactly.
            arrays[name] = float32_initializer(initializers[name], folder)
        return arrays[name]

    norms: dict[int, np.ndarray] = {}
    shared: tuple[int, float, str, str] | None = None
    for node in target.graph.node:
        if node.op_type != "PackedSparseAttentionIndexer":
            continue
        layer = int(node.name.split("layers.")[1].split("/")[0])
        norms[layer] = array(node.input[3]).reshape(128)
        epsilon = next(helper.get_attribute_value(a) for a in node.attribute if a.name == "epsilon")
        cos, sin = node.input[4], node.input[5]
        if shared is None:
            shared = (layer, epsilon, cos, sin)
            continue
        first, first_epsilon, first_cos, first_sin = shared
        if epsilon != first_epsilon:
            raise ValueError(
                f"the QSA indexers of layers {first} and {layer} use different epsilons ({first_epsilon} and {epsilon}); "
                "tree verification pools the index blocks of every layer with one"
            )
        for label, name, first_name in (("cos", cos, first_cos), ("sin", sin, first_sin)):
            if name != first_name and not np.array_equal(array(name), array(first_name)):
                raise ValueError(
                    f"the QSA indexers of layers {first} and {layer} use different rotary {label} tables; tree "
                    "verification rotates the index blocks of every layer with one"
                )
    if shared is None:
        raise ValueError("target has no PackedSparseAttentionIndexer")
    _, epsilon, cos, sin = shared
    return QsaConstants(norms, epsilon, array(cos), array(sin))


def write_qsa_constants(source: Path, out: Path, target: onnx.ModelProto) -> None:
    """Writes the constants of the QSA indexers of ``target``, whose external data is in ``source``, to ``out``."""
    constants = read_qsa_constants(target, source)
    lines = [
        "qwen4_tree_qsa_consts 1",
        f"file {QSA_CONSTANTS}.bin",
        f"epsilon {constants.epsilon:.9g}",
        f"width {constants.cos.shape[1]}",
        f"rows {constants.cos.shape[0]}",
    ]
    with open(out / f"{QSA_CONSTANTS}.bin", "wb") as handle:
        offset = 0
        for layer, norm in sorted(constants.norms.items()):
            handle.write(norm.tobytes())
            lines.append(f"knorm {layer} {offset}")
            offset += norm.nbytes
        for label, table in (("cos", constants.cos), ("sin", constants.sin)):
            handle.write(np.ascontiguousarray(table).tobytes())
            lines.append(f"{label} {offset}")
            offset += table.nbytes
    (out / f"{QSA_CONSTANTS}.txt").write_text("\n".join(lines) + "\n")
    print(f"QSA constants: {len(constants.norms)} key norms, rotary {constants.cos.shape}")


# ---- genai_config.json ----------------------------------------------------------------------------------------------
def block_drafter(model: dict) -> dict:
    """The block drafter section of a ``model`` section, under either of its names."""
    names = [name for name in ("dflash2", "ubtree") if name in model]
    if len(names) != 1:
        raise ValueError(f"the package needs one model.dflash2 (or model.ubtree) drafter, found {names}")
    return model[names[0]]


def reserved_drafter_blocks(model: dict, batching: dict) -> int:
    """The part of ``num_blocks`` the runtime sets aside for the drafter (``ResolveQwen4DflashReservedBlocks``): one KV
    ring per slot and per retained prefix snapshot, and the embedding staging, in target blocks."""
    dflash, decoder = block_drafter(model), model["decoder"]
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
    model = config["model"]
    # The settings that choose the slots of a config without engine.dynamic_batching.
    for section in (model.get("qwen4_graph", {}), model.get("qwen38_graph", {})):
        if "max_batch_size" in section:
            section["max_batch_size"] = 1
    if "batch_size" in config.get("search", {}):
        config["search"]["batch_size"] = 1

    source_base = source.get("engine", {}).get("dynamic_batching", {})
    base = config.get("engine", {}).get("dynamic_batching", {})

    def one_slot(batching: dict) -> int:
        slots = batching.get("max_batch_size", DEFAULT_SLOTS)
        target_blocks = (batching["num_blocks"] - reserved_drafter_blocks(source["model"], batching)) // slots
        if target_blocks < 1:
            raise ValueError(f"num_blocks {batching['num_blocks']} leaves no target block for each of {slots} slots")
        return target_blocks + reserved_drafter_blocks(model, {**batching, "max_batch_size": 1})

    if base:
        if base.get("num_blocks"):
            base["num_blocks"] = one_slot(source_base)
        base["max_batch_size"] = 1
    for profile in config.get("runtime_profiles", []):
        batching = profile.get("overlay", {}).get("engine", {}).get("dynamic_batching")
        if not batching:
            continue
        if not base:
            raise ValueError(
                f"runtime profile {profile.get('id')!r} overlays engine.dynamic_batching, which the base config lacks: "
                "the runtime rejects the profile"
            )
        # What the profile ran with in the source, inherited settings included.
        effective = {**source_base, **batching}
        if effective.get("num_blocks"):
            blocks = one_slot(effective)
            if effective.get("max_batch_size", DEFAULT_SLOTS) > 1:
                # A batch may have traded context for slots: give the one slot the base context where the profile's
                # own budget holds it.
                blocks = max(blocks, min(base.get("num_blocks") or 0, effective["num_blocks"]))
            if "num_blocks" in batching or blocks != base.get("num_blocks"):
                batching["num_blocks"] = blocks
        if "max_batch_size" in batching:
            batching["max_batch_size"] = 1


def configure_tree(
    config: dict,
    *,
    tree_budget: int,
    supertree_width: int,
    sampled_proposal: str = "shared_noise",
    tail_temperature: float | None = None,
    drafter: dict | None = None,
) -> None:
    """Turns the config of a chain package into the one of its tree package: the tree keys of the drafter (updated with
    ``drafter``, which every profile runs), one request slot, and no KV hot-cache streaming."""
    source = copy.deepcopy(config)
    dflash = block_drafter(config["model"])
    dflash.update(drafter or {})
    dflash["tree_budget"] = tree_budget
    dflash["supertree_width"] = supertree_width
    dflash["tree_depth_bonus"] = 0.0
    # Sampled turns verify a deterministic tree by sampling the target and following the matching child: at these
    # budgets it accepts at least as much as the hybrid (sampled-tail) tree (paired TF-EAL at T=1).
    dflash["sampled_proposal"] = sampled_proposal
    dflash.pop("independent_sampling", None)  # the legacy alias of a proposal that trees do not support
    if tail_temperature is not None:
        dflash["tree_tail_temperature"] = tail_temperature
    # Tree verification moves resident QSA KV rows; it does not support KV hot-cache streaming.
    decoder = config["model"]["decoder"]
    decoder.setdefault("session_options", {})[KV_HOT_CACHE_TOKENS] = "0"
    for profile in config.get("runtime_profiles", []):
        overlay = profile.get("overlay", {}).get("model", {})
        options = overlay.get("decoder", {}).get("session_options", {})
        if KV_HOT_CACHE_TOKENS in options:
            options[KV_HOT_CACHE_TOKENS] = "0"  # not removed: the runtime rejects a profile that overlays nothing
        # A profile can name another drafter graph, under either name of the section; the package has one.
        for name in ("dflash2", "ubtree"):
            if "filename" in overlay.get(name, {}):
                overlay[name]["filename"] = dflash["filename"]
    config.setdefault("speculative", {})["max_draft_tokens"] = tree_budget
    serve_one_slot(config, source)


# ---- packages -------------------------------------------------------------------------------------------------------
def external_data_files(package: Path, name: str, graph: onnx.ModelProto) -> set[str]:
    """The files of ``package`` that ``graph``, stored there as ``name``, keeps its external data in. They must be in its
    folder and have every byte that it refers to."""
    loader = ComponentModelLoader(package / name, name)
    files = loader.external_data_files(list(loader.iter_external_tensors(graph)))
    return {(PurePosixPath(name).parent / location).as_posix() for location, _ in files}


def target_variants(package: Path, decoder: str) -> list[str]:
    """The graphs of ``package`` that the runtime can run instead of the configured ``decoder``, for a context tier or a
    draft count (``ResolveQwen4TargetGraphFilename``)."""
    tiers = ("2k", "8k", "16k", "32k", "64k", "128k", "256k", "512k", "1m", "dynamic_ctx")
    widths = ("s2", "s3", "s4")
    folder = PurePosixPath(decoder).parent
    names = [folder / f"model_{suffix}.onnx" for suffix in (*tiers, *widths)]
    names += [PurePosixPath("target") / f"model_{suffix}.onnx" for suffix in widths]
    return [name.as_posix() for name in names if name.as_posix() != decoder and (package / name).is_file()]


def check_tree_package(package: Path) -> None:
    """Rejects a package that the runtime cannot load or would verify trees wrongly with: a config or a runtime profile that
    names a graph the package lacks, a graph whose weight files lack bytes it refers to, or a target, named or selectable
    instead of a named one, that cannot verify the trees of the drafter or pools its index blocks with other constants than
    the ones in the package."""
    config = json.loads((package / "genai_config.json").read_text())
    budget = block_drafter(config["model"])["tree_budget"]
    views = [("the base config", config["model"])]
    views += [
        (f"runtime profile {profile.get('id')!r}", profile.get("overlay", {}).get("model", {}))
        for profile in config.get("runtime_profiles", [])
    ]
    graphs: dict[str, onnx.ModelProto] = {}
    targets: dict[str, str] = {}  # with what selects them
    for label, model in views:
        for section in ("decoder", "dflash2", "ubtree", "embedding"):
            name = model.get(section, {}).get("filename")
            if not name:
                continue
            if not (package / name).is_file():
                raise ValueError(f"{label} selects model.{section}.filename {name!r}, which the package does not have")
            selected = {name: f"{label} selects"}
            if section == "decoder":
                selected |= dict.fromkeys(target_variants(package, name), f"the runtime can replace {name!r} by")
                targets = {**selected, **targets}
            for graph in selected.keys() - graphs.keys():
                graphs[graph] = onnx.load(package / graph, load_external_data=False)
                external_data_files(package, graph, graphs[graph])
    base = config["model"]["decoder"]["filename"]
    constants = None
    for name, selected_by in targets.items():
        rows = tree_rows(graphs[name])
        if rows is None or rows <= budget:
            raise ValueError(f"{selected_by} {name!r}, which cannot verify a tree of {budget} drafts")
        check_index_caches(graphs[name])
        if name == base:
            continue
        if constants is None:
            constants = read_qsa_constants(graphs[base], (package / base).parent)
        if not constants.serves(read_qsa_constants(graphs[name], (package / name).parent)):
            raise ValueError(
                f"{selected_by} {name!r}, whose QSA indexers use other key norms, rotary tables or another epsilon than "
                f"those of {base!r}; {QSA_CONSTANTS} has one set for all targets of the package"
            )
    for suffix in ("txt", "bin"):
        if not (package / f"{QSA_CONSTANTS}.{suffix}").is_file():
            raise ValueError(f"the package lacks {QSA_CONSTANTS}.{suffix}")


def finish_tree_package(package: Path, tree_budget: int) -> None:
    """Completes a package whose targets the exporter emitted for trees of ``tree_budget`` drafts, which its own DFlash2
    drafter proposes."""
    path = package / "genai_config.json"
    config = json.loads(path.read_text())
    name = config["model"]["decoder"]["filename"]
    target = onnx.load(package / name, load_external_data=False)
    check_index_caches(target)
    write_qsa_constants((package / name).parent, package, target)
    configure_tree(config, tree_budget=tree_budget, supertree_width=tree_budget)
    path.write_text(json.dumps(config, indent=2) + "\n")
    check_tree_package(package)


def check_index_caches(target: onnx.ModelProto) -> None:
    """The commit of an accepted path re-pools float32 index caches only."""
    for value in target.graph.input:
        if (
            value.name.endswith((".index_key", ".index_buffer"))
            and value.type.tensor_type.elem_type != onnx.TensorProto.FLOAT
        ):
            raise ValueError(f"{value.name}: tree verification re-pools float32 QSA index caches only")
