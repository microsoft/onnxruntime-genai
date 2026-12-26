# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Builds a Qwen4-35B-A3B package that speculates with the DSpine2 b8 drafter on the target of a DFlash2 package.

  python build_dspine2_package.py \
      --source /data/models/Qwen4-35B-A3B-ONNX-v2/qmoe_int4_Q4_dflash2-dymoo \
      --out /data/models/Qwen4-35B-A3B-ONNX-v2/qmoe_int4_Q4_dspine2 \
      --drafter /data/models/Qwen4-35B-A3B-DSpine2-b8 --target-hf /data/models/Qwen4-35B-A3B

With ``--tree-temperature 1.75 --quant int4 --fused all`` and a UBTree package as ``--source`` (a target that verifies trees) the
drafter proposes a best-first tree of seven tokens instead of a greedy chain, which accepts about 20% more.

DSpine2 is not a drop-in DFlash2 replacement. Its drafter has no cache of its own: it reads the INT8 QSA KV cache of the
target, the committed Gated DeltaNet states of the target and, per verified row, the taps and the block selection of the
target's indexers. The package therefore changes the target graph and the config, not only the drafter:

- ``model_int8kv.onnx``: the ``aux_hidden_states`` output is widened from 10,240 to 21,504 columns (:data:`AUX_WIDTH`):
  the five feature taps (layers 20/24/28/32/36), the taps of the Gated DeltaNet layers 34 and 38, the input of the LM head
  (``h_prev``) and the first-token block ids of the five QSA indexers (layers 23/27/31/35/39) as exact bf16 byte pairs. All
  of it is derived inside the graph from tensors the graph already computes, so the widening runs in the CUDA graph.
- ``dspine2.onnx`` + ``dspine2.onnx.data``: the drafter, exported from the Hugging Face checkpoint with the embedding and
  the LM head of the target and the INT8 KV scales of the target graph (``dspine2_onnx.py``).
- ``genai_config.json``: ``model.dflash2`` becomes ``model.dspine2``; the runtime profiles keep one request slot.
- ``weights_pool.txt`` loses the ``session dflash2`` lines: the drafter owns its weights.

Everything else (the target weights, PLE, tokenizer) is hard linked from the source package. The output holds only
inference files; ``--notes-dir`` receives the README, the recipe and a copy of the config.

Needs torch with CUDA, onnx, onnx_ir, onnxscript and safetensors for the drafter export (``--reuse-drafter`` takes the
folder of an earlier export of the same source package and needs only onnx).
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
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import dspine2_quantize as dq  # noqa: E402
from package_config import normalize_qwen4_graph_section  # noqa: E402
from package_io import replace_file, save_model_replacing, write_text_replacing  # noqa: E402
from package_paths import make_staging_dir, publish_staged_dir, reject_output_overlap  # noqa: E402

QSA_LAYERS = (23, 27, 31, 35, 39)
GDN_LAYERS = (34, 38)
FEATURE_LAYERS = (20, 24, 28, 32, 36)
HIDDEN = 2048
K_SEL = 2048
COMPRESS_RATIO = 4
GROUPS = K_SEL // COMPRESS_RATIO
FEATURE_COLS = len(FEATURE_LAYERS) * HIDDEN
GDN_COL = FEATURE_COLS
H_PREV_COL = GDN_COL + len(GDN_LAYERS) * HIDDEN
BLOCK_ID_COL = H_PREV_COL + HIDDEN
BLOCK_ID_COLS = len(QSA_LAYERS) * 2 * GROUPS
AUX_WIDTH = BLOCK_ID_COL + BLOCK_ID_COLS
TREE_BUDGET = 7
# of an RTX 5090 with all experts on the GPU: a step costs more than with DFlash2, so a row is a smaller part of it
VERIFY_ROW_COST = 0.02
VERIFY_ROWS = 8  # rows of a verify block: the aux output of a run keeps the last ones (the graph slices h_prev alike)

AUX_OUTPUT = "aux_hidden_states"
TREE_INPUT = "tree_parent_ids"  # of a target that verifies trees
DRAFTER_FILE = "dspine2.onnx"
DRAFTER_DATA = "dspine2.onnx.data"
TARGET_GRAPH = "model_int8kv.onnx"
OPS_LIBRARY = "libdspine2_ops.so"  # the fused ops (dspine2_ops/), registered by the drafter and the target session
OPS_DOMAIN = "com.dspine2"
AUX_OP = "Dspine2AuxRows"
# Files of the source package that the output does not link: the DFlash2 drafter, the files that are rewritten, the notes.
NOT_LINKED = {
    "dflash2.onnx",
    "dflash2.onnx.data",
    "ubtree.onnx",
    "ubtree.onnx.data",
    "fused_drafter.data",
    TARGET_GRAPH,
    "genai_config.json",
    "weights_pool.txt",
    "README.md",
    "build_recipe.json",
}
PREFIX = "dspine2_aux"
TAP_PATTERN = re.compile(r"^v_model\.layers\.(\d+)\.attn_hyper_connection\.HyperConnectionPreMix_\d+$")


@dataclass
class TargetTaps:
    """Tensors of the target graph that the drafter reads (names only) and the KV scales it dequantizes with."""

    features: list[str]
    gdn: list[str]
    h_prev: str
    selections: list[str]
    aux_concat: str
    kv_scales: dict[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)


def tap_layer(name: str) -> int | None:
    match = TAP_PATTERN.match(name)
    return int(match.group(1)) if match else None


def discover_taps(model: onnx.ModelProto) -> TargetTaps:
    """Finds the taps, the lm_head input, the indexer selections and the KV scales structurally.

    The names of the attention-input mixes carry their layer; everything else is found from the graph connectivity: the
    old ``aux_hidden_states`` Concat, the producer of ``logits``, and the ``DynamicSparseAttention`` nodes that read
    ``past_key_values.N.key`` (their input 7 is the packed indexer selection, inputs 18 / 19 the INT8 KV scales).
    """

    graph = model.graph
    producer = {out: node for node in graph.node for out in node.output if out}
    initializers = {init.name: init for init in graph.initializer}

    concat = producer.get(AUX_OUTPUT)
    if concat is None or concat.op_type != "Concat":
        raise ValueError(f"{AUX_OUTPUT} is not produced by a Concat; this is not a DFlash2 package target graph")
    features = list(concat.input)
    layers = [tap_layer(name) for name in features]
    if tuple(layers) != FEATURE_LAYERS:
        raise ValueError(f"{AUX_OUTPUT} concatenates the taps of layers {layers}, expected {list(FEATURE_LAYERS)}")
    consumers = [n.name for n in graph.node if AUX_OUTPUT in n.input]
    if consumers:
        raise ValueError(f"{AUX_OUTPUT} is consumed inside the graph by {consumers}")

    by_layer: dict[int, list[str]] = {}
    for out in producer:
        layer = tap_layer(out)
        if layer in GDN_LAYERS:
            by_layer.setdefault(layer, []).append(out)
    for layer in GDN_LAYERS:
        if len(by_layer.get(layer, [])) != 1:
            raise ValueError(f"expected one attention-input mix for layer {layer}, found {by_layer.get(layer, [])}")
    gdn = [by_layer[layer][0] for layer in GDN_LAYERS]

    logits = producer.get("logits")
    if logits is None:
        raise ValueError("graph has no 'logits' output")
    h_prev = logits.input[0]
    mixer = producer.get(h_prev)
    if mixer is None or mixer.op_type != "HyperConnectionLowRankMix" or "hyper_connection_mixer" not in h_prev:
        raise ValueError(f"the input of {logits.name} ({h_prev}) is not the final hyper-connection mix")

    selections: dict[int, str] = {}
    kv_scales: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for node in graph.node:
        if node.op_type != "DynamicSparseAttention":
            continue
        match = re.fullmatch(r"past_key_values\.(\d+)\.key", node.input[3])
        if match is None or int(match.group(1)) not in QSA_LAYERS:
            continue
        layer = int(match.group(1))
        selection = node.input[7]
        indexer = producer.get(selection)
        if indexer is None or indexer.op_type != "PackedSparseAttentionIndexer" or indexer.output[0] != selection:
            raise ValueError(f"layer {layer}: DynamicSparseAttention input 7 is not the output of a packed indexer")
        policy = next((a.s for a in indexer.attribute if a.name == "policy_mode"), b"")
        ratio = next((a.i for a in indexer.attribute if a.name == "compress_ratio"), 0)
        budget = next((a.i for a in indexer.attribute if a.name == "token_budget"), 0)
        if policy != b"qsa" or ratio != COMPRESS_RATIO or budget != K_SEL:
            raise ValueError(f"layer {layer}: indexer policy {policy!r}, ratio {ratio}, budget {budget} is not QSA 4 / 2048")
        selections[layer] = selection
        names = (node.input[18], node.input[19])
        if not all(name in initializers for name in names):
            raise ValueError(f"layer {layer}: the INT8 KV scales are not initializers of the graph")
        kv_scales[layer] = tuple(numpy_helper.to_array(initializers[name]).astype(np.float32) for name in names)
    missing = [layer for layer in QSA_LAYERS if layer not in selections]
    if missing:
        raise ValueError(f"no QSA attention node found for layers {missing}")
    return TargetTaps(features, gdn, h_prev, [selections[layer] for layer in QSA_LAYERS], concat.name, kv_scales)


def block_id_subgraph(
    selections: Sequence[str], shape_ref: str, prefix: str = PREFIX
) -> tuple[list[onnx.NodeProto], list[onnx.TensorProto], str]:
    """Nodes, initializers and output name of the block-id columns, bf16 ``[B, S, 5120]``.

    ``selections`` are the packed ``[B * S, capacity]`` int32 selections of the QSA layers; ``shape_ref`` is a
    ``[B, S, ...]`` tensor that gives the leading dimensions. Per layer the first token of each of the 512 selected
    4-token blocks (column ``4 j``) becomes ``id = floor(token / 4) + 1`` (0 for the -1 padding) and is split into
    ``hi = id // 256`` and ``lo = id % 256``, two exact bf16 values. The layout is ``[layer][hi(512), lo(512)]`` and
    :func:`dspine2_onnx.pack_aux_rows` builds the same columns on the host.
    """

    layers = len(selections)
    constants = {
        "starts": np.array([0], dtype=np.int64),
        "ends": np.array([K_SEL], dtype=np.int64),
        "axes": np.array([1], dtype=np.int64),
        "steps": np.array([COMPRESS_RATIO], dtype=np.int64),
        "ratio": np.array(COMPRESS_RATIO, dtype=np.int32),
        "base": np.array(256, dtype=np.int32),
        "pair_shape": np.array([-1, layers, 1, GROUPS], dtype=np.int64),
        "flat_shape": np.array([-1, layers * 2 * GROUPS], dtype=np.int64),
        "lead_start": np.array([0], dtype=np.int64),
        "lead_end": np.array([2], dtype=np.int64),
        "tail_dim": np.array([layers * 2 * GROUPS], dtype=np.int64),
    }
    inits = [numpy_helper.from_array(value, f"{prefix}/{name}") for name, value in constants.items()]
    nodes: list[onnx.NodeProto] = []

    def add(op: str, inputs: list[str], name: str, **attrs) -> str:
        out = f"{prefix}/{name}"
        nodes.append(helper.make_node(op, inputs, [out], name=out, **attrs))
        return out

    def c(name: str) -> str:
        return f"{prefix}/{name}"

    firsts = [
        add("Slice", [sel, c("starts"), c("ends"), c("axes"), c("steps")], f"first_{i}") for i, sel in enumerate(selections)
    ]
    first = add("Concat", firsts, "first", axis=1)  # [T, 5 * 512] int32, -1 for padding
    shifted = add("Add", [first, c("ratio")], "shifted")
    # Integer division truncates: (token + 4) / 4 = token / 4 + 1 for tokens >= 0 and (-1 + 4) / 4 = 0 for padding.
    ids = add("Div", [shifted, c("ratio")], "ids")
    hi = add("Div", [ids, c("base")], "hi")
    lo = add("Sub", [ids, add("Mul", [hi, c("base")], "hi_scaled")], "lo")
    hi_view = add("Reshape", [hi, c("pair_shape")], "hi_view")
    lo_view = add("Reshape", [lo, c("pair_shape")], "lo_view")
    pairs = add("Concat", [hi_view, lo_view], "pairs", axis=2)  # [T, 5, 2, 512]
    pairs_bf16 = add("Cast", [pairs], "pairs_bf16", to=TensorProto.BFLOAT16)
    flat = add("Reshape", [pairs_bf16, c("flat_shape")], "flat")  # [T, 5120]
    lead = add("Slice", [add("Shape", [shape_ref], "shape"), c("lead_start"), c("lead_end")], "lead")  # [B, S]
    out_shape = add("Concat", [lead, c("tail_dim")], "out_shape", axis=0)
    return nodes, inits, add("Reshape", [flat, out_shape], "block_ids")


def check_topological_order(model: onnx.ModelProto) -> None:
    """Fails when a node reads a tensor that no graph input, initializer or earlier node provides.

    ``onnx.checker`` cannot be used on the whole graph: the ``logits`` output of the source carries no shape."""

    graph = model.graph
    known = {i.name for i in graph.input} | {i.name for i in graph.initializer}
    known |= {i.name for i in graph.sparse_initializer}
    known.add("")
    for node in graph.node:
        missing = [name for name in node.input if name not in known]
        if missing:
            raise ValueError(f"node {node.name} ({node.op_type}) reads {missing} before they are produced")
        known.update(node.output)
    unproduced = [out.name for out in graph.output if out.name not in known]
    if unproduced:
        raise ValueError(f"graph outputs {unproduced} are not produced")


def widen_aux_output(model: onnx.ModelProto, taps: TargetTaps, fused: bool = False) -> None:
    """Replaces the ``aux_hidden_states`` Concat of the 5 feature taps by the 21,504-column layout (in place).

    The output holds the rows of the last verify block of a run (the last ``min(S, 8)`` rows, the rows ``h_prev`` already
    has): the drafter reads no older ones, and a prefill chunk of S > 8 rows would otherwise not concatenate. The new nodes
    are appended at the end of the node list (their inputs come from the whole depth of the graph), so the old Concat is
    removed from its place first. ``fused`` builds the output with one ``com.dspine2::Dspine2AuxRows`` node, which saves
    about 40 us per verify step (H200) over the ONNX nodes and needs the custom-op library in the target session."""

    graph = model.graph
    old = next(node for node in graph.node if node.name == taps.aux_concat)
    graph.node.remove(old)
    if fused:
        inputs = [*taps.features, *taps.gdn, taps.h_prev, *taps.selections]
        graph.node.append(helper.make_node(AUX_OP, inputs, [AUX_OUTPUT], name=taps.aux_concat, domain=OPS_DOMAIN))
        model.opset_import.append(helper.make_opsetid(OPS_DOMAIN, 1))
    else:
        append_aux_nodes(graph, taps)
    output = next(out for out in graph.output if out.name == AUX_OUTPUT)
    dims = output.type.tensor_type.shape.dim
    dims[len(dims) - 1].ClearField("dim_param")
    dims[len(dims) - 1].dim_value = AUX_WIDTH
    dims[len(dims) - 2].dim_param = "aux_rows"


def append_aux_nodes(graph: onnx.GraphProto, taps: TargetTaps) -> None:
    """The nodes of the wide ``aux_hidden_states`` output in standard ONNX ops."""

    nodes, inits, block_ids = block_id_subgraph(taps.selections, taps.features[0])
    constants = {
        "last_start": np.array([-VERIFY_ROWS], dtype=np.int64),
        "last_end": np.array([np.iinfo(np.int64).max], dtype=np.int64),
        "last_axis": np.array([1], dtype=np.int64),
    }
    inits.extend(numpy_helper.from_array(value, f"{PREFIX}/{name}") for name, value in constants.items())

    def last_rows(tensor: str, index: int) -> str:
        out = f"{PREFIX}/last_rows_{index}"
        names = [f"{PREFIX}/{name}" for name in constants]
        nodes.append(helper.make_node("Slice", [tensor, *names], [out], name=out))
        return out

    wide = [last_rows(name, i) for i, name in enumerate([*taps.features, *taps.gdn, block_ids])]
    inputs = [*wide[: len(taps.features) + len(taps.gdn)], taps.h_prev, wide[-1]]
    graph.initializer.extend(inits)
    graph.node.extend([*nodes, helper.make_node("Concat", inputs, [AUX_OUTPUT], name=taps.aux_concat, axis=-1)])


# ------------------------------------------------------------------------------------------------------------------
# Drafter export
# ------------------------------------------------------------------------------------------------------------------


def synthetic_inputs(device, capacity: int):
    """Valid example inputs for tracing the drafter (shapes matter, values only have to stay in range)."""

    import dspine2_onnx as onx
    import dspine2_reference as ref
    import torch

    gen = torch.Generator().manual_seed(0)
    rows = 3
    taps = (torch.randn(rows, 7, HIDDEN, generator=gen) * 0.5).bfloat16().to(device)
    h_prev = (torch.randn(rows, HIDDEN, generator=gen) * 0.5).bfloat16().to(device)
    groups = (torch.arange(GROUPS, device=device) * 2).expand(len(QSA_LAYERS), -1).contiguous()
    inputs = {
        "aux_hidden_states": onx.pack_aux_rows(taps, h_prev, groups),
        "num_rows": torch.tensor([rows], dtype=torch.int64, device=device),
        "anchor_token": torch.tensor([1000], dtype=torch.int64, device=device),
        "committed_length": torch.tensor([capacity - 64], dtype=torch.int64, device=device),
        "gdn_hist": (torch.randn(len(GDN_LAYERS), 3, HIDDEN, generator=gen) * 0.5).bfloat16().to(device),
        "gdn_hist_valid": torch.ones(3, dtype=torch.int32, device=device),
    }
    for layer in ref.QSA_LAYERS:
        for kind in ("key", "value"):
            data = torch.randint(-127, 128, (1, 2, capacity, 256), generator=gen, dtype=torch.int8)
            inputs[f"{kind}_{layer}"] = data.to(device)
    for layer in ref.GDN_LAYERS:
        inputs[f"gdn_state_{layer}"] = (torch.randn(1, 32, 128, 128, generator=gen) * 0.1).float().to(device)
    return inputs


def load_target_embeddings(target_hf: Path, device):
    import torch
    from safetensors import safe_open

    weight_map = json.loads((target_hf / "model.safetensors.index.json").read_text())["weight_map"]
    names = ("model.language_model.embed_tokens.weight", "lm_head.weight")
    tensors = []
    for name in names:
        with safe_open(str(target_hf / weight_map[name]), framework="pt", device="cpu") as handle:
            tensors.append(handle.get_tensor(name).to(device, torch.bfloat16))
    return tensors


def drafter_options(policy, fused_regions: Sequence[str], tree_temperature: float = 0.0) -> dict:
    """Tunables of the fused regions that follow from the quantization policy: with the ``tail`` region fused and its six GEMV
    weights at 4 bits the exporter packs them for the 4-bit tail kernel (they are consumed inside that op, which the
    post-export MatMulNBits pass cannot reach). Only that kernel drafts trees (``tree_temperature`` > 0)."""

    options = {}
    if "tail" in fused_regions and policy.tail_int4():
        options = {"tail_weights": "int4", "tail_quant_method": policy.method}
    if tree_temperature < 0:
        raise ValueError("--tree-temperature must not be negative")
    if tree_temperature > 0:
        if not options:
            raise ValueError("--tree-temperature needs the fused 4-bit tail (--quant int4 --fused all)")
        options["tree_temperature"] = tree_temperature
    return options


def check_tree_target(model: onnx.ModelProto, drafts_trees: bool) -> None:
    """A drafter that proposes trees needs a target that verifies them (``tree_parent_ids``), and the other way round."""

    verifies_trees = any(i.name == TREE_INPUT for i in model.graph.input)
    if drafts_trees and not verifies_trees:
        raise ValueError(f"--tree-temperature needs a --source whose target has the input {TREE_INPUT} (a UBTree package)")
    if verifies_trees and not drafts_trees:
        raise ValueError(f"the target of --source verifies trees ({TREE_INPUT}): set --tree-temperature, or use a DFlash2 package")


def export_drafter(args: argparse.Namespace, kv_scales: dict, out: Path, options: dict) -> None:
    import dspine2_onnx as onx
    import dspine2_reference as ref
    import torch

    device = torch.device(args.device)
    spec = ref.load_spec(args.drafter)
    raw = ref.load_checkpoint(args.drafter)
    embed, head = load_target_embeddings(args.target_hf, device)
    draft = ref.DSpine2Draft(spec, raw, embed, head, device, vocab_topk=args.vocab_topk)
    scales = {layer: (torch.from_numpy(k), torch.from_numpy(v)) for layer, (k, v) in kv_scales.items()}
    module = onx.Dspine2Onnx(draft, kv_scales=scales, debug_outputs=False, fused=args.fused_regions, options=options)
    module = module.to(device).eval()
    inputs = synthetic_inputs(device, args.capacity)
    onx.export_onnx(module, inputs, str(out / DRAFTER_FILE), opset=21)


def parse_fused(text: str) -> tuple[str, ...]:
    """The regions of ``--fused``: ``none``, ``all`` or a comma separated list of ``dspine2_onnx.FUSED_REGIONS``."""

    import dspine2_onnx as onx

    text = text.strip().lower()
    if text in ("", "none"):
        return ()
    regions = onx.FUSED_REGIONS if text == "all" else tuple(part.strip() for part in text.split(",") if part.strip())
    unknown = sorted(set(regions) - set(onx.FUSED_REGIONS))
    if unknown:
        raise ValueError(f"unknown --fused regions {unknown}; choose from {onx.FUSED_REGIONS}, 'all' or 'none'")
    return tuple(dict.fromkeys(regions))


def ops_library(args: argparse.Namespace) -> Path:
    """The ``libdspine2_ops.so`` to ship: ``--custom-ops-lib``, else the (incremental) build of ``dspine2_ops/build.py``."""

    if args.custom_ops_lib is not None:
        return args.custom_ops_lib
    library = HERE / "dspine2_ops" / "build" / OPS_LIBRARY
    subprocess.run([sys.executable, str(HERE / "dspine2_ops" / "build.py"), "--out", str(library)], check=True)
    return library


def quantize_drafter(staging: Path, policy) -> list[dict]:
    """Rewrites the drafter of ``staging`` with ``policy`` (``dspine2_quantize.py``). The files it replaces may be hard links
    of an earlier export, which stay untouched: the new files take their directory entries."""

    work = staging / "quantized"
    work.mkdir()
    records = dq.quantize_onnx(staging / DRAFTER_FILE, work / DRAFTER_FILE, policy)
    for name in (DRAFTER_FILE, DRAFTER_DATA):
        os.replace(work / name, staging / name)
    work.rmdir()
    return records


# ------------------------------------------------------------------------------------------------------------------
# Package files
# ------------------------------------------------------------------------------------------------------------------


def dspine2_weights_pool(text: str) -> str:
    """The pool description without the lines that bind slots to the DFlash2 session."""

    return "".join(line for line in text.splitlines(keepends=True) if not line.startswith("session dflash2 "))


def dspine2_config(config: dict, custom_ops_library: str | None = None, drafts_trees: bool = False) -> dict:
    """The DFlash2 (or UBTree) package config as a DSpine2 one: ``model.dspine2`` and one request slot in every runtime
    profile. ``custom_ops_library`` (a file of the package folder) is registered on the drafter session for the fused ops and
    on the target session for :data:`AUX_OP`; ``drafts_trees`` makes the engine verify the drafts as a tree."""

    out = copy.deepcopy(config)
    model = out["model"]
    normalize_qwen4_graph_section(model)
    served = model.pop("dflash2", None)
    if served is None:
        raise ValueError("the source config has no model.dflash2 section")
    session_options = served["session_options"]
    if custom_ops_library is not None:
        session_options["custom_ops_library"] = custom_ops_library
        model["decoder"]["session_options"]["custom_ops_library"] = custom_ops_library
    model["dspine2"] = {
        "filename": DRAFTER_FILE,
        "session_options": session_options,
        "block_size": 8,
        "num_draft_tokens": 7,
        "selector_top_k": 1,
        "sampled_proposal": "shared_noise" if drafts_trees else "greedy_path",
        "main_aux_hidden_states": AUX_OUTPUT,
    }
    if drafts_trees:
        model["dspine2"].update(tree_budget=TREE_BUDGET, tree_noise_weight=0.7, tree_noise_temperature=1.4)
    for profile in out.get("runtime_profiles", []):
        graph = profile.get("overlay", {}).get("model", {}).get("qwen4_graph", {})
        if "verify_row_cost" in graph:
            graph["verify_row_cost"] = VERIFY_ROW_COST
        batching = profile.get("overlay", {}).get("engine", {}).get("dynamic_batching")
        if batching is not None:
            batching.pop("max_batch_size", None)
            batching.pop("num_blocks", None)
            if not batching:
                del profile["overlay"]["engine"]["dynamic_batching"]
                if not profile["overlay"]["engine"]:
                    del profile["overlay"]["engine"]
    batching = out.get("engine", {}).get("dynamic_batching", {})
    if batching.get("max_batch_size", 1) != 1:
        raise ValueError("the source engine config serves more than one request slot")
    return out


def link_or_copy(source: Path, target: Path) -> None:
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def make_package_dir(out: Path) -> Path:
    """A staging folder next to ``out`` with the permissions of a folder made by ``mkdir`` (not ``mkdtemp``'s 0700)."""
    staging = make_staging_dir(out)
    umask = os.umask(0)
    os.umask(umask)
    staging.chmod(0o777 & ~umask)
    return staging


def link_unchanged(source: Path, out: Path) -> None:
    for entry in sorted(source.iterdir()):
        if entry.name not in NOT_LINKED and not entry.name.startswith(".") and entry.is_file():
            link_or_copy(entry, out / entry.name)


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


README = """# {name}

Qwen4-35B-A3B with the DSpine2 b8 drafter ({drafter}) on the target of `{source}`.

- Target: the files of `{source}` (hard links), except `{graph}`, whose `aux_hidden_states` output has {width} columns:
  five feature taps (layers 20/24/28/32/36), the taps of the Gated DeltaNet layers 34 and 38, the input of the LM head,
  and the block ids of the five QSA indexers (layers 23/27/31/35/39) as bf16 `hi`/`lo` byte pairs.
- Drafter: `{drafter_file}` + `{drafter_data}`. It reads the INT8 QSA KV cache and the committed Gated DeltaNet states of
  the target, proposes {proposal} and has no KV cache of its own.
{weights}{fused}
- `genai_config.json`: `model.dspine2` instead of `model.dflash2`; no runtime profile raises `max_batch_size` above 1.
- `weights_pool.txt`: the `session dflash2` lines are gone because the drafter owns its embedding and LM head.

Built by `tools/python/qwen4/build_dspine2_package.py` (see `build_recipe.json`).
"""


def describe_weights(quantization: dict) -> str:
    weights = quantization["weights"]
    tail = (
        " The six GEMV weights of the fused tail steps are packed as 4-bit (`tail_q4_*`) for `Dspine2TailStepsQ4`."
        if quantization.get("tail_weights") == "int4"
        else ""
    )
    if not weights:
        return f"- Drafter weights: BF16 (no MatMulNBits quantization).{tail}"
    bf16 = sum(w["bf16_mb"] for w in weights)
    packed = sum(w["packed_mb"] for w in weights)
    return (
        f"- Drafter weights: {len(weights)} GEMM weights as prepacked INT4/INT8 `MatMulNBits` (block 32, SM80 layout; "
        f"policy `{quantization['policy']}`), {bf16:.0f} MB BF16 -> {packed:.0f} MB; everything else stays BF16.{tail}"
    )


def describe_fused(regions: Sequence[str]) -> str:
    if not regions:
        return ""
    return (
        f"\n- Fused drafter regions: {', '.join(regions)} run as `com.dspine2` custom ops of `{OPS_LIBRARY}` (CUDA, sm_90), "
        "which `model.dspine2.session_options.custom_ops_library` registers. The target graph builds its `aux_hidden_states` "
        f"output with `{AUX_OP}` of the same library (`model.decoder.session_options.custom_ops_library`)."
    )


def write_notes(args: argparse.Namespace, config: dict, recipe: dict) -> None:
    notes = args.notes_dir
    notes.mkdir(parents=True, exist_ok=True)
    text = README.format(
        name=args.out.name,
        drafter=args.drafter.name,
        source=args.source.name,
        graph=TARGET_GRAPH,
        width=AUX_WIDTH,
        drafter_file=DRAFTER_FILE,
        drafter_data=DRAFTER_DATA,
        proposal=(
            f"a best-first tree of {TREE_BUDGET} tokens (temperature {args.tree_temperature})"
            if args.tree_temperature > 0
            else "one greedy block of 7 tokens"
        ),
        weights=describe_weights(recipe["quantization"]),
        fused=describe_fused(args.fused_regions),
    )
    write_text_replacing(notes / "README.md", text)
    write_text_replacing(notes / "genai_config.json", json.dumps(config, indent=2) + "\n")
    write_text_replacing(notes / "build_recipe.json", json.dumps(recipe, indent=1) + "\n")


def build(args: argparse.Namespace) -> None:
    out = reject_output_overlap(
        args.out,
        {
            "--source": args.source,
            "--drafter": args.drafter,
            "--target-hf": args.target_hf,
            "--reuse-drafter": args.reuse_drafter,
            "--notes-dir": args.notes_dir,
        },
    )
    args.out = out
    args.fused_regions = parse_fused(args.fused)
    if args.fused_regions and args.reuse_drafter is not None:
        raise ValueError("--fused changes the drafter graph: it cannot be combined with --reuse-drafter")
    if args.custom_ops_lib is not None and not args.fused_regions:
        raise ValueError("--custom-ops-lib needs --fused")
    policy = dq.QuantPolicy.parse(args.quant, args.quant_method)
    options = drafter_options(policy, args.fused_regions, args.tree_temperature)
    drafts_trees = "tree_temperature" in options
    source_config = json.loads((args.source / "genai_config.json").read_text())
    config = dspine2_config(source_config, OPS_LIBRARY if args.fused_regions else None, drafts_trees)
    pool = dspine2_weights_pool((args.source / "weights_pool.txt").read_text())

    model = onnx.load(str(args.source / TARGET_GRAPH), load_external_data=False)
    check_tree_target(model, drafts_trees)
    taps = discover_taps(model)
    widen_aux_output(model, taps, fused=bool(args.fused_regions))
    check_topological_order(model)

    staging = make_package_dir(out)
    try:
        link_unchanged(args.source, staging)
        save_model_replacing(model, staging / TARGET_GRAPH)
        write_text_replacing(staging / "weights_pool.txt", pool)
        write_text_replacing(staging / "genai_config.json", json.dumps(config, indent=2) + "\n")
        if args.fused_regions:
            link_or_copy(ops_library(args), staging / OPS_LIBRARY)
        if args.reuse_drafter is not None:
            for name in (DRAFTER_FILE, DRAFTER_DATA):
                link_or_copy(args.reuse_drafter / name, staging / name)
        else:
            export_drafter(args, taps.kv_scales, staging, options)
        records = quantize_drafter(staging, policy) if policy.rules else []
        drafter = onnx.load(str(staging / DRAFTER_FILE), load_external_data=False)
        input_names = {i.name for i in drafter.graph.input}
        expected = {"aux_hidden_states", "num_rows", "anchor_token", "committed_length", "gdn_hist", "gdn_hist_valid"}
        expected |= {f"{kind}_{layer}" for layer in QSA_LAYERS for kind in ("key", "value")}
        expected |= {f"gdn_state_{layer}" for layer in GDN_LAYERS}
        if input_names != expected:
            raise ValueError(f"unexpected drafter inputs: {sorted(input_names ^ expected)}")
        if drafts_trees and add_noise_input(drafter):
            save_model_replacing(drafter, staging / DRAFTER_FILE)
        recipe = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
        recipe.update(
            genai_commit=git_commit(),
            aux_width=AUX_WIDTH,
            quantization={"policy": policy.describe(), "weights": records, "tail_weights": options.get("tail_weights", "bf16")},
            taps={
                "features": taps.features,
                "gdn": taps.gdn,
                "h_prev": taps.h_prev,
                "selections": taps.selections,
            },
        )
        if args.notes_dir is not None:
            write_notes(args, config, recipe)
        publish_staged_dir(staging, out)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(f"wrote {out}")


def add_noise_input(drafter: onnx.ModelProto) -> bool:
    """Adds the input ``draft_noise`` (int64 [4], see ops/tail_steps_q4.cu), which ``sampled_proposal`` ``shared_noise`` needs, to
    a drafter that proposes trees. False when it has the input already."""

    if any(value.name == "draft_noise" for value in drafter.graph.input):
        return False
    (tail,) = [node for node in drafter.graph.node if node.op_type == "Dspine2TailStepsQ4"]
    tail.input.append("draft_noise")
    drafter.graph.input.append(onnx.helper.make_tensor_value_info("draft_noise", onnx.TensorProto.INT64, [4]))
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="DFlash2 (chains) or UBTree (trees) package whose target to keep")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--drafter", type=Path, default=Path("/data/models/Qwen4-35B-A3B-DSpine2-b8"))
    parser.add_argument("--target-hf", type=Path, default=Path("/data/models/Qwen4-35B-A3B"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--capacity", type=int, default=4096, help="KV capacity of the example inputs (the axis is dynamic)")
    parser.add_argument("--vocab-topk", choices=("tencent", "exact"), default="tencent")
    parser.add_argument(
        "--quant",
        default="none",
        help="weight-only quantization of the drafter GEMMs to prepacked MatMulNBits (dspine2_quantize.QuantPolicy): a preset "
        "(none, p1, int4, int8) or comma separated '<weight name pattern>=<4|8|16>' rules, e.g. 'lm_head_w=4,*=8'",
    )
    parser.add_argument("--quant-method", choices=("mse", "max"), default="mse", help="4-bit scale search of --quant")
    parser.add_argument(
        "--fused",
        default="none",
        help="regions of the drafter that run as fused com.dspine2 custom ops (dspine2_onnx.FUSED_REGIONS): 'none', 'all' or a "
        f"comma separated list. The package then ships {OPS_LIBRARY} (sm_90 only) and registers it on the drafter session",
    )
    parser.add_argument(
        "--tree-temperature",
        type=float,
        default=0.0,
        help="draft a best-first tree of seven tokens instead of a greedy chain, ranked by the tail's softmax at this "
        "temperature (1.75 accepts most, sampled and greedy). Needs --quant int4 --fused all and a --source whose target "
        "verifies trees (a UBTree package)",
    )
    parser.add_argument(
        "--custom-ops-lib",
        type=Path,
        default=None,
        help=f"a prebuilt {OPS_LIBRARY} for --fused (default: build dspine2_ops/build.py)",
    )
    parser.add_argument(
        "--reuse-drafter",
        type=Path,
        default=None,
        help=f"folder with {DRAFTER_FILE} and {DRAFTER_DATA} of an earlier export; its KV scales must be those of --source",
    )
    parser.add_argument("--notes-dir", type=Path, default=None, help="folder for README.md, genai_config.json and build_recipe.json")
    args = parser.parse_args()
    build(args)


if __name__ == "__main__":
    main()
