#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Collects the input statistics for calibrated INT4 dense projections of a Qwen4-35B-A3B package.

usage: calibrate_qwen4_dense.py --package <INT8 package> --texts <texts.jsonl> --out <statistics.npz>
                                [--max-tokens N] [--runtime-profile ID] [--provider PATH]

Runs the target graph of the package over calibration texts and writes E[x x^T] for the inputs x of the dense projections that
`build_package.py --int4-dense` converts. Pass the file to that command as `--dense-calibration`, with the same package as
`--clean-from`.

Every line of --texts is a JSON object with one of these keys:
  messages   a chat for the chat template of the package; use answers of the model, with their "reasoning_content"
  text       plain text
  tokens     token IDs
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Callable, Iterable
from pathlib import Path, PurePosixPath

import numpy as np
import onnx
import torch
from calibration_util import create_embedding_session, custom_ops_paths, run_embeddings
from dense_calibration import save_moments, weight_digest
from fused_kernels import _remove_unused_initializers, _replace_nodes, _Weights, dense_projections
from onnx import TensorProto
from package_config import normalize_qwen4_graph_section
from package_io import (
    package_relative_name,
    read_ple_table_spec,
    resolve_inside_root,
    validate_model_external_data,
)

_TYPES = {
    "tensor(int64)": (torch.int64, TensorProto.INT64),
    "tensor(int32)": (torch.int32, TensorProto.INT32),
    "tensor(int8)": (torch.int8, TensorProto.INT8),
    "tensor(float)": (torch.float32, TensorProto.FLOAT),
    "tensor(float16)": (torch.float16, TensorProto.FLOAT16),
    "tensor(bfloat16)": (torch.bfloat16, TensorProto.BFLOAT16),
}
_IQ4_NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)


class NgramTable:
    """The n-gram embeddings of a package, which the engine looks up for the graph (`ple_table.txt`)."""

    def __init__(self, path: Path, *, package_root: Path | None = None):
        path = Path(path).resolve()
        root = Path(package_root).resolve() if package_root is not None else path.parent
        table_dir = path.parent
        if not table_dir.is_relative_to(root):
            raise ValueError(f"ple_table ({path}) must resolve inside {root}")
        table_base = table_dir.relative_to(root).as_posix()
        spec = read_ple_table_spec(path)
        self.heads, self.width, self.eos = spec["n_heads"], spec["head_dim"], spec["eos"]
        self.heads_per_ngram = spec["heads_per_ngram"]
        self.multipliers = np.array(spec["mult"][:3], dtype=np.uint64)
        self.sizes, self.offsets = spec["vocab"], spec["offset"]
        lines = [line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        fields = {parts[0]: parts[1] for parts in lines if parts[0] in ("format", "scale")}
        self.scale = float(fields.get("scale", 1.0))
        self.format = fields.get("format", "int8" if self.scale < 0 else "fp8")
        blocks = self.width // 32
        row_bytes = {"fp8": self.width, "int8": self.width, "iq4_nl": blocks * 18, "q8_0": blocks * 34}[self.format]
        self.shards, self.first_rows = [], [0]
        for _, name, offset_str, rows_str in (parts for parts in lines if parts[0] == "shard"):
            label = f"ple_table {path.name} shard"
            shard_name = package_relative_name(name, label)
            shard_rel = shard_name if table_base == "." else (PurePosixPath(table_base) / shard_name).as_posix()
            shard_path = resolve_inside_root(root, package_relative_name(shard_rel, label), label)
            if not shard_path.is_file():
                raise FileNotFoundError(f"Missing n-gram shard in {root}: {shard_rel}")
            offset, rows = int(offset_str), int(rows_str)
            if offset < 0 or rows <= 0:
                raise ValueError(f"Invalid n-gram shard range for {shard_rel}: offset={offset}, rows={rows}")
            file_size = shard_path.stat().st_size
            end = offset + rows * row_bytes
            if end > file_size:
                raise ValueError(f"N-gram shard range exceeds {shard_rel} ({end} > {file_size} bytes)")
            self.shards.append(np.memmap(shard_path, np.uint8, "r", offset, (rows, row_bytes)))
            self.first_rows.append(self.first_rows[-1] + rows)

    def _decode(self, rows: np.ndarray) -> np.ndarray:
        if self.format == "fp8":
            return torch.from_numpy(rows).view(torch.float8_e4m3fn).float().numpy() * np.float32(self.scale)
        if self.format == "int8":
            return rows.view(np.int8) * np.float32(-self.scale)
        blocks = rows.reshape(len(rows), self.width // 32, -1)
        scales, codes = blocks[..., :2].copy().view(np.float16).astype(np.float32), blocks[..., 2:]
        if self.format == "q8_0":
            values = codes.view(np.int8)
        else:
            values = _IQ4_NL[np.concatenate([codes & 15, codes >> 4], axis=-1)]
        return (values * scales).reshape(len(rows), self.width)

    def embeddings(self, tokens: np.ndarray) -> np.ndarray:
        """The embeddings [tokens, heads * width] of a text without earlier context."""
        context = np.concatenate([[self.eos, self.eos], tokens]).astype(np.uint64)
        previous = context[1:-1]
        older = np.where(previous == self.eos, previous, context[:-2])  # nothing before an EOS counts
        # The products wrap around in 64 bits, as in the engine.
        pair = context[2:] * self.multipliers[0] ^ previous * self.multipliers[1]
        triple = pair ^ older * self.multipliers[2]
        result = np.empty((len(tokens), self.heads, self.width), dtype=np.float32)
        for head in range(self.heads):
            mixed = (triple if head >= self.heads_per_ngram else pair).astype(np.int64)
            rows = mixed % self.sizes[head] + self.offsets[head]
            shards = np.searchsorted(self.first_rows, rows, side="right") - 1
            for shard in np.unique(shards):
                chosen = shards == shard
                result[chosen, head] = self._decode(self.shards[shard][rows[chosen] - self.first_rows[shard]])
        return result.reshape(len(tokens), -1)


def capture_graph(model: onnx.ModelProto, tensors: list[str]) -> None:
    """Cuts a target graph down to the nodes that compute `tensors` for all rows of a text, and makes these its outputs.

    Caches that a node updates in place stay outputs as well, because they have to be bound to the memory of the inputs.
    """
    graph = model.graph
    for node in graph.node:
        # The LM head only gets the last rows.
        if node.op_type == "Slice" and node.input[0] == "hidden_states":
            node.CopyFrom(onnx.helper.make_node("Identity", ["hidden_states"], node.output, name=node.name))
    producers = {name: i for i, node in enumerate(graph.node) for name in node.output if name}
    kept, pending = set(), [producers[name] for name in tensors]
    while pending:
        i = pending.pop()
        if i not in kept:
            kept.add(i)
            pending += [producers[name] for name in graph.node[i].input if name in producers]
    _replace_nodes(graph, [node for i, node in enumerate(graph.node) if i in kept])
    caches = [o for o in graph.output if producers.get(o.name) in kept and _cache_input(o.name)]
    outputs = [*caches, *(onnx.ValueInfoProto(name=name) for name in tensors)]
    del graph.output[:]
    graph.output.extend(outputs)
    used = {name for node in graph.node for name in node.input}
    inputs = [i for i in graph.input if i.name in used]
    del graph.input[:]
    graph.input.extend(inputs)
    del graph.value_info[:]
    _remove_unused_initializers(graph)


def _cache_input(output: str) -> str | None:
    """The input of an attention cache that the output updates in place."""
    if output.startswith("present.") and output.endswith((".key", ".value", ".index_key")):
        return "past_key_values." + output.removeprefix("present.")
    return None


def decoder_config(config: dict, profile: str | None) -> dict:
    """`model.decoder` of a genai_config.json, with the overlay of the runtime profile `profile`."""
    decoder = config["model"]["decoder"]
    if profile is None:
        return decoder
    overlays = {p["id"]: p.get("overlay", {}) for p in config.get("runtime_profiles", [])}
    if profile not in overlays:
        raise ValueError(f"the package has no runtime profile {profile}, only {', '.join(overlays) or 'none'}")
    overlay = overlays[profile].get("model", {}).get("decoder", {})
    options = {**decoder.get("session_options", {}), **overlay.get("session_options", {})}
    return {**decoder, **overlay, "session_options": options}


def create_session(
    ort,
    package: Path,
    target: Path,
    model: onnx.ModelProto,
    options: dict,
    device: str,
    *,
    allow_custom_ops: bool = False,
    ep_dirs: Iterable[Path] = (),
    trusted_dirs: Iterable[Path] = (),
):
    """A session for `model`, which was cut from the graph `target` of the package."""
    session_options = ort.SessionOptions()
    for library in custom_ops_paths(
        package,
        options,
        "decoder",
        allow_custom_ops=allow_custom_ops,
        ep_dirs=ep_dirs,
        trusted_dirs=trusted_dirs,
    ):
        session_options.register_custom_ops_library(str(library))
    entries = {key: str(value) for key, value in options.items() if "." in key}
    entries["session.model_external_initializers_file_folder_path"] = str(target.parent)
    if "session.moe.offload.mode" in entries:
        source_root = entries.get("session.moe.offload.source_root", "").strip()
        if not source_root:
            entries["session.moe.offload.source_root"] = str(package)
        elif not Path(source_root).is_absolute():
            entries["session.moe.offload.source_root"] = str((package / source_root).resolve())
    popularity = entries.get("session.moe.offload.popularity_file", "").strip()
    if popularity and not Path(popularity).is_absolute():
        entries["session.moe.offload.popularity_file"] = str((package / popularity).resolve())
    for key, value in entries.items():
        session_options.add_session_config_entry(key, value)
    cuda = ("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"})
    providers = [cuda if device == "cuda" else "CPUExecutionProvider"]
    return ort.InferenceSession(model.SerializeToString(), session_options, providers=providers)


def collect_moments(
    session, widths: dict[str, int], texts: list[np.ndarray], lookups: dict[str, Callable], device: str
) -> dict[str, np.ndarray]:
    """E[x x^T] of the tensors in `widths` over all rows of all texts.

    `widths` has the size of their last dimension. `lookups` has the functions that compute an input from the tokens.
    """
    capacity = (max(len(tokens) for tokens in texts) + 63) // 64 * 64
    dims = {"kv_capacity": capacity, "state_capacity": capacity // 4 + 1}
    inputs = {i.name: i for i in session.get_inputs()}
    states = {}
    for name, i in inputs.items():
        if name.startswith("past_"):
            shape = [d if isinstance(d, int) else dims.get(d, 1) for d in i.shape]
            states[name] = torch.zeros(shape, dtype=_TYPES[i.type][0], device=device)
    totals = {name: torch.zeros(width, width, device=device) for name, width in widths.items()}
    for number, tokens in enumerate(texts):
        rows = len(tokens)
        feeds = {
            "input_ids": tokens[None],
            "position_ids": np.arange(rows)[None],
            "committed_length": np.zeros(1),
            "sequence_length_minus_one": np.array([rows - 1]),
            "cumulative_sequence_lengths": np.array([0, rows]),
            "state_update_capture_count": np.zeros(1),
        }
        binding, bound = session.io_binding(), {}
        for name, i in inputs.items():
            if name in states:
                bound[name] = states[name].zero_()
            elif name in lookups:
                bound[name] = torch.as_tensor(lookups[name](tokens)).reshape(1, rows, -1).to(device, _TYPES[i.type][0])
            elif name in feeds:
                bound[name] = torch.from_numpy(feeds[name]).to(device, _TYPES[i.type][0])
            else:
                raise ValueError(f"the target graph has the unknown input {name}")
        for o in session.get_outputs():
            cache = _cache_input(o.name)
            bound[o.name] = bound[cache] if cache else torch.empty(1, rows, widths[o.name], dtype=_TYPES[o.type][0])
        for bind, values in ((binding.bind_input, inputs.values()), (binding.bind_output, session.get_outputs())):
            for i in values:
                bound[i.name] = tensor = bound[i.name].to(device)
                bind(i.name, device, 0, _TYPES[i.type][1], list(tensor.shape), tensor.data_ptr())
        if device == "cuda":
            torch.cuda.synchronize()
        session.run_with_iobinding(binding)
        for name, width in widths.items():
            values = bound[name].reshape(rows, width).float()
            totals[name].addmm_(values.T, values)
        print(f"text {number + 1} of {len(texts)}: {rows} tokens", flush=True)
    if invalid := [name for name, total in totals.items() if not torch.isfinite(total).all()]:
        raise ValueError(f"not finite: {', '.join(invalid)}")
    count = sum(len(tokens) for tokens in texts)
    return {name: (total / count).cpu().numpy() for name, total in totals.items()}


def read_texts(path: Path, tokenizer, max_tokens: int) -> list[np.ndarray]:
    """The first `max_tokens` token IDs of every text."""
    texts = []
    with open(path, encoding="utf-8") as file:
        lines = [(number, line) for number, line in enumerate(file, 1) if line.strip()]
    for number, line in lines:
        try:
            record = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"line {number} of {path}: {exc}") from exc
        if "tokens" in record:
            tokens = record["tokens"]
        elif "text" in record:
            tokens = tokenizer.encode(record["text"], add_special_tokens=False)
        elif "messages" in record:
            chat = tokenizer.apply_chat_template(record["messages"], tokenize=False)
            tokens = tokenizer.encode(chat, add_special_tokens=False)
        else:
            raise ValueError(f"line {number} of {path} has none of the keys messages, text and tokens")
        if tokens:
            texts.append(np.array(tokens[:max_tokens], dtype=np.int64))
    if not texts:
        raise ValueError(f"{path} has no texts")
    return texts


def calibrate_package(
    package: Path,
    texts: Path,
    out: Path,
    max_tokens: int = 2048,
    profile: str | None = None,
    provider: Path | None = None,
    device: str = "cuda",
    *,
    trust_custom_ops: bool = False,
    trusted_custom_ops_dirs: Iterable[Path] = (),
) -> None:
    import onnxruntime as ort  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    package = Path(package).resolve()
    config = json.loads((package / "genai_config.json").read_text(encoding="utf-8"))
    normalize_qwen4_graph_section(config["model"])
    decoder = decoder_config(config, profile)
    decoder_rel = package_relative_name(decoder["filename"], "model.decoder.filename")
    target = resolve_inside_root(package, decoder_rel, "model.decoder.filename")
    if not target.is_file():
        raise FileNotFoundError(f"Missing target decoder graph in {package}: {decoder_rel}")
    ple_rel = package_relative_name(config["model"]["qwen4_graph"]["ple_table"], "model.qwen4_graph.ple_table")
    ple_path = resolve_inside_root(package, ple_rel, "model.qwen4_graph.ple_table")
    sequences = read_texts(texts, AutoTokenizer.from_pretrained(str(package)), max_tokens)

    model = onnx.load(target, load_external_data=False)
    validate_model_external_data(package, model, decoder_rel)
    weights, tensors = _Weights(target.parent, package_root=package), {t.name: t for t in model.graph.initializer}
    sources, widths, digests = {}, {}, {}
    for node, _ in dense_projections(model.graph):
        weight, scales = (tensors[name] for name in node.input[1:3])
        name = weight.name.removesuffix(".qweight")
        digests[name] = weight_digest(weights.rows(weight, np.uint8), weights.rows(scales, np.uint16))
        sources[name] = node.input[0]
        widths[node.input[0]] = weight.dims[1] * weight.dims[2]
    if not sources:
        raise ValueError(f"{target} has none of the dense projections of a Qwen4-35B-A3B package")
    count = sum(len(tokens) for tokens in sequences)
    print(f"{len(sources)} projections, {len(sequences)} texts, {count} tokens", flush=True)

    capture_graph(model, list(widths))
    ngrams = NgramTable(ple_path, package_root=package)
    lookups = {i.name: ngrams.embeddings for i in model.graph.input if i.name.startswith("ple_embeddings.")}
    ep_dirs = (provider.resolve().parent,) if provider is not None else ()
    if any(i.name == "inputs_embeds" for i in model.graph.input):
        embedding = create_embedding_session(
            ort,
            package,
            allow_custom_ops=trust_custom_ops,
            ep_dirs=ep_dirs,
            trusted_dirs=trusted_custom_ops_dirs,
        )
        lookups["inputs_embeds"] = lambda tokens: run_embeddings(ort, *embedding, tokens[None], device)
    if provider is not None:
        ort.register_execution_provider_library("CUDAExecutionProvider", str(provider))
    session = create_session(
        ort,
        package,
        target,
        model,
        decoder.get("session_options", {}),
        device,
        allow_custom_ops=trust_custom_ops,
        ep_dirs=ep_dirs,
        trusted_dirs=trusted_custom_ops_dirs,
    )
    moments = collect_moments(session, widths, sequences, lookups, device)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_moments(out, {name: moments[source] for name, source in sources.items()}, digests, count)
    print(f"wrote {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", type=Path, required=True, help="package with INT8 dense projections")
    parser.add_argument("--texts", type=Path, required=True, help="calibration texts, one JSON object per line")
    parser.add_argument("--out", type=Path, required=True, help="statistics file to write")
    parser.add_argument("--max-tokens", type=int, default=2048, help="tokens used of every text (default: 2048)")
    parser.add_argument(
        "--runtime-profile",
        metavar="ID",
        help="runtime profile of the package to run it with, such as one that offloads experts (default: none)",
    )
    parser.add_argument(
        "--provider",
        type=Path,
        default=os.environ.get("QWEN_PROVIDER"),
        help="plugin CUDA execution provider library (default: $QWEN_PROVIDER, else that of the onnxruntime package)",
    )
    parser.add_argument(
        "--trust-custom-ops",
        action="store_true",
        help="allow loading custom-op libraries configured in genai_config.json from the package folder, --provider "
        "directory, or current working directory",
    )
    parser.add_argument(
        "--allow-custom-ops-dir",
        type=Path,
        action="append",
        default=[],
        metavar="DIR",
        help="extra trusted directory from which custom-op libraries configured in genai_config.json may be loaded "
        "(repeatable)",
    )
    args = parser.parse_args()
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    try:
        calibrate_package(
            args.package.resolve(),
            args.texts,
            args.out,
            args.max_tokens,
            args.runtime_profile,
            args.provider,
            trust_custom_ops=args.trust_custom_ops,
            trusted_custom_ops_dirs=args.allow_custom_ops_dir,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
