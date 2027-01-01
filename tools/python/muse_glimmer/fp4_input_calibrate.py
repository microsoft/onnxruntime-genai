# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Input scales of the attention projections of an NVFP4 package (Recipe.attention_input_scales).

NVFP4 releases calibrate the activations of the MLP only. This measures the largest activation of every q/k/v/gate and
output projection of a package built without attention scales, on token sequences (a JSON list of lists of ids), and
writes {"<layer>.attn_qkv" | "<layer>.attn_o": scale}. A scale is the unit of the activations' E4M3 block scales; the
margin only moves their range, not their precision.

  python fp4_input_calibrate.py --onnx <NVFP4 package> --tokens <sequences.json> --out <scales.json>
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from pathlib import Path

import onnx
import torch
from onnx import TensorProto, helper
from ort_runner import OrtGlimmer

FP4_MAX = 448 * 6  # largest E4M3 block scale times the largest E2M1 value
GROUPS = {"qkvg_proj": "attn_qkv", "o_proj": "attn_o"}


def add_maxima(src: Path, dst: Path) -> dict[str, str]:
    """Copies the decoder graph with one output per attention projection: the largest magnitude of its input."""
    model = onnx.load(str(src), load_external_data=False)
    outputs = {}
    for node in list(model.graph.node):
        match = re.search(r"layers\.(\d+)/attn\.(\w+)\.qweight$", node.input[1]) if len(node.input) > 1 else None
        if node.op_type != "MatMulBlockQuantizedFp4Weight" or match is None:
            continue
        key = f"{match[1]}.{GROUPS[match[2]]}"
        name = f"input_max.{key}"
        model.graph.node.extend(
            [
                helper.make_node("Cast", [node.input[0]], [f"{name}.float"], to=TensorProto.FLOAT),
                helper.make_node("Abs", [f"{name}.float"], [f"{name}.abs"]),
                helper.make_node("ReduceMax", [f"{name}.abs"], [name], keepdims=0),
            ]
        )
        model.graph.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, []))
        outputs[key] = name
    if not outputs:
        raise ValueError(f"{src} has no NVFP4 attention projections")
    onnx.save_model(model, str(dst))
    return outputs


class Calibrator(OrtGlimmer):
    """Runs prompts and keeps the maximum of every `input_max.*` output."""

    def __init__(self, package: Path, outputs: dict[str, str], **kwargs):
        super().__init__(package, **kwargs)
        self.maxima = {name: torch.zeros((), device=self.device) for name in outputs.values()}
        self.step = {name: torch.zeros((), device=self.device) for name in self.maxima}

    def _bind(self, io, name, t, output=False):
        super()._bind(io, name, t, output)
        if name == "logits":
            for extra, value in self.step.items():
                super()._bind(io, extra, value, output=True)

    def forward(self, ids, logits_rows=None):
        logits = super().forward(ids, logits_rows)
        for name, value in self.step.items():
            self.maxima[name] = torch.maximum(self.maxima[name], value)
        return logits


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--tokens", type=Path, required=True, help="JSON list of token id lists")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-tokens", type=int, default=8192, help="tokens read of each sequence")
    ap.add_argument("--margin", type=float, default=1.25)
    ap.add_argument("--chunk", type=int, default=2048)
    args = ap.parse_args()
    sequences = json.loads(args.tokens.read_text())
    with tempfile.TemporaryDirectory(dir=args.onnx.parent, ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        for file in args.onnx.iterdir():
            if file.is_file() and file.name != "model.onnx":
                os.link(file, work / file.name)
        outputs = add_maxima(args.onnx / "model.onnx", work / "model.onnx")
        runner = Calibrator(work, outputs, max_tokens=args.max_tokens + args.chunk, chunk=args.chunk)
        for i, ids in enumerate(sequences):
            runner.past = 0
            for start in range(0, min(len(ids), args.max_tokens), args.chunk):
                runner.forward(ids[start : min(start + args.chunk, args.max_tokens)], [0])
            if i % 20 == 0:
                print(f"{i} / {len(sequences)}", flush=True)
        scales = {key: float(runner.maxima[name]) * args.margin / FP4_MAX for key, name in outputs.items()}
        del runner.sess
    args.out.write_text(json.dumps(scales, indent=1))
    print(f"wrote {len(scales)} scales to {args.out}")


if __name__ == "__main__":
    main()
