# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Weight-only quantization of the Qwen4 DSpine2 drafter: INT4 / INT8 ``MatMulNBits`` in place of BF16 GEMMs.

The drafter streams ~3.2 GB of BF16 weights per step, and at 7 rows its GEMMs are memory bound: ORT's prepacked SM80
fpA_intB ``MatMulNBits`` (block 32, symmetric, ``weight_prepacked=1``) reads a quarter (INT4) or half (INT8) of the bytes
and is up to 3x faster than the BF16 ``Gemm``. This module holds

* :class:`QuantPolicy`: which weight gets how many bits, selected by the parameter names of
  :class:`dspine2_onnx.Dspine2Onnx` (``lm_head_w``, ``layers_0_mlp_w_gu``, ``qsp_hops_2_router_w`` ...);
* :func:`quantize_model` / :func:`quantize_onnx`: the post-export pass that rewrites every ``Gemm(x, W, transB=1)`` with a
  constant BF16 weight (an initializer or a row slice of one) and a BF16 activation into a prepacked ``MatMulNBits``;
  everything else (gathers, FP32 matmuls, batched matmuls, weights inside the fused ``com.dspine2`` kernels) is untouched;
* :func:`fake_quantize_draft`: the same quantize-dequantize applied to the PyTorch reference, so that the acceptance
  length (``dspine2_tf_eal.py --quant``) of a policy is measured before a package is built.

Command line (the input is the output of ``dspine2_onnx.export_onnx``, whose initializers carry parameter names)::

  python dspine2_quantize.py drafter.onnx drafter_q.onnx --policy p1
  python dspine2_quantize.py drafter.onnx drafter_q.onnx --policy "lm_head_w=4,layers_*_mlp_*=4,*=8"
"""

from __future__ import annotations

import argparse
import contextlib
import fnmatch
import importlib.util
import json
import shutil
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
BLOCK = 32
PRESETS = {
    "none": "",
    "p1": "lm_head_w=4",  # the 248K x 2048 shortlist projection alone: the largest GEMM, re-ranked in BF16 afterwards
    # Includes gdn_w_all_*, the 17-row GEMM of the fused GDN ops: MatMulNBits serves 17..24 rows of its shape with the
    # tensor-core GEMV (int4_tc_gemv.cuh); an ONNX Runtime without that takes a CUTLASS tactic that is slower than BF16
    # (keep those three weights with "gdn_w_all_*=16,*=4").
    "int4": "*=4",
    "int8": "*=8",
}
# weights that are gathered, multiplied in FP32 or batched: never MatMulNBits operands
NEVER = frozenset({"embed_w", "emb_core", "si_up", "w_ctx_inject_5_t", "probs_5x6_t"})
# the six GEMV weights of the fused tail steps (dspine2_ops/regions/tail.py): consumed inside one custom op, so the post-export
# pass cannot see them; QuantPolicy.tail_int4() tells the exporter to hand them to that op packed as 4-bit instead
TAIL_WEIGHTS = ("innov_down_w", "innov_up_w", "tail_w_gu", "tail_down_w", "tail_w_qkv", "tail_pfx_o_w")


def _quant_utils():
    """``muse_glimmer/quant_utils.py`` (flat module name clash with the other packages' quant_utils: load by path)."""

    name = "muse_glimmer_quant_utils"
    if name not in sys.modules:
        models = str(REPO / "src" / "python" / "py" / "models")
        if models not in sys.path:
            sys.path.append(models)  # quantization.cuda_quantizer, used by prepack_sm80
        spec = importlib.util.spec_from_file_location(name, HERE.parent / "muse_glimmer" / "quant_utils.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


@dataclass(frozen=True)
class QuantPolicy:
    """Bits (4, 8 or 16 = keep BF16) per weight name. ``rules`` are ``(fnmatch pattern, bits)`` pairs, the first match wins.

    ``method`` selects the 4-bit scale search: ``mse`` (the scale of each 32-weight block minimizes its squared error) or
    ``max`` (the signed block maximum, MLAS' default). 8-bit weights always use ``max``."""

    rules: tuple[tuple[str, int], ...] = ()
    method: str = "mse"

    @staticmethod
    def parse(spec: str, method: str = "mse") -> QuantPolicy:
        """``spec`` is a comma separated list of ``pattern=bits`` rules and :data:`PRESETS` names, e.g.
        ``lm_head_w=4,layers_*_qsa_*=8,int4``; ``none`` or the empty string keep everything in BF16."""

        rules: list[tuple[str, int]] = []
        for item in filter(None, (part.strip() for part in spec.split(","))):
            if item in PRESETS:
                rules.extend(QuantPolicy.parse(PRESETS[item]).rules)
                continue
            pattern, sep, bits = item.rpartition("=")
            if not sep or not pattern or bits not in ("4", "8", "16"):
                raise ValueError(f"bad quantization rule {item!r}: expected <name pattern>=<4|8|16> or one of {list(PRESETS)}")
            rules.append((pattern, int(bits)))
        if method not in ("mse", "max"):
            raise ValueError(f"unknown 4-bit method {method!r}")
        return QuantPolicy(tuple(rules), method)

    def bits(self, name: str) -> int:
        if name in NEVER:
            return 16
        for pattern, bits in self.rules:
            if fnmatch.fnmatchcase(name, pattern):
                return bits
        return 16

    def tail_int4(self) -> bool:
        """Whether the fused tail steps get their six weights (:data:`TAIL_WEIGHTS`) as 4-bit: all six must resolve to 4 bits,
        and a mix is an error because the 4-bit tail kernel packs all six or none."""

        bits = {self.bits(name) for name in TAIL_WEIGHTS}
        if 4 in bits and len(bits) > 1:
            raise ValueError(f"the fused tail takes its weights {TAIL_WEIGHTS} all as 4-bit or all as BF16, got bits {sorted(bits)}")
        return bits == {4}

    def describe(self) -> str:
        return ",".join(f"{pattern}={bits}" for pattern, bits in self.rules) + f" ({self.method})" if self.rules else "none"


def quantizable(shape, dtype, bits: int) -> bool:
    """A 2-D BF16 ``[N, K]`` weight that the prepacked SM80 kernels accept."""

    return (
        len(shape) == 2 and dtype == torch.bfloat16 and bits in (4, 8) and _quant_utils().sm80_prepack_supported(shape[0], shape[1], bits, BLOCK)
    )


def quantize_weight(weight: torch.Tensor, bits: int, method: str = "mse", rows_per_chunk: int = 16384):
    """``weight`` [N, K] -> ``(codes [N, K/32, 32 * bits / 8] uint8, scales [N, K/32] bf16)`` in MatMulNBits' offset layout
    (not yet prepacked). Row chunks bound the GPU memory of the 248K-row projection."""

    qu = _quant_utils()
    packed, scales = [], []
    for start in range(0, weight.shape[0], rows_per_chunk):
        part = weight[start : start + rows_per_chunk]
        if bits == 4 and method == "mse":
            code, scale = qu.quantize_int4_mse(part, BLOCK, torch.bfloat16)
        else:
            code, scale = qu.quantize_blockwise(part, bits, BLOCK, torch.bfloat16)
        packed.append(code)
        scales.append(scale)
    return torch.cat(packed), torch.cat(scales)


def dequantize_weight(codes: torch.Tensor, scales: torch.Tensor, bits: int) -> torch.Tensor:
    return _quant_utils().dequantize_blockwise(codes, scales, bits)


def fake_quantize(weight: torch.Tensor, bits: int, method: str = "mse") -> torch.Tensor:
    """Quantize-dequantize of ``weight`` with exactly the encoding of the package, in ``weight.dtype`` on its device."""

    codes, scales = quantize_weight(weight, bits, method)
    return dequantize_weight(codes, scales, bits).to(weight.device, weight.dtype)


# ----------------------------------------------------------------------------------------------------------------------
# PyTorch reference (TF-EAL policy studies)
# ----------------------------------------------------------------------------------------------------------------------


def iter_draft_tensors(draft):
    """``(name, tensor)`` of every tensor of a :class:`dspine2_reference.DSpine2Draft`, named like the parameters of
    :class:`dspine2_onnx.Dspine2Onnx` (and so like the initializers of its export)."""

    def walk(obj, name):
        if isinstance(obj, torch.Tensor):
            yield name.replace(".", "_").replace("[", "_").replace("]", ""), obj
        elif isinstance(obj, dict):
            for key, value in obj.items():
                yield from walk(value, f"{name}_{key}")
        elif isinstance(obj, list):
            for index, value in enumerate(obj):
                yield from walk(value, f"{name}_{index}")

    for attribute, value in vars(draft).items():
        if attribute not in ("spec", "device", "topk"):
            yield from walk(value, attribute)


def fake_quantize_draft(draft, policy: QuantPolicy) -> dict[str, int]:
    """Applies ``policy`` to the reference ``draft`` in place; returns ``{name: bits}`` of the quantized weights.

    ``lm_head_w`` is also gathered (the tail re-ranks the shortlist with BF16 rows), so its quantized copy only replaces the
    weight of the p1 projection: ``dspine2_reference.F.linear`` is wrapped to swap it in."""

    import dspine2_reference as ref

    applied: dict[str, int] = {}
    swapped: dict[int, torch.Tensor] = {}
    seen: set[int] = set()
    for name, tensor in iter_draft_tensors(draft):
        bits = policy.bits(name)
        if id(tensor) in seen or not quantizable(tensor.shape, tensor.dtype, bits):
            continue
        seen.add(id(tensor))
        fake = fake_quantize(tensor, bits, policy.method)
        if name == "lm_head_w":
            swapped[id(tensor)] = fake
        else:
            tensor.copy_(fake)
        applied[name] = bits
    if swapped:

        class LinearSwap:
            """``torch.nn.functional`` with the quantized p1 weight."""

            def __init__(self, base):
                self._base = base

            def linear(self, x, weight, bias=None):
                return self._base.linear(x, swapped.get(id(weight), weight), bias)

            def __getattr__(self, attribute):
                return getattr(self._base, attribute)

        ref.F = LinearSwap(ref.F)
    return applied


# ----------------------------------------------------------------------------------------------------------------------
# ONNX pass
# ----------------------------------------------------------------------------------------------------------------------


def _as_torch(tensor) -> torch.Tensor:
    """An ``onnx_ir`` tensor (in-memory torch, external data or numpy) as a torch tensor."""

    raw = getattr(tensor, "raw", None)
    if isinstance(raw, torch.Tensor):
        return raw
    import onnx_ir as ir

    array = np.ascontiguousarray(tensor.numpy())
    if tensor.dtype == ir.DataType.BFLOAT16:
        return torch.from_numpy(array.view(np.uint16).copy()).view(torch.bfloat16)
    return torch.from_numpy(array.copy())


def _split_rows(value):
    """``(initializer value, row offset, row count)`` if ``value`` is an output of ``Split(initializer, axis=0)``."""

    node = value.producer()
    if node is None or node.op_type != "Split" or node.inputs[0] is None or node.inputs[0].const_value is None:
        return None
    source = node.inputs[0]
    axis = node.attributes.get_int("axis", 0)
    shape = source.const_value.shape
    if axis not in (0, -len(shape)):
        return None
    if len(node.inputs) > 1 and node.inputs[1] is not None:
        if node.inputs[1].const_value is None:
            return None
        sizes = [int(v) for v in node.inputs[1].const_value.numpy().reshape(-1)]
    elif "split" in node.attributes:
        sizes = list(node.attributes["split"].as_ints())
    else:
        count = len(node.outputs)
        if shape[0] % count:
            return None
        sizes = [shape[0] // count] * count
    index = list(node.outputs).index(value)
    return source, sum(sizes[:index]), sizes[index]


def _gemm_weight(node):
    """``(initializer value, row offset, rows)`` of the constant weight of a plain ``Gemm(x, W^T)`` (the weight is an
    initializer or a row slice of one made by a ``Split``), else None."""

    if node.op_type != "Gemm" or node.domain not in ("", "ai.onnx"):
        return None
    attributes = node.attributes
    if (
        attributes.get_int("transB", 0) != 1
        or attributes.get_int("transA", 0) != 0
        or attributes.get_float("alpha", 1.0) != 1.0
        or (len(node.inputs) > 2 and node.inputs[2] is not None)
    ):
        return None
    weight = node.inputs[1]
    if weight is None:
        return None
    if weight.const_value is not None:
        return weight, 0, weight.const_value.shape[0]
    return _split_rows(weight)


def quantize_model(model, policy: QuantPolicy) -> list[dict]:
    """Rewrites the constant-weight BF16 ``Gemm`` nodes of the ``onnx_ir`` ``model`` that ``policy`` selects into prepacked
    ``MatMulNBits`` (block 32, SM80 layout) and drops what nothing uses any more (the Splits, the BF16 weights). Returns one
    record per quantized weight: ``{"name", "rows", "shape", "bits", "nodes", "rel_error", "bf16_mb", "packed_mb"}``."""

    import ml_dtypes
    import onnx_ir as ir
    from onnx_ir.passes.common import RemoveUnusedNodesPass

    qu = _quant_utils()
    graph = model.graph
    records: dict[tuple, dict] = {}
    made: dict[tuple, tuple] = {}
    skipped: Counter = Counter()
    for node in list(graph):
        found = _gemm_weight(node)
        if found is None:
            continue
        source, offset, rows = found
        bits = policy.bits(source.name)
        if bits not in (4, 8):
            continue
        activation = node.inputs[0]
        full = tuple(source.const_value.shape)
        if len(full) != 2 or source.dtype != ir.DataType.BFLOAT16 or activation.dtype != ir.DataType.BFLOAT16:
            skipped["dtype or rank"] += 1
            continue
        n, k = rows, full[1]
        if not qu.sm80_prepack_supported(n, k, bits, BLOCK):
            skipped["shape"] += 1
            continue
        key = (source.name, offset, rows, bits)
        if key not in made:
            weight = _as_torch(source.const_value)[offset : offset + rows]
            codes, scales = quantize_weight(weight, bits, policy.method)
            rel_error = float(
                (dequantize_weight(codes, scales, bits).to(weight.device) - weight.float()).norm()
                / weight.float().norm().clamp_min(1e-12)
            )
            packed = qu.prepack_sm80(codes, n, k, bits)
            stem = f"{source.name}.q{bits}" + (f".r{offset}" if rows != full[0] else "")
            tensors = (
                ir.Tensor(packed.numpy(), name=f"{stem}.qweight"),
                ir.Tensor(scales.view(torch.int16).numpy().view(ml_dtypes.bfloat16), name=f"{stem}.scales"),
            )
            values = []
            for tensor in tensors:
                value = ir.val(tensor.name, dtype=tensor.dtype, shape=ir.Shape(list(tensor.shape)), const_value=tensor)
                graph.register_initializer(value)
                values.append(value)
            made[key] = tuple(values)
            records[key] = {
                "name": source.name,
                "rows": [offset, offset + rows],
                "shape": [n, k],
                "bits": bits,
                "nodes": 0,
                "rel_error": rel_error,
                "bf16_mb": n * k * 2 / 1e6,
                "packed_mb": (packed.numel() + 2 * scales.numel()) / 1e6,
            }
        new = ir.node(
            "MatMulNBits",
            [activation, *made[key]],
            attributes={"K": k, "N": n, "bits": bits, "block_size": BLOCK, "accuracy_level": 0, "weight_prepacked": 1},
            domain="com.microsoft",
            name=f"{node.name or node.outputs[0].name}/MatMulNBits",
        )
        new.outputs[0].dtype = node.outputs[0].dtype
        new.outputs[0].shape = node.outputs[0].shape
        ir.convenience.replace_nodes_and_values(graph, node, [node], [new], [node.outputs[0]], [new.outputs[0]])
        records[key]["nodes"] += 1
    if records:
        model.opset_imports.setdefault("com.microsoft", 1)
        RemoveUnusedNodesPass()(model)
    if skipped:
        print("quantize: skipped", dict(skipped), file=sys.stderr)
    return list(records.values())


def quantize_onnx(source: str | Path, target: str | Path, policy: QuantPolicy) -> list[dict]:
    """:func:`quantize_model` on the file ``source`` (+ external data); writes ``target`` and ``target + '.data'``."""

    import onnx
    import onnx_ir as ir

    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve():
        raise ValueError("source and target are the same file")
    target.parent.mkdir(parents=True, exist_ok=True)
    proto = onnx.load(str(source), load_external_data=False)
    data_files = {
        entry.value for tensor in proto.graph.initializer for entry in tensor.external_data if entry.key == "location"
    }
    del proto
    # onnx_ir (like onnx) refuses external data with several hard links, which packages made from links have
    shared = [name for name in data_files if (source.parent / name).stat().st_nlink > 1]
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".quantize-") as scratch:
        if shared:
            for name in {source.name, *data_files}:
                shutil.copyfile(source.parent / name, Path(scratch) / name)
            source = Path(scratch) / source.name
        model = ir.load(source)
        records = quantize_model(model, policy)
        ir.save(model, target, external_data=f"{target.name}.data")
    return records


def summarize(records: list[dict]) -> str:
    total_bf16 = sum(r["bf16_mb"] for r in records)
    total_packed = sum(r["packed_mb"] for r in records)
    lines = [
        f"{r['name']:34s} {r['shape'][0]:6d}x{r['shape'][1]:<6d} int{r['bits']} x{r['nodes']} rel.err {r['rel_error']:.4f}"
        f"  {r['bf16_mb']:8.1f} -> {r['packed_mb']:7.1f} MB"
        for r in sorted(records, key=lambda r: -r["bf16_mb"])
    ]
    lines.append(f"{len(records)} weights, {total_bf16:.0f} MB bf16 -> {total_packed:.0f} MB")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--policy", default="p1", help=f"rules or presets {list(PRESETS)}, see QuantPolicy.parse")
    parser.add_argument("--method", default="mse", choices=("mse", "max"), help="4-bit scale search")
    parser.add_argument("--report", type=Path, default=None, help="write the per-weight records as JSON")
    args = parser.parse_args()
    policy = QuantPolicy.parse(args.policy, args.method)
    with contextlib.suppress(AttributeError):
        torch.backends.cuda.matmul.allow_tf32 = False
    records = quantize_onnx(args.source, args.target, policy)
    print(summarize(records))
    if args.report:
        args.report.write_text(json.dumps({"policy": policy.describe(), "weights": records}, indent=1))


if __name__ == "__main__":
    main()
