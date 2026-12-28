# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""ONNX graph, external-data and checkpoint helpers shared by build_package.py and build_dflash2.py.

Kept apart from both builders so neither imports the other at module level.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper
from quant_utils import short_scales
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
# quant_utils.prepack_sm80 imports the model builder's quantization package.
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "src" / "python" / "py" / "models"))

# The target checkpoint and the epsilon of its RMS norms (the embedding's weightless norm included).
MODEL = Path("/data/models/Muse-Glimmer-1.5-30B")
RMS_EPS = 1e-5
ALIGN = 4096

BF16 = TensorProto.BFLOAT16
F16 = TensorProto.FLOAT16
F32 = TensorProto.FLOAT
I64 = TensorProto.INT64
I32 = TensorProto.INT32
MS = "com.microsoft"


# ---------------------------------------------------------------------------------------------
# INT4 scales of an existing package


def int4_scale_tensors(model_path: Path):
    """Yields (name, data file, byte offset, scales) of the BF16 / FP16 scales that model_path's INT4 MatMulNBits nodes
    keep as external data."""
    model = onnx.load(str(model_path), load_external_data=False)
    inits = {t.name: t for t in model.graph.initializer}
    seen = set()
    for node in model.graph.node:
        bits = next((a.i for a in node.attribute if a.name == "bits"), 4)
        if node.op_type != "MatMulNBits" or bits != 4 or node.input[2] in seen:
            continue
        seen.add(node.input[2])
        tensor = inits[node.input[2]]
        dtype = {BF16: torch.bfloat16, F16: torch.float16}.get(tensor.data_type)
        if dtype is None or tensor.data_location != TensorProto.EXTERNAL:
            continue
        ext = {e.key: e.value for e in tensor.external_data}
        data, offset = model_path.parent / ext["location"], int(ext.get("offset", 0))
        raw = np.fromfile(data, dtype=np.int16, count=int(ext["length"]) // 2, offset=offset)
        yield tensor.name, data, offset, torch.from_numpy(raw).view(dtype)


def has_short_scales(model_path: Path) -> bool:
    """Whether every INT4 scale of a graph is short (quant_utils.short_scales). Graphs from before short scales keep the full
    BF16 / FP16 ones, and a parity reference has to dequantize with the same scales."""
    return all(
        torch.equal(scales.view(torch.int16), short_scales(scales).view(torch.int16))
        for _, _, _, scales in int4_scale_tensors(model_path)
    )


# ---------------------------------------------------------------------------------------------
# Checkpoint and external data
# ---------------------------------------------------------------------------------------------


class Checkpoint:
    def __init__(self, model_dir: Path):
        self.dir = model_dir
        self.index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
        self._open = {}
        self._safe_open = safe_open

    def get(self, name: str) -> torch.Tensor:
        f = self.index[name]
        if f not in self._open:
            self._open[f] = self._safe_open(str(self.dir / f), framework="pt")
        return self._open[f].get_tensor(name)

    def layer(self, i: int, suffix: str) -> torch.Tensor:
        return self.get(f"model.language_model.layers.{i}.{suffix}")


class QatCheckpoint(Checkpoint):
    """The official quantization-aware-trained checkpoint (meta-models/Muse-Glimmer-1.5-30B-INT4, `fractional_q4`):
    `<module>.weight` of every packed module dequantizes exactly to the trained BF16 weight,
    ((q + offset) * scale) per group of 256 (packed_quant_config.json); other tensors are read as stored."""

    GROUP = 256

    def get(self, name: str) -> torch.Tensor:
        base = name[: -len(".weight")] if name.endswith(".weight") else None
        if base is None or f"{base}.weight_packed" not in self.index:
            return super().get(name)
        packed = super().get(f"{base}.weight_packed")
        scale = super().get(f"{base}.weight_scale").float()
        offset = super().get(f"{base}.weight_offset").float()
        n = packed.shape[0]
        q = torch.stack([packed & 0x0F, packed >> 4], dim=-1).reshape(n, -1).float()
        q = q.view(n, -1, self.GROUP) + offset[..., None]
        return (q * scale[..., None]).view(n, -1).to(torch.bfloat16)


class Nvfp4Checkpoint(Checkpoint):
    """The official NVFP4 checkpoint (meta-models/Muse-Glimmer-1.5-30B-NVFP4, ModelOpt): E2M1 codes [N, K / 2], low nibble
    first, one E4M3 scale per 16 values and one FP32 scale per tensor. `nvfp4` returns them as stored; `get` of a quantized
    weight dequantizes it."""

    BLOCK = 16
    MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

    def nvfp4(self, modules: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(codes, block scales as E4M3 bytes, tensor scale) of modules stacked along N, which must share their tensor
        scale (ModelOpt gives the projections that are served fused the same one)."""
        codes, scales, tensor_scales = [], [], []
        for module in modules:
            codes.append(super().get(f"{module}.weight"))
            scales.append(super().get(f"{module}.weight_scale").view(torch.uint8))
            tensor_scales.append(super().get(f"{module}.weight_scale_2").reshape(()))
            if codes[-1].dtype != torch.uint8:
                raise ValueError(f"{module} is not stored as NVFP4")
        if any(not torch.equal(t, tensor_scales[0]) for t in tensor_scales):
            raise ValueError(f"{modules} do not share their NVFP4 tensor scale")
        return torch.cat(codes), torch.cat(scales), tensor_scales[0]

    def input_scale(self, module: str) -> torch.Tensor | None:
        name = f"{module}.input_scale"
        return super().get(name).float().reshape(()) if name in self.index else None

    def dequantized(self, module: str, rows: slice | None = None) -> torch.Tensor:
        """FP32 rows (default: all) of a quantized weight."""
        rows = rows or slice(None)
        codes = super().get(f"{module}.weight")[rows].long()
        scales = super().get(f"{module}.weight_scale")[rows].float()
        table = torch.tensor([*self.MAGNITUDES, *(-m for m in self.MAGNITUDES)])
        values = table[torch.stack([codes & 15, codes >> 4], dim=-1).reshape(codes.shape[0], -1)]
        values = values.view(codes.shape[0], -1, self.BLOCK) * scales[..., None]
        return values.view(codes.shape[0], -1) * super().get(f"{module}.weight_scale_2").float()

    def get(self, name: str) -> torch.Tensor:
        module = name.removesuffix(".weight")
        if module != name and f"{module}.weight_scale_2" in self.index:
            return self.dequantized(module)
        return super().get(name)


def open_checkpoint(model_dir: Path) -> Checkpoint:
    config = json.loads((model_dir / "config.json").read_text())
    method = (config.get("quantization_config") or {}).get("quant_method")
    if method == "fractional_q4":
        return QatCheckpoint(model_dir)
    if method == "modelopt":
        return Nvfp4Checkpoint(model_dir)
    if method is not None:
        raise ValueError(f"{model_dir}: unsupported quantization_config.quant_method {method!r}")
    return Checkpoint(model_dir)


def onnx_dtype(t: torch.Tensor) -> int:
    return {
        torch.bfloat16: BF16,
        torch.float32: F32,
        torch.float16: F16,
        torch.uint8: TensorProto.UINT8,
        torch.int8: TensorProto.INT8,
        torch.int32: I32,
        torch.int64: I64,
    }[t.dtype]


def tensor_bytes(t: torch.Tensor) -> bytes:
    t = t.detach().contiguous().cpu()
    if t.dtype == torch.bfloat16:
        t = t.view(torch.int16)
    return t.numpy().tobytes()


def write_new_text(path: Path, text: str):
    """Writes a package file to a fresh inode: package directories may hard-link each other's files."""
    path.unlink(missing_ok=True)
    path.write_text(text)


def copy_new(src: Path, dst: Path):
    dst.unlink(missing_ok=True)
    shutil.copy(src, dst)


class DataWriter:
    def __init__(self, path: Path):
        self.path = path
        path.unlink(missing_ok=True)  # a fresh inode: other packages may hard-link the file being replaced
        self.file = open(path, "wb")  # noqa: SIM115 (held across add() calls, closed by close())
        self.offset = 0

    def add(self, name: str, raw: bytes, dtype: int, dims) -> TensorProto:
        pad = (-self.offset) % ALIGN
        if pad:
            self.file.write(b"\0" * pad)
            self.offset += pad
        self.file.write(raw)
        tensor = TensorProto()
        tensor.name = name
        tensor.data_type = dtype
        tensor.dims.extend(int(d) for d in dims)
        tensor.data_location = TensorProto.EXTERNAL
        for key, value in (("location", self.path.name), ("offset", str(self.offset)), ("length", str(len(raw)))):
            entry = tensor.external_data.add()
            entry.key, entry.value = key, value
        self.offset += len(raw)
        return tensor

    def close(self):
        self.file.close()


class Graph:
    def __init__(self, writer: DataWriter):
        self.writer = writer
        self.nodes, self.initializers, self.inputs, self.outputs = [], [], [], []
        self._ids = {}
        self._consts = {}

    def name(self, prefix: str) -> str:
        n = self._ids.get(prefix, 0)
        self._ids[prefix] = n + 1
        return prefix if n == 0 else f"{prefix}_{n}"

    def op(self, op_type, inputs, name, n_out=1, domain=None, outputs=None, **attrs):
        name = self.name(name)
        outs = outputs if outputs is not None else [f"{name}/output_{i}" for i in range(n_out)]
        self.nodes.append(helper.make_node(op_type, list(inputs), list(outs), name=name, domain=domain, **attrs))
        return outs[0] if (outputs is None and n_out == 1) else outs

    def init(self, name: str, t: torch.Tensor, dtype: int | None = None, dims=None) -> str:
        dtype = onnx_dtype(t) if dtype is None else dtype
        dims = list(t.shape) if dims is None else list(dims)
        raw = tensor_bytes(t)
        if len(raw) <= 256:
            tensor = helper.make_tensor(name, dtype, dims, raw, raw=True)
        else:
            tensor = self.writer.add(name, raw, dtype, dims)
        self.initializers.append(tensor)
        return name

    def const(self, values, dtype=I64) -> str:
        arr = np.asarray(values)
        key = (tuple(arr.reshape(-1).tolist()), arr.shape, dtype)
        if key not in self._consts:
            torch_dtype = {
                I64: torch.int64,
                I32: torch.int32,
                F32: torch.float32,
                BF16: torch.bfloat16,
                F16: torch.float16,
            }[dtype]
            name = f"/const/{len(self._consts)}"
            self.init(name, torch.tensor(arr.tolist(), dtype=torch_dtype).reshape(arr.shape), dtype)
            self._consts[key] = name
        return self._consts[key]

    def input(self, name, dtype, shape):
        self.inputs.append(helper.make_tensor_value_info(name, dtype, shape))
        return name

    def output(self, name, dtype, shape):
        self.outputs.append(helper.make_tensor_value_info(name, dtype, shape))
        return name


def save_model(g: Graph, path: Path, graph_name: str):
    graph = helper.make_graph(g.nodes, graph_name, g.inputs, g.outputs, g.initializers)
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid(MS, 1)],
        producer_name="onnxruntime-genai muse_glimmer builder",
    )
    model.ir_version = 10
    path.unlink(missing_ok=True)  # a fresh inode, like DataWriter
    onnx.save(model, str(path))
    return model


def package_block_size(package: Path) -> int | None:
    """The Engine paged block size a package was built with (its KV cache inputs carry it): build_recipe.json's
    block_size, else engine.dynamic_batching.block_size of its genai_config.json; None for a package without either."""
    recipe = package / "build_recipe.json"
    if recipe.exists():
        saved = json.loads(recipe.read_text())
        if saved.get("block_size") is not None:
            return int(saved["block_size"])
    config = package / "genai_config.json"
    if config.exists():
        size = json.loads(config.read_text()).get("engine", {}).get("dynamic_batching", {}).get("block_size")
        if size is not None:
            return int(size)
    return None


def resolve_block_size(package: Path, requested: int | None, default: int = 128) -> int:
    """The paged block size for a command that updates an existing package: the package's own, which an explicit
    request must match (the exported drafter cache shapes and the config would disagree otherwise)."""
    existing = package_block_size(package)
    if existing is not None and requested is not None and requested != existing:
        raise ValueError(
            f"{package} was built with paged block size {existing}; --block-size {requested} does not match it"
        )
    return requested or existing or default
