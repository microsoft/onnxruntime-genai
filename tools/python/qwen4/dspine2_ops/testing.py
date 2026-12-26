# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Test and benchmark helpers of the DSpine2 custom ops (ORT CUDA plugin EP + libdspine2_ops.so + torch CUDA tensors).

Run python with torch AND onnxruntime importable, e.g. (the ORT build that matches the v2 packages)::

    export ORT_PY=$HOME/eval_work/py_ort_dspine2
    export PYTHONPATH=$ORT_PY:/tmp/dspine_work/pylib       # pylib: onnxscript / onnx_ir for the exporter
    export LD_LIBRARY_PATH=$ORT_PY/onnxruntime/capi:$HOME/cuda13.5/lib64:$HOME/cudnn9.29/lib
    export DSPINE2_OPS_LIB=/path/to/libdspine2_ops.so        # default: build/libdspine2_ops.so
    CUDA_VISIBLE_DEVICES=<gpu> /home/tlwu/venvs/ubtree/bin/python -m pytest -q -p no:cacheprovider tests/test_qsa.py

:class:`OpRunner` builds a one-node ONNX model for a custom op, :func:`export_module` exports a torch module that calls
fused ops (with the translation table of the drafter export) and :class:`GraphRunner` runs either one over device
tensors bound by raw pointer (no copies), eagerly or as a captured CUDA graph, exactly like the drafter session does.
"""

import os

import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper

DOMAIN = "com.dspine2"
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LIB = os.environ.get("DSPINE2_OPS_LIB", os.path.join(HERE, "build", "dspine2_ops.dll" if os.name == "nt" else "libdspine2_ops.so"))

ONNX_TYPE = {
    torch.float32: TensorProto.FLOAT,
    torch.bfloat16: TensorProto.BFLOAT16,
    torch.float16: TensorProto.FLOAT16,
    torch.int8: TensorProto.INT8,
    torch.uint8: TensorProto.UINT8,
    torch.int32: TensorProto.INT32,
    torch.int64: TensorProto.INT64,
    torch.bool: TensorProto.BOOL,
}

_plugin_registered = False


def cuda_ep_device():
    """The first CUDA device of the plugin CUDA EP (registered once per process)."""

    global _plugin_registered
    if not _plugin_registered:
        capi = os.path.join(os.path.dirname(ort.__file__), "capi")
        plugin = "onnxruntime_providers_cuda.dll" if os.name == "nt" else "libonnxruntime_providers_cuda.so"
        ort.register_execution_provider_library("CudaPlugin", os.path.join(capi, plugin))
        _plugin_registered = True
    devices = [d for d in ort.get_ep_devices() if d.ep_name == "CUDAExecutionProvider"]
    if not devices:
        raise RuntimeError("the CUDA plugin execution provider found no device")
    return devices[0]


def make_session(
    model: onnx.ModelProto | str,
    lib: str | None = None,
    cuda_graph: bool = False,
    config: dict[str, str] | None = None,
) -> ort.InferenceSession:
    """A CUDA-only session (no CPU fallback) with the custom-op library registered (``lib=False``: none). ``model`` is a
    ModelProto or the path of a model file (needed when the weights are external data). ``config`` adds session config
    entries, e.g. the
    ``ep.cuda.fpa_intb_*`` options of a package's drafter ``session_options`` (:func:`package_session_config`); the
    ``DSPINE2_SESSION_CONFIG`` environment variable names a ``genai_config.json`` whose drafter options apply by default."""

    options = ort.SessionOptions()
    if lib is not False:  # lib=False: a model of stock ops only
        options.register_custom_ops_library(os.path.abspath(lib or DEFAULT_LIB))
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    if config is None and os.environ.get("DSPINE2_SESSION_CONFIG"):
        config = package_session_config(os.environ["DSPINE2_SESSION_CONFIG"])
    for key, value in (config or {}).items():
        options.add_session_config_entry(key, value)
    options.log_severity_level = 3
    options.add_provider_for_devices([cuda_ep_device()], {"enable_cuda_graph": "1"} if cuda_graph else {})
    return ort.InferenceSession(model if isinstance(model, str) else model.SerializeToString(), options)


def package_session_config(genai_config: str) -> dict[str, str]:
    """The drafter's session config entries (``ep.cuda.*`` ...) of a package's ``genai_config.json``: the section of
    ``model.dspine2`` or ``model.dflash2`` without ``provider_options``."""

    import json

    with open(genai_config, encoding="utf-8") as handle:
        model = json.load(handle)["model"]
    options = (model.get("dspine2") or model["dflash2"])["session_options"]
    return {key: str(value) for key, value in options.items() if key != "provider_options" and not isinstance(value, bool)}


def export_module(module: torch.nn.Module, example_inputs: tuple, fused=(), input_names=None, output_names=None):
    """Exports ``module`` (a torch module whose forward calls ``torch.ops.dspine2.*`` of the ``fused`` regions) with the
    dynamo exporter and the translation table of the drafter export; returns the ModelProto (weights embedded)."""

    import dspine2_onnx as onx

    module.eval()
    with torch.no_grad():
        program = torch.onnx.export(
            module,
            tuple(example_inputs),
            dynamo=True,
            input_names=input_names,
            output_names=output_names,
            opset_version=21,
            optimize=True,
            custom_translation_table=onx.onnx_translation_table(tuple(fused)),
        )
    return program.model_proto


def outputs_like(tensors: dict[str, torch.Tensor]) -> dict[str, tuple]:
    """``{name: (shape, dtype)}`` of eager results, the ``outputs`` argument of the runners."""

    return {name: (tuple(t.shape), t.dtype) for name, t in tensors.items()}


class GraphRunner:
    """A model over device tensors: ``inputs`` maps the graph input names to CUDA tensors, ``outputs`` maps the output
    names to ``(shape, dtype)``. ``divisor`` scales :meth:`time_us` (the number of repeated ops in the graph)."""

    def __init__(self, model, inputs, outputs, lib=None, cuda_graph=False, divisor=1, report=None, config=None):
        self.inputs = inputs
        self.divisor = divisor
        self.cuda_graph = cuda_graph
        self.report = list(report if report is not None else outputs)
        self.out_tensors = {name: torch.zeros(shape, dtype=dtype, device="cuda") for name, (shape, dtype) in outputs.items()}
        self.session = make_session(model, lib, cuda_graph, config)
        self.binding = self.session.io_binding()
        for name, tensor in inputs.items():
            self.binding.bind_input(name, "cuda", 0, ONNX_TYPE[tensor.dtype], list(tensor.shape), tensor.data_ptr())
        for name, tensor in self.out_tensors.items():
            self.binding.bind_output(name, "cuda", 0, ONNX_TYPE[tensor.dtype], list(tensor.shape), tensor.data_ptr())

    def run(self) -> dict[str, torch.Tensor]:
        """Runs once and returns a clone of every reported output."""

        # a captured graph needs the warm-up runs of the ORT CUDA EP before it is recorded
        for _ in range(3 if self.cuda_graph else 1):
            torch.cuda.synchronize()
            self.session.run_with_iobinding(self.binding)
        torch.cuda.synchronize()
        return {name: self.out_tensors[name].clone() for name in self.report}

    def time_us(self, runs: int = 200) -> float:
        """Median wall time of one run divided by ``divisor`` (use ``cuda_graph=True``; launch overhead of the host
        thread is then out of the measurement)."""

        import time

        self.run()
        samples = []
        for _ in range(runs):
            torch.cuda.synchronize()
            start = time.perf_counter()
            self.session.run_with_iobinding(self.binding)
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - start) * 1e6 / self.divisor)
        samples.sort()
        return samples[len(samples) // 2]


class OpRunner(GraphRunner):
    """One custom-op node ``op_type`` over device tensors.

    ``inputs`` maps the input names (in node order) to CUDA tensors, ``outputs`` maps the output names to
    ``(shape, dtype)``; ``attrs`` are node attributes (float, int, str or lists of them). With ``repeat=N`` the node is
    instantiated N times over the same inputs (distinct output buffers), so the time of one replay divided by N is the
    cost of the op inside a long kernel chain (see :meth:`GraphRunner.time_us`).
    """

    def __init__(self, op_type, inputs, outputs, attrs=None, lib=None, cuda_graph=False, repeat=1, domain=DOMAIN):
        nodes, graph_outputs, all_outputs, first = [], [], {}, []
        for r in range(repeat):
            names = []
            for name, (shape, dtype) in outputs.items():
                full = name if repeat == 1 else f"{name}__{r}"
                names.append(full)
                all_outputs[full] = (shape, dtype)
                graph_outputs.append(helper.make_tensor_value_info(full, ONNX_TYPE[dtype], list(shape)))
            first = first or names
            nodes.append(helper.make_node(op_type, list(inputs), names, domain=domain, **(attrs or {})))
        graph = helper.make_graph(
            nodes,
            f"{op_type}_test",
            [helper.make_tensor_value_info(n, ONNX_TYPE[t.dtype], list(t.shape)) for n, t in inputs.items()],
            graph_outputs,
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid(domain, 1)])
        model.ir_version = 10
        super().__init__(model, inputs, all_outputs, lib, cuda_graph, divisor=repeat, report=first)
        self.report_names = dict(zip(first, outputs))

    def run(self) -> dict[str, torch.Tensor]:
        """Runs once and returns the outputs of the first instance (a clone per output, under the op's output names)."""

        results = super().run()
        return {self.report_names[full]: tensor for full, tensor in results.items()}
