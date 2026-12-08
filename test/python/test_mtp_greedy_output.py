# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import importlib.util
from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")


@pytest.mark.parametrize("vocab", [101, 1024])
def test_add_greedy_output(tmp_path, vocab):
    repo = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "add_mtp_greedy_output", repo / "tools/python/add_mtp_greedy_output.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    shape = ["batch", "sequence", vocab]
    helper = onnx.helper
    graph = helper.make_graph(
        [helper.make_node("Identity", ["input"], ["logits"])],
        "decoder",
        [helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT16, shape)],
        [helper.make_tensor_value_info("logits", onnx.TensorProto.FLOAT16, shape)],
    )
    source, destination = tmp_path / "source.onnx", tmp_path / "greedy.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 22)]), source)
    module.add_greedy_output(source, destination, "logits")
    onnx.checker.check_model(destination)

    from onnx.reference import ReferenceEvaluator

    logits = np.random.default_rng(42).standard_normal((2, 3, vocab)).astype(np.float16)
    logits[0, 0, [12, vocab - 2]] = 10
    reference = ReferenceEvaluator(str(destination))
    retained, tokens = reference.run(["logits", "next_tokens"], {"input": logits})
    np.testing.assert_array_equal(retained, logits)
    np.testing.assert_array_equal(tokens, logits.argmax(axis=-1, keepdims=True))
