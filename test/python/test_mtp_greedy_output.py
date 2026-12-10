# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import importlib.util
import json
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

    probability_graph = tmp_path / "probability.onnx"
    module.add_greedy_probability(destination, probability_graph, "logits")
    onnx.checker.check_model(probability_graph)
    confidence = ReferenceEvaluator(str(probability_graph)).run(
        ["next_token_probability"], {"input": logits}
    )[0]
    fp32 = logits.astype(np.float32)
    expected = 1 / np.exp(fp32 - fp32.max(axis=-1, keepdims=True)).sum(axis=-1, keepdims=True)
    np.testing.assert_allclose(confidence, expected, rtol=1e-6)


@pytest.mark.parametrize(
    ("use_graph_tokens", "exercise_rejection", "threshold", "width"),
    [
        (False, False, 0, 2),
        (True, False, 0, 2),
        (True, True, 0, 2),
        (True, False, 0.5, 1),
        (True, False, 1, 1),
        (True, False, 0.5, 3),
        (True, False, 0.6, 3),
        (True, False, 1, 3),
    ],
)
def test_mtp_greedy_cpu(tmp_path, use_graph_tokens, exercise_rejection, threshold, width):
    og = pytest.importorskip("onnxruntime_genai")
    from onnx import TensorProto as T
    from onnx import helper as h
    from onnx import numpy_helper

    def value(name, dtype, *shape):
        return h.make_tensor_value_info(name, dtype, shape)

    def save_model(is_head):
        path = tmp_path / ("head" if is_head else "target")
        path.mkdir()
        outputs = {"logits": "logits", "hidden_states": "hidden_out"}
        inputs = [value("input_ids", T.INT32, 1, "rows")]
        nodes = [h.make_node("Gather", ["table", "input_ids"], ["logits"])]
        if is_head:
            inputs.append(value("hidden_states", T.FLOAT, 1, "rows", 1))
            nodes.append(h.make_node("Identity", ["hidden_states"], ["hidden_out"]))
        else:
            nodes.extend(
                [
                    h.make_node("Cast", ["input_ids"], ["floats"], to=T.FLOAT),
                    h.make_node("Unsqueeze", ["floats", "axis"], ["hidden_out"]),
                ]
            )
        graph_outputs = [value("logits", T.FLOAT, 1, "rows", 10), value("hidden_out", T.FLOAT, 1, "rows", 1)]
        if use_graph_tokens:
            nodes.append(h.make_node("ArgMax", ["logits"], ["next_tokens"], axis=-1, keepdims=1))
            graph_outputs.append(value("next_tokens", T.INT64, 1, "rows", 1))
        table = np.eye(10, dtype=np.float32)[np.minimum(np.arange(10) + 1, 9)]
        if is_head and exercise_rejection:
            table[3] = np.eye(10, dtype=np.float32)[8]
        constants = [numpy_helper.from_array(table, "table")]
        if is_head:
            if threshold:
                outputs["greedy_token_probability"] = "custom_probability"
                confidence = np.full((10, 1), 0.9, dtype=np.float32)
                confidence[5] = 0.25  # A draft carried into the next round by DraftTwo.
                confidence[8] = 0.5   # The threshold is inclusive.
                if width > 1:
                    confidence[3] = 0.25  # Always send the first draft to verification.
                    confidence[4] = 0.25  # Truncate the first round before its second draft.
                    confidence[7] = 0.5   # Let the second round extend through its third draft.
                    confidence[9] = 0.25  # In the last round, do not propose past EOS.
                constants.append(numpy_helper.from_array(confidence, "confidence"))
                nodes.append(h.make_node("Gather", ["confidence", "input_ids"], ["custom_probability"]))
                graph_outputs.append(value("custom_probability", T.FLOAT, 1, "rows", 1))
        else:
            constants.append(h.make_tensor("axis", T.INT64, [1], [2]))
        graph = h.make_graph(nodes, "mtp_test", inputs, graph_outputs, constants)
        onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=9), path / "model.onnx")
        config = {
            "model": {
                "type": "qwen3_5_text",
                "vocab_size": 10,
                "context_length": 12,
                "eos_token_id": 9,
                "pad_token_id": 0,
                "decoder": {
                    "filename": "model.onnx",
                    "num_hidden_layers": 0,
                    "hidden_size": 1,
                    "head_size": 1,
                    "num_key_value_heads": 1,
                    "num_attention_heads": 1,
                    "inputs": {
                        "input_ids": "input_ids",
                        **({"hidden_states": "hidden_states"} if is_head else {}),
                    },
                    "outputs": outputs,
                },
                "mtp": {
                    "main_hidden_states": "hidden_out",
                    "outputs": {"hidden_states": "hidden_out"},
                },
            },
            "search": {"max_length": 10, "past_present_share_buffer": False, "chunk_size": 1 if exercise_rejection else 0},
        }
        (path / "genai_config.json").write_text(json.dumps(config), encoding="utf-8")
        return og.Model(str(path))

    target, head = save_model(False), save_model(True)
    params = og.GeneratorParams(target)
    params.set_speculative_options(max_draft_tokens=width)
    with pytest.raises(RuntimeError, match="between 0 and 1"):
        params.set_speculative_options(mtp_draft_confidence_threshold=1.1)
    if threshold:
        params.set_speculative_options(mtp_draft_confidence_threshold=threshold)
        params.set_search_options(do_sample=True, temperature=1.0)
        with pytest.raises(RuntimeError, match="requires greedy decoding"):
            og.MtpGenerator(target, head, params)
        params.set_search_options(do_sample=False)
        assert params.get_speculative_options()["mtp_draft_confidence_threshold"] == pytest.approx(threshold)
    elif not use_graph_tokens:
        params.set_speculative_options(max_draft_tokens=1, mtp_draft_confidence_threshold=0.5)
        with pytest.raises(RuntimeError, match="greedy_token_probability"):
            og.MtpGenerator(target, head, params)
        params.set_speculative_options(max_draft_tokens=2, mtp_draft_confidence_threshold=0)
    generator = og.MtpGenerator(target, head, params)
    generator.append_tokens(np.array([1, 2], dtype=np.int32))
    for token in range(3, 10):
        assert not generator.is_done()
        generator.generate_next_token()
        np.testing.assert_array_equal(generator.get_sequence(), np.arange(1, token + 1))
    assert generator.is_done()
    stats = generator.get_stats()
    if threshold and width > 1:
        expected_rounds, expected_drafts, expected_head_calls = {
            0.5: (2, 4, 5),
            0.6: (3, 4, 7),
            1: (3, 3, 6),
        }[threshold]
        assert stats["rounds"] == stats["target_forward_passes"] == expected_rounds
        assert stats["draft_tokens_proposed"] == stats["draft_tokens_accepted"] == expected_drafts
        assert stats["draft_forward_passes"] == expected_head_calls
    elif threshold == 1:
        assert stats["draft_tokens_accepted"] == stats["draft_tokens_evaluated"] == 0
    elif threshold == 0.5:
        assert stats["rounds"] - stats["draft_tokens_proposed"] == 1
        assert stats["draft_tokens_accepted"] == 3
        assert stats["target_forward_passes"] == stats["rounds"]
    else:
        assert stats["draft_tokens_accepted"] > 0
    assert stats["correction_tokens"] == int(exercise_rejection)
