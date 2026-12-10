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


@pytest.mark.parametrize(("use_graph_tokens", "defer_replay"), [(False, False), (True, False), (True, True)])
def test_mtp_greedy_cpu(tmp_path, use_graph_tokens, defer_replay):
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
        inputs = [value("input_ids", T.INT32, 1, "rows"), value("position_ids", T.INT64, 3, 1, "rows")]
        nodes = [h.make_node("Gather", ["table", "input_ids"], ["logits"])]
        if is_head:
            inputs.append(value("hidden_states", T.FLOAT, 1, "rows", 1))
            inputs.append(value("past_sequence_length", T.INT32, 1))
            nodes[0].output[0] = "candidate_logits"
            nodes.append(h.make_node("Flatten", ["position_ids"], ["positions"], axis=0))
            nodes.append(h.make_node("Gather", ["positions", "first"], ["first_position"], axis=1))
            nodes.append(h.make_node("Cast", ["first_position"], ["first_position_i32"], to=T.INT32))
            nodes.append(h.make_node("Equal", ["past_sequence_length", "first_position_i32"], ["valid_past"]))
            nodes.append(h.make_node("Where", ["valid_past", "candidate_logits", "bad_logits"], ["logits"]))
            nodes.append(h.make_node("Identity", ["hidden_states"], ["hidden_out"]))
        else:
            inputs.append(value("rotary_history", T.INT64, 3, 1, "history"))
            nodes.extend(
                [
                    h.make_node("Cast", ["input_ids"], ["floats"], to=T.FLOAT),
                    h.make_node("Unsqueeze", ["floats", "axis"], ["hidden_out"]),
                ]
            )
        graph_outputs = [value("logits", T.FLOAT, 1, "rows", 10), value("hidden_out", T.FLOAT, 1, "rows", 1)]
        if use_graph_tokens:
            outputs["greedy_token_ids"] = "custom_ids"
            nodes.append(h.make_node("ArgMax", ["logits"], ["custom_ids"], axis=-1, keepdims=1))
            graph_outputs.append(value("custom_ids", T.INT64, 1, "rows", 1))
        table = np.eye(10, dtype=np.float32)[np.minimum(np.arange(10) + 1, 9)]
        if is_head and defer_replay:
            table[3] = np.eye(10, dtype=np.float32)[8]
        constants = [numpy_helper.from_array(table, "table")]
        if is_head:
            constants.extend([h.make_tensor("first", T.INT64, [], [0]), h.make_tensor("bad_logits", T.FLOAT, [], [0])])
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
                        "position_ids": "position_ids",
                        **(
                            {"hidden_states": "hidden_states", "past_sequence_length": "past_sequence_length"}
                            if is_head
                            else {"rotary_position_ids": "rotary_history"}
                        ),
                    },
                    "outputs": outputs,
                },
                "mtp": {
                    "main_hidden_states": "hidden_out",
                    "outputs": {"hidden_states": "hidden_out"},
                    "defer_target_replay": defer_replay,
                    **({"prefill_head": True} if defer_replay else {}),
                },
            },
            "search": {"max_length": 10, "past_present_share_buffer": False, "chunk_size": 1 if defer_replay else 0},
        }
        (path / "genai_config.json").write_text(json.dumps(config), encoding="utf-8")
        return og.Model(str(path))

    target, head = save_model(False), save_model(True)
    params = og.GeneratorParams(target)
    params.set_speculative_options(max_draft_tokens=2)
    generator = og.MtpGenerator(target, head, params)
    generator.append_tokens(np.array([1, 2], dtype=np.int32))
    for token in range(3, 10):
        assert not generator.is_done()
        generator.generate_next_token()
        np.testing.assert_array_equal(generator.get_sequence(), np.arange(1, token + 1))
    assert generator.is_done()
    stats = generator.get_stats()
    assert stats["draft_tokens_accepted"] > 0
    assert stats["correction_tokens"] == int(defer_replay)
