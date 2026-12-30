# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Deterministic integration tests for packed paged-plus-fixed Engine state."""

from __future__ import annotations

import contextlib
import itertools
import json
import logging
import os
from pathlib import Path

import numpy as np
import onnx
import onnxruntime_genai as og
import pytest
from _test_utils import register_plugin_providers, register_webgpu_plugin

_LOG = logging.getLogger(__name__)
register_plugin_providers(_LOG)
_WEBGPU_AVAILABLE = register_webgpu_plugin(_LOG)

_MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "engine" / "synthetic-composite"
_DEVICES = ["cpu"] + (["cuda"] if og.is_cuda_available() else [])


class _Sink:
    def __init__(self):
        self.tokens = []
        self.cached_prompt_tokens = None


@pytest.fixture(params=_DEVICES)
def model(request):
    config = og.Config(str(_MODEL_DIR))
    config.clear_providers()
    if request.param != "cpu":
        config.append_provider(request.param)
    return og.Model(config)


def _model_without_state_updates(tmp_path, provider, logits_type=onnx.TensorProto.FLOAT16):
    model_dir = tmp_path / f"synthetic-composite-{provider}-no-state-updates"
    model_dir.mkdir()
    config_data = json.loads((_MODEL_DIR / "genai_config.json").read_text())
    for group in config_data["model"]["decoder"]["state_groups"]:
        group.pop("state_update", None)
    (model_dir / "genai_config.json").write_text(json.dumps(config_data))

    decoder = onnx.load(_MODEL_DIR / "decoder.onnx")
    logits = next(value for value in decoder.graph.output if value.name == "logits")
    logits.type.tensor_type.shape.dim[0].dim_param = "batch_size"
    inputs = [value for value in decoder.graph.input if value.name != "state_update_capture_count"]
    decoder.graph.ClearField("input")
    decoder.graph.input.extend(inputs)
    if provider == "amdgpu":
        nodes = []
        converted = 0
        for node in decoder.graph.node:
            if node.op_type == "Gather" and node.input[0] == "is_next_per_token":
                nodes.append(
                    onnx.helper.make_node(
                        "Cast", [node.input[0]], ["is_next_per_token_i32"], to=onnx.TensorProto.INT32
                    )
                )
                node.input[0] = "is_next_per_token_i32"
                converted += 1
            nodes.append(node)
        assert converted == 1
        decoder.graph.ClearField("node")
        decoder.graph.node.extend(nodes)
        if logits_type != onnx.TensorProto.FLOAT16:
            logits_cast = next(node for node in decoder.graph.node if list(node.output) == ["logits"])
            assert logits_cast.op_type == "Cast"
            next(attr for attr in logits_cast.attribute if attr.name == "to").i = logits_type
            logits.type.tensor_type.elem_type = logits_type
    onnx.checker.check_model(decoder)
    onnx.save(decoder, model_dir / "decoder.onnx")

    config = og.Config(str(model_dir))
    config.clear_providers()
    config.append_provider(provider)
    if provider == "amdgpu":
        config.set_provider_option(provider, "profile", "hip")
        config.set_provider_option(provider, "enable_graph_capture", "0")
        config.overlay(json.dumps({"model": {"decoder": {"session_options": {"session.disable_cpu_ep_fallback": "1"}}}}))
    return og.Model(config)


@pytest.fixture
def webgpu_model(tmp_path):
    if not _WEBGPU_AVAILABLE:
        pytest.skip("WebGPU execution provider plug-in is not installed.")
    return _model_without_state_updates(tmp_path, "webgpu")


@pytest.fixture(params=[onnx.TensorProto.FLOAT16, onnx.TensorProto.FLOAT], ids=["fp16-logits", "fp32-logits"])
def amdgpu_model(tmp_path, request):
    ep_path = os.environ.get("AMDGPU_EP_PATH")
    if not ep_path:
        pytest.skip("AMDGPU_EP_PATH is required for AMDGPU integration tests.")
    if not Path(ep_path).is_file():
        pytest.fail(f"AMDGPU_EP_PATH does not point to a file: {ep_path}")
    return _model_without_state_updates(tmp_path, "amdgpu", request.param)


def _run_amdgpu_package(model_dir, prompt, width, *, profile="hip"):
    config = og.Config(str(model_dir))
    config.clear_providers()
    config.append_provider("amdgpu")
    config.set_provider_option("amdgpu", "profile", profile)
    config.set_provider_option("amdgpu", "enable_graph_capture", "0")
    config.overlay(json.dumps({"search": {"max_length": len(prompt) + 128}}))
    if width:
        config.overlay(json.dumps({"speculative": {"max_draft_tokens": width}}))
    else:
        config.overlay(json.dumps({"model": {"dflash2": {"filename": ""}}}))
    model = og.Model(config)
    engine = og.Engine(model)
    options = og.RequestOptions()
    options.set_max_session_tokens(len(prompt) + 128)
    request = engine.create_request(options=options)
    turn = og.TurnOptions(request)
    turn.set_min_generated_tokens(128)
    turn.set_max_generated_tokens(128)
    request.begin_turn(prompt, turn)
    tokens = []
    events = engine.create_event_buffer(8)
    previous_stats = engine.get_speculative_stats()
    partial_lengths = set()
    try:
        for _ in range(512):
            if not engine.has_pending_requests():
                break
            for event in engine.run(events):
                assert not event.flags & og.EngineEventFlags.FAILED, event.error_code
                if event.flags & og.EngineEventFlags.TOKEN:
                    tokens.append(event.token)
            stats = engine.get_speculative_stats()
            if stats["partial_accept_rounds"] > previous_stats["partial_accept_rounds"]:
                partial_lengths.add(stats["draft_tokens_accepted"] - previous_stats["draft_tokens_accepted"])
            previous_stats = stats
        assert not engine.has_pending_requests()
    finally:
        request.close()
    assert len(tokens) == 128
    assert previous_stats["dflash2_failures"] == previous_stats["dflash2_disables"] == 0
    assert bool(previous_stats["rounds"]) == bool(width)
    return tokens, partial_lengths


@pytest.fixture
def amdgpu_dflash2_package_and_prompt():
    model_dir = os.environ.get("AMDGPU_DFLASH2_MODEL_DIR")
    prompt_result = os.environ.get("AMDGPU_DFLASH2_PROMPT_RESULT")
    if not (os.environ.get("AMDGPU_EP_PATH") and model_dir and prompt_result):
        pytest.skip("Set AMDGPU_EP_PATH, AMDGPU_DFLASH2_MODEL_DIR and AMDGPU_DFLASH2_PROMPT_RESULT.")
    prompt = np.asarray(
        json.loads(Path(prompt_result).read_text())["scenario_metrics"]["prompt_token_ids"], dtype=np.int32
    )
    return model_dir, prompt


def test_amdgpu_dflash2_partial_acceptance_matches_target_only(amdgpu_dflash2_package_and_prompt):
    model_dir, prompt = amdgpu_dflash2_package_and_prompt
    reference, _ = _run_amdgpu_package(model_dir, prompt, 0)
    partial_lengths = set()
    for width in (3, 7):
        tokens, lengths = _run_amdgpu_package(model_dir, prompt, width)
        assert tokens == reference
        partial_lengths.update(lengths)
    assert len(partial_lengths) >= 2, partial_lengths


def test_amdgpu_dflash2_numeric_profile_wrap_matches_target_only(amdgpu_dflash2_package_and_prompt):
    model_dir, prompt = amdgpu_dflash2_package_and_prompt
    # Five 1024-token appends exercise the old 10-page collision and wrap the expanded 18-page ring.
    prompt = np.resize(prompt, 5 * 1024)
    reference, _ = _run_amdgpu_package(model_dir, prompt, 0, profile="5")
    tokens, _ = _run_amdgpu_package(model_dir, prompt, 7, profile="5")
    assert tokens == reference


@pytest.fixture
def ubtree_cuda_package(monkeypatch):
    model_dir = os.environ.get("ORTGENAI_UBTREE_CUDA_MODEL")
    if not model_dir:
        pytest.skip("Set ORTGENAI_UBTREE_CUDA_MODEL to a Qwen3.8-27B INT4 UBTree package.")
    if not og.is_cuda_available():
        pytest.fail("ORTGENAI_UBTREE_CUDA_MODEL requires the CUDA plugin EP.")
    config = json.loads((Path(model_dir) / "genai_config.json").read_text(encoding="utf-8"))
    model = config["model"]
    assert model.get("ubtree", model.get("dflash2", {})).get("tree_budget", 0) > 0, model_dir
    monkeypatch.setenv("ORTGENAI_ENABLE_RUNTIME_PROFILE", "none")
    return model_dir


# Verification rows run wider kernels than one-token decode, so equal state still gives logits a few FP16 steps apart.
_MAX_TIE_STEPS = 8
_MAX_MEAN_ERROR_STEPS = 4
_UBTREE_MAX_NEW_TOKENS = 64


def _run_ubtree_cuda(model_dir, capture, batch_size, drafting):
    config = og.Config(model_dir)
    config.clear_providers()
    config.append_provider("cuda")
    config.set_provider_option("cuda", "enable_cuda_graph", "1" if capture else "0")
    overlay = {"engine": {"dynamic_batching": {"max_batch_size": batch_size, "prefix_caching": False}}}
    if not drafting:
        overlay["model"] = {"dflash2": {"filename": ""}}
    config.overlay(json.dumps(overlay))
    model = og.Model(config)
    tokenizer = og.Tokenizer(model)
    prompts = [
        "A small fact appears in this line. " * 600
        + "\nComplete the Python function to return the sum of two numbers:\n\ndef add(a, b):"
    ]
    prompts.extend(
        ["Explain the water cycle.", "Write a short story about a lighthouse.", "Describe how a bicycle works."][
            : batch_size - 1
        ]
    )
    engine = og.Engine(model)
    max_new_tokens = _UBTREE_MAX_NEW_TOKENS
    sinks = {}
    results = []
    for prompt in prompts:
        ids = tokenizer.encode(prompt)
        options = og.RequestOptions()
        options.set_max_session_tokens(len(ids) + max_new_tokens)
        request = engine.create_request(options=options)
        sink = _Sink()
        sinks[request] = sink
        turn = og.TurnOptions(request)
        turn.set_do_sample(False)
        turn.set_max_generated_tokens(max_new_tokens)
        request.begin_turn(np.asarray(ids, dtype=np.int32), turn)
        results.append((len(ids), sink))
    _run(engine, sinks, max_steps=1024, event_capacity=batch_size * max_new_tokens)
    stats = engine.get_speculative_stats()
    assert stats["dflash2_failures"] == stats["dflash2_disables"] == 0
    assert bool(stats["rounds"]) == drafting, stats
    return [(prompt_length, sink.tokens) for prompt_length, sink in results]


def _target_rows(trace, results):
    """The traced target row behind every generated token of each request, in request order.

    A turn that ends early also keeps the row that picked its stop token, which the Engine does not emit.
    """
    traced = {}
    for line in trace.splitlines():
        _, found, record = line.partition("SpeculativeTrace ")
        if found and '"ubtree_target_row"' in record:
            row = json.loads(record)
            traced.setdefault(row["request"], []).append(row)
    remaining = list(traced.values())
    ordered = []
    for prompt_length, tokens in results:
        rows = next(
            rows
            for rows in remaining
            if rows[0]["position"] == prompt_length
            and [row["target"] for row in rows[: len(tokens)]] == tokens[: len(rows)]
        )
        remaining.remove(rows)
        assert [row["position"] for row in rows] == list(range(prompt_length, prompt_length + len(rows)))
        count = min(len(tokens) + 1, _UBTREE_MAX_NEW_TOKENS)
        assert len(rows) >= count
        ordered.append(rows[:count])
    return ordered


def _assert_rows_match_up_to_ties(reference, drafted, label):
    """Compare target rows up to the first different token, which must be a rounding-level tie of the same two tokens.

    On the rows before it, the winner's lead over the runner-up has to match too, whichever token the runner-up is. Returns
    the compared rows of `drafted`.
    """

    def steps(row):
        return (row["target_logit"] - row["runner_up_logit"]) / float(np.spacing(np.float16(row["target_logit"])))

    errors = []
    compared = []
    for expected, actual in itertools.zip_longest(reference, drafted):
        assert expected and actual, f"{label}: {len(reference)} target-only rows, {len(drafted)} UBTree rows"
        where = f"{label}, position {expected['position']}: target-only={expected}, UBTree={actual}"
        compared.append(actual)
        if expected["target"] != actual["target"]:
            assert (expected["target"], expected["runner_up"]) == (actual["runner_up"], actual["target"]), where
            assert max(steps(expected), steps(actual)) <= _MAX_TIE_STEPS, where
            break
        errors.append(abs(steps(expected) - steps(actual)))
    assert compared, f"{label}: no comparable rows"
    if errors:
        error = np.mean(errors)
        assert error <= _MAX_MEAN_ERROR_STEPS, f"{label}: mean margin error of {error:.1f} FP16 steps"
    return compared


def _cover_a_tree_commit(rows):
    """Whether `rows` has the row of an accepted draft and a row of a later step, which reads the state it left."""
    drafts = [row["past"] for row in rows if row["node"] > 0]
    return bool(drafts) and rows[-1]["past"] > min(drafts)


def _row(target, runner_up, runner_up_logit=24.0, position=0, *, node=-1, past=0):
    return {
        "position": position,
        "past": past,
        "node": node,
        "target": target,
        "target_logit": 25.0,
        "runner_up": runner_up,
        "runner_up_logit": runner_up_logit,
    }


_TIE = 25.0 - 1 / 64  # one FP16 step below 25


@pytest.mark.parametrize(
    ("reference", "drafted", "matches"),
    [
        ([_row(1, 2), _row(3, 4, _TIE), _row(5, 6)], [_row(1, 2), _row(4, 3, _TIE)], True),
        ([_row(3, 4, _TIE)], [_row(4, 3, _TIE)], True),
        ([_row(1, 2), _row(3, 4)], [_row(1, 2)], False),
        ([_row(1, 2), _row(3, 4, _TIE)], [_row(1, 2), _row(5, 3, _TIE)], False),
        ([_row(3, 4)], [_row(4, 3, _TIE)], False),
        ([_row(1, 2)], [_row(1, 2, _TIE)], False),
        ([_row(1, 2), _row(1, 2)], [_row(1, 2), _row(1, 3, _TIE)], False),
        ([_row(1, 2)], [_row(1, 3)], True),
    ],
    ids=[
        "tie",
        "first_row_tie",
        "truncated",
        "unrelated_winner",
        "not_a_tie",
        "margin_error",
        "margin_error_with_another_runner_up",
        "another_runner_up",
    ],
)
def test_ubtree_row_comparison_accepts_only_ties(reference, drafted, matches):
    with contextlib.nullcontext() if matches else pytest.raises(AssertionError):
        _assert_rows_match_up_to_ties(reference, drafted, "request")


@pytest.mark.parametrize(
    ("rows", "covers"),
    [
        ([(5, 0), (5, 1), (7, 0)], True),
        ([(5, 0), (5, 2), (7, -1)], True),
        ([(5, 0), (5, 1)], False),
        ([(5, 0), (6, 0)], False),
        ([(5, -1), (6, -1)], False),
    ],
    ids=["tree_after_tree", "linear_after_tree", "no_later_step", "no_accepted_draft", "linear"],
)
def test_ubtree_rows_cover_a_commit_only_with_a_later_step(rows, covers):
    assert _cover_a_tree_commit([_row(1, 2, past=past, node=node) for past, node in rows]) == covers


@pytest.mark.parametrize("capture", [False, True], ids=["eager", "captured"])
@pytest.mark.parametrize("batch_size", [1, 4])
def test_ubtree_cuda_long_prompt_matches_target_only(ubtree_cuda_package, monkeypatch, capfd, capture, batch_size):
    monkeypatch.setenv("ORT_GENAI_TRACE_SPECULATIVE", "1")
    rows = []
    for drafting in (False, True):
        capfd.readouterr()
        results = _run_ubtree_cuda(ubtree_cuda_package, capture, batch_size, drafting)
        rows.append(_target_rows(capfd.readouterr().out, results))
        # A drafted run may stop early where a stop token ties; the comparison decides whether it does.
        assert drafting or len(results[0][1]) == _UBTREE_MAX_NEW_TOKENS, "the long prompt did not exercise every token"
    compared = [
        _assert_rows_match_up_to_ties(reference, drafted, f"request {request}")
        for request, (reference, drafted) in enumerate(zip(*rows, strict=True))
    ]
    assert any(map(_cover_a_tree_commit, compared)), "every request tied before a step that reads a committed tree"


def _request(engine, prompt, max_new_tokens, sinks):
    request_options = og.RequestOptions()
    request_options.set_max_session_tokens(len(prompt) + max_new_tokens)
    request = engine.create_request(options=request_options)
    sink = _Sink()
    sinks[request] = sink
    request.begin_turn(np.asarray(prompt, dtype=np.int32))
    return request, sink


def _run(engine, sinks, *, max_steps=100, event_capacity=8):
    steps = 0
    event_buffer = engine.create_event_buffer(event_capacity)
    while engine.has_pending_requests():
        for event in engine.run(event_buffer):
            assert not event.flags & og.EngineEventFlags.FAILED, event.error_code
            sink = sinks[event.request]
            if event.flags & og.EngineEventFlags.TOKEN:
                sink.tokens.append(event.token)
            if event.flags & og.EngineEventFlags.TURN_FINISHED:
                sink.cached_prompt_tokens = event.usage.cached_prompt_tokens
                event.request.close()
        steps += 1
        assert steps < max_steps


def test_fixture_declares_sparse_paged_and_fixed_groups():
    config = json.loads((_MODEL_DIR / "genai_config.json").read_text())
    groups = config["model"]["decoder"]["state_groups"]
    assert config["model"]["decoder"]["inputs"]["position_ids"] == "position_ids"
    assert [group["kind"] for group in groups] == ["fixed_conv", "paged_kv", "fixed_recurrent"]
    assert [group["layer_ids"] for group in groups] == [[0, 3], [1, 4], [2, 5]]


@pytest.fixture(params=[False, True], ids=["engram_only", "engram_and_token_embedding"])
def token_embedding_enabled(request):
    return request.param


@pytest.fixture(params=_DEVICES + (["cuda_graph"] if og.is_cuda_available() else []))
def external_engram_model(tmp_path, request, token_embedding_enabled):
    config_data = json.loads((_MODEL_DIR / "genai_config.json").read_text())
    vocab_size = config_data["model"]["vocab_size"]
    config_data["model"]["decoder"]["inputs"]["engram_embeddings"] = "engram_embeddings"
    config_data["model"]["decoder"]["ple_token_pad_id"] = 0
    config_data["model"]["engram"] = {
        "filename": "engram.onnx",
        "session_options": {"provider_options": [{"cpu": {}}]},
        "inputs": {"input_ids": "input_ids", "past_tokens": "past_ple_tokens"},
        "outputs": {"embeddings": "engram_embeddings", "present_tokens": "present_ple_tokens"},
    }
    decoder = onnx.load(_MODEL_DIR / "decoder.onnx")
    logits = next(value for value in decoder.graph.output if value.name == "logits")
    logits.type.tensor_type.shape.dim[0].dim_param = "batch_size"
    decoder_nodes = []
    for node in decoder.graph.node:
        if node.op_type == "Range" and list(node.output) == ["token_index"]:
            input_ids = config_data["model"]["decoder"]["inputs"]["input_ids"]
            decoder_nodes.extend(
                [
                    onnx.helper.make_node("Equal", [input_ids, input_ids], ["token_index_mask"]),
                    onnx.helper.make_node(
                        "Cast", ["token_index_mask"], ["token_index_ones"], to=onnx.TensorProto.INT64
                    ),
                    onnx.helper.make_node("CumSum", ["token_index_ones", node.input[0]], ["token_index_offsets"]),
                    onnx.helper.make_node("Sub", ["token_index_offsets", node.input[2]], ["token_index"]),
                ]
            )
            continue
        for index, output in enumerate(node.output):
            if output == "logits":
                node.output[index] = "original_logits"
        decoder_nodes.append(node)
    decoder.graph.ClearField("node")
    decoder.graph.node.extend(decoder_nodes)
    decoder.graph.input.extend(
        [
            onnx.helper.make_tensor_value_info("engram_embeddings", onnx.TensorProto.FLOAT, ["num_tokens", 1]),
            onnx.helper.make_tensor_value_info("present_ple_tokens", onnx.TensorProto.INT64, ["batch_size", 2]),
        ]
    )
    constants = {
        "engram_slice_start": np.array([1], dtype=np.int64),
        "engram_slice_end": np.array([2**63 - 1], dtype=np.int64),
        "engram_axis": np.array([1], dtype=np.int64),
        "engram_one": np.array(1, dtype=np.int32),
        "engram_vocab": np.array(vocab_size, dtype=np.float32),
        "engram_classes": np.arange(vocab_size, dtype=np.float32),
    }
    decoder.graph.initializer.extend(onnx.numpy_helper.from_array(value, name) for name, value in constants.items())
    cumulative = config_data["model"]["decoder"]["inputs"]["cumulative_sequence_lengths"]
    decoder.graph.node.extend(
        [
            onnx.helper.make_node("Slice", [cumulative, "engram_slice_start", "engram_slice_end"], ["engram_ends"]),
            onnx.helper.make_node("Sub", ["engram_ends", "engram_one"], ["engram_last_rows"]),
            onnx.helper.make_node("Gather", ["engram_embeddings", "engram_last_rows"], ["engram_last"], axis=0),
            onnx.helper.make_node("Squeeze", ["engram_last", "engram_axis"], ["engram_last_ids"]),
            onnx.helper.make_node("Cast", ["present_ple_tokens"], ["engram_tokens_float"], to=onnx.TensorProto.FLOAT),
            onnx.helper.make_node(
                "ReduceSum", ["engram_tokens_float", "engram_axis"], ["engram_history_float"], keepdims=0
            ),
            onnx.helper.make_node("Add", ["engram_last_ids", "engram_history_float"], ["engram_score"]),
            onnx.helper.make_node("Mod", ["engram_score", "engram_vocab"], ["engram_label"], fmod=1),
            onnx.helper.make_node("Unsqueeze", ["engram_label", "engram_axis"], ["engram_label_column"]),
            onnx.helper.make_node("Equal", ["engram_label_column", "engram_classes"], ["engram_selected"]),
            onnx.helper.make_node("Cast", ["engram_selected"], ["logits"], to=onnx.TensorProto.FLOAT16),
        ]
    )
    # ORT assigns unused feeds to CPU, making a GPU feed require a D2H copy during capture.
    capture_inputs = [
        value for value in decoder.graph.input if value.name in {"position_ids", "state_update_capture_count"}
    ]
    for index, node in enumerate(decoder.graph.node):
        if list(node.output) != ["engram_score"] or not capture_inputs:
            continue
        node.output[0] = "raw_engram_score"
        dependencies = []
        score = "raw_engram_score"
        for feed_index, value in enumerate(capture_inputs):
            prefix = f"capture_dependency_{feed_index}"
            axes = np.arange(len(value.type.tensor_type.shape.dim), dtype=np.int64)
            decoder.graph.initializer.append(onnx.numpy_helper.from_array(axes, f"{prefix}_axes"))
            next_score = "engram_score" if feed_index == len(capture_inputs) - 1 else f"{prefix}_score"
            dependencies.extend(
                [
                    onnx.helper.make_node("ReduceSum", [value.name, f"{prefix}_axes"], [f"{prefix}_sum"], keepdims=0),
                    onnx.helper.make_node("Cast", [f"{prefix}_sum"], [f"{prefix}_float"], to=onnx.TensorProto.FLOAT),
                    onnx.helper.make_node("Sub", [f"{prefix}_float", f"{prefix}_float"], [f"{prefix}_zero"]),
                    onnx.helper.make_node("Add", [score, f"{prefix}_zero"], [next_score]),
                ]
            )
            score = next_score
        for offset, dependency in enumerate(dependencies, start=1):
            decoder.graph.node.insert(index + offset, dependency)
        break
    if token_embedding_enabled:
        width = config_data["model"]["decoder"]["hidden_size"]
        config_data["model"]["embedding"] = {
            "filename": "token_embedding.onnx",
            "inputs": {"input_ids": "input_ids"},
            "outputs": {"inputs_embeds": "inputs_embeds"},
        }
        decoder.graph.input.append(
            onnx.helper.make_tensor_value_info("inputs_embeds", onnx.TensorProto.FLOAT, ["num_tokens", width])
        )
        for index, node in enumerate(decoder.graph.node):
            if list(node.output) == ["engram_score"]:
                node.output[0] = "base_engram_score"
                extra_nodes = [
                    onnx.helper.make_node(
                        "ReduceSum", ["inputs_embeds", "engram_axis"], ["token_embedding_sum"], keepdims=0
                    ),
                    onnx.helper.make_node(
                        "Gather", ["token_embedding_sum", "engram_last_rows"], ["token_embedding_last"], axis=0
                    ),
                    onnx.helper.make_node("Add", ["base_engram_score", "token_embedding_last"], ["engram_score"]),
                ]
                for offset, extra in enumerate(extra_nodes, start=1):
                    decoder.graph.node.insert(index + offset, extra)
                break
        embedding = onnx.helper.make_graph(
            [onnx.helper.make_node("Gather", ["table", "input_ids"], ["inputs_embeds"], axis=0)],
            "token_embedding",
            [onnx.helper.make_tensor_value_info("input_ids", onnx.TensorProto.INT64, ["num_tokens"])],
            [onnx.helper.make_tensor_value_info("inputs_embeds", onnx.TensorProto.FLOAT, ["num_tokens", width])],
            [onnx.numpy_helper.from_array(np.zeros((vocab_size, width), dtype=np.float32), "table")],
        )
        onnx.save(
            onnx.helper.make_model(embedding, opset_imports=[onnx.helper.make_opsetid("", 21)], ir_version=10),
            tmp_path / "token_embedding.onnx",
        )
    required_values = {value.name for value in decoder.graph.output}
    live_nodes = []
    for node in reversed(decoder.graph.node):
        if required_values.intersection(node.output):
            live_nodes.append(node)
            required_values.update(node.input)
    decoder.graph.ClearField("node")
    decoder.graph.node.extend(reversed(live_nodes))
    onnx.checker.check_model(decoder)
    onnx.save(decoder, tmp_path / "decoder.onnx")

    engram = onnx.helper.make_graph(
        [
            onnx.helper.make_node("Cast", ["input_ids"], ["ids_float"], to=onnx.TensorProto.FLOAT),
            onnx.helper.make_node("Unsqueeze", ["ids_float", "embedding_axis"], ["engram_embeddings"]),
            onnx.helper.make_node("Concat", ["past_ple_tokens", "input_ids"], ["token_history"], axis=1),
            onnx.helper.make_node(
                "Slice", ["token_history", "tail_start", "tail_end", "history_axis"], ["present_ple_tokens"]
            ),
        ],
        "external_engram",
        [
            onnx.helper.make_tensor_value_info("input_ids", onnx.TensorProto.INT64, ["batch_size", "sequence_length"]),
            onnx.helper.make_tensor_value_info("past_ple_tokens", onnx.TensorProto.INT64, ["batch_size", 2]),
        ],
        [
            onnx.helper.make_tensor_value_info(
                "engram_embeddings", onnx.TensorProto.FLOAT, ["batch_size", "sequence_length", 1]
            ),
            onnx.helper.make_tensor_value_info("present_ple_tokens", onnx.TensorProto.INT64, ["batch_size", 2]),
        ],
        [
            onnx.numpy_helper.from_array(np.array([2], dtype=np.int64), "embedding_axis"),
            onnx.numpy_helper.from_array(np.array([1], dtype=np.int64), "history_axis"),
            onnx.numpy_helper.from_array(np.array([-2], dtype=np.int64), "tail_start"),
            onnx.numpy_helper.from_array(np.array([2**63 - 1], dtype=np.int64), "tail_end"),
        ],
    )
    engram_model = onnx.helper.make_model(engram, opset_imports=[onnx.helper.make_opsetid("", 21)], ir_version=10)
    onnx.checker.check_model(engram_model)
    onnx.save(engram_model, tmp_path / "engram.onnx")
    (tmp_path / "genai_config.json").write_text(json.dumps(config_data))
    config = og.Config(str(tmp_path))
    config.clear_providers()
    if request.param != "cpu":
        config.append_provider("cuda")
        config.set_provider_option("cuda", "enable_cuda_graph", "1" if request.param == "cuda_graph" else "0")
    return og.Model(config)


def test_external_engram_outputs_drive_batched_decoding(external_engram_model):
    engine = og.Engine(external_engram_model)
    sinks = {}
    requests = [_request(engine, prompt, 10, sinks) for prompt in ([2, 3, 4], [7])]

    _run(engine, sinks)

    assert [sink.tokens for _, sink in requests] == [
        [11, 26, 63, 24, 47, 54, 27, 44, 51, 18],
        [14, 35, 20, 11, 42, 31, 40, 47, 6, 59],
    ]


def test_mixed_unequal_requests_match_isolated_execution(model):
    prompts = [[2, 3, 4], [7], [9, 10]]
    max_new_tokens = 3

    expected = []
    for prompt in prompts:
        engine = og.Engine(model)
        sinks = {}
        _, sink = _request(engine, prompt, max_new_tokens, sinks)
        _run(engine, sinks)
        expected.append(sink.tokens)
    # The first request's fixed convolution state contributes 0, 6, then 12 to successive scores.
    # Without fixed output binding/commit/re-gather this would be [9, 15, 22].
    assert expected[0] == [9, 21, 40]

    engine = og.Engine(model)
    sinks = {}
    requests = [_request(engine, prompt, max_new_tokens, sinks) for prompt in prompts]
    _run(engine, sinks)
    assert [sink.tokens for _, sink in requests] == expected


@pytest.mark.parametrize("device", _DEVICES)
def test_hybrid_prefix_rebuilds_after_unrelated_checkpoint_eviction(device):
    def make_model(prefix_caching):
        config = og.Config(str(_MODEL_DIR))
        config.clear_providers()
        if device != "cpu":
            config.append_provider(device)
        config.overlay(
            json.dumps(
                {
                    "search": {"chunk_size": 4},
                    "engine": {
                        "dynamic_batching": {
                            "block_size": 4,
                            "max_batch_size": 1,
                            "prefix_caching": prefix_caching,
                        }
                    },
                }
            )
        )
        return og.Model(config)

    def run_prompt(engine, prompt):
        sinks = {}
        _, sink = _request(engine, prompt, 3, sinks)
        _run(engine, sinks)
        return sink

    prompt = [2, 3, 4, 5, 6, 7, 8, 9, 10]
    reference_model = make_model(False)
    reference_engine = og.Engine(reference_model)
    reference = run_prompt(reference_engine, prompt)

    cached_model = make_model(True)
    cached_engine = og.Engine(cached_model)
    first = run_prompt(cached_engine, prompt[:5])
    unrelated = run_prompt(cached_engine, [20, 21, 22, 23, 24])
    rebuild = run_prompt(cached_engine, prompt)
    repeat = run_prompt(cached_engine, prompt)

    assert [sink.cached_prompt_tokens for sink in (first, unrelated, rebuild, repeat)] == [0, 0, 0, 8]
    assert len(reference.tokens) == 3
    assert rebuild.tokens == repeat.tokens == reference.tokens


def test_webgpu_fixed_state_staging_persists_across_steps(webgpu_model):
    engine = og.Engine(webgpu_model)
    sinks = {}
    _, sink = _request(engine, [2, 3, 4], 2, sinks)

    _run(engine, sinks)

    # The first fixed-convolution output commits six 1s. Gathering that state on the
    # second step changes the second token from the stateless value 15 to 21.
    assert sink.tokens == [9, 21]


def test_amdgpu_fixed_state_staging_matches_isolated_requests(amdgpu_model):
    prompts = [[2, 3, 4], [7], [9, 10]]
    expected = []
    for prompt in prompts:
        engine = og.Engine(amdgpu_model)
        sinks = {}
        _, sink = _request(engine, prompt, 3, sinks)
        _run(engine, sinks)
        expected.append(sink.tokens)
    assert expected[0] == [9, 21, 40]

    engine = og.Engine(amdgpu_model)
    sinks = {}
    requests = [_request(engine, prompt, 3, sinks) for prompt in prompts]
    _run(engine, sinks)
    assert [sink.tokens for _, sink in requests] == expected

    sinks = {}
    requests = [_request(engine, prompt, 3, sinks) for prompt in reversed(prompts)]
    _run(engine, sinks)
    assert [sink.tokens for _, sink in requests] == list(reversed(expected))


def test_amdgpu_cancelled_request_releases_fixed_state(amdgpu_model):
    engine = og.Engine(amdgpu_model)
    options = og.RequestOptions()
    options.set_max_session_tokens(6)
    request = engine.create_request(options=options)
    turn_id = request.begin_turn(np.asarray([2, 3, 4], dtype=np.int32))
    events = engine.create_event_buffer(1)

    first_events = list(engine.run(events))
    assert len(first_events) == 1
    assert first_events[0].flags & og.EngineEventFlags.TOKEN
    assert first_events[0].token == 9
    assert request.cancel_turn(turn_id)

    cancelled_events = list(engine.run(events))
    assert len(cancelled_events) == 1
    assert not cancelled_events[0].flags & og.EngineEventFlags.FAILED
    assert cancelled_events[0].finish_reason == og.FinishReason.CANCELLED
    request.close()

    sinks = {}
    _, sink = _request(engine, [2, 3, 4], 3, sinks)
    _run(engine, sinks)
    assert sink.tokens == [9, 21, 40]
