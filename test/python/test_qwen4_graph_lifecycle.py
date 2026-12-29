# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Real CUDA Plugin tests (set ORT_QWEN4_TEST_MODEL and ORT_QWEN4_TEST_CUDA_PLUGIN).

Scheduled hardware jobs should also set ORT_QWEN4_TEST_REQUIRE_HARDWARE=1 so missing models, plugins, GPUs, or
the onnx package fail the run instead of silently skipping it. The two-GPU pipeline test is included; deselect it
explicitly (-k "not one_and_two_gpus") on single-GPU hosts.
"""

import gc
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime_genai as og
import pytest


def _skip(reason):
    if os.environ.get("ORT_QWEN4_TEST_REQUIRE_HARDWARE") == "1":
        pytest.fail(f"required hardware test cannot run: {reason}")
    pytest.skip(reason)


def _import_onnx():
    try:
        import onnx  # noqa: PLC0415

        return onnx
    except ImportError:
        _skip("the onnx package is not installed")
        raise


@pytest.fixture(scope="module")
def cuda_plugin():
    plugin = os.environ.get("ORT_QWEN4_TEST_CUDA_PLUGIN")
    if plugin:
        og.register_execution_provider_library("CUDAExecutionProvider", plugin)
    return plugin


@pytest.fixture(scope="module")
def model_path(cuda_plugin):
    path = os.environ.get("ORT_QWEN4_TEST_MODEL")
    if not path:
        _skip("ORT_QWEN4_TEST_MODEL not provided")
    path = Path(path)
    assert path.is_dir()
    config = json.loads((path / "genai_config.json").read_text())
    assert config["model"]["qwen4_graph"].get("warmup", True), "ownership tests require graph warmup"
    providers = config["model"]["decoder"]["session_options"]["provider_options"]
    assert any(str(provider.get("cuda", {}).get("enable_cuda_graph")) == "1" for provider in providers)
    return path


def generate(model):
    # More than one speculative verify is needed to exercise graph replay, not only prefill.
    tokenizer = og.Tokenizer(model)
    prompt = np.asarray(
        tokenizer.encode(
            "<|im_start|>user\nWrite the numbers from one to fifty, separated by commas."
            "<|im_end|>\n<|im_start|>assistant\n"
        ),
        dtype=np.int32,
    )
    engine = og.Engine(model)
    options = og.RequestOptions()
    options.set_max_session_tokens(engine.get_capabilities().max_request_length)
    request = engine.create_request(options=options)
    turn = og.TurnOptions(request)
    turn.set_do_sample(False)
    turn.set_max_generated_tokens(64)
    request.begin_turn(prompt, turn)
    events = engine.create_event_buffer(1)
    tokens = []
    try:
        while engine.has_pending_requests():
            for event in engine.run(events):
                assert not event.flags & og.EngineEventFlags.FAILED, event.error_code
                if event.flags & og.EngineEventFlags.TOKEN:
                    tokens.append(int(event.token))
    finally:
        request.close()
    assert len(tokens) >= 16, tokens
    return tokens


@pytest.mark.parametrize("load_on_worker", [False, True])
def test_serialized_graph_handoffs_preserve_output(model_path, load_on_worker):
    if load_on_worker:
        with ThreadPoolExecutor(max_workers=1) as loader:
            model = loader.submit(og.Model, str(model_path)).result()
        # The loading thread has exited before any request is admitted.
    else:
        model = og.Model(str(model_path))
    try:
        if load_on_worker:
            with ThreadPoolExecutor(max_workers=1) as first_worker:
                expected = first_worker.submit(generate, model).result()
            assert generate(model) == expected
        else:
            expected = generate(model)
        with ThreadPoolExecutor(max_workers=1) as worker:
            for _ in range(2):
                assert worker.submit(generate, model).result() == expected
                assert generate(model) == expected
    finally:
        del model
        gc.collect()


def test_handoff_does_not_reuse_borrowed_path_graph_buffers(model_path):
    def load():
        config = og.Config(str(model_path))
        buffers = {path.name: bytearray(path.read_bytes()) for path in model_path.glob("*.onnx")}
        assert buffers
        for name, buffer in buffers.items():
            config.add_model_data(name, buffer)
        model = og.Model(config)
        for buffer in buffers.values():
            buffer[:] = bytes(len(buffer))
        return model, buffers

    with ThreadPoolExecutor(max_workers=1) as loader:
        model, buffers = loader.submit(load).result()
    try:
        # A new worker may reuse the exited loader's OS ID, but not its lifetime token.
        with ThreadPoolExecutor(max_workers=1) as worker:
            expected = worker.submit(generate, model).result()
        assert generate(model) == expected
    finally:
        del model, buffers
        gc.collect()


def test_failed_warmup_discards_captures_before_retry(model_path, monkeypatch):
    failure = "ORT_QWEN4_TEST_FAIL_AFTER_WARMUP"
    monkeypatch.setenv(failure, "1")
    with pytest.raises(RuntimeError, match="injected initialization failure after warmup"):
        og.Model(str(model_path))
    monkeypatch.delenv(failure)

    model = og.Model(str(model_path))
    try:
        expected = generate(model)
        with ThreadPoolExecutor(max_workers=1) as worker:
            monkeypatch.setenv(failure, "1")
            with pytest.raises(RuntimeError, match="injected initialization failure after warmup"):
                worker.submit(generate, model).result()
            monkeypatch.delenv(failure)
            assert worker.submit(generate, model).result() == expected
        assert generate(model) == expected
    finally:
        del model
        gc.collect()


@pytest.fixture
def attention_package(model_path, cuda_plugin, monkeypatch):
    if not cuda_plugin:
        _skip("attention parity requires an explicitly registered CUDA Plugin")
    onnx = _import_onnx()
    config = json.loads((model_path / "genai_config.json").read_text())
    qwen = config["model"]["qwen4_graph"]
    assert not qwen.get("prefill", {}).get("dense", {}).get("filename"), "a unified prefill package is required"
    graph = onnx.load(model_path / config["model"]["decoder"]["filename"], load_external_data=False)
    assert any(node.op_type == "DynamicSparseAttention" for node in graph.graph.node), (
        "this gate must execute real QSA attention, not the synthetic counter graph"
    )
    for key in (
        "ORT_QWEN4_PIPELINE_DEVICES",
        "ORT_QWEN4_PARALLEL_DEVICES",
        "ORT_QWEN4_SPLIT_LAYER",
        "ORT_QWEN4_SPLIT_MODEL_DIR",
        "ORT_QWEN4_KV_RESIDENT",
        "ORT_DSA_KV_HOT_CACHE_TOKENS",
        "ORT_QWEN4_KV_STREAM_LAYERS",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ORT_QWEN4_PIPELINE_PREFILL", "1")
    return model_path


def _attention_tokens(package, monkeypatch, capfd, *, streamed=False, pipeline="", overlay=None):
    onnx = _import_onnx()

    package_config = json.loads((package / "genai_config.json").read_text())
    decoder_graph = onnx.load(package / package_config["model"]["decoder"]["filename"], load_external_data=False)
    attention_layers = sum(node.op_type == "DynamicSparseAttention" for node in decoder_graph.graph.node)
    assert attention_layers > 0
    monkeypatch.setenv("ORTGENAI_ENABLE_RUNTIME_PROFILE", "none")
    # Three unequal chunks exercise delayed Stage 0 embedding uploads as well as recurrent/KV handoffs.
    chunk, prompt_length, generated = 128, 293, 32
    hot_tokens = 64
    assert prompt_length > chunk * 2 and prompt_length > hot_tokens
    monkeypatch.setenv("ORT_QWEN4_PIPELINE_DEVICES", pipeline)
    monkeypatch.setenv("ORT_QWEN4_KV_STREAMING", "on" if streamed else "off")
    monkeypatch.setenv("ORT_QWEN4_KV_STREAM_LAYERS", str(attention_layers) if streamed else "0")
    if pipeline:
        # A bad optional diagnostic setting must not prevent pipeline session creation.
        monkeypatch.setenv("ORT_QWEN4_SPLIT_MODEL_DIR", "relative-diagnostic-path")
    config = og.Config(str(package))
    config.overlay(
        json.dumps(
            {
                "model": {
                    "qwen4_graph": {
                        "pipeline_devices": pipeline,
                        "parallel_devices": "",
                        "max_batch_size": 1,
                        "prefill": {"enabled": True, "chunk": chunk, "warmup_lengths": [chunk]},
                    },
                    "decoder": {
                        "session_options": {
                            "ep.cuda.dsa_kv_hot_cache_tokens": str(hot_tokens if streamed else 0),
                            "ep.cuda.gemm_tactic_cache_to_model": "0",
                            "session.moe.offload.mode": "required",
                            "session.moe.offload.device_expert_bytes": str(4 << 30),
                        }
                    },
                    "dflash2": {"session_options": {"ep.cuda.gemm_tactic_cache_to_model": "0"}},
                },
                "engine": {"dynamic_batching": {"max_batch_size": 1, "prefix_caching": False}},
            }
        )
    )
    if overlay is not None:
        config.overlay(json.dumps(overlay))
    capfd.readouterr()
    og.set_log_options(enabled=True, warning=True)
    model = engine = request = None
    try:
        model = og.Model(config)
        tokenizer = og.Tokenizer(model)
        text = tokenizer.encode("The quick brown fox visits a different city every day. ")
        prompt = np.resize(np.asarray(text, dtype=np.int32), prompt_length)
        engine = og.Engine(model)
        # Repeat on the same live engine to catch stale cold cache and worker/event state after Reset.
        streams = []
        for _ in range(2):
            request = engine.create_request()
            turn = og.TurnOptions(request)
            turn.set_do_sample(False)
            turn.set_max_generated_tokens(generated)
            request.begin_turn(prompt, turn)
            events = engine.create_event_buffer(16)
            tokens = []
            for _run in range(1024):
                if not engine.has_pending_requests():
                    break
                for event in engine.run(events):
                    assert not event.flags & og.EngineEventFlags.FAILED, event.error_code
                    if event.flags & og.EngineEventFlags.TOKEN:
                        tokens.append(int(event.token))
            assert not engine.has_pending_requests()
            assert len(tokens) == generated, "parity must compare a full non-EOS decode, not empty/truncated output"
            streams.append(tokens)
            request.close()
            request = None
        logs = capfd.readouterr()
        log = logs.out + logs.err
        assert "fast_prefill=1" in log
        if streamed:
            assert f"hot_cache_tokens=64, streamed_qsa_layers={attention_layers}/{attention_layers}" in log
        else:
            assert "QSA KV streaming enabled" not in log
        assert ("dual-gpu pipeline:" in log) == bool(pipeline)
        if pipeline:
            assert "split model dump skipped:" in log
        assert streams[0] == streams[1], [tokenizer.decode(tokens) for tokens in streams]
        return streams
    finally:
        if request is not None:
            request.close()
        del request, engine, model
        gc.collect()
        og.set_log_options(enabled=False, warning=False)


def test_cuda_plugin_cold_cache_attention_matches_all_device(attention_package, monkeypatch, capfd):
    resident = _attention_tokens(attention_package, monkeypatch, capfd)
    streamed = _attention_tokens(attention_package, monkeypatch, capfd, streamed=True)
    assert streamed == resident


def test_cuda_plugin_multichunk_prefill_matches_one_and_two_gpus(attention_package, monkeypatch, capfd):
    devices = os.environ.get("ORT_QWEN4_TEST_PIPELINE_DEVICES")
    if not devices:
        _skip("set ORT_QWEN4_TEST_PIPELINE_DEVICES=1,0 on a two-GPU host")
    single_gpu = _attention_tokens(attention_package, monkeypatch, capfd)
    two_gpus = _attention_tokens(attention_package, monkeypatch, capfd, pipeline=devices)
    assert two_gpus == single_gpu


def _live_batch_runs(log):
    pattern = (
        r"live target run: first_slot=(\d+) slots=(\d+) active_mask=(\d+) status_count=(\d+) "
        r"single_slot_status_count=(\d+)"
    )
    return [tuple(int(value) for value in match.groups()) for match in re.finditer(pattern, log)]


@pytest.mark.parametrize(("slots", "tree"), [(2, False), (3, False), (4, True), (8, True)])
def test_cuda_plugin_batched_status_binding_on_exported_40_layer_model(cuda_plugin, monkeypatch, capfd, slots, tree):
    env = "ORT_QWEN4_TEST_UBTREE_MODEL" if tree else "ORT_QWEN4_TEST_BATCH_MODEL"
    package = os.environ.get(env)
    if not package or not cuda_plugin:
        _skip(f"set {env} to a 40-layer compact-state export and configure the CUDA Plugin")
    onnx = _import_onnx()
    package = Path(package)
    decoder = json.loads((package / "genai_config.json").read_text())["model"]["decoder"]
    assert decoder["num_hidden_layers"] == 40
    graph = onnx.load(package / decoder["filename"], load_external_data=False)
    assert any(tensor.name == "tree_parent_ids" for tensor in graph.graph.input) == tree
    qsa_layers = sum(node.op_type == "DynamicSparseAttention" for node in graph.graph.node)
    assert qsa_layers == 10
    monkeypatch.setenv("ORTGENAI_ENABLE_RUNTIME_PROFILE", "none")
    monkeypatch.setenv("ORT_QWEN4_TEST_LOG_BATCH_TARGET_RUNS", "1")
    monkeypatch.setenv("ORT_QWEN4_MAX_BATCH_SIZE", str(slots))
    monkeypatch.setenv("ORT_QWEN4_PIPELINE_DEVICES", "")
    monkeypatch.setenv("ORT_QWEN4_PARALLEL_DEVICES", "")
    config = og.Config(str(package))
    config.overlay(
        json.dumps(
            {
                "model": {
                    "qwen4_graph": {
                        "max_batch_size": slots,
                        "pipeline_devices": "",
                        "parallel_devices": "",
                        "prefill": {"enabled": True, "chunk": 128, "warmup_lengths": [128]},
                    },
                    "decoder": {"session_options": {"ep.cuda.gemm_tactic_cache_to_model": "0"}},
                    "dflash2": {"session_options": {"ep.cuda.gemm_tactic_cache_to_model": "0"}},
                },
                "engine": {"dynamic_batching": {"max_batch_size": slots, "prefix_caching": False}},
            }
        )
    )
    model = og.Model(config)
    engine = og.Engine(model)
    assert engine.get_capabilities().configured_max_batch_size == slots
    tokenizer = og.Tokenizer(model)
    if tree:
        prompts = [
            tokenizer.encode(f"Write the integers from {100 * (i + 1)} to {100 * (i + 1) + 99} separated by commas.")
            for i in range(slots)
        ]
    else:
        prompts = [
            tokenizer.encode("Write the integers from one to fifty separated by commas."),
            tokenizer.encode("Write the letters of the alphabet separated by commas."),
            tokenizer.encode("Write the days of the week separated by commas."),
        ][:slots]
    # Slot 1 stops early so later runs must keep the other slots' state intact.
    lengths = [16] * slots
    if slots >= 3:
        lengths[1] = 4

    def decode(rows, max_tokens):
        requests, outputs = [], [[] for _ in rows]
        co_scheduled = False
        try:
            for ids, generated in zip(rows, max_tokens, strict=True):
                request = engine.create_request()
                requests.append(request)
                turn = og.TurnOptions(request)
                turn.set_do_sample(False)
                turn.set_max_generated_tokens(generated)
                request.begin_turn(np.asarray(ids, dtype=np.int32), turn)
            events = engine.create_event_buffer(32)
            for _ in range(256):
                if not engine.has_pending_requests():
                    break
                token_rows = set()
                for event in engine.run(events):
                    assert not event.flags & og.EngineEventFlags.FAILED, event.error_code
                    if event.flags & og.EngineEventFlags.TOKEN:
                        row = next(i for i, request in enumerate(requests) if event.request is request)
                        outputs[row].append(int(event.token))
                        token_rows.add(row)
                co_scheduled |= len(token_rows) >= 2
            assert not engine.has_pending_requests()
            assert [len(tokens) for tokens in outputs] == list(max_tokens)
            return outputs, co_scheduled
        finally:
            for request in requests:
                request.close()

    capfd.readouterr()
    og.set_log_options(enabled=True, warning=True)
    try:
        baseline = [decode([prompt], [length])[0][0] for prompt, length in zip(prompts, lengths, strict=True)]
        serial_runs = _live_batch_runs("".join(capfd.readouterr()))
        concurrent, co_scheduled = decode(prompts, lengths)
        batch_runs = _live_batch_runs("".join(capfd.readouterr()))
    finally:
        og.set_log_options(enabled=False, warning=False)

    # Requests decoded one at a time never share a target run, so this check fails if the GPU runs them separately.
    assert not [run for run in serial_runs if run[1] > 1], serial_runs
    assert co_scheduled, "requests must emit tokens during the same Engine.run"
    shared = [run for run in batch_runs if run[1] > 1]
    assert [run for run in shared if run[1] == slots and run[2] == (1 << slots) - 1], (
        f"no live target run handled every request: {batch_runs}"
    )
    for first_slot, batch, mask, status_count, single_slot_status_count in shared:
        if tree:
            assert mask == ((1 << batch) - 1) << first_slot, shared
        else:
            assert first_slot == 0, shared
            assert mask & 1 and mask & (1 << (batch - 1)), shared
        assert status_count == single_slot_status_count + qsa_layers * (batch - 1), shared
    if slots == 3:
        assert [run for run in shared if run[1] == 3 and run[2] == 0b101], (
            f"no live target run kept slots 0 and 2 around the finished slot 1: {batch_runs}"
        )
    if tree:
        assert [run for run in shared if run[:2] == (2, slots - 2)], (
            f"no live tree run handled the remaining contiguous slots after slot 1 finished: {batch_runs}"
        )
    assert concurrent == baseline


def _position_rows(package):
    metadata = package / "bank_metadata.json"
    assert metadata.is_file(), f"{package} has no bank_metadata.json"
    return json.loads(metadata.read_text()).get("position_config") or {}


def _decode_to_context_limit(package, monkeypatch, generated=48):
    """Decodes until the request reaches the context limit; returns (tokens, failure, max_request_length).

    Nothing is decoded when the engine cannot serve the whole context.
    """
    context_length = json.loads((package / "genai_config.json").read_text())["search"]["max_length"]
    monkeypatch.setenv("ORTGENAI_ENABLE_RUNTIME_PROFILE", "none")
    # Without a runtime profile the default KV budget is a short tier, so request the full context tier explicitly.
    monkeypatch.setenv("ORT_QWEN4_CONTEXT_LENGTH", str(context_length))
    config = og.Config(str(package))
    config.overlay(json.dumps({"engine": {"dynamic_batching": {"max_batch_size": 1, "prefix_caching": False}}}))
    model = og.Model(config)
    engine = og.Engine(model)
    max_request_length = engine.get_capabilities().max_request_length
    if max_request_length < context_length:
        del engine, model
        gc.collect()
        return [], None, max_request_length
    tokenizer = og.Tokenizer(model)
    text = tokenizer.encode("Count upward from one without stopping: 1, 2, 3, ")
    # The final verify windows read positions past the context limit, which only the extra table rows cover.
    prompt = np.resize(np.asarray(text, dtype=np.int32), context_length - generated)
    request = engine.create_request()
    tokens, failure = [], None
    try:
        turn = og.TurnOptions(request)
        turn.set_do_sample(False)
        turn.set_max_generated_tokens(generated)
        request.begin_turn(prompt, turn)
        events = engine.create_event_buffer(32)
        for _ in range(4 * generated):
            if failure is not None or not engine.has_pending_requests():
                break
            for event in engine.run(events):
                if event.flags & og.EngineEventFlags.FAILED:
                    failure = event.error_code
                elif event.flags & og.EngineEventFlags.TOKEN:
                    tokens.append(int(event.token))
        if failure is None:
            assert not engine.has_pending_requests()
    except RuntimeError as error:
        failure = error
    finally:
        request.close()
        del request, engine, model
        gc.collect()
    return tokens, failure, max_request_length


def test_cuda_plugin_generates_every_token_up_to_the_context_limit(cuda_plugin, monkeypatch):
    package = os.environ.get("ORT_QWEN4_TEST_BOUNDARY_MODEL")
    if not package or not cuda_plugin:
        _skip("set ORT_QWEN4_TEST_BOUNDARY_MODEL to a default procedural export (no --max-context-length)")
    package = Path(package)
    context_length = json.loads((package / "genai_config.json").read_text())["search"]["max_length"]
    # An explicit --max-context-length export always had the lookahead rows; only a default export exercises the fix.
    positions = _position_rows(package)
    assert positions.get("capacity") is None, "the boundary model must be a default export, not --max-context-length"
    assert positions.get("target_rows") == positions.get("draft_rows") == context_length + 16, positions
    generated = 48
    tokens, failure, max_request_length = _decode_to_context_limit(package, monkeypatch, generated)
    assert max_request_length >= context_length, f"the engine serves only {max_request_length} tokens"
    assert failure is None, failure
    assert len(tokens) == generated

    # A paired export made before the fix has only context_length target rows. Its final verify window would read
    # rotary rows past the table, so the runtime caps its requests one verify window short of the context limit
    # (ResolveQwen4MaxRequestLength) instead of letting them reach the boundary.
    legacy = os.environ.get("ORT_QWEN4_TEST_LEGACY_BOUNDARY_MODEL")
    if legacy:
        legacy = Path(legacy)
        legacy_config = json.loads((legacy / "genai_config.json").read_text())
        assert legacy_config["search"]["max_length"] == context_length
        legacy_rows = _position_rows(legacy).get("target_rows", context_length)
        assert legacy_rows == context_length
        verify_rows = legacy_config["model"]["dflash2"]["num_draft_tokens"] + 1
        legacy_tokens, legacy_failure, legacy_limit = _decode_to_context_limit(legacy, monkeypatch, generated)
        assert (legacy_tokens, legacy_failure) == ([], None)
        assert legacy_limit == legacy_rows - verify_rows, legacy_limit
