# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License

from __future__ import annotations

import importlib
import importlib.util
import json
import logging
import os
import re
import shutil
import struct
import sys
import tempfile
import tracemalloc
import zlib
from functools import cache
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import onnxruntime_genai as og
import pytest
from _test_utils import register_plugin_ep, register_plugin_providers, run_subprocess
from conftest import get_path_for_model

logger = logging.getLogger(__name__)

# Register every available plug-in execution provider library (e.g. WebGPU) with ONNX Runtime.
register_plugin_providers(logger)

has_accelerator_ep = og.is_cuda_available() or og.is_dml_available() or og.is_webgpu_available()
devices = [] if has_accelerator_ep else ["cpu"]

if og.is_cuda_available():
    devices.append("cuda")

if og.is_dml_available():
    devices.append("dml")

if og.is_openvino_available():
    devices.append("openvino")

if og.is_webgpu_available():
    devices.append("webgpu")


@pytest.fixture
def test_data_path(request):
    return os.fspath(Path(request.config.getoption("--test_models")).parent)


def test_config(test_data_path):
    model_path = os.fspath(Path(test_data_path) / "models" / "hf-internal-testing" / "tiny-random-gpt2-fp32")
    config = og.Config(model_path)
    config.clear_providers()
    config.append_provider("cuda")
    config.clear_providers()
    config.set_provider_option("cuda", "infinite_clock", "1")
    config.set_provider_option("quantum", "break_universe", "true")
    config.append_provider("slide rule")


def test_tokenizer_create_from_config_and_path(test_data_path):
    model_path = os.fspath(Path(test_data_path) / "models" / "hf-internal-testing" / "tiny-random-gpt2-fp32")
    text = "She sells sea shells by the sea shore."

    config = og.Config(model_path)
    tokenizer_from_config = og.Tokenizer(config)
    tokenizer_from_path = og.Tokenizer(model_path)

    assert tokenizer_from_path.decode(tokenizer_from_config.encode(text)) == text


@pytest.mark.parametrize("model_type,timing,reason", [
    ("nemotron_speech", {}, "positive sample_rate"),
    ("gpt2", {"sample_rate": 100, "hop_length": 10, "subsampling_factor": 1}, "nemotron_speech model"),
])
def test_requested_timestamps_reject_invalid_model_config(test_data_path, model_type, timing, reason):
    model_path = os.fspath(Path(test_data_path) / "models" / "hf-internal-testing" / "tiny-random-gpt2-fp32")
    config = og.Config(model_path)
    with pytest.raises(RuntimeError, match=reason):
        config.overlay(json.dumps({"model": {"type": model_type, "timestamp_level": "word", **timing}}))


@pytest.fixture
def asr_example(monkeypatch):
    examples_path = Path(__file__).resolve().parents[2] / "examples" / "python"
    monkeypatch.syspath_prepend(os.fspath(examples_path))
    spec = importlib.util.spec_from_file_location("model_asr_example", examples_path / "model-asr.py")
    assert spec is not None and spec.loader is not None
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    return example


@pytest.mark.parametrize("use_segments", [False, True])
def test_asr_example_formats_empty_results(test_data_path, asr_example, use_segments):
    model_path = os.fspath(Path(test_data_path) / "models" / "hf-internal-testing" / "tiny-random-gpt2-fp32")
    model = og.Model(model_path)
    generator = og.Generator(model, og.GeneratorParams(model))
    postprocessor = og.ASRPostProcessor(generator)
    postprocessor.finalize()
    result = postprocessor.get_next_results()[0]
    assert isinstance(result, og.ASRPostProcessorResult)
    assert asr_example.format_timestamp_records(result, use_segments) == ""
    postprocessor.reset()
    postprocessor.finalize()
    for result in postprocessor.get_next_results():
        assert asr_example.format_timestamp_records(result, use_segments) == ""


def test_asr_example_decodes_all_generated_results(test_data_path, asr_example, capsys):
    model_path = os.fspath(Path(test_data_path) / "models" / "hf-internal-testing" / "tiny-random-gpt2-fp32")
    model = og.Model(model_path)
    params = og.GeneratorParams(model)
    params.set_search_options(max_length=10)
    generator = og.Generator(model, params)
    prompt = np.array([[0, 0, 0, 52]], dtype=np.int32)
    generator.append_tokens(prompt)
    postprocessor = og.ASRPostProcessor(generator)
    transcript = asr_example.decode_tokens(generator, postprocessor, "off", [])
    tokenizer = og.Tokenizer(model)
    plain = tokenizer.create_stream()
    expected = "".join(plain.decode(int(token_id)) for token_id in generator.get_sequence(0)[prompt.size:])
    assert transcript == expected
    assert capsys.readouterr().out == expected


@pytest.mark.parametrize(
    "timestamp_level,use_vad",
    [("off", False), ("word", False), ("segment", False), ("all", False), ("all", True)],
)
def test_asr_example_formats_speech_timestamps(test_data_path, asr_example, timestamp_level, use_vad):
    model_path = os.getenv("NEMOTRON_STREAMING_MODEL_PATH") or os.fspath(
        Path(test_data_path) / "models" / "nemotron-speech-streaming"
    )
    audio_path = Path(test_data_path) / "audios" / "jfk.flac"
    if not Path(model_path).is_dir() or not audio_path.is_file():
        pytest.skip("Nemotron streaming model and JFK audio are required")

    config = og.Config(model_path)
    config.clear_providers()
    config.overlay(
        json.dumps(
            {
                "model": {
                    "timestamp_level": timestamp_level,
                    "encoder": {"session_options": {"provider_options": []}},
                    "decoder": {"session_options": {"provider_options": []}},
                    "joiner": {"session_options": {"provider_options": []}},
                }
            }
        )
    )
    model = og.Model(config)
    processor = og.StreamingProcessor(model)
    processor.set_option("use_vad", "true" if use_vad else "false")
    tokenizer = og.Tokenizer(model)
    plain_stream = tokenizer.create_stream()
    generator = og.Generator(model, og.GeneratorParams(model))
    postprocessor = og.ASRPostProcessor(generator)
    sample_rate, chunk_samples, _ = asr_example.load_config(model_path)
    audio = asr_example.load_audio(audio_path, sample_rate)[: 2 * sample_rate]
    if use_vad:
        audio = np.concatenate((np.zeros(4 * sample_rate, dtype=np.float32), audio))

    words = []
    segments = []
    word_start_times = []
    text_fragments = []
    skipped_chunks = 0

    def process_result(result):
        timestamps = result.timestamp_result
        if timestamp_level == "off":
            assert timestamps is None
            assert asr_example.format_timestamp_records(result, False) == ""
            assert asr_example.format_timestamp_records(result, True) == ""
            return
        word_records = timestamps.words
        segment_records = timestamps.segments
        for record in [*word_records, *segment_records]:
            assert all(isinstance(bound, int) for bound in record.time_interval)
        assert asr_example.format_timestamp_records(result, False) == "".join(
            f"[{word.time_interval[0]} - {word.time_interval[1]}]{word.text.strip()} "
            for word in word_records
        )
        assert asr_example.format_timestamp_records(result, True) == "".join(
            f"[{segment.time_interval[0]} - {segment.time_interval[1]}]"
            f"{'' if segment.text[:1].isspace() else ' '}{segment.text}"
            for segment in segment_records
        )
        words.extend(word.text for word in word_records)
        segments.extend(segment.text for segment in segment_records)
        word_start_times.extend(word.time_interval[0] for word in word_records)

    def decode_inputs(inputs):
        generator.set_inputs(inputs)
        while not generator.is_done():
            generator.generate_next_token()
            text = "".join(plain_stream.decode(int(token_id)) for token_id in generator.get_next_tokens())
            postprocessor.process_next()
            step_results = postprocessor.get_next_results()
            assert "".join(result.text for result in step_results) == text
            text_fragments.append(text)
            for result in step_results:
                process_result(result)

    for offset in range(0, len(audio), chunk_samples):
        inputs = processor.process(audio[offset : offset + chunk_samples])
        if inputs is None:
            skipped_chunks += 1
            continue
        decode_inputs(inputs)

    inputs = processor.flush()
    if inputs is not None:
        decode_inputs(inputs)

    postprocessor.finalize()
    for result in postprocessor.get_next_results():
        assert result.text == ""
        process_result(result)
    transcript = "".join(text_fragments)
    assert transcript.strip()
    if timestamp_level in ("word", "all"):
        assert "".join(words) == transcript
    if timestamp_level in ("segment", "all"):
        assert "".join(segments) == transcript
    if use_vad:
        assert skipped_chunks > 0
        assert word_start_times[0] >= 3000
    postprocessor.finalize()
    for result in postprocessor.get_next_results():
        assert asr_example.format_timestamp_records(result, False) == ""
        assert asr_example.format_timestamp_records(result, True) == ""


def test_asr_postprocessor_results_are_borrowed_and_reads_are_repeatable(test_data_path):
    assert hasattr(og, "ASRPostProcessorTimestampResult")
    assert not hasattr(og, "ASRPostProcessorTimestamp")
    model_path = os.fspath(Path(test_data_path) / "models" / "hf-internal-testing" / "tiny-random-gpt2-fp32")
    model = og.Model(model_path)
    tokenizer = og.Tokenizer(model)
    plain = tokenizer.create_stream()
    params = og.GeneratorParams(model)
    params.set_search_options(max_length=10)
    generator = og.Generator(model, params)
    processor = og.ASRPostProcessor(generator)
    assert processor.get_next_results() == []
    processor.finalize()
    initial = processor.get_next_results()[0]
    assert initial.text == ""
    assert initial.timestamp_result is None
    processor.reset()
    with pytest.raises(RuntimeError, match="expired"):
        initial.text
    generator.append_tokens(np.array([[0, 0, 0, 52]], dtype=np.int32))
    retained = []
    for _ in range(2):
        generator.generate_next_token()
        for previous, expected_text in retained:
            assert previous.text == expected_text
        expected = plain.decode(int(generator.get_next_tokens()[0]))
        processor.process_next()
        for previous, _ in retained:
            with pytest.raises(RuntimeError, match="expired"):
                previous.text
            with pytest.raises(RuntimeError, match="expired"):
                previous.timestamp_result
        retained.clear()
        results = processor.get_next_results()
        assert len(results) == 1
        result = results[0]
        assert isinstance(result, og.ASRPostProcessorResult)
        assert result.text == expected
        assert result.timestamp_result is None
        assert processor.get_next_results()[0].text == expected
        with pytest.raises(AttributeError):
            result.text = "cannot overwrite native text"
        retained.append((result, expected))
    del generator
    processor.finalize()
    with pytest.raises(RuntimeError, match="expired"):
        result.text
    processor.finalize()
    final_result = processor.get_next_results()[0]
    assert final_result.text == ""
    processor.reset()
    assert processor.get_next_results() == []
    with pytest.raises(RuntimeError, match="expired"):
        final_result.text
    processor.finalize()
    before_destruction = processor.get_next_results()[0]
    copied_text = before_destruction.text
    del processor
    with pytest.raises(RuntimeError, match="expired"):
        before_destruction.text
    assert copied_text == ""


@pytest.mark.parametrize("search", [{"batch_size": 2}, {"num_beams": 2}])
def test_asr_postprocessor_rejects_multiple_sequences(test_data_path, search):
    model_path = os.fspath(Path(test_data_path) / "models" / "hf-internal-testing" / "tiny-random-gpt2-fp32")
    model = og.Model(model_path)
    params = og.GeneratorParams(model)
    params.set_search_options(max_length=10, **search)
    generator = og.Generator(model, params)
    with pytest.raises(RuntimeError, match="batch_size=1 and num_beams=1"):
        og.ASRPostProcessor(generator)


def test_asr_postprocessor_uses_generators_model(test_data_path):
    model_path = os.fspath(Path(test_data_path) / "models" / "hf-internal-testing" / "tiny-random-gpt2-fp32")
    model = og.Model(model_path)
    tokenizer = og.Tokenizer(model)
    plain = tokenizer.create_stream()
    params = og.GeneratorParams(model)
    params.set_search_options(max_length=10)
    generator = og.Generator(model, params)
    del model
    processor = og.ASRPostProcessor(generator)
    generator.append_tokens(np.array([[0, 0, 0, 52]], dtype=np.int32))
    generator.generate_next_token()
    processor.process_next()
    assert processor.get_next_results()[0].text == plain.decode(int(generator.get_next_tokens()[0]))


def test_asr_postprocessor_rejects_null_generator():
    with pytest.raises(TypeError):
        og.ASRPostProcessor(None)


def test_tokenizer_decodes_no_tokens_to_an_empty_string(test_data_path):
    # What is left after the prompt when generation stops on its first token; it used to SIGFPE.
    model_path = os.fspath(Path(test_data_path) / "models" / "hf-internal-testing" / "tiny-random-gpt2-fp32")
    tokenizer = og.Tokenizer(model_path)

    assert tokenizer.decode(np.array([], dtype=np.int32)) == ""
    assert tokenizer.decode(np.arange(4, dtype=np.int32)[4:]) == ""


def test_telemetry_control():
    og.disable_telemetry_events()
    og.enable_telemetry_events()


def test_log_callback(test_data_path):
    callback_invoked = False

    def _log_callback(log: str):
        nonlocal callback_invoked
        callback_invoked = True

    og.set_log_options(enabled=True, generate_next_token=True)
    og.set_log_callback(_log_callback)

    model_path = os.fspath(Path(test_data_path) / "models" / "hf-internal-testing" / "tiny-random-gpt2-fp32")
    config = og.Config(model_path)
    model = og.Model(config)

    search_params = og.GeneratorParams(model)
    generator = og.Generator(model, search_params)
    generator.append_tokens(np.array([[0, 0, 0, 52]], dtype=np.int32))
    generator.generate_next_token()

    assert callback_invoked, "Log callback was not invoked"

    og.set_log_callback(None)
    og.set_log_options(enabled=False)


def test_log_filename(test_data_path):
    callback_invoked = False

    def _log_callback(log: str):
        nonlocal callback_invoked
        callback_invoked = True

    og.set_log_callback(_log_callback)

    with tempfile.NamedTemporaryFile(mode="w+", suffix=".txt", delete=False) as log_file:
        og.set_log_options(enabled=True, generate_next_token=True, filename=log_file.name)

        model_path = os.fspath(Path(test_data_path) / "models" / "hf-internal-testing" / "tiny-random-gpt2-fp32")
        config = og.Config(model_path)
        model = og.Model(config)

        search_params = og.GeneratorParams(model)
        generator = og.Generator(model, search_params)
        generator.append_tokens(np.array([[0, 0, 0, 52]], dtype=np.int32))
        generator.generate_next_token()

        assert os.path.exists(log_file.name), f"Log file {log_file.name} was not created"
        assert os.path.getsize(log_file.name) > 0, f"Log file {log_file.name} is empty"
        assert not callback_invoked, (
            "Log callback was invoked. It should not have been since it was overridden by the log file."
        )

    og.set_log_options(enabled=False, filename="")
    og.set_log_callback(None)


def test_named_tensors():
    named_tensors = og.NamedTensors()
    named_tensors["input_ids"] = np.array([[0, 0, 0, 52], [0, 0, 195, 731]], dtype=np.int32)
    named_tensors["attention_mask"] = np.array([[1, 1, 1, 1], [1, 1, 1, 1]], dtype=np.int32)
    named_tensors["test1"] = og.Tensor(np.random.rand(2, 2).astype(np.float32))
    named_tensors["test2"] = og.Tensor(np.random.rand(2, 2).astype(np.float32))

    # List out the tensors:
    names = named_tensors.keys()
    print()  # To not print on the same line as the test name
    for name in names:
        print(name)
        # Assert that the named tensors contains the name
        assert name in named_tensors
        print(named_tensors[name].as_numpy())
        del named_tensors[name]

    # Test that the named tensors is empty
    assert len(named_tensors) == 0


@pytest.mark.parametrize("dtype", [np.int32, np.uint32, "l", "L", "q", "Q"])
def test_numpy_integer_tensor_round_trip(dtype):
    limits = np.iinfo(dtype)
    values = np.array([limits.min, limits.max], dtype=dtype)
    np.testing.assert_array_equal(og.Tensor(og.Tensor(values).as_numpy()).as_numpy(), values, strict=True)


@pytest.mark.parametrize(
    "relative_model_path",
    (
        [
            Path("hf-internal-testing") / "tiny-random-gpt2-fp32",
            Path("hf-internal-testing") / "tiny-random-gpt2-fp32-cuda",
            Path("hf-internal-testing") / "tiny-random-gpt2-fp16-cuda",
        ]
        if og.is_cuda_available()
        else [Path("hf-internal-testing") / "tiny-random-gpt2-fp32"]
    ),
)
def test_greedy_search(test_data_path, relative_model_path):
    model_path = os.fspath(Path(test_data_path) / "models" / relative_model_path)

    config = og.Config(model_path)  # Test using config vs path directly
    model = og.Model(config)

    search_params = og.GeneratorParams(model)
    batch_size = 2
    search_params = og.GeneratorParams(model)
    search_params.set_search_options(do_sample=False, max_length=10, batch_size=batch_size)

    generator = og.Generator(model, search_params)
    generator.append_tokens(np.array([[0, 0, 0, 52], [0, 0, 195, 731]], dtype=np.int32))

    assert int(search_params.get_search_options()["max_length"]) == 10
    assert search_params.get_search_options()["early_stopping"]
    assert int(generator.token_count()) == 4

    while not generator.is_done():
        # Test getting/setting logits
        logits = generator.get_logits()
        generator.set_logits(logits)
        generator.set_logits(logits)  # twice just to be sure buffer is still valid

        generator.generate_next_token()

    expected_sequence = np.array(
        [
            [0, 0, 0, 52, 204, 204, 204, 204, 204, 204],
            [0, 0, 195, 731, 731, 114, 114, 114, 114, 114],
        ],
        dtype=np.int32,
    )
    for i in range(batch_size):
        assert np.array_equal(expected_sequence[i], generator.get_sequence(i))
    assert int(generator.token_count()) == len(generator.get_sequence(0))


def test_marian_batch_sequence_values(test_data_path):
    model_path = os.fspath(Path(test_data_path) / "models" / "marian-batch-values")
    model = og.Model(model_path)

    params = og.GeneratorParams(model)
    params.set_search_options(batch_size=2)

    generator = og.Generator(model, params)
    generator.append_tokens(np.array([[5, 32000], [7, 8]], dtype=np.int32))
    generated_start = generator.token_count()
    generator.generate_next_token()

    assert generated_start == 2
    assert generator.get_sequence(0)[generated_start] == 2
    assert generator.get_sequence(1)[generated_start] == 3


@pytest.mark.parametrize(
    "relative_model_path",
    (
        [
            Path("hf-internal-testing") / "tiny-random-gpt2-fp32",
            Path("hf-internal-testing") / "tiny-random-gpt2-fp32-cuda",
            Path("hf-internal-testing") / "tiny-random-gpt2-fp16-cuda",
        ]
        if og.is_cuda_available()
        else [Path("hf-internal-testing") / "tiny-random-gpt2-fp32"]
    ),
)
def test_rewind_cuda(test_data_path, relative_model_path):
    model_path = os.fspath(Path(test_data_path) / "models" / relative_model_path)

    model = og.Model(model_path)

    # Batch size 1 (continuous decoding) case
    batch_size = 1
    search_params = og.GeneratorParams(model)
    search_params.set_search_options(do_sample=False, max_length=10, batch_size=batch_size)

    generator = og.Generator(model, search_params)
    generator.append_tokens(np.array([[0, 0, 195, 731]], dtype=np.int32))
    while not generator.is_done():
        generator.generate_next_token()

    expected_sequence = np.copy(generator.get_sequence(0))
    rewind_length = 3
    boundary_prefix = expected_sequence[: rewind_length + 1]
    control = og.Generator(model, search_params)
    control.append_tokens(boundary_prefix[np.newaxis, :])
    control_logits = np.copy(control.get_logits())

    generator.rewind_to(rewind_length)
    actual_logits = np.copy(generator.get_logits())
    assert np.allclose(control_logits, actual_logits, rtol=0, atol=1e-6)
    assert np.array_equal(boundary_prefix, generator.get_sequence(0))

    control.generate_next_token()
    generator.generate_next_token()
    assert np.array_equal(control.get_sequence(0), generator.get_sequence(0))

    generator.rewind_to(rewind_length)
    generator.append_tokens(np.array([[731, 731]], dtype=np.int32))
    while not generator.is_done():
        generator.generate_next_token()

    assert generator.get_sequence(0) is not None

    # Batch size > 1 case
    batch_size = 3
    search_params = og.GeneratorParams(model)
    search_params.set_search_options(do_sample=False, max_length=10, batch_size=batch_size)

    generator = og.Generator(model, search_params)
    generator.append_tokens(np.array([[0, 0, 0, 52], [0, 0, 195, 731], [64, 65, 66, 67]], dtype=np.int32))
    while not generator.is_done():
        generator.generate_next_token()

    for i in range(batch_size):
        assert generator.get_sequence(i) is not None

    generator.rewind_to(0)

    generator.append_tokens(
        np.array(
            [[52, 204, 204, 204], [731, 731, 114, 114], [67, 68, 69, 70]],
            dtype=np.int32,
        )
    )
    while not generator.is_done():
        generator.generate_next_token()

    for i in range(batch_size):
        assert generator.get_sequence(i) is not None


@pytest.mark.parametrize(
    "relative_model_path",
    ([Path("hf-internal-testing") / "tiny-random-gpt2-fp32"]),
)
def test_rewind(test_data_path, relative_model_path):
    model_path = os.fspath(Path(test_data_path) / "models" / relative_model_path)

    model = og.Model(model_path)

    expected_sequence = np.array(
        [0, 0, 195, 731, 731, 114, 114, 114, 114, 114],
        dtype=np.int32,
    )

    batch_size = 1
    search_params = og.GeneratorParams(model)
    search_params.set_search_options(do_sample=False, max_length=10, batch_size=batch_size)

    generator = og.Generator(model, search_params)
    generator.append_tokens(np.array([[0, 0, 195, 731]], dtype=np.int32))
    while not generator.is_done():
        generator.generate_next_token()

    assert np.array_equal(expected_sequence, generator.get_sequence(0))

    rewind_length = 3
    boundary_prefix = expected_sequence[: rewind_length + 1]
    control = og.Generator(model, search_params)
    control.append_tokens(boundary_prefix[np.newaxis, :])
    control_logits = np.copy(control.get_logits())

    generator.rewind_to(rewind_length)
    actual_logits = np.copy(generator.get_logits())
    assert np.allclose(control_logits, actual_logits, rtol=0, atol=1e-6)
    assert np.array_equal(boundary_prefix, generator.get_sequence(0))

    control.generate_next_token()
    generator.generate_next_token()
    assert np.array_equal(control.get_sequence(0), generator.get_sequence(0))

    generator.rewind_to(rewind_length)
    generator.append_tokens(np.array([[731, 731]], dtype=np.int32))
    while not generator.is_done():
        generator.generate_next_token()

    assert np.array_equal(expected_sequence, generator.get_sequence(0))

    generator.rewind_to(0)
    with pytest.raises(RuntimeError, match="no prior state"):
        generator.get_logits()
    assert len(generator.get_sequence(0)) == 0

    generator.append_tokens(np.array([[0, 0, 195, 731]], dtype=np.int32))
    while not generator.is_done():
        generator.generate_next_token()
    assert np.array_equal(expected_sequence, generator.get_sequence(0))


def test_rewind_into_full_prompt(test_data_path):
    model = og.Model(os.fspath(Path(test_data_path) / "models" / "hf-internal-testing" / "tiny-random-gpt2-fp32"))
    search_params = og.GeneratorParams(model)
    search_params.set_search_options(do_sample=False, max_length=10)
    generator = og.Generator(model, search_params)
    prompt = np.array([0, 0, 195, 731, 731, 114, 114, 114, 114, 114], dtype=np.int32)
    generator.append_tokens(prompt[np.newaxis, :])
    assert generator.is_done()
    generator.rewind_to(9)

    # Replaying the last prompt token fills the sequence again, so the token sampled after it is not added.
    generator.generate_next_token()
    assert generator.is_done()
    assert np.array_equal(prompt, generator.get_sequence(0))


@pytest.mark.parametrize("stop_at_eos", [False, True])
@pytest.mark.parametrize(
    "relative_model_path",
    [Path("hf-internal-testing") / "tiny-random-gpt2-fp32", Path("hf-internal-testing") / "tiny-random-lfm2-fp32"],
)
def test_append_tokens_after_generation(test_data_path, relative_model_path, stop_at_eos):
    model_path = os.fspath(Path(test_data_path) / "models" / relative_model_path)
    prompt = np.array([[0, 0, 195, 731]], dtype=np.int32)

    def new_generator(model):
        search_params = og.GeneratorParams(model)
        search_params.set_search_options(do_sample=False, max_length=20)
        return og.Generator(model, search_params)

    config = og.Config(model_path)
    if stop_at_eos:
        # The third greedy token becomes a stop token, which ends the search without joining the sequence.
        probe = new_generator(og.Model(model_path))
        probe.append_tokens(prompt)
        for _ in range(3):
            probe.generate_next_token()
        config.overlay(json.dumps({"model": {"eos_token_id": int(probe.get_sequence(0)[-1])}}))
    model = og.Model(config)

    generator = new_generator(model)
    generator.append_tokens(prompt)
    if stop_at_eos:
        while not generator.is_done():
            generator.generate_next_token()
    else:
        for _ in range(3):
            generator.generate_next_token()
    generator.append_tokens(np.array([[52, 64]], dtype=np.int32))

    # The last generated token, unless it stopped the search, must reach the model before the appended ones.
    control = new_generator(model)
    control.append_tokens(generator.get_sequence(0)[np.newaxis, :])
    assert np.allclose(control.get_logits(), generator.get_logits(), rtol=0, atol=1e-6)


def test_append_tokens_after_generation_with_guidance(test_data_path):
    model_path = os.fspath(Path(test_data_path) / "models" / "hf-internal-testing" / "tiny-random-gpt2-fp32")
    model = og.Model(model_path)
    tokenizer = og.Tokenizer(model)
    pattern = r"[0-9]{8}"
    prompt = np.array([[0, 0, 195, 731]], dtype=np.int32)

    def new_generator(guidance):
        search_params = og.GeneratorParams(model)
        search_params.set_search_options(do_sample=False, max_length=20)
        if guidance:
            search_params.set_guidance("regex", pattern)
        return og.Generator(model, search_params)

    try:
        generator = new_generator(guidance=True)
    except RuntimeError as error:
        if "guidance is unavailable" in str(error).lower():
            pytest.skip("ONNX Runtime GenAI was built without guidance support")
        raise
    generator.append_tokens(prompt)
    for _ in range(2):
        generator.generate_next_token()
    generator.append_tokens(np.array([tokenizer.encode("7")], dtype=np.int32))

    control = new_generator(guidance=False)
    control.append_tokens(generator.get_sequence(0)[np.newaxis, :])
    assert np.allclose(control.get_logits(), generator.get_logits(), rtol=0, atol=1e-6)

    # The grammar has to count the last generated token too, or the answer comes out too long.
    while not generator.is_done():
        generator.generate_next_token()
    answer = tokenizer.decode(generator.get_sequence(0)[prompt.shape[1] :])
    assert re.fullmatch(pattern, answer), answer


def _new_ff_tokens_generator(test_data_path, device, pattern):
    # The CUDA copies of the tiny GPT-2 model have no tokenizer files, which guidance needs.
    config = og.Config(os.fspath(Path(test_data_path) / "models" / "hf-internal-testing" / "tiny-random-gpt2-fp32"))
    config.clear_providers()
    if device != "cpu":
        config.append_provider(device)
    model = og.Model(config)
    search_params = og.GeneratorParams(model)
    search_params.set_search_options(do_sample=False, max_length=10)
    search_params.set_guidance("regex", pattern, enable_ff_tokens=True)
    try:
        generator = og.Generator(model, search_params)
    except RuntimeError as error:
        if "guidance is unavailable" in str(error).lower():
            pytest.skip("ONNX Runtime GenAI was built without guidance support")
        raise
    generator.append_tokens(np.array([[0, 0, 195, 731]], dtype=np.int32))
    # The first step picks the digit; committing it to the grammar forces the words after it.
    generator.generate_next_token()
    return og.Tokenizer(model), generator


ff_tokens_devices = ["cpu", "cuda"] if og.is_cuda_available() else ["cpu"]


@pytest.mark.parametrize("device", ff_tokens_devices)
@pytest.mark.parametrize("next_call", ["generate_next_token", "get_logits"])
@pytest.mark.parametrize(
    "pattern",
    [
        # The forced words run past max_length.
        r"[0-9] to the and of in is on that for it",
        # The forced words fill the sequence, and the grammar still wants a digit after them.
        r"[0-9] to the and of in[0-9]",
    ],
)
def test_guidance_ff_tokens_stop_at_max_length(test_data_path, device, next_call, pattern):
    tokenizer, generator = _new_ff_tokens_generator(test_data_path, device, pattern)
    getattr(generator, next_call)()
    assert generator.is_done()
    sequence = generator.get_sequence(0)
    assert len(sequence) == 10
    assert re.fullmatch(r"[0-9] to the and of in", tokenizer.decode(sequence[4:]))


@pytest.mark.parametrize("device", ff_tokens_devices)
def test_guidance_ff_tokens_leave_no_room_for_append(test_data_path, device):
    _, generator = _new_ff_tokens_generator(test_data_path, device, r"[0-9] to the and of in is on that for it")
    # The append first runs the digit, and the words the grammar forces after it fill the sequence.
    with pytest.raises(RuntimeError, match="exceeds max length"):
        generator.append_tokens(np.array([[52]], dtype=np.int32))
    assert generator.is_done()
    assert len(generator.get_sequence(0)) == 10


def _new_sliding_window_generator(directory, test_data_path, device, max_length, pattern=None):
    # slide_inputs, as in Qualcomm AI Hub exports, pads every input to whole windows, here of 4 tokens.
    source = Path(test_data_path) / "models" / "hf-internal-testing" / "tiny-random-gpt2-fp32"
    config = json.loads((source / "genai_config.json").read_text())
    vocab_size = config["model"]["vocab_size"]
    window = {"window_size": 4, "slide_inputs": True}
    config["model"].update(type="llama", decoder={"filename": "model.onnx", "sliding_window": window})
    (directory / "genai_config.json").write_text(json.dumps(config))
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy(source / name, directory)
    # The logits ignore the input and pick token 0 unless guidance masks it.
    graph = onnx.helper.make_graph(
        [
            onnx.helper.make_node("Shape", ["input_ids"], ["input_shape"]),
            onnx.helper.make_node("Concat", ["input_shape", "vocab_size"], ["logits_shape"], axis=0),
            onnx.helper.make_node("Expand", ["row", "logits_shape"], ["logits"]),
        ],
        "sliding_window",
        [onnx.helper.make_tensor_value_info("input_ids", onnx.TensorProto.INT32, ["batch", "sequence"])],
        [onnx.helper.make_tensor_value_info("logits", onnx.TensorProto.FLOAT, ["batch", "sequence", vocab_size])],
        [
            onnx.helper.make_tensor("row", onnx.TensorProto.FLOAT, [vocab_size], np.eye(1, vocab_size)[0]),
            onnx.helper.make_tensor("vocab_size", onnx.TensorProto.INT64, [1], [vocab_size]),
        ],
    )
    opset = [onnx.helper.make_opsetid("", 17)]
    onnx.save(onnx.helper.make_model(graph, opset_imports=opset, ir_version=10), directory / "model.onnx")

    model_config = og.Config(os.fspath(directory))
    model_config.clear_providers()
    if device != "cpu":
        model_config.append_provider(device)
    model = og.Model(model_config)
    search_params = og.GeneratorParams(model)
    search_params.set_search_options(do_sample=False, max_length=max_length)
    if pattern:
        search_params.set_guidance("regex", pattern, enable_ff_tokens=True)
    try:
        return og.Tokenizer(model), og.Generator(model, search_params)
    except RuntimeError as error:
        if "guidance is unavailable" in str(error).lower():
            pytest.skip("ONNX Runtime GenAI was built without guidance support")
        raise


@pytest.mark.parametrize("device", ff_tokens_devices)
def test_sliding_window_append_counts_padding(tmp_path, test_data_path, device):
    _, generator = _new_sliding_window_generator(tmp_path, test_data_path, device, 10)
    with pytest.raises(RuntimeError, match="exceeds max length"):
        generator.append_tokens(np.arange(1, 10, dtype=np.int32)[np.newaxis, :])  # padded to 12
    assert len(generator.get_sequence(0)) == 0

    generator.append_tokens(np.arange(1, 6, dtype=np.int32)[np.newaxis, :])  # padded to 8
    while not generator.is_done():
        generator.generate_next_token()
    assert list(generator.get_sequence(0)[3:]) == [1, 2, 3, 4, 5, 0, 0]


@pytest.mark.parametrize("device", ff_tokens_devices)
@pytest.mark.parametrize("next_call", ["generate_next_token", "get_logits", "append_tokens"])
@pytest.mark.parametrize(
    "pattern,max_length,kept",
    [
        # The ten forced words pad to 12 with 7 slots left, so one window of four words is kept.
        (r"[0-9] to the and of in is on that for it", 12, " to the and of"),
        # " in" is dropped, so the digit the grammar wants after it must not be generated.
        (r"[0-9] to the and of in[0-9]", 12, " to the and of"),
        # With 3 slots left no window fits, and the append fails before the last token runs.
        (r"[0-9] to the and of in is on that for it", 8, ""),
    ],
    ids=["ten-words", "words-then-digit", "no-window-left"],
)
def test_guidance_ff_tokens_stop_at_padded_max_length(
    tmp_path, test_data_path, device, next_call, pattern, max_length, kept
):
    tokenizer, generator = _new_sliding_window_generator(tmp_path, test_data_path, device, max_length, pattern)
    generator.append_tokens(np.array([[1, 2, 3, 4]], dtype=np.int32))
    generator.generate_next_token()
    if next_call == "append_tokens":
        with pytest.raises(RuntimeError, match="exceeds max length"):
            generator.append_tokens(np.array([[1]], dtype=np.int32))
    else:
        getattr(generator, next_call)()
    sequence = generator.get_sequence(0)
    if next_call != "generate_next_token":
        # Dropped forced words end the generation like a stop token, so one more step adds nothing.
        assert not generator.is_done()
        generator.generate_next_token()
        assert len(generator.get_sequence(0)) == len(sequence)
    assert generator.is_done()
    assert len(sequence) <= max_length
    assert re.fullmatch("[0-9]" + kept, tokenizer.decode(sequence[4:]))


@pytest.mark.parametrize("device", ff_tokens_devices)
def test_guidance_append_counts_padding_before_running_last_token(tmp_path, test_data_path, device):
    pattern = r"[0-9] to the and of in is on that for it"
    _, generator = _new_sliding_window_generator(tmp_path, test_data_path, device, 12, pattern)
    generator.append_tokens(np.array([[1, 2, 3, 4]], dtype=np.int32))
    generator.generate_next_token()
    # Five tokens pad to 8, which does not fit after 5, so the last token and its forced words stay out.
    with pytest.raises(RuntimeError, match="exceeds max length"):
        generator.append_tokens(np.arange(1, 6, dtype=np.int32)[np.newaxis, :])
    assert len(generator.get_sequence(0)) == 5


@pytest.mark.parametrize("device", ff_tokens_devices)
def test_guidance_ff_tokens_fit_with_padding(tmp_path, test_data_path, device):
    pattern = r"[0-9] to the and of in is on that for it"
    tokenizer, generator = _new_sliding_window_generator(tmp_path, test_data_path, device, 20, pattern)
    generator.append_tokens(np.array([[1, 2, 3, 4]], dtype=np.int32))
    while not generator.is_done():
        generator.generate_next_token()
    # The ten forced words fill three windows after two pad tokens.
    sequence = generator.get_sequence(0)
    assert len(sequence) == 17
    assert tokenizer.decode(sequence[7:]) == " to the and of in is on that for it"


# Test Model Loading with No Chat Template
@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("batch", [True, False])
def test_tokenizer_encode_decode(device, phi2_for, batch):
    model_path = phi2_for(device)

    model = og.Model(model_path)
    tokenizer = og.Tokenizer(model)

    prompts = [
        "This is a test.",
        "Rats are awesome pets!",
        "The quick brown fox jumps over the lazy dog.",
    ]
    sequences = None
    if batch:
        sequences = tokenizer.encode_batch(prompts)
        decoded_strings = tokenizer.decode_batch(sequences)
        assert prompts == decoded_strings
    else:
        for prompt in prompts:
            sequence = tokenizer.encode(prompt)
            decoded_string = tokenizer.decode(sequence)
            assert prompt == decoded_string


# Test Chat Template Supported Model
@pytest.mark.parametrize("device", devices)
def test_phi3_chat_template(device, phi3_for):
    model_path = phi3_for(device)

    model = og.Model(model_path)
    tokenizer = og.Tokenizer(model)

    messages = """[{"role": "system", "content": "This is a test."}, {"role": "user", "content": "Hi, how are you?"}]"""

    try:
        tokenizer.apply_chat_template(messages=messages, add_generation_prompt=True)
    except Exception as e:
        raise AssertionError(f"Error while trying to apply chat template: {e}") from e


# Test Chat Template Unsupported Model with Template String Override
@pytest.mark.parametrize("device", devices)
def test_phi2_chat_template(device, phi2_for):
    model_path = phi2_for(device)

    model = og.Model(model_path)
    tokenizer = og.Tokenizer(model)

    messages = """[{"role": "system", "content": "This is a test."}, {"role": "user", "content": "Hi, how are you?"}]"""

    # Note: this should work, even though phi-2 has no official chat template, as we override it and pass one in
    template = """{% for message in messages %}{% if message['role'] == 'system' %}{{'<|system|>\n' + message['content'] + '<|end|>\n'}}{% elif message['role'] == 'user' %}{{'<|user|>\n' + message['content'] + '<|end|>\n'}}{% elif message['role'] == 'assistant' %}{{'<|assistant|>\n' + message['content'] + '<|end|>\n'}}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>\n' }}{% else %}{{ eos_token }}{% endif %}"""
    template_string = f"""{template}"""
    try:
        tokenizer.apply_chat_template(template_str=template_string, messages=messages, add_generation_prompt=True)
    except Exception as e:
        raise AssertionError(f"Error while trying to override chat template: {e}") from e


@pytest.mark.parametrize("device", devices)
def test_stream(device, phi2_for):
    model = og.Model(phi2_for(device))
    tokenizer = og.Tokenizer(model)
    stream = tokenizer.create_stream()

    prompts = [
        "This is a test.",
        "Rats are awesome pets!",
        "The quick brown fox jumps over the lazy dog.",
    ]

    for prompt in prompts:
        sequence = tokenizer.encode(prompt)
        decoded_string = ""
        for token in sequence:
            decoded_string += stream.decode(token)

        assert decoded_string == prompt


@pytest.mark.parametrize("device", devices)
def test_batching(device, phi2_for):
    if device == "dml":
        pytest.skip("EP DML does not support batching")

    model = og.Model(phi2_for(device))
    tokenizer = og.Tokenizer(model)

    prompts = [
        "This is a test.",
        "Rats are awesome pets!",
        "The quick brown fox jumps over the lazy dog.",
    ]

    params = og.GeneratorParams(model)
    params.set_search_options(max_length=20, batch_size=len(prompts))  # To run faster

    generator = og.Generator(model, params)
    generator.append_tokens(tokenizer.encode_batch(prompts))
    while not generator.is_done():
        generator.generate_next_token()
    for _i in range(len(prompts)):
        print(tokenizer.decode(generator.get_sequence(0)))


@pytest.mark.parametrize("device", devices)
def test_e2e(device, phi2_for):
    model = og.Model(phi2_for(device))
    tokenizer = og.Tokenizer(model)

    assert tokenizer.bos_token_id == 50256
    assert tokenizer.pad_token_id == 50256
    assert len(tokenizer.eos_token_ids) == 1
    assert tokenizer.eos_token_ids[0] == 50256

    prompts = [
        "This is a test.",
    ]

    params = og.GeneratorParams(model)
    params.set_search_options(max_length=20, batch_size=len(prompts))  # To run faster

    generator = og.Generator(model, params)
    generator.append_tokens(tokenizer.encode_batch(prompts))
    while not generator.is_done():
        generator.generate_next_token()
    for _i in range(len(prompts)):
        print(tokenizer.decode(generator.get_sequence(0)))


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("wrapper_bytes_function", [lambda x: x, bytearray, memoryview])
def test_load_model_from_memory(device, wrapper_bytes_function, phi2_for):
    model_path = phi2_for(device)
    config = og.Config(model_path)
    model_data = None
    with open(os.path.join(model_path, "model.onnx"), "rb") as model_file:
        model_data = wrapper_bytes_function(model_file.read())

    config.add_model_data("model.onnx", model_data)
    model = og.Model(config)
    config.remove_model_data("model.onnx")
    tokenizer = og.Tokenizer(model)

    prompts = [
        "This is a test.",
    ]

    params = og.GeneratorParams(model)
    params.set_search_options(max_length=20, batch_size=len(prompts))  # To run faster

    generator = og.Generator(model, params)
    generator.append_tokens(tokenizer.encode_batch(prompts))
    while not generator.is_done():
        generator.generate_next_token()
    for _i in range(len(prompts)):
        print(tokenizer.decode(generator.get_sequence(0)))


@pytest.mark.parametrize(
    "relative_model_path",
    (
        [
            (Path("hf-internal-testing") / "tiny-random-gpt2-fp32", "CPU"),
            (Path("hf-internal-testing") / "tiny-random-gpt2-fp32-cuda", "CUDA"),
            (Path("hf-internal-testing") / "tiny-random-gpt2-fp16-cuda", "CUDA"),
        ]
        if og.is_cuda_available()
        else [(Path("hf-internal-testing") / "tiny-random-gpt2-fp32", "CPU")]
    ),
)
def test_model_device_type(test_data_path, relative_model_path):
    model_path = os.fspath(Path(test_data_path) / "models" / relative_model_path[0])

    model = og.Model(model_path)

    assert model.device_type == relative_model_path[1]


@pytest.mark.parametrize(
    "relative_model_path",
    (
        [
            Path("hf-internal-testing") / "tiny-random-gpt2-fp32",
            Path("hf-internal-testing") / "tiny-random-gpt2-fp32-cuda",
            Path("hf-internal-testing") / "tiny-random-gpt2-fp16-cuda",
        ]
        if og.is_cuda_available()
        else [
            Path("hf-internal-testing") / "tiny-random-gpt2-fp32",
        ]
    ),
)
def test_get_output(test_data_path, relative_model_path):
    model_path = os.fspath(Path(test_data_path) / "models" / relative_model_path)

    model = og.Model(model_path)

    search_params = og.GeneratorParams(model)
    input_ids = np.array([[0, 0, 0, 52], [0, 0, 195, 731]], dtype=np.int32)
    search_params.set_search_options(do_sample=False, max_length=10, batch_size=input_ids.shape[0])

    generator = og.Generator(model, search_params)
    generator.append_tokens(input_ids)

    # check prompt
    # full logits has shape [2, 4, 1000]. Sample 1 for every 200 tokens and the expected sampled logits has shape [2, 4, 5]
    expected_sampled_logits_prompt = np.array(
        [
            [
                [0.29694548, 0.00955007, 0.0430819, 0.10063869, 0.0437237],
                [0.27329233, 0.00841076, -0.1060291, 0.11328877, 0.13369876],
                [0.30323744, 0.0545997, 0.03894716, 0.11702324, 0.0410665],
                [-0.12675379, -0.04443946, 0.14492269, 0.03021223, -0.03212897],
            ],
            [
                [0.29694548, 0.00955007, 0.0430819, 0.10063869, 0.0437237],
                [0.27329233, 0.00841076, -0.1060291, 0.11328877, 0.13369876],
                [-0.04699047, 0.17915794, 0.20838135, 0.10888482, -0.00277808],
                [0.2938929, -0.10538938, -0.00226692, 0.12050669, -0.10622668],
            ],
        ]
    )
    logits = generator.get_output("logits")
    assert np.allclose(logits[:, :, ::200], expected_sampled_logits_prompt, atol=1e-3)
    generator.generate_next_token()
    generator.generate_next_token()

    # check for the 1st token generation
    # full logits has shape [2, 1, 1000]. Sample 1 for every 200 tokens and the expected sampled logits has shape [2, 1, 5]
    expected_sampled_logits_token_gen = np.array(
        [
            [[0.03742531, -0.05752287, 0.14159015, 0.04210977, -0.1484456]],
            [[0.3041716, -0.08701379, -0.03778192, 0.07471392, -0.02049096]],
        ]
    )
    logits = generator.get_output("logits")
    assert np.allclose(logits[:, :, ::200], expected_sampled_logits_token_gen, atol=1e-3)


@pytest.mark.parametrize("device", devices)
def test_hidden_states(qwen_for, device):
    model = og.Model(qwen_for(device))

    search_params = og.GeneratorParams(model)
    input_ids = np.array([[0, 0, 0, 52], [0, 0, 195, 731]], dtype=np.int32)
    search_params.set_search_options(do_sample=False, max_length=10, batch_size=input_ids.shape[0])

    generator = og.Generator(model, search_params)
    generator.append_tokens(input_ids)
    generator.generate_next_token()
    hidden_states = generator.get_output("hidden_states")
    assert hidden_states.shape == (2, 4, 896)
    generator.generate_next_token()
    hidden_states = generator.get_output("hidden_states")
    assert hidden_states.shape == (2, 1, 896)


@pytest.mark.skipif(not og.is_cuda_available(), reason="Pipeline model uses a mix of CPU and CUDA EP.")
@pytest.mark.parametrize("relative_model_path", [Path("pipeline-model")])
def test_pipeline_model(test_data_path, phi2_for, relative_model_path):
    def _extract_subgraph(
        input_path: os.PathLike,
        output_path: os.PathLike,
        input_names: list[str],
        output_names: list[str],
    ):
        """Extract a subgraph from the input model and save it to the output path"""

        model = onnx.load(input_path)
        # Add all value info out the model output to value_info list for the
        # extractor to find the value properly
        model.graph.value_info.extend(model.graph.output)

        e = onnx.utils.Extractor(model)
        extracted = e.extract_model(input_names, output_names)

        onnx.save(
            extracted,
            output_path,
            save_as_external_data=True,
            location=f"{Path(output_path).name}.data",
        )

    def _split(onnx_model_path: os.PathLike, output_dir: os.PathLike):
        """Split the model into three models: embedding model, transformer model, and lm_head model."""
        num_layers = 1
        inputs_and_outputs = [
            (["input_ids"], ["/model/embed_tokens/Gather/output_0"]),
            (
                ["/model/embed_tokens/Gather/output_0", "attention_mask"]
                + [f"past_key_values.{i}.{kv}" for kv in ["key", "value"] for i in range(num_layers)],
                ["hidden_states"] + [f"present.{i}.{kv}" for kv in ["key", "value"] for i in range(num_layers)],
            ),
            (["hidden_states"], ["logits"]),
        ]

        for i, split_name in enumerate(["embeds", "transformer", "lm_head"]):
            split_model_path = output_dir / f"{split_name}.onnx"
            _extract_subgraph(
                onnx_model_path,
                split_model_path,
                inputs_and_outputs[i][0],
                inputs_and_outputs[i][1],
            )

    _split(
        Path(phi2_for("cuda")) / "model.onnx",
        Path(test_data_path) / "models" / relative_model_path,
    )

    model_path = os.fspath(Path(test_data_path) / "models" / relative_model_path)
    model = og.Model(model_path)
    tokenizer = og.Tokenizer(model)

    prompts = [
        "This is a test.",
        "Rats are awesome pets!",
        "The quick brown fox jumps over the lazy dog.",
    ]

    params = og.GeneratorParams(model)
    params.set_search_options(max_length=20, batch_size=len(prompts))

    generator = og.Generator(model, params)
    generator.append_tokens(tokenizer.encode_batch(prompts))
    while not generator.is_done():
        generator.generate_next_token()

    expected_output = [
        "This is a test.\n        # TOD import * doct proofingrad",
        'Rats are awesome pets!\n    """\n\n',
        'The quick brown fox jumps over the lazy dog.\n    """\n\n',
    ]
    for i in range(len(prompts)):
        actual_output = tokenizer.decode(generator.get_sequence(i))
        equal = np.array_equal(expected_output[i], actual_output)

        if not equal:
            print("test_pipeline_model:", flush=True)
            print(f"expected = {expected_output[i]!r}", flush=True)
            print(f"actual = {actual_output!r}", flush=True)
        assert equal


@pytest.mark.parametrize("relative_model_path", [Path("phi3-v")])
@pytest.mark.parametrize("relative_image_path", [Path("images") / "sheet.png"])
def test_phi3v_preprocessing(test_data_path, relative_model_path, relative_image_path):
    model_path = os.fspath(Path(test_data_path) / "models" / relative_model_path)
    model = og.Model(model_path)

    processor = model.create_multimodal_processor()

    image_path = os.fspath(Path(test_data_path) / relative_image_path)
    images = og.Images.open(image_path)

    prompt = "<|user|>\n<|image_1|>\n Can you convert the table to markdown format?\n<|end|>\n<|assistant|>\n"
    _ = processor(prompt, images=images)


@pytest.mark.parametrize("relative_model_path", [Path("phi3-v")])
@pytest.mark.parametrize("relative_image_path", [Path("images") / "sheet.png"])
def test_phi3v_preprocessing_load_image_from_bytes(test_data_path, relative_model_path, relative_image_path):
    model_path = os.fspath(Path(test_data_path) / "models" / relative_model_path)
    model = og.Model(model_path)

    processor = model.create_multimodal_processor()

    image_path = os.fspath(Path(test_data_path) / relative_image_path)
    images = None
    with open(image_path, "rb") as image:
        bytes = image.read()
        images = og.Images.open_bytes(bytes)

    prompt = "<|user|>\n<|image_1|>\n Can you convert the table to markdown format?\n<|end|>\n<|assistant|>\n"
    _ = processor(prompt, images=images)


@pytest.mark.parametrize("relative_model_path", [Path("phi3-v")])
@pytest.mark.parametrize(
    "relative_image_paths",
    [[Path("images") / "australia.jpg", Path("images") / "sheet.png"]],
)
def test_phi3v_preprocessing_multiple_images(test_data_path, relative_model_path, relative_image_paths):
    model_path = os.fspath(Path(test_data_path) / "models" / relative_model_path)
    model = og.Model(model_path)

    processor = model.create_multimodal_processor()

    image_paths = [
        os.fspath(Path(test_data_path) / relative_image_path) for relative_image_path in relative_image_paths
    ]
    images = og.Images.open(*image_paths)

    prompt = "<|user|>\n"
    for i in range(len(relative_image_paths)):
        prompt += f"<|image_{i + 1}|>\n"

    prompt += " What is shown in this two images?\n<|end|>\n<|assistant|>\n"
    _ = processor(prompt, images=images)


@cache
def _register_florence_cuda_plugin():
    if register_plugin_ep("cuda"):
        return
    plugin_path = os.environ.get("ORT_CUDA_PLUGIN_EP_PATH")
    if not plugin_path:
        pytest.fail("A Florence-2 CUDA package requires a registered CUDA plugin EP for qualification")
    og.register_execution_provider_library("CUDAExecutionProvider", plugin_path)


@cache
def _register_florence_webgpu_plugin():
    if not register_plugin_ep("webgpu") and (plugin_path := os.environ.get("ORT_WEBGPU_PLUGIN_EP_PATH")):
        og.register_execution_provider_library("WebGpuExecutionProvider", plugin_path)


def _florence_model_config(model_path, provider):
    config = og.Config(os.fspath(model_path))
    if provider == "cuda":
        _register_florence_cuda_plugin()
        # Classic CUDA ignores the hardware filter; only the plugin path reports the mismatch.
        config.set_decoder_provider_options_hardware_device_type("cuda", "cpu")
        with pytest.raises(RuntimeError, match="No devices matched the filtering criteria"):
            og.Model(config)
        config.set_decoder_provider_options_hardware_device_type("cuda", "gpu")
    elif provider == "webgpu":
        _register_florence_webgpu_plugin()
    return config


@pytest.mark.parametrize(
    ("precision", "provider"), [("fp32", "cpu"), ("fp16", "cuda"), ("fp32", "webgpu"), ("fp16", "webgpu")]
)
@pytest.mark.parametrize("checkpoint", ["florence-2-base", "florence-2-base-ft"])
def test_florence2_generation(request, checkpoint, precision, provider):
    model_path = get_path_for_model(request.config.getoption("--test_models"), checkpoint, precision, provider)
    config = _florence_model_config(model_path, provider)
    if provider == "webgpu":
        config.set_provider_option("webgpu", "enableGraphCapture", "1")
        with pytest.raises(RuntimeError, match="Florence-2 does not support graph capture"):
            og.Model(config)
        config.set_provider_option("webgpu", "enableGraphCapture", "0")
    config.overlay(
        json.dumps(
            {
                "model": {
                    "encoder": {"run_options": {"terminate_session": "1"}},
                    "decoder": {"run_options": {"terminate_session": "0"}},
                }
            }
        )
    )
    model = og.Model(config)
    assert model.device_type.lower() == provider
    processor = model.create_multimodal_processor()
    image_path = os.fspath(Path(__file__).resolve().parents[1] / "images" / "cars.jpg")
    images = og.Images.open(image_path)
    inputs = processor("<OD>", images=images)
    assert inputs["encoder_input_ids"].as_numpy().tolist() == [
        [0, 574, 22486, 5, 8720, 19, 4120, 766, 11, 5, 2274, 4, 2]
    ]

    params = og.GeneratorParams(model)
    params.set_search_options(max_length=32)
    generator = og.Generator(model, params)
    with pytest.raises(RuntimeError, match="Terminated"):
        generator.set_inputs(inputs)
    generator.set_runtime_option("terminate_session", "0")
    invalid = og.NamedTensors()
    for name in inputs.keys():  # noqa: SIM118 - NamedTensors does not implement iteration.
        invalid[name] = inputs[name]
    seed = inputs["input_ids"].as_numpy()
    mask = inputs["source_attention_mask"].as_numpy()
    invalid["input_ids"] = seed.astype(np.int16)
    with pytest.raises(RuntimeError, match="CPU int32 input_ids"):
        generator.set_inputs(invalid)
    invalid["input_ids"] = seed.ravel()
    with pytest.raises(RuntimeError, match="two-token input_ids seed"):
        generator.set_inputs(invalid)
    invalid["input_ids"] = seed[:, ::-1].copy()
    with pytest.raises(RuntimeError, match="two-token input_ids seed"):
        generator.set_inputs(invalid)
    invalid["input_ids"] = inputs["input_ids"]
    invalid["source_attention_mask"] = mask[:, :-1].copy()
    with pytest.raises(RuntimeError, match="source mask must match"):
        generator.set_inputs(invalid)
    invalid["source_attention_mask"] = inputs["source_attention_mask"]
    invalid["pixel_values"] = np.zeros((1, 3, 1, 1), dtype=np.float32)
    with pytest.raises(RuntimeError, match="pixel_values must match"):
        generator.set_inputs(invalid)
    generator.set_runtime_option("terminate_session", "1")
    with pytest.raises(RuntimeError, match="Terminated"):
        generator.set_inputs(inputs)
    generator.set_runtime_option("terminate_session", "0")
    with pytest.raises(RuntimeError, match="requires inputs from its multimodal processor"):
        generator.get_logits()
    generator.set_inputs(inputs)
    np.testing.assert_array_equal(generator.get_input("encoder_input_ids"), inputs["encoder_input_ids"].as_numpy())
    cross_mask = generator.get_output("encoder_attention_mask")
    assert cross_mask.shape == (1, 577 + mask.shape[1])
    assert generator.get_sequence(0).tolist() == [2, 0]
    assert not generator.is_done()
    with pytest.raises(RuntimeError, match="already received inputs"):
        generator.set_inputs(inputs)
    del invalid["num_image_tokens"]
    invalid["pixel_values"] = inputs["pixel_values"]
    with pytest.raises(RuntimeError, match="already received inputs"):
        generator.set_inputs(invalid)
    stream = processor.create_stream()
    pieces = []
    while not generator.is_done():
        generator.generate_next_token()
        token = int(generator.get_next_tokens()[0])
        if token != 2:
            pieces.append(stream.decode(token))
    output = generator.get_sequence(0)
    assert generator.get_next_tokens().tolist() == [2]
    decoded = processor.decode(output[2:-1] if output[-1] == 2 else output[2:])
    assert "".join(pieces) == decoded
    assert "car" in decoded.lower()
    assert re.search(r"(?:<loc_\d+>){4}", decoded)
    with pytest.raises(RuntimeError, match=r"[Rr]ewind"):
        generator.rewind_to(0)

    sheet_path = Path(image_path).with_name("sheet.png")
    ocr = og.Generator(model, params)
    ocr.set_runtime_option("terminate_session", "0")
    ocr.set_inputs(processor("<OCR_WITH_REGION>", images=og.Images.open(os.fspath(sheet_path))))
    while not ocr.is_done():
        ocr.generate_next_token()
    assert re.search(r"A(?:<loc_\d+>){8}", processor.decode(ocr.get_sequence(0)[2:]))

    grounding = processor("<CAPTION_TO_PHRASE_GROUNDING>a green car", images=images)
    assert not np.array_equal(inputs["encoder_input_ids"].as_numpy(), grounding["encoder_input_ids"].as_numpy())
    params.set_search_options(max_length=3)
    capped = og.Generator(model, params)
    capped.set_runtime_option("terminate_session", "0")
    capped.set_inputs(grounding)
    capped.generate_next_token()
    assert capped.is_done()
    assert capped.get_next_tokens().tolist() == [2]
    # Search may expose EOS as a next token without appending it to the sequence.
    assert capped.get_sequence(0).tolist() in ([2, 0], [2, 0, 2])

    if provider == "cpu":
        failed = og.Generator(model, params)
        failed.set_runtime_option("terminate_session", "0")
        invalid["encoder_input_ids"] = np.full(mask.shape, np.iinfo(np.int32).max, dtype=np.int32)
        with pytest.raises(RuntimeError, match="encoder/EmbedTokens"):
            failed.set_inputs(invalid)
        with pytest.raises(RuntimeError, match="inference failed; create a new generator"):
            failed.set_runtime_option("terminate_session", "0")
        with pytest.raises(RuntimeError, match="Terminated"):
            failed.generate_next_token()

    with pytest.raises(RuntimeError, match="one image"):
        processor("<CAPTION>")
    with pytest.raises(RuntimeError, match="one image"):
        processor("<CAPTION>", images=og.Images.open(image_path, image_path))
    with pytest.raises(RuntimeError, match="Invalid input"):
        processor("<CAPTION_TO_PHRASE_GROUNDING>", images=images)
    with pytest.raises(RuntimeError, match="encoder input limit"):
        processor("car " * 1024, images=images)
    params.set_search_options(max_length=1025)
    with pytest.raises(RuntimeError, match="cannot be greater than model context_length"):
        og.Generator(model, params)
    params.set_search_options(max_length=32, num_beams=2)
    with pytest.raises(RuntimeError, match="greedy"):
        og.Generator(model, params)
    params.set_search_options(num_beams=1)
    params.set_guidance("regex", "a car", True)
    with pytest.raises(RuntimeError, match="does not support guidance"):
        og.Generator(model, params)


@pytest.mark.parametrize(("precision", "provider", "atol"), [("fp32", "cpu", 0.02), ("fp16", "cuda", 0.1)])
def test_florence2_cached_logits_match_reference(tmp_path, precision, provider, atol):
    reference_path = os.environ.get("FLORENCE2_BASE_REFERENCE")
    if not reference_path:
        pytest.skip("Set FLORENCE2_BASE_REFERENCE to the pinned Microsoft Base checkpoint snapshot")
    builder_python = os.environ.get("FLORENCE2_BUILDER_PYTHON")
    if not builder_python:
        pytest.fail("Set FLORENCE2_BUILDER_PYTHON to a Python interpreter with Model Builder dependencies")
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    reference_path = Path(reference_path).resolve(strict=True)
    builder = Path(__file__).resolve().parents[2] / "src/python/py/models/builder.py"
    model_path = tmp_path / "export"
    run_subprocess(
        [
            builder_python,
            os.fspath(builder),
            "-m",
            os.fspath(reference_path),
            "-o",
            os.fspath(model_path),
            "-p",
            precision,
            "-e",
            provider,
            "-c",
            os.fspath(tmp_path / "cache"),
        ],
        env={"HF_HUB_OFFLINE": "1"},
    )
    model = og.Model(_florence_model_config(model_path, provider))
    processor = model.create_multimodal_processor()
    image = Path(__file__).resolve().parents[1] / "images" / "cars.jpg"
    inputs = processor("<CAPTION>", images=og.Images.open(os.fspath(image)))
    params = og.GeneratorParams(model)
    params.set_search_options(max_length=8)
    generator = og.Generator(model, params)
    generator.set_inputs(inputs)
    reference = transformers.AutoModelForCausalLM.from_pretrained(
        reference_path, trust_remote_code=True, local_files_only=True, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    lm = reference.language_model
    with torch.inference_mode():
        # Use the same normalized pixels to isolate the exported encoder and decoder.
        pixels = torch.from_numpy(inputs["pixel_values"].as_numpy()).float()
        source_ids = torch.from_numpy(inputs["encoder_input_ids"].as_numpy()).long()
        embeddings = torch.cat((reference._encode_image(pixels), reference.get_input_embeddings()(source_ids)), dim=1)
        encoder = lm.model.encoder(inputs_embeds=embeddings)
        prefix = [2, 0]
        assert generator.get_sequence(0).tolist() == prefix
        for step in range(2):
            logits = lm(encoder_outputs=encoder, decoder_input_ids=torch.tensor([prefix]), use_cache=False).logits
            expected = logits[0, -1].numpy()
            actual = generator.get_logits().reshape(-1)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)
            if step == 0:
                generator.generate_next_token()
                token = int(generator.get_next_tokens()[0])
                assert token == int(expected.argmax())
                prefix.append(token)


@pytest.mark.parametrize(
    ("provider", "expected_ep"),
    [
        ("cuda", "CUDAExecutionProvider"),
        ("webgpu", "WebGpuExecutionProvider"),
        ("WebGpuExecutionProvider", "WebGpuExecutionProvider"),
    ],
)
def test_florence2_example_registers_configured_plugin(monkeypatch, tmp_path, provider, expected_ep):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples" / "python"))
    example = importlib.import_module("florence2")
    (tmp_path / "genai_config.json").write_text(
        json.dumps({"model": {"decoder": {"session_options": {"provider_options": [{provider: {}}]}}}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["florence2.py", "-m", str(tmp_path), "-i", "unused.jpg", "--ep-path", "plugin"])
    registrations = []
    monkeypatch.setattr(og, "register_execution_provider_library", lambda *args: registrations.append(args))

    def stop_after_registration(_):
        assert registrations == [(expected_ep, "plugin")]
        raise StopIteration

    monkeypatch.setattr(og, "Model", stop_after_registration)
    with pytest.raises(StopIteration):
        example.main()


def test_florence2_example_preserves_literal_ocr_angle_brackets(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples" / "python"))
    parse_regions = importlib.import_module("florence2").parse_regions
    quad = "<loc_1><loc_2><loc_3><loc_2><loc_3><loc_4><loc_1><loc_4>"
    result = parse_regions(f"<s><ocr>Temp > 38 C{quad}<sep>Check <limit>{quad}</ocr></s>", 100, 200, 8)
    assert [region["label"] for region in result] == ["Temp > 38 C", "Check <limit>"]
    assert result[0]["quad"] == pytest.approx([0.15, 0.5, 0.35, 0.5, 0.35, 0.9, 0.15, 0.9])


def test_florence2_example_preserves_literal_box_labels(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples" / "python"))
    parse_regions = importlib.import_module("florence2").parse_regions
    box = "<loc_1><loc_2><loc_3><loc_4>"
    result = parse_regions(f"<s>Temp > 38 C{box} <sep> {box}Check <limit>{box}</s>", 100, 200, 4)
    assert [region["label"] for region in result] == ["Temp > 38 C", "Temp > 38 C", "Check <limit>"]


def test_florence2_example_strips_box_control_tags(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples" / "python"))
    parse_regions = importlib.import_module("florence2").parse_regions
    box = "<loc_1><loc_2><loc_3><loc_4>"
    result = parse_regions(f"<od>car{box}</od><grounding>green <car>{box}</grounding>", 100, 200, 4)
    assert [region["label"] for region in result] == ["car", "green <car>"]


def _png(pixels):
    """Encodes an (height, width, 3 or 4) uint8 array as a PNG, keeping alpha straight."""
    height, width, channels = pixels.shape

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 2 if channels == 3 else 6, 0, 0, 0)
    rows = b"".join(b"\x00" + pixels[y].tobytes() for y in range(height))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


def _phi3v_outputs(processor, images, count=1):
    image_tags = "".join(f"<|image_{i + 1}|>\n" for i in range(count))
    outputs = processor(f"<|user|>\n{image_tags}Describe.\n<|end|>\n<|assistant|>\n", images=images)
    names = outputs.keys()
    return {name: (outputs[name].as_numpy().shape, outputs[name].as_numpy().tobytes()) for name in names}


@pytest.fixture(scope="module")
def phi3v_processor(request):
    model_path = Path(request.config.getoption("--test_models")).parent / "models" / "phi3-v"
    return og.Model(os.fspath(model_path)).create_multimodal_processor()


@pytest.mark.parametrize("size", [(1, 1), (17, 33), (33, 17), (481, 641)])
@pytest.mark.parametrize(
    "pixel_format, alpha", [("RGB8", None), ("RGBA8", "straight"), ("BGRA8", "straight"), ("BGRA8", "opaque")]
)
def test_images_from_pixels_match_png(phi3v_processor, size, pixel_format, alpha):
    rng = np.random.default_rng(sum(size))
    rgba = rng.integers(0, 256, (*size, 4), dtype=np.uint8)
    rgba[0, 0, 3] = 0  # alpha is dropped, so RGB under transparent pixels survives too
    if alpha == "opaque":
        rgba[..., 3] = 255
    # The reference is an opaque PNG of the colour channels, which every PNG decoder reads the same way.
    expected = _phi3v_outputs(phi3v_processor, og.Images.open_bytes(_png(np.ascontiguousarray(rgba[..., :3]))))

    source = {"RGB8": rgba[..., :3], "RGBA8": rgba, "BGRA8": rgba[..., [2, 1, 0, 3]]}[pixel_format]
    padded = np.zeros((size[0], size[1] + 5, source.shape[2]), dtype=np.uint8)
    padded[:, : size[1]] = source
    images = og.Images.from_pixels(padded[:, : size[1]], format=pixel_format)
    padded.fill(0)  # the images own a copy

    assert _phi3v_outputs(phi3v_processor, images) == expected
    assert _phi3v_outputs(phi3v_processor, images) == expected


@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="Linux always decodes PNGs with libpng, which drops alpha like the pixel loader. WIC and ImageIO "
    "(the default on Windows and macOS) may not: ImageIO draws into a premultiplied buffer, so RGB under "
    "transparent pixels becomes black.",
)
@pytest.mark.parametrize("pixel_format", ["RGBA8", "BGRA8"])
def test_images_from_pixels_match_transparent_png_with_libpng(phi3v_processor, pixel_format):
    rgba = np.random.default_rng(1).integers(0, 256, (33, 17, 4), dtype=np.uint8)
    rgba[0, :, 3] = 0
    expected = _phi3v_outputs(phi3v_processor, og.Images.open_bytes(_png(rgba)))
    source = rgba if pixel_format == "RGBA8" else rgba[..., [2, 1, 0, 3]]
    assert _phi3v_outputs(phi3v_processor, og.Images.from_pixels(source, format=pixel_format)) == expected


def test_images_from_pixels_accepts_views_and_batches(phi3v_processor):
    rgb = np.random.default_rng(0).integers(0, 256, (19, 23, 3), dtype=np.uint8)
    views = [
        rgb[3][None],  # one row, stride 0 on the height axis
        rgb[:, 5][:, None],  # one column, stride 0 on the width axis
        rgb[::-1],  # negative row stride
        rgb.transpose(1, 0, 2),  # not row major, copied first
        rgb.astype(np.dtype(np.uint8, metadata={"source": "test"})),
    ]
    for view in views:
        expected = _phi3v_outputs(phi3v_processor, og.Images.open_bytes(_png(np.ascontiguousarray(view))))
        assert _phi3v_outputs(phi3v_processor, og.Images.from_pixels(view)) == expected

    red = np.full((13, 17, 3), [255, 0, 0], dtype=np.uint8)
    blue = np.full((19, 11, 3), [0, 0, 255], dtype=np.uint8)
    expected = _phi3v_outputs(phi3v_processor, og.Images.open_bytes(_png(red), _png(blue)), 2)
    assert _phi3v_outputs(phi3v_processor, og.Images.from_pixels(red, blue), 2) == expected


def test_images_from_pixels_without_codecs(phi3v_processor):
    # Exercises pixel-to-processor preprocessing without calling open_bytes or decoding PNGs.
    rgba = np.random.default_rng(7).integers(0, 256, (17, 33, 4), dtype=np.uint8)
    rgba[0, 0, 3] = 0  # alpha is dropped, so RGB under transparent pixels survives too
    rgb = np.ascontiguousarray(rgba[..., :3])

    rgb_images = og.Images.from_pixels(rgb, format="RGB8")
    raw_outputs = phi3v_processor(
        "<|user|>\n<|image_1|>\nDescribe.\n<|end|>\n<|assistant|>\n",
        images=rgb_images,
    )
    output_names = set(raw_outputs.keys())
    assert "pixel_values" in output_names
    pixel_values = raw_outputs["pixel_values"].as_numpy()
    assert pixel_values.size > 0
    assert pixel_values.shape[0] == 1
    assert np.isfinite(pixel_values).all()
    image_sizes = raw_outputs["image_sizes"].as_numpy()
    assert image_sizes.shape == (1, 2)
    assert np.all(image_sizes > 0)

    expected = _phi3v_outputs(phi3v_processor, rgb_images)

    for pixel_format, source in [("RGBA8", rgba), ("BGRA8", rgba[..., [2, 1, 0, 3]])]:
        padded = np.zeros((rgba.shape[0], rgba.shape[1] + 5, 4), dtype=np.uint8)
        padded[:, : rgba.shape[1]] = source
        images = og.Images.from_pixels(padded[:, : rgba.shape[1]], format=pixel_format)
        padded.fill(0)  # the images own a copy
        assert _phi3v_outputs(phi3v_processor, images) == expected

    for view in [rgb[::-1], rgb.transpose(1, 0, 2)]:
        contiguous = np.ascontiguousarray(view)
        assert _phi3v_outputs(phi3v_processor, og.Images.from_pixels(view, format="RGB8")) == _phi3v_outputs(
            phi3v_processor, og.Images.from_pixels(contiguous, format="RGB8")
        )

    rgba2 = np.random.default_rng(8).integers(0, 256, (19, 11, 4), dtype=np.uint8)
    rgba2[0, :, 3] = 0
    rgb2 = np.ascontiguousarray(rgba2[..., :3])
    batch_rgb = og.Images.from_pixels(rgb, rgb2, format="RGB8")
    batch_outputs = phi3v_processor(
        "<|user|>\n<|image_1|>\n<|image_2|>\nDescribe.\n<|end|>\n<|assistant|>\n",
        images=batch_rgb,
    )
    batch_pixels = batch_outputs["pixel_values"].as_numpy()
    assert batch_pixels.size > 0
    assert batch_pixels.shape[0] == 2
    assert np.isfinite(batch_pixels).all()
    assert batch_outputs["image_sizes"].as_numpy().shape == (2, 2)

    batch_expected = _phi3v_outputs(phi3v_processor, batch_rgb, 2)
    assert _phi3v_outputs(phi3v_processor, og.Images.from_pixels(rgba, rgba2, format="RGBA8"), 2) == batch_expected
    assert (
        _phi3v_outputs(
            phi3v_processor,
            og.Images.from_pixels(rgba[..., [2, 1, 0, 3]], rgba2[..., [2, 1, 0, 3]], format="BGRA8"),
            2,
        )
        == batch_expected
    )


def test_images_from_pixels_checks_limits_before_copying_views():
    # Broadcast views store one pixel but describe whole images; none may be copied before the limits are checked.
    pixel = np.zeros(3, dtype=np.uint8)
    cases = [
        [np.broadcast_to(pixel, (16385, 100, 3))],  # a side over 16384
        [np.broadcast_to(pixel, (10000, 10000, 3))] * 2,  # over 512 MiB of RGB together
        [np.broadcast_to(pixel, (1000, 1000, 3)), np.zeros((0, 1, 3), dtype=np.uint8)],  # a later image is invalid
    ]
    for arrays in cases:
        tracemalloc.start()
        try:
            with pytest.raises((ValueError, RuntimeError)):
                og.Images.from_pixels(*arrays)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak < 1_000_000, [array.shape for array in arrays]


@pytest.mark.parametrize(
    "arrays, kwargs",
    [
        ([], {}),
        ([b"pixels"], {}),
        ([np.zeros((2, 2, 3), dtype=np.float32)], {}),
        ([np.zeros((2, 2, 3), dtype=np.int8)], {}),
        ([np.zeros((2, 2), dtype=np.uint8)], {}),
        ([np.zeros((0, 2, 3), dtype=np.uint8)], {}),
        ([np.zeros((2, 2, 4), dtype=np.uint8)], {}),
        ([np.zeros((2, 2, 3), dtype=np.uint8)], {"format": "BGRA8"}),
        ([np.zeros((1, 1, 3), dtype=np.uint8)], {"format": "BGR8"}),
        ([np.zeros((16385, 1, 3), dtype=np.uint8)], {}),
    ],
)
def test_images_from_pixels_rejects_invalid_input(arrays, kwargs):
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        og.Images.from_pixels(*arrays, **kwargs)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("multiple_adapters", [True, False])
def test_adapters(test_data_path, device, multiple_adapters, phi2_for):
    def _prepare_adapter_model(test_data_path):
        phi2_model_path = phi2_for(device)
        relative_model_path = "multiple_adapters" if multiple_adapters else "adapters"
        adapter_model_path = os.fspath(Path(test_data_path) / "models" / relative_model_path)
        if os.path.exists(adapter_model_path):
            shutil.rmtree(adapter_model_path)

        shutil.copytree(phi2_model_path, adapter_model_path)

        # Create the model with adapters
        model = onnx.load(Path(adapter_model_path) / "model.onnx")

        for node in model.graph.node:
            if node.output[0] == "logits":
                node.output[0] = "logits_0"
                break

        vocab_size = 51200
        adapter_a = onnx.helper.make_tensor_value_info(
            "adapter_a",
            onnx.TensorProto.FLOAT if device == "cpu" else onnx.TensorProto.FLOAT16,
            [vocab_size],
        )
        adapter_b = onnx.helper.make_tensor_value_info(
            "adapter_b",
            onnx.TensorProto.FLOAT if device == "cpu" else onnx.TensorProto.FLOAT16,
            [vocab_size],
        )

        model.graph.input.extend([adapter_a, adapter_b])

        for adapter_name in ["adapter_a", "adapter_b"]:
            adapter_weight = np.zeros([vocab_size], dtype=(np.float32 if device == "cpu" else np.float16))
            adapter_weight_tensor = onnx.helper.make_tensor(
                adapter_name,
                onnx.TensorProto.FLOAT if device == "cpu" else onnx.TensorProto.FLOAT16,
                [vocab_size],
                adapter_weight.flatten(),
            )
            model.graph.initializer.append(adapter_weight_tensor)

        add_node = onnx.helper.make_node("Add", ["adapter_a", "adapter_b"], ["adapter_output"], name="adapter_add")
        add_to_logits_node = onnx.helper.make_node(
            "Add", ["adapter_output", "logits_0"], ["logits"], name="add_to_logits"
        )
        model.graph.node.extend([add_node, add_to_logits_node])

        onnx.save(
            model,
            Path(adapter_model_path) / "model.onnx",
            save_as_external_data=True,
            location="model.data",
        )

        # Create adapters for the model
        a, b = None, None
        if device == "cpu":
            a = np.random.rand(vocab_size).astype(np.float32)
            b = np.random.rand(vocab_size).astype(np.float32)
        else:
            a = np.random.rand(vocab_size).astype(np.float16)
            b = np.random.rand(vocab_size).astype(np.float16)

        onnx_dtype = 1 if device == "cpu" else 10
        adapters = {
            "adapter_a": onnxruntime.OrtValue.ortvalue_from_numpy_with_onnx_type(a, onnx_dtype),
            "adapter_b": onnxruntime.OrtValue.ortvalue_from_numpy_with_onnx_type(b, onnx_dtype),
        }
        if multiple_adapters:
            adapters = [{key: value} for key, value in adapters.items()]

        def _export_adapter(adapter, adapter_file_name):
            adapter_format = onnxruntime.AdapterFormat()
            adapter_format.set_adapter_version(1)
            adapter_format.set_model_version(1)
            adapter_format.set_parameters(adapter)
            adapter_format.export_adapter(adapter_file_name)

        adapter_paths = []
        if multiple_adapters:
            for i, adapter in enumerate(adapters):
                adapter_file_name = str(Path(adapter_model_path) / f"adapter_{i}.onnx_adapter")
                _export_adapter(adapter, adapter_file_name)
                adapter_paths.append(adapter_file_name)
        else:
            adapter_file_name = str(Path(adapter_model_path) / "adapters.onnx_adapter")
            _export_adapter(adapters, adapter_file_name)
            adapter_paths.append(adapter_file_name)

        return adapter_model_path, adapter_paths

    if device == "dml":
        pytest.skip("EP DML does not support adapters")

    model_path, adapter_paths = _prepare_adapter_model(test_data_path)
    model = og.Model(model_path)
    adapters = og.Adapters(model)
    for i, adapter_path in enumerate(adapter_paths):
        adapters.load(adapter_path, f"adapter_{i}")

    tokenizer = og.Tokenizer(model)
    prompts = [
        "This is a test.",
        "Rats are awesome pets!",
        "The quick brown fox jumps over the lazy dog.",
    ]

    params = og.GeneratorParams(model)
    params.set_search_options(max_length=20, batch_size=len(prompts))

    generator = og.Generator(model, params)
    for i in range(len(adapter_paths)):
        generator.set_active_adapter(adapters, f"adapter_{i}")

    generator.append_tokens(tokenizer.encode_batch(prompts))
    while not generator.is_done():
        generator.generate_next_token()


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize(
    "extra_inputs",
    [("num_logits_to_keep", True), ("onnx::Neg_67", True), ("abcde", False)],
)
def test_preset_extra_inputs(test_data_path, device, phi2_for, extra_inputs):
    def _prepare_model(test_data_path):
        phi2_model_path = phi2_for(device)
        relative_model_path = "preset_extra_inputs"
        extra_inputs_model_path = os.fspath(Path(test_data_path) / "models" / relative_model_path)

        shutil.copytree(phi2_model_path, extra_inputs_model_path, dirs_exist_ok=True)

        # Create the model with the extra inputs
        model = onnx.load(Path(extra_inputs_model_path) / "model.onnx")

        for node in model.graph.node:
            if node.output[0] == "logits":
                node.output[0] = "logits_0"
                break

        extra_input_name, valid = extra_inputs
        extra_input = onnx.helper.make_tensor_value_info(
            extra_input_name,
            onnx.TensorProto.INT64,
            [],
        )

        model.graph.input.append(extra_input)

        cast_node = onnx.helper.make_node(
            "Cast",
            [extra_input_name],
            [f"{extra_input_name}_cast"],
            to=onnx.TensorProto.FLOAT if device == "cpu" else onnx.TensorProto.FLOAT16,
        )
        add_node = onnx.helper.make_node(
            "Add",
            [f"{extra_input_name}_cast", "logits_0"],
            ["logits"],
            name="add_to_logits",
        )
        model.graph.node.extend([cast_node, add_node])

        onnx.save(
            model,
            Path(extra_inputs_model_path) / "model.onnx",
            save_as_external_data=True,
            location="model.data",
        )

        return extra_inputs_model_path, valid

    if device == "dml":
        pytest.skip("EP DML does not support preset extra inputs")
    if device == "cuda" and not extra_inputs[1]:
        pytest.skip("Missing-input error handling is covered by non-CUDA EPs")

    model_path, valid_model = _prepare_model(test_data_path)
    model = og.Model(model_path)
    tokenizer = og.Tokenizer(model)
    prompts = [
        "This is a test.",
        "Rats are awesome pets!",
        "The quick brown fox jumps over the lazy dog.",
    ]

    params = og.GeneratorParams(model)
    params.set_search_options(max_length=20, batch_size=len(prompts))

    generator = og.Generator(model, params)
    if not valid_model:
        with pytest.raises(RuntimeError) as exc_info:
            generator.append_tokens(tokenizer.encode_batch(prompts))

        assert f"Missing Input: {extra_inputs[0]}" in str(exc_info.value)
    else:
        generator.append_tokens(tokenizer.encode_batch(prompts))

        while not generator.is_done():
            generator.generate_next_token()


@pytest.mark.parametrize("relative_model_path", [Path("whisper")])
@pytest.mark.parametrize("relative_audio_path", [Path("audios") / "1272-141231-0002.mp3"])
def test_whisper_preprocessing(test_data_path, relative_model_path, relative_audio_path):
    model_path = os.fspath(Path(test_data_path) / "models" / relative_model_path)
    model = og.Model(model_path)

    processor = model.create_multimodal_processor()

    audio_paths = [os.fspath(Path(test_data_path) / relative_audio_path)]
    audios = og.Audios.open(*audio_paths)

    batch_size = len(audio_paths)
    decoder_prompt_tokens = ["<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"]
    prompts = ["".join(decoder_prompt_tokens)] * batch_size
    _ = processor(prompts, audios=audios)


@pytest.mark.parametrize("relative_model_path", [Path("whisper")])
@pytest.mark.parametrize("relative_audio_path", [Path("audios") / "1272-141231-0002.mp3"])
def test_whisper_preprocessing_single_prompt(test_data_path, relative_model_path, relative_audio_path):
    model_path = os.fspath(Path(test_data_path) / "models" / relative_model_path)
    model = og.Model(model_path)

    processor = model.create_multimodal_processor()

    audio_path = os.fspath(Path(test_data_path) / relative_audio_path)
    audios = og.Audios.open(audio_path)

    decoder_prompt_tokens = ["<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"]
    prompt = "".join(decoder_prompt_tokens)
    _ = processor(prompt, audios=audios)


@pytest.mark.parametrize("relative_model_path", [Path("whisper")])
@pytest.mark.parametrize(
    "relative_audio_paths",
    [[Path("audios") / "1272-141231-0002.mp3"], [Path("audios") / "jfk.flac"]],
)
def test_whisper_preprocessing_multiple_audios(test_data_path, relative_model_path, relative_audio_paths):
    model_path = os.fspath(Path(test_data_path) / "models" / relative_model_path)
    model = og.Model(model_path)

    processor = model.create_multimodal_processor()

    audio_paths = [
        os.fspath(Path(test_data_path) / relative_audio_path) for relative_audio_path in relative_audio_paths
    ]
    audios = og.Audios.open(*audio_paths)

    batch_size = len(audio_paths)
    decoder_prompt_tokens = ["<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"]
    prompts = ["".join(decoder_prompt_tokens)] * batch_size
    _ = processor(prompts, audios=audios)


@pytest.mark.parametrize("opener", ["images", "audios"])
def test_open_keeps_short_paths_alive(test_data_path, tmp_path, opener):
    # The paths are copied into a vector first and only then turned into char pointers: a short
    # string keeps its characters inside the string object, so taking the pointer as the vector
    # grows leaves the earlier entries pointing at moved-from memory.
    source = Path(test_data_path) / ("images/cars.jpg" if opener == "images" else "audios/jfk.flac")
    suffix = source.suffix
    short_dir = tmp_path / "s"
    short_dir.mkdir()
    paths = []
    for index in range(4):
        path = short_dir / f"{index}{suffix}"
        shutil.copy(source, path)
        paths.append(os.fspath(path))

    opened = (og.Images if opener == "images" else og.Audios).open(*paths)

    assert opened is not None


def test_streaming_asr_create(asr_speech_model_path):
    """Test that Generator + StreamingProcessor can be created from a streaming ASR model."""
    model = og.Model(asr_speech_model_path)
    processor = og.StreamingProcessor(model)
    assert processor is not None
    params = og.GeneratorParams(model)
    generator = og.Generator(model, params)
    assert generator is not None


def _load_streaming_config(model_path):
    """Read sample_rate and chunk_samples from genai_config.json."""
    config_path = os.path.join(model_path, "genai_config.json")
    with open(config_path) as f:
        config = json.load(f)
    return config["model"]["sample_rate"], config["model"]["chunk_samples"]


def _decode_inputs(generator, inputs, tokenizer_stream=None):
    """Common helper: set inputs on the generator and decode all tokens.

    Returns the decoded text if tokenizer_stream is provided, otherwise empty string.
    """
    if inputs is None:
        return ""
    generator.set_inputs(inputs)
    text = ""
    while not generator.is_done():
        generator.generate_next_token()
        tokens = generator.get_next_tokens()
        if tokenizer_stream is not None:
            for token in tokens:
                token_text = tokenizer_stream.decode(token)
                if token_text:
                    text += token_text
    return text


def test_streaming_asr_transcribe_silence(asr_speech_model_path):
    """Test transcribing a chunk of silence (all zeros) does not crash."""
    sample_rate, chunk_samples = _load_streaming_config(asr_speech_model_path)
    model = og.Model(asr_speech_model_path)
    processor = og.StreamingProcessor(model)
    tokenizer = og.Tokenizer(model)
    tokenizer_stream = tokenizer.create_stream()
    params = og.GeneratorParams(model)
    generator = og.Generator(model, params)

    silence = np.zeros(chunk_samples, dtype=np.float32)
    mel = processor.process(silence)
    text = _decode_inputs(generator, mel, tokenizer_stream)
    assert isinstance(text, str)


def test_streaming_asr_flush(asr_speech_model_path):
    """Test that flush processes remaining buffered audio."""
    sample_rate, chunk_samples = _load_streaming_config(asr_speech_model_path)
    model = og.Model(asr_speech_model_path)
    processor = og.StreamingProcessor(model)
    params = og.GeneratorParams(model)
    generator = og.Generator(model, params)

    silence = np.zeros(chunk_samples, dtype=np.float32)
    processor.process(silence)

    mel = processor.flush()
    _decode_inputs(generator, mel)


def test_streaming_asr_sine_wave(asr_speech_model_path):
    """Test transcribing a synthetic sine wave (non-trivial mel features)."""
    sample_rate, chunk_samples = _load_streaming_config(asr_speech_model_path)
    model = og.Model(asr_speech_model_path)
    processor = og.StreamingProcessor(model)
    tokenizer = og.Tokenizer(model)
    tokenizer_stream = tokenizer.create_stream()
    params = og.GeneratorParams(model)
    generator = og.Generator(model, params)

    frequency = 440.0  # A4 note

    # Generate 440Hz sine wave
    t = np.arange(chunk_samples, dtype=np.float32) / sample_rate
    audio = (0.5 * np.sin(2.0 * np.pi * frequency * t)).astype(np.float32)

    transcript = ""
    for _ in range(4):
        mel = processor.process(audio)
        transcript += _decode_inputs(generator, mel, tokenizer_stream)

    mel = processor.flush()
    transcript += _decode_inputs(generator, mel, tokenizer_stream)

    assert isinstance(transcript, str)


# Expected model "type" reported by each ASR streaming model's genai_config.json.
_ASR_MODEL_TYPES = {
    "nemotron-speech-streaming": "nemotron_speech",
    "moonshine-streaming-small": "streaming_enc_dec_asr",
    "moonshine-streaming-tiny": "streaming_enc_dec_asr",
}


def test_streaming_asr_config_model_type(asr_speech_model_path):
    """Test that a streaming ASR model reports the correct type."""
    model = og.Model(asr_speech_model_path)
    expected_type = _ASR_MODEL_TYPES[os.path.basename(asr_speech_model_path)]
    assert model.type == expected_type


def _word_error_rate(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate (WER) using edit distance on word sequences."""

    def normalize(text):
        text = re.sub(r"[^\w\s]", "", text.lower())
        return text.split()

    r = normalize(reference)
    h = normalize(hypothesis)
    d = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        d[i][0] = i
    for j in range(len(h) + 1):
        d[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            if r[i - 1] == h[j - 1]:
                d[i][j] = d[i - 1][j - 1]
            else:
                d[i][j] = 1 + min(d[i - 1][j], d[i][j - 1], d[i - 1][j - 1])
    return d[len(r)][len(h)] / max(len(r), 1)


# Per-model word-error-rate thresholds for the transcription-quality test.
_ASR_WER_THRESHOLDS = {
    "nemotron-speech-streaming": 0.15,
    "moonshine-streaming-small": 0.2,
    "moonshine-streaming-tiny": 0.25,
}


def test_streaming_asr_transcription_quality(asr_speech_model_path, test_data_path):
    """Test that transcription of a known audio file has acceptable WER."""
    try:
        sf = importlib.import_module("soundfile")
    except ImportError:
        pytest.skip("soundfile not installed")
        return

    audio_path = os.path.join(test_data_path, "audios", "1272-141231-0002.mp3")
    if not os.path.exists(audio_path):
        pytest.skip(f"Test audio not found: {audio_path}")

    # Load audio as float32 mono, resample to model's sample rate
    audio, sr = sf.read(audio_path, dtype="float32")
    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)
    sample_rate, chunk_samples = _load_streaming_config(asr_speech_model_path)
    if sr != sample_rate:
        try:
            scipy_signal = importlib.import_module("scipy.signal")

            num_samples = int(len(audio) * sample_rate / sr)
            audio = scipy_signal.resample(audio, num_samples).astype(np.float32)
        except ImportError:
            pytest.skip(f"Audio is {sr}Hz and scipy not available for resampling")

    # Transcribe using Generator + StreamingProcessor
    model = og.Model(asr_speech_model_path)
    processor = og.StreamingProcessor(model)
    tokenizer = og.Tokenizer(model)
    tokenizer_stream = tokenizer.create_stream()
    params = og.GeneratorParams(model)
    generator = og.Generator(model, params)

    transcript = ""
    for start in range(0, len(audio), chunk_samples):
        chunk = audio[start : start + chunk_samples].astype(np.float32)
        mel = processor.process(chunk)
        transcript += _decode_inputs(generator, mel, tokenizer_stream)

    mel = processor.flush()
    transcript += _decode_inputs(generator, mel, tokenizer_stream)

    reference = (
        "the cut on his chest still dripping blood the ache of his overstrained eyes "
        "even the soaring arena around him with the thousands of spectators were "
        "trivialities not worth thinking about"
    )

    wer = _word_error_rate(reference, transcript)
    threshold = _ASR_WER_THRESHOLDS[os.path.basename(asr_speech_model_path)]
    assert wer < threshold, (
        f"WER too high: {wer:.1%} (threshold {threshold:.1%})\n"
        f"  Reference:  {reference}\n"
        f"  Hypothesis: {transcript.lower()}"
    )


# ---------------------------------------------------------------------------
# Graph capture tests
# ---------------------------------------------------------------------------
# Note: Graph capture tests use separate fixtures (qwen_graph_for) that resolve
# to models stored under "-graph" aliases. This keeps them isolated from regular
# unit tests (test_hidden_states, test_tokenizer_encode_decode, etc.), which use
# different fixtures (phi4_for, qwen_for) and thus won't accidentally run on
# graph-capture-enabled models.
#
# Graph capture requires expensive recompilation and model generation, so we only
# build and test it on supported EPs (CUDA, DML, WebGPU). CPU does not support it.


@pytest.mark.graph_capture
@pytest.mark.parametrize("device", devices)
def test_qwen_graph_capture_output_consistency(qwen_graph_for, device):
    """Verify that Qwen generates deterministically with graph capture across multiple runs."""
    if device not in {"cuda", "webgpu"}:
        # TODO: fix this for DML
        pytest.skip(f"Graph capture is not supported for Qwen-2.5 on {device}.")

    model = og.Model(qwen_graph_for(device))

    tokenizer = og.Tokenizer(model)
    prompt = "The quick brown fox"
    input_ids = tokenizer.encode(prompt)
    input_array = np.array([input_ids], dtype=np.int32)

    def _run():
        params = og.GeneratorParams(model)
        params.set_search_options(do_sample=False, max_length=20)
        generator = og.Generator(model, params)
        generator.append_tokens(input_array)
        while not generator.is_done():
            generator.generate_next_token()
        return list(generator.get_sequence(0))

    run1 = _run()
    run2 = _run()
    assert run1 == run2, "Qwen graph capture model produced different outputs across two identical greedy runs"


@pytest.mark.graph_capture
@pytest.mark.parametrize("device", devices)
def test_phi4_graph_capture_output_consistency(phi4_graph_for, device):
    """Verify that Phi-4-mini generates deterministically with graph capture across multiple runs.

    Graph capture CI is currently unstable on DML, so this test is restricted to WebGPU.
    CUDA is excluded because If nodes break CUDA graph capture for Phi-4-mini.
    """
    if device not in {"webgpu"}:
        # TODO: re-enable DML once graph-capture CI becomes stable on DML.
        pytest.skip(f"Graph capture is not supported for Phi-4 mini on {device}.")
    model = og.Model(phi4_graph_for(device))

    tokenizer = og.Tokenizer(model)
    prompt = "The quick brown fox"
    input_ids = tokenizer.encode(prompt)
    input_array = np.array([input_ids], dtype=np.int32)

    def _run():
        params = og.GeneratorParams(model)
        params.set_search_options(do_sample=False, max_length=20)
        generator = og.Generator(model, params)
        generator.append_tokens(input_array)
        while not generator.is_done():
            generator.generate_next_token()
        return list(generator.get_sequence(0))

    run1 = _run()
    run2 = _run()
    assert run1 == run2, "Phi-4-mini graph capture model produced different outputs across two identical greedy runs"
