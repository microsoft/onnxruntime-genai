# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.

"""Compare a prefill/decode handoff with uninterrupted generation.

The test decoder feeds both attention and recurrent state into the logits. A missing
KV row or stale state can change the output even when the first token matches.
Run `pytest test_kv_mirror.py` on CPU or set OGA_TEST_KV_MIRROR_PROVIDER=AMDGPU.
"""

import json
import os

import numpy as np
import onnxruntime_genai as og
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

PROVIDER = os.environ.get("OGA_TEST_KV_MIRROR_PROVIDER", "")
VOCAB = 32
HIDDEN = 16
HEADS = 2
KV_HEADS = 1
HEAD_SIZE = HIDDEN // HEADS
CAPACITY = 64
CHUNK = 4


def _build_model(path, present_length="max_seq"):
    rng = np.random.default_rng(0)

    def weight(name, *shape):
        return numpy_helper.from_array(rng.standard_normal(shape).astype(np.float32) * 0.5, name)

    def const(name, values, dtype=np.int64):
        return numpy_helper.from_array(np.array(values, dtype=dtype), name)

    inits = [
        weight("embed", VOCAB, HIDDEN),
        weight("wq", HIDDEN, HEADS * HEAD_SIZE),
        weight("wk", HIDDEN, KV_HEADS * HEAD_SIZE),
        weight("wv", HIDDEN, KV_HEADS * HEAD_SIZE),
        weight("wo", HIDDEN, VOCAB),
        const("axis1", [1]),
        const("one", [1]),
        const("idx1", 1),
        const("rec_shape", [-1, 2, 4, 2]),
        const("conv_shape", [-1, HIDDEN, 1]),
        const("row_shape", [-1, 1, HIDDEN]),
        const("half", 0.5, np.float32),
    ]
    nodes = [
        helper.make_node("Gather", ["embed", "input_ids"], ["emb"]),
        helper.make_node("MatMul", ["emb", "wq"], ["q"]),
        helper.make_node("MatMul", ["emb", "wk"], ["k"]),
        helper.make_node("MatMul", ["emb", "wv"], ["v"]),
        helper.make_node("ReduceSum", ["attention_mask", "axis1"], ["mask_sum"], keepdims=0),
        helper.make_node("Sub", ["mask_sum", "one"], ["seqlens_k64"]),
        helper.make_node("Cast", ["seqlens_k64"], ["seqlens_k"], to=TensorProto.INT32),
        helper.make_node("Shape", ["attention_mask"], ["mask_shape"]),
        helper.make_node("Gather", ["mask_shape", "idx1"], ["total64"]),
        helper.make_node("Cast", ["total64"], ["total_len"], to=TensorProto.INT32),
        helper.make_node(
            "GroupQueryAttention",
            ["q", "k", "v", "past_key_values.0.key", "past_key_values.0.value", "seqlens_k", "total_len"],
            ["attn", "present.0.key", "present.0.value"],
            domain="com.microsoft",
            num_heads=HEADS,
            kv_num_heads=KV_HEADS,
        ),
        # Layer 1 state: decays by half per run and accumulates this run's tokens.
        helper.make_node("ReduceSum", ["emb", "axis1"], ["emb_sum"], keepdims=0),
        helper.make_node("Reshape", ["emb_sum", "rec_shape"], ["rec_in"]),
        helper.make_node("Mul", ["past_key_values.1.recurrent_state", "half"], ["rec_decay"]),
        helper.make_node("Add", ["rec_decay", "rec_in"], ["present.1.recurrent_state"]),
        helper.make_node("ReduceMax", ["emb", "axis1"], ["emb_max"], keepdims=0),
        helper.make_node("Reshape", ["emb_max", "conv_shape"], ["conv_in"]),
        helper.make_node("Mul", ["past_key_values.1.conv_state", "half"], ["conv_decay"]),
        helper.make_node("Add", ["conv_decay", "conv_in"], ["present.1.conv_state"]),
        helper.make_node("Reshape", ["present.1.recurrent_state", "row_shape"], ["rec_row"]),
        helper.make_node("Reshape", ["present.1.conv_state", "row_shape"], ["conv_row"]),
        helper.make_node("Add", ["attn", "emb"], ["h0"]),
        helper.make_node("Add", ["h0", "rec_row"], ["h1"]),
        helper.make_node("Add", ["h1", "conv_row"], ["h2"]),
        helper.make_node("MatMul", ["h2", "wo"], ["logits"]),
    ]
    kv_shape = ["batch", KV_HEADS, "max_seq", HEAD_SIZE]
    present_shape = ["batch", KV_HEADS, present_length, HEAD_SIZE]
    inputs = [
        helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch", "seq"]),
        helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["batch", "total"]),
        helper.make_tensor_value_info("past_key_values.0.key", TensorProto.FLOAT, kv_shape),
        helper.make_tensor_value_info("past_key_values.0.value", TensorProto.FLOAT, kv_shape),
        helper.make_tensor_value_info("past_key_values.1.conv_state", TensorProto.FLOAT, ["batch", HIDDEN, 1]),
        helper.make_tensor_value_info("past_key_values.1.recurrent_state", TensorProto.FLOAT, ["batch", 2, 4, 2]),
    ]
    outputs = [
        helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", "seq", VOCAB]),
        helper.make_tensor_value_info("present.0.key", TensorProto.FLOAT, present_shape),
        helper.make_tensor_value_info("present.0.value", TensorProto.FLOAT, present_shape),
        helper.make_tensor_value_info("present.1.conv_state", TensorProto.FLOAT, ["batch", HIDDEN, 1]),
        helper.make_tensor_value_info("present.1.recurrent_state", TensorProto.FLOAT, ["batch", 2, 4, 2]),
    ]
    graph = helper.make_graph(nodes, "kv_handoff", inputs, outputs, inits)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid("com.microsoft", 1)], ir_version=8
    )
    onnx.save(model, str(path / "model.onnx"))

    config = {
        "model": {
            "type": "llama",
            "bos_token_id": 1,
            "eos_token_id": 0,
            "pad_token_id": 0,
            "vocab_size": VOCAB,
            "context_length": CAPACITY,
            "decoder": {
                "session_options": {"provider_options": []},
                "filename": "model.onnx",
                "head_size": HEAD_SIZE,
                "hidden_size": HIDDEN,
                "num_attention_heads": HEADS,
                "num_key_value_heads": KV_HEADS,
                "num_hidden_layers": 2,
                "inputs": {
                    "input_ids": "input_ids",
                    "attention_mask": "attention_mask",
                    "past_key_names": "past_key_values.%d.key",
                    "past_value_names": "past_key_values.%d.value",
                    "past_conv_names": "past_key_values.%d.conv_state",
                    "past_recurrent_names": "past_key_values.%d.recurrent_state",
                },
                "outputs": {
                    "logits": "logits",
                    "present_key_names": "present.%d.key",
                    "present_value_names": "present.%d.value",
                    "present_conv_names": "present.%d.conv_state",
                    "present_recurrent_names": "present.%d.recurrent_state",
                },
            },
        },
        "search": {
            "max_length": CAPACITY,
            "min_length": 0,
            "do_sample": False,
            "num_beams": 1,
            "past_present_share_buffer": True,
        },
    }
    (path / "genai_config.json").write_text(json.dumps(config, indent=2))


def _load_model(path):
    if PROVIDER:
        config_path = path / "genai_config.json"
        config = json.loads(config_path.read_text())
        options = {"enable_graph_capture": "0"}
        if PROVIDER == "AMDGPU":
            options.update(profile="hip", kv_mirror="1")
        config["model"]["decoder"]["session_options"]["provider_options"] = [{PROVIDER: options}]
        config_path.write_text(json.dumps(config, indent=2))
    return og.Model(str(path))


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = tmp_path_factory.mktemp("kv_handoff_model")
    _build_model(path)
    return _load_model(path)


@pytest.fixture(scope="module")
def prefill_model(tmp_path_factory):
    # One forward with an empty past and CHUNK new rows. The AMDGPU GQA lowering
    # otherwise derives a dynamic present length from the past (zero here).
    path = tmp_path_factory.mktemp("kv_prefill_model")
    _build_model(path, present_length=CHUNK)
    return _load_model(path)


PROMPT = [3, 7, 12, 5, 9, 21, 4, 17, 30, 2, 11]
DECODE_STEPS = 12


def _generator(model, buffer=None, max_length=CAPACITY):
    params = og.GeneratorParams(model)
    params.set_search_options(max_length=max_length, do_sample=False, chunk_size=CHUNK)
    if buffer is not None:
        params.set_kv_buffer(buffer)
    return og.Generator(model, params)


def _decode(generator, steps):
    tokens, logits = [], []
    for _ in range(steps):
        logits.append(generator.get_logits().copy())
        generator.generate_next_token()
        tokens.append(int(generator.get_next_tokens()[0]))
    return tokens, logits


def _reference(model):
    generator = _generator(model)
    generator.append_tokens(PROMPT)
    return _decode(generator, DECODE_STEPS)


def _assert_same(actual, expected):
    assert actual[0] == expected[0]
    for a, e in zip(actual[1], expected[1], strict=True):
        np.testing.assert_array_equal(a, e)


def _prefill(model, buffer, mirror=True):
    prefill = _generator(model)
    if mirror:
        prefill.set_kv_mirror(buffer)
    prefill.append_tokens(PROMPT)  # three chunks: 4 + 4 + 3
    prefill.export_state_to_kv_buffer(buffer)
    return prefill


def test_mirrored_handoff_matches_reference(model):
    expected = _reference(model)
    buffer = og.KvBuffer(model, CAPACITY)
    assert og.KvBuffer.size(model, CAPACITY) > 0
    _prefill(model, buffer)

    decode = _generator(model, buffer)  # the import's warm-up step must not clobber position 0
    decode.import_state_from_kv_buffer(buffer)
    assert decode.token_count() == len(PROMPT)
    _assert_same(_decode(decode, DECODE_STEPS), expected)


@pytest.mark.skipif(PROVIDER not in ("", "CPU"), reason="NumPy memory is not registered with the GPU")
def test_two_wrappers_share_the_same_export(model):
    # As in a cross-process handoff, the decoder opens the allocation after prefill has exported.
    nbytes = og.KvBuffer.size(model=model, capacity=CAPACITY)
    storage = np.zeros(nbytes, dtype=np.uint8)
    exported = og.KvBuffer.from_memory(model, CAPACITY, storage.ctypes.data, nbytes=nbytes)
    _prefill(model, exported)

    adopted = og.KvBuffer.from_memory(model, CAPACITY, storage.ctypes.data, nbytes=nbytes)
    decode = _generator(model, adopted)
    # Priming must preserve the first row even though the two Python handles are different.
    decode.import_state_from_kv_buffer(buffer=exported)
    _assert_same(_decode(decode, DECODE_STEPS), _reference(model))


def test_adopted_decode_matches_reference(model):
    expected = _reference(model)
    buffer = og.KvBuffer(model, CAPACITY)
    decode = _generator(model, buffer)
    decode.append_tokens([8])  # warm up before the prefill; the mirror then overwrites position 0

    _prefill(model, buffer)
    decode.import_state_from_kv_buffer(buffer)
    _assert_same(_decode(decode, DECODE_STEPS), expected)


def test_import_into_separate_generator_matches_reference(model):
    expected = _reference(model)
    buffer = og.KvBuffer(model, CAPACITY)
    _prefill(model, buffer)

    decode = _generator(model)  # its own KV cache: the import copies the rows out of the buffer
    decode.import_state_from_kv_buffer(buffer)
    assert decode.token_count() == len(PROMPT)
    _assert_same(_decode(decode, DECODE_STEPS), expected)
    np.testing.assert_array_equal(decode.get_sequence(0)[: len(PROMPT)], PROMPT)


def test_export_without_mirror_copies_kv(model):
    expected = _reference(model)
    buffer = og.KvBuffer(model, CAPACITY)
    _prefill(model, buffer, mirror=False)

    decode = _generator(model, buffer)
    decode.import_state_from_kv_buffer(buffer)
    _assert_same(_decode(decode, DECODE_STEPS), expected)


def test_import_replaces_running_request(model):
    expected = _reference(model)
    buffer = og.KvBuffer(model, CAPACITY)
    _prefill(model, buffer, mirror=False)

    decode = _generator(model)
    decode.append_tokens([8] * 20)
    decode.generate_next_token()
    decode.import_state_from_kv_buffer(buffer)
    _assert_same(_decode(decode, DECODE_STEPS), expected)


def test_import_rejects_active_mirror_before_replacing_request(model):
    incoming = og.KvBuffer(model, CAPACITY)
    _prefill(model, incoming)
    original = og.KvBuffer(model, CAPACITY)
    generator = _generator(model)
    generator.set_kv_mirror(original)
    # Equal lengths used to let the old mirror coverage pass the export check.
    prior = [8] * len(PROMPT)
    generator.append_tokens(prior)
    with pytest.raises(RuntimeError, match="active KV mirror"):
        generator.import_state_from_kv_buffer(incoming)
    np.testing.assert_array_equal(generator.get_sequence(0), prior)
    generator.export_state_to_kv_buffer(original)

    generator.set_kv_mirror(None)
    generator.import_state_from_kv_buffer(incoming)
    generator.export_state_to_kv_buffer(original)
    decode = _generator(model)
    decode.import_state_from_kv_buffer(original)
    _assert_same(_decode(decode, DECODE_STEPS), _reference(model))


def test_import_invalidates_previous_snapshot(model):
    buffer = og.KvBuffer(model, CAPACITY)
    _prefill(model, buffer)
    decode = _generator(model)
    decode.append_tokens([8] * CHUNK)
    decode.snapshot_state()
    decode.import_state_from_kv_buffer(buffer)
    with pytest.raises(RuntimeError, match="without a snapshot"):
        decode.rewind_to(CHUNK)
    np.testing.assert_array_equal(decode.get_sequence(0), PROMPT)
    _assert_same(_decode(decode, DECODE_STEPS), _reference(model))


@pytest.mark.parametrize("prior", [[], [3, 6, 7, 8]])
def test_unsupported_cache_import_preserves_request(prefill_model, prior):
    buffer = og.KvBuffer(prefill_model, CHUNK)
    prefill = _generator(prefill_model, max_length=CHUNK)
    prefill.append_tokens(PROMPT[: CHUNK - 1])
    prefill.export_state_to_kv_buffer(buffer)
    params = og.GeneratorParams(prefill_model)
    params.set_search_options(max_length=CAPACITY, do_sample=False, past_present_share_buffer=False)
    decode = og.Generator(prefill_model, params)
    if prior:
        decode.append_tokens(prior)
        logits = decode.get_logits().copy()
    with pytest.raises(RuntimeError, match="not supported by this KV cache"):
        decode.import_state_from_kv_buffer(buffer)
    assert decode.token_count() == len(prior)
    if prior:
        np.testing.assert_array_equal(decode.get_sequence(0), prior)
        np.testing.assert_array_equal(decode.get_logits(), logits)


def test_adopted_buffer_survives_params_reuse(model):
    buffer = og.KvBuffer(model, CAPACITY)
    _prefill(model, buffer)
    params = og.GeneratorParams(model)
    params.set_search_options(max_length=CAPACITY, do_sample=False, chunk_size=CHUNK)
    params.set_kv_buffer(buffer)
    decode = og.Generator(model, params)
    params.set_kv_buffer(og.KvBuffer(model, CAPACITY))
    decode.import_state_from_kv_buffer(buffer)
    del buffer  # Only the generator now owns the cache backing its OrtValues.
    _assert_same(_decode(decode, DECODE_STEPS), _reference(model))


def test_mirror_rejects_oversized_prompt_before_running_chunks(model):
    generator = _generator(model)
    generator.set_kv_mirror(og.KvBuffer(model, 2 * CHUNK))
    with pytest.raises(RuntimeError, match="capacity"):
        generator.append_tokens(PROMPT)
    assert generator.token_count() == 0


@pytest.mark.parametrize("options", [{"batch_size": 2}, {"num_beams": 2}])
def test_mirror_rejection_does_not_disable_ordinary_generation(model, prefill_model, options):
    if "num_beams" in options:  # Beam search uses a non-shared cache.
        model = prefill_model
    params = og.GeneratorParams(model)
    params.set_search_options(max_length=CAPACITY, do_sample=False, **options)
    generator = og.Generator(model, params)
    with pytest.raises(RuntimeError, match="batch_size 1 and num_beams 1"):
        generator.set_kv_mirror(og.KvBuffer(model, CAPACITY))
    generator.append_tokens(PROMPT[:CHUNK] * options.get("batch_size", 1))
    generator.generate_next_token()
    assert len(generator.get_next_tokens()) == 2


def test_adoption_rejects_buffer_from_another_model(model, tmp_path):
    _build_model(tmp_path)
    other = og.Model(str(tmp_path))
    with pytest.raises(RuntimeError, match="different model"):
        _generator(model, og.KvBuffer(other, CAPACITY))


def test_prefill_continues_after_export(model):
    expected = _reference(model)
    prefill = _prefill(model, og.KvBuffer(model, CAPACITY))
    _assert_same(_decode(prefill, DECODE_STEPS), expected)


def test_export_requires_pending_logits(model):
    buffer = og.KvBuffer(model, CAPACITY)
    generator = _generator(model)
    with pytest.raises(RuntimeError, match="needs pending logits"):
        generator.export_state_to_kv_buffer(buffer)
    generator.append_tokens(PROMPT)
    generator.generate_next_token()
    with pytest.raises(RuntimeError, match="needs pending logits"):
        generator.export_state_to_kv_buffer(buffer)


def test_mirror_must_cover_the_prompt(model):
    buffer = og.KvBuffer(model, CAPACITY)
    prefill = _generator(model)
    prefill.append_tokens(PROMPT[:5])
    prefill.set_kv_mirror(buffer)
    prefill.append_tokens(PROMPT[5:])
    with pytest.raises(RuntimeError, match="covers"):
        prefill.export_state_to_kv_buffer(buffer)


def test_capacity_must_equal_max_length(model):
    buffer = og.KvBuffer(model, CAPACITY)
    with pytest.raises(RuntimeError, match="capacity"):
        _generator(model, buffer, max_length=CAPACITY // 2)


def test_import_needs_an_export(model):
    buffer = og.KvBuffer(model, CAPACITY)
    decode = _generator(model, buffer)
    with pytest.raises(RuntimeError, match="no exported state"):
        decode.import_state_from_kv_buffer(buffer)
