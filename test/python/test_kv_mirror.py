# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.

"""Compare a prefill/decode handoff with uninterrupted generation.

The test decoder feeds both attention and recurrent state into the logits. A missing
KV row or stale state can change the output even when the first token matches.
Run `pytest test_kv_mirror.py` on CPU or set OGA_TEST_KV_MIRROR_PROVIDER=AMDGPU.
"""

import ctypes
import json
import mmap
import os
import struct
import sys
import tempfile
from pathlib import Path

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
BUFFER_HEADER = struct.Struct("=8sIIQQQQQ16s")


def _build_model(path, present_length="max_seq", kv_heads=KV_HEADS):
    rng = np.random.default_rng(0)

    def weight(name, *shape):
        return numpy_helper.from_array(rng.standard_normal(shape).astype(np.float32) * 0.5, name)

    def const(name, values, dtype=np.int64):
        return numpy_helper.from_array(np.array(values, dtype=dtype), name)

    inits = [
        weight("embed", VOCAB, HIDDEN),
        weight("wq", HIDDEN, HEADS * HEAD_SIZE),
        weight("wk", HIDDEN, kv_heads * HEAD_SIZE),
        weight("wv", HIDDEN, kv_heads * HEAD_SIZE),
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
            kv_num_heads=kv_heads,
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
    kv_shape = ["batch", kv_heads, "max_seq", HEAD_SIZE]
    present_shape = ["batch", kv_heads, present_length, HEAD_SIZE]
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
                "num_key_value_heads": kv_heads,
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


def test_new_owned_cache_starts_zeroed(model):
    # Adoption bypasses the normal KV allocator. Inspect every row before the first forward.
    decoder = _generator(model, og.KvBuffer(model, CAPACITY))
    for name in ("past_key_values.0.key", "past_key_values.0.value"):
        rows = decoder.get_input(name)
        assert rows.shape == (1, KV_HEADS, CAPACITY, HEAD_SIZE)
        np.testing.assert_array_equal(rows, 0)


@pytest.mark.skipif(PROVIDER not in ("", "CPU"), reason="NumPy memory is not registered with the GPU")
def test_two_wrappers_share_the_same_export(model):
    # As in a cross-process handoff, the decoder opens the allocation after prefill has exported.
    nbytes = og.KvBuffer.size(model=model, capacity=CAPACITY)
    storage = np.zeros(nbytes, dtype=np.uint8)
    exported = og.KvBuffer.from_memory(model, CAPACITY, storage.ctypes.data, nbytes=nbytes)
    _prefill(model, exported)

    saved = storage.copy()
    adopted = og.KvBuffer.from_memory(model, CAPACITY, storage.ctypes.data, nbytes=nbytes)
    decode = _generator(model, adopted)
    np.testing.assert_array_equal(storage, saved)
    # Priming must preserve the first row even though the two Python handles are different.
    decode.import_state_from_kv_buffer(buffer=exported)
    _assert_same(_decode(decode, DECODE_STEPS), _reference(model))


@pytest.mark.skipif(PROVIDER not in ("", "CPU"), reason="NumPy memory is not registered with the GPU")
def test_external_header_is_revalidated_before_replacing_request(model):
    nbytes = og.KvBuffer.size(model, CAPACITY)
    storage = np.zeros(nbytes, dtype=np.uint8)
    buffer = og.KvBuffer.from_memory(model, CAPACITY, storage.ctypes.data, nbytes=nbytes)
    _prefill(model, buffer)
    decode = _generator(model)
    prior = [8] * CHUNK
    decode.append_tokens(prior)
    logits = decode.get_logits().copy()

    # Simulate a mapping being reused between calls, not concurrent access to the payload.
    header = BUFFER_HEADER
    original = header.unpack_from(storage)
    for field, value in (
        (0, b"badmagic"),
        (1, 4),  # The old format cannot distinguish initial positions from continuation.
        (2, 0),
        (2, len(PROMPT) + 1),
        (3, CAPACITY + 1),
        (4, 0),
        (5, 2**64 - 1),
        (6, VOCAB - 1),
        (7, len(PROMPT) + 1),
        (8, bytes(16)),
    ):
        changed = list(original)
        changed[field] = value
        header.pack_into(storage, 0, *changed)
        with pytest.raises(RuntimeError, match="invalid header|invalid exported"):
            decode.import_state_from_kv_buffer(buffer)
        with pytest.raises(RuntimeError, match="invalid header|invalid exported"):
            og.KvBuffer.from_memory(model, CAPACITY, storage.ctypes.data, nbytes=nbytes)
        assert header.unpack_from(storage) == tuple(changed)
        np.testing.assert_array_equal(decode.get_sequence(0), prior)
        np.testing.assert_array_equal(decode.get_logits(), logits)

    header.pack_into(storage, 0, *original)
    prompt = np.asarray(PROMPT, dtype=np.int32)
    offset = storage.tobytes().index(prompt.tobytes())
    saved_tokens = np.frombuffer(storage, dtype=np.int32, count=len(PROMPT), offset=offset)
    saved_tokens[-1] = VOCAB
    with pytest.raises(RuntimeError, match="vocabulary"):
        decode.import_state_from_kv_buffer(buffer)
    np.testing.assert_array_equal(decode.get_sequence(0), prior)
    np.testing.assert_array_equal(decode.get_logits(), logits)
    saved_tokens[:] = prompt
    decode.import_state_from_kv_buffer(buffer)
    _assert_same(_decode(decode, DECODE_STEPS), _reference(model))


@pytest.mark.skipif(PROVIDER not in ("", "CPU"), reason="NumPy memory is not registered with the GPU")
def test_external_storage_checks(model):
    nbytes = og.KvBuffer.size(model, CAPACITY)
    storage = np.zeros(nbytes + 1, dtype=np.uint8)
    with pytest.raises(RuntimeError, match="memory holds"):
        og.KvBuffer.from_memory(model, CAPACITY, storage.ctypes.data, nbytes=nbytes - 1)
    with pytest.raises(RuntimeError, match="aligned"):
        og.KvBuffer.from_memory(model, CAPACITY, storage.ctypes.data + 1, nbytes=nbytes)
    with pytest.raises(RuntimeError, match="same host and device"):
        og.KvBuffer.from_memory(model, CAPACITY, storage.ctypes.data, storage.ctypes.data + 8, nbytes)


@pytest.mark.parametrize("capacity", [0, 2**31])
def test_capacity_must_fit_sequence_length(model, capacity):
    with pytest.raises(RuntimeError, match="capacity"):
        og.KvBuffer.size(model, capacity)


def test_import_checks_decoder_capacity_before_priming(model):
    buffer = og.KvBuffer(model, CAPACITY)
    _prefill(model, buffer)
    decode = _generator(model, max_length=CHUNK)
    with pytest.raises(RuntimeError, match="exceed max_length"):
        decode.import_state_from_kv_buffer(buffer)
    assert decode.token_count() == 0


@pytest.mark.skipif(PROVIDER not in ("", "CPU"), reason="NumPy memory is not registered with the GPU")
@pytest.mark.parametrize("model_type, threshold", [("phi3", 4097), ("phimoe", 4097), ("phi3small", 8193)])
def test_legacy_phi3_replay_boundary_preserves_buffer_and_request(tmp_path, model_type, threshold):
    _build_model(tmp_path)
    capacity = threshold + 4
    config_path = tmp_path / "genai_config.json"
    config = json.loads(config_path.read_text())
    config["model"].update(type=model_type, context_length=capacity)
    config["search"].update(max_length=capacity, chunk_size=128)
    config_path.write_text(json.dumps(config))
    model = _load_model(tmp_path)
    storage = np.zeros(og.KvBuffer.size(model, capacity), dtype=np.uint8)
    buffer = og.KvBuffer.from_memory(model, capacity, storage.ctypes.data, nbytes=storage.nbytes)
    producer = og.Generator(model, og.GeneratorParams(model))
    decoder = _generator(model, max_length=capacity)
    producer.append_tokens([3] * (threshold - 1))
    producer.export_state_to_kv_buffer(buffer)
    decoder.import_state_from_kv_buffer(buffer)
    decoder.generate_next_token()
    assert decoder.token_count() == threshold

    saved = storage.copy()
    producer.append_tokens([3])
    with pytest.raises(RuntimeError, match="RoPE replay threshold"):
        producer.export_state_to_kv_buffer(buffer)
    np.testing.assert_array_equal(storage, saved)

    producer.append_tokens([3])
    producer.export_state_to_kv_buffer(buffer)
    decoder.import_state_from_kv_buffer(buffer)
    logits = decoder.get_logits().copy()
    assert decoder.token_count() == threshold + 1

    # Simulate a boundary export from an earlier producer using the same header layout.
    fields = list(BUFFER_HEADER.unpack_from(storage))
    fields[2] = fields[5] = fields[7] = threshold  # Position prefix, stored rows and valid tokens.
    BUFFER_HEADER.pack_into(storage, 0, *fields)
    saved = storage.copy()
    adopted = _generator(model, buffer, max_length=capacity)
    for reader in (decoder, adopted):
        with pytest.raises(RuntimeError, match="RoPE replay threshold"):
            reader.import_state_from_kv_buffer(buffer)
    assert adopted.token_count() == 0
    assert decoder.token_count() == threshold + 1
    np.testing.assert_array_equal(decoder.get_logits(), logits)
    np.testing.assert_array_equal(storage, saved)


def test_speculative_decode_rejected_before_import_or_adoption(model):
    params = og.GeneratorParams(model)
    params.set_speculative_options(ngram_size=3)
    buffer = og.KvBuffer(model, CAPACITY)
    decode = og.Generator(model, params)
    with pytest.raises(RuntimeError, match="standard decoding only"):
        decode.import_state_from_kv_buffer(buffer)
    assert decode.token_count() == 0
    params.set_kv_buffer(buffer)
    with pytest.raises(RuntimeError, match="standard decoding only"):
        og.Generator(model, params)


@pytest.mark.skipif(PROVIDER not in ("", "CPU"), reason="Windowed input IDs require CPU or QNN")
def test_windowed_positions_rejected_before_priming(tmp_path):
    _build_model(tmp_path)
    config_path = tmp_path / "genai_config.json"
    config = json.loads(config_path.read_text())
    config["model"]["decoder"]["sliding_window"] = {
        "window_size": CHUNK,
        "slide_inputs": True,
        "slide_key_value_cache": False,
    }
    config_path.write_text(json.dumps(config))
    model = _load_model(tmp_path)
    decode = _generator(model)
    with pytest.raises(RuntimeError, match="windowed position inputs"):
        decode.import_state_from_kv_buffer(og.KvBuffer(model, CAPACITY))
    assert decode.token_count() == 0


@pytest.mark.parametrize("layout", ["indexer", "windowed state"])
def test_unsupported_state_layouts(tmp_path, layout):
    if layout == "windowed state" and PROVIDER not in ("", "CPU"):
        pytest.skip("Strict hip-ep aborts on the rank-5 Mul before KV layout validation")

    _build_model(tmp_path)
    graph_path = tmp_path / "model.onnx"
    model = onnx.load(graph_path)
    if layout == "indexer":
        model.graph.input.append(helper.make_tensor_value_info("past.0.indexer", TensorProto.FLOAT, ["batch", 4]))
        config_path = tmp_path / "genai_config.json"
        config = json.loads(config_path.read_text())
        config["model"]["decoder"]["inputs"]["past_indexer_names"] = "past.%d.indexer"
        config_path.write_text(json.dumps(config))
    else:
        for tensor in [*model.graph.input, *model.graph.output]:
            if tensor.name.endswith((".conv_state", ".recurrent_state")):
                tensor.type.tensor_type.shape.dim.insert(0, onnx.TensorShapeProto.Dimension(dim_value=1))
    onnx.save(model, graph_path)
    decoder = _load_model(tmp_path)
    with pytest.raises(RuntimeError, match=f"KvBuffer: {layout}"):
        og.KvBuffer.size(decoder, CAPACITY)


@pytest.mark.parametrize("mirror", [False, True])
def test_multi_head_copy_with_different_cache_pitches(tmp_path, mirror):
    _build_model(tmp_path, kv_heads=2)
    model = _load_model(tmp_path)
    buffer = og.KvBuffer(model, len(PROMPT))
    _prefill(model, buffer, mirror)
    decode = _generator(model, max_length=CAPACITY // 2)
    decode.import_state_from_kv_buffer(buffer)
    _assert_same(_decode(decode, DECODE_STEPS), _reference(model))


def test_copy_between_distinct_buffers_with_private_recurrent_state(model):
    # On AMDGPU the adopted rows are pinned, but the state tensors use device
    # memory. ORT requires separate copy batches for those two locations.
    source = og.KvBuffer(model, CAPACITY)
    _prefill(model, source, mirror=False)
    adopted = _generator(model, og.KvBuffer(model, CAPACITY))
    adopted.import_state_from_kv_buffer(source)
    destination = og.KvBuffer(model, CAPACITY)
    adopted.export_state_to_kv_buffer(destination)
    reader = _generator(model)
    reader.import_state_from_kv_buffer(destination)
    _assert_same(_decode(reader, DECODE_STEPS), _reference(model))


@pytest.mark.parametrize("adopt", [False, True])
def test_replacing_rows_invalidates_old_export(model, adopt):
    buffer = og.KvBuffer(model, CAPACITY)
    _prefill(model, buffer)
    writer = _generator(model, buffer if adopt else None)
    if not adopt:
        writer.set_kv_mirror(buffer)
    writer.append_tokens([8] * CHUNK)
    reader = _generator(model)
    with pytest.raises(RuntimeError, match="no exported state"):
        reader.import_state_from_kv_buffer(buffer)
    writer.export_state_to_kv_buffer(buffer)
    reader.import_state_from_kv_buffer(buffer)
    _assert_same(_decode(reader, DECODE_STEPS), _decode(writer, DECODE_STEPS))


def test_adopted_cache_rejects_self_mirror_and_preserves_export(model):
    buffer = og.KvBuffer(model, CAPACITY)
    _prefill(model, buffer)
    decode = _generator(model, buffer)
    with pytest.raises(RuntimeError, match="own backing buffer"):
        decode.set_kv_mirror(buffer)
    decode.import_state_from_kv_buffer(buffer)
    _decode(decode, 3)
    # Priming and appending after the prompt must both preserve the exported prefix.
    reader = _generator(model)
    reader.import_state_from_kv_buffer(buffer)
    _assert_same(_decode(reader, DECODE_STEPS), _reference(model))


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


@pytest.mark.parametrize("reuse", [False, True])
def test_import_hides_raw_model_io_until_next_forward(model, reuse):
    buffer = og.KvBuffer(model, CAPACITY)
    prefill = _prefill(model, buffer)
    decode = _generator(model)
    if reuse:
        decode.append_tokens([8] * CHUNK)
    decode.import_state_from_kv_buffer(buffer)
    np.testing.assert_array_equal(decode.get_logits(), prefill.get_logits())

    def check_unavailable():
        with pytest.raises(RuntimeError, match="after KV import"):
            decode.get_input("input_ids")
        with pytest.raises(RuntimeError, match="after KV import"):
            decode.get_output("logits")

    check_unavailable()
    decode.generate_next_token()  # Sampling the saved logits does not run the decoder.
    check_unavailable()
    first_token = int(decode.get_next_tokens()[0])
    logits = decode.get_logits()  # Runs the model on the first generated token.
    np.testing.assert_array_equal(decode.get_input("input_ids"), [[first_token]])
    np.testing.assert_array_equal(decode.get_output("logits"), logits)


def test_import_restarts_seeded_sampling(model):
    buffer = og.KvBuffer(model, CAPACITY)
    _prefill(model, buffer)

    def decoder():
        params = og.GeneratorParams(model)
        params.set_search_options(
            max_length=CAPACITY, min_length=32, do_sample=True, top_k=10, top_p=1.0, temperature=10.0, random_seed=42
        )
        return og.Generator(model, params)

    fresh = decoder()
    fresh.import_state_from_kv_buffer(buffer)
    expected = _decode(fresh, DECODE_STEPS)
    reused = decoder()
    reused.append_tokens([8] * CHUNK)
    reused.generate_next_token()
    reused.import_state_from_kv_buffer(buffer)
    _assert_same(_decode(reused, DECODE_STEPS), expected)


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

    # A successful export detaches the mirror, so this import is now allowed.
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


@pytest.mark.parametrize("capacity", [len(PROMPT), CAPACITY])
def test_prefill_continues_without_overwriting_export(model, capacity):
    expected = _reference(model)
    buffer = og.KvBuffer(model, capacity)
    prefill = _prefill(model, buffer)
    _assert_same(_decode(prefill, DECODE_STEPS), expected)
    decode = _generator(model)
    decode.import_state_from_kv_buffer(buffer)
    _assert_same(_decode(decode, DECODE_STEPS), expected)


@pytest.mark.parametrize("extend", [False, True])
def test_reexport_after_buffer_reuse_copies_original_cache(model, extend):
    buffer = og.KvBuffer(model, CAPACITY)
    first = _prefill(model, buffer)
    second = _generator(model)
    second.set_kv_mirror(buffer)
    second.append_tokens([8] * len(PROMPT))
    second.export_state_to_kv_buffer(buffer)

    if extend:
        first.append_tokens([5, 9])
    first.export_state_to_kv_buffer(buffer)
    decode = _generator(model)
    decode.import_state_from_kv_buffer(buffer)
    _assert_same(_decode(decode, DECODE_STEPS), _decode(first, DECODE_STEPS))


def test_rejected_export_leaves_mirror_attached(model):
    buffer = og.KvBuffer(model, CAPACITY)
    prefill = _generator(model)
    prefill.set_kv_mirror(buffer)
    prefill.append_tokens(PROMPT)
    with pytest.raises(RuntimeError, match="different buffer"):
        prefill.export_state_to_kv_buffer(og.KvBuffer(model, CAPACITY))
    with pytest.raises(RuntimeError, match="active KV mirror"):
        prefill.import_state_from_kv_buffer(buffer)
    prefill.export_state_to_kv_buffer(buffer)
    decode = _generator(model)
    decode.import_state_from_kv_buffer(buffer)
    _assert_same(_decode(decode, DECODE_STEPS), _reference(model))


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


def test_handoff_rejects_extra_model_inputs(model):
    buffer = og.KvBuffer(model, CAPACITY)
    unused = np.zeros(1, dtype=np.float32)

    blocked = _generator(model)
    blocked.set_model_input("unused_bias", unused)
    with pytest.raises(RuntimeError, match="extra model inputs"):
        blocked.set_kv_mirror(buffer)
    with pytest.raises(RuntimeError, match="extra model inputs"):
        blocked.export_state_to_kv_buffer(buffer)

    _prefill(model, buffer)
    decode = _generator(model)
    decode.set_model_input("unused_bias", unused)
    with pytest.raises(RuntimeError, match="extra model inputs"):
        decode.import_state_from_kv_buffer(buffer)
    assert decode.token_count() == 0


@pytest.mark.parametrize("adopt", [False, True])
def test_handoff_rejects_late_conditioning_before_writing(model, adopt):
    buffer = og.KvBuffer(model, CAPACITY)
    _prefill(model, buffer)
    generator = _generator(model, buffer if adopt else None)
    if not adopt:
        generator.set_kv_mirror(buffer)
    with pytest.raises(RuntimeError, match="extra model inputs"):
        generator.set_model_input("context_bias", np.zeros(HIDDEN, dtype=np.float32))
    with pytest.raises(RuntimeError, match="hidden_states"):
        generator.set_hidden_states(np.zeros((1, 1, HIDDEN), dtype=np.float32))
    assert generator.token_count() == 0
    if not adopt:
        generator.set_kv_mirror(None)
    generator.import_state_from_kv_buffer(buffer)
    _assert_same(_decode(generator, DECODE_STEPS), _reference(model))


@pytest.mark.skipif(PROVIDER not in ("", "CPU"), reason="NumPy memory is not registered with the GPU")
def test_aliased_mappings_preserve_export(model):
    # Two virtual mappings of one allocation must not clear the export during in-place import.
    nbytes = og.KvBuffer.size(model, CAPACITY)
    with tempfile.TemporaryFile() as file:
        file.truncate(nbytes)
        with mmap.mmap(file.fileno(), nbytes) as mapping_a, mmap.mmap(file.fileno(), nbytes) as mapping_b:
            address_a = ctypes.addressof(ctypes.c_ubyte.from_buffer(mapping_a))
            address_b = ctypes.addressof(ctypes.c_ubyte.from_buffer(mapping_b))
            assert address_a != address_b
            exported = og.KvBuffer.from_memory(model, CAPACITY, address_a, nbytes=nbytes)
            adopted = og.KvBuffer.from_memory(model, CAPACITY, address_b, nbytes=nbytes)
            _prefill(model, exported)
            decode = _generator(model, adopted)
            with pytest.raises(RuntimeError, match="own backing buffer"):
                decode.set_kv_mirror(exported)
            decode.import_state_from_kv_buffer(exported)
            _assert_same(_decode(decode, DECODE_STEPS), _reference(model))
            again = _generator(model)
            again.import_state_from_kv_buffer(exported)
            _assert_same(_decode(again, DECODE_STEPS), _reference(model))
            del decode, adopted, exported


@pytest.fixture(scope="module")
def qwen_vl_model(tmp_path_factory):
    """Make the text decoder's logits depend on all three mRoPE axes."""
    path = tmp_path_factory.mktemp("kv_qwen_vl")
    _build_model(path)
    model = onnx.load(path / "model.onnx")
    graph = model.graph
    # GQA needs the physical row count, including pad IDs that Qwen-VL masks
    # during initialization. Summing the mask would give fewer rows than queries.
    mask_sum = next(node for node in graph.node if node.output[0] == "mask_sum")
    mask_sum.CopyFrom(helper.make_node("Shape", ["attention_mask"], ["mask_sum"], start=1))
    graph.input.append(helper.make_tensor_value_info("position_ids", TensorProto.INT64, [3, "batch", "seq"]))
    # Bypass the recurrent layer so a partial rewind does not require a snapshot.
    graph.node[-1].input[0] = "h0"
    graph.node[-1].output[0] = "scores"
    graph.node.extend(
        [
            helper.make_node("ReduceSum", ["position_ids"], ["position_sum"], keepdims=0),
            helper.make_node("Cast", ["position_sum"], ["position_bias"], to=TensorProto.FLOAT),
            helper.make_node("Add", ["scores", "position_bias"], ["logits"]),
        ]
    )
    model = onnx.utils.Extractor(model).extract_model(
        ["input_ids", "attention_mask", "position_ids", "past_key_values.0.key", "past_key_values.0.value"],
        ["logits", "present.0.key", "present.0.value"],
    )
    onnx.checker.check_model(model)
    onnx.save(model, path / "model.onnx")
    config_path = path / "genai_config.json"
    config = json.loads(config_path.read_text())
    config["model"]["type"] = "qwen3_vl_text"
    config["model"]["decoder"]["num_hidden_layers"] = 1
    config["model"]["decoder"]["inputs"]["position_ids"] = "position_ids"
    config_path.write_text(json.dumps(config))
    return _load_model(path)


@pytest.mark.parametrize(
    "turns, next_position",
    [
        ([[3, 7, 0, 5]], 3),  # Initialization skips the pad ID.
        ([[3, 7], [0, 5]], 4),  # Same tokens, but the second turn counts every position.
        ([[3, 7, 12, 5, 0, 5]], 6),  # The second chunk also counts the pad ID.
    ],
)
@pytest.mark.parametrize("mirror", [False, True])
def test_qwen_vl_position_prefix_survives_handoff(qwen_vl_model, turns, next_position, mirror):
    buffer = og.KvBuffer(qwen_vl_model, CAPACITY)
    producer = _generator(qwen_vl_model)
    if mirror:
        producer.set_kv_mirror(buffer)
    for turn in turns:
        producer.append_tokens(turn)
    producer.export_state_to_kv_buffer(buffer)
    decoder = _generator(qwen_vl_model, buffer if mirror else None)
    decoder.import_state_from_kv_buffer(buffer)
    # The first step uses exported logits; only the next forward exercises restored positions.
    _assert_same(_decode(decoder, 2), _decode(producer, 2))
    np.testing.assert_array_equal(decoder.get_input("position_ids"), next_position)


def test_qwen_vl_rewind_into_initial_prefix_preserves_previous_export(qwen_vl_model):
    buffer = og.KvBuffer(qwen_vl_model, CAPACITY)
    producer = _generator(qwen_vl_model)
    producer.append_tokens([3, 7, 0, 5])
    producer.export_state_to_kv_buffer(buffer)
    producer.rewind_to(2)
    producer.append_tokens([6, 7])  # Same length again, but the original mRoPE delta is still active.
    with pytest.raises(RuntimeError, match="initial Qwen-VL position prefix"):
        producer.export_state_to_kv_buffer(buffer)
    decoder = _generator(qwen_vl_model)
    decoder.import_state_from_kv_buffer(buffer)
    np.testing.assert_array_equal(decoder.get_sequence(0), [3, 7, 0, 5])

    producer.rewind_to(0)
    producer.append_tokens([5, 6, 7])
    producer.export_state_to_kv_buffer(buffer)
    decoder.import_state_from_kv_buffer(buffer)
    _assert_same(_decode(decoder, 2), _decode(producer, 2))


def _build_length_aware_model(path, input_width=None):
    """Decoder whose logits scale with current_sequence_length, so a wrong restore is visible."""
    _build_model(path)
    model = onnx.load(str(path / "model.onnx"))
    graph = model.graph
    if input_width is not None:
        graph.input[0].type.tensor_type.shape.dim[1].dim_value = input_width
    graph.input.extend(
        [
            helper.make_tensor_value_info("current_sequence_length", TensorProto.INT32, [1]),
            helper.make_tensor_value_info("past_sequence_length", TensorProto.INT32, [1, 1]),
        ]
    )
    graph.node[-1].output[0] = "scores"
    graph.node.extend(
        [
            helper.make_node("Cast", ["current_sequence_length"], ["len_f"], to=TensorProto.FLOAT),
            helper.make_node("Mul", ["scores", "len_f"], ["logits"]),
        ]
    )
    onnx.checker.check_model(model)
    onnx.save(model, str(path / "model.onnx"))
    config = json.loads((path / "genai_config.json").read_text())
    config["model"]["decoder"]["inputs"]["current_sequence_length"] = "current_sequence_length"
    config["model"]["decoder"]["inputs"]["past_sequence_length"] = "past_sequence_length"
    (path / "genai_config.json").write_text(json.dumps(config, indent=2))


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("adopt", [False, True])
def test_import_preserves_inferred_padding_across_turns(tmp_path, mirror, adopt):
    _build_length_aware_model(tmp_path)
    model = _load_model(tmp_path)
    buffer = og.KvBuffer(model, CAPACITY)
    producer = _generator(model)
    if mirror:
        producer.set_kv_mirror(buffer)
    producer.append_tokens([3, 7, 12, 5, 0])
    producer.append_tokens([4, 5, 0, 0])
    assert producer.get_input("current_sequence_length").item() == 6
    producer.export_state_to_kv_buffer(buffer)
    decoder = _generator(model, buffer if adopt else None)
    decoder.import_state_from_kv_buffer(buffer)
    assert decoder.token_count() == 9  # Stored rows include all three padding positions.
    _assert_same(_decode(decoder, 2), _decode(producer, 2))
    assert decoder.get_input("current_sequence_length").item() == 7
    assert decoder.get_input("past_sequence_length").item() == 6


@pytest.mark.parametrize("in_place", [False, True])
def test_failed_priming_resets_decoder_and_preserves_source(tmp_path, in_place):
    # A fixed input width accepts prefill, but rejects the decoder's one-token priming run.
    _build_length_aware_model(tmp_path, input_width=CHUNK)
    model = _load_model(tmp_path)
    source = og.KvBuffer(model, CAPACITY)
    backing = source if in_place else og.KvBuffer(model, CAPACITY)
    producer = _generator(model)
    producer.append_tokens(PROMPT[:CHUNK])
    producer.export_state_to_kv_buffer(source)
    if not in_place:
        producer.export_state_to_kv_buffer(backing)

    decoder = _generator(model, backing)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="invalid dimensions.*input_ids"):
            decoder.import_state_from_kv_buffer(source)
        assert decoder.token_count() == 0
        with pytest.raises(RuntimeError, match="no prior state"):
            decoder.get_logits()
        with pytest.raises(RuntimeError, match="after KV import"):
            decoder.get_output("logits")
    if not in_place:
        with pytest.raises(RuntimeError, match="no exported state"):
            _generator(model).import_state_from_kv_buffer(backing)
    # A previously initialized reader does not require the one-token priming run.
    reader = _generator(model)
    reader.append_tokens([8] * CHUNK)
    reader.import_state_from_kv_buffer(source)
    np.testing.assert_array_equal(reader.get_logits(), producer.get_logits())
    decoder.append_tokens(PROMPT[:CHUNK])
    assert decoder.get_input("current_sequence_length").item() == CHUNK
    np.testing.assert_array_equal(decoder.get_logits(), producer.get_logits())


@pytest.mark.skipif(PROVIDER not in ("", "CPU"), reason="C API fixture uses CPU")
def test_import_keeps_valid_eos_that_shares_pad_id(tmp_path):
    # pad_token_id == eos_token_id == 0. An explicit valid length must survive handoff.
    _build_length_aware_model(tmp_path)
    library = {"win32": "onnxruntime-genai.dll", "darwin": "libonnxruntime-genai.dylib"}.get(
        sys.platform, "libonnxruntime-genai.so"
    )
    package = Path(og.__file__).resolve().parent
    path = package / library
    if not path.exists():
        path = package.parent / "onnxruntime_genai_core" / "bin" / library
    loader = ctypes.WinDLL if sys.platform == "win32" else ctypes.CDLL
    lib = loader(str(path))
    p, n, i32 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int32
    lib.OgaResultGetError.restype = ctypes.c_char_p
    owned = []

    def call(name, *args):
        fn = getattr(lib, "Oga" + name)
        fn.restype = p
        result = fn(*args)
        if result:
            message = lib.OgaResultGetError(p(result))
            lib.OgaDestroyResult(p(result))
            raise RuntimeError(name, message.decode() if message else "")

    def create(name, kind, *args):
        out = p()
        call(name, *args, ctypes.byref(out))
        owned.append((kind, out))
        return out

    def tensor_values(getter, gen, dtype, count, *args):
        value = create("Generator_Get" + getter, "Tensor", gen, *args)
        data = p()
        call("TensorGetData", value, ctypes.byref(data))
        return np.ctypeslib.as_array(ctypes.cast(data, ctypes.POINTER(dtype)), shape=(count,)).copy()

    try:
        cfg = create("CreateConfig", "Config", str(tmp_path).encode())
        model_h = create("CreateModelFromConfig", "Model", cfg)
        params = create("CreateGeneratorParams", "GeneratorParams", model_h)
        call("GeneratorParamsSetSearchNumber", params, b"max_length", ctypes.c_double(CAPACITY))
        call("GeneratorParamsSetSearchBool", params, b"do_sample", ctypes.c_bool(False))
        for last in (11, 0):
            tokens = (i32 * 5)(3, 7, 12, 5, last)
            producer = create("CreateGenerator", "Generator", model_h, params)
            decoder = create("CreateGenerator", "Generator", model_h, params)
            buffer = create("CreateKvBuffer", "KvBuffer", model_h, n(CAPACITY))
            seq = create("CreateSequences", "Sequences")
            call("AppendTokenSequence", tokens, n(5), seq)
            length = n(5)
            call("Generator_AppendTokenSequencesWithLengths", producer, seq, ctypes.byref(length), n(1))
            call("Generator_ExportStateToKvBuffer", producer, buffer)
            call("Generator_ImportStateFromKvBuffer", decoder, buffer)
            logits = []
            current = []
            for gen in (producer, decoder):
                call("Generator_GenerateNextToken", gen)
                # Sampling uses saved logits; the next GetLogits runs the model and unlocks raw I/O.
                logits.append(tensor_values("Logits", gen, ctypes.c_float, VOCAB))
                current.append(int(tensor_values("Input", gen, i32, 1, b"current_sequence_length")[0]))
            assert current[0] == current[1] == 6, (last, current)
            np.testing.assert_array_equal(logits[0], logits[1])
    finally:
        for kind, handle in reversed(owned):
            getattr(lib, "OgaDestroy" + kind)(handle)
