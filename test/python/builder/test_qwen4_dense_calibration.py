# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Calibrated INT4 rounding of dense projections (tools/python/qwen4/{dense_calibration,calibrate_qwen4_dense}.py)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _qwen4_tools_test_utils import load_tools

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
torch = pytest.importorskip("torch")

FLOAT, INT64 = onnx.TensorProto.FLOAT, onnx.TensorProto.INT64


@pytest.fixture(scope="module")
def tools():
    with load_tools("dense_calibration", "calibrate_qwen4_dense", "build_package") as (rounding, calibrate, pkg):
        yield types.SimpleNamespace(rounding=rounding, calibrate=calibrate, pkg=pkg)


def _weight(rows, columns, seed=0):
    return torch.randn(rows, columns, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)


def test_unrelated_inputs_give_the_plain_scale_search(tools):
    weight = _weight(32, 128)
    weight[0, :32] = 0
    factor = tools.rounding.feedback_factor(torch.eye(128))
    plain = tools.pkg.fast_quant_prepack_batch(weight, bits=4, device="cpu", search_scales=True)
    calibrated = tools.pkg.fast_quant_prepack_batch(weight, bits=4, device="cpu", search_scales=True, feedback=factor)
    for expected, got in zip(plain, calibrated, strict=True):
        assert torch.equal(got, expected)


def test_feedback_lowers_the_output_error_for_related_inputs(tools):
    # Inputs that mostly lie in a subspace, as those of a hidden layer do.
    generator = torch.Generator().manual_seed(1)
    basis = torch.randn(24, 128, generator=generator)

    def inputs(count):
        return torch.randn(count, 24, generator=generator) @ basis + 0.3 * torch.randn(count, 128, generator=generator)

    x, weight = inputs(4096), _weight(16, 128).float()
    codes, scales = tools.rounding.round_with_feedback(
        weight, tools.rounding.feedback_factor(x.T @ x / len(x)), -8.0, 7.0, 32
    )
    plain_scales, plain_codes = tools.rounding.best_scales(weight.reshape(16, 4, 32), -8.0, 7.0)
    assert codes.min() >= -8 and codes.max() <= 7 and torch.equal(codes, codes.round())

    unseen = inputs(1024)

    def error(codes, scales):
        rounded = codes.reshape(16, 4, 32) * scales.float()[..., None]
        return ((rounded.reshape(16, 128) - weight) @ unseen.T).square().mean()

    assert error(codes, scales) < 0.4 * error(plain_codes, plain_scales)


def test_scales_favor_the_columns_with_large_inputs(tools):
    weight, power = _weight(64, 32).float(), torch.ones(32)
    power[5] = 1000
    codes, scales = tools.rounding.round_with_feedback(
        weight, tools.rounding.feedback_factor(torch.diag(power), damping=0), -8.0, 7.0, 32
    )
    plain_scales, plain_codes = tools.rounding.best_scales(weight, -8.0, 7.0)

    def error(codes, scales):
        return ((codes * scales.float().reshape(64, 1) - weight).square() @ power).mean()

    assert error(codes, scales) < 0.5 * error(plain_codes, plain_scales)


def test_zero_statistics_fall_back_to_plain_rounding_and_invalid_matrices_name_projection(tools):
    weight = _weight(32, 64)
    zeros = torch.zeros((64, 64), dtype=torch.float32)
    assert tools.rounding.feedback_factor(zeros, name="proj.zero") is None
    plain = tools.pkg.fast_quant_prepack_batch(weight, bits=4, device="cpu", search_scales=True)
    got = tools.pkg.fast_quant_prepack_batch(
        weight,
        bits=4,
        device="cpu",
        search_scales=True,
        feedback=tools.rounding.feedback_factor(zeros, name="proj.zero"),
    )
    for expected, actual in zip(plain, got, strict=True):
        assert torch.equal(actual, expected)

    bad_matrices = {
        "nan_proj": torch.tensor([[1.0, float("nan")], [float("nan"), 1.0]]),
        "inf_proj": torch.tensor([[float("inf"), 0.0], [0.0, 1.0]]),
        "neg_diag_proj": torch.tensor([[-1.0, 0.0], [0.0, 2.0]]),
        "zero_diag_proj": torch.tensor([[0.0, 1.0], [1.0, 0.0]]),
        "asym_proj": torch.tensor([[1.0, 2.0], [0.0, 1.0]]),
        "indef_proj": torch.tensor([[1.0, 10.0], [10.0, 1.0]]),
        "rect_proj": torch.ones((2, 3)),
    }
    for name, matrix in bad_matrices.items():
        with pytest.raises(ValueError, match=name):
            tools.rounding.feedback_factor(matrix, name=name)


def test_statistics_belong_to_the_weights_they_were_collected_with(tools, tmp_path):
    blocks, scales = np.arange(64, dtype=np.uint8).reshape(4, 16), np.arange(8, dtype=np.uint16).reshape(4, 2)
    digest = tools.rounding.weight_digest(blocks, scales)
    matrix = np.arange(16, dtype=np.float32).reshape(4, 4)
    path = tmp_path / "statistics.npz"
    tools.rounding.save_moments(path, {"lm_head": matrix, "other": matrix + 1}, {"lm_head": digest, "other": "0"}, 7)

    moments = tools.rounding.InputMoments(path)
    np.testing.assert_array_equal(moments.matrix("lm_head", blocks, scales), matrix)
    # Blocks and rows of the same bytes are the same weight.
    np.testing.assert_array_equal(moments.matrix("lm_head", blocks.reshape(4, 2, 8), scales), matrix)
    for name, *weight in (("lm_head", blocks + 1, scales), ("lm_head", blocks, scales + 1), ("other", blocks, scales)):
        with pytest.raises(ValueError, match=f"no statistics for these contents of {name}"):
            moments.matrix(name, *weight)
    np.savez(tmp_path / "scales.npz", lm_head=matrix)
    np.save(tmp_path / "matrix.npy", matrix)
    (tmp_path / "truncated.npz").write_bytes(path.read_bytes()[:-30])
    for name in ("scales.npz", "matrix.npy", "truncated.npz"):
        with pytest.raises(ValueError, match="not a statistics file"):
            tools.rounding.InputMoments(tmp_path / name)


def _tensor(name, data_type, shape):
    return onnx.helper.make_tensor_value_info(name, data_type, shape)


def _target_graph(table, projection, embedding="tokens"):
    """A target graph with a projection of the embeddings plus the mean of the updated cache, and an LM head."""
    make = onnx.helper.make_node
    nodes = [
        make("Gather", ["table", "input_ids"], ["tokens"]),
        make("Add", [embedding, "ple_embeddings.1"], ["embedded"]),
        make("Add", ["past_key_values.0.key", "one"], ["present.0.key"]),
        make("ReduceMean", ["present.0.key"], ["cached"], keepdims=0),
        make("Add", ["embedded", "cached"], ["first"]),
        make("MatMul", ["first", "projection"], ["hidden_states"]),
        make("Slice", ["hidden_states", "last", "end", "axis"], ["last_hidden_state"]),
        make("Neg", ["last_hidden_state"], ["head_input"]),
        make(
            "MatMulNBits",
            ["head_input", "lm_head.weight_t.qweight", "lm_head.weight_t.scales"],
            ["logits"],
            domain="com.microsoft",
            K=projection.shape[1],
            N=16,
            bits=8,
            block_size=32,
            weight_prepacked=1,
        ),
        make("Identity", ["unused_length"], ["other"]),
    ]
    numbers = {"last": [-1], "end": [2**62], "axis": [1]}
    initializers = [onnx.numpy_helper.from_array(np.array(v, dtype=np.int64), k) for k, v in numbers.items()]
    head = np.random.default_rng(1).integers(0, 256, (16, projection.shape[1] // 32, 32), dtype=np.uint8)
    for name, values in (
        ("table", table),
        ("projection", projection),
        ("one", np.ones(1, dtype=np.float32)),
        ("lm_head.weight_t.qweight", head),
        ("lm_head.weight_t.scales", head[..., 0].astype(np.uint16)),
    ):
        initializers.append(onnx.numpy_helper.from_array(values, name))
    inputs = [
        _tensor("input_ids", INT64, [1, "rows"]),
        _tensor("inputs_embeds", FLOAT, [1, "rows", table.shape[1]]),
        _tensor("ple_embeddings.1", FLOAT, [1, "rows", table.shape[1]]),
        _tensor("past_key_values.0.key", FLOAT, [1, 2, "kv_capacity"]),
        _tensor("unused_length", INT64, [1]),
    ]
    outputs = [_tensor("logits", FLOAT, None), _tensor("other", INT64, None), _tensor("present.0.key", FLOAT, None)]
    return _model(onnx.helper.make_graph(nodes, "target", inputs, outputs, initializers))


def _model(graph):
    return onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)], ir_version=10)


def test_moments_cover_all_rows_of_every_text(tools):
    rng = np.random.default_rng(0)
    table, projection = (rng.standard_normal(shape, dtype=np.float32) for shape in ((50, 32), (32, 8)))
    lookups = {"ple_embeddings.1": lambda tokens: np.outer(tokens, np.ones(32, dtype=np.float32))}
    texts = [rng.integers(0, 50, rows) for rows in (70, 3)]
    model = _target_graph(table, projection)
    widths = {"first": 32, "last_hidden_state": 8, "head_input": 8}
    tools.calibrate.capture_graph(model, list(widths))

    # What only the outputs of the target need is gone.
    assert [i.name for i in model.graph.input] == ["input_ids", "ple_embeddings.1", "past_key_values.0.key"]
    assert [o.name for o in model.graph.output] == ["present.0.key", *widths]
    assert {t.name for t in model.graph.initializer} == {"table", "projection", "one"}

    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    moments = tools.calibrate.collect_moments(session, widths, texts, lookups, "cpu")
    # Every text starts with an empty cache, to which the graph adds 1.
    first = np.concatenate([table[tokens] + tokens[:, None] + 1 for tokens in texts]).astype(np.float32)
    hidden = first @ projection
    for name, x in (("first", first), ("last_hidden_state", hidden), ("head_input", -hidden)):
        np.testing.assert_allclose(moments[name], x.T @ x / 73, rtol=1e-4, atol=1e-3)


def test_a_package_with_an_embedding_graph_is_calibrated(tools, tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    table, projection = (rng.standard_normal(shape, dtype=np.float32) for shape in ((50, 128), (128, 64)))
    (tmp_path / "decoder").mkdir()
    onnx.save(_target_graph(table, projection, "inputs_embeds"), tmp_path / "decoder" / "model.onnx")
    gather = onnx.helper.make_node("Gather", ["table", "ids"], ["embeddings"])
    ids, embeddings = _tensor("ids", INT64, ["tokens"]), _tensor("embeddings", FLOAT, ["tokens", 128])
    initializers = [onnx.numpy_helper.from_array(table, "table")]
    onnx.save(_model(onnx.helper.make_graph([gather], "e", [ids], [embeddings], initializers)), tmp_path / "e.onnx")
    _ngram_table(tmp_path, "int8", 60, rng)
    # The base decoder of an offloading package can be a graph that only a larger GPU holds.
    embedding = {"filename": "e.onnx", "inputs": {"input_ids": "ids"}, "outputs": {"embeddings": "embeddings"}}
    decoder = {"filename": "large.onnx", "session_options": {"x.a": "1", "x.b": "1"}}
    model = {"decoder": decoder, "embedding": embedding, "qwen38_graph": {"ple_table": "ple_table.txt"}}
    overlay = {"filename": "decoder/model.onnx", "session_options": {"x.b": "2"}}
    config = {"model": model, "runtime_profiles": [{"id": "small", "overlay": {"model": {"decoder": overlay}}}]}
    assert tools.calibrate.decoder_config(config, "small")["session_options"] == {"x.a": "1", "x.b": "2"}
    (tmp_path / "genai_config.json").write_text(json.dumps(config))
    texts = [rng.integers(0, 50, rows) for rows in (40, 7)]
    (tmp_path / "texts.jsonl").write_text("\n".join(json.dumps({"tokens": t.tolist()}) for t in texts))
    tokenizers = types.SimpleNamespace(from_pretrained=lambda path: None)
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoTokenizer=tokenizers))

    def calibrate(profile):
        out = tmp_path / "out" / "statistics.npz"
        tools.calibrate.calibrate_package(tmp_path, tmp_path / "texts.jsonl", out, profile=profile, device="cpu")
        return tools.rounding.InputMoments(out)

    ngrams = tools.calibrate.NgramTable(tmp_path / "ple_table.txt")
    x = np.concatenate([table[t] + ngrams.embeddings(t) + 1 for t in texts]) @ projection
    head = np.random.default_rng(1).integers(0, 256, (16, 2, 32), dtype=np.uint8)
    got = calibrate("small").matrix("lm_head.weight_t", head, head[..., 0].astype(np.uint16))
    np.testing.assert_allclose(got, x.T @ x / 47, rtol=1e-4, atol=np.abs(got).max() * 1e-5)

    with pytest.raises(FileNotFoundError, match="large.onnx"):
        calibrate(None)
    with pytest.raises(ValueError, match="no runtime profile tiny, only small"):
        calibrate("tiny")


def test_the_session_finds_the_files_of_the_package(tools, tmp_path):
    class Options(dict):
        register_custom_ops_library = lambda self, path: self.setdefault("libraries", []).append(path)  # noqa: E731
        add_session_config_entry = dict.__setitem__

    fake_ort = types.SimpleNamespace(
        SessionOptions=Options,
        GraphOptimizationLevel=types.SimpleNamespace(ORT_DISABLE_ALL=0),
        InferenceSession=lambda model, options=None, sess_options=None, providers=None: options or sess_options,
    )
    pkg = tmp_path / "pkg"
    (pkg / "decoder").mkdir(parents=True)
    (pkg / "ops.dll").touch()
    (pkg / "expert-profile.bin").write_bytes(b"STRP")
    extra_dir = tmp_path / "extra_ops"
    extra_dir.mkdir()
    (extra_dir / "ext.dll").touch()
    outside = tmp_path / "outside.dll"
    outside.touch()

    target = pkg / "decoder" / "model.onnx"
    decoder_dir = str(pkg / "decoder")
    options = {
        "custom_ops_library": "ops.dll",
        "session.moe.offload.mode": "required",
        "session.moe.offload.popularity_file": "expert-profile.bin",
        "ep.cuda.x": 1,
    }

    def session(opts, **kwargs):
        return dict(tools.calibrate.create_session(fake_ort, pkg, target, onnx.ModelProto(), opts, "cuda", **kwargs))

    folder = {"session.model_external_initializers_file_folder_path": decoder_dir}
    assert session({}) == folder

    # Offload files resolve from package root while ONNX weights stay relative to the nested decoder folder.
    offload_only = {k: v for k, v in options.items() if k != "custom_ops_library"}
    assert session(offload_only) == {
        **folder,
        "ep.cuda.x": "1",
        "session.moe.offload.mode": "required",
        "session.moe.offload.source_root": str(pkg),
        "session.moe.offload.popularity_file": str((pkg / "expert-profile.bin").resolve()),
    }

    # Package metadata alone cannot load a custom-op library without explicit permission.
    with pytest.raises(PermissionError, match="not loaded from package metadata alone"):
        session(options)

    # With --trust-custom-ops, libraries inside the package directory are allowed.
    assert session(options, allow_custom_ops=True) == {
        **folder,
        "libraries": [str((pkg / "ops.dll").resolve())],
        "ep.cuda.x": "1",
        "session.moe.offload.mode": "required",
        "session.moe.offload.source_root": str(pkg),
        "session.moe.offload.popularity_file": str((pkg / "expert-profile.bin").resolve()),
    }

    # Traversal, absolute paths outside allowed dirs, and missing files are rejected (all checked before registration).
    with pytest.raises(ValueError, match="path traversal"):
        session({"custom_ops_libraries": ["ops.dll", "../outside.dll"]}, allow_custom_ops=True)
    with pytest.raises(ValueError, match="not within an allowed directory"):
        session({"custom_ops_library": str(outside)}, allow_custom_ops=True)
    with pytest.raises(FileNotFoundError, match="was not found in any allowed directory"):
        session({"custom_ops_libraries": ["missing.dll"]}, allow_custom_ops=True)

    # Extra trusted directories require explicit permission via trusted_dirs.
    with pytest.raises(ValueError, match="not within an allowed directory"):
        session({"custom_ops_library": str(extra_dir / "ext.dll")}, allow_custom_ops=True)
    assert session({"custom_ops_library": "ext.dll"}, trusted_dirs=[extra_dir])["libraries"] == [
        str((extra_dir / "ext.dll").resolve())
    ]

    # Symlinks inside the package pointing outside allowed directories are also rejected.
    link = pkg / "escaped.dll"
    try:
        link.symlink_to(outside)
    except OSError:
        link = None
    if link is not None:
        with pytest.raises(ValueError, match="not within an allowed directory"):
            session({"custom_ops_library": "escaped.dll"}, allow_custom_ops=True)

    # The embedding session enforces the exact same permission and trusted-path checks.
    onnx.save(_model(onnx.helper.make_graph([], "e", [], [])), pkg / "embed.onnx")
    (pkg / "genai_config.json").write_text(
        json.dumps(
            {
                "model": {
                    "embedding": {
                        "filename": "embed.onnx",
                        "session_options": {"custom_ops_library": "ops.dll"},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(PermissionError, match="embedding session configures custom-op libraries"):
        tools.calibrate.create_embedding_session(fake_ort, pkg, allow_custom_ops=False)
    embed_opts, _, _ = tools.calibrate.create_embedding_session(fake_ort, pkg, allow_custom_ops=True)
    assert embed_opts["libraries"] == [str((pkg / "ops.dll").resolve())]

    (pkg / "genai_config.json").write_text(
        json.dumps(
            {
                "model": {
                    "embedding": {
                        "filename": "embed.onnx",
                        "session_options": {"custom_ops_library": str(extra_dir / "ext.dll")},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not within an allowed directory"):
        tools.calibrate.create_embedding_session(fake_ort, pkg, allow_custom_ops=True)
    embed_extra, _, _ = tools.calibrate.create_embedding_session(
        fake_ort, pkg, allow_custom_ops=False, trusted_dirs=[extra_dir]
    )
    assert embed_extra["libraries"] == [str((extra_dir / "ext.dll").resolve())]


def _decode_fp8(codes):
    exponent, mantissa = (codes >> 3) & 15, codes & 7
    values = np.where(exponent == 0, mantissa / 512, (1 + mantissa / 8) * 2.0 ** (exponent.astype(np.int32) - 7))
    return np.where(codes >> 7, -values, values)


def _ngram_table(directory, name, rows, rng):
    """Writes a table of `rows` rows in two files. Returns its values."""
    if name in ("fp8", "int8"):
        codes = rng.integers(0, 255, (rows, 32), dtype=np.uint8)
        codes[(codes & 127) == 127] = 0  # the NaN codes of FP8
        scale, values = (0.25, _decode_fp8(codes)) if name == "fp8" else (-0.5, codes.view(np.int8) * 2.0)
        data, values = codes, values * 0.25
    else:
        scale, scales = None, (rng.integers(1, 100, rows) / 64).astype(np.float16)
        codes = rng.integers(0, 256, (rows, 16 if name == "iq4_nl" else 32), dtype=np.uint8)
        data = np.concatenate([scales[:, None].view(np.uint8), codes], axis=1)
        levels = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113])
        values = levels[np.concatenate([codes % 16, codes // 16], axis=1)] if name == "iq4_nl" else codes.view(np.int8)
        values = values * scales[:, None].astype(np.float64)
    split = rows // 3
    (directory / "a.data").write_bytes(b"\0" * 64 + data[:split].tobytes())
    (directory / "b.data").write_bytes(data[split:].tobytes())
    lines = ["n_heads 4", "head_dim 32", "heads_per_ngram 2", "eos 9", f"mult {2**62 + 12345} {2**61 + 77} 1000003 5"]
    lines += ["vocab 11 13 17 19", "offset 0 11 24 41", f"shard a.data 64 {split}", f"shard b.data 0 {rows - split}"]
    lines += [f"format {name}"] if scale is None else [f"scale {scale}"]
    (directory / "ple_table.txt").write_text("\n".join(["qwen4_ple_table 1", *lines]) + "\n")
    return values


@pytest.mark.parametrize("name", ["fp8", "int8", "iq4_nl", "q8_0"])
def test_ngram_embeddings_are_those_of_the_engine(tools, tmp_path, name):
    rng = np.random.default_rng(0)
    values = _ngram_table(tmp_path, name, 60, rng)
    tokens = rng.integers(10, 250000, 40)
    tokens[[10, 20, 21]] = 9  # EOS: the tokens before it do not count afterwards
    got = tools.calibrate.NgramTable(tmp_path / "ple_table.txt").embeddings(tokens)
    assert got.shape == (40, 4 * 32) and got.dtype == np.float32

    def product(token, multiplier):
        return int(token) * multiplier % 2**64

    history, negative = [9, 9, *tokens], 0
    for i in range(40):
        for head, (size, offset) in enumerate(zip((11, 13, 17, 19), (0, 11, 24, 41), strict=True)):
            mixed = product(history[i + 2], 2**62 + 12345) ^ product(history[i + 1], 2**61 + 77)
            mixed ^= product(9 if history[i + 1] == 9 else history[i], 1000003) if head >= 2 else 0
            negative += mixed >= 2**63
            row = (mixed - 2**64 if mixed >= 2**63 else mixed) % size + offset
            np.testing.assert_allclose(got[i, head * 32 : (head + 1) * 32], values[row], rtol=1e-6)
    assert negative


def test_texts_are_chats_plain_text_or_tokens(tools, tmp_path):
    tokenizer = types.SimpleNamespace(
        encode=lambda text, add_special_tokens: [ord(c) for c in text],
        apply_chat_template=lambda messages, tokenize: "".join(m["content"] for m in messages),
    )
    path = tmp_path / "texts.jsonl"
    chat = [{"role": "user", "content": "ab"}, {"role": "assistant", "content": "cdef"}]
    # U+2028 ends a line of text, but not one of the file.
    lines = [{"messages": chat}, {"text": "x\u2028y"}, {"tokens": [1, 2, 3, 4, 5, 6, 7]}, {"text": ""}]
    path.write_text("\n".join(json.dumps(line, ensure_ascii=False) for line in lines) + "\n\n", encoding="utf-8")
    texts = tools.calibrate.read_texts(path, tokenizer, 5)
    assert [t.tolist() for t in texts] == [[ord(c) for c in "abcde"], [ord("x"), 0x2028, ord("y")], [1, 2, 3, 4, 5]]
    for line in ('{"prompt": "b"}', "plain text"):
        path.write_text(f'{{"text": "a"}}\n{line}\n', encoding="utf-8")
        with pytest.raises(ValueError, match="line 2 of"):
            tools.calibrate.read_texts(path, tokenizer, 5)
    path.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="has no texts"):
        tools.calibrate.read_texts(path, tokenizer, 5)


def test_calibration_validates_package_paths_and_file_ranges(tools, tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    pkg = tmp_path / "pkg"
    (pkg / "decoder").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_onnx = outside / "outside.onnx"
    outside_data = outside / "outside.data"
    outside_data.write_bytes(b"\x00" * 4096)
    table, projection = (rng.standard_normal(shape, dtype=np.float32) for shape in ((16, 128), (128, 64)))
    onnx.save(_target_graph(table, projection, "inputs_embeds"), outside_onnx)
    target_path = pkg / "decoder" / "model.onnx"
    onnx.save(_target_graph(table, projection, "inputs_embeds"), target_path)
    embed_path = pkg / "embed.onnx"
    gather = onnx.helper.make_node("Gather", ["table", "ids"], ["embeddings"])
    ids, embeddings = _tensor("ids", INT64, ["tokens"]), _tensor("embeddings", FLOAT, ["tokens", 128])
    onnx.save(
        _model(
            onnx.helper.make_graph(
                [gather], "e", [ids], [embeddings], [onnx.numpy_helper.from_array(table, "table")]
            )
        ),
        embed_path,
    )
    _ngram_table(pkg, "int8", 60, rng)
    texts = outside / "texts.jsonl"
    texts.write_text(json.dumps({"tokens": [1, 2, 3, 4]}) + "\n", encoding="utf-8")
    out = outside / "stats.npz"
    tokenizers = types.SimpleNamespace(from_pretrained=lambda path: None)
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoTokenizer=tokenizers))

    base_cfg = {
        "model": {
            "decoder": {"filename": "decoder/model.onnx"},
            "embedding": {
                "filename": "embed.onnx",
                "inputs": {"input_ids": "ids"},
                "outputs": {"embeddings": "embeddings"},
            },
            "qwen4_graph": {"ple_table": "ple_table.txt"},
        }
    }

    def write_cfg(cfg):
        (pkg / "genai_config.json").write_text(json.dumps(cfg), encoding="utf-8")

    # Caller-supplied --texts and --out outside the package remain allowed.
    write_cfg(base_cfg)
    tools.calibrate.calibrate_package(pkg, texts, out, device="cpu")
    assert out.is_file()

    # Metadata paths that escape the package (relative traversal or absolute paths) are rejected.
    for section, key, bad in (
        ("decoder", "filename", "../outside/outside.onnx"),
        ("decoder", "filename", str(outside_onnx)),
        ("embedding", "filename", "../outside/outside.onnx"),
        ("embedding", "filename", str(outside_onnx)),
        ("qwen4_graph", "ple_table", "../outside/ple_table.txt"),
    ):
        cfg = json.loads(json.dumps(base_cfg))
        cfg["model"][section][key] = bad
        write_cfg(cfg)
        with pytest.raises(ValueError, match="package-relative path"):
            tools.calibrate.calibrate_package(pkg, texts, out, device="cpu")

    # Symlinks inside the package pointing outside are rejected for decoder, embedding, external data, and shards.
    def make_symlink(link: Path, dst: Path) -> bool:
        try:
            link.symlink_to(dst)
        except OSError:
            return False
        return True

    write_cfg(base_cfg)
    escaped_dec = pkg / "escaped_decoder.onnx"
    if make_symlink(escaped_dec, outside_onnx):
        cfg = json.loads(json.dumps(base_cfg))
        cfg["model"]["decoder"]["filename"] = "escaped_decoder.onnx"
        write_cfg(cfg)
        with pytest.raises(ValueError, match="must resolve inside"):
            tools.calibrate.calibrate_package(pkg, texts, out, device="cpu")
        escaped_dec.unlink()

    escaped_emb = pkg / "escaped_embed.onnx"
    if make_symlink(escaped_emb, outside_onnx):
        cfg = json.loads(json.dumps(base_cfg))
        cfg["model"]["embedding"]["filename"] = "escaped_embed.onnx"
        write_cfg(cfg)
        with pytest.raises(ValueError, match="must resolve inside"):
            tools.calibrate.calibrate_package(pkg, texts, out, device="cpu")
        escaped_emb.unlink()

    # External tensor files: escaping path, negative offset/length, truncated range, and omitted length past EOF.
    def external_target(location, offset=0, length=None, dims=(16, 2, 32)):
        model = _target_graph(table, projection, "inputs_embeds")
        tensor = next(t for t in model.graph.initializer if t.name == "lm_head.weight_t.qweight")
        tensor.ClearField("raw_data")
        del tensor.dims[:], tensor.external_data[:]
        tensor.data_location = onnx.TensorProto.EXTERNAL
        tensor.dims.extend(dims)
        items = [("location", location), ("offset", str(offset))]
        if length is not None:
            items.append(("length", str(length)))
        for k, v in items:
            entry = tensor.external_data.add()
            entry.key, entry.value = k, v
        return model

    (pkg / "decoder" / "weights.data").write_bytes(b"\x00" * 16)
    write_cfg(base_cfg)
    for model, match in (
        (external_target("../../outside/outside.data", 0, 16), "package-relative path"),
        (external_target("weights.data", -4, 16), "negative offset"),
        (external_target("weights.data", 0, -4), "negative length"),
        (external_target("weights.data", 8, 16), "exceeds"),
        (external_target("weights.data", 0, None, dims=(16, 2, 32)), "exceeds"),
    ):
        onnx.save(model, target_path)
        with pytest.raises(ValueError, match=match):
            tools.calibrate.calibrate_package(pkg, texts, out, device="cpu")
    onnx.save(_target_graph(table, projection, "inputs_embeds"), target_path)

    # N-gram shards: escaping path, negative offset, non-positive rows, and range exceeding shard file size.
    for shard_line, match in (
        ("shard ../outside/outside.data 0 10", "package-relative path"),
        ("shard a.data -1 10", "Invalid n-gram shard range"),
        ("shard a.data 0 0", "Invalid n-gram shard range"),
        ("shard b.data 0 99999", "exceeds"),
    ):
        ple = pkg / "ple_table.txt"
        ple.write_text(
            "\n".join(
                [
                    "qwen4_ple_table 1",
                    "n_heads 4",
                    "head_dim 32",
                    "heads_per_ngram 2",
                    "eos 9",
                    "mult 1 2 3 4",
                    "vocab 11 13 17 19",
                    "offset 0 11 24 41",
                    "scale -0.5",
                    shard_line,
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match=match):
            tools.calibrate.NgramTable(ple, package_root=pkg)
