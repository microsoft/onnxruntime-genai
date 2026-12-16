# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
import json
import sys
import tempfile
import unittest.mock
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
from onnx import TensorProto, helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen4 import build_package_exl3
from qwen4.build_package_exl3 import (
    FLASH_NEXT_ARCH,
    MUL1,
    QWEN4_35B_ARCH,
    ConsolidatedBlobWriter,
    Exl3Checkpoint,
    GraphRewriter,
    SmallWeights,
    apply_sampling_defaults,
    decode_exl3_trellis,
    exl3_type,
    fwht_blocks,
    infer_merged_proj_layers,
    moe_slab_row_bytes,
    parse_ple_assets,
    rewrite_pool,
    validate_checkpoint,
)


def _decode_reference(codes: np.ndarray, rate: float, k: int, n: int) -> np.ndarray:
    """Bit-by-bit EXL3 mul1 decoder, one tile and one weight at a time."""
    bits_per_tile = int(256 * rate)
    words = np.ascontiguousarray(codes).view(np.uint32).reshape(-1, bits_per_tile // 32)
    out = np.zeros((k, n), dtype=np.float32)
    inv = float(np.array(0x1EEE, dtype=np.uint16).view(np.float16))
    bias = float(np.array(0xC931, dtype=np.uint16).view(np.float16))
    for t, tile in enumerate(words):
        ring = [(int(w) >> (31 - b)) & 1 for w in tile for b in range(32)]
        end = 0
        for p in range(256):
            end += int(rate) + (1 if rate % 1 and p % 2 else 0)
            state = 0
            for i in range(16):
                state = (state << 1) | ring[(end - 16 + i) % bits_per_tile]
            product = (state * MUL1) & 0xFFFFFFFF
            byte_sum = sum((product >> s) & 0xFF for s in (0, 8, 16, 24))
            value = float(np.float16((1024 + byte_sum) * inv + bias))
            # Position p of a tile is element j of lane l in the m16n8k16 fragment order, with the fragment's
            # rows along n and its columns along k.
            lane, j = divmod(p, 8)
            tile_n = lane // 4 + 8 * ((j >> 2) & 1)
            tile_k = (lane % 4) * 2 + (j & 1) + 8 * ((j >> 1) & 1)
            tk, tn = divmod(t, n // 16)
            out[16 * tk + tile_k, 16 * tn + tile_n] = value
    return out


class Exl3ExporterHelpersTest(unittest.TestCase):
    def test_checkpoint_rejects_generated_blob_as_shard_name(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("config.json", "quantization_config.json"):
                (root / name).write_text("{}")
            shard = build_package_exl3.EXPERT_BLOB
            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": shard}}))
            with self.assertRaisesRegex(ValueError, "Invalid shard filename"):
                Exl3Checkpoint(root)

    def test_exl3_type(self):
        expected = {1: 111, 2: 112, 2.5: 122, 3: 113, 3.5: 123, 4: 114, 5: 115, 6: 116, 7: 117, 8: 118}
        for rate, type_id in expected.items():
            self.assertEqual(exl3_type(rate), type_id)
            if rate <= 6:
                self.assertEqual(exl3_type(rate, experts=True), type_id)
        for rate in (0, 1.5, 4.5, 9):
            with self.assertRaises(ValueError):
                exl3_type(rate)
        # MoEPacked does not implement the 7 and 8 bpw trellis.
        for rate in (7, 8):
            with self.assertRaises(ValueError):
                exl3_type(rate, experts=True)

    def test_apply_sampling_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            gen = Path(tmp) / "generation_config.json"
            gen.write_text(json.dumps({"do_sample": True, "temperature": 0.7, "top_k": 20, "top_p": 0.95}))
            config = {"search": {"do_sample": False, "top_k": 1, "temperature": 1.0, "max_length": 4096}}
            apply_sampling_defaults(config, Path(tmp))
            self.assertEqual(config["search"], {"do_sample": True, "top_k": 20, "temperature": 0.7, "top_p": 0.95,
                                                "max_length": 4096})
            gen.write_text(json.dumps({"do_sample": True, "temperature": 0.6}))
            config = {"search": {"do_sample": False, "top_k": 1, "top_p": 0.5, "temperature": 1.0}}
            apply_sampling_defaults(config, Path(tmp))
            self.assertEqual(config["search"], {"do_sample": True, "top_k": 50, "top_p": 1.0, "temperature": 0.6})
            gen.write_text(json.dumps({"do_sample": False}))
            with self.assertRaises(ValueError):
                apply_sampling_defaults(config, Path(tmp))

    def test_moe_slab_row_bytes(self):
        for rate in (2, 2.5, 3, 3.5, 4):
            for k, n in ((2560, 640), (640, 2560), (128, 128)):
                with self.subTest(rate=rate, k=k, n=n):
                    row = moe_slab_row_bytes(rate, k, n)
                    side = row - int(k * rate / 8)
                    self.assertEqual(n * row % 16, 0)
                    # The fp16 suh[k] and svh[n] fit in the side bytes of all n rows, with padding under 16 bytes.
                    self.assertGreaterEqual(n * side, 2 * k + 2 * n)
                    self.assertLess(n * (side - 1), 2 * k + 2 * n + 16)

    def test_fwht_blocks_is_orthonormal_involution(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(3, 256)).astype(np.float32)
        y = fwht_blocks(x)
        np.testing.assert_allclose(np.linalg.norm(y.reshape(-1, 128), axis=1),
                                   np.linalg.norm(x.reshape(-1, 128), axis=1), rtol=1e-5)
        np.testing.assert_allclose(fwht_blocks(y), x, atol=1e-5)
        np.testing.assert_allclose(fwht_blocks(np.eye(128, dtype=np.float32)[:1])[0], np.full(128, 128**-0.5),
                                   rtol=1e-6)

    def test_decode_matches_bit_reference(self):
        rng = np.random.default_rng(7)
        for rate in (2, 2.5, 3.5):
            with self.subTest(rate=rate):
                k, n = 32, 48
                codes = rng.integers(-32768, 32768, size=(k // 16, n // 16, int(16 * rate)), dtype=np.int16)
                np.testing.assert_array_equal(decode_exl3_trellis(codes, rate, k, n),
                                              _decode_reference(codes, rate, k, n))

    def test_dequant_applies_row_and_column_hadamards(self):
        rng = np.random.default_rng(42)
        w = rng.normal(size=(128, 256)).astype(np.float32)
        suh = rng.normal(size=128).astype(np.float32)
        svh = rng.normal(size=256).astype(np.float32)
        cp = SimpleNamespace(exl3=lambda _: (3.0, 128, 256), raw=lambda _: b"",
                             read=lambda name: suh if name.endswith(".suh") else svh)
        with unittest.mock.patch.object(build_package_exl3, "decode_exl3_trellis", return_value=w):
            got = Exl3Checkpoint.dequant(cp, "linear")
        h128 = fwht_blocks(np.eye(128, dtype=np.float32))
        h256 = fwht_blocks(np.eye(256, dtype=np.float32))
        expected = ((suh[:, None] * (h128 @ w)) @ h256) * svh[None, :]
        np.testing.assert_allclose(got, expected, rtol=2e-4, atol=2e-5)

    def test_small_weights_accept_bf16_and_f32_names(self):
        def fake_read(name):
            if name.endswith("in_proj_a.weight"):
                return np.full((2, 3), 1.0, dtype=np.float32)
            if name.endswith("in_proj_b.weight"):
                return np.full((2, 3), 2.0, dtype=np.float32)
            return np.arange(6, dtype=np.float32).reshape(2, 3)

        cp = SimpleNamespace(read=fake_read, dequant=lambda _: np.arange(6, dtype=np.float32).reshape(2, 3))
        weights = SmallWeights(cp, Path("."))
        for name in ("linear_attn.alpha.weight_t", "linear_attn.beta.weight_t", "self_attn.indexer_qk.weight_t"):
            plain = weights.value("model.layers.0." + name)
            self.assertIsNotNone(plain)
            np.testing.assert_array_equal(plain, weights.value("model.layers.0." + name + ".f32"))
            np.testing.assert_array_equal(plain, weights.value("model.layers.0." + name + ".bf16"))
        ab = weights.value("model.layers.0.linear_attn.ab_fused.weight_t.bf16")
        self.assertEqual(ab.shape, (3, 4))
        np.testing.assert_array_equal(ab[:, :2], np.full((3, 2), 2.0, dtype=np.float32))
        np.testing.assert_array_equal(ab[:, 2:], np.full((3, 2), 1.0, dtype=np.float32))
        v = weights.value("model.layers.3.self_attn.v.rc5_deq.fp16")
        self.assertIsNotNone(v)
        np.testing.assert_array_equal(v, np.arange(6, dtype=np.float32).reshape(2, 3))

    def test_validate_checkpoint_accepts_flash_next_and_qwen4_35b(self):
        for arch in (FLASH_NEXT_ARCH, QWEN4_35B_ARCH):
            cp = SimpleNamespace(config={"text_config": dict(arch),
                                         "quantization_config": {"quant_method": "exl3", "codebook": "mul1"}})
            self.assertEqual(validate_checkpoint(cp), arch)

    def test_infer_merged_proj_layers_and_linear_source_trellis(self):
        nodes = [
            helper.make_node("RouterGateUpProj", ["v_model.layers.0.mlp_hyper_connection.PreMix", "merged_proj.1.weight_t"],
                             ["r0", "s0"], domain="com.microsoft"),
            helper.make_node("RouterGateUpProj", ["v_model.layers.1.mlp_hyper_connection.PreMix", "merged_proj.4.weight_t"],
                             ["r1", "s1"], domain="com.microsoft"),
        ]
        model = helper.make_model(helper.make_graph(nodes, "g", [], []))
        self.assertEqual(infer_merged_proj_layers(model, 40), {1: 0, 4: 1})
        self.assertEqual(GraphRewriter._linear_source("lm_head.trellis"), "lm_head")
        self.assertEqual(
            GraphRewriter._linear_source("model.layers.3.self_attn.q_proj.trellis"),
            "model.language_model.layers.3.self_attn.q_proj",
        )
        self.assertEqual(
            GraphRewriter._linear_source("model.layers.1.ple.key_proj.trellis"),
            "model.language_model.layers.1.ple.key_proj",
        )

    def test_only_template_rotary_caches_may_reuse_small_blob(self):
        def model_with(name, loc="gguf_small_weights.data"):
            tensor = build_package_exl3.make_ext_init(name, loc, 0, 4, TensorProto.FLOAT, [1])
            return helper.make_model(helper.make_graph([helper.make_node("Identity", [name], ["y"])], "g", [], [], [tensor]))

        rewriter = GraphRewriter(SimpleNamespace(), None)
        for name in ("model.rotary_emb.cos_cache", "model.rotary_emb.sin_cache"):
            model = model_with(name)
            inits = rewriter.rewrite(model, target=True)
            self.assertEqual(inits[name].external_data[0].value, "gguf_small_weights.data")
        for loc in ("gguf_small_weights.data", "model.onnx.data"):
            with self.assertRaisesRegex(ValueError, "no checkpoint mapping"):
                rewriter.rewrite(model_with("model.layers.0.unknown", loc=loc), target=True)

    def test_replacing_inline_weights_clears_typed_payload(self):
        for dtype in (TensorProto.FLOAT, TensorProto.FLOAT16):
            with self.subTest(dtype=dtype):
                weight = helper.make_tensor("weight", dtype, [2], [1.0, 2.0])
                output = helper.make_tensor_value_info("y", dtype, [2])
                model = helper.make_model(
                    helper.make_graph([helper.make_node("Identity", ["weight"], ["y"])], "g", [], [output], [weight])
                )
                replacement = np.array([3.0, 4.0], dtype=np.float32)
                values = SimpleNamespace(value=lambda name: replacement, check=lambda name, value, tensor: value)
                GraphRewriter(SimpleNamespace(), None).rewrite(model, target=True, small_values=values)

                onnx.checker.check_model(model)
                np.testing.assert_array_equal(onnx.numpy_helper.to_array(model.graph.initializer[0]), replacement)

    def test_split_rewrite_copies_cache_from_consolidated_template(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base, out = root / "base", root / "out"
            base.mkdir()
            out.mkdir()
            expected = np.array([1.5, -2.0], dtype=np.float32)
            raw = expected.tobytes()
            (base / "model.onnx.data").write_bytes(b"padding!" + raw)
            cache = build_package_exl3.make_ext_init(
                "model.rotary_emb.cos_cache", "model.onnx.data", 8, len(raw), TensorProto.FLOAT, [2]
            )
            graph = helper.make_graph([helper.make_node("Identity", [cache.name], ["y"])], "g", [], [], [cache])
            model = helper.make_model(graph)
            writer = build_package_exl3.SmallWeightBlobWriter(out, build_package_exl3.SMALL_BLOB)
            try:
                GraphRewriter(SimpleNamespace(), writer, consolidate=False, base_pkg=base).rewrite(model, target=True)
            finally:
                writer.close()
            self.assertFalse((out / "model.onnx.data").exists())
            onnx.save(model, out / "model.onnx")
            actual = onnx.load(out / "model.onnx").graph.initializer[0]
            np.testing.assert_array_equal(onnx.numpy_helper.to_array(actual), expected)

    def test_consolidated_rewrite_copies_caches_and_rewrites_matmul_nbits_shared_down(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, out = root / "base", root / "out"
            base.mkdir()
            out.mkdir()
            cache_bytes = np.array([1.5, -2.0], dtype=np.float32).tobytes()
            (base / "model.onnx.data").write_bytes(cache_bytes)
            cache_t = build_package_exl3.make_ext_init(
                "model.rotary_emb.cos_cache", "model.onnx.data", 0, len(cache_bytes), TensorProto.FLOAT, [2]
            )
            qw_t = build_package_exl3.make_ext_init(
                "model.layers.0.mlp.shared_expert.down_proj.qweight", "model.onnx.data", 0, 4, TensorProto.UINT8, [1]
            )
            sc_t = build_package_exl3.make_ext_init(
                "model.layers.0.mlp.shared_expert.down_proj.scales", "model.onnx.data", 0, 4, TensorProto.BFLOAT16, [1]
            )
            nodes = [
                helper.make_node("Identity", ["model.rotary_emb.cos_cache"], ["c"]),
                helper.make_node(
                    "MatMulNBits",
                    ["x", qw_t.name, sc_t.name],
                    ["y"],
                    name="model/layers.0/mlp/shared_down/MatMulNBits",
                    domain="com.microsoft",
                    K=128,
                    N=128,
                    bits=8,
                    block_size=32,
                    weight_prepacked=1,
                ),
            ]
            model = helper.make_model(helper.make_graph(nodes, "g", [], [], [cache_t, qw_t, sc_t]))
            src = "model.language_model.layers.0.mlp.shared_expert.down_proj"
            trellis_raw = np.zeros(128 * 112, dtype=np.uint8)
            cp = SimpleNamespace(
                quant={"tensor_storage": {src: {"quant_format": "exl3", "bits_per_weight": 7}}},
                exl3=lambda s: (7.0, 128, 128),
                raw=lambda s: trellis_raw,
                read=lambda s: np.ones(128, dtype=np.float32),
            )
            writer = ConsolidatedBlobWriter(out, "model.onnx.data")
            try:
                rewriter = GraphRewriter(cp, writer, consolidate=True, base_pkg=base)
                inits = rewriter.rewrite(model, target=True)
            finally:
                writer.close()
            self.assertEqual(model.graph.node[1].op_type, "MatMulPacked")
            self.assertNotIn(qw_t.name, inits)
            self.assertIn(src + ".trellis", inits)
            self.assertEqual(
                {e.key: e.value for e in inits["model.rotary_emb.cos_cache"].external_data}["location"],
                "model.onnx.data",
            )
            self.assertEqual(rewriter.counts["exl3_7"], 1)

    def test_parse_ple_assets_and_rewrite_pool(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, out = root / "base", root / "out"
            base.mkdir()
            out.mkdir()
            (base / "ple_iq4_nl.data").write_bytes(b"0")
            (base / "ple_table.txt").write_text("qwen38_ple_table 1\nshard ple_iq4_nl.data 0 10\nshard ple_iq4_nl.data 16 10\n")
            self.assertEqual(parse_ple_assets(base), ["ple_iq4_nl.data"])

            (base / "weights_pool.txt").write_text(
                "qwen38_weights_pool 1\n"
                "host_pool 0 1 0 8 1 2 model.onnx.data\n"
                "pool 4 2 8 16 2 4 4 model.onnx.data cpu\n"
                "session target model.rotary_emb.cos_cache 0\n"
                "session target lm_head.trellis 4\n"
            )
            cos = build_package_exl3.make_ext_init("model.rotary_emb.cos_cache", "model.onnx.data", 65536, 8, TensorProto.FLOAT, [2])
            head = build_package_exl3.make_ext_init("lm_head.trellis", "model.onnx.data", 131072, 32, TensorProto.UINT8, [4, 8])
            rewrite_pool(base, out, {cos.name: cos, head.name: head}, lm_head=head)
            lines = (out / "weights_pool.txt").read_text().splitlines()
            self.assertEqual(lines[0], "qwen4_weights_pool 1")
            self.assertEqual(lines[1], "host_pool 0 1 65536 8 1 2 model.onnx.data")
            self.assertEqual(lines[2], "pool 4 2 131072 32 2 4 8 model.onnx.data cpu")

    def test_rejects_fp16_qsa_template_projections(self):
        for name in ("kv.weight_t", "qkv.weight_t", "o_proj.weight_t"):
            weight = "model.layers.3.self_attn." + name + ".fp16"
            model = helper.make_model(helper.make_graph([helper.make_node("MatMul", ["x", weight], ["y"])],
                                                         "g", [], []))
            with self.subTest(weight=weight), self.assertRaisesRegex(ValueError, "FP16 QSA template"):
                build_package_exl3.validate_template_projections(model)
        # Per-layer dequantized v.rc5_deq.fp16 is supported and regenerated from EXL3 v_proj.
        v_model = helper.make_model(
            helper.make_graph([helper.make_node("MatMul", ["x", "model.layers.3.self_attn.v.rc5_deq.fp16"], ["y"])],
                              "g", [], [])
        )
        build_package_exl3.validate_template_projections(v_model)

    def test_sampling_validation_does_not_replace_existing_package(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, base, out = root / "source", root / "base", root / "out"
            source.mkdir()
            base.mkdir()
            out.mkdir()
            sentinel = out / "keep"
            sentinel.write_text("unchanged")
            for name in ("dflash2.onnx", "embedding.onnx", "weights_pool.txt"):
                (base / name).write_bytes(b"")
            (base / "genai_config.json").write_text('{"model":{"eos_token_id":1}}')
            (base / "ple_table.txt").write_text("engram.gguf")
            (base / "engram.gguf").write_bytes(b"")
            onnx.save(helper.make_model(helper.make_graph([], "g", [], [])), base / "model.onnx")
            (source / "generation_config.json").write_text('{"do_sample":false}')
            cp = SimpleNamespace(config={}, shards=[])
            with unittest.mock.patch.object(build_package_exl3, "Exl3Checkpoint", return_value=cp), \
                 unittest.mock.patch.object(build_package_exl3, "validate_checkpoint", return_value=FLASH_NEXT_ARCH):
                with self.assertRaisesRegex(ValueError, "does not enable sampling"):
                    build_package_exl3.build(source, base, out, sampling=True)
                self.assertEqual(sentinel.read_text(), "unchanged")
                (base / "genai_config.json").write_text('{"model":{}}')
                cp.config["eos_token_id"] = 2
                with self.assertRaisesRegex(ValueError, "does not enable sampling"):
                    build_package_exl3.build(source, base, out, sampling=True)
                self.assertEqual(sentinel.read_text(), "unchanged")

    def test_unsupported_templates_do_not_replace_existing_package(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, base, out = root / "source", root / "base", root / "out"
            for d in (source, base, out):
                d.mkdir()
            sentinel = out / "keep"
            sentinel.write_text("unchanged")
            empty = helper.make_model(helper.make_graph([], "g", [], []))
            for name in ("dflash2.onnx", "embedding.onnx"):
                onnx.save(empty, base / name)
            for name in ("weights_pool.txt", "engram.gguf"):
                (base / name).write_bytes(b"")
            (base / "genai_config.json").write_text('{"model":{"eos_token_id":1}}')
            (base / "ple_table.txt").write_text("engram.gguf")
            # Missing referenced external data must fail before replacing out.
            onnx.save(empty, base / "model.onnx")
            cp = SimpleNamespace(config={}, shards=[])
            with unittest.mock.patch.object(build_package_exl3, "Exl3Checkpoint", return_value=cp), \
                 unittest.mock.patch.object(build_package_exl3, "validate_checkpoint", return_value=FLASH_NEXT_ARCH):
                with self.assertRaisesRegex(FileNotFoundError, "dflash2\\.onnx\\.data"):
                    build_package_exl3.build(source, base, out)
                self.assertEqual(sentinel.read_text(), "unchanged")
                (base / "dflash2.onnx.data").write_bytes(b"")
                (base / "attn_consts.data").write_bytes(b"")
                mixer = helper.make_node("GatedDeltaNetMixer", ["x"], ["y"], name="/model/layers.0/linear_attn/"
                                         "GatedDeltaNetMixer", domain="com.microsoft")
                onnx.save(helper.make_model(helper.make_graph([mixer], "g", [], [])), base / "model.onnx")
                with self.assertRaisesRegex(ValueError, "--gdn-mixer"):
                    build_package_exl3.build(source, base, out)
                self.assertEqual(sentinel.read_text(), "unchanged")
                (base / "genai_config.json").write_text(
                    '{"model":{"eos_token_id":1,"qwen4_graph":{"prefill":{"enabled":true}}}}'
                )
                with self.assertRaisesRegex(ValueError, "separate-prefill templates"):
                    build_package_exl3.build(source, base, out)
                self.assertEqual(sentinel.read_text(), "unchanged")

    def _write_minimal_template(self, base: Path, *, inline_embedding: bool) -> None:
        empty = helper.make_model(helper.make_graph([], "g", [], []))
        onnx.save(empty, base / "dflash2.onnx")
        for name in ("weights_pool.txt", "engram.gguf", "dflash2.onnx.data", "attn_consts.data"):
            (base / name).write_bytes(b"")
        (base / "genai_config.json").write_text('{"model":{"eos_token_id":1}}')
        (base / "ple_table.txt").write_text("engram.gguf")
        if inline_embedding:
            gather = helper.make_node("GatherPacked", ["model.embed_tokens.weight", "input_ids"], ["e"],
                                      domain="com.microsoft")
            onnx.save(helper.make_model(helper.make_graph([gather], "g", [], [])), base / "model.onnx")
        else:
            onnx.save(empty, base / "model.onnx")
            onnx.save(empty, base / "embedding.onnx")

    def test_rejects_unsafe_or_unexported_template_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, base, out = root / "source", root / "base", root / "out"
            for path in (source, base, out):
                path.mkdir()
            (out / "keep").write_text("unchanged")
            cp = SimpleNamespace(config={}, shards=[])
            arch = {**FLASH_NEXT_ARCH, "num_hidden_layers": 40}
            for name, content, error in (
                ("ple_table.txt", "shard ../engram.gguf 0 1", "PLE asset.*package-relative"),
                ("genai_config.json", '{"model":{"decoder":{"filename":"C:/model.onnx"}}}', "decoder.*package-relative"),
                ("genai_config.json", '{"model":{},"runtime_profiles":[{"overlay":{"model":{"decoder":'
                 '{"filename":"model_int8kv.onnx"}}}}]}', "references a decoder not exported"),
            ):
                self._write_minimal_template(base, inline_embedding=False)
                (base / name).write_text(content)
                with (
                    self.subTest(content=content),
                    unittest.mock.patch.object(build_package_exl3, "Exl3Checkpoint", return_value=cp),
                    unittest.mock.patch.object(build_package_exl3, "validate_checkpoint", return_value=arch),
                    self.assertRaisesRegex(ValueError, error),
                ):
                    build_package_exl3.build(source, base, out)
                self.assertEqual((out / "keep").read_text(), "unchanged")

    def test_rejects_sidecar_collision_without_truncating_template(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, base, out = root / "source", root / "base", root / "out"
            for path in (source, base, out):
                path.mkdir()
            self._write_minimal_template(base, inline_embedding=False)
            blob = base / "model.onnx.data"
            blob.write_bytes(b"original")
            weight = build_package_exl3.make_ext_init("retained", blob.name, 0, 8, TensorProto.UINT8, [8])
            onnx.save(helper.make_model(helper.make_graph([], "g", [], [], [weight])), base / "dflash2.onnx")
            with (
                unittest.mock.patch.object(build_package_exl3, "Exl3Checkpoint", return_value=SimpleNamespace(shards=[])),
                unittest.mock.patch.object(build_package_exl3, "validate_checkpoint", return_value=FLASH_NEXT_ARCH),
                self.assertRaisesRegex(ValueError, r"conflicts with generated package files: model\.onnx\.data"),
            ):
                build_package_exl3.build(source, base, out, consolidate_data_files=True)
            self.assertEqual(blob.read_bytes(), b"original")

    def test_failed_build_keeps_published_package(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, base, out = root / "source", root / "base", root / "out"
            for d in (source, base, out):
                d.mkdir()
            (out / "keep").write_text("unchanged")
            self._write_minimal_template(base, inline_embedding=False)

            def failing_write(stage, **_):
                (stage / "model.onnx").write_text("partial")
                raise RuntimeError("repack failed")

            def good_write(stage, **_):
                (stage / "model.onnx").write_text("new")
                return {"elapsed_seconds": 0, "weight_bytes": {"total": 0, "moe_bytes": 0}}

            cp = SimpleNamespace(config={}, shards=[])
            with unittest.mock.patch.object(build_package_exl3, "Exl3Checkpoint", return_value=cp), \
                 unittest.mock.patch.object(build_package_exl3, "validate_checkpoint", return_value=FLASH_NEXT_ARCH):
                with unittest.mock.patch.object(build_package_exl3, "_write_package", side_effect=failing_write), \
                     self.assertRaisesRegex(RuntimeError, "repack failed"):
                    build_package_exl3.build(source, base, out)
                self.assertEqual([p.name for p in out.iterdir()], ["keep"])
                self.assertEqual(sorted(p.name for p in root.iterdir()), ["base", "out", "source"])
                with unittest.mock.patch.object(build_package_exl3, "_write_package", side_effect=good_write):
                    build_package_exl3.build(source, base, out)
                self.assertEqual([p.name for p in out.iterdir()], ["model.onnx"])
                self.assertEqual(sorted(p.name for p in root.iterdir()), ["base", "out", "source"])

    def test_inline_embedding_template_without_embedding_onnx(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, base, out = root / "source", root / "base", root / "out"
            for d in (source, base):
                d.mkdir()
            self._write_minimal_template(base, inline_embedding=True)
            captured = {}

            def capture(stage, **kwargs):
                captured.update(kwargs)
                return {"elapsed_seconds": 0, "weight_bytes": {"total": 0, "moe_bytes": 0}}

            cp = SimpleNamespace(config={}, shards=[])
            with unittest.mock.patch.object(build_package_exl3, "Exl3Checkpoint", return_value=cp), \
                 unittest.mock.patch.object(build_package_exl3, "validate_checkpoint", return_value=FLASH_NEXT_ARCH), \
                 unittest.mock.patch.object(build_package_exl3, "_write_package", side_effect=capture):
                build_package_exl3.build(source, base, out)
                self.assertIsNone(captured["embedding"])
                self.assertFalse(captured["rewrite_embedding"])
                # Without an inline gather, a template that lacks embedding.onnx is rejected.
                onnx.save(helper.make_model(helper.make_graph([], "g", [], [])), base / "model.onnx")
                with self.assertRaisesRegex(FileNotFoundError, "inline GatherPacked"):
                    build_package_exl3.build(source, base, out)


if __name__ == "__main__":
    unittest.main()
