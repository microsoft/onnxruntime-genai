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
from qwen38_flash_next import build_package_exl3
from qwen38_flash_next.build_package_exl3 import (
    MUL1,
    Exl3Checkpoint,
    GraphRewriter,
    SmallWeights,
    apply_sampling_defaults,
    decode_exl3_trellis,
    exl3_type,
    fwht_blocks,
    moe_slab_row_bytes,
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
        cp = SimpleNamespace(read=lambda _: np.arange(6, dtype=np.float32).reshape(2, 3),
                             dequant=lambda _: np.arange(6, dtype=np.float32).reshape(2, 3))
        weights = SmallWeights(cp, Path("."))
        for name in ("linear_attn.alpha.weight_t", "linear_attn.beta.weight_t", "self_attn.indexer_qk.weight_t"):
            plain = weights.value("model.layers.0." + name)
            self.assertIsNotNone(plain)
            np.testing.assert_array_equal(plain, weights.value("model.layers.0." + name + ".f32"))

    def test_only_template_rotary_caches_may_reuse_small_blob(self):
        def model_with(name):
            tensor = build_package_exl3.make_ext_init(name, "gguf_small_weights.data", 0, 4, TensorProto.FLOAT, [1])
            return helper.make_model(helper.make_graph([helper.make_node("Identity", [name], ["y"])], "g", [], [], [tensor]))

        rewriter = GraphRewriter(SimpleNamespace(), None)
        for name in ("model.rotary_emb.cos_cache", "model.rotary_emb.sin_cache"):
            model = model_with(name)
            inits = rewriter.rewrite(model, target=True)
            self.assertEqual(inits[name].external_data[0].value, "gguf_small_weights.data")
        with self.assertRaisesRegex(ValueError, "no checkpoint mapping"):
            rewriter.rewrite(model_with("model.layers.0.unknown"), target=True)

    def test_rejects_fp16_qsa_template_projections(self):
        for name in ("v.rc5_deq", "kv.weight_t", "qkv.weight_t", "o_proj.weight_t"):
            weight = "model.layers.3.self_attn." + name + ".fp16"
            model = helper.make_model(helper.make_graph([helper.make_node("MatMul", ["x", weight], ["y"])],
                                                         "g", [], []))
            with self.subTest(weight=weight), self.assertRaisesRegex(ValueError, "FP16 QSA template"):
                build_package_exl3.validate_template_projections(model)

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
                 unittest.mock.patch.object(build_package_exl3, "validate_checkpoint"):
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
            for name in ("dflash2.onnx", "embedding.onnx", "weights_pool.txt", "engram.gguf", "dflash2.onnx.data"):
                (base / name).write_bytes(b"")
            (base / "genai_config.json").write_text('{"model":{"eos_token_id":1}}')
            (base / "ple_table.txt").write_text("engram.gguf")
            # A --consolidate-data-files template has model.onnx.data instead of attn_consts.data.
            onnx.save(helper.make_model(helper.make_graph([], "g", [], [])), base / "model.onnx")
            cp = SimpleNamespace(config={}, shards=[])
            with unittest.mock.patch.object(build_package_exl3, "Exl3Checkpoint", return_value=cp), \
                 unittest.mock.patch.object(build_package_exl3, "validate_checkpoint"):
                with self.assertRaisesRegex(FileNotFoundError, "attn_consts.data.*consolidate-data-files"):
                    build_package_exl3.build(source, base, out)
                self.assertEqual(sentinel.read_text(), "unchanged")
                (base / "attn_consts.data").write_bytes(b"")
                mixer = helper.make_node("GatedDeltaNetMixer", ["x"], ["y"], name="/model/layers.0/linear_attn/"
                                         "GatedDeltaNetMixer", domain="com.microsoft")
                onnx.save(helper.make_model(helper.make_graph([mixer], "g", [], [])), base / "model.onnx")
                with self.assertRaisesRegex(ValueError, "--gdn-mixer"):
                    build_package_exl3.build(source, base, out)
                self.assertEqual(sentinel.read_text(), "unchanged")


if __name__ == "__main__":
    unittest.main()
