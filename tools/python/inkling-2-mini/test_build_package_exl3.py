# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import json
import sys
import tempfile
import unittest.mock
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import torch
from onnx import TensorProto
from safetensors.torch import save_file

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import build_package_exl3  # noqa: E402
from build_package_exl3 import (
    ARTIFACTS,
    artifact_provenance,
    build_dflash2_onnx,
    copy_kv_scales,
    exl3_type,
    kv_scale_initializers,
    main,
    make_ext_init,
    moe_slab_row_bytes,
    reuse_artifact,
    write_provenance,
)
from build_package_gguf import link_or_copy_file
from dflash2_package_common import DEFAULT_ROPE_MAX_POS, build_runtime_profiles


class TestInklingExl3Dflash2Export(unittest.TestCase):
    def test_exl3_type_and_slab_row_bytes(self) -> None:
        self.assertEqual(exl3_type(2.5, experts=True), 122)
        self.assertEqual(exl3_type(3.0, experts=True), 113)
        self.assertEqual(exl3_type(3.5, experts=True), 123)
        self.assertEqual(exl3_type(4.0, experts=True), 114)
        self.assertEqual(exl3_type(7.0, experts=False), 117)
        self.assertEqual(exl3_type(8.0, experts=False), 118)
        with self.assertRaises(ValueError):
            exl3_type(7.0, experts=True)
        with self.assertRaises(ValueError):
            exl3_type(4.5, experts=False)

        for rate in (2.5, 3.0, 3.5, 4.0):
            for k, n in ((2304, 1152), (1152, 2304)):
                rb = moe_slab_row_bytes(rate, k, n)
                self.assertEqual((n * rb) % 16, 0)
                self.assertGreaterEqual(n * rb, int(n * k * rate / 8) + 2 * (k + n))

    def test_runtime_profiles_select_int8_offload_vs_fp16(self) -> None:
        profiles = build_runtime_profiles(expert_bytes_total=10 * (1024**3))
        by_id = {p["id"]: p for p in profiles}

        # Limited discrete GPUs (12/16/24 GB) select INT8 KV + elastic MoE offload @ 256K
        for pid in (
            "gpu-12g-256k-int8kv-offload",
            "gpu-16g-256k-int8kv-offload",
            "gpu-24g-256k-int8kv-offload",
        ):
            ov = by_id[pid]["overlay"]
            self.assertEqual(ov["model"]["decoder"]["filename"], "model_int8kv.onnx")
            self.assertEqual(ov["model"]["decoder"]["session_options"]["session.moe.offload.mode"], "required")
            self.assertEqual(ov["engine"]["dynamic_batching"]["num_blocks"], 1410)

        # Higher-VRAM GPUs (32+ GB) select FP16 KV without offload @ 256K
        for pid in ("gpu-32g-256k-fp16kv", "gpu-48g-plus-256k-fp16kv", "integrated-gpu-32g-plus-256k-fp16kv"):
            ov = by_id[pid]["overlay"]
            self.assertEqual(ov["model"]["decoder"]["filename"], "model.onnx")
            self.assertNotIn("session_options", ov["model"]["decoder"])
            self.assertEqual(ov["engine"]["dynamic_batching"]["num_blocks"], 1410)

        # Elastic reclaim scales with MoE footprint
        p_small = {p["id"]: p for p in build_runtime_profiles(8 * (1024**3))}
        p_mid = {p["id"]: p for p in build_runtime_profiles(11 * (1024**3))}
        p_large = {p["id"]: p for p in build_runtime_profiles(14 * (1024**3))}
        r_small = int(
            p_small["gpu-24g-256k-int8kv-offload"]["overlay"]["model"]["decoder"]["session_options"][
                "session.moe.offload.elastic_reclaim_bytes"
            ]
        )
        r_mid = int(
            p_mid["gpu-24g-256k-int8kv-offload"]["overlay"]["model"]["decoder"]["session_options"][
                "session.moe.offload.elastic_reclaim_bytes"
            ]
        )
        r_large = int(
            p_large["gpu-24g-256k-int8kv-offload"]["overlay"]["model"]["decoder"]["session_options"][
                "session.moe.offload.elastic_reclaim_bytes"
            ]
        )
        self.assertLess(r_small, r_mid)
        self.assertLess(r_mid, r_large)

    def test_runtime_profiles_cover_small_devices_and_low_vram_cuda_graph(self) -> None:
        by_id = {p["id"]: p for p in build_runtime_profiles(10 * (1024**3))}
        # Smaller devices take the smallest offload profiles instead of the FP16, fully resident base config.
        self.assertEqual(by_id["gpu-12g-256k-int8kv-offload"]["eligibility"]["minimum_total_device_memory_bytes"], 1)
        self.assertEqual(
            by_id["integrated-gpu-16g-to-24g-256k-int8kv-offload"]["eligibility"]["minimum_free_device_memory_bytes"], 1
        )

        low_vram = (
            "gpu-12g-256k-int8kv-offload",
            "gpu-16g-256k-int8kv-offload",
            "integrated-gpu-16g-to-24g-256k-int8kv-offload",
        )
        for pid in low_vram:
            sopts = by_id[pid]["overlay"]["model"]["decoder"]["session_options"]
            self.assertEqual(sopts["ep.cuda.enable_cuda_graph"], "0")
        for pid in ("gpu-24g-256k-int8kv-offload", "integrated-gpu-24g-to-32g-256k-int8kv-offload"):
            self.assertNotIn("ep.cuda.enable_cuda_graph", by_id[pid]["overlay"]["model"]["decoder"]["session_options"])

        hybrid = {p["id"]: p for p in build_runtime_profiles(10 * (1024**3), low_vram_cuda_graph=True)}
        for pid in low_vram:
            self.assertNotIn("ep.cuda.enable_cuda_graph", hybrid[pid]["overlay"]["model"]["decoder"]["session_options"])

    def test_cli_requires_kv_scales_and_rejects_output_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            exl3_dir, dflash2_dir = root / "exl3", root / "dflash2"
            exl3_dir.mkdir()
            dflash2_dir.mkdir()
            common = ["build_package_exl3.py", "--exl3-dir", str(exl3_dir), "--dflash2-dir", str(dflash2_dir)]
            with (
                unittest.mock.patch.object(sys, "argv", [*common, "--output", str(root / "out")]),
                unittest.mock.patch("sys.stderr"),
                self.assertRaises(SystemExit),
            ):
                main()
            scales = root / "kv_scales_int8_per_channel.json"
            scales.write_text("{}", encoding="utf-8")
            with (
                unittest.mock.patch.object(sys, "argv", [*common, "--output", str(exl3_dir), "--kv-scales", str(scales)]),
                self.assertRaisesRegex(ValueError, "overlaps an input directory"),
            ):
                main()

    def test_kv_scales_must_be_finite_and_positive(self) -> None:
        good = [[0.5] * 8 for _ in range(48)]
        inits = kv_scale_initializers({"scales": {"k_scales": good, "v_scales": good}}, 2, 4)
        self.assertEqual(list(inits["visit.47.v_scale"].dims), [2, 1, 4])
        for bad_value in (float("nan"), float("inf"), 0.0, -1.0):
            bad = [row[:] for row in good]
            bad[3][5] = bad_value
            with self.subTest(value=bad_value), self.assertRaisesRegex(ValueError, "non-finite or non-positive"):
                kv_scale_initializers({"scales": {"k_scales": good, "v_scales": bad}}, 2, 4)

    def _published_package(self, root: Path) -> tuple[list[str], Path]:
        exl3_dir, dflash2_dir, out = root / "exl3", root / "dflash2", root / "out"
        for d in (exl3_dir, dflash2_dir, out):
            d.mkdir()
        (out / "package_manifest.json").write_text('{"format": "inkling2_exl3_dflash2"}', encoding="utf-8")
        (out / "model.onnx").write_text("published", encoding="utf-8")
        args = ["--exl3-dir", str(exl3_dir), "--dflash2-dir", str(dflash2_dir), "--output", str(out)]
        return args, out

    def _fake_checkpoint(self, root: Path) -> SimpleNamespace:
        return SimpleNamespace(
            directory=root / "exl3",
            config={
                "text_config": {"num_key_value_heads": 2, "head_dim": 4},
                "quantization_config": {"quant_method": "exl3", "codebook": "mul1"},
            },
            close=lambda: None,
        )

    def test_bad_kv_scales_are_rejected_before_the_output_changes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            args, out = self._published_package(root)
            scales = root / "kv_scales_int8_per_channel.json"
            export = unittest.mock.MagicMock()
            with (
                unittest.mock.patch.object(build_package_exl3, "Exl3Checkpoint", return_value=self._fake_checkpoint(root)),
                unittest.mock.patch.object(build_package_exl3, "checkpoint_fingerprint", return_value="fp"),
                unittest.mock.patch.object(build_package_exl3, "_export_contents", export),
            ):
                for content, error in (
                    ("{not json", "Cannot read INT8 KV scales"),
                    ('{"k_scales": []}', "expected"),
                    (json.dumps({"scales": {"k_scales": [[1.0] * 8] * 47, "v_scales": [[1.0] * 8] * 47}}), "Expected 48"),
                    (json.dumps({"scales": {"k_scales": [[1.0] * 8] * 48, "v_scales": [[0.0] * 8] * 48}}), "non-positive"),
                ):
                    scales.write_text(content, encoding="utf-8")
                    with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                        main([*args, "--kv-scales", str(scales)])
                    self.assertEqual((out / "model.onnx").read_text(encoding="utf-8"), "published")
                    self.assertEqual(sorted(p.name for p in root.iterdir()), ["dflash2", "exl3", scales.name, "out"])
            export.assert_not_called()

    def test_failed_export_keeps_the_published_package(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            args, out = self._published_package(root)
            scales = root / "kv_scales_int8_per_channel.json"
            scales.write_text(json.dumps({"scales": {"k_scales": [[1.0] * 8] * 48, "v_scales": [[1.0] * 8] * 48}}))

            def failing_export(_args, _cp, _tcfg, _qc, stage, *_):
                (stage / "model.onnx").write_text("partial", encoding="utf-8")
                raise RuntimeError("drafter failed")

            def good_export(_args, _cp, _tcfg, _qc, stage, *_):
                (stage / "package_manifest.json").write_text('{"format": "inkling2_exl3_dflash2"}', encoding="utf-8")
                (stage / "model.onnx").write_text("new", encoding="utf-8")

            with (
                unittest.mock.patch.object(build_package_exl3, "Exl3Checkpoint", return_value=self._fake_checkpoint(root)),
                unittest.mock.patch.object(build_package_exl3, "checkpoint_fingerprint", return_value="fp"),
            ):
                with (
                    unittest.mock.patch.object(build_package_exl3, "_export_contents", side_effect=failing_export),
                    self.assertRaisesRegex(RuntimeError, "drafter failed"),
                ):
                    main([*args, "--kv-scales", str(scales)])
                self.assertEqual((out / "model.onnx").read_text(encoding="utf-8"), "published")
                self.assertEqual(sorted(p.name for p in root.iterdir()), ["dflash2", "exl3", scales.name, "out"])
                with unittest.mock.patch.object(build_package_exl3, "_export_contents", side_effect=good_export):
                    main([*args, "--kv-scales", str(scales)])
                self.assertEqual((out / "model.onnx").read_text(encoding="utf-8"), "new")
                self.assertEqual(sorted(p.name for p in root.iterdir()), ["dflash2", "exl3", scales.name, "out"])

    def test_reused_artifacts_must_come_from_the_same_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            previous, stage = Path(td) / "previous", Path(td) / "stage"
            previous.mkdir()
            stage.mkdir()
            files, provenance_file = ARTIFACTS["experts"]
            for name in files:
                (previous / name).write_text(name, encoding="utf-8")
            # Artifacts without recorded provenance are regenerated.
            self.assertFalse(reuse_artifact(previous, stage, "experts", artifact_provenance("experts", "a")))
            write_provenance(previous, provenance_file, artifact_provenance("experts", "a"))
            self.assertFalse(reuse_artifact(previous, stage, "experts", artifact_provenance("experts", "b")))
            self.assertFalse(reuse_artifact(previous, stage, "experts", artifact_provenance("experts", None)))
            self.assertEqual(list(stage.iterdir()), [])
            self.assertTrue(reuse_artifact(previous, stage, "experts", artifact_provenance("experts", "a")))
            self.assertEqual(sorted(p.name for p in stage.iterdir()), sorted([*files, provenance_file]))

    def test_same_file_link_and_kv_scales_copy_keep_source(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "kv_scales_int8_per_channel.json"
            src.write_text('{"scales": {}}', encoding="utf-8")
            link_or_copy_file(src, src)
            copy_kv_scales(src, Path(td))
            self.assertEqual(src.read_text(encoding="utf-8"), '{"scales": {}}')

    def _make_tiny_dflash2_checkpoint(self, root: Path) -> None:
        hidden, inter, heads, kv_heads, head_dim = 64, 128, 2, 1, 32
        rank, vocab = 16, 128
        cfg = {
            "hidden_size": hidden,
            "num_hidden_layers": 1,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "intermediate_size": inter,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
            "use_sliding_window": True,
            "sliding_window": 2048,
            "is_causal": False,
            "vocab_size": vocab,
            "dflash_config": {
                "block_size": 8,
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": rank,
                "selector_top_k": 4,
                "mask_token_id": 100,
                "target_layer_ids": [5, 23, 41, 48],
                "final_logit_softcapping": 30.0,
                "selector_softcap_mode": "after_correction",
            },
        }
        (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        tensors = {
            "fc.weight": torch.zeros(hidden, 4 * hidden, dtype=torch.bfloat16),
            "hidden_norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
            "norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
            "layers.0.input_layernorm.weight": torch.ones(hidden, dtype=torch.bfloat16),
            "layers.0.post_attention_layernorm.weight": torch.ones(hidden, dtype=torch.bfloat16),
            "layers.0.attention_conv.base_kernel": torch.zeros(2, 2, hidden, dtype=torch.bfloat16),
            "layers.0.attention_conv.kernel_projection.weight": torch.zeros(
                4 * (hidden // 16), hidden, dtype=torch.bfloat16
            ),
            "layers.0.mlp_conv.base_kernel": torch.zeros(2, 2, hidden, dtype=torch.bfloat16),
            "layers.0.mlp_conv.kernel_projection.weight": torch.zeros(4 * (hidden // 16), hidden, dtype=torch.bfloat16),
            "layers.0.self_attn.q_proj.weight": torch.zeros(heads * head_dim, hidden, dtype=torch.bfloat16),
            "layers.0.self_attn.k_proj.weight": torch.zeros(kv_heads * head_dim, hidden, dtype=torch.bfloat16),
            "layers.0.self_attn.v_proj.weight": torch.zeros(kv_heads * head_dim, hidden, dtype=torch.bfloat16),
            "layers.0.self_attn.o_proj.weight": torch.zeros(hidden, heads * head_dim, dtype=torch.bfloat16),
            "layers.0.self_attn.q_norm.weight": torch.ones(head_dim, dtype=torch.bfloat16),
            "layers.0.self_attn.k_norm.weight": torch.ones(head_dim, dtype=torch.bfloat16),
            "layers.0.mlp.gate_proj.weight": torch.zeros(inter, hidden, dtype=torch.bfloat16),
            "layers.0.mlp.up_proj.weight": torch.zeros(inter, hidden, dtype=torch.bfloat16),
            "layers.0.mlp.down_proj.weight": torch.zeros(hidden, inter, dtype=torch.bfloat16),
            "candidate_selector.hidden_projection.weight": torch.zeros(rank, hidden, dtype=torch.bfloat16),
            "candidate_selector.predecessor_codebook": torch.zeros(vocab, rank, dtype=torch.bfloat16),
            "candidate_selector.successor_codebook": torch.zeros(vocab, rank, dtype=torch.bfloat16),
        }
        save_file(tensors, str(root / "model.safetensors"))

    def test_build_dflash2_exl3_and_gguf_head_after_correction_softcap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dflash_dir = root / "dflash2"
            dflash_dir.mkdir()
            self._make_tiny_dflash2_checkpoint(dflash_dir)

            # 1. EXL3 shared head: emits Slice to valid_vocab_size + after_correction softcap + embed_norm
            out_exl3 = root / "out_exl3"
            out_exl3.mkdir()
            base_inits = {
                "lm_head.trellis": make_ext_init(
                    "lm_head.trellis", "m.safetensors", 0, 1024, TensorProto.UINT8, [128, 40]
                ),
                "lm_head.suh": make_ext_init("lm_head.suh", "s.data", 0, 256, TensorProto.FLOAT, [64]),
                "lm_head.svh": make_ext_init("lm_head.svh", "s.data", 256, 512, TensorProto.FLOAT, [128]),
            }
            build_dflash2_onnx(
                dflash_dir,
                base_inits,
                {"lm_head": (5.0, 64, 128)},
                np.ones(64, dtype=np.float32),
                120,
                out_exl3,
                torch.device("cpu"),
                rope_max_positions=DEFAULT_ROPE_MAX_POS,
                quant_mode="none",
                apply_embed_norm=True,
            )
            m_exl3 = onnx.load(str(out_exl3 / "dflash2.onnx"), load_external_data=False)
            names = {n.name for n in m_exl3.graph.node}
            self.assertIn("/dflash2/embed_norm", names)
            self.assertIn("/dflash2/lm_head/Slice", names)
            self.assertIn("/dflash2/selector/softcap_tanh", names)
            lm_node = next(n for n in m_exl3.graph.node if n.name == "/dflash2/lm_head/MatMulPacked")
            self.assertEqual(list(lm_node.input[1:]), ["lm_head.trellis", "", "lm_head.suh", "lm_head.svh"])
            lm_attrs = {a.name: onnx.helper.get_attribute_value(a) for a in lm_node.attribute}
            self.assertEqual(lm_attrs["activation_type"], b"none")

            # 2. GGUF shared head: directly projects valid_vocab_size without Slice
            out_gguf = root / "out_gguf"
            out_gguf.mkdir()
            gguf_lm = make_ext_init("lm_head.gguf_weight", "m.gguf", 0, 4096, TensorProto.UINT8, [120, 68])
            build_dflash2_onnx(
                dflash_dir,
                {},
                None,
                np.ones(64, dtype=np.float32),
                120,
                out_gguf,
                torch.device("cpu"),
                rope_max_positions=DEFAULT_ROPE_MAX_POS,
                quant_mode="none",
                apply_embed_norm=True,
                gguf_lm_head=(gguf_lm, 8),
            )
            m_gguf = onnx.load(str(out_gguf / "dflash2.onnx"), load_external_data=False)
            gguf_names = {n.name for n in m_gguf.graph.node}
            self.assertNotIn("/dflash2/lm_head/Slice", gguf_names)
            self.assertIn("/dflash2/selector/softcap_tanh", gguf_names)


if __name__ == "__main__":
    unittest.main()
