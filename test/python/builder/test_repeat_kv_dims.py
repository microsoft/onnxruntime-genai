# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.  See License.txt in the project root for
# license information.
# --------------------------------------------------------------------------
"""Regression test for base.py make_repeat_kv dim_param annotations.

fp16+cpu exports of GQA models use the MultiHeadAttention + repeat_kv fallback
(is_gqa_supported excludes cpu/FLOAT16). The post-concat repeat_kv nodes hold
the TOTAL KV length (past + new); labeling them 'sequence_length' made ORT's
fp16 CPU buffer reuse fail at decode: {1,1,H} != {1,total,H}. Run with:
python -m pytest test/python/builder/test_repeat_kv_dims.py -v --noconftest
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src" / "python" / "py"))

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
pytest.importorskip("torch")

from test_spark2_5 import make_config, write_tiny_checkpoint  # noqa: E402

# Nodes after Concat_1 (past + new) in make_repeat_kv; their sequence dim is total length.
POST_CONCAT = ("Unsqueeze_5", "Expand", "Reshape_3", "Transpose_2", "Reshape_4")


@pytest.fixture(scope="class")
def fp16_export(tmp_path_factory):
    """Tiny fp16 CPU Spark export (GQA model -> MHA + repeat_kv fallback), no patching."""
    tmp_path = tmp_path_factory.mktemp("repeat_kv")
    ckpt, out = tmp_path / "ckpt", tmp_path / "out"
    write_tiny_checkpoint(ckpt)
    result = subprocess.run(
        [
            sys.executable,
            str(REPO / "src" / "python" / "py" / "models" / "builder.py"),
            "-i",
            str(ckpt),
            "-o",
            str(out),
            "-p",
            "fp16",
            "-e",
            "cpu",
            # windowed_kv_cache=false keeps concat KV caches a plain feed harness can drive.
            "--extra_options",
            "hf_remote=true",
            "windowed_kv_cache=false",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO),
        check=False,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    return out


class TestRepeatKVDims:
    def test_post_concat_dims_use_total_sequence_length(self, fp16_export):
        cfg = make_config()
        m = onnx.load(str(next(fp16_export.glob("*.onnx"))), load_external_data=False)
        ops = {n.op_type for n in m.graph.node}
        assert "MultiHeadAttention" in ops and "GroupQueryAttention" not in ops
        seen = 0
        for v in m.graph.value_info:
            if "/repeat_kv/" not in v.name:
                continue
            dims = [d.dim_param for d in v.type.tensor_type.shape.dim]
            if any(v.name.endswith(f"/{s}/output_0") for s in POST_CONCAT):
                assert "sequence_length" not in dims, v.name
                assert "total_sequence_length" in dims, v.name
                seen += 1
            elif v.name.endswith(("/Reshape_1/output_0", "/Transpose_1/output_0")):
                # Pre-concat nodes hold only the new tokens; keep 'sequence_length'.
                assert "sequence_length" in dims and "total_sequence_length" not in dims, v.name
        assert seen == 2 * cfg.num_hidden_layers * len(POST_CONCAT)

    def test_fp16_cpu_prefill_and_decode(self, fp16_export):
        cfg = make_config()
        sess = ort.InferenceSession(str(next(fp16_export.glob("*.onnx"))), providers=["CPUExecutionProvider"])
        inputs = {i.name: i for i in sess.get_inputs()}
        out_names = [o.name for o in sess.get_outputs()]
        kv_dtype = {"tensor(float)": np.float32, "tensor(float16)": np.float16}[inputs["past_key_values.0.key"].type]
        assert kv_dtype == np.float16

        step_ids, past, offset = [0, 5, 9, 3, 12], None, 0
        for _ in range(4):  # prefill + 3 decode steps; decode crashed before the annotation fix
            total = offset + len(step_ids)
            feeds = {
                "input_ids": np.array([step_ids], dtype=np.int64),
                "position_ids": np.arange(offset, total, dtype=np.int64)[None],
                "attention_mask": np.ones((1, total), dtype=np.int64),
            }
            for i in range(cfg.num_hidden_layers):
                for kind in ("key", "value"):
                    feeds[f"past_key_values.{i}.{kind}"] = (
                        past[f"present.{i}.{kind}"]
                        if past
                        else np.zeros((1, cfg.num_key_value_heads, 0, cfg.head_dim), dtype=kv_dtype)
                    )
            res = dict(zip(out_names, sess.run(None, feeds), strict=True))
            logits = res["logits"].astype(np.float32)
            assert np.isfinite(logits).all()
            for i in range(cfg.num_hidden_layers):
                for kind in ("key", "value"):
                    assert res[f"present.{i}.{kind}"].shape == (1, cfg.num_key_value_heads, total, cfg.head_dim)
            step_ids = [int(logits[0, -1].argmax())]
            past, offset = res, total
