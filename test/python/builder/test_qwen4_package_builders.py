# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Unit tests for the unified Qwen3.8 RC5 package builder (`tools/python/qwen4/build_package.py`) and helpers.

Covers:
1. KL-similarity `(x INT4 + y INT3 + z INT2)` QMoE layer sorting, 2D dynamic programming, and predefined RC5 presets.
2. SM80 INT4/INT2 prepack/unpack roundtrips, raw INT3 pack/unpack, MSE quantization, PLE INT8 shards, and `ContribWeightWriter`.
3. Path safety (`reject_output_overlap`) across all input flags before any file deletion or write.
4. `model.qwen4_graph` config migration (`migrate_qwen4_graph_config`), INT3 scratch session options, and `runtime_profiles`.
5. RC5 graph surgery (`SpeculativePrefixCommit` 7-in/3-out, `RouterGateUpProj` fusion, `QMoE` `(x, y, z)` rewriting, context tiers).
6. Unified GPU + QMoE offload readiness (`_qwen4_qmoe_offload_contract` simulation for INT4, INT3, INT2, NVFP4, and STRP v1 plans).
"""

from __future__ import annotations

import argparse
import ast
import builtins
import copy
import dataclasses
import hashlib
import importlib
import json
import math
import mmap
import os
import shutil
import struct
import subprocess
import sys
import textwrap
import time
import types
from pathlib import Path

import numpy as np
import onnx
import onnx_ir as ir
import pytest
import torch
from _qwen4_qmoe_offload_contract import (
    ContractError,
    parse_node_overrides,
    simulate_session_creation,
    validate_popularity_file,
)
from _qwen4_tools_test_utils import (
    REPO_ROOT,
    prefill_chunk_problem,
    runtime_profiles_problem,
    unknown_qwen4_graph_keys,
)
from onnx import TensorProto, helper, numpy_helper

ALIGN = 4096
STRP_MAGIC = 0x50525453
FLASH_NEXT_TOOLS_DIR = REPO_ROOT / "tools" / "python" / "qwen4"


@pytest.fixture(scope="module")
def builders():
    sys.path.insert(0, str(FLASH_NEXT_TOOLS_DIR))
    try:
        config = importlib.import_module("package_config")
        paths = importlib.import_module("package_paths")
        gb = importlib.import_module("graph_builder")
        pkg = importlib.import_module("build_package")
        rope = importlib.import_module("rope")
        yield types.SimpleNamespace(config=config, paths=paths, gb=gb, pkg=pkg, rope=rope)
    finally:
        for name in (
            "package_config",
            "package_paths",
            "package_io",
            "precision_options",
            "graph_builder",
            "build_package",
            "rope",
            "tree_package",
        ):
            sys.modules.pop(name, None)
        if sys.path and sys.path[0] == str(FLASH_NEXT_TOOLS_DIR):
            sys.path.pop(0)


def snapshot(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): "<dir>" if path.is_dir() else hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
    }


def spy_on_written_files(monkeypatch, root: Path) -> list:
    handles = []
    real_open = builtins.open
    resolved_root = root.resolve()

    def open_and_record(file, mode="r", *args, **kwargs):
        handle = real_open(file, mode, *args, **kwargs)
        if (
            isinstance(file, (str, os.PathLike))
            and set(mode) & set("wa+")
            and Path(file).resolve().is_relative_to(resolved_root)
        ):
            handles.append(handle)
        return handle

    monkeypatch.setattr(builtins, "open", open_and_record)
    return handles


# ---------------------------------------------------------------------------
# 1. KL-Similarity (x INT4 + y INT3 + z INT2) Sorting & Predefined Presets
# ---------------------------------------------------------------------------


def test_predefined_core_rc5_presets_reproduce_exact_layer_assignments(builders):
    pkg = builders.pkg

    # 1. all_int4: qwen_flash_next_int4_int8_rc5_contrib_dflash2 (48 / 0 / 0)
    spec_all4 = pkg.resolve_preset_spec("qwen_flash_next_int4_int8_rc5_contrib_dflash2")
    x4, y3, z2, mode = pkg.select_qmoe_layers_by_kl(
        spec_all4["x"], spec_all4["y"], spec_all4["z"], kl_mode=spec_all4["kl_mode"]
    )
    assert (x4, y3, z2, mode) == (list(range(48)), [], [], "rank")

    # 2. top16_44_33_b64: qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_top16_44_33_b64 (16 / 32 / 0)
    spec_top16 = pkg.resolve_preset_spec("top16_44_33_b64")
    x4, y3, z2, mode = pkg.select_qmoe_layers_by_kl(
        spec_top16["x"], spec_top16["y"], spec_top16["z"], kl_mode=spec_top16["kl_mode"]
    )
    assert x4 == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 26, 27, 29]
    assert len(y3) == 32 and z2 == [] and mode == "rank"

    # 3. top08_44_33_b64: qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_top08_44_33_b64 (8 / 40 / 0)
    spec_top08 = pkg.resolve_preset_spec("top08_44_33_b64")
    x4, y3, z2, mode = pkg.select_qmoe_layers_by_kl(
        spec_top08["x"], spec_top08["y"], spec_top08["z"], kl_mode=spec_top08["kl_mode"]
    )
    assert x4 == [0, 1, 2, 3, 7, 26, 27, 29]
    assert len(y3) == 40 and z2 == [] and mode == "rank"

    # 4. 2b375_x02_y14_z32_dp23_b64: qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_2b375_x02_y14_z32_dp23_b64 (2 / 14 / 32)
    spec_2b375 = pkg.resolve_preset_spec("2b375_x02_y14_z32_dp23_b64")
    x4, y3, z2, mode = pkg.select_qmoe_layers_by_kl(
        spec_2b375["x"], spec_2b375["y"], spec_2b375["z"], kl_mode=spec_2b375["kl_mode"]
    )
    assert x4 == [32, 40]
    assert y3 == [1, 2, 5, 11, 12, 17, 18, 29, 31, 33, 38, 39, 43, 46]
    assert len(z2) == 32 and mode == "dp23"
    assert set(x4) | set(y3) | set(z2) == set(range(48))


@pytest.mark.parametrize(
    ("preset_name", "expected_x", "expected_y_or_z", "check_z"),
    [
        ("3b0_x06_y36_z06_dp3_b64", [24, 26, 28, 32, 40, 46], [2, 16, 23, 30, 34, 37], True),
        (
            "2b8_x04_y30_z14_dp3_b64",
            [24, 26, 32, 40],
            [2, 3, 9, 10, 16, 23, 28, 30, 34, 35, 36, 37, 41, 46],
            True,
        ),
        (
            "2b5_x02_y20_z26_dp3_b64",
            [26, 32],
            [0, 1, 5, 6, 8, 11, 15, 17, 18, 20, 21, 22, 25, 27, 31, 33, 38, 39, 43, 47],
            False,
        ),
        (
            "2b375_x00_y18_z30_dp23_b64",
            [],
            [0, 1, 2, 5, 11, 12, 14, 17, 18, 29, 31, 33, 38, 39, 40, 41, 43, 46],
            False,
        ),
        (
            "2b25_x00_y12_z36_dp2_b64",
            [],
            [1, 2, 12, 18, 23, 28, 29, 31, 39, 41, 43, 46],
            False,
        ),
        ("2b125_x00_y06_z42_dp2_b64", [], [1, 2, 18, 31, 43, 46], False),
        ("2b0_x00_y00_z48_b64", [], [], False),
    ],
)
def test_sub_3bit_champion_presets_match_kl_study(builders, preset_name, expected_x, expected_y_or_z, check_z):
    pkg = builders.pkg
    spec = pkg.resolve_preset_spec(preset_name)
    x4, y3, z2, _ = pkg.select_qmoe_layers_by_kl(spec["x"], spec["y"], spec["z"], kl_mode=spec["kl_mode"])
    assert x4 == expected_x
    if check_z:
        assert z2 == expected_y_or_z
    else:
        assert y3 == expected_y_or_z


def test_auto_kl_mode_selects_regime_appropriately(builders):
    pkg = builders.pkg
    assert pkg.select_qmoe_layers_by_kl(16, 32, 0, kl_mode="auto")[3] == "rank"
    assert pkg.select_qmoe_layers_by_kl(6, 36, 6, kl_mode="auto")[3] == "dp3"
    assert pkg.select_qmoe_layers_by_kl(2, 14, 32, kl_mode="auto")[3] == "dp23"
    assert pkg.select_qmoe_layers_by_kl(0, 6, 42, kl_mode="auto")[3] == "dp2"


@pytest.mark.parametrize("kl_mode", ["rank", "dp4", "dp3", "dp23", "dp2"])
def test_all_kl_modes_partition_arbitrary_xyz(builders, kl_mode):
    pkg = builders.pkg
    x4, y3, z2, mode = pkg.select_qmoe_layers_by_kl(4, 20, 24, kl_mode=kl_mode, bs3=32, bs2=32)
    assert mode == kl_mode
    assert (len(x4), len(y3), len(z2)) == (4, 20, 24)
    assert set(x4) | set(y3) | set(z2) == set(range(48))


def test_custom_kl_study_json_is_supported(builders, tmp_path):
    pkg = builders.pkg
    study_file = tmp_path / "study.json"
    study_data = {
        "uniform_results": {
            "uniform_int3_b64": {"kl_mean": 0.15},
            "uniform_int2_b64": {"kl_mean": 0.40},
        },
        "single_from_int4": {
            k: [{"layer": i, "kl_mean": 0.01 * (i + 1)} for i in range(4)]
            for k in ("int3_b64", "int3_b32", "int2_b64", "int2_b32")
        },
        "single_from_int3_b64": {
            "to_int4_b32": [{"layer": i, "kl_mean": 0.15 - 0.01 * (i + 1)} for i in range(4)],
            "to_int2_b64": [{"layer": i, "kl_mean": 0.15 + 0.02 * (i + 1)} for i in range(4)],
            "to_int2_b32": [{"layer": i, "kl_mean": 0.15 + 0.02 * (i + 1)} for i in range(4)],
        },
        "single_from_int2_b64": {
            "to_int4_b32": [{"layer": i, "kl_mean": 0.40 - 0.03 * (i + 1)} for i in range(4)],
            "to_int3_b64": [{"layer": i, "kl_mean": 0.40 - 0.02 * (i + 1)} for i in range(4)],
        },
    }
    study_file.write_text(json.dumps(study_data))
    x4, y3, z2, _ = pkg.select_qmoe_layers_by_kl(1, 2, 1, kl_mode="dp23", num_layers=4, study_json=study_file)
    assert (x4, y3, z2) == ([3], [1, 2], [0])


def test_invalid_xyz_or_preset_raises(builders):
    pkg = builders.pkg
    with pytest.raises(ValueError, match="Unknown preset"):
        pkg.resolve_preset_spec("nonexistent_preset")
    with pytest.raises(ValueError, match="sum to 48"):
        pkg.select_qmoe_layers_by_kl(10, 10, 10)
    with pytest.raises(ValueError, match="non-negative"):
        pkg.select_qmoe_layers_by_kl(-1, 25, 24)
    with pytest.raises(ValueError, match="Unknown kl_mode"):
        pkg.select_qmoe_layers_by_kl(16, 32, 0, kl_mode="bad")


def test_compute_size_info_matches_reference_packages(builders):
    pkg = builders.pkg
    s_all4 = pkg.compute_size_info(48, 0, 0)
    assert s_all4["avg_bits"] == 4.0 and s_all4["qmoe_total_gib"] == 63.281
    s_top16 = pkg.compute_size_info(16, 32, 0)
    assert s_top16["qmoe_total_gib"] == 51.562
    s_2b375 = pkg.compute_size_info(2, 14, 32)
    assert s_2b375["avg_bits"] == 2.375 and s_2b375["qmoe_total_gib"] == 37.061


# ---------------------------------------------------------------------------
# 2. Quantization, SM80 Prepack/Unpack, PLE Shards & ContribWeightWriter
# ---------------------------------------------------------------------------


def test_sm80_int2_and_raw_int3_pack_unpack_roundtrip(builders):
    pkg = builders.pkg
    rng = torch.Generator().manual_seed(42)
    q2 = torch.randint(-2, 2, (2, 128, 128), generator=rng, dtype=torch.int8)
    packed2 = pkg.prepack_qmoe_sm80_torch(q2, bits=2)
    assert list(packed2.shape) == [2, 128, 32]
    q2_rec = pkg.unpack_sm80_int2_to_signed(packed2, 2, 128, 128)
    assert torch.equal(q2.to(torch.int16), q2_rec)

    w_bf16 = torch.randn((2, 64, 64), generator=rng, dtype=torch.bfloat16)
    p3, s3 = pkg.quantize_and_pack_raw_qmoe(w_bf16, bits=3, block_size=32, mode="mse", sm80_prepack=False)
    assert list(p3.shape) == [2, 64, 24] and list(s3.shape) == [2, 64, 2]
    q3_rec = pkg.unpack_raw_int3_to_signed(p3, 2, 64, 64)
    assert q3_rec.min().item() >= -4 and q3_rec.max().item() <= 3

    p4, s4 = pkg.quantize_and_pack_raw_qmoe(w_bf16, bits=4, block_size=32, mode="sym_rtn", sm80_prepack=True)
    assert list(p4.shape) == [2, 64, 32] and list(s4.shape) == [2, 64, 2]

    p2, s2 = pkg.quantize_and_pack_raw_qmoe(w_bf16, bits=2, block_size=64, mode="mse", sm80_prepack=True)
    assert list(p2.shape) == [2, 64, 16] and list(s2.shape) == [2, 64, 1]


def test_ple_shards_are_quantized_and_closed_on_error(builders, tmp_path, monkeypatch):
    pkg = builders.pkg
    v12d_dir = tmp_path / "v12d"
    hf_dir = tmp_path / "hf"
    v12d_dir.mkdir()
    hf_dir.mkdir()

    shard_lines = ["qwen4_ple_table 1", "scale -0.0005", "width 160"]
    raw_fp8 = bytearray()
    for i in range(128):
        rows = 2 + (i % 2)
        shard_lines.append(f"shard ple_fp8.bin {len(raw_fp8)} {rows}")
        vals = torch.full((rows * 160,), 0.25 if i % 2 == 0 else -0.25, dtype=torch.float32).to(torch.float8_e4m3fn)
        raw_fp8.extend(vals.view(torch.uint8).numpy().tobytes())
    (v12d_dir / "ple_table.txt").write_text("\n".join(shard_lines) + "\n")
    (hf_dir / "ple_fp8.bin").write_bytes(bytes(raw_fp8))

    out = tmp_path / "out_ok"
    res = pkg.build_ple_int8(v12d_dir, hf_dir, out)
    assert res["shards"] == 128 and res["files"] == 10
    assert (out / "ple_table.txt").exists()
    assert sorted(p.name for p in (out / "ple").iterdir()) == [f"ple_int8_{i:02d}.data" for i in range(10)]

    # Truncated source file closes opened handles and leaves no ple_table.txt
    (hf_dir / "ple_fp8.bin").write_bytes(bytes(raw_fp8[:320]))
    out_fail = tmp_path / "out_fail"
    handles = spy_on_written_files(monkeypatch, out_fail)
    with pytest.raises(RuntimeError, match="Short PLE read"):
        pkg.build_ple_int8(v12d_dir, hf_dir, out_fail)
    assert handles and [h.name for h in handles if not h.closed] == []
    assert not (out_fail / "ple_table.txt").exists()


def test_contrib_weight_writer_copy_on_write_and_alignment(builders, tmp_path):
    pkg = builders.pkg
    ref_dir = tmp_path / "ref"
    ref_dir.mkdir()
    ref_data = ref_dir / "contrib_weights.data"
    ref_data.write_bytes(b"ABCD" * 256)
    ref_hash = hashlib.sha256(ref_data.read_bytes()).hexdigest()

    # 1. Reused without new writes stays a hard link
    out1 = tmp_path / "out1"
    out1.mkdir()
    w1 = pkg.ContribWeightWriter(ref_dir, out1, reuse_data=ref_data)
    w1.close()
    assert os.path.samefile(ref_data, out1 / "contrib_weights.data")

    # 2. Reused with new writes copies-on-write and aligns to 4096 bytes
    out2 = tmp_path / "out2"
    out2.mkdir()
    w2 = pkg.ContribWeightWriter(ref_dir, out2, reuse_data=ref_data)
    meta = w2.write_bytes(b"XYZ", TensorProto.UINT8, [3])
    w2.close()
    assert meta["offset"] == ALIGN and meta["length"] == 3
    assert not os.path.samefile(ref_data, out2 / "contrib_weights.data")
    assert hashlib.sha256(ref_data.read_bytes()).hexdigest() == ref_hash
    with pytest.raises(ValueError, match="closed"):
        w2.write_bytes(b"1", TensorProto.UINT8, [1])


# ---------------------------------------------------------------------------
# 3. Output Overlap Protection & Config Surface Migration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("overlap", ["equal", "child", "parent"])
@pytest.mark.parametrize("flag", ["--base-pkg", "--pool-dir", "--hf-dir", "--expert-profile", "--provider-lib"])
def test_builder_refuses_output_overlapping_any_input(builders, tmp_path, flag, overlap):
    base = tmp_path / "inputs" / "base"
    base.mkdir(parents=True)
    (base / "genai_config.json").write_text("{}")
    target = base if flag == "--base-pkg" else (tmp_path / "inputs" / flag.lstrip("-"))
    if flag in ("--expert-profile", "--provider-lib"):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"data")
    else:
        target.mkdir(parents=True, exist_ok=True)

    if overlap == "equal":
        out = target
    elif overlap == "child":
        out = target / "sub"
    else:
        out = target.parent

    before = snapshot(tmp_path / "inputs")
    argv = ["--base-pkg", str(base), "--out", str(out)]
    if flag != "--base-pkg":
        argv.extend([flag, str(target)])
    with pytest.raises(SystemExit, match="must not be equal to, nested inside or contain"):
        builders.pkg.main(argv)
    assert snapshot(tmp_path / "inputs") == before


def test_base_package_rejects_missing_checkpoint_shard_before_reset(builders, tmp_path):
    base, checkpoint, out = (tmp_path / name for name in ("base", "checkpoint", "out"))
    for directory in (base, checkpoint, out):
        directory.mkdir()
    onnx.save(helper.make_model(helper.make_graph([], "g", [], [])), base / "model.onnx")
    (base / "genai_config.json").write_text("{}")
    (checkpoint / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"weight": "missing.safetensors"}})
    )
    (out / "model.onnx").write_bytes(b"original model")
    before = snapshot(out)

    with pytest.raises(ValueError, match=r"--hf-dir: .*missing checkpoint shard"):
        builders.pkg.main(["--base-pkg", str(base), "--hf-dir", str(checkpoint), "--out", str(out)])
    assert snapshot(out) == before


def test_base_package_reuses_banks_with_unused_indexed_f16_tensor(builders, tmp_path, monkeypatch):
    pkg = builders.pkg
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    _write_safetensors_file(
        checkpoint / "shard.safetensors",
        {"model.weight": ("BF16", [4], bytes(8)), "unused.weight": ("F16", [4], bytes(8))},
    )
    (checkpoint / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(("model.weight", "unused.weight"), "shard.safetensors")})
    )
    fingerprint = pkg.checkpoint_fingerprint(checkpoint)
    base, _ = make_synthetic_rc5_base_package(tmp_path, checkpoint_fingerprint=fingerprint)
    out = tmp_path / "out"

    def unexpected_read(*args, **kwargs):
        pytest.fail("full bank reuse must not read checkpoint tensors")

    monkeypatch.setattr(pkg.HFCheckpointReader, "read_raw_tensor", unexpected_read)
    argv = [
        "--base-pkg",
        str(base),
        "--hf-dir",
        str(checkpoint),
        "--out",
        str(out),
        "--qmoe-xyz",
        "4,0,0",
        "--external-data-layout",
        "separate",
    ]
    assert pkg.main(argv) == 0
    for name in ("qmoe_int4.data", "qmoe_scales.data"):
        assert (out / name).read_bytes() == (base / name).read_bytes()

    before = snapshot(out)
    with (checkpoint / "shard.safetensors").open("r+b") as shard:
        shard.seek(-1, os.SEEK_END)
        shard.write(b"\x01")
    with pytest.raises(ValueError, match="checkpoint fingerprint mismatch"):
        pkg.main(argv)
    assert snapshot(out) == before


@pytest.mark.parametrize("has_embedding", [False, True])
def test_unusable_checkpoint_does_not_replace_existing_package(builders, tmp_path, monkeypatch, has_embedding):
    hf_dir, dflash_dir = write_qwen4_checkpoint_configs(tmp_path)
    # A structurally valid checkpoint cannot build the package if the needed embedding is absent or undecodable.
    name = "model.language_model.embed_tokens.weight" if has_embedding else "other"
    _write_safetensors_file(hf_dir / "shard.safetensors", {name: ("F16", [2, 2], bytes(8))})
    (hf_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {name: "shard.safetensors"}}))
    _write_safetensors_file(dflash_dir / "model.safetensors", {"other": ("F32", [1], bytes(4))})
    monkeypatch.setattr(builders.gb, "load_calibrated_kv_scales", lambda *_, **__: None)

    out = tmp_path / "output"
    out.mkdir()
    (out / "model.onnx").write_bytes(b"original model")
    (out / "model.onnx.data").write_bytes(b"original weights")
    before = snapshot(out)
    error = ValueError if has_embedding else KeyError
    message = (
        r"Unsupported safetensors dtype 'F16'" if has_embedding else r"model\.language_model\.embed_tokens\.weight"
    )
    with pytest.raises(error, match=message):
        builders.pkg.build_rc5_package(out, x_int4=40, y_int3=0, z_int2=0, hf_dir=hf_dir, dflash_dir=dflash_dir)
    assert snapshot(out) == before
    assert not list(tmp_path.glob(".qwen4-*"))


def test_publish_failure_restores_previous_package(builders, tmp_path, monkeypatch):
    out = tmp_path / "output"
    stage = tmp_path / "staged"
    out.mkdir()
    stage.mkdir()
    (out / "model.onnx").write_bytes(b"original model")
    (stage / "model.onnx").write_bytes(b"replacement model")
    rename = Path.rename

    def fail_publish(path, target):
        if path == stage and target == out:
            raise OSError("simulated package publication failure")
        return rename(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", fail_publish)
        with pytest.raises(OSError, match="simulated package publication failure"):
            builders.pkg._publish_package_output(stage, out)
    assert (out / "model.onnx").read_bytes() == b"original model"
    assert not list(tmp_path.glob(".qwen4-previous-*"))

    builders.pkg._publish_package_output(stage, out)
    assert (out / "model.onnx").read_bytes() == b"replacement model"
    assert not stage.exists()
    assert not list(tmp_path.glob(".qwen4-previous-*"))


@pytest.mark.parametrize("location", ["nested", "equal", "resolved", "symlink", "presets"])
def test_rope_config_overlap_is_rejected_before_output_mutation(builders, tmp_path, location):
    pkg = builders.pkg
    reuse = tmp_path / "reuse"
    reuse.mkdir()
    out = tmp_path / "output"
    if location == "presets":
        first = out / pkg.resolve_preset_spec("all_int4")["pkg_name"]
        first.mkdir(parents=True)
        (first / "keep").write_text("unchanged")
        out /= pkg.resolve_preset_spec("top08")["pkg_name"]
    out.mkdir(parents=True)
    (out / "keep").write_text("unchanged")
    rope_path = out / "rope.json"
    rope_path.write_text('{"rope_type": "default"}\n')
    if location == "equal":
        out = rope_path
    elif location == "resolved":
        alias = tmp_path / "alias"
        alias.mkdir()
        out = alias / ".." / out.name
    elif location == "symlink":
        alias = tmp_path / "rope-alias.json"
        alias.symlink_to(rope_path)
        rope_path = alias

    argv = ["--reuse-banks-from", str(reuse), "--rope-config", str(rope_path)]
    if location == "presets":
        argv.extend(["--models-root", str(out.parent), "--presets", "all_int4,top08"])
    else:
        argv.extend(["--out", str(out)])
    before = snapshot(tmp_path)
    with pytest.raises(SystemExit, match="contain --rope-config"):
        pkg.main(argv)
    assert snapshot(tmp_path) == before


def test_rope_config_outside_output_remains_supported(builders, tmp_path, monkeypatch):
    rope_path, reuse = tmp_path / "rope.json", tmp_path / "reuse"
    rope_path.write_text('{"rope_type": "default"}\n')
    reuse.mkdir()
    before = rope_path.read_bytes()

    def stop_before_weights(*args, **kwargs):
        raise RuntimeError("procedural export reached")

    monkeypatch.setattr(builders.pkg, "_prepare_procedural_base_assets", stop_before_weights)
    with pytest.raises(RuntimeError, match="procedural export reached"):
        builders.pkg.main(
            ["--out", str(tmp_path / "out"), "--reuse-banks-from", str(reuse), "--rope-config", str(rope_path)]
        )
    assert rope_path.read_bytes() == before


def test_repeated_presets_build_and_publish_each_destination_once(builders, tmp_path, monkeypatch):
    pkg = builders.pkg
    reuse, root = tmp_path / "reuse", tmp_path / "models"
    reuse.mkdir()
    built = []

    def fake_build(out_pkg, base_pkg=None, *, _output_cleanup, _staged_outputs, **_):
        staged = pkg._stage_package_output(out_pkg, _output_cleanup)
        staged.mkdir()
        (staged / "model.onnx").write_text(out_pkg.name)
        _staged_outputs[out_pkg] = staged
        built.append(out_pkg.name)
        return {}

    monkeypatch.setattr(pkg, "_build_rc5_package", fake_build)
    monkeypatch.setattr(pkg, "apply_external_data_layout", lambda *_, **__: None)
    # `rc5_all_int4` is an alias of `all_int4`, which is also named twice.
    argv = ["--reuse-banks-from", str(reuse), "--models-root", str(root)]
    assert pkg.main([*argv, "--presets", "all_int4,top08,rc5_all_int4,all_int4"]) == 0
    names = [pkg.resolve_preset_spec(name)["pkg_name"] for name in ("all_int4", "top08")]
    assert built == names
    assert sorted(p.name for p in root.iterdir()) == sorted(names)
    assert all((root / name / "model.onnx").read_text() == name for name in names)


def test_config_migration_and_rc5_session_options(builders):
    pkg = builders.pkg
    legacy = {
        "model": {
            "decoder": {
                "filename": "model.onnx",
                "session_options": {
                    "provider_options": [
                        {
                            "cuda": {
                                "enable_cuda_graph": "1",
                                "min_num_runs_before_cuda_graph_capture": "4",
                                "arena_extend_strategy": "kSameAsRequested",
                            }
                        }
                    ]
                },
            },
            "qwen4_graph": {
                "kv_capacity": 33032,
                "warmup": True,
                "target_s1_graph_id": 1,
                "mtp": {"enabled": True, "prefill_head": False, "skip_refeed": False},
                "fold": {
                    "enabled": True,
                    "target_graph_id": 71,
                    "force_reject": False,
                    "mtp": {"filename": "mtp.onnx", "graph_id": 81, "session_options": {}},
                },
                "prefill": {"enabled": True, "chunk": 2048, "weights_pool": "weights_pool.txt"},
            },
        },
        "search": {"max_length": 33024},
    }

    cfg_int3 = copy.deepcopy(legacy)
    changes = pkg.configure_rc5_genai_config(cfg_int3, has_int3_layers=True)
    assert changes
    qwen = cfg_int3["model"]["qwen4_graph"]
    assert unknown_qwen4_graph_keys(qwen) == []
    assert prefill_chunk_problem(qwen) is None
    assert qwen["prefill"]["chunk"] == 8192
    dec_opts = cfg_int3["model"]["decoder"]["session_options"]
    assert dec_opts["ep.cuda.qmoe_int_dequant_max_scratch_bytes"] == "2147483648"
    assert dec_opts["ep.cuda.qmoe_row_tile_size"] == "8192"
    cuda_opts = dec_opts["provider_options"][0]["cuda"]
    assert "min_num_runs_before_cuda_graph_capture" not in cuda_opts
    assert cuda_opts == {"enable_cuda_graph": "1", "arena_extend_strategy": "kSameAsRequested"}
    assert cfg_int3["model"]["bot_token_id"] == 248058
    assert cfg_int3["model"]["eot_token_id"] == 248059
    assert cfg_int3["model"]["bor_token_id"] == 248068
    assert cfg_int3["model"]["eor_token_id"] == 248069
    assert cfg_int3["model"]["context_length"] == 262144
    assert cfg_int3["search"]["max_length"] == 262144
    assert cfg_int3["engine"] == {"dynamic_batching": {"max_batch_size": 1, "max_scheduled_tokens": 8192}}
    assert len(cfg_int3["runtime_profiles"]) == 17
    assert runtime_profiles_problem(cfg_int3["runtime_profiles"]) is None
    by_id = {p["id"]: p for p in cfg_int3["runtime_profiles"]}
    assert by_id["consumer-gpu-16g"]["overlay"]["search"]["chunk_size"] == 4096
    assert by_id["consumer-gpu-16g"]["overlay"]["engine"]["dynamic_batching"]["max_scheduled_tokens"] == 4096
    assert by_id["consumer-gpu-16g"]["overlay"]["engine"]["dynamic_batching"]["max_snapshots"] == 0
    assert (
        by_id["consumer-gpu-16g-host-48g"]["overlay"]["model"]["decoder"]["session_options"][
            "session.moe.offload.host_expert_bytes"
        ]
        == "17179869184"
    )
    for prof_id, exp_blocks, exp_b in (
        ("gpu-128k", 525, 1),
        ("gpu-256k", 1037, 1),
        ("gpu-256k-b2", 2067, 2),
        ("gpu-256k-b4", 4127, 4),
        ("gpu-256k-b8", 8247, 8),
    ):
        db = by_id[prof_id]["overlay"]["engine"]["dynamic_batching"]
        assert db["num_blocks"] == exp_blocks
        assert db["max_batch_size"] == exp_b
        assert by_id[prof_id]["overlay"]["model"]["decoder"]["filename"] == "model.onnx"
    assert by_id["integrated-gpu-128k"]["eligibility"]["is_integrated"] is True
    assert by_id["integrated-gpu-128k"]["overlay"]["engine"]["dynamic_batching"]["num_blocks"] == 525
    assert by_id["integrated-gpu-256k-b8"]["eligibility"]["is_integrated"] is True
    assert by_id["integrated-gpu-256k-b8"]["overlay"]["engine"]["dynamic_batching"]["num_blocks"] == 8247
    assert by_id["integrated-gpu-256k-b8"]["overlay"]["engine"]["dynamic_batching"]["max_batch_size"] == 8

    # Per-model VRAM thresholds scale with QMoE size (2b375 < top08 < top16 < all_int4)
    v_2b375 = pkg.estimate_peak_vram_and_thresholds(2, 14, 32)
    v_top08 = pkg.estimate_peak_vram_and_thresholds(8, 40, 0)
    v_top16 = pkg.estimate_peak_vram_and_thresholds(16, 32, 0)
    v_all4 = pkg.estimate_peak_vram_and_thresholds(48, 0, 0)
    assert (
        v_2b375["min_vram_128k_bytes"]
        < v_top08["min_vram_128k_bytes"]
        < v_top16["min_vram_128k_bytes"]
        < v_all4["min_vram_128k_bytes"]
    )
    assert (
        v_2b375["min_vram_256k_bytes"]
        < v_top08["min_vram_256k_bytes"]
        < v_top16["min_vram_256k_bytes"]
        < v_all4["min_vram_256k_bytes"]
    )
    assert (v_2b375["min_vram_128k_bytes"], v_2b375["min_vram_256k_bytes"]) == (57_000_000_000, 61_000_000_000)
    assert (v_top08["min_vram_128k_bytes"], v_top08["min_vram_256k_bytes"]) == (69_000_000_000, 73_000_000_000)
    assert (v_top16["min_vram_128k_bytes"], v_top16["min_vram_256k_bytes"]) == (72_000_000_000, 76_000_000_000)
    assert (v_all4["min_vram_128k_bytes"], v_all4["min_vram_256k_bytes"]) == (83_000_000_000, 87_000_000_000)

    cfg_int4_only = copy.deepcopy(cfg_int3)
    pkg.configure_rc5_genai_config(cfg_int4_only, has_int3_layers=False, prefill_chunk=4096, stop_token_ids=[248319])
    assert "ep.cuda.qmoe_int_dequant_max_scratch_bytes" not in cfg_int4_only["model"]["decoder"]["session_options"]
    assert cfg_int4_only["model"]["qwen4_graph"]["prefill"]["chunk"] == 4096
    assert cfg_int4_only["model"]["eos_token_id"] == [248319]

    popularity_key = "session.moe.offload.popularity_file"

    def profile_popularity_files(cfg):
        return [
            p["overlay"]["model"]["decoder"]["session_options"].get(popularity_key)
            for p in cfg["runtime_profiles"]
            if "session_options" in p.get("overlay", {}).get("model", {}).get("decoder", {})
        ]

    assert pkg.EXPERT_PROFILE_NAME in profile_popularity_files(cfg_int4_only)
    cfg_no_profile = copy.deepcopy(cfg_int3)
    pkg.configure_rc5_genai_config(cfg_no_profile, has_int3_layers=False, popularity_file=None)
    assert profile_popularity_files(cfg_no_profile)
    assert all(value is None for value in profile_popularity_files(cfg_no_profile))


@pytest.mark.parametrize("x_int4, y_int3, z_int2", [(2, 14, 32), (8, 40, 0), (16, 32, 0), (48, 0, 0)])
def test_default_runtime_profiles_pass_engine_validation(builders, tmp_path, x_int4, y_int3, z_int2):
    base_pkg, pool_dir = make_synthetic_rc5_base_package(tmp_path, num_layers=2, num_experts=8)
    out_pkg = tmp_path / "built_pkg"
    rc = builders.pkg.main(
        [
            "--base-pkg",
            str(base_pkg),
            "--pool-dir",
            str(pool_dir),
            "--out",
            str(out_pkg),
            "--qmoe-xyz",
            "1,1,0",
            "--kl-mode",
            "dp23",
            "--context-tiers",
            "8k",
            "--offload-mode",
            "required",
        ]
    )
    assert rc == 0
    m_main = onnx.load(str(out_pkg / "model.onnx"), load_external_data=False)
    profiles = builders.pkg.default_runtime_profiles("model.onnx", x_int4=x_int4, y_int3=y_int3, z_int2=z_int2)
    assert runtime_profiles_problem(profiles) is None
    by_id = {p["id"]: p for p in profiles}
    for prof_id in (
        "consumer-gpu-16g",
        "consumer-gpu-16g-host-48g",
        "consumer-gpu-24g",
        "consumer-gpu-24g-host-64g",
        "consumer-gpu-32g",
    ):
        sopts = by_id[prof_id]["overlay"]["model"]["decoder"]["session_options"]
        assert simulate_session_creation(m_main, sopts, model_dir=out_pkg) == [
            "model/layers.0/mlp/QMoE",
            "model/layers.1/mlp/QMoE",
        ]
    for tier in ("128k", "256k", "256k-b2", "256k-b4", "256k-b8"):
        discrete, integrated = by_id[f"gpu-{tier}"], by_id[f"integrated-gpu-{tier}"]
        # A unified-memory tier is the discrete tier gated on free instead of total device memory.
        assert integrated["overlay"] == discrete["overlay"]
        minimum = discrete["eligibility"]["minimum_total_device_memory_bytes"]
        assert integrated["eligibility"]["minimum_free_device_memory_bytes"] == minimum
        assert integrated["eligibility"]["minimum_total_device_memory_bytes"] == minimum

    if (x_int4, y_int3, z_int2) == (2, 14, 32):
        fp16_clean = builders.pkg.default_runtime_profiles(
            None,
            x_int4=2,
            y_int3=14,
            z_int2=32,
            kv_cache_dtype="fp16",
            offload_decoder_filename="model_int8kv.onnx",
            clean_package=True,
        )
        assert runtime_profiles_problem(fp16_clean) is None
        clean_ids = [p["id"] for p in fp16_clean]
        assert clean_ids == [
            "consumer-gpu-16g",
            "consumer-gpu-16g-host-48g",
            "consumer-gpu-24g",
            "consumer-gpu-24g-host-64g",
            "consumer-gpu-32g",
            "consumer-gpu-32g-host-64g",
            "gpu-256k",
            "gpu-256k-b2",
            "gpu-256k-b4",
            "gpu-256k-b8",
            "integrated-gpu-256k",
            "integrated-gpu-256k-b2",
            "integrated-gpu-256k-b4",
            "integrated-gpu-256k-b8",
        ]
        fp16_by_id = {p["id"]: p for p in fp16_clean}
        assert [
            fp16_by_id[k]["eligibility"]["minimum_total_device_memory_bytes"]
            for k in ("gpu-256k", "gpu-256k-b2", "gpu-256k-b4", "gpu-256k-b8")
        ] == [
            73_000_000_000,
            76_000_000_000,
            93_000_000_000,
            128_000_000_000,
        ]


def test_procedural_graph_builders_emit_complete_onnx_models_without_templates(builders):
    gb = builders.gb

    # 1. Procedural embedding.onnx
    emb_m = gb.build_embedding_model_proto()
    assert len(emb_m.graph.node) == 5
    assert [i.name for i in emb_m.graph.input] == ["input_ids"]
    assert [o.name for o in emb_m.graph.output] == ["inputs_embeds"]

    # 2. Procedural dflash2.onnx
    bk_u16 = {
        f"/dflash2/layers.{lid}/{kind}/base_kernel_all_1x4x160x16": np.zeros((1, 1, 4, 160, 16), dtype=np.uint16)
        for lid in range(5)
        for kind in ("attention_conv", "mlp_conv")
    }
    df_m = gb.build_dflash2_model_proto({}, bk_u16)
    assert len(df_m.graph.node) == 310
    assert [o.name for o in df_m.graph.output[:2]] == ["draft_candidate_ids", "draft_scores"]

    # 3. Procedural 48-layer model.onnx (12 QSA layers emit fused DSA directly, -48 nodes vs unfused 958)
    target_m = gb.build_target_model_proto({}, {})
    assert len(target_m.graph.node) == 910
    assert sum(n.op_type == "DynamicSparseAttention" for n in target_m.graph.node) == 12
    assert sum(n.op_type == "RMSNormRotary" for n in target_m.graph.node) == 0
    assert len(builders.pkg.qmoe_nodes(target_m)) == 48
    assert sum(n.op_type == "RouterGateUpProj" for n in target_m.graph.node) == 48
    assert any(n.op_type == "SpeculativePrefixCommit" for n in target_m.graph.node)


# ---------------------------------------------------------------------------
# 4. Synthetic RC5 Package Builds, Offload Contract & STRP Popularity Plans
# ---------------------------------------------------------------------------


def make_synthetic_rc5_base_package(
    root: Path, num_layers: int = 4, num_experts: int = 8, checkpoint_fingerprint: str | None = "synthetic-checkpoint"
) -> tuple[Path, Path]:
    """Create a tiny synthetic 4-layer base package and shared low-bit bank pool for fast GPU-free testing.

    Both record `checkpoint_fingerprint`, as banks built from one checkpoint do; `None` makes a legacy package and pool.
    """
    base_pkg = root / "base_rc5"
    pool_dir = root / "_qmoe_lowbit_shared_banks"
    (base_pkg / "ple").mkdir(parents=True)
    (base_pkg / "provider").mkdir(parents=True)
    pool_dir.mkdir(parents=True)

    hidden_size, inter_size = 64, 64
    fc1_n, fc1_k = 2 * inter_size, hidden_size
    fc2_n, fc2_k = hidden_size, inter_size

    nodes = []
    inits = [
        numpy_helper.from_array(np.array([33032], dtype=np.int32), name="contrib_const_dsa_total_seq"),
        numpy_helper.from_array(np.array([8, 2 * inter_size], dtype=np.int64), name="const_split_router"),
        numpy_helper.from_array(np.zeros((hidden_size, 8 + 2 * inter_size), dtype=np.uint16), name="router_w"),
    ]

    # Create base INT4 and low-bit INT3/INT2 bank files
    fc1_w4_sz = num_experts * fc1_k * (fc1_n // 2)
    fc2_w4_sz = num_experts * fc2_k * (fc2_n // 2)
    fc1_s32_sz = num_experts * fc1_n * (fc1_k // 32) * 2
    fc2_s32_sz = num_experts * fc2_n * (fc2_k // 32) * 2
    (base_pkg / "qmoe_int4.data").write_bytes(b"\x88" * (num_layers * (fc1_w4_sz + fc2_w4_sz)))
    (base_pkg / "qmoe_scales.data").write_bytes(b"\x01" * (num_layers * (fc1_s32_sz + fc2_s32_sz)))

    for bs in (32, 64):
        (pool_dir / f"qmoe_fc1_int3_b{bs}.data").write_bytes(
            b"\x24" * (num_layers * num_experts * fc1_n * (fc1_k * 3 // 8))
        )
        (pool_dir / f"qmoe_fc1_int3_b{bs}_scales.data").write_bytes(
            b"\x01" * (num_layers * num_experts * fc1_n * (fc1_k // bs) * 2)
        )
        (pool_dir / f"qmoe_fc2_int3_b{bs}.data").write_bytes(
            b"\x24" * (num_layers * num_experts * fc2_n * (fc2_k * 3 // 8))
        )
        (pool_dir / f"qmoe_fc2_int3_b{bs}_scales.data").write_bytes(
            b"\x01" * (num_layers * num_experts * fc2_n * (fc2_k // bs) * 2)
        )
        (pool_dir / f"qmoe_fc1_int2_b{bs}_sm80.data").write_bytes(
            b"\x55" * (num_layers * num_experts * fc1_k * (fc1_n // 4))
        )
        (pool_dir / f"qmoe_fc1_int2_b{bs}_scales.data").write_bytes(
            b"\x01" * (num_layers * num_experts * fc1_n * (fc1_k // bs) * 2)
        )
        (pool_dir / f"qmoe_fc2_int2_b{bs}_sm80.data").write_bytes(
            b"\x55" * (num_layers * num_experts * fc2_k * (fc2_n // 4))
        )
        (pool_dir / f"qmoe_fc2_int2_b{bs}_scales.data").write_bytes(
            b"\x01" * (num_layers * num_experts * fc2_n * (fc2_k // bs) * 2)
        )

    for i in range(num_layers):
        pfx = f"model.layers.{i}.mlp"
        # Unfused router + shared-expert prefix to exercise fuse_router_gate_up_proj
        nodes.extend(
            [
                helper.make_node("MatMul", [f"h{i}", "router_w"], [f"{pfx}.mm_out"], name=f"{pfx}/MatMulBf16"),
                helper.make_node(
                    "Split",
                    [f"{pfx}.mm_out", "const_split_router"],
                    [f"{pfx}.router_logits", f"{pfx}.gate_up"],
                    name=f"{pfx}/SplitRouterSwishMul/Split",
                    axis=-1,
                ),
                helper.make_node(
                    "SwiGLU", [f"{pfx}.gate_up"], [f"{pfx}.swish"], name=f"{pfx}/SwiGLU", domain="com.microsoft"
                ),
            ]
        )
        w_off = i * (fc1_w4_sz + fc2_w4_sz)
        s_off = i * (fc1_s32_sz + fc2_s32_sz)
        for tname, loc, off, ln, dt, dims in (
            (
                f"{pfx}.fc1_experts_weights",
                "qmoe_int4.data",
                w_off,
                fc1_w4_sz,
                TensorProto.UINT8,
                [num_experts, fc1_k, fc1_n // 2],
            ),
            (
                f"{pfx}.fc2_experts_weights",
                "qmoe_int4.data",
                w_off + fc1_w4_sz,
                fc2_w4_sz,
                TensorProto.UINT8,
                [num_experts, fc2_k, fc2_n // 2],
            ),
            (
                f"{pfx}.fc1_scales",
                "qmoe_scales.data",
                s_off,
                fc1_s32_sz,
                TensorProto.BFLOAT16,
                [num_experts, fc1_n, fc1_k // 32],
            ),
            (
                f"{pfx}.fc2_scales",
                "qmoe_scales.data",
                s_off + fc1_s32_sz,
                fc2_s32_sz,
                TensorProto.BFLOAT16,
                [num_experts, fc2_n, fc2_k // 32],
            ),
        ):
            t = TensorProto()
            t.name = tname
            t.data_type = dt
            t.dims.extend(dims)
            t.data_location = TensorProto.EXTERNAL
            for k, v in (("location", loc), ("offset", str(off)), ("length", str(ln))):
                e = t.external_data.add()
                e.key, e.value = k, v
            inits.append(t)

        # Include optional router_weights (slot 14) to verify builder clears it for offload compatibility
        q_inputs = [
            f"h{i}",
            f"{pfx}.router_logits",
            f"{pfx}.fc1_experts_weights",
            f"{pfx}.fc1_scales",
            "",
            f"{pfx}.fc2_experts_weights",
            f"{pfx}.fc2_scales",
            *[""] * 7,
            f"{pfx}.router_logits",
        ]
        nodes.append(
            helper.make_node(
                "QMoE",
                q_inputs,
                [f"h{i + 1}"],
                name=f"model/layers.{i}/mlp/QMoE",
                domain="com.microsoft",
                activation_type="swiglu",
                swiglu_fusion=1,
                normalize_routing_weights=1,
                k=2,
                expert_weight_bits=4,
                block_size=32,
                weights_prepacked=1,
            )
        )

    # Legacy 10-input/7-output SpeculativePrefixCommit to exercise ensure_rc5_speculative_prefix_commit
    nodes.append(
        helper.make_node(
            "SpeculativePrefixCommit",
            [
                "next_tokens",
                "input_ids",
                "validation.aggregate",
                "fold.ctl",
                "fold.ctx_commit",
                "fold.ctx_a",
                "fold.ctx_b",
                "fold.ptrs",
                "cos",
                "sin",
            ],
            ["fold.head_ids", "fold.tail_done", "s", "k", "rc", "rs", "sel"],
            name="fold/SpeculativePrefixCommit",
            domain="com.microsoft",
            head_rows=8,
        )
    )

    inputs = [
        helper.make_tensor_value_info("h0", TensorProto.BFLOAT16, [1, 8, hidden_size]),
        helper.make_tensor_value_info("past_key_values.0.key", TensorProto.INT8, [1, 2, 33032, 64]),
        helper.make_tensor_value_info("past_key_values.0.index_key", TensorProto.BFLOAT16, [1, 8259, 64]),
        helper.make_tensor_value_info("fold.ctl", TensorProto.INT64, [16]),
        helper.make_tensor_value_info("fold.ctx_commit", TensorProto.INT64, [2]),
        helper.make_tensor_value_info("fold.ctx_b", TensorProto.INT64, [8]),
    ]
    outputs = [
        helper.make_tensor_value_info(f"h{num_layers}", TensorProto.BFLOAT16, [1, 8, hidden_size]),
        helper.make_tensor_value_info("fold.tail_done", TensorProto.INT32, [1]),
    ]
    graph = helper.make_graph(nodes, "synthetic_rc5", inputs, outputs, inits)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 20), helper.make_opsetid("com.microsoft", 1)]
    )
    onnx.save_model(model, str(base_pkg / "model.onnx"), save_as_external_data=False)

    # Write STRP v1 expert-profile.bin: ranked (layer, expert) uint16 pairs, hottest first
    pairs = [(lay, exp) for exp in range(num_experts) for lay in range(num_layers)]
    header = struct.pack("<IIIIII", STRP_MAGIC, 1, num_layers, num_experts, num_layers * 2, len(pairs))
    body = b"".join(struct.pack("<HH", *p) for p in pairs)
    (base_pkg / "expert-profile.bin").write_bytes(header + body)
    (base_pkg / "weights_pool.txt").write_text("qwen4_weights_pool 1\n")
    (base_pkg / "ple" / "ple_int8_00.data").write_bytes(b"\x00" * 160)
    (base_pkg / "provider" / "libonnxruntime_providers_cuda.so").write_bytes(b"prov")
    (base_pkg / "genai_config.json").write_text(
        json.dumps(
            {
                "model": {
                    "type": "qwen4_graph",
                    "decoder": {"filename": "model.onnx", "session_options": {}},
                    "qwen4_graph": {
                        "kv_capacity": 33032,
                        "warmup": True,
                        "mtp": {"enabled": True, "prefill_head": False},
                        "fold": {"enabled": True, "target_graph_id": 71},
                        "prefill": {"enabled": True, "chunk": 2048, "weights_pool": "weights_pool.txt"},
                    },
                }
            }
        )
    )
    if checkpoint_fingerprint is not None:
        for bank_dir in (base_pkg, pool_dir):
            (bank_dir / "bank_metadata.json").write_text(json.dumps({"checkpoint_fingerprint": checkpoint_fingerprint}))
    return base_pkg, pool_dir


@pytest.mark.parametrize("mode", ["required", "auto"])
@pytest.mark.parametrize("placement", ["adaptive", "static"])
def test_built_mixed_432_package_passes_offload_and_gpu_contracts(builders, tmp_path, mode, placement):
    base_pkg, pool_dir = make_synthetic_rc5_base_package(tmp_path, num_layers=4, num_experts=8)
    out_pkg = tmp_path / "out_mixed"
    link_root = tmp_path / "links"

    rc = builders.pkg.main(
        [
            "--base-pkg",
            str(base_pkg),
            "--pool-dir",
            str(pool_dir),
            "--out",
            str(out_pkg),
            "--link-root",
            str(link_root),
            "--qmoe-xyz",
            "1,1,2",
            "--kl-mode",
            "dp23",
            "--context-tiers",
            "2k,8k,128k",
            "--offload-mode",
            mode,
            "--offload-placement",
            placement,
            "--total-resident-slots",
            "10",
            "--uniform-profile-slots",
        ]
    )
    assert rc == 0
    assert (link_root / "out_mixed").is_symlink()
    assert (out_pkg / "expert-profile.bin").is_file()
    validate_popularity_file(out_pkg / "expert-profile.bin")

    # Unified model.onnx uses symbolic kv_capacity / state_capacity and contrib_const_dsa_total_seq=[262152]
    m_unified = onnx.load(str(out_pkg / "model.onnx"), load_external_data=False)
    kv_in_unified = next(i for i in m_unified.graph.input if i.name == "past_key_values.0.key")
    assert kv_in_unified.type.tensor_type.shape.dim[2].dim_param == "kv_capacity"
    idx_in_unified = next(i for i in m_unified.graph.input if i.name == "past_key_values.0.index_key")
    assert idx_in_unified.type.tensor_type.shape.dim[1].dim_param == "state_capacity"

    for gname, exp_kv in (
        ("model_2k.onnx", 2312),
        ("model_8k.onnx", 8456),
        ("model_128k.onnx", 131080),
    ):
        m = onnx.load(str(out_pkg / gname), load_external_data=False)
        kv_in = next(i for i in m.graph.input if i.name == "past_key_values.0.key")
        assert kv_in.type.tensor_type.shape.dim[2].dim_value == exp_kv
        assert sum(n.op_type == "RouterGateUpProj" for n in m.graph.node) == 4
        spc = next(n for n in m.graph.node if n.op_type == "SpeculativePrefixCommit")
        assert len(spc.input) == 7 and list(spc.output) == ["fold.tail_done", "fold.ctl_out", "fold.ctx_commit_out"]
        assert "fold.ctx_b" not in {i.name for i in m.graph.input}

    m_main = onnx.load(str(out_pkg / "model.onnx"), load_external_data=False)
    cfg = json.loads((out_pkg / "genai_config.json").read_text())
    entries = cfg["model"]["decoder"]["session_options"]
    sim = simulate_session_creation(m_main, entries, model_dir=out_pkg)
    assert sim == [f"model/layers.{i}/mlp/QMoE" for i in range(4)]
    overrides = parse_node_overrides(entries["session.moe.offload.node_overrides"])
    assert sum(o["max_resident_slots"] for o in overrides) == 10
    assert sorted(o["max_resident_slots"] for o in overrides) == [2, 2, 3, 3]


def test_strp_profile_plans_and_error_handling(builders, tmp_path):
    pkg = builders.pkg
    base_pkg, _ = make_synthetic_rc5_base_package(tmp_path, num_layers=3, num_experts=8)
    prof = base_pkg / "expert-profile.bin"

    for total in range(25):
        for uniform in (False, True):
            plan = pkg.load_expert_profile_plan(prof, num_layers=3, num_experts=8, total_slots=total, uniform=uniform)
            assert sum(len(v) for v in plan.values()) == total

    with pytest.raises(ValueError, match="exceeds"):
        pkg.load_expert_profile_plan(prof, num_layers=3, num_experts=8, total_slots=25)
    with pytest.raises(ValueError, match="must not be negative"):
        pkg.load_expert_profile_plan(prof, num_layers=3, num_experts=8, total_slots=-1)


def test_strp_profile_records_are_layer_expert_pairs(builders, tmp_path):
    # The QMoE offload planner reads every ranked STRP v1 entry as two uint16 values (layer, expert).
    pkg, gb = builders.pkg, builders.gb
    base_pkg, _ = make_synthetic_rc5_base_package(tmp_path, num_layers=3, num_experts=8)
    prof = base_pkg / "expert-profile.bin"
    assert prof.stat().st_size == 24 + 3 * 8 * 4
    plan = pkg.load_expert_profile_plan(prof, num_layers=3, num_experts=8, total_slots=4, min_slots_per_layer=0)
    assert plan == {0: [0, 1], 1: [0], 2: [0]}

    # Layer 0 has 10x larger router gate norms than Layer 1; round-robin interleaving keeps cross-layer
    # allocation balanced while preserving exact descending within-layer expert norm order.
    gate_norms = {0: [10.0, 50.0, 30.0, 20.0], 1: [4.0, 0.5, 6.0, 0.1]}

    class GateLoader:
        def read_tensor(self, name):
            lid = int(name.split(".")[3])
            return torch.tensor(gate_norms[lid]).unsqueeze(1)

    written = tmp_path / "expert-profile-hf.bin"
    gb.build_expert_profile_from_hf(GateLoader(), written, num_layers=2, num_experts=4)
    assert written.stat().st_size == 24 + 2 * 4 * 4
    ranked = struct.unpack_from("<16H", written.read_bytes(), 24)
    pairs = list(zip(ranked[0::2], ranked[1::2], strict=True))
    assert pairs == [(0, 1), (1, 2), (0, 2), (1, 0), (0, 3), (1, 1), (0, 0), (1, 3)]
    plan = pkg.load_expert_profile_plan(written, num_layers=2, num_experts=4, total_slots=4, min_slots_per_layer=0)
    assert plan == {0: [1, 2], 1: [0, 2]}


def test_bank_metadata_and_weights_pool_roundtrip(builders, tmp_path):
    gb = builders.gb
    locs = {
        "model.rotary_emb.cos_cache": {
            "location": "norm_and_rope.data",
            "offset": 0,
            "length": 16777216,
            "dtype": 16,
            "dims": [262144, 32],
        },
        "model.rotary_emb.sin_cache": {
            "location": "norm_and_rope.data",
            "offset": 16777216,
            "length": 16777216,
            "dtype": 16,
            "dims": [262144, 32],
        },
        "capture.indexer_cos_cache.folded": {
            "location": "attn_consts.data",
            "offset": 0,
            "length": 33554432,
            "dtype": 16,
            "dims": [262144, 64],
        },
        "capture.indexer_sin_cache.folded": {
            "location": "attn_consts.data",
            "offset": 33554432,
            "length": 33554432,
            "dtype": 16,
            "dims": [262144, 64],
        },
        "lm_head.weight_t.qweight": {
            "location": "matmul_int8.data",
            "offset": 100,
            "length": 635699200,
            "dtype": 2,
            "dims": [248320, 80, 32],
        },
    }
    emb_w = {
        "v_model.layers.0.attn_hyper_connection.hc_norm.Add_87.folded": gb.make_bf16_tensor(
            "v_model.layers.0.attn_hyper_connection.hc_norm.Add_87.folded",
            np.ones((16,), dtype=np.uint16),
            [16],
        )
    }
    gb.save_bank_metadata_to_dir(tmp_path, locs, emb_w)
    loaded_locs, loaded_emb = gb.load_bank_metadata_from_dir(tmp_path)
    assert loaded_locs == locs
    assert set(loaded_emb) == set(emb_w)
    # Saving into a package whose bank_metadata.json is a hard link into another package must leave that package alone.
    linked = tmp_path / "linked"
    linked.mkdir()
    os.link(tmp_path / "bank_metadata.json", linked / "bank_metadata.json")
    gb.save_bank_metadata_to_dir(linked, {}, {})
    assert gb.load_bank_metadata_from_dir(linked)[0] == {}
    assert gb.load_bank_metadata_from_dir(tmp_path)[0] == locs
    gb.write_weights_pool_txt(tmp_path, locs)
    pool_text = (tmp_path / "weights_pool.txt").read_text()
    assert "qwen4_weights_pool 1" in pool_text
    assert "session dflash2 lm_head.weight_t.qweight 4" in pool_text


def test_removed_legacy_flags_and_conflicting_arguments_fail_cleanly(builders):
    pkg = builders.pkg
    with pytest.raises(SystemExit):
        pkg.main(["--migrate-shared-onnx"])
    with pytest.raises(SystemExit):
        pkg.main(["--base-pkg", "a", "--out", "b", "--prefill-chunk", "2048", "--prefill-chunk-tokens", "4096"])
    with pytest.raises(SystemExit):
        pkg.main(["--base-pkg", "a", "--out", "b", "-x", "10", "-y", "20"])


def test_precision_options_profiles_and_overrides():
    sys.path.insert(0, str(FLASH_NEXT_TOOLS_DIR))
    try:
        po = importlib.import_module("precision_options")
    finally:
        if sys.path and sys.path[0] == str(FLASH_NEXT_TOOLS_DIR):
            sys.path.pop(0)

    def parse(argv):
        ap = argparse.ArgumentParser()
        po.add_precision_cli_args(ap)
        return po.resolve_precision_config(ap.parse_args(argv))

    c_def = parse([])
    assert not c_def.is_non_default()
    assert c_def.kv_cache_dtype == "int8"
    assert c_def.rotary_cache_dtype == "bf16"

    c_fp32 = parse(["--precision-profile", "fp32"])
    assert c_fp32.is_non_default()
    assert c_fp32.kv_cache_dtype == "bf16"
    assert c_fp32.rotary_cache_dtype == "bf16"
    assert c_fp32.indexer_dtype == "fp32"
    assert c_fp32.gdn_gate_dtype == "fp32"
    assert c_fp32.gdn_precision == "fp32"
    assert c_fp32.ple_engram == "q8_0"
    assert c_fp32.ple_norm_dtype == "fp32"

    c_fp16kv = parse(["--precision-profile", "fp32_fp16kv"])
    assert c_fp16kv.is_non_default()
    assert c_fp16kv.kv_cache_dtype == "fp16"
    assert c_fp16kv.rotary_cache_dtype == "fp32"
    assert c_fp16kv.indexer_dtype == "fp32"
    assert c_fp16kv.gdn_gate_dtype == "fp32"
    assert c_fp16kv.gdn_precision == "fp32"
    assert c_fp16kv.ple_engram == "q8_0"

    c_v2 = parse(["--precision-profile", "fp32_fp16kv_v2"])
    assert c_v2.is_non_default()
    assert c_v2.kv_cache_dtype == "fp16"
    assert c_v2.qsa_qkv_dtype == "v_rc5_fp16"
    assert c_v2.ple_engram == "default"
    assert c_v2.emit_int8kv_variant is True

    c_int8kv_v2 = parse(["--precision-profile", "fp32_int8kv_v2"])
    assert c_int8kv_v2.is_non_default()
    assert c_int8kv_v2.kv_cache_dtype == "int8"
    assert c_int8kv_v2.qsa_qkv_dtype == "v_rc5_fp16"
    assert c_int8kv_v2.ple_engram == "default"
    assert c_int8kv_v2.emit_int8kv_variant is False

    c_custom = parse(["--precision-profile", "fp32", "--kv-cache-dtype", "fp16", "--ple-engram", "default"])
    assert c_custom.kv_cache_dtype == "fp16"
    assert c_custom.ple_engram == "default"
    assert c_custom.indexer_dtype == "fp32"


@pytest.fixture(scope="module")
def yarn_reference(builders):
    transformers = pytest.importorskip(
        "transformers", reason="Install qwen4/requirements-yarn.txt for reference parity"
    )
    source = Path(transformers.__file__).parent / "modeling_rope_utils.py"
    if hashlib.sha256(source.read_bytes()).hexdigest() != builders.rope.HF_ROPE_SHA256:
        pytest.skip("Install qwen4/requirements-yarn.txt for the exact optional reference")
    return builders.rope.yarn_parameters


@pytest.fixture(scope="module", autouse=True)
def export_test_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(previous, 4))
    yield
    torch.set_num_threads(previous)


def test_default_rope_preserves_original_formulas(builders):
    positions = torch.tensor([0, 1, 32767, 262143, 524288, 1048591], dtype=torch.float32)
    inv = 1.0 / (10000000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))
    phase = positions[:, None] * inv[None, :]
    cos, sin = builders.rope.target_rope(positions)
    torch.testing.assert_close(cos, torch.cos(phase), rtol=0, atol=0)
    torch.testing.assert_close(sin, torch.sin(phase), rtol=0, atol=0)
    inv_d = 1.0 / (10000.0 ** (np.arange(0, 128, 2, dtype=np.float64) / 128))
    phase_d = positions.numpy().astype(np.float64)[:, None] * inv_d[None, :]
    for actual, fn in zip(builders.rope.dflash_rope(positions), (np.cos, np.sin), strict=True):
        np.testing.assert_array_equal(actual.numpy(), fn(phase_d).astype(np.float32))


@pytest.mark.parametrize("factor", [1.0, 4.0])
def test_yarn_reference_frequencies_ramp_magnitude_and_partial_rotation(builders, yarn_reference, factor):
    cfg = builders.rope.RopeConfig(rope_type="yarn", factor=factor)
    inv, magnitude = yarn_reference(cfg)
    frequencies = 10000000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64)
    ramp = ((torch.arange(32, dtype=torch.float32) - 14) / (22 - 14)).clamp(0, 1)
    expected = (1.0 / (factor * frequencies)) * ramp + (1.0 / frequencies) * (1 - ramp)
    torch.testing.assert_close(inv, expected, rtol=0, atol=0)
    assert magnitude == (1.0 if factor == 1 else 1.138629436111989)
    positions = [0, 262143, 524288, 1048575, 1048583, 1048591]
    cos, sin = builders.rope.target_rope(positions, cfg)
    phase = torch.tensor(positions, dtype=torch.float32)[:, None] * inv[None, :]
    torch.testing.assert_close(cos, phase.cos() * magnitude, rtol=0, atol=0)
    torch.testing.assert_close(sin, phase.sin() * magnitude, rtol=0, atol=0)
    if factor == 1:
        torch.testing.assert_close(inv, 1.0 / frequencies, rtol=0, atol=0)
    q = torch.randn(len(positions), 256, generator=torch.Generator().manual_seed(7))
    rotated = q.clone()
    rotated[:, :32] = q[:, :32] * cos - q[:, 32:64] * sin
    rotated[:, 32:64] = q[:, 32:64] * cos + q[:, :32] * sin
    torch.testing.assert_close(rotated[:, 64:], q[:, 64:], rtol=0, atol=0)
    complex_q = torch.complex(q[:, :32], q[:, 32:64])
    expected_q = complex_q * torch.complex(cos, sin)
    torch.testing.assert_close(rotated[:, :32], expected_q.real)
    torch.testing.assert_close(rotated[:, 32:64], expected_q.imag)


@pytest.mark.parametrize(
    "values",
    [
        {"rope_type": "unknown"},
        {"rope_type": "yarn", "factor": float("nan")},
        {"rope_type": "yarn", "factor": 0.5},
        {"head_dim": 64},
        {"partial_rotary_factor": 1.0},
        {"mrope_sections": [16, 16]},
        {"factor": 4.0},
        {"unknown": 1},
    ],
)
def test_invalid_rope_configuration_is_rejected(builders, values):
    with pytest.raises(ValueError):
        builders.rope.RopeConfig.from_dict(values)


@pytest.mark.parametrize("context", [4096, 131072, 524288, 1048576])
@pytest.mark.parametrize("layout", ["unified", "fixed"])
def test_context_capacity_graph_and_selection_contract(builders, context, layout):
    cap = builders.rope.ContextCapacity(context, layout)
    assert (cap.kv_capacity, cap.state_capacity, cap.positional_rows) == (
        context + 8,
        (context + 8) // 4 + 1,
        context + 16,
    )
    gb, pkg = builders.gb, builders.pkg
    graph = gb.build_target_model_proto({}, {}, kv_capacity=cap.kv_capacity, state_capacity=cap.state_capacity)
    if layout == "unified":
        pkg.ensure_unified_dynamic_cache_model(graph)
    elif context == 1048576:
        assert cap.graph_filename == "model_1m.onnx"
    for vi in [*graph.graph.input, *graph.graph.output]:
        dims = vi.type.tensor_type.shape.dim
        if vi.name in ("past_position_ids", "present_position_ids"):
            assert dims[1].dim_value == cap.kv_capacity if layout == "fixed" else dims[1].dim_param == "kv_capacity"
        elif vi.name.endswith((".key", ".value")):
            assert dims[2].dim_value == cap.kv_capacity if layout == "fixed" else dims[2].dim_param == "kv_capacity"
        elif vi.name.endswith(".index_key"):
            assert (
                dims[1].dim_value == cap.state_capacity if layout == "fixed" else dims[1].dim_param == "state_capacity"
            )
    indexers = [n for n in graph.graph.node if n.op_type == "PackedSparseAttentionIndexer"]
    assert len(indexers) == 12
    assert all(next(a.i for a in n.attribute if a.name == "state_capacity") == cap.state_capacity for n in indexers)
    assert {p.key: p.value for p in graph.metadata_props}["experiment.fixed_kv_capacity"] == str(cap.kv_capacity)
    assert numpy_helper.to_array(
        next(t for t in graph.graph.initializer if t.name == "contrib_const_dsa_total_seq")
    ) == [cap.kv_capacity]
    assert all(
        next(a.f for a in n.attribute if a.name == "scale") == 0.0625
        for n in graph.graph.node
        if n.op_type == "DynamicSparseAttention"
    )
    tier = pkg.build_context_tier_model(graph, 4104, 1027)
    assert all(
        next(a.i for a in n.attribute if a.name == "state_capacity") == 1027
        for n in tier.graph.node
        if n.op_type == "PackedSparseAttentionIndexer"
    )
    config = pkg.default_base_genai_config()
    pkg.configure_rc5_genai_config(config, has_int3_layers=True, capacity=cap, prefill_chunk=512)
    assert config["model"]["decoder"]["num_attention_heads"] == 24
    assert config["model"]["decoder"]["filename"] == cap.graph_filename
    assert config["model"]["context_length"] == config["search"]["max_length"] == context
    assert config["model"]["qwen4_graph"]["kv_capacity"] == cap.kv_capacity
    assert config["runtime_profiles"] == []
    if layout == "fixed":
        assert "dynamic_batching" not in config["engine"]
    else:
        assert config["engine"]["dynamic_batching"]["num_blocks"] == context // 256 + pkg.DFLASH2_RESERVED_BLOCKS


def test_positional_serialization_pool_and_stale_reuse(builders, tmp_path, yarn_reference):
    gb, rope = builders.gb, builders.rope
    cfg = rope.RopeConfig(rope_type="yarn", factor=4)
    cap = rope.ContextCapacity(513, "fixed")
    locs = {}
    gb.build_reused_position_tables(tmp_path, locs, cfg, cap.positional_rows, cap.positional_rows)
    declared = rope.position_config(cfg, cap.positional_rows, cap.positional_rows, cap)
    gb.save_bank_metadata_to_dir(tmp_path, locs, {}, declared)
    assert rope.validate_reused_positions(tmp_path, locs) == declared
    mapped = {
        name: np.memmap(
            tmp_path / meta["location"], mode="r", dtype="<u2", offset=meta["offset"], shape=tuple(meta["dims"])
        )
        for name, meta in locs.items()
    }
    for source, duplicate in zip(rope.TARGET_NAMES[:2], rope.TARGET_NAMES[2:], strict=True):
        np.testing.assert_array_equal(mapped[duplicate], np.concatenate((mapped[source], mapped[source]), axis=1))
    for name in rope.DRAFT_NAMES:
        expected = rope.dflash_rope(np.arange(cap.positional_rows))[rope.DRAFT_NAMES.index(name)]
        np.testing.assert_array_equal(mapped[name], expected.to(torch.bfloat16).view(torch.uint16).numpy())
    locs["lm_head.weight_t.qweight"] = dict(location="unused.data", offset=0, length=1, dtype=2, dims=[1])
    gb.write_weights_pool_txt(tmp_path, locs)
    pool_lines = (tmp_path / "weights_pool.txt").read_text().splitlines()
    for index, name in enumerate(rope.TARGET_NAMES):
        fields = pool_lines[index + 1].split()
        meta = locs[name]
        assert fields[3:5] == [str(meta["offset"]), str(meta["length"])]
        assert fields[6:9] == [str(cap.positional_rows), str(meta["dims"][1]), meta["location"]]
    bad = copy.deepcopy(locs)
    bad[rope.TARGET_NAMES[0]]["length"] -= 2
    with pytest.raises(ValueError, match="external data"):
        rope.validate_reused_positions(tmp_path, bad)
    declared["target_rows"] -= 1
    gb.save_bank_metadata_to_dir(tmp_path, locs, {}, declared)
    with pytest.raises(ValueError, match="coverage metadata"):
        rope.validate_reused_positions(tmp_path, locs)
    declared["target_rows"] += 1
    gb.save_bank_metadata_to_dir(tmp_path, locs, {}, declared)
    del mapped
    with open(tmp_path / "position_tables.data", "r+b") as stream:
        stream.write(b"\xff\xff")
    with pytest.raises(ValueError, match="Stale or unqualified"):
        rope.validate_reused_positions(tmp_path, locs)


def test_legacy_reuse_requires_actual_standard_rope_bytes(builders, tmp_path):
    gb, rope = builders.gb, builders.rope
    locations = {}
    gb.build_reused_position_tables(tmp_path, locations, rope.RopeConfig(), 257, 261)
    assert rope.validate_reused_positions(tmp_path, locations)["target_rows"] == 257


def test_capacity_metadata_survives_tier_and_unified_conversion(builders):
    pkg, rope = builders.pkg, builders.rope
    cap = rope.ContextCapacity(1048576, "fixed")
    graph = builders.gb.build_target_model_proto({}, {}, kv_capacity=cap.kv_capacity, state_capacity=cap.state_capacity)
    props = {p.key: p.value for p in graph.metadata_props}
    props["qwen4.position_config"] = json.dumps(
        rope.position_config(rope.RopeConfig(), cap.positional_rows, cap.positional_rows, cap)
    )
    helper.set_model_props(graph, props)
    pkg.ensure_unified_dynamic_cache_model(graph)
    positions = json.loads({p.key: p.value for p in graph.metadata_props}["qwen4.position_config"])
    assert positions["capacity"] == rope.ContextCapacity(1048576, "unified").to_dict()
    tier = pkg.build_context_tier_model(graph, 4104, 1027)
    positions = json.loads({p.key: p.value for p in tier.metadata_props}["qwen4.position_config"])
    assert positions["capacity"] == rope.ContextCapacity(4096, "fixed").to_dict()
    with pytest.raises(ValueError, match="exceeds positional coverage"):
        pkg.build_context_tier_model(graph, 2097160, 524291)


@pytest.mark.parametrize("existing_output", [False, True])
def test_legacy_base_package_explicit_capacity_is_rejected_before_output_mutation(builders, tmp_path, existing_output):
    pkg, rope = builders.pkg, builders.rope
    source, pool = make_synthetic_rc5_base_package(tmp_path)
    cap = rope.ContextCapacity(1048576, "unified")
    model_path = source / "model.onnx"
    model = onnx.load(model_path, load_external_data=False)
    pkg.ensure_unified_dynamic_cache_model(model, cap.kv_capacity, cap.state_capacity)
    props = {p.key: p.value for p in model.metadata_props}
    props["qwen4.position_config"] = json.dumps(
        rope.position_config(rope.RopeConfig(rope_type="yarn", factor=4), cap.positional_rows, cap.positional_rows, cap)
    )
    helper.set_model_props(model, props)
    onnx.save_model(model, model_path, save_as_external_data=False)
    config_path = source / "genai_config.json"
    config = json.loads(config_path.read_text())
    pkg.configure_rc5_genai_config(config, has_int3_layers=True, capacity=cap, prefill_chunk=512)
    config_path.write_text(json.dumps(config))
    out = tmp_path / "output"
    if existing_output:
        out.mkdir()
        (out / "keep").write_text("unchanged")
    before = snapshot(tmp_path)
    with pytest.raises(ValueError, match="explicit-capacity.*--reuse-banks-from"):
        pkg.build_rc5_package(out, base_pkg=source, pool_dir=pool, x_int4=1, y_int3=1, z_int2=2, kl_mode="dp23")
    assert snapshot(tmp_path) == before


def test_legacy_graph_section_is_normalized_before_capacity_overrides(builders):
    pkg, rope = builders.pkg, builders.rope
    cap = rope.ContextCapacity(1048576, "unified")
    legacy = {
        "model": {
            "type": "qwen38_flash_graph",
            "decoder": {"filename": "model.onnx", "session_options": {}},
            "qwen38_graph": {"kv_capacity": 33032, "ple_table": "ple_table.txt", "prefill": {"enabled": True}},
        }
    }
    config = copy.deepcopy(legacy)
    changes = pkg.configure_rc5_genai_config(config, has_int3_layers=True, capacity=cap, prefill_chunk=512)
    model = config["model"]
    assert "qwen38_graph" not in model
    assert model["type"] == "qwen4_graph"
    assert model["qwen4_graph"]["kv_capacity"] == cap.kv_capacity
    assert model["qwen4_graph"]["ple_table"] == "ple_table.txt"
    assert "renamed model.qwen38_graph to model.qwen4_graph" in changes

    both = copy.deepcopy(legacy)
    both["model"]["qwen4_graph"] = {"kv_capacity": 4096}
    with pytest.raises(ValueError, match="both qwen4_graph and qwen38_graph"):
        pkg.configure_rc5_genai_config(both, has_int3_layers=True, capacity=cap, prefill_chunk=512)


def test_legacy_explicit_capacity_package_clean_rebuild_emits_one_graph_section(builders, tmp_path):
    pkg, rope = builders.pkg, builders.rope
    source, _ = make_synthetic_rc5_base_package(tmp_path)
    cap = rope.ContextCapacity(1048576, "unified")
    model = onnx.load(source / "model.onnx", load_external_data=False)
    pkg.ensure_unified_dynamic_cache_model(model, cap.kv_capacity, cap.state_capacity)
    props = {p.key: p.value for p in model.metadata_props}
    props.pop("qwen4.position_config", None)
    props["qwen38.position_config"] = json.dumps(
        rope.position_config(rope.RopeConfig(rope_type="yarn", factor=4), cap.positional_rows, cap.positional_rows, cap)
    )
    helper.set_model_props(model, props)
    onnx.save_model(model, source / cap.graph_filename, save_as_external_data=False)
    config_path = source / "genai_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    pkg.configure_rc5_genai_config(config, has_int3_layers=True, capacity=cap, prefill_chunk=512)
    config["model"]["type"] = "qwen38_flash_graph"
    config["model"]["qwen38_graph"] = config["model"].pop("qwen4_graph")
    config["model"]["qwen38_graph"]["kv_capacity"] = 33032
    config_path.write_text(json.dumps(config), encoding="utf-8")

    out = tmp_path / "clean"
    assert pkg.main(["--clean-from", str(source), "--out", str(out)]) == 0
    model_sec = json.loads((out / "genai_config.json").read_text(encoding="utf-8"))["model"]
    assert "qwen38_graph" not in model_sec
    assert model_sec["type"] == "qwen4_graph"
    assert model_sec["decoder"]["filename"] == cap.graph_filename
    assert model_sec["qwen4_graph"]["kv_capacity"] == cap.kv_capacity
    assert model_sec["qwen4_graph"]["plane_library"] == ""


def test_plane_lib_replacement_is_the_configured_plane_of_a_legacy_base_package(builders, tmp_path):
    pkg = builders.pkg
    base_pkg, pool_dir = make_synthetic_rc5_base_package(tmp_path / "src")
    base_cfg = json.loads((base_pkg / "genai_config.json").read_text(encoding="utf-8"))
    base_cfg["model"]["type"] = "qwen38_flash_graph"
    base_cfg["model"]["qwen38_graph"] = base_cfg["model"].pop("qwen4_graph")
    base_cfg["model"]["qwen38_graph"]["plane_library"] = "provider/libqwen38_plane.so"
    (base_pkg / "genai_config.json").write_text(json.dumps(base_cfg), encoding="utf-8")
    (base_pkg / "provider" / "libqwen38_plane.so").write_bytes(b"old plane")
    replacement = tmp_path / "libqwen4_plane.so"
    replacement.write_bytes(b"new plane")

    out = tmp_path / "out"
    argv = ["--base-pkg", str(base_pkg), "--pool-dir", str(pool_dir), "--out", str(out)]
    argv += ["--qmoe-xyz", "1,1,2", "--kl-mode", "dp23", "--plane-lib", str(replacement)]
    assert pkg.main(argv) == 0
    model_sec = json.loads((out / "genai_config.json").read_text(encoding="utf-8"))["model"]
    assert "qwen38_graph" not in model_sec
    assert model_sec["qwen4_graph"]["plane_library"] == pkg.PACKAGED_PLANE_LIBRARY == "provider/libqwen4_plane.so"
    assert (out / "provider" / "libqwen38_plane.so").read_bytes() == b"old plane"
    assert (out / model_sec["qwen4_graph"]["plane_library"]).read_bytes() == b"new plane"


@pytest.mark.parametrize("script", ["build_package.py", "build_package_gguf.py"])
def test_qwen4_legacy_entry_points_forward_the_builder_scripts(tmp_path, script):
    shim = REPO_ROOT / "tools" / "python" / "qwen38_flash_next" / script
    result = subprocess.run(
        [sys.executable, str(shim), "--help"], capture_output=True, text=True, cwd=tmp_path, timeout=600, check=False
    )
    assert result.returncode == 0, result.stderr
    assert f"qwen38_flash_next/{script} is deprecated" in result.stderr
    assert result.stdout.startswith("usage:")
    assert "--out" in result.stdout


def test_qwen4_legacy_entry_points_reexport_the_model_builder_and_loader_modules(tmp_path):
    pytest.importorskip("transformers")
    pytest.importorskip("onnx_ir")
    pytest.importorskip("onnxruntime")
    check = textwrap.dedent(
        f"""
        import sys
        sys.path.insert(0, {str(REPO_ROOT / "src" / "python" / "py")!r})
        import models.builders.qwen3_8 as old
        import models.builders.qwen4 as new
        from models.builders.qwen3_8 import text
        from models.builders.qwen3_8.model import Qwen4ExpModel
        from models.loaders.qwen3_8 import Qwen38EngramLoader, Qwen38ModeloptModel
        from models.loaders.engram import Qwen4EngramLoader
        from models.loaders.qwen4 import Qwen4ModeloptModel
        assert old.__all__ == new.__all__
        assert all(getattr(old, name) is getattr(new, name) for name in new.__all__)
        assert text.Qwen4ExpTextModel is new.Qwen4ExpTextModel and Qwen4ExpModel is new.Qwen4ExpModel
        import importlib
        for module_name in ("embedding", "engram", "graph", "model", "mtp", "text", "vision"):
            old_module = importlib.import_module("models.builders.qwen3_8." + module_name)
            new_module = importlib.import_module("models.builders.qwen4." + module_name)
            assert all(getattr(old_module, name) is getattr(new_module, name) for name in old_module.__all__)
        assert Qwen38ModeloptModel is Qwen4ModeloptModel and Qwen38EngramLoader is Qwen4EngramLoader
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", check], capture_output=True, text=True, cwd=tmp_path, timeout=600, check=False
    )
    assert result.returncode == 0, result.stderr


def test_cache_cannot_write_into_reuse_source(builders, tmp_path):
    source, out = tmp_path / "source", tmp_path / "output"
    source.mkdir()
    out.mkdir()
    marker = out / "keep"
    marker.write_text("unchanged")
    with pytest.raises(ValueError, match="all model/checkpoint directories"):
        builders.pkg.build_rc5_package(
            out,
            x_int4=2,
            y_int3=14,
            z_int2=32,
            reuse_banks_from=source,
            capacity=builders.rope.ContextCapacity(1048576, "fixed"),
            tactic_cache_dir=source / "cache",
        )
    assert marker.read_text() == "unchanged"


def test_precision_overrides_fail_before_output_mutation(builders, tmp_path):
    out = tmp_path / "existing"
    out.mkdir()
    marker = out / "keep"
    marker.write_text("unchanged")
    with pytest.raises(SystemExit) as exc:
        builders.pkg.main(
            [
                "--out",
                str(out),
                "--max-context-length",
                "1048576",
                "--cache-layout",
                "fixed",
                "--precision-profile",
                "fp32",
            ]
        )
    assert exc.value.code == 2
    assert marker.read_text() == "unchanged"
    (out / "package_manifest.json").write_text(json.dumps({"position_config": {"capacity": 1048576}}))
    po = importlib.import_module("precision_options")
    with pytest.raises(ValueError, match="not qualified"):
        po.apply_precision_config_to_package(out, po.PrecisionConfig(profile="fp32"))
    assert marker.read_text() == "unchanged"


def test_unqualified_yarn_reference_is_rejected(builders, tmp_path, monkeypatch):
    (tmp_path / "modeling_rope_utils.py").write_text("raise RuntimeError('must not execute')")
    monkeypatch.setattr(
        builders.rope.importlib.util, "find_spec", lambda _: types.SimpleNamespace(origin=str(tmp_path / "__init__.py"))
    )
    with pytest.raises(ValueError, match="Unqualified Transformers"):
        builders.rope.yarn_parameters(builders.rope.RopeConfig(rope_type="yarn", factor=4))


def test_actual_1m_prototype_graph_and_all_positional_rows(builders, yarn_reference):
    root = os.environ.get("QWEN4_REFERENCE_PACKAGE")
    if not root:
        pytest.skip("Set QWEN4_REFERENCE_PACKAGE to the read-only validated 1M package")
    root = Path(root)
    gb, pkg, rope = builders.gb, builders.pkg, builders.rope
    cfg = rope.RopeConfig(rope_type="yarn", factor=4)
    cap = rope.ContextCapacity(1048576, "fixed")
    locations, embedded = gb.load_bank_metadata_from_dir(root)
    original_config = json.loads((root / "genai_config.json").read_text())
    original = onnx.load(root / original_config["model"]["decoder"]["filename"], load_external_data=False)
    generated = gb.build_target_model_proto(
        locations, embedded, kv_capacity=cap.kv_capacity, state_capacity=cap.state_capacity
    )
    selection = pkg.select_qmoe_layers_by_kl(2, 14, 32, kl_mode="dp23")
    pkg.rewrite_qmoe_layers(generated, *selection[:3])

    def key(n):
        return n.domain, n.op_type, list(n.input), list(n.output), sorted(a.SerializeToString() for a in n.attribute)

    assert {n.name: key(n) for n in generated.graph.node} == {n.name: key(n) for n in original.graph.node}
    assert list(generated.graph.input) == list(original.graph.input)
    assert list(generated.graph.output) == list(original.graph.output)
    original_inits = {t.name: t for t in original.graph.initializer}
    assert set(original_inits) == {t.name for t in generated.graph.initializer}
    for tensor in generated.graph.initializer:
        expected = original_inits[tensor.name]
        if tensor.data_location == TensorProto.EXTERNAL:
            assert tensor == expected
        else:
            np.testing.assert_array_equal(numpy_helper.to_array(tensor), numpy_helper.to_array(expected))
    for names in (rope.TARGET_NAMES, rope.DRAFT_NAMES):
        for index, name in enumerate(names):
            meta = locations[name]
            assert meta["dims"][0] == cap.positional_rows
            actual = np.memmap(
                root / meta["location"], mode="r", dtype="<u2", offset=meta["offset"], shape=tuple(meta["dims"])
            )
            for start in range(0, cap.positional_rows, 4096):
                positions = np.arange(start, min(start + 4096, cap.positional_rows))
                values = rope.target_rope(positions, cfg) if names == rope.TARGET_NAMES else rope.dflash_rope(positions)
                expected = values[index % 2].to(torch.bfloat16)
                if names == rope.TARGET_NAMES and index >= 2:
                    expected = torch.cat((expected, expected), dim=-1)
                np.testing.assert_array_equal(
                    actual[start : start + len(positions)], expected.view(torch.uint16).numpy()
                )


def test_exported_package_against_1m_prototype(builders):
    reference = os.environ.get("QWEN4_REFERENCE_PACKAGE")
    exported = os.environ.get("QWEN4_EXPORTED_PACKAGE")
    if not reference or not exported:
        pytest.skip("Set QWEN4_REFERENCE_PACKAGE and QWEN4_EXPORTED_PACKAGE for complete-package qualification")
    reference, exported = Path(reference), Path(exported)
    cfg_ref = json.loads((reference / "genai_config.json").read_text())
    cfg = json.loads((exported / "genai_config.json").read_text())
    positional = set(builders.rope.TARGET_NAMES + builders.rope.DRAFT_NAMES)
    assert cfg["model"]["context_length"] == cfg["search"]["max_length"] == 1048576
    assert cfg["model"]["qwen4_graph"]["kv_capacity"] == 1048584
    assert cfg["model"]["decoder"]["filename"] == "model_1m.onnx"
    assert cfg["model"]["decoder"]["num_attention_heads"] == 24
    assert cfg["runtime_profiles"] == [] and "dynamic_batching" not in cfg["engine"]
    assert sorted(p.name for p in exported.glob("model*.onnx")) == ["model_1m.onnx"]
    all_initializers = {}
    for section in ("decoder", "dflash2", "embedding"):
        expected = onnx.load(reference / cfg_ref["model"][section]["filename"], load_external_data=False)
        actual = onnx.load(exported / cfg["model"][section]["filename"], load_external_data=False)

        def node_key(n):
            return (
                n.domain,
                n.op_type,
                list(n.input),
                list(n.output),
                sorted(a.SerializeToString() for a in n.attribute),
            )

        if section == "embedding":
            # The procedural embedding only changes names, independent Gather ordering and explicit axis=0.
            def embedding_contract(model):
                values = {t.name: ("initializer", t.name) for t in model.graph.initializer}
                values.update({v.name: ("input", v.name) for v in model.graph.input})
                for node in model.graph.node:
                    attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
                    if node.op_type == "Gather":
                        attrs.setdefault("axis", 0)
                    signature = (
                        node.domain,
                        node.op_type,
                        tuple(sorted(attrs.items())),
                        tuple(values[name] for name in node.input),
                    )
                    for index, name in enumerate(node.output):
                        values[name] = signature, index
                return {v.name: values[v.name] for v in model.graph.output}

            assert len(actual.graph.node) == len(expected.graph.node) == 5
            assert embedding_contract(actual) == embedding_contract(expected)
        else:
            assert {n.name: node_key(n) for n in actual.graph.node} == {
                n.name: node_key(n) for n in expected.graph.node
            }
        assert list(actual.graph.input) == list(expected.graph.input)
        assert list(actual.graph.output) == list(expected.graph.output)
        expected_inits = {t.name: t for t in expected.graph.initializer}
        assert set(expected_inits) == {t.name for t in actual.graph.initializer}
        all_initializers.update({t.name: t for t in actual.graph.initializer})
        for tensor in actual.graph.initializer:
            other = expected_inits[tensor.name]
            assert tensor.data_type == other.data_type and list(tensor.dims) == list(other.dims)
            if tensor.data_location != TensorProto.EXTERNAL:
                np.testing.assert_array_equal(numpy_helper.to_array(tensor), numpy_helper.to_array(other))
                continue
            desc = {e.key: e.value for e in tensor.external_data}
            path = exported / desc["location"]
            offset, length = int(desc["offset"]), int(desc["length"])
            assert path.resolve().is_relative_to(exported.resolve()) and not path.is_symlink()
            assert path.stat().st_nlink == 1
            assert 0 <= offset < offset + length <= path.stat().st_size
            if tensor.name not in positional:
                assert tensor == other
                continue
            desc_ref = {e.key: e.value for e in other.external_data}
            a = np.memmap(path, mode="r", dtype="<u2", offset=offset, shape=tuple(tensor.dims))
            b = np.memmap(
                reference / desc_ref["location"],
                mode="r",
                dtype="<u2",
                offset=int(desc_ref["offset"]),
                shape=tuple(other.dims),
            )
            for start in range(0, tensor.dims[0], 4096):
                np.testing.assert_array_equal(a[start : start + 4096], b[start : start + 4096])
        if section == "decoder":
            props = {p.key: p.value for p in actual.metadata_props}
            assert props["experiment.fixed_kv_capacity"] == "1048584"
            assert json.loads(props["qwen4.position_config"])["capacity"]["state_capacity"] == 262147
    pools = {}
    for line in (exported / "weights_pool.txt").read_text().splitlines()[1:]:
        fields = line.split()
        if fields[0] == "pool":
            pools[fields[1]] = fields
        else:
            tensor = all_initializers[fields[2]]
            desc = {e.key: e.value for e in tensor.external_data}
            entry = pools[fields[3]]
            assert entry[2:5] == [str(tensor.data_type), desc["offset"], desc["length"]]
            assert list(map(int, entry[6:-1])) == list(tensor.dims)
            assert entry[-1] == desc["location"]
    for section in ("decoder", "dflash2"):
        options = cfg["model"][section]["session_options"]
        assert options["ep.cuda.gemm_tactic_cache_to_model"] == "0"
        assert not Path(options["ep.cuda.gemm_tactic_cache_dir"]).resolve().is_relative_to(exported.resolve())


@pytest.fixture(params=["sendfile", "buffered"])
def file_range_copy(request, monkeypatch):
    """Runs a consolidation test with os.sendfile and with the buffered copy that Windows and macOS use."""
    if request.param == "sendfile" and not (sys.platform.startswith("linux") and hasattr(os, "sendfile")):
        pytest.skip("os.sendfile copies into regular files only on Linux")
    package_io = sys.modules[import_precision_options().append_file_range.__module__]
    monkeypatch.setattr(package_io, "USE_SENDFILE", request.param == "sendfile")
    # A small chunk makes the buffered copy loop over several reads and writes per range.
    monkeypatch.setattr(package_io, "COPY_CHUNK_BYTES", 64)
    return request.param


def test_consolidate_package_external_data_merges_and_page_aligns(tmp_path, file_range_copy):
    sys.path.insert(0, str(FLASH_NEXT_TOOLS_DIR))
    try:
        po = importlib.import_module("precision_options")
    finally:
        if sys.path and sys.path[0] == str(FLASH_NEXT_TOOLS_DIR):
            sys.path.pop(0)

    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "bank_a.data").write_bytes(b"A" * 100)
    (pkg / "bank_b.data").write_bytes(b"B" * 200)

    def make_ext_init(name, loc, offset, length):
        t = onnx.TensorProto()
        t.name = name
        t.data_type = TensorProto.UINT8
        t.dims.extend([length])
        t.data_location = TensorProto.EXTERNAL
        for k, v in (("location", loc), ("offset", str(offset)), ("length", str(length))):
            kv = t.external_data.add()
            kv.key = k
            kv.value = v
        return t

    inits = [
        make_ext_init("w_a", "bank_a.data", 0, 100),
        make_ext_init("w_b", "bank_b.data", 0, 200),
        numpy_helper.from_array(np.array([1.0, 2.0], dtype=np.float32), name="node_GuardedDSA_3_k_scale"),
    ]
    g = helper.make_graph([], "test_g", [], [], initializer=inits)
    m = helper.make_model(g)
    onnx.save(m, str(pkg / "model.onnx"))
    onnx.save(m, str(pkg / "model_int8kv.onnx"))
    (pkg / "weights_pool.txt").write_text("qwen4_weights_pool 1\nsession dflash2 w_a 4\n")

    res = po.consolidate_package_external_data(pkg, target_data_name="model.onnx.data")
    assert res["consolidated"] is True and len(res["removed_files"]) == 2
    assert (pkg / "model.onnx.data").is_file()
    assert not (pkg / "bank_a.data").exists()
    assert not (pkg / "bank_b.data").exists()

    raw = (pkg / "model.onnx.data").read_bytes()
    assert raw[0:100] == b"A" * 100
    assert raw[4096:4296] == b"B" * 200

    for fname in ("model.onnx", "model_int8kv.onnx"):
        m_loaded = onnx.load(str(pkg / fname), load_external_data=False)
        ext_map = {
            init.name: {kv.key: kv.value for kv in init.external_data}
            for init in m_loaded.graph.initializer
            if init.data_location == TensorProto.EXTERNAL
        }
        assert ext_map["w_a"] == {"location": "model.onnx.data", "offset": "0", "length": "100"}
        assert ext_map["w_b"] == {"location": "model.onnx.data", "offset": "4096", "length": "200"}


def import_precision_options():
    sys.path.insert(0, str(FLASH_NEXT_TOOLS_DIR))
    try:
        return importlib.import_module("precision_options")
    finally:
        if sys.path and sys.path[0] == str(FLASH_NEXT_TOOLS_DIR):
            sys.path.pop(0)


def external_locations(path: Path) -> dict[str, dict[str, str]]:
    m = onnx.load(str(path), load_external_data=False)
    return {
        init.name: {kv.key: kv.value for kv in init.external_data}
        for init in m.graph.initializer
        if init.data_location == TensorProto.EXTERNAL
    }


def external_initializer(name: str, location: str, offset: int, length: int) -> TensorProto:
    t = TensorProto()
    t.name = name
    t.data_type = TensorProto.UINT8
    t.dims.extend([length])
    t.data_location = TensorProto.EXTERNAL
    for k, v in (("location", location), ("offset", str(offset)), ("length", str(length))):
        kv = t.external_data.add()
        kv.key, kv.value = k, v
    return t


def test_precision_options_and_package_io_do_not_import_the_builders():
    for module in ("precision_options.py", "package_io.py"):
        tree = ast.parse((FLASH_NEXT_TOOLS_DIR / module).read_text())
        imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        imported |= {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        assert not imported & {"build_package", "build_package_gguf"}, module


def test_consolidation_relocates_existing_target_data_file(tmp_path, file_range_copy):
    po = import_precision_options()
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "model.onnx.data").write_bytes(b"T" * 300)
    (pkg / "bank_a.data").write_bytes(b"A" * 100)

    inits = [
        external_initializer("w_t", "model.onnx.data", 100, 200),
        external_initializer("w_a", "bank_a.data", 0, 100),
    ]
    onnx.save(helper.make_model(helper.make_graph([], "g", [], [], initializer=inits)), str(pkg / "model.onnx"))
    tier = [external_initializer("w_a", "bank_a.data", 0, 100)]
    onnx.save(helper.make_model(helper.make_graph([], "g", [], [], initializer=tier)), str(pkg / "model_2k.onnx"))

    res = po.consolidate_package_external_data(pkg)
    assert res["consolidated"] is True and res["removed_files"] == ["bank_a.data"]
    raw = (pkg / "model.onnx.data").read_bytes()
    locs = external_locations(pkg / "model.onnx")
    for name, payload in (("w_t", b"T" * 200), ("w_a", b"A" * 100)):
        assert locs[name]["location"] == "model.onnx.data"
        off, length = int(locs[name]["offset"]), int(locs[name]["length"])
        assert raw[off : off + length] == payload
    assert external_locations(pkg / "model_2k.onnx")["w_a"] == locs["w_a"]
    assert po.consolidate_package_external_data(pkg) == {"consolidated": False}


def test_consolidation_failure_removes_partial_output_and_leaves_package_untouched(tmp_path, file_range_copy):
    po = import_precision_options()
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "bank_a.data").write_bytes(b"A" * 100)
    (pkg / "bank_b.data").write_bytes(b"B" * 50)  # the graph below claims 200 bytes
    inits = [external_initializer("w_a", "bank_a.data", 0, 100), external_initializer("w_b", "bank_b.data", 0, 200)]
    onnx.save(helper.make_model(helper.make_graph([], "g", [], [], initializer=inits)), str(pkg / "model.onnx"))
    before = snapshot(pkg)

    with pytest.raises(RuntimeError, match=r"bank_b\.data ends at byte 50, 150 bytes short"):
        po.consolidate_package_external_data(pkg)
    assert snapshot(pkg) == before


def test_consolidated_precision_build_rewrites_every_graph_and_keeps_base_package_intact(builders, tmp_path):
    base_pkg, pool_dir = make_synthetic_rc5_base_package(tmp_path, num_layers=4, num_experts=8)
    shared = TensorProto()
    shared.name = "dflash2.shared_scales"
    shared.data_type = TensorProto.UINT8
    shared.dims.extend([16])
    shared.data_location = TensorProto.EXTERNAL
    for k, v in (("location", "qmoe_scales.data"), ("offset", "0"), ("length", "16")):
        kv = shared.external_data.add()
        kv.key, kv.value = k, v
    dflash = helper.make_model(helper.make_graph([], "dflash2", [], [], initializer=[shared]))
    onnx.save(dflash, str(base_pkg / "dflash2.onnx"))
    before = snapshot(base_pkg)

    out_pkg = tmp_path / "out_consolidated"
    rc = builders.pkg.main(
        [
            "--base-pkg",
            str(base_pkg),
            "--pool-dir",
            str(pool_dir),
            "--out",
            str(out_pkg),
            "--qmoe-xyz",
            "1,1,2",
            "--kl-mode",
            "dp23",
            "--context-tiers",
            "2k,8k",
            "--consolidate-data-files",
        ]
    )
    assert rc == 0
    assert snapshot(base_pkg) == before
    assert not (out_pkg / "qmoe_scales.data").exists()
    for gname in ("model.onnx", "model_2k.onnx", "model_8k.onnx", "dflash2.onnx"):
        locs = external_locations(out_pkg / gname)
        expected = "dflash2.onnx.data" if gname == "dflash2.onnx" else "model.onnx.data"
        assert locs and {e["location"] for e in locs.values()} == {expected}, gname
    assert external_locations(out_pkg / "model_2k.onnx") == external_locations(out_pkg / "model.onnx")
    assert external_locations(base_pkg / "dflash2.onnx")["dflash2.shared_scales"]["location"] == "qmoe_scales.data"


def test_precision_build_from_base_package_keeps_its_bank_metadata_intact(builders, tmp_path):
    gb, rope_mod = builders.gb, builders.rope
    base_pkg, pool_dir = make_synthetic_rc5_base_package(tmp_path, num_layers=4, num_experts=8)
    rows = 16
    locs: dict[str, dict] = {}
    gb.build_reused_position_tables(base_pkg, locs, rope_mod.DEFAULT_ROPE, rows, rows)
    positions = rope_mod.position_config(rope_mod.DEFAULT_ROPE, rows, rows, None)
    gb.save_bank_metadata_to_dir(base_pkg, locs, {}, positions)
    model = onnx.load(str(base_pkg / "model.onnx"))
    for name in ("model.rotary_emb.cos_cache", "model.rotary_emb.sin_cache"):
        meta = locs[name]
        model.graph.initializer.append(
            gb.make_ext_init(name, meta["location"], meta["offset"], meta["length"], meta["dtype"], meta["dims"])
        )
        model.graph.node.append(helper.make_node("Identity", [name], [f"{name}.out"], name=f"use_{name}"))
    onnx.save(model, str(base_pkg / "model.onnx"))
    before = snapshot(base_pkg)

    # Without --consolidate-data-files, the conversion re-synchronizes the output's bank_metadata.json, which starts out
    # as a hard link of the base package's file.
    out_pkg = tmp_path / "out_fp32_rotary"
    rc = builders.pkg.main(
        [
            "--base-pkg",
            str(base_pkg),
            "--pool-dir",
            str(pool_dir),
            "--out",
            str(out_pkg),
            "--qmoe-xyz",
            "1,1,2",
            "--kl-mode",
            "dp23",
            "--rotary-cache-dtype",
            "fp32",
            "--external-data-layout",
            "separate",
        ]
    )
    assert rc == 0
    assert snapshot(base_pkg) == before
    out_locs, _ = gb.load_bank_metadata_from_dir(out_pkg)
    assert out_locs["model.rotary_emb.cos_cache"]["location"] == "attn_consts.data"
    assert out_locs["model.rotary_emb.cos_cache"]["dtype"] == TensorProto.FLOAT


def test_base_package_cli_publishes_only_after_every_requested_step(builders, tmp_path, monkeypatch, capsys):
    pkg = builders.pkg
    base_pkg, pool_dir = make_synthetic_rc5_base_package(
        tmp_path, num_layers=4, num_experts=8, checkpoint_fingerprint=None
    )
    out_pkg = tmp_path / "published"
    argv = ["--base-pkg", str(base_pkg), "--pool-dir", str(pool_dir), "--out", str(out_pkg), "--qmoe-xyz", "4,0,0"]
    assert pkg.main(argv) == 0
    before = snapshot(out_pkg)

    def assert_unchanged():
        assert snapshot(out_pkg) == before
        assert not list(tmp_path.glob(".qwen4-*"))

    # A consolidation (or precision conversion, or clean finalization) failure after the base build leaves the previous
    # package in place.
    def fail_consolidation(*_, **__):
        raise RuntimeError("simulated consolidation failure")

    with monkeypatch.context() as patch:
        patch.setattr(pkg, "apply_external_data_layout", fail_consolidation)
        with pytest.raises(RuntimeError, match="simulated consolidation failure"):
            pkg.main([*argv, "--consolidate-data-files"])
    assert_unchanged()

    # Base conversion keeps the package's drafter, so a --dflash-dir that is not a readable checkpoint is rejected.
    with pytest.raises(ValueError, match="Cannot verify checkpoint supplied with --dflash-dir"):
        pkg.main([*argv, "--dflash-dir", str(tmp_path / "missing-drafter")])
    assert_unchanged()

    # Two checkpoints with the same architecture but different weights: the base package records the first one, so a
    # precision override must not read the second one, whether it is the default checkpoint or passed explicitly.
    checkpoints = []
    for name, value in (("checkpoint_a", 1), ("checkpoint_b", 2)):
        hf_dir, _ = write_qwen4_checkpoint_configs(tmp_path / name)
        _write_safetensors_file(
            hf_dir / "model.safetensors", {"model.weight": ("BF16", [4], np.full(4, value, np.uint16).tobytes())}
        )
        checkpoints.append(hf_dir)
    checkpoint_a, checkpoint_b = checkpoints
    # A readable drafter checkpoint is rejected too while the base records no drafter fingerprint: the output keeps the
    # base package's drafter, which nothing ties to the supplied one.
    _, drafter_dir = write_qwen4_checkpoint_configs(tmp_path / "drafter")
    _write_safetensors_file(drafter_dir / "model.safetensors", {"weight": ("BF16", [4], bytes(8))})
    with pytest.raises(ValueError, match="records no drafter checkpoint fingerprint"):
        pkg.main([*argv, "--dflash-dir", str(drafter_dir)])
    assert_unchanged()
    assert (checkpoint_a / "config.json").read_bytes() == (checkpoint_b / "config.json").read_bytes()
    fingerprint_a = pkg.checkpoint_fingerprint(checkpoint_a)
    assert fingerprint_a != pkg.checkpoint_fingerprint(checkpoint_b)
    # Base conversion keeps the base package's dense weights, so --hf-dir must be a checkpoint it verifiably came from.
    with pytest.raises(ValueError, match="records no checkpoint fingerprint"):
        pkg.main([*argv, "--hf-dir", str(checkpoint_a)])
    assert_unchanged()
    # Offline, an unverified base package cannot take right-sized shared-pool banks either.
    with pytest.raises(FileNotFoundError, match="--base-pkg .* records no target checkpoint fingerprint"):
        pkg.main([*argv, "--qmoe-xyz", "1,1,2", "--kl-mode", "dp23"])
    assert_unchanged()
    metadata_path = base_pkg / "bank_metadata.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
    metadata["checkpoint_fingerprint"] = fingerprint_a
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="is not the checkpoint --base-pkg .* was built from"):
        pkg.main([*argv, "--hf-dir", str(checkpoint_b)])
    assert_unchanged()
    # Without --hf-dir, the recorded fingerprint still applies: the shared pool's right-sized INT3/INT2 banks record no
    # checkpoint, so they cannot be combined with the base package's weights.
    with pytest.raises(FileNotFoundError, match="Missing QMoE bank files"):
        pkg.main([*argv, "--qmoe-xyz", "1,1,2", "--kl-mode", "dp23"])
    assert_unchanged()

    precision_reads = []
    monkeypatch.setattr(pkg, "DEFAULT_HF_DIR", checkpoint_b)
    monkeypatch.setattr(
        pkg, "apply_precision_config_to_package", lambda _pkg, _cfg, hf_dir, **__: precision_reads.append(hf_dir)
    )
    for extra in ([], ["--hf-dir", str(checkpoint_b)]):
        with pytest.raises(SystemExit):
            pkg.main([*argv, *extra, "--indexer-dtype", "fp32"])
        assert "was built from another checkpoint" in capsys.readouterr().err
    assert not precision_reads
    assert_unchanged()
    assert pkg.main([*argv, "--hf-dir", str(checkpoint_a), "--indexer-dtype", "fp32"]) == 0
    assert precision_reads == [checkpoint_a]


def test_fp16_qsa_projections_require_fp32_indexer(builders):
    po = import_precision_options()
    ap = argparse.ArgumentParser()
    po.add_precision_cli_args(ap)
    for qsa in ("v_rc5_fp16", "kv_fp16", "fp16"):
        with pytest.raises(ValueError, match="requires --indexer-dtype fp32"):
            po.resolve_precision_config(ap.parse_args(["--qsa-qkv-dtype", qsa]))
        with pytest.raises(ValueError, match="requires --indexer-dtype fp32"):
            po.resolve_precision_config(
                ap.parse_args(
                    ["--precision-profile", "fp32_fp16kv_v2", "--qsa-qkv-dtype", qsa, "--indexer-dtype", "bf16"]
                )
            )
        assert po.resolve_precision_config(ap.parse_args(["--qsa-qkv-dtype", qsa, "--indexer-dtype", "fp32"]))
    with pytest.raises(SystemExit):
        builders.pkg.main(["--base-pkg", "a", "--out", "b", "--qsa-qkv-dtype", "fp16"])


def test_aligned_blob_writer_page_aligns_and_replaces_existing_file(tmp_path):
    import_precision_options()
    package_io = sys.modules["package_io"]
    (tmp_path / "attn_consts.data").write_bytes(b"stale")
    writer = package_io.AlignedBlobWriter(tmp_path, "attn_consts.data")
    assert writer.write_raw(b"a" * 10, TensorProto.UINT8, [10]) == ("attn_consts.data", 0, 10, TensorProto.UINT8, [10])
    assert writer.write_raw(b"b" * 3, TensorProto.UINT8, [3])[1] == 4096
    assert (tmp_path / "attn_consts.data").read_bytes() == b"a" * 10 + b"\x00" * 4086 + b"b" * 3


def make_engram_gguf(path: Path, ggml_type: int, payload: bytes) -> int:
    """Writes a GGUF file holding only per_layer_token_embd.weight and returns its data offset."""
    name = b"per_layer_token_embd.weight"
    header = struct.pack("<4sIQQ", b"GGUF", 3, 1, 1)
    header += struct.pack("<Q", 17) + b"general.alignment" + struct.pack("<II", 4, 64)
    header += struct.pack("<Q", len(name)) + name + struct.pack("<I", 2) + struct.pack("<QQ", 160, 4)
    header += struct.pack("<IQ", ggml_type, 0)
    data_offset = (len(header) + 63) // 64 * 64
    path.write_bytes(header + b"\x00" * (data_offset - len(header)) + payload)
    return data_offset


@pytest.mark.parametrize(("engram_kind", "ggml_type"), [("q8_0", 8), ("iq4_nl", 20)])
def test_gguf_ple_table_names_its_format_instead_of_a_sentinel_scale(tmp_path, engram_kind, ggml_type):
    po = import_precision_options()
    src = tmp_path / "engram.gguf_file"
    make_engram_gguf(src, ggml_type, b"\x11" * 64)
    out = tmp_path / "out"
    out.mkdir()
    po.write_gguf_ple_table(out, engram_kind, src)
    keys = [ln.split()[0] for ln in (out / "ple_table.txt").read_text().splitlines()]
    assert f"format {engram_kind}" in (out / "ple_table.txt").read_text().splitlines()
    assert keys.count("format") == 1
    assert "scale" not in keys


def test_gguf_ple_table_is_copied_into_output_when_hard_link_fails(tmp_path, monkeypatch):
    po = import_precision_options()
    src = tmp_path / "src" / "engram.gguf_file"
    src.parent.mkdir()
    data_offset = make_engram_gguf(src, 8, b"\x11" * 680)
    out = tmp_path / "out"
    out.mkdir()

    def no_link(*_args):
        raise OSError("cross-device link")

    monkeypatch.setattr(po.os, "link", no_link)
    dst_name = po.write_gguf_ple_table(out, "q8_0", src)
    assert dst_name == "Qwen3.8-Flash-Next-engram-Q8_0.gguf"
    assert (out / dst_name).read_bytes() == src.read_bytes()
    shards = [ln.split() for ln in (out / "ple_table.txt").read_text().splitlines() if ln.startswith("shard ")]
    assert shards[0] == ["shard", dst_name, str(data_offset), "2500012"]
    assert sum(int(s[3]) for s in shards) == 300001275 + 20000171


def test_rc6_fp32_gdn_kl_calibration_and_presets(builders):
    pkg = builders.pkg
    gb = builders.gb
    assert gb.DEFAULT_KV_SCALE_FILE.is_file()
    raw_kv = json.loads(gb.DEFAULT_KV_SCALE_FILE.read_text(encoding="utf-8"))
    assert raw_kv["layer_ids"] == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47]
    assert raw_kv["qmax"] == 128.0
    assert len(raw_kv["scales"]["k_scales"]) == 12 and len(raw_kv["scales"]["v_scales"]) == 12
    kv_scales = gb.load_calibrated_kv_scales()
    assert len(kv_scales) == 24
    assert all(arr.shape == (512,) and arr.dtype == np.float32 for arr in kv_scales.values())

    l4, l3, l2, mode = pkg.select_qmoe_layers_by_kl(2, 14, 32, kl_mode="dp23_fp32")
    assert mode == "dp23_fp32"
    assert l4 == [28, 32]
    assert l3 == [1, 4, 14, 20, 21, 22, 31, 33, 35, 38, 39, 43, 45, 46]
    assert len(l2) == 32

    top16_4, top16_3, top16_2, top16_mode = pkg.select_qmoe_layers_by_kl(16, 32, 0, kl_mode="rank_fp32")
    assert top16_mode == "rank_fp32"
    assert top16_4 == [0, 1, 2, 3, 4, 5, 6, 7, 18, 24, 26, 27, 28, 29, 32, 33]
    assert len(top16_3) == 32 and top16_2 == []

    spec = pkg.resolve_preset_spec("rc6_2b375")
    assert spec["pkg_name"] == "qwen_flash_next_rc6_2b375_fp32"
    assert (spec["x"], spec["y"], spec["z"]) == (2, 14, 32)
    assert spec["kl_mode"] == "dp23_fp32"
    assert spec["precision_profile"] == "fp32_fp16kv_v2"
    assert spec["consolidate_data_files"] is True

    spec_top16 = pkg.resolve_preset_spec("rc6_top16")
    assert spec_top16["pkg_name"] == "qwen_flash_next_rc6_top16_fp32"
    assert (spec_top16["x"], spec_top16["y"], spec_top16["z"]) == (16, 32, 0)
    assert spec_top16["kl_mode"] == "rank"

    spec_all4 = pkg.resolve_preset_spec("rc6_all_int4")
    assert spec_all4["pkg_name"] == "qwen_flash_next_rc6_all_int4_fp32"
    assert (spec_all4["x"], spec_all4["y"], spec_all4["z"]) == (48, 0, 0)
    assert spec_all4["kl_mode"] == "rank"


def _write_safetensors_file(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    hdr: dict[str, object] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, (dtype_str, shape, raw) in tensors.items():
        hdr[name] = {"dtype": dtype_str, "shape": list(shape), "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(hdr).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.writelines(chunks)


def _make_mini_qmoe_hf_checkpoint(
    ckpt_dir: Path,
    *,
    num_layers: int = 2,
    num_experts: int = 2,
    hidden_size: int = 64,
    inter_size: int = 64,
    use_language_model_prefix: bool = True,
    single_file: bool = True,
    fill_val: float = 0.25,
    padding_bytes: tuple[int, int] = (0, 0),
) -> Path:
    """Write the expert weights of a tiny QMoE checkpoint, optionally between unrelated filler tensors of the given sizes."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    lead, trail = padding_bytes
    if lead:
        tensors["model.language_model.embed_tokens.weight"] = ("U8", [lead], bytes(lead))
    prefix = "model.language_model.layers" if use_language_model_prefix else "model.layers"
    for lid in range(num_layers):
        gu_numel = num_experts * (2 * inter_size) * hidden_size
        dn_numel = num_experts * hidden_size * inter_size
        gu = (
            torch.sin(torch.arange(gu_numel, dtype=torch.float32) * fill_val + lid)
            .reshape(num_experts, 2 * inter_size, hidden_size)
            .to(torch.bfloat16)
        )
        dn = (
            torch.cos(torch.arange(dn_numel, dtype=torch.float32) * fill_val + lid)
            .reshape(num_experts, hidden_size, inter_size)
            .to(torch.bfloat16)
        )
        tensors[f"{prefix}.{lid}.mlp.experts.gate_up_proj"] = (
            "BF16",
            list(gu.shape),
            gu.view(torch.uint16).numpy().tobytes(),
        )
        tensors[f"{prefix}.{lid}.mlp.experts.down_proj"] = (
            "BF16",
            list(dn.shape),
            dn.view(torch.uint16).numpy().tobytes(),
        )
    if trail:
        tensors["lm_head.weight"] = ("U8", [trail], bytes(trail))
    if single_file:
        _write_safetensors_file(ckpt_dir / "model.safetensors", tensors)
    else:
        shard_name = "model-00001-of-00001.safetensors"
        _write_safetensors_file(ckpt_dir / shard_name, tensors)
        weight_map = dict.fromkeys(tensors, shard_name)
        (ckpt_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": weight_map}, indent=2) + "\n", encoding="utf-8"
        )
    return ckpt_dir


def test_unified_checkpoint_reader_single_and_sharded_language_model_keys(builders, tmp_path, monkeypatch):
    pkg = builders.pkg
    gb = builders.gb
    for single_file in (True, False):
        ckpt = _make_mini_qmoe_hf_checkpoint(
            tmp_path / ("single" if single_file else "sharded"),
            num_layers=2,
            num_experts=2,
            hidden_size=64,
            inter_size=64,
            use_language_model_prefix=True,
            single_file=single_file,
        )
        loader = gb.CheckpointTensorLoader(ckpt)
        t_gu = loader.read_bf16_tensor("model.layers.0.mlp.experts.gate_up_proj")
        assert t_gu.shape == (2, 128, 64) and t_gu.dtype == torch.bfloat16

        pool = tmp_path / f"pool_{'single' if single_file else 'sharded'}"
        pkg.ensure_qmoe_int4_bank(pool, hf_dir=ckpt, num_layers=2, num_experts=2, hidden_size=64, inter_size=64, bs4=32)
        assert (pool / "qmoe_int4.data").is_file()
        assert (pool / "qmoe_scales.data").is_file()
        assert (pool / "qmoe_bank_metadata.json").is_file()

        specs = [
            (
                "fc1",
                3,
                64,
                "mse",
                False,
                "qmoe_fc1_int3_b64.data",
                "qmoe_fc1_int3_b64_scales.data",
                [2, 128, 64 * 3 // 8],
                [2, 128, 1],
            ),
            (
                "fc2",
                2,
                64,
                "mse",
                True,
                "qmoe_fc2_int2_b64_sm80.data",
                "qmoe_fc2_int2_b64_scales.data",
                [2, 64, 64 // 4],
                [2, 64, 1],
            ),
        ]
        pkg.ensure_qmoe_banks(pool, specs, hf_dir=ckpt, num_layers=2)
        assert (pool / "qmoe_fc1_int3_b64.data").is_file()
        assert (pool / "qmoe_fc2_int2_b64_sm80.data").is_file()

    # Failure mid-quantization leaves no partial bank or .tmp files behind
    fail_pool = tmp_path / "fail_pool"
    ckpt_ok = _make_mini_qmoe_hf_checkpoint(tmp_path / "ckpt_fail", num_layers=2, single_file=True)

    def boom(*_args, **_kwargs):
        raise RuntimeError("simulated quantization failure")

    monkeypatch.setattr(pkg, "fast_quant_prepack_batch", boom)
    with pytest.raises(RuntimeError, match="simulated quantization failure"):
        pkg.ensure_qmoe_int4_bank(
            fail_pool, hf_dir=ckpt_ok, num_layers=2, num_experts=2, hidden_size=64, inter_size=64, bs4=32
        )
    assert not (fail_pool / "qmoe_int4.data").exists()
    assert not (fail_pool / "qmoe_scales.data").exists()
    assert list(fail_pool.glob("*.tmp.*")) == []


def test_qmoe_banks_need_matching_provenance_whenever_a_checkpoint_is_known(builders, tmp_path):
    pkg = builders.pkg
    bank = tmp_path / "bank"
    bank.mkdir()
    (bank / "w.data").write_bytes(b"\x00" * 8)
    (bank / "s.data").write_bytes(b"\x00" * 4)

    def valid(**kwargs):
        return pkg._is_valid_qmoe_bank_pair(bank, "w.data", "s.data", 8, 4, req_meta={}, **kwargs)

    # Right-sized banks without provenance (a rejected reuse source, say) are not taken for a known checkpoint.
    assert valid()
    assert not valid(req_ckpt_fp="A", require_fp=True)
    # A bank without its own fingerprint inherits its package's; its own fingerprint wins.
    (bank / "bank_metadata.json").write_text(json.dumps({"checkpoint_fingerprint": "A"}))
    assert valid(req_ckpt_fp="A", require_fp=True)
    assert not valid(req_ckpt_fp="B", require_fp=True)
    (bank / "qmoe_bank_metadata.json").write_text(json.dumps({"version": 1, "banks": {"w.data": {}}}))
    assert valid(req_ckpt_fp="A", require_fp=True)
    (bank / "qmoe_bank_metadata.json").write_text(
        json.dumps({"version": 1, "banks": {"w.data": {"checkpoint_fingerprint": "B"}}})
    )
    assert not valid(req_ckpt_fp="A", require_fp=True)
    assert not valid(req_ckpt_fp="A")


def test_qmoe_bank_validation_rejects_truncated_files_and_stale_checkpoint_pools(builders, tmp_path):
    pkg = builders.pkg
    base_pkg, pool_dir = make_synthetic_rc5_base_package(
        tmp_path / "trunc", num_layers=4, num_experts=8, checkpoint_fingerprint=None
    )
    # Truncate qmoe_int4.data and qmoe_scales.data in base_pkg to 1 byte
    (base_pkg / "qmoe_int4.data").write_bytes(b"\x00")
    (base_pkg / "qmoe_scales.data").write_bytes(b"\x00")

    out_fail = tmp_path / "out_trunc_fail"
    with pytest.raises(FileNotFoundError, match="qmoe_int4.data"):
        pkg.build_rc5_package(out_fail, base_pkg=base_pkg, pool_dir=pool_dir, x_int4=4, y_int3=0, z_int2=0)

    # With a valid checkpoint, truncated base_pkg banks are ignored and regenerated into pool_dir
    ckpt_a = _make_mini_qmoe_hf_checkpoint(
        tmp_path / "ckpt_a", num_layers=4, num_experts=8, hidden_size=64, inter_size=64, fill_val=0.15
    )
    ckpt_b = _make_mini_qmoe_hf_checkpoint(
        tmp_path / "ckpt_b", num_layers=4, num_experts=8, hidden_size=64, inter_size=64, fill_val=0.85
    )
    # The base package keeps its dense weights, so banks are quantized only from the checkpoint it records.
    out_regen = tmp_path / "out_regen"
    with pytest.raises(ValueError, match="records no checkpoint fingerprint"):
        pkg.build_rc5_package(
            out_regen, base_pkg=base_pkg, pool_dir=pool_dir, hf_dir=ckpt_a, x_int4=4, y_int3=0, z_int2=0
        )
    base_pkg_b = tmp_path / "trunc_b" / "base_rc5"
    shutil.copytree(base_pkg, base_pkg_b)

    def record_checkpoint(base, ckpt):
        meta_path = base / "bank_metadata.json"
        meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
        meta["checkpoint_fingerprint"] = pkg._requested_checkpoint_fingerprint(ckpt, "--hf-dir")
        meta_path.write_text(json.dumps(meta))

    record_checkpoint(base_pkg, ckpt_a)
    record_checkpoint(base_pkg_b, ckpt_b)
    with pytest.raises(ValueError, match="checkpoint fingerprint mismatch"):
        pkg.build_rc5_package(
            out_regen, base_pkg=base_pkg, pool_dir=pool_dir, hf_dir=ckpt_b, x_int4=4, y_int3=0, z_int2=0
        )
    assert not out_regen.exists()
    pkg.build_rc5_package(out_regen, base_pkg=base_pkg, pool_dir=pool_dir, hf_dir=ckpt_a, x_int4=4, y_int3=0, z_int2=0)
    int4_bytes_a = (out_regen / "qmoe_int4.data").read_bytes()
    assert len(int4_bytes_a) > 1

    # A base built from checkpoint B with the same shared pool_dir detects the fingerprint change and regenerates
    out_regen_b = tmp_path / "out_regen_b"
    pkg.build_rc5_package(
        out_regen_b, base_pkg=base_pkg_b, pool_dir=pool_dir, hf_dir=ckpt_b, x_int4=4, y_int3=0, z_int2=0
    )
    int4_bytes_b = (out_regen_b / "qmoe_int4.data").read_bytes()
    assert int4_bytes_b != int4_bytes_a


def test_fast_quant_prepack_batch_preserves_non_default_device(builders):
    pkg = builders.pkg

    class FakeDeviceTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor, fake_dev: torch.device):
            obj = torch.Tensor._make_subclass(cls, data, data.requires_grad)
            obj._fake_dev = fake_dev
            return obj

        @property
        def is_cuda(self):  # type: ignore[override]
            return True

        @property
        def device(self):  # type: ignore[override]
            return self._fake_dev

        def to(self, *args, **kwargs):  # type: ignore[override]
            target_dev = kwargs.get("device", args[0] if args else None)
            FakeDeviceTensor.recorded_devices.append(str(target_dev))
            return torch.Tensor(self).to(dtype=kwargs.get("dtype", self.dtype))

    FakeDeviceTensor.recorded_devices = []
    raw = torch.randn(2, 64, 64, dtype=torch.bfloat16)
    wrapped = FakeDeviceTensor(raw, torch.device("cuda:1"))
    pkg.fast_quant_prepack_batch(wrapped, bits=4, block_size=32, is_qmoe=True)
    assert FakeDeviceTensor.recorded_devices[0] == "cuda:1"


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_fast_quant_prepack_batch_allocates_only_on_the_input_gpu(builders):
    pkg = builders.pkg
    weights = torch.randn(2, 64, 64, dtype=torch.bfloat16, device="cuda:1")
    explicit = torch.randn(2, 64, 64, dtype=torch.bfloat16)
    for index in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(index)
    default_gpu_before = torch.cuda.memory_allocated(0)

    pkg.fast_quant_prepack_batch(weights, bits=4, block_size=32, is_qmoe=True)
    assert torch.cuda.max_memory_allocated(0) == default_gpu_before
    assert torch.cuda.max_memory_allocated(1) > weights.numel() * weights.element_size()

    # An explicit device also keeps a CPU-resident input off the thread's default GPU.
    pkg.fast_quant_prepack_batch(explicit, bits=4, block_size=32, is_qmoe=True, device="cuda:1")
    assert torch.cuda.max_memory_allocated(0) == default_gpu_before


def test_lowbit_qmoe_bank_reuse_requires_matching_settings_and_publishes_atomically(builders, tmp_path, monkeypatch):
    pkg = builders.pkg

    def spec(mode: str):
        return (
            "fc1",
            3,
            64,
            mode,
            False,
            "qmoe_fc1_int3_b64.data",
            "qmoe_fc1_int3_b64_scales.data",
            [2, 128, 64 * 3 // 8],
            [2, 128, 1],
        )

    ckpt = _make_mini_qmoe_hf_checkpoint(tmp_path / "ckpt", num_layers=2)
    pool = tmp_path / "pool"
    weights, scales = pool / "qmoe_fc1_int3_b64.data", pool / "qmoe_fc1_int3_b64_scales.data"

    pkg.ensure_qmoe_banks(pool, [spec("mse")], hf_dir=ckpt, num_layers=2)
    mse_weights, mse_scales = weights.read_bytes(), scales.read_bytes()
    published = weights.stat().st_mtime_ns
    bank_meta = json.loads((pool / "qmoe_bank_metadata.json").read_text(encoding="utf-8"))["banks"][weights.name]
    assert bank_meta["mode"] == "mse" and bank_meta["bits"] == 3 and bank_meta["checkpoint_fingerprint"]

    # The same request reuses the published bank; the pool needs no checkpoint for that.
    pkg.ensure_qmoe_banks(pool, [spec("mse")], hf_dir=ckpt, num_layers=2)
    pkg.ensure_qmoe_banks(pool, [spec("mse")], hf_dir=None, num_layers=2)
    assert weights.stat().st_mtime_ns == published

    # Same file names and byte sizes but another quantization mode is a different bank. If rebuilding it fails, the
    # previously published bank must survive intact and no temporary files may remain for a retry to trust.
    def fail_to_read(self, name, device="cpu"):
        raise RuntimeError("simulated checkpoint read failure")

    with monkeypatch.context() as patch:
        patch.setattr(pkg.HFCheckpointReader, "read_bf16_tensor", fail_to_read)
        with pytest.raises(RuntimeError, match="simulated checkpoint read failure"):
            pkg.ensure_qmoe_banks(pool, [spec("sym_rtn")], hf_dir=ckpt, num_layers=2)
    assert (weights.read_bytes(), scales.read_bytes()) == (mse_weights, mse_scales)
    assert [p.name for p in pool.iterdir() if ".tmp." in p.name] == []

    pkg.ensure_qmoe_banks(pool, [spec("sym_rtn")], hf_dir=ckpt, num_layers=2)
    assert weights.read_bytes() != mse_weights
    rebuilt_meta = json.loads((pool / "qmoe_bank_metadata.json").read_text(encoding="utf-8"))["banks"][weights.name]
    assert rebuilt_meta["mode"] == "sym_rtn"


def test_checkpoint_fingerprint_covers_every_byte_and_rejects_stale_banks(builders, tmp_path):
    pkg = builders.pkg
    spec = (
        "fc1",
        3,
        64,
        "mse",
        False,
        "qmoe_fc1_int3_b64.data",
        "qmoe_fc1_int3_b64_scales.data",
        [2, 128, 64 * 3 // 8],
        [2, 128, 1],
    )
    # The experts sit 8 MiB into an ~80 MiB shard, away from its first, middle and last 4 MiB.
    ckpt = _make_mini_qmoe_hf_checkpoint(tmp_path / "ckpt", num_layers=2, padding_bytes=(8 << 20, 72 << 20))
    pool = tmp_path / "pool"
    weights = pool / spec[5]
    pkg.ensure_qmoe_banks(pool, [spec], hf_dir=ckpt, num_layers=2)
    stale_bank = weights.read_bytes()
    bank_meta = json.loads((pool / "qmoe_bank_metadata.json").read_text(encoding="utf-8"))["banks"][weights.name]
    assert bank_meta["checkpoint_fingerprint"] == pkg.checkpoint_fingerprint(ckpt)

    shard = ckpt / "model.safetensors"
    with open(shard, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    start, end = header["model.language_model.layers.0.mlp.experts.gate_up_proj"]["data_offsets"]
    begin, window = 8 + header_len + start, 4 << 20
    assert window <= begin and begin + (end - start) <= shard.stat().st_size // 2
    with open(shard, "r+b") as f:
        f.seek(begin)
        negated = np.frombuffer(f.read(end - start), dtype=np.uint16) ^ np.uint16(0x8000)
        f.seek(begin)
        f.write(negated.tobytes())

    assert pkg.checkpoint_fingerprint(ckpt) != bank_meta["checkpoint_fingerprint"]
    pkg.ensure_qmoe_banks(pool, [spec], hf_dir=ckpt, num_layers=2)
    fresh_pool = tmp_path / "fresh_pool"
    pkg.ensure_qmoe_banks(fresh_pool, [spec], hf_dir=ckpt, num_layers=2)
    assert weights.read_bytes() != stale_bank
    assert weights.read_bytes() == (fresh_pool / spec[5]).read_bytes()


@pytest.mark.skipif(sys.platform != "linux", reason="requires Linux writable-mmap timestamp behavior")
@pytest.mark.parametrize("single_file", [True, False], ids=["single", "sharded"])
@pytest.mark.parametrize("bits", [3, 4], ids=["lowbit", "int4"])
def test_qmoe_bank_reuse_rehashes_checkpoint_after_writable_mmap_edits(builders, tmp_path, single_file, bits):
    pkg = builders.pkg
    ckpt = _make_mini_qmoe_hf_checkpoint(tmp_path / "ckpt", num_layers=2, single_file=single_file)
    shard = ckpt / ("model.safetensors" if single_file else "model-00001-of-00001.safetensors")
    spec = (
        "fc1",
        3,
        64,
        "mse",
        False,
        "qmoe_fc1_int3_b64.data",
        "qmoe_fc1_int3_b64_scales.data",
        [2, 128, 64 * 3 // 8],
        [2, 128, 1],
    )

    def ensure_bank(pool):
        if bits == 4:
            pkg.ensure_qmoe_int4_bank(
                pool, hf_dir=ckpt, num_layers=2, num_experts=2, hidden_size=64, inter_size=64, bs4=32
            )
        else:
            pkg.ensure_qmoe_banks(pool, [spec], hf_dir=ckpt, num_layers=2)

    pool = tmp_path / "pool"
    weights_name = "qmoe_int4.data" if bits == 4 else spec[5]
    weights = pool / weights_name
    reader = pkg.HFCheckpointReader(ckpt)
    with open(shard, "r+b") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_WRITE) as mapped:
        header_len = struct.unpack("<Q", mapped[:8])[0]
        header = json.loads(mapped[8 : 8 + header_len])
        start, end = header["model.language_model.layers.0.mlp.experts.gate_up_proj"]["data_offsets"]
        begin, end = 8 + header_len + start, 8 + header_len + end
        # Dirty every affected page before hashing, then age past the former two-second cache guard.
        mapped[begin:end] = mapped[begin:end]
        time.sleep(2.1)
        ensure_bank(pool)
        stale_bank = weights.read_bytes()
        fingerprint = reader.checkpoint_fingerprint()
        assert pkg.checkpoint_fingerprint(ckpt) == fingerprint
        before = shard.stat()

        negated = np.frombuffer(mapped[begin:end], dtype=np.uint16) ^ np.uint16(0x8000)
        mapped[begin:end] = negated.tobytes()
        after = shard.stat()
        assert (after.st_size, after.st_mtime_ns, after.st_ctime_ns) == (
            before.st_size,
            before.st_mtime_ns,
            before.st_ctime_ns,
        )
        assert reader.checkpoint_fingerprint() != fingerprint
        assert pkg.checkpoint_fingerprint(ckpt) == reader.checkpoint_fingerprint()

        ensure_bank(pool)
        fresh_pool = tmp_path / "fresh_pool"
        ensure_bank(fresh_pool)
        assert weights.read_bytes() != stale_bank
        assert weights.read_bytes() == (fresh_pool / weights_name).read_bytes()
        bank_meta = json.loads((pool / "qmoe_bank_metadata.json").read_text(encoding="utf-8"))["banks"][weights_name]
        assert bank_meta["checkpoint_fingerprint"] == reader.checkpoint_fingerprint()


def test_precision_conversion_updates_bank_metadata_and_supports_fp32_position_reuse(builders, tmp_path):
    po = import_precision_options()
    gb = builders.gb
    rope_mod = builders.rope
    pkg_dir = tmp_path / "pkg_fp32_pos"
    pkg_dir.mkdir(parents=True)

    rows = 16
    rope_cfg = rope_mod.DEFAULT_ROPE
    positions = rope_mod.position_config(rope_cfg, rows, rows, None)
    tensor_locations: dict[str, dict] = {}
    gb.build_reused_position_tables(pkg_dir, tensor_locations, rope_cfg, rows, rows)

    norm_raw = torch.ones(128, dtype=torch.bfloat16).view(torch.uint16).numpy().tobytes()
    norm_t = gb.make_bf16_tensor(
        "v_model.layers.3.self_attn.indexer.q_layernorm.Add_494.folded.bf16",
        np.frombuffer(norm_raw, dtype=np.uint16),
        [128],
    )
    embedded_weights = {norm_t.name: norm_t}
    gb.save_bank_metadata_to_dir(pkg_dir, tensor_locations, embedded_weights, positions)

    inits = [norm_t]
    for name in (*rope_mod.TARGET_NAMES,):
        meta = tensor_locations[name]
        inits.append(
            gb.make_ext_init(name, meta["location"], meta["offset"], meta["length"], meta["dtype"], meta["dims"])
        )
    nodes = [helper.make_node("Identity", [t.name], [f"{t.name}_out"], name=f"id_{idx}") for idx, t in enumerate(inits)]
    model = helper.make_model(helper.make_graph(nodes, "g", [], [], initializer=inits))
    onnx.save(model, str(pkg_dir / "model.onnx"))

    dflash_inits = [
        gb.make_ext_init(
            name,
            tensor_locations[name]["location"],
            tensor_locations[name]["offset"],
            tensor_locations[name]["length"],
            tensor_locations[name]["dtype"],
            tensor_locations[name]["dims"],
        )
        for name in rope_mod.DRAFT_NAMES
    ]
    dflash_nodes = [
        helper.make_node("Identity", [t.name], [f"{t.name}_out"], name=f"df_{idx}")
        for idx, t in enumerate(dflash_inits)
    ]
    dflash = helper.make_model(helper.make_graph(dflash_nodes, "df", [], [], initializer=dflash_inits))
    onnx.save(dflash, str(pkg_dir / "dflash2.onnx"))

    # Create a tiny checkpoint with the 12 QSA layers' indexer projections (layers 3, 7, ..., 47)
    hf_dir = tmp_path / "hf_idx"
    hf_dir.mkdir()
    idx_tensors: dict[str, tuple[str, list[int], bytes]] = {}
    for lid in range(3, 48, 4):
        qk = torch.zeros((640, 2560), dtype=torch.bfloat16)
        ln = torch.zeros((128,), dtype=torch.bfloat16)
        idx_tensors[f"model.language_model.layers.{lid}.self_attn.indexer.index_qk_proj.weight"] = (
            "BF16",
            [640, 2560],
            qk.view(torch.uint16).numpy().tobytes(),
        )
        for kind in ("q", "k"):
            idx_tensors[f"model.language_model.layers.{lid}.self_attn.indexer.{kind}_layernorm.weight"] = (
                "BF16",
                [128],
                ln.view(torch.uint16).numpy().tobytes(),
            )
    _write_safetensors_file(hf_dir / "model.safetensors", idx_tensors)

    pcfg = po.PrecisionConfig(indexer_dtype="fp32", rotary_cache_dtype="fp32", external_data_layout="separate")
    po.apply_precision_config_to_package(pkg_dir, pcfg, hf_dir=hf_dir)

    reloaded_locs, reloaded_emb = gb.load_bank_metadata_from_dir(pkg_dir)
    for name in rope_mod.TARGET_NAMES:
        assert reloaded_locs[name]["location"] == "attn_consts.data"
        assert reloaded_locs[name]["dtype"] == TensorProto.FLOAT
        assert reloaded_locs[name]["dims"][0] == rows
    assert reloaded_emb[norm_t.name].data_type == TensorProto.FLOAT

    # validate_reused_positions accepts the FP32 target RoPE & indexer tables in attn_consts.data
    validated = rope_mod.validate_reused_positions(pkg_dir, reloaded_locs)
    assert validated["target_rows"] == rows


def test_explicit_device_and_host_expert_budget_overrides_without_offload_mode(builders, tmp_path):
    pkg = builders.pkg
    base_pkg, pool_dir = make_synthetic_rc5_base_package(tmp_path / "budget", num_layers=4, num_experts=8)

    # Case 1: base package already has offload enabled; overriding budgets without --offload-mode updates them
    gcfg_path = base_pkg / "genai_config.json"
    gcfg = json.loads(gcfg_path.read_text(encoding="utf-8"))
    gcfg["model"]["decoder"]["session_options"]["session.moe.offload.mode"] = "required"
    gcfg["model"]["decoder"]["session_options"]["session.moe.offload.device_expert_bytes"] = str(4 * 1024**3)
    gcfg["model"]["decoder"]["session_options"]["session.moe.offload.host_expert_bytes"] = str(16 * 1024**3)
    gcfg_path.write_text(json.dumps(gcfg, indent=2) + "\n", encoding="utf-8")

    out_with_offload = tmp_path / "out_with_offload"
    pkg.build_rc5_package(
        out_with_offload,
        base_pkg=base_pkg,
        pool_dir=pool_dir,
        x_int4=4,
        y_int3=0,
        z_int2=0,
        device_expert_bytes=str(8 * 1024**3),
        host_expert_bytes=str(24 * 1024**3),
    )
    out_cfg = json.loads((out_with_offload / "genai_config.json").read_text(encoding="utf-8"))
    sopts = out_cfg["model"]["decoder"]["session_options"]
    assert sopts["session.moe.offload.mode"] == "required"
    assert sopts["session.moe.offload.device_expert_bytes"] == str(8 * 1024**3)
    assert sopts["session.moe.offload.host_expert_bytes"] == str(24 * 1024**3)

    # Case 2: base package has offload disabled; budget override updates the budget key without enabling offload.mode
    del gcfg["model"]["decoder"]["session_options"]["session.moe.offload.mode"]
    gcfg_path.write_text(json.dumps(gcfg, indent=2) + "\n", encoding="utf-8")
    out_no_offload = tmp_path / "out_no_offload"
    pkg.build_rc5_package(
        out_no_offload,
        base_pkg=base_pkg,
        pool_dir=pool_dir,
        x_int4=4,
        y_int3=0,
        z_int2=0,
        device_expert_bytes=str(6 * 1024**3),
    )
    out_cfg2 = json.loads((out_no_offload / "genai_config.json").read_text(encoding="utf-8"))
    sopts2 = out_cfg2["model"]["decoder"]["session_options"]
    assert "session.moe.offload.mode" not in sopts2
    assert sopts2["session.moe.offload.device_expert_bytes"] == str(6 * 1024**3)

    # Case 3: multi-GPU peer_device_ids is accepted by the offload contract; singular peer_device_id is rejected
    peer_opts = pkg.offload_session_options("required", peer_device_ids="1,2", peer_device_expert_bytes="auto")
    assert peer_opts["session.moe.offload.peer_device_ids"] == "1,2"
    assert peer_opts["session.moe.offload.peer_device_expert_bytes"] == "auto"
    m_out = onnx.load(str(out_with_offload / "model.onnx"), load_external_data=False)
    assert len(simulate_session_creation(m_out, peer_opts, model_dir=out_with_offload)) == 4
    bad_singular = dict(peer_opts)
    bad_singular["session.moe.offload.peer_device_id"] = "1"
    with pytest.raises(ContractError, match="Unknown session.moe.offload"):
        simulate_session_creation(m_out, bad_singular, model_dir=out_with_offload)


def write_qwen4_checkpoint_configs(tmp_path: Path) -> tuple[Path, Path]:
    """Write Qwen4-35B-A3B target and DFlash2 drafter `config.json` files (no weights) under `tmp_path`."""
    hf_dir = tmp_path / "qwen4_hf"
    df_dir = tmp_path / "qwen4_dflash"
    (hf_dir / "tokenizer-compat").mkdir(parents=True)
    df_dir.mkdir(parents=True)

    (hf_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "model_type": "qwen4_moe",
                "text_config": {
                    "vocab_size": 248320,
                    "hidden_size": 2048,
                    "num_hidden_layers": 40,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 2,
                    "head_dim": 256,
                    "full_attention_interval": 4,
                    "hc_count": 4,
                    "hc_lowrank": 256,
                    "linear_conv_kernel_dim": 4,
                    "linear_num_key_heads": 16,
                    "linear_key_head_dim": 128,
                    "linear_num_value_heads": 32,
                    "linear_value_head_dim": 128,
                    "indexer_n_heads": 4,
                    "indexer_kv_heads": 1,
                    "indexer_head_dim": 128,
                    "indexer_compress_ratio": 4,
                    "indexer_budget": 2048,
                    "num_experts": 256,
                    "num_experts_per_tok": 8,
                    "moe_intermediate_size": 512,
                    "shared_expert_intermediate_size": 512,
                    "ple_layer_ids": [2],
                    "ple_embed_dim": 2048,
                    "heads_per_ngram": 8,
                    "ngram_size": 3,
                    "ple_conv_kernel_size": 4,
                    "bos_token_id": 248044,
                    "eos_token_id": 248044,
                },
            }
        ),
        encoding="utf-8",
    )
    (df_dir / "config.json").write_text(
        json.dumps(
            {
                "vocab_size": 248320,
                "hidden_size": 2048,
                "intermediate_size": 6144,
                "num_hidden_layers": 5,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "is_causal": True,
                "sliding_window": 2048,
                "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
                "dflash_config": {
                    "block_size": 8,
                    "target_layer_ids": [19, 23, 27, 31, 35],
                    "conv_group_size": 16,
                    "selector_rank": 256,
                    "selector_top_k": 16,
                    "mask_token_id": 248077,
                },
            }
        ),
        encoding="utf-8",
    )
    (hf_dir / "generation_config.json").write_text("{}", encoding="utf-8")
    (hf_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (hf_dir / "tokenizer-compat" / "tokenizer.json").write_text("{}", encoding="utf-8")
    (hf_dir / "tokenizer-compat" / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    return hf_dir, df_dir


def test_qwen4_35b_a3b_arch_spec_and_graph_shapes(builders, tmp_path):
    gb = builders.gb
    pkg = builders.pkg

    hf_dir, df_dir = write_qwen4_checkpoint_configs(tmp_path)

    arch = gb.TargetArchSpec.from_hf_dir(hf_dir, df_dir)
    df_arch = gb.DFlashArchSpec.from_hf_dir(df_dir)

    assert arch.num_hidden_layers == 40
    assert arch.hidden_size == 2048
    assert arch.hc_dim == 8192
    assert arch.gdn_qkv_dim == 8192
    assert arch.gdn_capsule_per_transition == 6176
    assert arch.qsa_in_proj_dim == 9856
    assert arch.aux_hidden_size == 10240
    assert arch.full_attention_layers == (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
    assert df_arch.is_causal is True
    assert df_arch.rope_theta == 10000000.0
    assert df_arch.num_conv_groups == 128

    # Tokenizer compat resolution prefers tokenizer-compat/ when root has no tokenizer.json
    assert pkg._resolve_tokenizer_file(hf_dir, "tokenizer.json") == hf_dir / "tokenizer-compat" / "tokenizer.json"
    assert (
        pkg._resolve_tokenizer_file(hf_dir, "tokenizer_config.json")
        == hf_dir / "tokenizer-compat" / "tokenizer_config.json"
    )
    assert pkg._resolve_tokenizer_file(hf_dir, "generation_config.json") == hf_dir / "generation_config.json"

    # Build target proto and verify Qwen4 shapes and node attributes
    kv_scales = {
        f"node_GuardedDSA_{idx}_{kind}_scale": np.ones((arch.qsa_kv_dim,), dtype=np.float32)
        for idx in range(4, 4 + len(arch.full_attention_layers))
        for kind in ("k", "v")
    }
    target_proto = gb.build_target_model_proto({}, {}, kv_scales=kv_scales, arch=arch)
    qmoe_list = [n for n in target_proto.graph.node if n.op_type == "QMoE"]
    dsa_list = [n for n in target_proto.graph.node if n.op_type == "DynamicSparseAttention"]
    assert len(qmoe_list) == 40
    assert all(helper.get_attribute_value(next(a for a in n.attribute if a.name == "k")) == 8 for n in qmoe_list)
    assert len(dsa_list) == 10
    assert all(
        helper.get_attribute_value(next(a for a in n.attribute if a.name == "num_heads")) == 16 for n in dsa_list
    )
    assert [n for n in target_proto.graph.node if n.op_type == "RMSNormRotary"] == []
    assert [n for n in target_proto.graph.node if n.name.endswith("/SigmoidGate")] == []
    assert [n for n in target_proto.graph.node if n.name.endswith("/MulGate") and "GuardedDSA" in n.name] == []
    for dsa in dsa_list:
        attrs = {a.name: helper.get_attribute_value(a) for a in dsa.attribute}
        assert attrs["do_rotary"] == 1
        assert abs(attrs["qk_norm_epsilon"] - 1e-6) < 1e-12
        assert len(dsa.input) == 21
        assert dsa.input[11] == "model.rotary_emb.cos_cache"
        assert dsa.input[12] == "model.rotary_emb.sin_cache"
        assert dsa.input[13] == "position_ids"
        assert dsa.input[14].endswith(".folded") and "q_norm" in dsa.input[14]
        assert dsa.input[15].endswith(".folded") and "k_norm" in dsa.input[15]
        assert dsa.input[20].endswith("/SigmoidGateMul/gate_3d")
    out_shapes = {
        o.name: [d.dim_param or d.dim_value for d in o.type.tensor_type.shape.dim] for o in target_proto.graph.output
    }
    assert out_shapes["aux_hidden_states"] == ["batch", "sequence_length", 10240]
    assert out_shapes["hidden_states"] == ["batch", "sequence_length", 8192]
    assert out_shapes["present.0.recurrent_state"] == ["batch", 32, 128, 128]
    assert out_shapes["state_update.0.recurrent_capsule"] == ["batch", 7 * 6176]

    # Build DFlash2 proto and verify causal PagedAttention and 10240 aux width
    bk = {
        f"/dflash2/layers.{lid}/{kind}/base_kernel_all_1x4x128x16": np.zeros((1, 1, 4, 128, 16), dtype=np.uint16)
        for lid in range(5)
        for kind in ("attention_conv", "mlp_conv")
    }
    df_proto = gb.build_dflash2_model_proto({}, bk, dflash_arch=df_arch)
    pa_nodes = [n for n in df_proto.graph.node if n.op_type == "PagedAttention"]
    assert len(pa_nodes) == 5
    for pa in pa_nodes:
        attrs = {a.name: helper.get_attribute_value(a) for a in pa.attribute}
        assert attrs["num_heads"] == 16
        assert attrs["kv_num_heads"] == 2
        assert attrs["is_causal"] == 1
    df_in_shapes = {
        i.name: [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim] for i in df_proto.graph.input
    }
    assert df_in_shapes["aux_hidden_states"] == ["num_ctx", 10240]
    assert df_in_shapes["past_key_values.0.key"] == ["num_blocks", 128, 2, 128]

    # Reserved DFlash2 blocks mirror C++ ResolveQwen4DflashReservedBlocks (13 for Qwen3.8, 4 for Qwen4-35B-A3B).
    assert pkg.compute_dflash2_reserved_blocks(gb.DEFAULT_TARGET_ARCH, gb.DEFAULT_DFLASH_ARCH) == 13
    assert pkg.compute_dflash2_reserved_blocks(arch, df_arch) == 4
    base_cfg = pkg.default_base_genai_config(arch=arch, dflash_arch=df_arch)
    assert base_cfg["engine"]["dynamic_batching"]["num_blocks"] == 133
    profiles = pkg.default_runtime_profiles(
        x_int4=arch.num_hidden_layers,
        num_experts=arch.num_experts,
        hidden_size=arch.hidden_size,
        inter_size=arch.moe_intermediate_size,
        reserved_blocks=pkg.compute_dflash2_reserved_blocks(arch, df_arch),
    )
    by_id = {p["id"]: p for p in profiles}
    assert by_id["gpu-128k"]["overlay"]["engine"]["dynamic_batching"]["num_blocks"] == 516
    assert by_id["gpu-256k"]["overlay"]["engine"]["dynamic_batching"]["num_blocks"] == 1028


def test_dflash2_reserved_blocks_implicit_defaults_honor_runtime_knobs(builders):
    gb, pkg = builders.gb, builders.pkg
    defaults = (gb.DEFAULT_TARGET_ARCH, gb.DEFAULT_DFLASH_ARCH)
    assert pkg.compute_dflash2_reserved_blocks() == 13
    assert pkg.compute_dflash2_reserved_blocks(block_size=128) == 25
    assert pkg.compute_dflash2_reserved_blocks(dflash2_max_snapshots=0) == 7
    for knobs in ({"block_size": 128}, {"dflash2_max_snapshots": 0}, {"max_batch": 4}):
        assert pkg.compute_dflash2_reserved_blocks(**knobs) == pkg.compute_dflash2_reserved_blocks(*defaults, **knobs)


def _write_kv_scale_file(path: Path, layer_ids: list[int], channels: int) -> Path:
    scales = [[0.5] * channels for _ in layer_ids]
    path.write_text(
        json.dumps({"layer_ids": layer_ids, "scales": {"k_scales": scales, "v_scales": scales}}), encoding="utf-8"
    )
    return path


def test_qwen4_int8_kv_cache_requires_calibrated_scales(builders, tmp_path):
    gb = builders.gb
    arch = gb.TargetArchSpec.from_hf_dir(*write_qwen4_checkpoint_configs(tmp_path))

    with pytest.raises(ValueError, match="--kv-scale-file"):
        gb.load_calibrated_kv_scales(arch=arch)
    with pytest.raises(ValueError, match="--kv-scale-file"):
        gb.build_target_model_proto({}, {}, arch=arch)
    with pytest.raises(ValueError, match="no scales for full-attention layers \\[39\\]"):
        gb.load_calibrated_kv_scales(
            _write_kv_scale_file(tmp_path / "short.json", list(arch.full_attention_layers[:-1]), 512), arch=arch
        )
    with pytest.raises(ValueError, match="expected \\(512,\\)"):
        gb.load_calibrated_kv_scales(
            _write_kv_scale_file(tmp_path / "bad.json", list(arch.full_attention_layers), 256), arch=arch
        )

    good = _write_kv_scale_file(tmp_path / "kv.json", list(arch.full_attention_layers), arch.qsa_kv_dim)
    scales = gb.load_calibrated_kv_scales(good, arch=arch)
    assert len(scales) == 2 * len(arch.full_attention_layers)
    assert scales["node_GuardedDSA_13_v_scale"].shape == (512,)
    assert len(gb.load_calibrated_kv_scales()) == 24

    # Correctly shaped but unusable scales must not be baked into the INT8 graph.
    ids = list(arch.full_attention_layers)
    for bad_value in (0.0, -0.5, float("nan"), float("inf")):
        data = json.loads(good.read_text(encoding="utf-8"))
        data["scales"]["v_scales"][3][7] = bad_value
        bad_path = tmp_path / "bad_value.json"
        bad_path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError, match=f"layer {ids[3]} v_scales must be finite and strictly positive"):
            gb.load_calibrated_kv_scales(bad_path, arch=arch)
    for bad_ids, message in (
        ([*ids[:-1], ids[0]], rf"layer ids \[{ids[0]}\] more than once"),
        ([*ids[:-1], ids[-1] + 0.5], "non-integral layer id"),
        ([*ids[:-1], str(ids[-1])], "non-integral layer id"),
    ):
        data = json.loads(good.read_text(encoding="utf-8"))
        data["layer_ids"] = bad_ids
        bad_path = tmp_path / "bad_ids.json"
        bad_path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            gb.load_calibrated_kv_scales(bad_path, arch=arch)


@pytest.mark.parametrize("qmax,expected", [(8, 0.03125), (128, 0.5), (None, 0.5)])
def test_qwen4_int8_kv_scales_respect_calibration_qmax(builders, tmp_path, qmax, expected):
    gb = builders.gb
    arch = gb.TargetArchSpec.from_hf_dir(*write_qwen4_checkpoint_configs(tmp_path))
    path = _write_kv_scale_file(tmp_path / "kv.json", list(arch.full_attention_layers), arch.qsa_kv_dim)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["qmax"] = qmax
    path.write_text(json.dumps(data), encoding="utf-8")
    scales = gb.load_calibrated_kv_scales(path, arch)
    assert all(arr.dtype == np.float32 and np.all(arr == expected) for arr in scales.values())


@pytest.mark.parametrize("qmax", [0, -8, True, "8", float("nan"), float("inf")])
def test_qwen4_int8_kv_scales_reject_invalid_calibration_qmax(builders, tmp_path, qmax):
    gb = builders.gb
    path = _write_kv_scale_file(tmp_path / "kv.json", list(gb.DEFAULT_TARGET_ARCH.full_attention_layers), 512)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["qmax"] = qmax
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="qmax must be"):
        gb.load_calibrated_kv_scales(path)


def _qwen4_bank_dir(gb, root: Path, arch, df_arch, *, bits: int = 8, record_arch: bool = True) -> tuple[Path, dict]:
    """Write a tensor-less bank directory whose `bank_metadata.json` mirrors Qwen4 bank shapes."""
    bank = root / "bank"
    bank.mkdir(parents=True)
    k_gdn = arch.linear_num_value_heads * arch.linear_value_head_dim
    k_qsa = arch.num_attention_heads * arch.head_dim
    locs = {
        "lm_head.weight_t.qweight": {"dims": [arch.vocab_size, arch.hidden_size // 32, 32]},
        "merged_proj.0.weight_t.qweight": {"dims": [arch.gdn_in_proj_dim, arch.hidden_size // 32, 4 * bits]},
        "model.layers.0.linear_attn.out_proj.weight_t.qweight": {"dims": [arch.hidden_size, k_gdn // 32, 4 * bits]},
        f"model.layers.{arch.num_hidden_layers - 1}.self_attn.o_proj.weight_t.qweight": {
            "dims": [arch.hidden_size, k_qsa // 32, 4 * bits]
        },
        f"dflash2.layers.{df_arch.num_hidden_layers - 1}.attn.o_proj.MatMul.weight.qweight": {
            "dims": [df_arch.hidden_size, 64, 16]
        },
        "/dflash2/layers.0/attention_conv/prepare.base_kernel.0": {
            "dims": [1, df_arch.num_conv_groups, df_arch.conv_group_size]
        },
    }
    for meta in locs.values():
        meta.update({"location": "matmul_int8.data", "offset": 0, "length": 0, "dtype": 2})
    if record_arch:
        gb.save_bank_metadata_to_dir(bank, locs, {}, target_arch=arch, dflash_arch=df_arch)
    else:
        gb.save_bank_metadata_to_dir(bank, locs, {})
    return bank, locs


def test_reused_qwen4_banks_record_arch_and_projection_bits(builders, tmp_path):
    gb, pkg = builders.gb, builders.pkg
    hf_dir, df_dir = write_qwen4_checkpoint_configs(tmp_path)
    arch = gb.TargetArchSpec.from_hf_dir(hf_dir, df_dir)
    df_arch = gb.DFlashArchSpec.from_hf_dir(df_dir)
    bank, locs = _qwen4_bank_dir(gb, tmp_path, arch, df_arch, bits=8)

    assert gb.infer_projection_bits(locs) == 8
    assert gb.load_bank_arch_metadata(bank) == (arch, df_arch, 8)

    # Without the checkpoint configs, the recorded Qwen4 architectures are used instead of the Qwen3.8 defaults.
    missing = tmp_path / "missing"
    assert pkg._resolve_reused_bank_arch(bank, locs, missing, missing, None) == (arch, df_arch)
    assert pkg._resolve_reused_bank_arch(bank, locs, None, None, 8)[1].num_conv_groups == 128

    # 8-bit banks cannot back 4-bit MatMulNBits nodes: rebuild from the checkpoint or fail.
    with pytest.raises(ValueError, match="8-bit but --linear-bits 4"):
        pkg._resolve_reused_bank_arch(bank, locs, missing, missing, 4)
    assert pkg._resolve_reused_bank_arch(bank, locs, hf_dir, df_dir, 4) is None
    assert pkg._resolve_reused_bank_arch(bank, locs, hf_dir, df_dir, 8) == (arch, df_arch)

    bank4, locs4 = _qwen4_bank_dir(gb, tmp_path / "b4", dataclasses.replace(arch, linear_bits=4), df_arch, bits=4)
    assert gb.load_bank_arch_metadata(bank4)[2] == 4
    with pytest.raises(ValueError, match="4-bit but --linear-bits 8"):
        pkg._resolve_reused_bank_arch(bank4, locs4, None, None, 8)
    assert pkg._resolve_reused_bank_arch(bank4, locs4, None, None, None)[0].linear_bits == 4


def test_legacy_non_qwen38_banks_without_arch_metadata_are_rejected(builders, tmp_path):
    gb, pkg = builders.gb, builders.pkg
    hf_dir, df_dir = write_qwen4_checkpoint_configs(tmp_path)
    arch = gb.TargetArchSpec.from_hf_dir(hf_dir, df_dir)
    df_arch = gb.DFlashArchSpec.from_hf_dir(df_dir)
    bank, locs = _qwen4_bank_dir(gb, tmp_path, arch, df_arch, record_arch=False)

    assert gb.load_bank_arch_metadata(bank) == (None, None, 8)
    with pytest.raises(ValueError, match=r"not a Qwen3\.8 bank.*drafter hidden_size=2048"):
        pkg._resolve_reused_bank_arch(bank, locs, None, None, None)
    assert pkg._resolve_reused_bank_arch(bank, locs, hf_dir, df_dir, None) == (arch, df_arch)


def test_legacy_bank_dimensions_are_compared_with_both_checkpoint_configs(builders, tmp_path, capsys):
    gb, pkg = builders.gb, builders.pkg
    hf_dir, df_dir = write_qwen4_checkpoint_configs(tmp_path)
    arch = gb.TargetArchSpec.from_hf_dir(hf_dir, df_dir)
    df_arch = gb.DFlashArchSpec.from_hf_dir(df_dir)

    # Legacy banks (no recorded architectures) of a deeper target and drafter than the checkpoint configs describe.
    deeper = dataclasses.replace(arch, num_hidden_layers=48)
    deeper_df = dataclasses.replace(df_arch, num_hidden_layers=df_arch.num_hidden_layers + 1)
    bank, locs = _qwen4_bank_dir(gb, tmp_path / "legacy", deeper, deeper_df, record_arch=False)
    assert gb.load_bank_arch_metadata(bank)[:2] == (None, None)
    assert pkg._resolve_reused_bank_arch(bank, locs, hf_dir, df_dir, None) is None
    out = capsys.readouterr().out
    assert "target num_hidden_layers=48 differs from --hf-dir (40)" in out
    assert f"drafter num_hidden_layers={deeper_df.num_hidden_layers} differs from --dflash-dir" in out


def test_reused_banks_require_the_recorded_drafter_checkpoint(builders, tmp_path, capsys):
    gb, pkg = builders.gb, builders.pkg
    hf_dir, df_dir = write_qwen4_checkpoint_configs(tmp_path)
    arch = gb.TargetArchSpec.from_hf_dir(hf_dir, df_dir)
    df_arch = gb.DFlashArchSpec.from_hf_dir(df_dir)
    weight = np.arange(64, dtype=np.uint16)
    _write_safetensors_file(df_dir / "model.safetensors", {"fc.weight": ("BF16", [64], weight.tobytes())})
    built_fp = pkg.checkpoint_fingerprint(df_dir)
    bank, locs = _qwen4_bank_dir(gb, tmp_path, arch, df_arch)
    gb.save_bank_metadata_to_dir(bank, locs, {}, dflash_checkpoint_fingerprint=built_fp)
    assert gb.load_bank_arch_metadata(bank) == (arch, df_arch, 8)  # the fingerprint keeps the recorded architectures
    assert pkg._resolve_reused_bank_arch(bank, locs, hf_dir, df_dir, None, built_fp) == (arch, df_arch)

    # Same architecture, same tensor names and shapes: only the drafter weights change.
    _write_safetensors_file(df_dir / "model.safetensors", {"fc.weight": ("BF16", [64], (weight ^ 0x8000).tobytes())})
    changed_fp = pkg.checkpoint_fingerprint(df_dir)
    assert changed_fp != built_fp and gb.DFlashArchSpec.from_hf_dir(df_dir) == df_arch
    assert pkg._resolve_reused_bank_arch(bank, locs, hf_dir, df_dir, None, changed_fp) is None
    assert "drafter weights differ from --dflash-dir" in capsys.readouterr().out
    with pytest.raises(ValueError, match="drafter weights differ from --dflash-dir"):
        pkg._resolve_reused_bank_arch(bank, locs, tmp_path / "missing", df_dir, None, changed_fp)

    # Banks that predate drafter fingerprints cannot be verified against a drafter checkpoint either.
    legacy, legacy_locs = _qwen4_bank_dir(gb, tmp_path / "legacy", arch, df_arch)
    assert pkg._resolve_reused_bank_arch(legacy, legacy_locs, hf_dir, df_dir, None, changed_fp) is None
    assert "records no drafter checkpoint fingerprint" in capsys.readouterr().out


def test_reused_banks_require_verified_target_weights(builders, tmp_path, capsys):
    gb, pkg = builders.gb, builders.pkg
    hf_dir, df_dir = write_qwen4_checkpoint_configs(tmp_path)
    arch = gb.TargetArchSpec.from_hf_dir(hf_dir, df_dir)
    df_arch = gb.DFlashArchSpec.from_hf_dir(df_dir)
    weight = np.arange(64, dtype=np.uint16)
    checkpoint = hf_dir / "model.safetensors"
    _write_safetensors_file(checkpoint, {"model.weight": ("BF16", [64], weight.tobytes())})
    original_fp = pkg.checkpoint_fingerprint(hf_dir)
    bank, locs = _qwen4_bank_dir(gb, tmp_path, arch, df_arch)

    assert pkg._resolve_reused_bank_arch(bank, locs, hf_dir, df_dir, None, target_fingerprint=original_fp) is None
    assert "records no target checkpoint fingerprint" in capsys.readouterr().out
    gb.save_bank_metadata_to_dir(bank, locs, {}, checkpoint_fingerprint=original_fp)
    assert pkg._resolve_reused_bank_arch(bank, locs, hf_dir, df_dir, None, target_fingerprint=original_fp) == (
        arch,
        df_arch,
    )

    _write_safetensors_file(checkpoint, {"model.weight": ("BF16", [64], (weight ^ 0x8000).tobytes())})
    changed_fp = pkg.checkpoint_fingerprint(hf_dir)
    assert changed_fp != original_fp
    assert gb.TargetArchSpec.from_hf_dir(hf_dir, df_dir) == arch
    assert pkg._resolve_reused_bank_arch(bank, locs, hf_dir, df_dir, None, target_fingerprint=changed_fp) is None
    assert "target weights differ from --hf-dir" in capsys.readouterr().out
    with pytest.raises(ValueError, match="target weights differ from --hf-dir"):
        pkg._resolve_reused_bank_arch(bank, locs, tmp_path / "missing", df_dir, None, target_fingerprint=changed_fp)


def test_offline_bank_reuse_preserves_fingerprints_and_rejects_unverifiable_checkpoints(
    builders, tmp_path, monkeypatch
):
    gb, pkg = builders.gb, builders.pkg
    hf_dir, df_dir = write_qwen4_checkpoint_configs(tmp_path)
    arch = dataclasses.replace(
        gb.TargetArchSpec.from_hf_dir(hf_dir, df_dir), num_experts=8, hidden_size=64, moe_intermediate_size=64
    )
    df_arch = gb.DFlashArchSpec.from_hf_dir(df_dir)
    bank, locs = _qwen4_bank_dir(gb, tmp_path, arch, df_arch)
    kernels = bytes(2 * df_arch.hidden_size)
    for lid in range(df_arch.num_hidden_layers):
        for kind in ("attention_conv", "mlp_conv"):
            for suffix in (
                "prepare.base_kernel.0",
                "prepare.base_kernel.1",
                "finish.base_kernel.0",
                "finish.base_kernel.1",
            ):
                locs[f"/dflash2/layers.{lid}/{kind}/{suffix}"] = {
                    "location": "dflash2.onnx.data",
                    "offset": 0,
                    "length": len(kernels),
                    "dtype": TensorProto.BFLOAT16,
                    "dims": [1, df_arch.num_conv_groups, df_arch.conv_group_size],
                }
    (bank / "dflash2.onnx.data").write_bytes(kernels)
    for name in (
        "embedding.onnx.data",
        "ple_table.txt",
        "ple_int8.data",
        "weights_pool.txt",
        "norm_and_rope.data",
        "attn_consts.data",
        "contrib_weights.data",
        "matmul_int8.data",
        "matmul_scales.data",
    ):
        (bank / name).touch()
    gb.save_bank_metadata_to_dir(
        bank, locs, {}, checkpoint_fingerprint="recorded-target", dflash_checkpoint_fingerprint="recorded-drafter"
    )
    synthetic, _ = make_synthetic_rc5_base_package(tmp_path / "synthetic", num_layers=arch.num_hidden_layers)
    for name in ("qmoe_int4.data", "qmoe_scales.data"):
        shutil.copy2(synthetic / name, bank / name)
    target_graph = onnx.load(str(synthetic / "model.onnx"), load_external_data=False)
    stub_graph = helper.make_model(helper.make_graph([], "g", [], []))
    monkeypatch.setattr(pkg, "validate_reused_positions", lambda *_: None)
    monkeypatch.setattr(gb, "load_calibrated_kv_scales", lambda *_, **__: None)
    context_length = 256
    monkeypatch.setattr(pkg, "DEFAULT_MAX_CONTEXT_LENGTH", context_length)
    monkeypatch.setattr(gb, "write_weights_pool_txt", lambda *_: None)
    for name in ("build_embedding_model_proto", "build_dflash2_model_proto"):
        monkeypatch.setattr(gb, name, lambda *_, **__: stub_graph)
    monkeypatch.setattr(gb, "build_target_model_proto", lambda *_, **__: target_graph)
    out = tmp_path / "offline"
    argv = ["--reuse-banks-from", str(bank), "--out", str(out), "--copy", "--bs4", "32"]
    monkeypatch.setattr(pkg, "DEFAULT_HF_DIR", tmp_path / "unavailable-target")
    monkeypatch.setattr(pkg, "DEFAULT_DFLASH_DIR", tmp_path / "unavailable-drafter")
    # Without --hf-dir, the default all-INT4 recipe follows the recorded 40-layer target, not the 48-layer default.
    assert arch.num_hidden_layers == 40
    assert pkg.main(argv) == 0
    assert (out / "model.onnx").is_file()
    assert (out / "genai_config.json").is_file()
    metadata = json.loads((out / "bank_metadata.json").read_text())
    assert metadata["checkpoint_fingerprint"] == "recorded-target"
    assert metadata["dflash_checkpoint_fingerprint"] == "recorded-drafter"
    # Default exports keep a full verify window and additional positional lookahead at the context limit.
    locations, _ = gb.load_bank_metadata_from_dir(out)
    positions = builders.rope.validate_reused_positions(out, locations)
    assert positions["capacity"] is None  # The extra rows do not opt into an explicit cache layout.
    assert positions["target_rows"] == positions["draft_rows"] == context_length + 16

    before = snapshot(out)
    with pytest.raises(ValueError, match="Cannot verify checkpoint supplied with --hf-dir"):
        pkg.main([*argv, "--hf-dir", str(hf_dir)])
    (df_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"weight": "missing.safetensors"}}))
    with pytest.raises(ValueError, match=r"--dflash-dir: .*missing checkpoint shard"):
        pkg.main([*argv, "--dflash-dir", str(df_dir)])
    # Indexed shards that exist but are empty, truncated, or lack an indexed tensor also fail before any reset.
    (df_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"weight": "shard.safetensors"}}))
    header = json.dumps({"weight": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}).encode()
    full_shard = struct.pack("<Q", len(header)) + header + b"\x00" * 16
    other_header = json.dumps({"other": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}).encode()
    # A range whose length disagrees with its dtype and shape is as unreadable as a truncated one.
    short_header = json.dumps({"weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 16]}}).encode()
    for broken in (
        b"",
        full_shard[:-1],
        struct.pack("<Q", len(other_header)) + other_header + b"\x00" * 16,
        struct.pack("<Q", len(short_header)) + short_header + b"\x00" * 16,
    ):
        (df_dir / "shard.safetensors").write_bytes(broken)
        with pytest.raises(ValueError, match=r"Cannot verify checkpoint supplied with --dflash-dir"):
            pkg.main([*argv, "--dflash-dir", str(df_dir)])

    (df_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(("weight", "weight_scale_inv"), "shard.safetensors")})
    )

    def write_indexed_pair(dtype, weight_shape, scale_shape, scale_dtype="F32"):
        weight_bytes = math.prod(weight_shape) * (1 if dtype == "F8_E4M3" else 2)
        scale_bytes = math.prod(scale_shape) * (4 if scale_dtype == "F32" else 2)
        _write_safetensors_file(
            df_dir / "shard.safetensors",
            {
                "weight": (dtype, weight_shape, bytes(weight_bytes)),
                "weight_scale_inv": (scale_dtype, scale_shape, bytes(scale_bytes)),
            },
        )

    for dtype, weight_shape, scale_shape, scale_dtype, error in (
        ("F8_E4M3", [4, 4], [1], "F32", "Incompatible FP8 weight/scale geometry"),
        ("F8_E4M3", [4, 4], [3, 2], "F32", "Incompatible FP8 weight/scale geometry"),
        ("F8_E4M3", [2, 4, 4], [3, 2, 2], "F32", "Incompatible FP8 weight/scale geometry"),
        ("BF16", [4, 4], [2, 2], "F32", "Expected F8_E4M3"),
        ("F8_E4M3", [4, 4], [2, 2], "F16", "Unsupported safetensors dtype 'F16' for weight_scale_inv"),
    ):
        write_indexed_pair(dtype, weight_shape, scale_shape, scale_dtype)
        # Decode constraints apply only when the build reads this tensor.
        assert pkg._requested_checkpoint_fingerprint(df_dir, "--dflash-dir")
        with pytest.raises(ValueError, match=error):
            pkg.HFCheckpointReader(df_dir).read_tensor("weight")

    write_indexed_pair("F8_E4M3", [2, 4, 4], [1, 2, 2])
    assert pkg._requested_checkpoint_fingerprint(df_dir, "--dflash-dir")
    assert pkg.HFCheckpointReader(df_dir).read_tensor("weight").shape == (2, 4, 4)

    # The reader never selects an unindexed tensor, so an unindexed F16 copy next to the readable indexed BF16 weight is
    # accepted; its byte range is still checked.
    (df_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"weight": "shard.safetensors"}}))
    write_indexed_pair("F8_E4M3", [4, 4], [2, 2])
    assert pkg._requested_checkpoint_fingerprint(df_dir, "--dflash-dir")
    with pytest.raises(ValueError, match="has no indexed weight_scale_inv"):
        pkg.HFCheckpointReader(df_dir).read_tensor("weight")

    def write_with_unindexed_f16(f16_end):
        header = json.dumps(
            {
                "weight": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 8]},
                "weight_f16": {"dtype": "F16", "shape": [4], "data_offsets": [8, f16_end]},
            }
        ).encode()
        (df_dir / "shard.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + bytes(16))

    write_with_unindexed_f16(16)
    assert pkg._requested_checkpoint_fingerprint(df_dir, "--dflash-dir")
    assert pkg.HFCheckpointReader(df_dir).read_tensor("weight").shape == (4,)
    write_with_unindexed_f16(18)
    with pytest.raises(ValueError, match="weight_f16 ends past its"):
        pkg._requested_checkpoint_fingerprint(df_dir, "--dflash-dir")

    # A recipe that does not cover the reused target fails before the previous package is deleted.
    with pytest.raises(ValueError, match="covers 48 layers but the target has 40"):
        pkg.main([*argv, "--qmoe-xyz", "48,0,0"])
    assert snapshot(out) == before

    # Offline reuse keeps the reused target, so a same-shaped shared-pool bank of another checkpoint is rejected.
    shared = tmp_path / "shared_pool"
    shared.mkdir()
    for name in ("qmoe_int4.data", "qmoe_scales.data"):
        (bank / name).replace(shared / name)
    pool_argv = [*argv, "--pool-dir", str(shared)]
    pool_argv[pool_argv.index("--out") + 1] = str(tmp_path / "offline_pool")
    (shared / "bank_metadata.json").write_text(json.dumps({"checkpoint_fingerprint": "other-target"}))
    with pytest.raises(FileNotFoundError, match="Pass --hf-dir"):
        pkg.main(pool_argv)
    (shared / "bank_metadata.json").write_text(json.dumps({"checkpoint_fingerprint": "recorded-target"}))
    assert pkg.main(pool_argv) == 0
    published = snapshot(tmp_path / "offline_pool")
    (shared / "bank_metadata.json").write_text(json.dumps({"checkpoint_fingerprint": "other-target"}))
    with pytest.raises(FileNotFoundError, match="Pass --hf-dir"):
        pkg.main(pool_argv)
    assert snapshot(tmp_path / "offline_pool") == published
    (shared / "bank_metadata.json").write_text(json.dumps({"checkpoint_fingerprint": "recorded-target"}))
    # A legacy reused target records no fingerprint, so no shared-pool bank can be verified against it. The missing banks
    # (INT4, or the INT3/INT2 ones of another recipe) are rejected before the previously published package is reset.
    legacy_meta = json.loads((bank / "bank_metadata.json").read_text())
    legacy_meta.pop("checkpoint_fingerprint")
    (bank / "bank_metadata.json").write_text(json.dumps(legacy_meta))
    with pytest.raises(FileNotFoundError, match="records no target checkpoint fingerprint"):
        pkg.main(pool_argv)
    with pytest.raises(FileNotFoundError, match=r"Missing QMoE bank files .*int2.*records no target"):
        pkg.main([*pool_argv, "--qmoe-xyz", "0,0,40"])
    assert snapshot(tmp_path / "offline_pool") == published


def test_fresh_export_writes_target_and_draft_tables_with_lookahead_rows(builders, tmp_path, monkeypatch):
    gb, rope = builders.gb, builders.rope
    hf_dir, df_dir = write_qwen4_checkpoint_configs(tmp_path)
    arch = gb.TargetArchSpec.from_hf_dir(hf_dir, df_dir)
    df_arch = gb.DFlashArchSpec.from_hf_dir(df_dir)
    rows = rope.ContextCapacity(256).positional_rows
    assert rows == 256 + 16

    class FakeCheckpoint:
        def __init__(self, *_):
            pass

        def read_tensor(self, name):
            if name.endswith(".base_kernel"):
                return torch.zeros(2, 2, df_arch.num_conv_groups, df_arch.conv_group_size)
            return torch.zeros(2, 2)

    def fake_quant(weight, **_):
        return torch.zeros(1, dtype=torch.uint8), torch.zeros(1, dtype=torch.bfloat16)

    monkeypatch.setattr(gb, "CheckpointTensorLoader", FakeCheckpoint)
    out = tmp_path / "fresh"
    out.mkdir()
    locations, _ = gb.build_target_non_qmoe_from_hf(
        FakeCheckpoint(), out, fake_quant, max_rotary_rows=rows, rope_config=rope.DEFAULT_ROPE, arch=arch
    )
    embed = {"location": "embedding.onnx.data", "offset": 0, "length": 2, "dtype": TensorProto.BFLOAT16, "dims": [1]}
    shared = {
        "model.embed_tokens.weight": embed,
        "model.embed_tokens.weight.row_scales": embed,
        **{name: locations[name] for name in ("lm_head.weight_t.qweight", "lm_head.weight_t.scales")},
    }
    locations.update(gb.build_dflash2_from_hf(df_dir, out, shared, fake_quant, max_position=rows, dflash_arch=df_arch))
    gb.save_bank_metadata_to_dir(
        out, locations, {}, rope.position_config(rope.DEFAULT_ROPE, rows, rows, None, df_arch.rope_theta)
    )

    # validate_reused_positions compares every row of the exported bytes with the reference RoPE values.
    positions = rope.validate_reused_positions(out, locations)
    assert positions["target_rows"] == positions["draft_rows"] == rows


def test_base_pkg_recovers_qwen4_arch_from_package(builders, tmp_path):
    gb, pkg = builders.gb, builders.pkg
    hf_dir, df_dir = write_qwen4_checkpoint_configs(tmp_path)
    arch = gb.TargetArchSpec.from_hf_dir(hf_dir, df_dir)
    df_arch = gb.DFlashArchSpec.from_hf_dir(df_dir)
    empty_model = helper.make_model(helper.make_graph([], "g", [], []))

    # Legacy Qwen4 package: no recorded architectures, so genai_config.json and the bank shapes are used.
    bank, _ = _qwen4_bank_dir(gb, tmp_path, arch, df_arch, record_arch=False)
    (bank / "genai_config.json").write_text(
        json.dumps(pkg.default_base_genai_config(arch=arch, dflash_arch=df_arch)), encoding="utf-8"
    )
    got, got_df = pkg._recover_base_pkg_arch(bank, empty_model, None, None)
    assert (got.hidden_size, got.num_hidden_layers, got.num_attention_heads) == (2048, 40, 16)
    assert got.linear_num_value_heads == 32
    assert got_df.num_conv_groups == 128
    assert pkg.compute_dflash2_reserved_blocks(got, got_df) == 4
    cfg = pkg.default_base_genai_config()
    pkg.configure_rc5_genai_config(
        cfg, has_int3_layers=False, x_int4=got.num_hidden_layers, arch=got, dflash_arch=got_df
    )
    assert cfg["model"]["decoder"]["num_attention_heads"] == 16

    # Recorded architectures win.
    gb.save_bank_metadata_to_dir(bank, *gb.load_bank_metadata_from_dir(bank), target_arch=arch, dflash_arch=df_arch)
    assert pkg._recover_base_pkg_arch(bank, empty_model, None, None) == (arch, df_arch)


def test_fuse_dsa_qknorm_rotary_gate_and_precision_preserves_output_gate(builders, tmp_path):
    prec = import_precision_options()
    g = helper.make_graph(
        [
            helper.make_node("Reshape", ["q_gate", "c_q4d"], ["q_4d"], name="node_GuardedDSA_4/QsaProjPrep/ReshapeQ4D"),
            helper.make_node(
                "Split",
                ["q_4d", "c_split"],
                ["q_only_4d", "gate_only_4d"],
                name="node_GuardedDSA_4/QsaProjPrep/ReshapeQ4D/SplitQGate",
                axis=-1,
            ),
            helper.make_node(
                "RMSNormRotary",
                ["q_only_4d", "q_norm", "position_ids", "cos", "sin"],
                ["q_rot"],
                name="node_GuardedDSA_4/QsaProjPrep/RMSNormRotaryQ",
                domain="com.microsoft",
                epsilon=1e-6,
                rotary_embedding_dim=64,
            ),
            helper.make_node("Reshape", ["k_3d", "c_k4d"], ["k_4d"], name="node_GuardedDSA_4/QsaProjPrep/ReshapeK4D"),
            helper.make_node(
                "RMSNormRotary",
                ["k_4d", "k_norm", "position_ids", "cos", "sin"],
                ["k_rot"],
                name="node_GuardedDSA_4/QsaProjPrep/RMSNormRotaryK",
                domain="com.microsoft",
                epsilon=1e-6,
                rotary_embedding_dim=64,
            ),
            helper.make_node(
                "DynamicSparseAttention",
                [
                    "q_rot",
                    "k_rot",
                    "v_3d",
                    "pk",
                    "pv",
                    "",
                    "",
                    "idx",
                    "cnt",
                    "seqk",
                    "tseq",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "clen",
                    "k_sc",
                    "v_sc",
                ],
                ["dsa_out", "prk", "prv", "val"],
                name="node_GuardedDSA_4",
                domain="com.microsoft",
                kv_num_heads=2,
                num_heads=16,
                scale=0.0625,
            ),
            helper.make_node(
                "Reshape", ["gate_only_4d", "c_3d"], ["gate_3d"], name="node_GuardedDSA_4/SigmoidGateMul/ReshapeGate3D"
            ),
            helper.make_node("Sigmoid", ["gate_3d"], ["gate_sig"], name="node_GuardedDSA_4/SigmoidGateMul/SigmoidGate"),
            helper.make_node(
                "Mul", ["dsa_out", "gate_sig"], ["final_out"], name="node_GuardedDSA_4/SigmoidGateMul/MulGate"
            ),
        ],
        "dsa_fuse_test",
        [
            helper.make_tensor_value_info(name, elem, ["n"])
            for name, elem in (
                ("q_gate", TensorProto.FLOAT16),
                ("k_3d", TensorProto.FLOAT16),
                ("v_3d", TensorProto.FLOAT16),
                ("pk", TensorProto.INT8),
                ("pv", TensorProto.INT8),
                ("idx", TensorProto.INT32),
                ("cnt", TensorProto.INT32),
                ("seqk", TensorProto.INT32),
                ("tseq", TensorProto.INT32),
                ("clen", TensorProto.INT32),
                ("k_sc", TensorProto.FLOAT),
                ("v_sc", TensorProto.FLOAT),
                ("position_ids", TensorProto.INT64),
                ("cos", TensorProto.FLOAT),
                ("sin", TensorProto.FLOAT),
                ("q_norm", TensorProto.FLOAT),
                ("k_norm", TensorProto.FLOAT),
            )
        ],
        [helper.make_tensor_value_info("final_out", TensorProto.FLOAT16, ["n"])],
        initializer=[
            numpy_helper.from_array(np.array([0, 0, 16, 512], dtype=np.int64), name="c_q4d"),
            numpy_helper.from_array(np.array([256, 256], dtype=np.int64), name="c_split"),
            numpy_helper.from_array(np.array([0, 0, 2, 256], dtype=np.int64), name="c_k4d"),
            numpy_helper.from_array(np.array([0, 0, 4096], dtype=np.int64), name="c_3d"),
        ],
    )
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)])
    for exposed in ("q_rot", "k_rot", "k_4d", "gate_sig", "dsa_out"):
        observable = copy.deepcopy(model)
        observable.graph.output.append(helper.make_tensor_value_info(exposed, TensorProto.FLOAT16, ["n"]))
        before = observable.SerializeToString()
        assert prec.fuse_dsa_qknorm_rotary_gate(observable) == 0
        assert observable.SerializeToString() == before
    for norm_name in ("RMSNormRotaryQ", "RMSNormRotaryK"):
        converted = copy.deepcopy(model)
        norm = next(n for n in converted.graph.node if n.name.endswith(norm_name))
        norm.attribute.append(helper.make_attribute("output_fp16", 1))
        before = converted.SerializeToString()
        assert prec.fuse_dsa_qknorm_rotary_gate(converted) == 0
        assert converted.SerializeToString() == before
    # The fixture is a legacy graph: the output-gate Reshape is emitted after the attention node.
    gate_reshape_name = "node_GuardedDSA_4/SigmoidGateMul/ReshapeGate3D"
    names = [n.name for n in model.graph.node]
    assert names.index(gate_reshape_name) > names.index("node_GuardedDSA_4")
    fused = prec.fuse_dsa_qknorm_rotary_gate(model)
    assert fused == 1
    names = [n.name for n in model.graph.node]
    assert names.index(gate_reshape_name) < names.index("node_GuardedDSA_4")
    onnx.checker.check_model(model)
    model_path = tmp_path / "fused.onnx"
    onnx.save(model, str(model_path))
    reloaded = onnx.load(str(model_path))
    onnx.checker.check_model(reloaded)
    produced = {i.name for i in reloaded.graph.input} | {i.name for i in reloaded.graph.initializer}
    for node in reloaded.graph.node:
        assert all(not x or x in produced for x in node.input), node.name
        produced.update(node.output)
    model = reloaded
    assert [n for n in model.graph.node if n.op_type in ("RMSNormRotary", "Sigmoid", "Mul")] == []
    assert "c_k4d" not in {i.name for i in model.graph.initializer}
    dsa = next(n for n in model.graph.node if n.op_type == "DynamicSparseAttention")
    attrs = {a.name: helper.get_attribute_value(a) for a in dsa.attribute}
    assert attrs["do_rotary"] == 1
    assert abs(attrs["qk_norm_epsilon"] - 1e-6) < 1e-12
    assert list(dsa.input) == [
        "node_GuardedDSA_4/QsaProjPrep/q_only_3d",
        "k_3d",
        "v_3d",
        "pk",
        "pv",
        "",
        "",
        "idx",
        "cnt",
        "seqk",
        "tseq",
        "cos",
        "sin",
        "position_ids",
        "q_norm",
        "k_norm",
        "",
        "clen",
        "k_sc",
        "v_sc",
        "gate_3d",
    ]
    assert dsa.output[0] == "final_out"


def test_kv_fp16_precision_keeps_fused_query_and_key_types_equal(builders, tmp_path, monkeypatch):
    po = import_precision_options()
    monkeypatch.setattr(
        po,
        "HFCheckpointReader",
        lambda *args, **kwargs: types.SimpleNamespace(
            read_bf16_tensor=lambda name: torch.ones((2, 4), dtype=torch.bfloat16)
        ),
    )
    inputs = [
        "query",
        "key",
        "value",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "cos",
        "sin",
        "pos",
        "qn",
        "kn",
        "",
        "",
        "",
        "",
        "gate",
    ]
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "DynamicSparseAttention",
                    inputs,
                    ["out"],
                    name="node_GuardedDSA_4",
                    domain="com.microsoft",
                    do_rotary=1,
                )
            ],
            "fused",
            [
                helper.make_tensor_value_info(name, dtype, [1, 1, 4])
                for name, dtype in (
                    ("query", TensorProto.BFLOAT16),
                    ("key", TensorProto.FLOAT16),
                    ("value", TensorProto.FLOAT16),
                )
            ],
            [],
            initializer=[numpy_helper.from_array(np.ones((8, 32), dtype=np.float32), "model.rotary_emb.cos_cache")],
        )
    )
    onnx.save(model, str(tmp_path / "model.onnx"))
    po.apply_precision_config_to_package(
        tmp_path,
        po.PrecisionConfig(qsa_qkv_dtype="kv_fp16", indexer_dtype="fp32", external_data_layout="separate"),
    )
    reloaded = onnx.load(str(tmp_path / "model.onnx"), load_external_data=False)
    dsa = next(n for n in reloaded.graph.node if n.op_type == "DynamicSparseAttention")
    cast = next(n for n in reloaded.graph.node if list(n.output) == [dsa.input[0]])
    assert cast.op_type == "Cast" and list(cast.input) == ["query"]
    assert helper.get_attribute_value(next(a for a in cast.attribute if a.name == "to")) == TensorProto.FLOAT16
    assert dsa.input[1] == "key"
    assert dsa.input[20] == "gate"


def test_fused_dsa_matches_unfused_ort_outputs(builders, tmp_path):
    import onnxruntime as ort  # noqa: PLC0415
    from onnxruntime.capi._pybind_state import get_all_operator_schema  # noqa: PLC0415

    if "CUDAExecutionProvider" not in ort.get_available_providers():
        pytest.skip("DSA parity requires the CUDA execution provider")
    schema = next(s for s in get_all_operator_schema() if s.name == "DynamicSparseAttention")
    if not any(i.name == "output_gate" for i in schema.inputs):
        pytest.skip("DSA parity requires ORT with the fused output_gate ABI (ORT #34462)")
    po = import_precision_options()
    rng = np.random.default_rng(42)
    batch, seq, heads, kv_heads, dim = 1, 2, 16, 2, 256
    arrays = {
        "q_gate": rng.normal(0, 0.3, (batch, seq, heads * dim * 2)),
        "k_3d": rng.normal(0, 0.3, (batch, seq, kv_heads * dim)),
        "v_3d": rng.normal(0, 0.3, (batch, seq, kv_heads * dim)),
        "pk": np.zeros((batch, kv_heads, 4, dim)),
        "pv": np.zeros((batch, kv_heads, 4, dim)),
    }
    inits = []
    for name, array in arrays.items():
        tensor = TensorProto(name=name, data_type=TensorProto.BFLOAT16, dims=list(array.shape))
        tensor.raw_data = torch.tensor(array, dtype=torch.bfloat16).view(torch.uint16).numpy().tobytes()
        inits.append(tensor)
    angles = np.arange(seq)[:, None] * np.power(10000.0, -np.arange(32)[None, :] / 32)
    constants = {
        "q_shape": np.array([batch, seq, heads, 2 * dim], dtype=np.int64),
        "k_shape": np.array([batch, seq, kv_heads, dim], dtype=np.int64),
        "flat_shape": np.array([batch, seq, heads * dim], dtype=np.int64),
        "split": np.array([dim, dim], dtype=np.int64),
        "position_ids": np.arange(seq, dtype=np.int64).reshape(batch, seq),
        "cos": np.cos(angles).astype(np.float32),
        "sin": np.sin(angles).astype(np.float32),
        "q_norm": rng.uniform(0.75, 1.25, dim).astype(np.float32),
        "k_norm": rng.uniform(0.75, 1.25, dim).astype(np.float32),
        "indices": np.array([[0, 0], [0, 1]], dtype=np.int32),
        "counts": np.array([1, 2], dtype=np.int32),
        "seqlens": np.array([seq - 1], dtype=np.int32),
        "total": np.array(seq, dtype=np.int32),
    }
    inits.extend(numpy_helper.from_array(array, name) for name, array in constants.items())
    nodes = [
        helper.make_node("Reshape", ["q_gate", "q_shape"], ["qg4d"]),
        helper.make_node("Split", ["qg4d", "split"], ["q4d", "gate4d"], axis=-1),
        helper.make_node(
            "RMSNormRotary",
            ["q4d", "q_norm", "position_ids", "cos", "sin"],
            ["q_rot"],
            domain="com.microsoft",
            rotary_embedding_dim=64,
            epsilon=1e-6,
        ),
        helper.make_node("Reshape", ["k_3d", "k_shape"], ["k4d"]),
        helper.make_node(
            "RMSNormRotary",
            ["k4d", "k_norm", "position_ids", "cos", "sin"],
            ["k_rot"],
            domain="com.microsoft",
            rotary_embedding_dim=64,
            epsilon=1e-6,
        ),
        helper.make_node(
            "DynamicSparseAttention",
            ["q_rot", "k_rot", "v_3d", "pk", "pv", "", "", "indices", "counts", "seqlens", "total"],
            ["attn", "present_k", "present_v"],
            name="dsa",
            domain="com.microsoft",
            num_heads=heads,
            kv_num_heads=kv_heads,
            scale=dim**-0.5,
            attention_mode="selected_only",
            selected_kv_source="main",
            is_causal=1,
        ),
        helper.make_node("Reshape", ["gate4d", "flat_shape"], ["gate3d"]),
        helper.make_node("Sigmoid", ["gate3d"], ["gate_sig"]),
        helper.make_node("Mul", ["attn", "gate_sig"], ["gated"]),
    ]
    outputs = []
    for name, shape in (
        ("gated", [batch, seq, heads * dim]),
        ("present_k", [batch, kv_heads, 4, dim]),
        ("present_v", [batch, kv_heads, 4, dim]),
    ):
        nodes.append(helper.make_node("Cast", [name], [f"{name}_fp32"], to=TensorProto.FLOAT))
        outputs.append(helper.make_tensor_value_info(f"{name}_fp32", TensorProto.FLOAT, shape))
    unfused = helper.make_model(
        helper.make_graph(nodes, "parity", [], outputs, initializer=inits),
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
    )
    unfused.ir_version = 10
    fused = copy.deepcopy(unfused)
    assert po.fuse_dsa_qknorm_rotary_gate(fused) == 1
    results = []
    for name, model in (("unfused", unfused), ("fused", fused)):
        onnx.checker.check_model(model)
        path = tmp_path / f"{name}.onnx"
        onnx.save(model, str(path))
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        session = ort.InferenceSession(str(path), options, providers=["CUDAExecutionProvider"])
        results.append(session.run(None, {}))
    for expected, actual in zip(*results, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=0.03, atol=0.03)


def _make_consolidation_fixture_package(pkg_dir: Path) -> dict[str, bytes]:
    """Synthetic multi-file package: 2 target .data files, 2 dflash2 .data files, embedding.onnx.data, 2 PLE files.

    `dflash2_lmhead.data` is also referenced by `embedding.onnx` and `weights_pool.txt`, besides the drafter.
    """
    pkg_dir.mkdir()
    (pkg_dir / "ple").mkdir()
    blobs = {
        "wa": bytes(range(64)) * 4,
        "wb": bytes(range(64, 128)) * 4,
        "df1": b"\x33" * 256,
        "df2": b"\x55" * 192,
        "emb": b"\x77" * 512,
    }
    (pkg_dir / "dense_a.data").write_bytes(blobs["wa"])
    (pkg_dir / "qmoe_b.data").write_bytes(blobs["wb"])
    (pkg_dir / "dflash2.onnx.data").write_bytes(blobs["df1"])
    (pkg_dir / "dflash2_lmhead.data").write_bytes(b"\x00" * 64 + blobs["df2"])
    (pkg_dir / "embedding.onnx.data").write_bytes(blobs["emb"])

    def _ext_tensor(name: str, loc: str, off: int, ln: int) -> TensorProto:
        t = TensorProto(name=name, data_type=TensorProto.UINT8, dims=[ln], data_location=TensorProto.EXTERNAL)
        for k, v in (("location", loc), ("offset", str(off)), ("length", str(ln))):
            e = t.external_data.add()
            e.key, e.value = k, v
        return t

    def _model(name: str, inits: list[TensorProto]) -> onnx.ModelProto:
        return helper.make_model(
            helper.make_graph(
                [helper.make_node("Identity", [inits[0].name], ["out"])],
                name,
                [],
                [helper.make_tensor_value_info("out", TensorProto.UINT8, ["n"])],
                initializer=inits,
            )
        )

    n = {k: len(v) for k, v in blobs.items()}
    onnx.save(
        _model("target", [_ext_tensor("wa", "dense_a.data", 0, n["wa"]), _ext_tensor("wb", "qmoe_b.data", 0, n["wb"])]),
        str(pkg_dir / "model.onnx"),
    )
    onnx.save(
        _model(
            "df",
            [
                _ext_tensor("df1", "dflash2.onnx.data", 0, n["df1"]),
                _ext_tensor("df2", "dflash2_lmhead.data", 64, n["df2"]),
                _ext_tensor("shared_wb", "qmoe_b.data", 0, n["wb"]),
            ],
        ),
        str(pkg_dir / "dflash2.onnx"),
    )
    onnx.save(
        _model(
            "emb",
            [
                _ext_tensor("emb", "embedding.onnx.data", 0, n["emb"]),
                _ext_tensor("tied_df2", "dflash2_lmhead.data", 64, n["df2"]),
            ],
        ),
        str(pkg_dir / "embedding.onnx"),
    )
    (pkg_dir / "weights_pool.txt").write_text(
        f"qwen4_weights_pool 1\npool 0 2 0 {n['wb']} 1 {n['wb']} qmoe_b.data\n"
        f"pool 1 2 64 {n['df2']} 1 {n['df2']} dflash2_lmhead.data\nsession target wb 0\n",
        encoding="utf-8",
    )

    blobs["ple0"] = bytes(range(128)) * 3  # 3 rows x 128B
    blobs["ple1"] = bytes(range(128, 256)) * 2  # 2 rows x 128B
    (pkg_dir / "ple" / "ple_int8_00.data").write_bytes(blobs["ple0"])
    (pkg_dir / "ple" / "ple_int8_01.data").write_bytes(blobs["ple1"])
    (pkg_dir / "ple_table.txt").write_text(
        "qwen4_ple_table 1\nn_heads 1\nhead_dim 128\nheads_per_ngram 1\neos 0\nscale -0.01\n"
        "mult 1 1 1 0\nvocab 5\noffset 0\n"
        "shard ple/ple_int8_00.data 0 3\n"
        "shard ple/ple_int8_01.data 0 2\n",
        encoding="utf-8",
    )
    return blobs


def _ext_locations(model_path: Path) -> dict[str, dict[str, str]]:
    m = onnx.load(str(model_path), load_external_data=False)
    return {t.name: {kv.key: kv.value for kv in t.external_data} for t in m.graph.initializer}


def test_external_data_consolidation_per_model_and_ple_64k_alignment(builders, tmp_path):
    prec = import_precision_options()
    pkg_dir = tmp_path / "pkg"
    blobs = _make_consolidation_fixture_package(pkg_dir)

    # 1. per-model consolidation (default ON): 4 .data files total + 64 KiB aligned PLE shards
    info_pm = prec.consolidate_package_external_data(pkg_dir, include_bank_metadata=False, ple_num_files=1)
    assert info_pm["consolidated"] is True
    data_files = sorted(p.relative_to(pkg_dir).as_posix() for p in pkg_dir.rglob("*.data"))
    assert data_files == ["dflash2.onnx.data", "embedding.onnx.data", "model.onnx.data", "ple_int8.data"]
    assert not (pkg_dir / "ple").exists()
    assert "dflash2_lmhead.data" in info_pm["removed_files"]

    # Verify PLE shard 64 KiB alignment and exact byte contents
    ple_blob = (pkg_dir / "ple_int8.data").read_bytes()
    assert len(ple_blob) % prec.PLE_SSD_ALIGN == 0
    shard_lines = [ln.split() for ln in (pkg_dir / "ple_table.txt").read_text().splitlines() if ln.startswith("shard ")]
    assert len(shard_lines) == 2
    for (_tag, rel, off_s, rows_s), expected in zip(shard_lines, (blobs["ple0"], blobs["ple1"]), strict=True):
        off = int(off_s)
        assert rel == "ple_int8.data"
        assert off % prec.PLE_SSD_ALIGN == 0
        assert ple_blob[off : off + int(rows_s) * 128] == expected

    # Each graph keeps its own weights in its own file; shared target weights stay in model.onnx.data.
    own_files = {
        "model.onnx": {"wa": "model.onnx.data", "wb": "model.onnx.data"},
        "dflash2.onnx": {"df1": "dflash2.onnx.data", "df2": "dflash2.onnx.data", "shared_wb": "dflash2.onnx.data"},
        "embedding.onnx": {"emb": "embedding.onnx.data", "tied_df2": "dflash2.onnx.data"},
    }
    expected_values = {**blobs, "shared_wb": blobs["wb"], "tied_df2": blobs["df2"]}
    for graph_name, locations in own_files.items():
        assert {k: v["location"] for k, v in _ext_locations(pkg_dir / graph_name).items()} == locations
        reloaded = onnx.load(str(pkg_dir / graph_name), load_external_data=True)
        for init in reloaded.graph.initializer:
            assert numpy_helper.to_array(init).tobytes() == expected_values[init.name], (graph_name, init.name)

    # Every consumer of the folded drafter file, including the weights pool, now points into dflash2.onnx.data.
    pool_text = (pkg_dir / "weights_pool.txt").read_text()
    pool_lines = [ln.split() for ln in pool_text.splitlines() if ln.startswith("pool ")]
    assert {p[-1] for p in pool_lines} == {"model.onnx.data", "dflash2.onnx.data"}
    df_pool = next(p for p in pool_lines if p[-1] == "dflash2.onnx.data")
    df_off = int(df_pool[3])
    assert (pkg_dir / "dflash2.onnx.data").read_bytes()[df_off : df_off + len(blobs["df2"])] == blobs["df2"]

    # 2. Verify default-ON CLI resolution and opt-out flags; the merged drafter layout is gone.
    import argparse

    ap = argparse.ArgumentParser()
    prec.add_precision_cli_args(ap)
    cfg_def = prec.resolve_precision_config(ap.parse_args([]))
    assert cfg_def.consolidate_data_files is True
    assert cfg_def.external_data_layout == "per-model"
    assert cfg_def.effective_ple_num_files() == 1
    assert cfg_def.wants_consolidation() is True
    assert cfg_def.is_non_default() is False
    with pytest.raises(SystemExit):
        ap.parse_args(["--external-data-layout", "minimal"])

    cfg_sep = prec.resolve_precision_config(ap.parse_args(["--no-consolidate-data-files"]))
    assert cfg_sep.consolidate_data_files is False
    assert cfg_sep.external_data_layout == "separate"
    assert cfg_sep.effective_ple_num_files() == 10
    assert cfg_sep.wants_consolidation() is False

    cfg_ple = prec.resolve_precision_config(ap.parse_args(["--ple-num-files", "2"]))
    assert cfg_ple.effective_ple_num_files() == 2
    assert prec.resolve_ple_relayout_count(cfg_ple.external_data_layout, cfg_ple.ple_num_files) == 2


def test_external_data_consolidation_keeps_existing_data_when_staged_blob_is_corrupt(builders, tmp_path, monkeypatch):
    prec = import_precision_options()
    pkg_dir = tmp_path / "pkg"
    _make_consolidation_fixture_package(pkg_dir)
    df_data_before = (pkg_dir / "dflash2.onnx.data").read_bytes()
    lmhead_before = (pkg_dir / "dflash2_lmhead.data").read_bytes()
    real_append = prec.append_file_range

    def corrupt_lmhead_copy(out_fd, src_path, off, length):
        if Path(src_path).name == "dflash2_lmhead.data":
            prec.write_all(out_fd, b"\xee" * length)
        else:
            real_append(out_fd, src_path, off, length)

    monkeypatch.setattr(prec, "append_file_range", corrupt_lmhead_copy)
    with pytest.raises(RuntimeError, match="does not match dflash2_lmhead.data"):
        prec.consolidate_package_external_data(pkg_dir, include_bank_metadata=False)

    assert (pkg_dir / "dflash2.onnx.data").read_bytes() == df_data_before
    assert (pkg_dir / "dflash2_lmhead.data").read_bytes() == lmhead_before
    assert _ext_locations(pkg_dir / "dflash2.onnx")["df2"]["location"] == "dflash2_lmhead.data"
    assert _ext_locations(pkg_dir / "embedding.onnx")["tied_df2"]["location"] == "dflash2_lmhead.data"
    assert "dflash2_lmhead.data" in (pkg_dir / "weights_pool.txt").read_text()
    assert list(pkg_dir.glob("*.tmp.*")) == []


def test_ple_only_relayout_restores_shards_and_table_after_failed_replacement(tmp_path, monkeypatch):
    prec = import_precision_options()
    pkg_dir = tmp_path / "pkg"
    _make_consolidation_fixture_package(pkg_dir)
    # The new single-file layout will overwrite a shard that the old table already references.
    shard = pkg_dir / "ple_int8.data"
    (pkg_dir / "ple" / "ple_int8_00.data").replace(shard)
    table = pkg_dir / "ple_table.txt"
    table.write_text(table.read_text().replace("ple/ple_int8_00.data", shard.name))
    before = snapshot(pkg_dir)
    old_shard_size = shard.stat().st_size
    real_replace = prec.os.replace

    def fail_table_install(path, target):
        if Path(target) == table and Path(path).parent.name != ".originals":
            assert shard.stat().st_size > old_shard_size
            raise OSError("injected PLE table replacement failure")
        return real_replace(path, target)

    monkeypatch.setattr(prec.os, "replace", fail_table_install)
    options = dict(
        external_data_layout="separate", consolidate_data_files=False, ple_num_files=1, include_bank_metadata=False
    )
    with pytest.raises(OSError, match="injected PLE table replacement failure"):
        prec.apply_external_data_layout(pkg_dir, **options)
    assert snapshot(pkg_dir) == before
    monkeypatch.undo()
    assert prec.apply_external_data_layout(pkg_dir, **options)["consolidated"]
    assert shard.stat().st_size > old_shard_size
    assert not list(pkg_dir.glob("ple/*.data"))


@pytest.mark.parametrize("failure", [None, "reload", "replace"])
def test_consolidation_visits_recursive_tensors_and_is_transactional(builders, tmp_path, monkeypatch, failure):
    po = import_precision_options()
    pkg_dir = tmp_path / "recursive"
    pkg_dir.mkdir()
    raw = bytes(range(16)) + np.array([0], dtype=np.int64).tobytes() + b"function"
    (pkg_dir / "shared.data").write_bytes(raw)

    def tensor(name, offset, length, dtype=TensorProto.UINT8):
        return builders.pkg.make_ext_init(
            name, "shared.data", offset, length, dtype, [1 if dtype == TensorProto.INT64 else length]
        )

    branch = helper.make_graph([], "branch", [], [], initializer=[tensor("nested", 8, 4)])
    sparse = helper.make_sparse_tensor(tensor("sparse", 12, 4), tensor("indices", 16, 8, TensorProto.INT64), [4])
    graph = helper.make_graph(
        [
            helper.make_node("Constant", [], ["constant"], value=tensor("attribute", 4, 4)),
            helper.make_node("If", ["condition"], [], then_branch=branch, else_branch=copy.deepcopy(branch)),
        ],
        "recursive",
        [],
        [],
        initializer=[tensor("top", 0, 4)],
        sparse_initializer=[sparse],
    )
    model = helper.make_model(graph)
    model.functions.append(
        helper.make_function(
            "test",
            "F",
            [],
            ["out"],
            [helper.make_node("Constant", [], ["out"], value=tensor("function", 24, 8))],
            [helper.make_opsetid("", 17)],
        )
    )
    onnx.save(model, str(pkg_dir / "model.onnx"))
    before = snapshot(pkg_dir)
    if failure == "reload":
        real_load = po.onnx.load

        def fail_reload(path, *args, **kwargs):
            loaded = real_load(path, *args, **kwargs)
            if ".consolidate." in str(path) and any(
                e.key == "location" and e.value == "model.onnx.data"
                for t in po.iter_model_tensors(loaded)
                for e in t.external_data
            ):
                raise RuntimeError("injected reload failure")
            return loaded

        monkeypatch.setattr(po.onnx, "load", fail_reload)
    elif failure == "replace":
        real_replace = Path.replace

        def fail_replace(path, target):
            if ".consolidate." in path.parent.name and path.name == "model.onnx" and Path(target).parent == pkg_dir:
                raise RuntimeError("injected replace failure")
            return real_replace(path, target)

        monkeypatch.setattr(Path, "replace", fail_replace)
    if failure:
        with pytest.raises(RuntimeError, match=f"injected {failure} failure"):
            po.consolidate_package_external_data(pkg_dir)
        assert snapshot(pkg_dir) == before
    else:
        po.consolidate_package_external_data(pkg_dir)
        assert not (pkg_dir / "shared.data").exists()
        loaded = onnx.load(str(pkg_dir / "model.onnx"), load_external_data=False)
        expected = {
            "top": raw[:4],
            "attribute": raw[4:8],
            "nested": raw[8:12],
            "sparse": raw[12:16],
            "indices": raw[16:24],
            "function": raw[24:],
        }
        for t in po.iter_model_tensors(loaded):
            assert {e.key: e.value for e in t.external_data}["location"] == "model.onnx.data"
            onnx.external_data_helper.load_external_data_for_tensor(t, str(pkg_dir))
            assert t.raw_data == expected[t.name]
    assert not list(tmp_path.glob(".*.consolidate.*"))


def test_clean_export_migrates_inherited_drafter_data_without_rewriting_attention(builders, tmp_path):
    base, _pool = make_synthetic_rc5_base_package(tmp_path)
    data = b"private drafter weights"
    (base / "model.onnx.data").write_bytes(data)
    inherited = builders.pkg.make_ext_init("draft", "model.onnx.data", 0, len(data), TensorProto.UINT8, [len(data)])
    onnx.save(
        helper.make_model(helper.make_graph([], "draft", [], [], initializer=[inherited])), str(base / "dflash2.onnx")
    )
    cfg_path = base / "genai_config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["model"]["dflash2"] = {"filename": "dflash2.onnx"}
    cfg_path.write_text(json.dumps(cfg))
    before = snapshot(base)
    out = tmp_path / "clean"
    builders.pkg.export_clean_package(base, out, copy=True)
    assert snapshot(base) == before
    assert _ext_locations(out / "dflash2.onnx")["draft"]["location"] == "dflash2.onnx.data"
    isolated = tmp_path / "draft_only"
    isolated.mkdir()
    for name in ("dflash2.onnx", "dflash2.onnx.data"):
        shutil.copy2(out / name, isolated / name)
    loaded = onnx.load(str(isolated / "dflash2.onnx"), load_external_data=True)
    assert loaded.graph.initializer[0].raw_data == data


@pytest.mark.parametrize("requested_count", [1, 2])
def test_ple_only_relayout_does_not_stage_unrelated_weights(tmp_path, monkeypatch, requested_count):
    prec = import_precision_options()
    (tmp_path / "model.onnx.data").write_bytes(b"unrelated weights")
    (tmp_path / "ple_int8.data").write_bytes(b"abcdefgh")
    (tmp_path / "ple_table.txt").write_text(
        "head_dim 4\nshard ple_int8.data 0 1\nshard ple_int8.data 4 1\n", encoding="utf-8"
    )
    copied = []
    copy2 = prec.shutil.copy2

    def deny_hardlink(*_):
        raise OSError("hard links unavailable")

    def copy_and_record(src, dst):
        copied.append(src.name)
        return copy2(src, dst)

    monkeypatch.setattr(prec.os, "link", deny_hardlink)
    monkeypatch.setattr(prec.shutil, "copy2", copy_and_record)
    info = prec.relayout_ple_data_files(tmp_path, requested_count, shard_align=4)
    assert (tmp_path / "model.onnx.data").read_bytes() == b"unrelated weights"
    if requested_count == 1:
        assert not info["consolidated"]
        assert copied == []
    else:
        assert set(copied) == {"ple_table.txt", "ple_int8.data"}
        assert [(tmp_path / name).read_bytes() for name in info["ple_files"]] == [b"abcd", b"efgh"]
        assert not (tmp_path / "ple_int8.data").exists()


@pytest.mark.parametrize("explicit_files", [None, 2, 3])
def test_ple_num_files_survives_fresh_build_and_clean_export(builders, tmp_path, explicit_files):
    pkg = builders.pkg
    prec = import_precision_options()
    base_pkg, pool_dir = make_synthetic_rc5_base_package(tmp_path / "src_base", num_layers=4, num_experts=8)
    ple_rows = [bytes([r + 1]) * 128 for r in range(4)]
    gap = b"\x00" * (65536 - 128)
    (base_pkg / "ple" / "ple_int8_00.data").write_bytes(ple_rows[0] + gap + ple_rows[1])
    (base_pkg / "ple" / "ple_int8_01.data").write_bytes(ple_rows[2] + gap + ple_rows[3])
    (base_pkg / "ple_table.txt").write_text(
        "qwen4_ple_table 1\nhead_dim 128\n"
        "shard ple/ple_int8_00.data 0 1\nshard ple/ple_int8_00.data 65536 1\n"
        "shard ple/ple_int8_01.data 0 1\nshard ple/ple_int8_01.data 65536 1\n",
        encoding="utf-8",
    )
    base_cfg = json.loads((base_pkg / "genai_config.json").read_text(encoding="utf-8"))
    base_cfg["model"]["qwen4_graph"]["ple_table"] = "ple_table.txt"
    (base_pkg / "genai_config.json").write_text(json.dumps(base_cfg, indent=2) + "\n", encoding="utf-8")

    ple_args = [] if explicit_files is None else ["--ple-num-files", str(explicit_files)]
    expected_count = 1 if explicit_files is None else explicit_files

    def assert_ple_layout(pkg_dir: Path) -> None:
        shards = [ln.split() for ln in (pkg_dir / "ple_table.txt").read_text().splitlines() if ln.startswith("shard ")]
        files = sorted({s[1] for s in shards})
        if expected_count == 1:
            assert files == ["ple_int8.data"]
        else:
            assert files == [f"ple/ple_int8_{i:02d}.data" for i in range(expected_count)]
        for (_tag, rel, off, _rows), expected in zip(shards, ple_rows, strict=True):
            assert int(off) % prec.PLE_SSD_ALIGN == 0
            assert (pkg_dir / rel).read_bytes()[int(off) : int(off) + 128] == expected

    fresh = tmp_path / "fresh"
    build_args = ["--base-pkg", str(base_pkg), "--pool-dir", str(pool_dir), "--qmoe-xyz", "1,1,2", "--kl-mode", "dp23"]
    assert pkg.main([*build_args, "--out", str(fresh), *ple_args]) == 0
    assert_ple_layout(fresh)

    exported = tmp_path / "exported"
    assert pkg.main(["--clean-from", str(fresh), "--out", str(exported), *ple_args]) == 0
    assert_ple_layout(exported)
    assert_ple_layout(fresh)


def test_clean_package_and_clean_from_strip_optional_files_and_preserve_runtime_profiles(builders, tmp_path):
    pkg = builders.pkg
    base_pkg, pool_dir = make_synthetic_rc5_base_package(tmp_path / "src_base", num_layers=4, num_experts=8)
    # Seed optional clutter in base_pkg: .tsv, .tsv.lock, bank_metadata.json, generation_config.json, provider/*
    (base_pkg / "model.onnx.matmulnbits_fpa_intb.tsv").write_text("# cache\n", encoding="utf-8")
    (base_pkg / "model.onnx.matmulnbits_fpa_intb.tsv.lock").write_bytes(b"")
    (base_pkg / "dflash2.onnx.matmulnbits_fpa_intb.tsv").write_text("# cache\n", encoding="utf-8")
    (base_pkg / "dflash2.onnx.matmulnbits_fpa_intb.tsv.lock").write_bytes(b"")
    assert (base_pkg / "bank_metadata.json").is_file()
    (base_pkg / "generation_config.json").write_text('{"do_sample": true}\n', encoding="utf-8")
    (base_pkg / "tokenizer.json").write_text('{"version": "1.0"}\n', encoding="utf-8")
    (base_pkg / "tokenizer_config.json").write_text('{"tokenizer_class": "Qwen2Tokenizer"}\n', encoding="utf-8")
    (base_pkg / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    (base_pkg / "ple_table.txt").write_text("qwen4_ple_table 1\nshard ple/ple_int8_00.data 0 1\n", encoding="utf-8")
    shutil.copy2(base_pkg / "model.onnx", base_pkg / "dflash2.onnx")
    base_cfg = json.loads((base_pkg / "genai_config.json").read_text(encoding="utf-8"))
    base_cfg["model"]["qwen4_graph"]["ple_table"] = "ple_table.txt"
    base_cfg["model"]["qwen4_graph"]["plane_library"] = "provider/libqwen4_plane.so"
    base_cfg["model"]["dflash2"] = {
        "filename": "dflash2.onnx",
        "session_options": {"ep.cuda.gemm_tactic_cache_to_model": "1"},
    }
    (base_pkg / "genai_config.json").write_text(json.dumps(base_cfg, indent=2) + "\n", encoding="utf-8")

    # 1. --clean-package rejects --provider-lib / --ort-lib-dir / --plane-lib
    for bad_opt in ("--provider-lib", "--ort-lib-dir", "--plane-lib"):
        with pytest.raises(SystemExit):
            pkg.main(
                [
                    "--base-pkg",
                    str(base_pkg),
                    "--pool-dir",
                    str(pool_dir),
                    "--out",
                    str(tmp_path / "x"),
                    "--clean-package",
                    bad_opt,
                    str(tmp_path),
                ]
            )

    # 2. Build directly with --clean-package
    clean_built = tmp_path / "clean_built"
    assert (
        pkg.main(
            [
                "--base-pkg",
                str(base_pkg),
                "--pool-dir",
                str(pool_dir),
                "--out",
                str(clean_built),
                "--qmoe-xyz",
                "1,1,2",
                "--kl-mode",
                "dp23",
                "--clean-package",
            ]
        )
        == 0
    )
    for forbidden in (
        "provider",
        "bank_metadata.json",
        "qmoe_bank_metadata.json",
        "package_manifest.json",
        "generation_config.json",
        "model.onnx.matmulnbits_fpa_intb.tsv",
        "dflash2.onnx.matmulnbits_fpa_intb.tsv",
    ):
        assert not (clean_built / forbidden).exists()
    assert list(clean_built.rglob("*.tsv")) == []
    assert list(clean_built.rglob("*.lock")) == []
    cfg_built = json.loads((clean_built / "genai_config.json").read_text(encoding="utf-8"))
    assert cfg_built["model"]["qwen4_graph"]["plane_library"] == ""
    assert cfg_built["model"]["decoder"]["session_options"]["ep.cuda.gemm_tactic_cache_to_model"] == "0"
    assert cfg_built["model"]["dflash2"]["session_options"]["ep.cuda.gemm_tactic_cache_to_model"] == "0"
    assert cfg_built["runtime_profiles"]
    assert runtime_profiles_problem(cfg_built["runtime_profiles"]) is None
    assert not any("32k" in p["id"] or "128k" in p["id"] for p in cfg_built["runtime_profiles"])

    # 3. Build a dirty dual-ONNX package (with stale runtime_profiles + clutter) and export via --clean-from
    dirty_pkg = tmp_path / "dirty_dual_pkg"
    assert (
        pkg.main(
            [
                "--base-pkg",
                str(base_pkg),
                "--pool-dir",
                str(pool_dir),
                "--out",
                str(dirty_pkg),
                "--qmoe-xyz",
                "1,1,2",
                "--kl-mode",
                "dp23",
            ]
        )
        == 0
    )
    shutil.copy2(dirty_pkg / "model.onnx", dirty_pkg / "model_int8kv.onnx")
    (dirty_pkg / "model_int8kv.onnx.matmulnbits_fpa_intb.tsv").write_text("# cache\n", encoding="utf-8")
    (dirty_pkg / "model.onnx.matmulnbits_fpa_intb.tsv.lock").write_bytes(b"")
    dirty_cfg = json.loads((dirty_pkg / "genai_config.json").read_text(encoding="utf-8"))
    dirty_cfg["model"]["decoder"]["num_attention_heads"] = 32
    dirty_cfg["model"]["decoder"]["session_options"]["ep.cuda.gated_delta_net_bf16_precision"] = "fp32"
    dirty_cfg["runtime_profiles"] = [
        {
            "id": "stale-b8",
            "eligibility": {"minimum_total_device_memory_bytes": 1, "maximum_total_device_memory_bytes": 2},
            "overlay": {},
        }
    ]
    (dirty_pkg / "genai_config.json").write_text(json.dumps(dirty_cfg, indent=2) + "\n", encoding="utf-8")

    # Reject in-place overlap (--clean-from X --out X)
    with pytest.raises(SystemExit):
        pkg.main(["--clean-from", str(dirty_pkg), "--out", str(dirty_pkg)])

    exported_clean = tmp_path / "exported_clean"
    assert pkg.main(["--clean-from", str(dirty_pkg), "--out", str(exported_clean)]) == 0
    for forbidden in (
        "provider",
        "bank_metadata.json",
        "qmoe_bank_metadata.json",
        "package_manifest.json",
        "generation_config.json",
    ):
        assert not (exported_clean / forbidden).exists()
    assert list(exported_clean.rglob("*.tsv")) == []
    assert list(exported_clean.rglob("*.lock")) == []
    for required in (
        "genai_config.json",
        "model.onnx",
        "model_int8kv.onnx",
        "expert-profile.bin",
        "weights_pool.txt",
        "ple_table.txt",
        "ple/ple_int8_00.data",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
    ):
        assert (exported_clean / required).is_file()

    exp_cfg = json.loads((exported_clean / "genai_config.json").read_text(encoding="utf-8"))
    assert exp_cfg["model"]["decoder"]["num_attention_heads"] == 32
    assert exp_cfg["model"]["decoder"]["filename"] == "model.onnx"
    assert exp_cfg["model"]["decoder"]["session_options"]["ep.cuda.gated_delta_net_bf16_precision"] == "fp32"
    assert exp_cfg["model"]["decoder"]["session_options"]["ep.cuda.gemm_tactic_cache_to_model"] == "0"
    assert exp_cfg["model"]["qwen4_graph"]["plane_library"] == ""
    assert exp_cfg["runtime_profiles"]
    assert runtime_profiles_problem(exp_cfg["runtime_profiles"]) is None
    assert not any("32k" in p["id"] or "128k" in p["id"] for p in exp_cfg["runtime_profiles"])
    assert len(pkg.default_runtime_profiles("model.onnx", x_int4=2, y_int3=14, z_int2=32, clean_package=True)) == 14
    for prof in exp_cfg["runtime_profiles"]:
        if prof["id"] == "stale-b8":
            assert prof == dirty_cfg["runtime_profiles"][0]
            continue
        dec_ov = prof["overlay"]["model"]["decoder"]
        if prof["id"].startswith("consumer-gpu-"):
            assert dec_ov["filename"] == "model_int8kv.onnx"
            assert dec_ov["session_options"]["session.moe.offload.popularity_file"] == "expert-profile.bin"
        else:
            assert "filename" not in dec_ov

    # 4. Verify native_yarn_parameters bit-exactness, rc8_* presets, and coexisting model.onnx + model_1m.onnx
    rope = builders.rope
    for factor in (1.0, 2.0, 4.0):
        ycfg = rope.RopeConfig(rope_type="yarn", factor=factor)
        inv, mag = rope.native_yarn_parameters(ycfg)
        freqs = 10000000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64)
        ramp = ((torch.arange(32, dtype=torch.float32) - 14) / (22 - 14)).clamp(0, 1)
        expected_inv = (1.0 / (factor * freqs)) * ramp + (1.0 / freqs) * (1 - ramp)
        torch.testing.assert_close(inv, expected_inv, rtol=0, atol=0)
        assert mag == (1.0 if factor == 1.0 else (0.1 * np.log(factor) + 1.0))

    spec_rc8 = pkg.resolve_preset_spec("rc8_2b375")
    assert spec_rc8["pkg_name"] == "qwen_flash_next_rc8_2b375_fp32"
    assert spec_rc8["clean_package"] is True
    assert spec_rc8["emit_1m_yarn_variant"] is True
    assert spec_rc8["consolidate_data_files"] is True

    po = import_precision_options()
    coexist_pkg = tmp_path / "coexist_pkg"
    shutil.copytree(exported_clean, coexist_pkg)
    # Add a synthetic external rotary cache to model.onnx in a separate file so consolidation merges both 256K and YaRN slices
    (coexist_pkg / "rotary_syn.data").write_bytes(b"\x00" * 4096)
    m_co = onnx.load(str(coexist_pkg / "model.onnx"), load_external_data=False)
    m_co.graph.initializer.append(po.make_ext_init("model.rotary_emb.cos_cache", "rotary_syn.data", 0, 256, 1, [2, 32]))
    m_co.graph.node.append(helper.make_node("Identity", ["model.rotary_emb.cos_cache"], ["rot_out"]))
    # The package-only fixture's prefix-commit node has placeholder operands; source construction requires valid inputs.
    defined = {v.name for v in m_co.graph.input} | {t.name for t in m_co.graph.initializer}
    defined.update(output for node in m_co.graph.node for output in node.output)
    for name in sorted({name for node in m_co.graph.node for name in node.input if name and name not in defined}):
        m_co.graph.input.append(helper.make_tensor_value_info(name, TensorProto.INT64, [1]))
    po.save_model_replacing(m_co, coexist_pkg / "model.onnx")
    (coexist_pkg / "weights_pool.txt").write_text(
        "qwen4_weights_pool 1\n"
        "pool 0 1 0 256 2 2 32 rotary_syn.data\n"
        "pool 1 2 0 128 2 4 32 rotary_syn.data\n"
        "session target model.rotary_emb.cos_cache 0\n"
        "session target lm_head.weight_t.qweight 1\n"
        "session dflash2 lm_head.weight_t.qweight 1\n",
        encoding="utf-8",
    )
    (coexist_pkg / "position_tables.data").write_bytes(b"\x00" * 64)
    emitted_name = po.emit_coexisting_1m_yarn_variant(
        coexist_pkg,
        context_length=4096,
    )
    assert emitted_name == "model_4k.onnx"
    assert (coexist_pkg / "model.onnx").is_file()
    assert (coexist_pkg / "model_4k.onnx").is_file()
    po.consolidate_package_external_data(coexist_pkg, "model.onnx.data", include_bank_metadata=False)
    pkg.finalize_clean_package_dir(coexist_pkg)
    assert not (coexist_pkg / "yarn_1m_rope.data").exists()
    assert not (coexist_pkg / "position_tables.data").exists()
    pool_after = (coexist_pkg / "weights_pool.txt").read_text(encoding="utf-8").splitlines()
    assert not any("rotary_emb" in ln or "indexer_cos_cache" in ln for ln in pool_after)
    assert "session target lm_head.weight_t.qweight 0" in pool_after
    assert "session dflash2 lm_head.weight_t.qweight 0" in pool_after

    # Also verify --clean-from preserves model_1m.onnx when present in source package
    shutil.copy2(coexist_pkg / "model_4k.onnx", dirty_pkg / "model_1m.onnx")
    shutil.copy2(coexist_pkg / "model.onnx.data", dirty_pkg / "model.onnx.data")
    exported_coexist = tmp_path / "exported_coexist"
    assert pkg.main(["--clean-from", str(dirty_pkg), "--out", str(exported_coexist)]) == 0
    assert (exported_coexist / "model.onnx").is_file()
    assert (exported_coexist / "model_1m.onnx").is_file()


def test_clean_from_inventories_nested_graph_assets_and_rejects_absolute_names(builders, tmp_path):
    pkg = builders.pkg
    po = import_precision_options()
    base_pkg, pool_dir = make_synthetic_rc5_base_package(tmp_path / "src_base", num_layers=4, num_experts=8)
    src = tmp_path / "src_pkg"
    assert (
        pkg.main(
            [
                "--base-pkg",
                str(base_pkg),
                "--pool-dir",
                str(pool_dir),
                "--out",
                str(src),
                "--qmoe-xyz",
                "1,1,2",
                "--kl-mode",
                "dp23",
            ]
        )
        == 0
    )

    def ext_tensor(name: str, location: str, values: np.ndarray) -> TensorProto:
        return po.make_ext_init(name, location, 0, values.nbytes, TensorProto.FLOAT, list(values.shape))

    # A fold head graph in a subfolder with its 64k tier companion: an initializer and a Constant attribute tensor
    # (nested) whose external data sit next to the graph, not at the package root.
    (src / "heads").mkdir()
    head_w = np.arange(4, dtype=np.float32)
    head_c = np.full(2, 7.0, dtype=np.float32)
    (src / "heads" / "head.data").write_bytes(head_w.tobytes())
    (src / "heads" / "const.data").write_bytes(head_c.tobytes())
    for head_name in ("mtp_r2.onnx", "mtp_r2_64k.onnx"):
        const = helper.make_node("Constant", [], ["c"], value=ext_tensor("c_value", "const.data", head_c))
        add = helper.make_node("Add", ["w", "w"], ["y"])
        graph = helper.make_graph(
            [const, add],
            "head",
            [],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [4])],
            initializer=[ext_tensor("w", "head.data", head_w)],
        )
        onnx.save(helper.make_model(graph), str(src / "heads" / head_name))
    # A separate prefill graph whose only external tensor is the initializer of an If branch (a subgraph).
    (src / "prefill").mkdir()
    dense_v = np.ones(3, dtype=np.float32)
    (src / "prefill" / "dense.data").write_bytes(dense_v.tobytes())
    branch = helper.make_graph(
        [helper.make_node("Identity", ["bv"], ["out"])],
        "branch",
        [],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [3])],
        initializer=[ext_tensor("bv", "dense.data", dense_v)],
    )
    if_node = helper.make_node("If", ["cond"], ["z"], then_branch=branch, else_branch=branch)
    dense_graph = helper.make_graph(
        [if_node],
        "dense",
        [helper.make_tensor_value_info("cond", TensorProto.BOOL, [])],
        [helper.make_tensor_value_info("z", TensorProto.FLOAT, [3])],
    )
    onnx.save(helper.make_model(dense_graph), str(src / "prefill" / "dense.onnx"))
    (src / "qsa_consts.bin").write_bytes(b"\x00" * 16)
    (src / "qsa_consts.txt").write_text(
        "qwen4_qsa_consts 1\nfile qsa_consts.bin\nepsilon 1e-6\nwidth 4\n", encoding="utf-8"
    )
    cfg = json.loads((src / "genai_config.json").read_text(encoding="utf-8"))
    custom_graph = helper.make_graph(
        [helper.make_node("Add", ["w", "w"], ["y"])],
        "custom",
        [],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [4])],
        initializer=[ext_tensor("w", "head.data", head_w)],
    )
    onnx.save(
        helper.make_model(custom_graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10),
        str(src / "heads" / "custom.onnx"),
    )
    custom_profile = {
        "id": "my-custom-profile",
        "eligibility": {"minimum_total_device_memory_bytes": 3, "maximum_total_device_memory_bytes": 3},
        "overlay": {"model": {"decoder": {"filename": "heads/custom.onnx"}}},
    }
    cfg["runtime_profiles"].append(custom_profile)
    qwen = cfg["model"]["qwen4_graph"]
    qwen.setdefault("fold", {}).setdefault("head_r2", {})["filename"] = "heads/mtp_r2.onnx"
    qwen.setdefault("prefill", {}).setdefault("dense", {})["filename"] = "prefill/dense.onnx"
    qwen["prefill"]["constants"] = "qsa_consts.txt"
    (src / "genai_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    def snapshot(root: Path) -> dict[str, str]:
        return {
            p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*"))
            if p.is_file()
        }

    before = snapshot(src)
    out = tmp_path / "clean"
    # --copy gives the cleaned package its own files (ONNX refuses to read hard-linked external data), which also lets the
    # cleanup trim the copied model.onnx.data: every graph must still reload afterwards.
    assert pkg.main(["--clean-from", str(src), "--out", str(out), "--copy"]) == 0
    assert snapshot(src) == before
    for rel in (
        "heads/mtp_r2.onnx",
        "heads/mtp_r2_64k.onnx",
        "heads/head.data",
        "heads/const.data",
        "heads/custom.onnx",
        "prefill/dense.onnx",
        "prefill/dense.data",
        "qsa_consts.txt",
        "qsa_consts.bin",
    ):
        assert (out / rel).is_file(), rel
    # Reloading the cleaned package reads every external tensor, the nested ones included.
    for graph_path in sorted(out.rglob("*.onnx")):
        onnx.load(str(graph_path), load_external_data=True)
    reloaded_head = onnx.load(str(out / "heads" / "mtp_r2.onnx"))
    np.testing.assert_array_equal(numpy_helper.to_array(reloaded_head.graph.initializer[0]), head_w)
    np.testing.assert_array_equal(numpy_helper.to_array(reloaded_head.graph.node[0].attribute[0].t), head_c)
    reloaded_dense = onnx.load(str(out / "prefill" / "dense.onnx"))
    np.testing.assert_array_equal(
        numpy_helper.to_array(reloaded_dense.graph.node[0].attribute[0].g.initializer[0]), dense_v
    )
    ort = pytest.importorskip("onnxruntime")
    cleaned_cfg = json.loads((out / "genai_config.json").read_text(encoding="utf-8"))
    selected = next(p for p in cleaned_cfg["runtime_profiles"] if p["id"] == "my-custom-profile")
    assert selected == custom_profile
    selected_graph = out / selected["overlay"]["model"]["decoder"]["filename"]
    session = ort.InferenceSession(str(selected_graph), providers=["CPUExecutionProvider"])
    np.testing.assert_array_equal(session.run(None, {})[0], 2 * head_w)

    # A pool entry naming a source file by its absolute path resolves inside the source package, but joined to the output
    # root it would name the source file itself: refused before anything is created, and the source stays intact.
    pool_path = src / "weights_pool.txt"
    pool_path.write_text(
        pool_path.read_text(encoding="utf-8") + f"pool 99 1 0 4 2 4 1 {(src / 'qsa_consts.bin').resolve()}\n",
        encoding="utf-8",
    )
    before = snapshot(src)
    out_abs = tmp_path / "clean_abs"
    with pytest.raises(ValueError, match="package-relative"):
        pkg.export_clean_package(src, out_abs)
    assert not out_abs.exists()
    assert snapshot(src) == before
    # So is an external tensor location that leaves the graph's folder.
    pool_lines = pool_path.read_text(encoding="utf-8").splitlines(keepends=True)
    pool_path.write_text("".join(pool_lines[:-1]), encoding="utf-8")
    escaped = onnx.load(str(src / "heads" / "mtp_r2.onnx"), load_external_data=False)
    escaped.graph.initializer[0].CopyFrom(ext_tensor("w", "../qsa_consts.bin", head_w))
    onnx.save(escaped, str(src / "heads" / "mtp_r2.onnx"))
    before = snapshot(src)
    with pytest.raises(ValueError, match="package-relative"):
        pkg.export_clean_package(src, out_abs)
    assert not out_abs.exists()
    assert snapshot(src) == before


@pytest.mark.parametrize("table_dtype", [TensorProto.BFLOAT16, TensorProto.FLOAT])
def test_extend_dflash2_rope_tables_keeps_the_drafter_theta_dims_and_dtype(
    builders, tmp_path, monkeypatch, table_dtype
):
    po = import_precision_options()
    rope = builders.rope
    theta, rows, width, new_rows = 1000000.0, 40, 48, 96
    pkg_dir = tmp_path / "pkg"
    pkg_dir.mkdir()

    def table_bytes(table: torch.Tensor) -> bytes:
        if table_dtype == TensorProto.BFLOAT16:
            return table.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()
        return table.to(torch.float32).numpy().tobytes()

    cos, sin = rope.dflash_rope(np.arange(rows, dtype=np.float64), head_dim=2 * width, theta=theta)
    other = b"\x05" * 64
    data = bytearray(other)
    inits = [po.make_ext_init("dflash2.other", "dflash2.onnx.data", 0, len(other), TensorProto.UINT8, [64])]
    for name, table in (("dflash2.cos_cache", cos), ("dflash2.sin_cache", sin)):
        raw = table_bytes(table)
        inits.append(po.make_ext_init(name, "dflash2.onnx.data", len(data), len(raw), table_dtype, [rows, width]))
        data += raw
    (pkg_dir / "dflash2.onnx.data").write_bytes(bytes(data))
    graph = helper.make_graph([], "dflash2", [], [], initializer=inits)
    onnx.save(helper.make_model(graph), str(pkg_dir / "dflash2.onnx"))
    original = {name: (pkg_dir / name).read_bytes() for name in ("dflash2.onnx", "dflash2.onnx.data")}

    # The DFlash2 default theta would rewrite the existing rows of a drafter exported with another theta: refused, and
    # the package is left untouched.
    with pytest.raises(ValueError, match="existing 40 rows"):
        po.extend_dflash2_rope_tables(pkg_dir, new_rows)
    assert {name: (pkg_dir / name).read_bytes() for name in original} == original

    # The theta recorded in bank_metadata.json extends the tables with the drafter's own frequencies, width and dtype.
    (pkg_dir / "bank_metadata.json").write_text(
        json.dumps({"dflash_arch": {"rope_theta": theta}, "position_config": {"draft_rows": rows}}), encoding="utf-8"
    )
    if table_dtype == TensorProto.BFLOAT16:
        before = snapshot(pkg_dir)
        expected = [t.raw_data for t in onnx.load(str(pkg_dir / "dflash2.onnx")).graph.initializer]

        def fail_graph_save(*_):
            raise OSError("injected drafter graph save failure")

        with monkeypatch.context() as patch:
            patch.setattr(po, "save_model_replacing", fail_graph_save)
            with pytest.raises(OSError, match="injected drafter graph save failure"):
                po.extend_dflash2_rope_tables(pkg_dir, new_rows)
        assert snapshot(pkg_dir) == before
        assert [t.raw_data for t in onnx.load(str(pkg_dir / "dflash2.onnx")).graph.initializer] == expected
    assert po.extend_dflash2_rope_tables(pkg_dir, new_rows) is True
    model = onnx.load(str(pkg_dir / "dflash2.onnx"), load_external_data=False)
    by_name = {t.name: t for t in model.graph.initializer}
    full_cos, full_sin = rope.dflash_rope(np.arange(new_rows, dtype=np.float64), head_dim=2 * width, theta=theta)
    new_data = (pkg_dir / "dflash2.onnx.data").read_bytes()
    for name, full, old in (("dflash2.cos_cache", full_cos, cos), ("dflash2.sin_cache", full_sin, sin)):
        t = by_name[name]
        assert list(t.dims) == [new_rows, width]
        assert t.data_type == table_dtype
        ext = {e.key: e.value for e in t.external_data}
        got = new_data[int(ext["offset"]) : int(ext["offset"]) + int(ext["length"])]
        assert got == table_bytes(full)
        assert got[: len(table_bytes(old))] == table_bytes(old)
    other_ext = {e.key: e.value for e in by_name["dflash2.other"].external_data}
    assert new_data[int(other_ext["offset"]) : int(other_ext["offset"]) + int(other_ext["length"])] == other
    metadata = json.loads((pkg_dir / "bank_metadata.json").read_text(encoding="utf-8"))
    assert metadata["position_config"]["draft_rows"] == new_rows
    for name in rope.DRAFT_NAMES:
        loc = metadata["tensor_locations"][name]
        assert loc["dims"] == [new_rows, width]
        assert loc["offset"] == int({e.key: e.value for e in by_name[name].external_data}["offset"])

    # Already long enough: nothing to do.
    assert po.extend_dflash2_rope_tables(pkg_dir, new_rows) is False


def test_yarn_variant_loads_and_reads_last_rotary_row_in_ort(builders, tmp_path):
    ort = pytest.importorskip("onnxruntime")
    po = import_precision_options()
    root = tmp_path / "variant"
    root.mkdir()
    rows = 32
    cos, _ = builders.rope.target_rope(torch.arange(rows, dtype=torch.float32), builders.rope.DEFAULT_ROPE)
    raw = cos.to(torch.float32).numpy().tobytes()
    (root / "rotary.data").write_bytes(raw)
    graph = helper.make_graph(
        [helper.make_node("Gather", ["model.rotary_emb.cos_cache", "position"], ["rotary"], axis=0)],
        "target",
        [helper.make_tensor_value_info("position", TensorProto.INT64, [])],
        [helper.make_tensor_value_info("rotary", TensorProto.FLOAT, [32])],
        initializer=[
            po.make_ext_init("model.rotary_emb.cos_cache", "rotary.data", 0, len(raw), TensorProto.FLOAT, [rows, 32])
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    graph_inputs = [
        ("past_position_ids", TensorProto.INT64, [1, rows]),
        ("past_key_values.0.key", TensorProto.FLOAT16, [1, 2, rows, 4]),
        ("past_key_values.0.index_key", TensorProto.FLOAT16, [1, rows // 4 + 1, 8]),
    ]
    for name, dtype, shape in graph_inputs:
        model.graph.input.append(helper.make_tensor_value_info(name, dtype, shape))
    model.graph.initializer.append(
        numpy_helper.from_array(np.array([rows], dtype=np.int32), name="contrib_const_dsa_total_seq")
    )
    model.graph.node.append(helper.make_node("Identity", ["contrib_const_dsa_total_seq"], ["capacity"]))
    model.graph.output.append(helper.make_tensor_value_info("capacity", TensorProto.INT32, [1]))
    onnx.save(model, str(root / "model.onnx"))
    (root / "yarn_1m_rope.data").write_bytes(b"owned by an earlier component")
    companion = root / "model_4k.onnx.data"
    companion.write_bytes(b"owned by another component")
    variant = po.emit_coexisting_1m_yarn_variant(root, context_length=4096)
    cap = builders.rope.ContextCapacity(4096, "unified")
    expected, _ = builders.rope.target_rope(
        torch.tensor([cap.positional_rows - 1], dtype=torch.float32),
        builders.rope.RopeConfig(rope_type="yarn", factor=4.0),
        require_hf_reference=False,
    )
    session = ort.InferenceSession(str(root / variant), providers=["CPUExecutionProvider"])
    result, capacity = session.run(
        None,
        {
            "position": np.array(cap.positional_rows - 1, dtype=np.int64),
            "past_position_ids": np.zeros((1, 1), dtype=np.int64),
            "past_key_values.0.key": np.zeros((1, 2, 1, 4), dtype=np.float16),
            "past_key_values.0.index_key": np.zeros((1, 1, 8), dtype=np.float16),
        },
    )
    np.testing.assert_array_equal(result, expected.numpy()[0])
    assert capacity.tolist() == [cap.kv_capacity]
    assert onnx.load(str(root / "model.onnx"), load_external_data=False) == model
    assert (root / "rotary.data").read_bytes() == raw
    assert (root / "yarn_1m_rope.data").read_bytes() == b"owned by an earlier component"
    assert companion.read_bytes() == b"owned by another component"
    exported = onnx.load(str(root / variant), load_external_data=False)
    by_name = {v.name: v for v in exported.graph.input}
    assert by_name["past_position_ids"].type.tensor_type.shape.dim[1].dim_param == "kv_capacity"
    assert by_name["past_key_values.0.key"].type.tensor_type.shape.dim[2].dim_param == "kv_capacity"
    assert by_name["past_key_values.0.index_key"].type.tensor_type.shape.dim[1].dim_param == "state_capacity"
    # Check custom-op construction separately; the CPU session above does not claim to execute this CUDA kernel.
    model.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    model.graph.node.append(
        helper.make_node(
            "PackedSparseAttentionIndexer",
            ["position"],
            ["indexer"],
            domain="com.microsoft",
            state_capacity=9,
        )
    )
    model.graph.output.append(helper.make_tensor_value_info("indexer", TensorProto.INT64, []))
    onnx.save(model, str(root / "model.onnx"))
    po.emit_coexisting_1m_yarn_variant(root, context_length=4096)
    constructed = onnx.load(str(root / variant), load_external_data=False)
    indexer = next(n for n in constructed.graph.node if n.op_type == "PackedSparseAttentionIndexer")
    assert (
        helper.get_attribute_value(next(a for a in indexer.attribute if a.name == "state_capacity"))
        == cap.state_capacity
    )
    assert (root / "yarn_1m_rope.data").read_bytes() == b"owned by an earlier component"
    assert companion.read_bytes() == b"owned by another component"


def test_extended_drafter_position_banks_pass_reuse_validation(builders, tmp_path, monkeypatch):
    gb, rope = builders.gb, builders.rope
    po = import_precision_options()
    root = tmp_path / "banks"
    root.mkdir()
    locations = {}
    theta, old_rows, new_rows = 1000000.0, 40, 96
    gb.build_reused_position_tables(root, locations, rope.DEFAULT_ROPE, old_rows, old_rows, theta)
    shutil.copy2(root / "position_tables.data", root / "dflash2.onnx.data")
    for name in rope.DRAFT_NAMES:
        locations[name]["location"] = "dflash2.onnx.data"
    for filename, names in (("model.onnx", rope.TARGET_NAMES), ("dflash2.onnx", rope.DRAFT_NAMES)):
        inits = [
            po.make_ext_init(name, loc["location"], loc["offset"], loc["length"], loc["dtype"], loc["dims"])
            for name in names
            for loc in [locations[name]]
        ]
        onnx.save(helper.make_model(helper.make_graph([], filename, [], [], initializer=inits)), str(root / filename))
    positions = rope.position_config(rope.DEFAULT_ROPE, old_rows, old_rows, None, theta)
    gb.save_bank_metadata_to_dir(root, locations, {}, positions)
    # Without hard links, only the drafter graph, its data and the metadata are copied into the stage; the target
    # tables stay read-only in the package and keep their recorded locations.
    copied = []
    real_copy2 = shutil.copy2

    def no_link(*_):
        raise OSError("hard links unavailable")

    def record_copy(src, dst, *args, **kwargs):
        copied.append(Path(src).name)
        return real_copy2(src, dst, *args, **kwargs)

    monkeypatch.setattr(po.os, "link", no_link)
    monkeypatch.setattr(po.shutil, "copy2", record_copy)
    target_before = {name: (root / name).read_bytes() for name in ("model.onnx", "position_tables.data")}
    assert po.extend_dflash2_rope_tables(root, new_rows)
    assert sorted(copied) == ["bank_metadata.json", "dflash2.onnx", "dflash2.onnx.data"]
    assert {name: (root / name).read_bytes() for name in target_before} == target_before
    recovered, _ = gb.load_bank_metadata_from_dir(root)
    for name in rope.TARGET_NAMES:
        assert recovered[name] == locations[name]
    validated = rope.validate_reused_positions(root, recovered)
    assert validated["draft_rows"] == new_rows
    assert validated["target_rows"] == old_rows


@pytest.mark.parametrize("popularity_filename", [None, "popularity/custom.bin"])
def test_qwen4_profiles_and_clean_export_keep_architecture_and_optional_popularity(
    builders, tmp_path, popularity_filename
):
    gb, pkg = builders.gb, builders.pkg
    hf_dir, df_dir = write_qwen4_checkpoint_configs(tmp_path)
    arch, df_arch = gb.TargetArchSpec.from_hf_dir(hf_dir, df_dir), gb.DFlashArchSpec.from_hf_dir(df_dir)
    cfg = pkg.default_base_genai_config(arch, df_arch)
    for clean in (False, True):
        pkg.configure_rc5_genai_config(
            cfg, has_int3_layers=False, x_int4=40, arch=arch, dflash_arch=df_arch, clean_package=clean
        )
        for profile in cfg["runtime_profiles"]:
            db = profile["overlay"]["engine"]["dynamic_batching"]
            if "256k" in profile["id"]:
                b = db["max_batch_size"]
                reserved = pkg.compute_dflash2_reserved_blocks(arch, df_arch, max_batch=b)
                assert (db["num_blocks"] - reserved) // b * 256 == 262144

    # The test package carries recorded Qwen4 geometry but tiny synthetic weights; it exercises export, not inference.
    base, pool = make_synthetic_rc5_base_package(tmp_path / "base", num_layers=4, num_experts=8)
    source = tmp_path / "source"
    assert (
        pkg.main(
            [
                "--base-pkg",
                str(base),
                "--pool-dir",
                str(pool),
                "--out",
                str(source),
                "--qmoe-xyz",
                "4,0,0",
                "--kl-mode",
                "dp23",
            ]
        )
        == 0
    )
    cfg = json.loads((source / "genai_config.json").read_text(encoding="utf-8"))
    qwen4_cfg = pkg.default_base_genai_config(arch, df_arch)
    for section in ("decoder", "dflash2"):
        cfg["model"].setdefault(section, {}).update(qwen4_cfg["model"][section])
    expected = pkg.default_runtime_profiles(
        x_int4=4,
        num_experts=arch.num_experts,
        hidden_size=arch.hidden_size,
        inter_size=arch.moe_intermediate_size,
        reserved_blocks=pkg.compute_dflash2_reserved_blocks(arch, df_arch),
        reserved_blocks_by_batch={
            b: pkg.compute_dflash2_reserved_blocks(arch, df_arch, max_batch=b) for b in (1, 2, 4, 8)
        },
        popularity_file=popularity_filename,
    )
    cfg["runtime_profiles"] = expected
    onnx.save(helper.make_model(helper.make_graph([], "draft", [], [])), str(source / "dflash2.onnx"))
    if popularity_filename:
        (source / popularity_filename).parent.mkdir()
        shutil.copy2(source / "expert-profile.bin", source / popularity_filename)
        cfg["model"]["decoder"]["session_options"]["session.moe.offload.popularity_file"] = popularity_filename
    (source / "genai_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    gb.save_bank_metadata_to_dir(source, {}, {}, target_arch=arch, dflash_arch=df_arch)
    (source / "expert-profile.bin").unlink()
    output = tmp_path / "clean"
    pkg.export_clean_package(source, output, copy=True)
    clean_cfg = json.loads((output / "genai_config.json").read_text(encoding="utf-8"))
    decoder = clean_cfg["model"]["decoder"]
    assert (decoder["num_hidden_layers"], decoder["hidden_size"], decoder["num_attention_heads"]) == (40, 2048, 16)
    for key in ("num_hidden_layers", "num_key_value_heads", "head_size", "block_size", "sliding_window"):
        assert clean_cfg["model"]["dflash2"][key] == qwen4_cfg["model"]["dflash2"][key]
    if popularity_filename:
        assert (output / popularity_filename).is_file()
        assert all(
            p["overlay"]["model"]["decoder"]["session_options"]["session.moe.offload.popularity_file"]
            == popularity_filename
            for p in clean_cfg["runtime_profiles"]
            if p["overlay"]["model"]["decoder"]["session_options"].get("session.moe.offload.mode") == "required"
        )
    else:
        assert "popularity_file" not in json.dumps(clean_cfg)
    for profile in clean_cfg["runtime_profiles"]:
        db = profile["overlay"]["engine"]["dynamic_batching"]
        if "256k" in profile["id"]:
            b = db["max_batch_size"]
            assert db["num_blocks"] == 1024 * b + pkg.compute_dflash2_reserved_blocks(arch, df_arch, max_batch=b)

    po = import_precision_options()
    po.apply_precision_config_to_package(source, po.PrecisionConfig(consolidate_data_files=True))
    precision_cfg = json.loads((source / "genai_config.json").read_text(encoding="utf-8"))
    assert precision_cfg["runtime_profiles"] == expected


def _qwen4_tap_fixture(gb):
    arch = gb.TargetArchSpec(
        num_hidden_layers=40,
        hidden_size=2048,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        linear_num_value_heads=32,
        num_experts=256,
        num_experts_per_tok=8,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        dflash_tap_layers=(19, 23, 27, 31, 35),
    )
    causal_df = gb.DFlashArchSpec(
        num_hidden_layers=5,
        hidden_size=2048,
        intermediate_size=6144,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=128,
        is_causal=True,
        rope_theta=10000000.0,
        target_layer_ids=(19, 23, 27, 31, 35),
    )
    # The target graph always stores the sparse-attention K/V cache as INT8, and the embedded calibration covers only
    # Qwen3.8, so the fixture supplies deterministic per-channel scales for every full-attention layer.
    kv_scales = {
        f"node_GuardedDSA_{idx}_{kind}_scale": np.full((arch.qsa_kv_dim,), 0.5, dtype=np.float32)
        for idx in range(4, 4 + len(arch.full_attention_layers))
        for kind in ("k", "v")
    }
    return arch, causal_df, kv_scales


def test_causal_dflash2_aux_taps_the_next_layer_premix(builders):
    gb = builders.gb
    arch, causal_df, kv_scales = _qwen4_tap_fixture(gb)

    def hc_post_mix(proto, layer):
        name = f"model/layers.{layer}/attn_hyper_connection/HcPostBlock/BranchwiseRMSNorm/HyperConnectionLowRankMix"
        return next(n for n in proto.graph.node if n.name == name)

    def consumers(proto, tensor):
        return [n for n in proto.graph.node if tensor in n.input]

    causal = gb.build_target_model_proto({}, {}, kv_scales=kv_scales, arch=arch, dflash_arch=causal_df)
    concat = next(n for n in causal.graph.node if n.name == "dflash_aux/Concat")
    assert list(concat.output) == ["aux_hidden_states"]
    assert len(concat.input) == len(arch.dflash_tap_layers)
    for tap, lid in zip(concat.input, arch.dflash_tap_layers, strict=True):
        mix = hc_post_mix(causal, lid + 1)
        # The causal drafter reads the branch-reduced pre-mix that feeds layer lid + 1 (hidden_size wide), not the
        # hyper-connection streams of layer lid that the non-causal ReduceMean path averages.
        assert tap == mix.output[0]
        assert tap.startswith(f"v_model.layers.{lid + 1}.attn_hyper_connection.HyperConnectionPreMix_")
        assert tap != mix.output[2]
        assert any(n is not concat for n in consumers(causal, tap)), f"tap {tap} must also feed layer {lid + 1}"
    assert not any(n.name.startswith("dflash_aux/layer_") for n in causal.graph.node)
    out_shapes = {
        o.name: [d.dim_param or d.dim_value for d in o.type.tensor_type.shape.dim] for o in causal.graph.output
    }
    assert out_shapes["aux_hidden_states"] == ["batch", "sequence_length", causal_df.aux_hidden_size]

    noncausal = gb.build_target_model_proto({}, {}, kv_scales=kv_scales, arch=arch, dflash_arch=None)
    concat = next(n for n in noncausal.graph.node if n.name == "dflash_aux/Concat")
    assert list(concat.input) == [f"dflash_aux_layer_{lid}_mean" for lid in arch.dflash_tap_layers]
    for lid in arch.dflash_tap_layers:
        reshape = next(n for n in noncausal.graph.node if n.name == f"dflash_aux/layer_{lid}/Reshape")
        reduce = next(n for n in noncausal.graph.node if n.name == f"dflash_aux/layer_{lid}/ReduceMean")
        assert reshape.input[0] == hc_post_mix(noncausal, lid + 1).output[2]
        assert list(reduce.input) == [reshape.output[0], "dflash_aux_reduce_axis"]
        assert list(reduce.output) == [f"dflash_aux_layer_{lid}_mean"]


def test_a_tree_target_is_the_chain_target_with_the_tree_contract(builders, monkeypatch, tmp_path):
    """Exporting for trees and migrating an exported chain target give the same graph."""
    monkeypatch.syspath_prepend(str(REPO_ROOT / "tools" / "python" / "qwen4_ubtree"))
    make_tree_target = importlib.import_module("make_tree_target")
    monkeypatch.delitem(sys.modules, "make_tree_target")
    gb = builders.gb
    arch, causal_df, kv_scales = _qwen4_tap_fixture(gb)

    def export(name, **tree):
        model = gb.build_target_model_proto({}, {}, kv_scales=kv_scales, arch=arch, dflash_arch=causal_df, **tree)
        for value in [*model.graph.input, *model.graph.output]:
            if value.name.endswith(".index_buffer"):  # as an fp32 precision profile stores it
                value.type.tensor_type.elem_type = TensorProto.FLOAT
        onnx.save(model, tmp_path / name)
        return model

    export("chain.onnx")
    exported = export("tree.onnx", tree_verify=True, verify_rows=6)
    migrated = ir.load(tmp_path / "chain.onnx")
    make_tree_target.migrate(migrated, tree_budget=5)
    migrated = ir.to_proto(migrated)

    def constants(model):
        return {
            tensor.name: numpy_helper.to_array(tensor).tolist()
            for tensor in model.graph.initializer
            if tensor.data_type == TensorProto.INT64 and tensor.name != "tree.position_ids_flat_shape"
        }

    def nodes(model):
        flatten = next(node for node in model.graph.node if node.name == "tree/FlattenPositionIds")
        shape = next(t for t in model.graph.initializer if t.name == flatten.input[1])
        assert numpy_helper.to_array(shape).tolist() == [-1]
        flatten.input[1] = "shape"
        return {
            node.name: (
                node.op_type,
                list(node.input),
                list(node.output),
                {a.name: helper.get_attribute_value(a) for a in node.attribute},
            )
            for node in model.graph.node
        }

    def values(infos):
        return {
            v.name: (v.type.tensor_type.elem_type, [d.dim_param or d.dim_value for d in v.type.tensor_type.shape.dim])
            for v in infos
        }

    assert constants(exported) == constants(migrated)  # with the rows of the LM head
    assert nodes(exported) == nodes(migrated)
    assert values(exported.graph.input) == values(migrated.graph.input)
    assert values(exported.graph.output) == values(migrated.graph.output)


def test_a_tree_package_takes_no_target_with_other_rotary_tables(builders, tmp_path, capsys):
    hf_dir, df_dir = write_qwen4_checkpoint_configs(tmp_path)
    args = ["--hf-dir", str(hf_dir), "--dflash-dir", str(df_dir), "--out", str(tmp_path / "out")]
    args += ["--tree-budget", "7", "--precision-profile", "fp32_int8kv_v2"]
    with pytest.raises(SystemExit):
        builders.pkg.main([*args, "--emit-1m-yarn-variant"])
    assert "model_1m.onnx rotates with YaRN tables of its own" in capsys.readouterr().err


def test_a_ubtree_drafter_is_exported_with_its_depth_scales_and_int4_head(builders, tmp_path, monkeypatch):
    gb = builders.gb
    _, df_dir = write_qwen4_checkpoint_configs(tmp_path)
    arch = gb.DFlashArchSpec.from_hf_dir(df_dir)

    class FakeCheckpoint:
        def __init__(self, *_):
            pass

        def read_tensor(self, name):
            if name.endswith(".base_kernel"):
                return torch.zeros(2, 2, arch.num_conv_groups, arch.conv_group_size)
            return torch.zeros(2, 2)

    def fake_quant(weight, **_):
        return torch.zeros(1, dtype=torch.uint8), torch.zeros(1, dtype=torch.bfloat16)

    monkeypatch.setattr(gb, "CheckpointTensorLoader", FakeCheckpoint)
    embed = {"location": "model.onnx.data", "offset": 0, "length": 2, "dtype": TensorProto.BFLOAT16, "dims": [1]}
    # A target whose LM head is not INT8 has only the embedding to share.
    shared = {"model.embed_tokens.weight": embed, "model.embed_tokens.weight.row_scales": embed}
    head = {
        gb.INT4_LM_HEAD[0]: (b"quantized head", TensorProto.UINT8, [14]),
        gb.INT4_LM_HEAD[1]: (b"head", TensorProto.BFLOAT16, [2]),
    }
    alpha, lam = (np.arange(arch.num_draft_tokens, dtype=np.float32) + start for start in (1, 100))
    options = {"filename": "ubtree.onnx", "int4_lm_head": head, "selector_depth_scales": (alpha, lam)}
    gb.build_dflash2_from_hf(df_dir, tmp_path, shared, fake_quant, max_position=16, dflash_arch=arch, **options)

    model = onnx.load(tmp_path / "ubtree.onnx", load_external_data=False)
    nodes = {node.name: node for node in model.graph.node}
    inits = {tensor.name: tensor for tensor in model.graph.initializer}
    lm_head = nodes["/lm_head/MatMul"]
    assert tuple(lm_head.input[1:]) == gb.INT4_LM_HEAD
    assert next(a.i for a in lm_head.attribute if a.name == "bits") == 4
    assert not any(name.startswith("lm_head.") for name in inits)
    external = {entry.key: entry.value for entry in inits[gb.INT4_LM_HEAD[0]].external_data}
    assert external["location"] == "ubtree.onnx.data"
    offset = int(external["offset"])
    assert (tmp_path / "ubtree.onnx.data").read_bytes()[offset : offset + 14] == b"quantized head"
    # draft_scores = lambda_d * pair + alpha_d * unary
    producers = {node.output[0]: node for node in model.graph.node}
    pair, unary = (producers[name] for name in nodes["/dflash2/selector/scores"].input)
    assert pair.input[0] == "/dflash2/selector/pair_cast/output_0"
    assert unary.input[0] == "/dflash2/selector/unary4/output_0"
    np.testing.assert_array_equal(numpy_helper.to_array(inits[pair.input[1]]).ravel(), lam)
    np.testing.assert_array_equal(numpy_helper.to_array(inits[unary.input[1]]).ravel(), alpha)


def test_causal_dflash2_rejects_final_layer_tap_instead_of_changing_every_tap(builders):
    gb = builders.gb
    arch, causal_df, kv_scales = _qwen4_tap_fixture(gb)
    taps = (19, 23, 27, 31, 39)
    arch = dataclasses.replace(arch, dflash_tap_layers=taps)
    causal_df = dataclasses.replace(causal_df, target_layer_ids=taps)
    with pytest.raises(ValueError, match=r"Causal DFlash2.*final layer"):
        gb.build_target_model_proto({}, {}, kv_scales=kv_scales, arch=arch, dflash_arch=causal_df)


def test_qwen4_graph_profile_overlay_accepts_legacy_alias_and_migrates_clean_config(builders):
    import builder_config

    base_cfg = {"model": {"type": "qwen4_graph"}}

    # Legacy qwen38_graph runtime profile overlay remains accepted; configuring both aliases together is rejected.
    legacy_profiles = [
        {
            "id": "legacy-32gb",
            "eligibility": {"minimum_total_device_memory_bytes": 30000000000},
            "overlay": {
                "model": {
                    "qwen38_graph": {"prefill": {"chunk": 4096, "max_chunk": 4096}},
                },
            },
        }
    ]
    builder_config.validate_runtime_profiles(legacy_profiles, {"model": {"type": "qwen38_flash_graph"}})

    conflicting_profiles = [
        {
            "id": "both-aliases",
            "eligibility": {"minimum_total_device_memory_bytes": 30000000000},
            "overlay": {
                "model": {
                    "qwen4_graph": {"prefill": {"max_chunk": 4096}},
                    "qwen38_graph": {"prefill": {"max_chunk": 4096}},
                },
            },
        }
    ]
    with pytest.raises(ValueError, match="both qwen4_graph and qwen38_graph"):
        builder_config.validate_runtime_profiles(conflicting_profiles, base_cfg)

    # apply_clean_package_config migrates legacy qwen38_flash_graph / qwen38_graph keys to qwen4_graph.
    legacy_pkg_cfg = {
        "model": {
            "type": "qwen38_flash_graph",
            "qwen38_graph": {"plane_library": "provider/libqwen38_plane.so"},
            "decoder": {"session_options": {}},
        }
    }
    builders.pkg.apply_clean_package_config(legacy_pkg_cfg)
    assert legacy_pkg_cfg["model"]["type"] == "qwen4_graph"
    assert "qwen38_graph" not in legacy_pkg_cfg["model"]
    assert legacy_pkg_cfg["model"]["qwen4_graph"]["plane_library"] == ""


def test_load_runtime_profiles_from_json_and_qwen4_35b_defaults(builders, tmp_path):
    """JSON runtime_profiles loader accepts genai_config.json objects or arrays, and Qwen4-35B-A3B defaults pass validation."""
    import build_package_gguf as gguf

    pkg = builders.pkg

    # 1. Bundled Qwen4-35B-A3B JSON profiles are valid and mutually non-overlapping.
    default_json = pkg.DEFAULT_QWEN4_35B_RUNTIME_PROFILES_JSON
    assert default_json.is_file()
    qwen4_profiles = pkg.load_runtime_profiles_from_json(default_json)
    assert runtime_profiles_problem(qwen4_profiles) is None
    by_id = {p["id"]: p for p in qwen4_profiles}
    assert len(qwen4_profiles) == 6
    assert all("is_integrated" not in p["eligibility"] for p in qwen4_profiles)
    assert by_id["consumer-gpu-12gb"]["eligibility"]["maximum_total_device_memory_bytes"] == 19_999_999_999
    assert by_id["consumer-gpu-24gb"]["eligibility"]["minimum_total_device_memory_bytes"] == 20_000_000_000
    assert by_id["consumer-gpu-24gb"]["eligibility"]["maximum_total_device_memory_bytes"] == 30_000_000_000
    opts24 = by_id["consumer-gpu-24gb"]["overlay"]["model"]["decoder"]["session_options"]
    assert opts24["ep.cuda.dsa_kv_hot_cache_tokens"] == "16448"
    assert opts24["ep.cuda.dsa_kv_stream_layers"] == "10"
    assert opts24["ep.cuda.qwen4_suffix_lookup"] == "1"
    assert by_id["consumer-gpu-24gb"]["overlay"]["engine"]["dynamic_batching"]["num_blocks"] == 1028
    assert by_id["consumer-gpu-48gb"]["eligibility"]["maximum_total_device_memory_bytes"] == 64_000_000_000
    assert by_id["consumer-gpu-48gb"]["overlay"]["engine"]["dynamic_batching"]["max_batch_size"] == 4
    assert by_id["consumer-gpu-48gb"]["overlay"]["engine"]["dynamic_batching"]["num_blocks"] == 4106
    assert by_id["consumer-gpu-64gb"]["eligibility"]["minimum_total_device_memory_bytes"] == 64_000_000_001
    assert by_id["consumer-gpu-64gb"]["overlay"]["model"]["decoder"]["filename"] == "model_int8kv.onnx"
    assert by_id["consumer-gpu-64gb"]["overlay"]["engine"]["dynamic_batching"]["max_batch_size"] == 8
    assert by_id["consumer-gpu-64gb"]["overlay"]["engine"]["dynamic_batching"]["num_blocks"] == 8209

    # 2. Loader supports both genai_config.json wrapper dict and bare JSON list, and rejects invalid inputs.
    wrapped_path = tmp_path / "genai_config_example.json"
    wrapped_path.write_text(json.dumps({"model": {"type": "qwen4_graph"}, "runtime_profiles": qwen4_profiles}))
    list_path = tmp_path / "profiles_list.json"
    list_path.write_text(json.dumps(qwen4_profiles))
    assert pkg.load_runtime_profiles_from_json(wrapped_path) == qwen4_profiles
    assert pkg.load_runtime_profiles_from_json(list_path) == qwen4_profiles

    bad_missing = tmp_path / "missing_key.json"
    bad_missing.write_text(json.dumps({"model": {}}))
    with pytest.raises(ValueError, match="runtime_profiles"):
        pkg.load_runtime_profiles_from_json(bad_missing)

    bad_dup = tmp_path / "dup.json"
    bad_dup.write_text(json.dumps([qwen4_profiles[0], qwen4_profiles[0]]))
    with pytest.raises(ValueError, match="Duplicate"):
        pkg.load_runtime_profiles_from_json(bad_dup)

    # 3. configure_rc5_genai_config and configure_gguf_genai_config honor explicit runtime_profiles without regenerating.
    custom = [
        {
            "id": "custom-spark-4x256k",
            "eligibility": {
                "minimum_total_device_memory_bytes": 48_000_000_001,
                "is_integrated": True,
            },
            "overlay": {
                "engine": {
                    "dynamic_batching": {
                        "num_blocks": 4112,
                        "max_batch_size": 4,
                        "max_scheduled_tokens": 8192,
                    }
                }
            },
        }
    ]
    cfg = pkg.default_base_genai_config()
    pkg.configure_rc5_genai_config(cfg, has_int3_layers=False, runtime_profiles=custom)
    assert cfg["runtime_profiles"] == custom

    gcfg = pkg.default_base_genai_config()
    gguf.configure_gguf_genai_config(gcfg, total_weight_bytes=30_000_000_000, runtime_profiles=custom)
    assert gcfg["runtime_profiles"] == custom

    # 4. Qwen4-35B-A3B arch defaults to the bundled JSON profiles instead of 80B auto-generated profiles.
    qwen4_arch = builders.gb.TargetArchSpec(
        vocab_size=248320,
        hidden_size=2048,
        num_hidden_layers=40,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        hc_count=4,
        hc_lowrank=256,
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_num_value_heads=32,
        linear_value_head_dim=128,
        num_experts=256,
        num_experts_per_tok=8,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        ple_layer_id=1,
        ple_embed_dim=2048,
        ple_n_heads=16,
        ple_head_dim=128,
        ple_heads_per_ngram=8,
        dflash_tap_layers=(20, 24, 28, 32, 36),
        eos_token_id=248044,
    )
    cfg_35b = pkg.default_base_genai_config(arch=qwen4_arch)
    pkg.configure_rc5_genai_config(cfg_35b, has_int3_layers=False, arch=qwen4_arch)
    assert [p["id"] for p in cfg_35b["runtime_profiles"]] == [p["id"] for p in qwen4_profiles]

    # 5. CLI parsers accept --runtime-profiles.
    parsed_rc5 = pkg.build_parser().parse_args(["--runtime-profiles", str(wrapped_path)])
    assert parsed_rc5.runtime_profiles == wrapped_path
    parsed_gguf = gguf.build_arg_parser().parse_args(["--runtime-profiles", str(list_path)])
    assert parsed_gguf.runtime_profiles == list_path


@pytest.mark.parametrize("with_int8_variant", [False, True])
@pytest.mark.parametrize("legacy_profiles", [False, True])
def test_bundled_profiles_reference_emitted_graphs_fresh_precision_and_clean(
    builders, tmp_path, with_int8_variant, legacy_profiles
):
    pkg = builders.pkg
    po = import_precision_options()
    base, pool = make_synthetic_rc5_base_package(tmp_path)
    out = tmp_path / "fresh"
    assert (
        pkg.main(
            [
                "--base-pkg",
                str(base),
                "--pool-dir",
                str(pool),
                "--out",
                str(out),
                "--qmoe-xyz",
                "4,0,0",
                "--runtime-profiles",
                str(pkg.DEFAULT_QWEN4_35B_RUNTIME_PROFILES_JSON),
            ]
        )
        == 0
    )

    def profile_graphs(directory):
        cfg = json.loads((directory / "genai_config.json").read_text())
        return {p["overlay"]["model"]["decoder"]["filename"] for p in cfg["runtime_profiles"]}

    assert profile_graphs(out) == {"model.onnx"}
    model = onnx.load(str(out / "model.onnx"), load_external_data=False)
    model.graph.initializer.append(
        numpy_helper.from_array(np.ones((8, 32), dtype=np.float32), "model.rotary_emb.cos_cache")
    )
    onnx.save(model, str(out / "model.onnx"))
    if with_int8_variant:
        shutil.copy2(out / "model.onnx", out / "model_int8kv.onnx")
    cfg = json.loads((out / "genai_config.json").read_text())
    cfg["model"]["decoder"].update(num_hidden_layers=40, hidden_size=2048)
    cfg["runtime_profiles"] = pkg.load_runtime_profiles_from_json(pkg.DEFAULT_QWEN4_35B_RUNTIME_PROFILES_JSON)
    (out / "genai_config.json").write_text(json.dumps(cfg))
    po.apply_precision_config_to_package(out, po.PrecisionConfig(kv_cache_dtype="bf16"))
    expected = {"model_int8kv.onnx"} if with_int8_variant else {"model.onnx"}
    assert profile_graphs(out) == expected
    cfg_path = out / "genai_config.json"
    cfg = json.loads(cfg_path.read_text())
    bundled_ids = [profile["id"] for profile in cfg["runtime_profiles"]]
    legacy_id = "consumer-gpu-70gb"
    if legacy_profiles:
        # Older bundled profiles had a 70 GB tier and no 24 GB tier. A stale shared ID must not override its new graph.
        cfg["runtime_profiles"] = [p for p in cfg["runtime_profiles"] if p["id"] != "consumer-gpu-24gb"]
        for profile in cfg["runtime_profiles"]:
            if profile["id"] == "consumer-gpu-64gb":
                profile["id"] = legacy_id
                profile["eligibility"]["minimum_total_device_memory_bytes"] = 70_000_000_001
            elif profile["id"] == "consumer-gpu-48gb":
                profile["eligibility"]["maximum_total_device_memory_bytes"] = 70_000_000_000
            elif profile["id"] == "consumer-gpu-12gb":
                profile["eligibility"]["maximum_total_device_memory_bytes"] = 30_000_000_000
                profile["overlay"]["model"]["decoder"]["filename"] = "stale_model.onnx"
        assert runtime_profiles_problem(cfg["runtime_profiles"]) is None
    if not with_int8_variant:
        decoder = out / "decoder"
        decoder.mkdir()
        (out / "model.onnx").replace(decoder / "model.onnx")
        model = onnx.load(str(decoder / "model.onnx"), load_external_data=False)
        for location in po.model_external_data_files(model, "model.onnx"):
            shutil.copy2(out / location, decoder / location)
        cfg["model"]["decoder"]["filename"] = "decoder/model.onnx"
        expected = {"decoder/model.onnx"}
    cfg_path.write_text(json.dumps(cfg))
    clean = tmp_path / "clean"
    pkg.export_clean_package(out, clean, copy=True)
    assert profile_graphs(clean) == expected
    assert all((clean / name).is_file() for name in profile_graphs(clean))
    clean_profiles = json.loads((clean / "genai_config.json").read_text())["runtime_profiles"]
    assert [p["id"] for p in clean_profiles] == bundled_ids
    assert runtime_profiles_problem(clean_profiles) is None


def test_bank_metadata_records_nested_graph_data_relative_to_the_package(builders, tmp_path):
    gb = builders.gb
    pkg_dir = tmp_path / "pkg"
    (pkg_dir / "decoder").mkdir(parents=True)
    (pkg_dir / "genai_config.json").write_text(json.dumps({"model": {"decoder": {"filename": "decoder/model.onnx"}}}))

    def save_decoder(location):
        weight = TensorProto()
        weight.name, weight.data_type = "model.layers.0.weight", TensorProto.FLOAT
        weight.dims.extend([2])
        weight.data_location = TensorProto.EXTERNAL
        for key, value in (("location", location), ("offset", "0"), ("length", "8")):
            entry = weight.external_data.add()
            entry.key, entry.value = key, value
        graph = helper.make_graph([], "g", [], [], initializer=[weight])
        onnx.save(helper.make_model(graph), str(pkg_dir / "decoder" / "model.onnx"))

    save_decoder("weights.data")
    locations, _ = gb._extract_bank_metadata_from_onnx(pkg_dir)
    assert locations["model.layers.0.weight"]["location"] == "decoder/weights.data"
    save_decoder("./sub/../weights.data")
    locations, _ = gb._extract_bank_metadata_from_onnx(pkg_dir)
    assert locations["model.layers.0.weight"]["location"] == "decoder/weights.data"
    # ONNX Runtime keeps external data inside the graph's folder, as does the clean-export inventory, so a location that
    # leaves it is rejected even when it stays inside the package.
    for escaping in ("../shared/weights.data", "../../outside.data"):
        save_decoder(escaping)
        with pytest.raises(ValueError, match="leaves the graph's folder"):
            gb._extract_bank_metadata_from_onnx(pkg_dir)
        with pytest.raises(ValueError, match="package-relative"):
            builders.pkg.model_external_data_files(
                onnx.load(str(pkg_dir / "decoder" / "model.onnx"), load_external_data=False), "decoder/model.onnx"
            )


def test_ple_relayout_without_a_root_decoder_stages_only_the_ple_files(builders, tmp_path, monkeypatch):
    po = import_precision_options()
    pkg_dir = tmp_path / "pkg"
    (pkg_dir / "decoder").mkdir(parents=True)
    (pkg_dir / "ple").mkdir()
    onnx.save(helper.make_model(helper.make_graph([], "g", [], [])), str(pkg_dir / "decoder" / "model.onnx"))
    (pkg_dir / "decoder" / "weights.data").write_bytes(b"\x01" * 4096)
    rows = [bytes([r + 1]) * 128 for r in range(4)]
    for index in range(2):
        (pkg_dir / "ple" / f"ple_int8_{index:02d}.data").write_bytes(b"".join(rows[2 * index : 2 * index + 2]))
    (pkg_dir / "ple_table.txt").write_text(
        "qwen4_ple_table 1\nhead_dim 128\n"
        + "".join(f"shard ple/ple_int8_{r // 2:02d}.data {(r % 2) * 128} 1\n" for r in range(4)),
        encoding="utf-8",
    )
    staged_paths = []
    staged_update = po._staged_package_update

    def record(pkg, paths=None):
        staged_paths.append(paths)
        return staged_update(pkg, paths)

    monkeypatch.setattr(po, "_staged_package_update", record)
    # The table already uses two files: nothing is staged.
    assert po.consolidate_package_external_data(pkg_dir, ple_num_files=2) == {"consolidated": False}
    assert staged_paths == []
    # A real relayout stages only the PLE table and its shards, never the decoder weights.
    assert po.consolidate_package_external_data(pkg_dir, ple_num_files=1)["consolidated"]
    assert len(staged_paths) == 1 and staged_paths[0] is not None
    assert all(path.as_posix() == "ple_table.txt" or "ple" in path.as_posix() for path in staged_paths[0])
    assert (pkg_dir / "decoder" / "weights.data").read_bytes() == b"\x01" * 4096
    shards = [ln.split() for ln in (pkg_dir / "ple_table.txt").read_text().splitlines() if ln.startswith("shard ")]
    for (_tag, rel, off, _rows), expected in zip(shards, rows, strict=True):
        assert (pkg_dir / rel).read_bytes()[int(off) : int(off) + 128] == expected


def test_clean_export_keeps_a_nested_decoder_beside_a_root_int8_variant_and_relays_ple(builders, tmp_path):
    pkg = builders.pkg
    po = import_precision_options()
    base, pool = make_synthetic_rc5_base_package(tmp_path / "base", num_layers=4, num_experts=8)
    rows = [bytes([r + 1]) * 128 for r in range(4)]
    (base / "ple" / "ple_int8_00.data").write_bytes(b"".join(rows))
    (base / "ple_table.txt").write_text(
        "qwen4_ple_table 1\nhead_dim 128\n" + "".join(f"shard ple/ple_int8_00.data {r * 128} 1\n" for r in range(4)),
        encoding="utf-8",
    )
    base_cfg = json.loads((base / "genai_config.json").read_text(encoding="utf-8"))
    base_cfg["model"]["qwen4_graph"]["ple_table"] = "ple_table.txt"
    (base / "genai_config.json").write_text(json.dumps(base_cfg), encoding="utf-8")
    src = tmp_path / "src"
    assert pkg.main(["--base-pkg", str(base), "--pool-dir", str(pool), "--out", str(src), "--qmoe-xyz", "4,0,0"]) == 0
    shutil.copy2(src / "model.onnx", src / "model_int8kv.onnx")
    decoder = src / "decoder"
    decoder.mkdir()
    (src / "model.onnx").replace(decoder / "model.onnx")
    model = onnx.load(str(decoder / "model.onnx"), load_external_data=False)
    for location in po.model_external_data_files(model, "model.onnx"):
        shutil.copy2(src / location, decoder / location)
    cfg = json.loads((src / "genai_config.json").read_text(encoding="utf-8"))
    cfg["model"]["decoder"]["filename"] = "decoder/model.onnx"
    cfg.pop("runtime_profiles", None)
    (src / "genai_config.json").write_text(json.dumps(cfg), encoding="utf-8")

    clean = tmp_path / "clean"
    pkg.export_clean_package(src, clean, copy=True, ple_num_files=2)
    clean_cfg = json.loads((clean / "genai_config.json").read_text(encoding="utf-8"))
    # Full-device profiles keep the configured nested decoder instead of a missing root `model.onnx`.
    assert clean_cfg["model"]["decoder"]["filename"] == "decoder/model.onnx"
    assert not (clean / "model.onnx").exists()
    # An explicit PLE layout is honored even though the package has no root target graph to merge.
    shards = [ln.split() for ln in (clean / "ple_table.txt").read_text().splitlines() if ln.startswith("shard ")]
    assert sorted({s[1] for s in shards}) == ["ple/ple_int8_00.data", "ple/ple_int8_01.data"]
    for (_tag, rel, off, _rows), expected in zip(shards, rows, strict=True):
        assert (clean / rel).read_bytes()[int(off) : int(off) + 128] == expected


def test_clean_export_does_not_restore_standard_tiers_it_omits(builders, tmp_path):
    pkg = builders.pkg
    base, pool = make_synthetic_rc5_base_package(tmp_path / "base", num_layers=4, num_experts=8)
    src = tmp_path / "src"
    assert pkg.main(["--base-pkg", str(base), "--pool-dir", str(pool), "--out", str(src), "--qmoe-xyz", "4,0,0"]) == 0
    cfg = json.loads((src / "genai_config.json").read_text(encoding="utf-8"))
    source_ids = {p["id"] for p in cfg["runtime_profiles"]}
    # A non-clean build has short-context tiers that a clean export intentionally does not generate.
    assert {"gpu-128k", "integrated-gpu-128k"} <= source_ids
    tiny = {"minimum_total_device_memory_bytes": 1, "maximum_total_device_memory_bytes": 2}
    cfg["runtime_profiles"].append({"id": "custom-tiny", "eligibility": dict(tiny), "overlay": {}})
    (src / "genai_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    result = pkg.export_clean_package(src, tmp_path / "clean", copy=True)
    clean_ids = {
        p["id"] for p in json.loads((tmp_path / "clean" / "genai_config.json").read_text())["runtime_profiles"]
    }
    assert not {"gpu-128k", "integrated-gpu-128k"} & clean_ids
    assert result["omitted_source_profiles"]["gpu-128k"] == []
    assert "custom-tiny" in clean_ids


def test_staged_update_refuses_paths_under_a_directory_symlink_leaving_the_package(builders, tmp_path):
    po = import_precision_options()
    pkg_dir, outside = tmp_path / "pkg", tmp_path / "outside"
    pkg_dir.mkdir()
    outside.mkdir()
    (outside / "shard.data").write_bytes(b"outside")
    try:
        (pkg_dir / "ple").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("creating directory symlinks needs a privilege on this host")
    with (
        pytest.raises(ValueError, match="resolves outside"),
        po._staged_package_update(pkg_dir, {Path("ple/shard.data")}) as stage,
    ):
        (stage / "ple" / "shard.data").unlink()
        (stage / "ple" / "shard.data").write_bytes(b"replaced")
    assert (outside / "shard.data").read_bytes() == b"outside"


def test_clean_export_reports_source_profiles_it_omits_for_overlapping_eligibility(builders, tmp_path, capsys):
    pkg = builders.pkg
    base, pool = make_synthetic_rc5_base_package(tmp_path / "base", num_layers=4, num_experts=8)
    src = tmp_path / "src"
    assert pkg.main(["--base-pkg", str(base), "--pool-dir", str(pool), "--out", str(src), "--qmoe-xyz", "4,0,0"]) == 0
    cfg = json.loads((src / "genai_config.json").read_text(encoding="utf-8"))
    cfg["runtime_profiles"] = [
        {"id": "custom-everywhere", "eligibility": {"minimum_total_device_memory_bytes": 1}, "overlay": {}},
        {
            "id": "custom-unified-only",
            "eligibility": {"is_integrated_device": True, "minimum_total_device_memory_bytes": 1},
            "overlay": {},
        },
    ]
    (src / "genai_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    capsys.readouterr()
    result = pkg.export_clean_package(src, tmp_path / "clean", copy=True)
    exported_ids = set(result["runtime_profiles"])
    assert "custom-everywhere" in result["omitted_source_profiles"]
    assert set(result["omitted_source_profiles"]["custom-everywhere"]) <= exported_ids
    assert result["omitted_source_profiles"]["custom-everywhere"]
    assert "Omitting source runtime profile 'custom-everywhere'" in capsys.readouterr().out


def test_fused_kernels_need_a_package_and_int4_its_checkpoint(builders, capsys):
    for args, message in (
        (["--out", "o", "--hf-dir", "h", "--fused-kernels"], "pass it with --clean-from"),
        (["--clean-from", "s", "--out", "o", "--int4-dense", "--hf-dir", "h"], "an addition to --fused-kernels"),
        (["--clean-from", "s", "--out", "o", "--fused-kernels", "--int4-dense"], "needs --hf-dir"),
        (
            ["--clean-from", "s", "--out", "o", "--fused-kernels", "--dense-calibration", "c"],
            "an addition to --int4-dense",
        ),
    ):
        with pytest.raises(SystemExit):
            builders.pkg.main(args)
        assert message in capsys.readouterr().err


def test_fused_kernels_export_keeps_the_source_settings_and_leaves_nothing_after_a_failure(
    builders, tmp_path, monkeypatch, capsys
):
    pkg = builders.pkg
    base, pool = make_synthetic_rc5_base_package(tmp_path / "base", num_layers=4, num_experts=8)
    src, out = tmp_path / "src", tmp_path / "fused"
    assert pkg.main(["--base-pkg", str(base), "--pool-dir", str(pool), "--out", str(src), "--qmoe-xyz", "4,0,0"]) == 0
    cfg = json.loads((src / "genai_config.json").read_text(encoding="utf-8"))
    cfg["engine"] = {"dynamic_batching": {"num_blocks": 1028, "max_batch_size": 1}}
    calls = []
    monkeypatch.setattr(pkg, "_checkpoint_quantizer", lambda hf_dir: f"quantizer of {hf_dir}")
    monkeypatch.setattr(
        pkg, "apply_fused_kernels", lambda *args: calls.append((args[2], args[4] and args[4].path)) or {"steps": 1}
    )
    args = ["--clean-from", str(src), "--out", str(out), "--fused-kernels", "--copy"]
    # The runtime rejects overlapping profiles, so the profile for one request is not added to one for every device.
    for minimum, profiles in ((1, ["custom"]), (1 << 30, ["custom", "gpu-single-request"])):
        eligibility = {"minimum_total_device_memory_bytes": minimum}
        cfg["runtime_profiles"] = [{"id": "custom", "eligibility": eligibility, "overlay": {}}]
        (src / "genai_config.json").write_text(json.dumps(cfg), encoding="utf-8")
        assert pkg.main(args) == 0
        exported = json.loads((out / "genai_config.json").read_text(encoding="utf-8"))
        assert exported["engine"] == cfg["engine"]
        assert [p["id"] for p in exported["runtime_profiles"]] == profiles
        assert ("Not adding runtime profile 'gpu-single-request'" in capsys.readouterr().out) == (minimum == 1)
    int4 = ["--clean-from", str(src), "--out", str(tmp_path / "int4"), "--fused-kernels", "--copy"]
    int4 += ["--int4-dense", "--hf-dir", str(tmp_path / "hf")]
    save_moments = sys.modules[pkg.InputMoments.__module__].save_moments
    statistics, inside = tmp_path / "statistics.npz", tmp_path / "int4" / "statistics.npz"
    save_moments(statistics, {}, {}, 0)
    assert pkg.main(int4) == 0
    assert pkg.main([*int4, "--dense-calibration", str(statistics)]) == 0
    quantizer = f"quantizer of {tmp_path / 'hf'}"
    assert calls == [(None, None), (None, None), (quantizer, None), (quantizer, statistics)]
    # Statistics in the directory that the export replaces, another file, or a file rejected during rewriting
    # (for example, a weight-digest mismatch in apply_fused_kernels) leave the existing output directory intact.
    save_moments(inside, {}, {}, 0)
    before = snapshot(tmp_path / "int4")
    for path, message in ((inside, "--dense-calibration"), (src / "genai_config.json", "not a statistics file")):
        with pytest.raises(SystemExit) as error:
            pkg.main([*int4, "--dense-calibration", str(path)])
        assert message in f"{error.value} {capsys.readouterr().err}"
        assert snapshot(tmp_path / "int4") == before

    def reject_moments(*args):
        args[4].matrix("lm_head.weight_t", np.zeros((4, 4), dtype=np.uint8), np.zeros((4, 2), dtype=np.uint16))

    with monkeypatch.context() as mp:
        mp.setattr(pkg, "apply_fused_kernels", reject_moments)
        with pytest.raises(SystemExit) as error:
            pkg.main([*int4, "--dense-calibration", str(statistics)])
    assert "no statistics for these contents of lm_head.weight_t" in f"{error.value} {capsys.readouterr().err}"
    assert snapshot(tmp_path / "int4") == before

    # A drafter for another target is found before the previous package goes; its replacement comes before the fused kernels.
    order, options = [], ["--dflash-dir", str(tmp_path / "drafter")]
    with monkeypatch.context() as mp:
        mp.setattr(pkg, "check_drafter", lambda drafter, package: order.append(("check", drafter.name, package)))
        mp.setattr(
            pkg,
            "replace_drafter",
            lambda *args: order.append(("replace", args[0], args[1].parent, args[3].name)),
        )
        mp.setattr(pkg, "apply_fused_kernels", lambda *args: order.append("fuse") or {"steps": 1})
        assert pkg.main([*args, *options]) == 0
    assert order == [("check", "drafter", src), ("replace", src, out.parent, "drafter"), "fuse"]

    def misfit(drafter, package):
        raise ValueError("feature_tap_mode")

    with monkeypatch.context() as mp:
        mp.setattr(pkg, "check_drafter", misfit)
        before = snapshot(out)
        with pytest.raises(SystemExit):
            pkg.main([*args, *options])
    assert "feature_tap_mode" in capsys.readouterr().err and snapshot(out) == before

    def fail(*args, **kwargs):
        raise ValueError("another package")

    # A failed export targeting an existing package preserves the previous export intact.
    before = snapshot(out)
    for stage in ("apply_external_data_layout", "apply_fused_kernels"):
        with monkeypatch.context() as mp:
            mp.setattr(pkg, stage, fail)
            with pytest.raises(SystemExit):
                pkg.main(args)
        assert snapshot(out) == before

    # A failed export targeting a fresh path leaves nothing behind.
    fresh = tmp_path / "fresh_fused"
    fresh_args = ["--clean-from", str(src), "--out", str(fresh), "--fused-kernels", "--copy"]
    for stage in ("apply_external_data_layout", "apply_fused_kernels"):
        with monkeypatch.context() as mp:
            mp.setattr(pkg, stage, fail)
            with pytest.raises(SystemExit):
                pkg.main(fresh_args)
        assert not fresh.exists()


def test_scale_search_lowers_the_error_of_int4_blocks(builders):
    weight = torch.randn(16, 128, generator=torch.Generator().manual_seed(0)).to(torch.bfloat16)
    weight[0, :32] = 0
    weight[1, :32] = 0
    weight[1, 5] = 8.0  # a positive extreme takes the code -8 with a negative scale

    def error(search_scales):
        packed, scales = builders.pkg.fast_quant_prepack_batch(
            weight, bits=4, device="cpu", search_scales=search_scales
        )
        assert packed.shape == (16, 4, 16) and torch.isfinite(scales.float()).all()
        scale = scales.float().repeat_interleave(32, dim=1)
        codes = torch.where(scale != 0, torch.round(weight.float() / scale), torch.zeros_like(scale)).clamp(-8, 7)
        return (codes * scale - weight.float()).square().reshape(16, 4, 32).sum(-1), scales

    (plain, _), (searched, scales) = error(False), error(True)
    assert (searched <= plain).all() and searched.sum() < 0.95 * plain.sum()
    assert (scales < 0).any()


def test_checkpoint_weights_are_quantized_in_row_batches(builders, tmp_path, monkeypatch):
    weight = torch.randn(80, 64, generator=torch.Generator().manual_seed(0)).to(torch.bfloat16)
    parts = {"a.weight": weight[:24], "b.weight": weight[24:]}
    _write_safetensors_file(
        tmp_path / "model.safetensors",
        {name: ("BF16", list(rows.shape), rows.view(torch.uint8).numpy().tobytes()) for name, rows in parts.items()},
    )
    quantize_batch, batches = builders.pkg.fast_quant_prepack_batch, []

    def record(rows, **kwargs):
        batches.append(len(rows))
        return quantize_batch(rows, device="cpu", **kwargs)

    monkeypatch.setattr(builders.pkg, "fast_quant_prepack_batch", record)
    quantize = builders.pkg._checkpoint_quantizer(tmp_path, batch_rows=32)
    x = torch.randn(200, 8, generator=torch.Generator().manual_seed(1)).repeat(1, 8)
    moments, results = x.T @ x / len(x), []
    for bits, statistics in ((8, None), (4, None), (4, moments)):
        batches.clear()
        blocks, scales = quantize(list(parts), bits, True, None if statistics is None else statistics.numpy())
        assert batches == [32, 32, 16]
        feedback = None if statistics is None else builders.pkg.feedback_factor(statistics)
        expected_blocks, expected_scales = quantize_batch(
            weight, bits=bits, device="cpu", search_scales=True, feedback=feedback
        )
        assert np.array_equal(blocks, expected_blocks.numpy())
        assert np.array_equal(scales, expected_scales.view(torch.uint16).numpy())
        results.append(blocks)
    assert not np.array_equal(results[1], results[2])
    # All-zero calibration statistics fall back to plain scale-search rounding instead of failing Cholesky.
    zero_blocks, zero_scales = quantize(list(parts), 4, True, np.zeros((64, 64), dtype=np.float32))
    plain_blocks, plain_scales = quantize(list(parts), 4, True, None)
    assert np.array_equal(zero_blocks, plain_blocks) and np.array_equal(zero_scales, plain_scales)
    with pytest.raises(ValueError, match=r"statistics for a.weight have shape \(32, 32\)"):
        quantize(list(parts), 4, True, moments[:32, :32].numpy())
    bad = np.eye(64, dtype=np.float32)
    bad[0, 0] = -1.0
    with pytest.raises(ValueError, match="a.weight"):
        quantize(list(parts), 4, True, bad)


def test_profile_overlap_honors_the_is_integrated_device_alias(builders):
    intersect = builders.pkg._profile_eligibilities_intersect
    discrete = {"is_integrated": False}
    assert not intersect({"is_integrated_device": True}, discrete)
    assert not intersect(discrete, {"is_integrated_device": True})
    assert intersect({"is_integrated_device": False}, discrete)
    # When both spellings are present the later one wins, as in the runtime, in either key order.
    assert not intersect({"is_integrated": False, "is_integrated_device": True}, discrete)
    assert intersect({"is_integrated_device": True, "is_integrated": False}, discrete)
    assert intersect(json.loads('{"is_integrated": true, "is_integrated_device": false}'), discrete)
    assert not intersect(json.loads('{"is_integrated_device": false, "is_integrated": true}'), discrete)
