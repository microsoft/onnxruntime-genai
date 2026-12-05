# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import builtins
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools" / "python" / "inkling-2-mini"


def _load_tool_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, TOOLS_DIR / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_optional_torch_fails_explicitly_without_touching_packages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    real_import = builtins.__import__

    def missing_torch(name, *args, **kwargs):
        if name == "torch":
            raise ModuleNotFoundError("No module named 'torch'", name="torch")
        return real_import(name, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "__import__", missing_torch)
        gguf = _load_tool_module("inkling2_gguf_no_torch", "gguf_utils.py")
    with pytest.raises(RuntimeError, match="PyTorch is required"):
        gguf.dequant_gguf_bytes_torch(b"", 0, (1,))

    def broken_torch(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("broken PyTorch extension")
        return real_import(name, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "__import__", broken_torch)
        with pytest.raises(ImportError, match="broken PyTorch extension"):
            _load_tool_module("inkling2_gguf_broken_torch", "gguf_utils.py")

    bpg = _load_tool_module("inkling2_bpg_no_torch", "build_package_gguf.py")
    bpi = _load_tool_module("inkling2_bpi_no_torch", "build_package_int4.py")
    dkv = _load_tool_module("inkling2_dkv_no_torch", "dspark_kv_calibration.py")
    for module in (bpg, bpi, dkv):
        monkeypatch.setattr(module, "torch", None)
    out = tmp_path / "existing"
    out.mkdir()
    marker = out / "keep"
    marker.write_text("unchanged", encoding="utf-8")
    with pytest.raises(RuntimeError, match="PyTorch is required"):
        bpg.export_variant("test", tmp_path / "target.gguf", tmp_path / "draft.gguf", tmp_path / "hf", out)
    with pytest.raises(RuntimeError, match="PyTorch is required"):
        bpi.export_int4_int8kv_package(tmp_path / "hf", tmp_path / "draft.gguf", out, ort_lib_dir="", plugin_dll="")
    with pytest.raises(RuntimeError, match="PyTorch is required"):
        dkv.calibrate_dspark_kv_scales(out)
    assert marker.read_text(encoding="utf-8") == "unchanged"

    class DraftMetadata:
        def __init__(self):
            self.metadata = {"dflash.vocab_size_unpadded": 128}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    monkeypatch.setattr(bpg, "torch", object())
    monkeypatch.setattr(bpg, "MmapGgufReader", lambda _path: DraftMetadata())
    for invalid_size in (-64, 128):
        with pytest.raises(ValueError, match="dspark_shortlist_vocab"):
            bpg.export_variant(
                "test", tmp_path / "target.gguf", tmp_path / "draft.gguf", tmp_path / "hf", out,
                dspark_shortlist_vocab=invalid_size,
            )
        assert marker.read_text(encoding="utf-8") == "unchanged"

    hf = tmp_path / "hf"
    hf.mkdir()
    (hf / "tokenizer.json").write_text(json.dumps({"added_tokens": [{"id": 5}]}), encoding="utf-8")
    monkeypatch.setattr(bpi, "torch", object())
    monkeypatch.setitem(bpi.validate_dspark_shortlist_request.__globals__, "MmapGgufReader", lambda _path: DraftMetadata())
    with pytest.raises(ValueError, match="cannot include all 65 special token IDs"):
        bpg.export_variant("test", tmp_path / "target.gguf", tmp_path / "draft.gguf", hf, out, dspark_shortlist_vocab=64)
    with pytest.raises(ValueError, match="cannot include all 65 special token IDs"):
        bpi.export_int4_int8kv_package(hf, tmp_path / "draft.gguf", out, ort_lib_dir="", plugin_dll="", dspark_shortlist_vocab=64)
    assert marker.read_text(encoding="utf-8") == "unchanged"


def test_dspark_rope_cache_validation_and_extension(tmp_path: Path):
    bpi = _load_tool_module("inkling2_build_package_int4", "build_package_int4.py")

    half_dim = 64
    head_dim = half_dim * 2
    rope_theta = 10000.0
    inv_freq = 1.0 / (rope_theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    pos = np.arange(131072, dtype=np.float64)[:, None]
    freqs = pos * inv_freq[None, :]

    blob = bpi.ExternalBlobWriter(tmp_path, "dspark.onnx.data")
    cos_tp = blob.write_bf16(np.cos(freqs).astype(np.float32), "dspark.cos_cache")
    sin_tp = blob.write_bf16(np.sin(freqs).astype(np.float32), "dspark.sin_cache")
    blob.close()

    graph = helper.make_graph([], "dspark_test", [], [], [cos_tp, sin_tp])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    dspark_onnx = tmp_path / "dspark.onnx"
    onnx.save(model, str(dspark_onnx))

    rows, hdim = bpi._dspark_rope_cache_info(dspark_onnx)
    assert (rows, hdim) == (131072, 64)

    # Extend offline without rope_theta by recovering inv_freq from row 1 of BF16 external data
    bpi._ensure_dspark_rope_capacity(dspark_onnx, tmp_path, 262400)
    rows_after, hdim_after = bpi._dspark_rope_cache_info(dspark_onnx)
    assert (rows_after, hdim_after) == (262400, 64)
    assert (tmp_path / "dspark_rope_256k.data").stat().st_size == 2 * 262400 * 64 * 2

    # Unreadable external data without rope_theta must be rejected instead of emitting stale 128K RoPE
    bad_dir = tmp_path / "missing_ext"
    bad_dir.mkdir()
    onnx.save(model, str(bad_dir / "dspark.onnx"))
    with pytest.raises(ValueError, match="RoPE rows"):
        bpi._ensure_dspark_rope_capacity(bad_dir / "dspark.onnx", bad_dir, 262400)


def test_int4_256k_config_and_dspark_int8kv_preserve_1410_blocks(tmp_path: Path):
    bpi = _load_tool_module("inkling2_build_package_int4_cfg", "build_package_int4.py")
    dkv = _load_tool_module("inkling2_dspark_kv_calibration", "dspark_kv_calibration.py")

    blob = bpi.ExternalBlobWriter(tmp_path, "shared.data")
    w_tp = blob.write_raw(b"\x00" * 16, TensorProto.UINT8, [1, 1, 16], "lm_head.MatMul.weight_Q4")
    s_tp = blob.write_raw(b"\x00" * 2, TensorProto.BFLOAT16, [1, 1], "lm_head.MatMul.weight_scales")
    blob.close()

    cfg = bpi.make_int4_genai_config(
        {"lm_head.MatMul.weight_Q4": w_tp, "lm_head.MatMul.weight_scales": s_tp},
        swa_visits=[0, 1],
        target_info={"unpadded_vocab": 1024, "head_dim": 128, "hidden_size": 2048, "num_heads": 16, "num_kv_heads": 8, "sliding_window": 1024},
        dspark_info={"num_layers": 3, "num_kv_heads": 8, "head_dim": 128, "block_size": 8, "num_draft_tokens": 7, "selector_top_k": 16},
        use_int8_kv=True,
        max_context_length=262144,
    )
    assert cfg["engine"]["dynamic_batching"]["num_blocks"] == 1410
    p24 = next(p for p in cfg["runtime_profiles"] if p["id"].startswith("gpu-24g-"))
    assert p24["id"] == "gpu-24g-256k"
    assert p24["overlay"]["engine"]["dynamic_batching"]["num_blocks"] == 1410

    (tmp_path / "genai_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    pa_nodes = []
    g_in = []
    g_out = []
    for i in range(3):
        g_in.append(helper.make_tensor_value_info(f"past_key_values.{i}.key", TensorProto.BFLOAT16, ["b", 256, 8, 128]))
        g_in.append(helper.make_tensor_value_info(f"past_key_values.{i}.value", TensorProto.BFLOAT16, ["b", 256, 8, 128]))
        g_out.append(helper.make_tensor_value_info(f"present.{i}.key", TensorProto.BFLOAT16, ["b", 256, 8, 128]))
        g_out.append(helper.make_tensor_value_info(f"present.{i}.value", TensorProto.BFLOAT16, ["b", 256, 8, 128]))
        pa_nodes.append(
            helper.make_node(
                "PagedAttention",
                [f"q{i}", f"k{i}", f"v{i}", f"past_key_values.{i}.key", f"past_key_values.{i}.value"],
                [f"o{i}", f"present.{i}.key", f"present.{i}.value"],
                domain="com.microsoft",
            )
        )
    ds_model = helper.make_model(
        helper.make_graph(pa_nodes, "dspark_pa", g_in, g_out),
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
    )
    onnx.save(ds_model, str(tmp_path / "dspark.onnx"))

    scales = {
        "num_kv_heads": 8,
        "head_size": 128,
        "scales": {
            "k_scales": [[1.0] * (8 * 128) for _ in range(3)],
            "v_scales": [[1.0] * (8 * 128) for _ in range(3)],
        },
    }
    dkv.apply_int8_kv_to_dspark_package(tmp_path, scales, num_blocks_24g=1410, label_24g="256k")
    rewritten = json.loads((tmp_path / "genai_config.json").read_text(encoding="utf-8"))
    assert rewritten["engine"]["dynamic_batching"]["num_blocks"] == 1410
    p24_after = next(p for p in rewritten["runtime_profiles"] if p["id"].startswith("gpu-24g-"))
    assert p24_after["id"] == "gpu-24g-256k"
    assert p24_after["overlay"]["engine"]["dynamic_batching"]["num_blocks"] == 1410


def test_validate_and_bench_session_cap_and_profile_resolution():
    vb = _load_tool_module("inkling2_validate_and_bench", "validate_and_bench.py")

    recorded_caps: list[int] = []

    class FakeReqOpts:
        def set_max_session_tokens(self, n: int) -> None:
            recorded_caps.append(n)

    class FakeTurnOpts:
        def __init__(self, _req) -> None:
            pass

        def set_do_sample(self, _v: bool) -> None:
            pass

        def set_max_generated_tokens(self, _n: int) -> None:
            pass

    class FakeReq:
        def begin_turn(self, _ids, _turn) -> None:
            pass

        def close(self) -> None:
            pass

    class FakeEngine:
        def __init__(self, cap: int) -> None:
            self._cap = cap
            self._done = False

        def get_capabilities(self):
            return SimpleNamespace(max_request_length=self._cap)

        def create_request(self, options):
            return FakeReq()

        def get_speculative_stats(self):
            return {}

        def create_event_buffer(self, _n: int):
            return []

        def has_pending_requests(self) -> bool:
            if not self._done:
                self._done = True
                return True
            return False

        def run(self, _ev):
            return [SimpleNamespace(flags=1, request=True, token=42, error_code=0)]

    fake_og = SimpleNamespace(
        RequestOptions=FakeReqOpts,
        TurnOptions=FakeTurnOpts,
        EngineEventFlags=SimpleNamespace(FAILED=2, TOKEN=1),
    )

    # Oversized prompt + max_new_tokens must raise ValueError rather than silently truncating
    with pytest.raises(ValueError, match="max_request_length"):
        vb.run_engine_single(FakeEngine(100), fake_og, [1] * 80, 32, spec_enabled=False)

    # Fits prompt + max_new_tokens, clamping only the +16 headroom to max_request_length
    res = vb.run_engine_single(FakeEngine(100), fake_og, [1] * 70, 20, spec_enabled=False)
    assert recorded_caps[-1] == 100
    assert res["generated"] == [42]

    # KLD decoder session options inherit the matching runtime profile's overlay
    gcfg = {
        "model": {
            "decoder": {
                "session_options": {
                    "session.moe.offload.reserve_device_bytes": "3758096384",
                    "ep.cuda.enable_gemm_auto_tune": "1",
                }
            }
        },
        "runtime_profiles": [
            {
                "id": "gpu-16g-256k",
                "eligibility": {
                    "is_integrated": False,
                    "minimum_total_device_memory_bytes": 15_000_000_000,
                    "maximum_total_device_memory_bytes": 23_999_999_999,
                },
                "overlay": {
                    "model": {
                        "decoder": {
                            "session_options": {
                                "session.moe.offload.reserve_device_bytes": "8053063680",
                            }
                        }
                    }
                },
            }
        ],
    }
    eff = vb.resolve_effective_decoder_session_options(
        gcfg,
        device_facts={"total_device_memory_bytes": 17_000_000_000, "is_integrated": False},
    )
    assert eff["session.moe.offload.reserve_device_bytes"] == "8053063680"
    assert eff["ep.cuda.enable_gemm_auto_tune"] == "1"


def test_12g_non_int8_blocks_pci_bus_nvml_and_cli_spec_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    bpi = _load_tool_module("inkling2_build_package_int4_9", "build_package_int4.py")
    vb = _load_tool_module("inkling2_validate_and_bench_9", "validate_and_bench.py")

    # 1. Non-INT8 gpu-12g-16k profile uses 90 blocks so 16K context fits after DSpark split
    profiles_bf16 = bpi.make_int4_runtime_profiles(use_int8_kv=False, max_context_length=262144)
    p12_bf16 = next(p for p in profiles_bf16 if p["id"] == "gpu-12g-16k")
    assert p12_bf16["overlay"]["engine"]["dynamic_batching"]["num_blocks"] == 90

    # 2. _find_cudart exists and PeakMemory resolves CUDA device 0 via PCI bus ID before index fallback
    assert callable(vb._find_cudart)
    queried_pci_ids: list[str] = []

    class FakeCudart:
        class _Fn:
            argtypes = None
            restype = None

            def __call__(self, buf, length: int, dev: int) -> int:
                assert dev == 0 and length >= 16
                buf.value = b"0000:41:00.0"
                return 0

        cudaDeviceGetPCIBusId = _Fn()

    fake_nvml = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByPciBusId=lambda bus_id: (queried_pci_ids.append(str(bus_id)) or "pci_handle"),
        nvmlDeviceGetHandleByIndex=lambda idx: f"idx_{idx}",
        nvmlDeviceGetMemoryInfo=lambda h: SimpleNamespace(used=2048 * (1 << 20)) if h == "pci_handle" else SimpleNamespace(used=0),
    )
    import sys

    monkeypatch.setitem(sys.modules, "pynvml", fake_nvml)
    monkeypatch.setattr(vb, "_find_cudart", lambda: FakeCudart())
    pm = vb.PeakMemory(period=0.5)
    try:
        assert queried_pci_ids == ["0000:41:00.0"]
        assert pm.used_mib() == 2048
    finally:
        pm.stop()

    # 3. Explicit --spec takes precedence over 12g/16g runtime_profiles while retaining profile offload options
    pkg_dir = tmp_path / "pkg"
    pkg_dir.mkdir()
    (pkg_dir / "dummy.onnx").write_bytes(b"onnx")
    orig_cfg = {
        "model": {"decoder": {"session_options": {"keep": "base"}}},
        "speculative": {"max_draft_tokens": 7},
        "runtime_profiles": [
            {
                "id": "gpu-16g-128k",
                "eligibility": {"is_integrated": False, "minimum_total_device_memory_bytes": 15_000_000_000},
                "overlay": {
                    "model": {"decoder": {"session_options": {"session.moe.offload.mode": "required"}}},
                    "engine": {"dynamic_batching": {"num_blocks": 705}},
                    "speculative": {"max_draft_tokens": 4},
                },
            }
        ],
    }
    (pkg_dir / "genai_config.json").write_text(json.dumps(orig_cfg), encoding="utf-8")

    class InspectableConfig:
        def __init__(self, path: str) -> None:
            self.path = Path(path)
            self.doc = json.loads((self.path / "genai_config.json").read_text(encoding="utf-8"))
            self.overlays: list[dict] = []

        def clear_providers(self) -> None:
            pass

        def append_provider(self, _p: str) -> None:
            pass

        def overlay(self, raw: str) -> None:
            self.overlays.append(json.loads(raw))

    fake_og = SimpleNamespace(Config=InspectableConfig)
    with vb.prepare_model_config(fake_og, pkg_dir, spec=6) as cfg_explicit:
        rp = cfg_explicit.doc["runtime_profiles"][0]
        assert rp["overlay"]["speculative"]["max_draft_tokens"] == 6
        assert rp["overlay"]["model"]["decoder"]["session_options"]["session.moe.offload.mode"] == "required"
        assert rp["overlay"]["engine"]["dynamic_batching"]["num_blocks"] == 705
        assert (cfg_explicit.path / "dummy.onnx").read_bytes() == b"onnx"
    # Original package genai_config.json remains untouched, and omitting --spec keeps profile width 4
    assert json.loads((pkg_dir / "genai_config.json").read_text(encoding="utf-8")) == orig_cfg
    with vb.prepare_model_config(fake_og, pkg_dir, spec=None) as cfg_default:
        assert cfg_default.path == pkg_dir.resolve()
        assert cfg_default.doc["runtime_profiles"][0]["overlay"]["speculative"]["max_draft_tokens"] == 4


def test_runtime_profiles_cuda_graph_and_pure_gpu_48g():
    bpg = _load_tool_module("inkling2_bpg_perf", "build_package_gguf.py")
    bpi = _load_tool_module("inkling2_bpi_perf", "build_package_int4.py")

    gguf_profiles = bpg.make_runtime_profiles(
        is_iq4_xs=False,
        blocks_12g=355,
        label_12g="64k",
        blocks_16g=705,
        label_16g="128k",
        blocks_24g=1410,
        label_24g="256k",
        offload_12g_opts={"session.moe.offload.mode": "required"},
        offload_24g_opts={"session.moe.offload.mode": "required"},
        offload_32g_opts={"session.moe.offload.mode": "required"},
    )
    int4_profiles = bpi.make_int4_runtime_profiles(use_int8_kv=True, max_context_length=262144)

    for profiles in (gguf_profiles, int4_profiles):
        by_id = {p["id"]: p for p in profiles}
        for low_vram_id in ("gpu-12g-64k", "gpu-16g-128k"):
            sopts = by_id[low_vram_id]["overlay"]["model"]["decoder"]["session_options"]
            assert sopts["session.moe.offload.mode"] == "required"
            assert sopts["ep.cuda.enable_cuda_graph"] == "0"

        for mid_id in ("gpu-24g-256k", "gpu-32g-256k", "integrated-gpu-24g-256k", "integrated-gpu-32g-256k"):
            sopts = by_id[mid_id]["overlay"]["model"]["decoder"]["session_options"]
            assert sopts["session.moe.offload.mode"] == "required"
            # Graphs stay on from the base config; a profile "1" would override a user's enable_cuda_graph=0.
            assert "ep.cuda.enable_cuda_graph" not in sopts

        for pure_id in ("gpu-48g-256k", "integrated-gpu-48g-256k"):
            sopts = by_id[pure_id]["overlay"]["model"]["decoder"]["session_options"]
            assert sopts["session.moe.offload.mode"] == "disabled"
            assert "ep.cuda.enable_cuda_graph" not in sopts
            assert by_id[pure_id]["overlay"]["search"]["chunk_size"] == 4096

        def select_discrete_48g(profiles, free_bytes):
            eligible = []
            for profile in profiles:
                e = profile["eligibility"]
                if e.get("is_integrated") is not False:
                    continue
                if not (e["minimum_total_device_memory_bytes"] <= 50_000_000_000 <= e.get(
                    "maximum_total_device_memory_bytes", 2**64 - 1
                )):
                    continue
                if free_bytes is None and (
                    "minimum_free_device_memory_bytes" in e or "maximum_free_device_memory_bytes" in e
                ):
                    continue
                if free_bytes is not None and not (
                    e.get("minimum_free_device_memory_bytes", 0)
                    <= free_bytes
                    <= e.get("maximum_free_device_memory_bytes", 2**64 - 1)
                ):
                    continue
                eligible.append(profile)
            assert len(eligible) <= 1
            return eligible[0] if eligible else None

        assert select_discrete_48g(profiles, 46_000_000_000)["id"] == "gpu-48g-256k"
        fallback = select_discrete_48g(profiles, 45_999_999_999)
        assert fallback["id"] == "gpu-48g-offload-256k"
        assert fallback["overlay"]["model"]["decoder"]["session_options"]["session.moe.offload.mode"] == "required"
        assert select_discrete_48g(profiles, None) is None

    no_offload = bpg.make_runtime_profiles(
        is_iq4_xs=True, blocks_12g=10, blocks_16g=48, label_16g="8k", blocks_24g=442, label_24g="80k"
    )
    for profile in no_offload:
        if profile["id"] in ("gpu-12g-64k", "gpu-16g-8k"):
            assert "model" not in profile["overlay"]
    # Without offload on the 24g/32g profiles, a >= 46 GB GPU with less free memory runs fully resident as well.
    fallback = next(p for p in no_offload if p["id"] == "gpu-48g-offload-80k")
    assert "model" not in fallback["overlay"]

    target_info = {
        "unpadded_vocab": 1024,
        "head_dim": 128,
        "hidden_size": 2048,
        "num_heads": 16,
        "num_kv_heads": 8,
        "sliding_window": 1024,
    }
    dspark_info = {
        "num_layers": 3,
        "num_kv_heads": 8,
        "head_dim": 128,
        "block_size": 8,
        "num_draft_tokens": 7,
        "selector_top_k": 16,
        "shares_lm_head": False,
    }
    for variant, expected_graph in (("UD-IQ4_XS", None), ("UD-IQ2_XXS", "0")):
        config = bpg.make_genai_config(
            {}, [0, 1], target_info, dspark_info,
            variant_name=variant, target_gguf_bytes=13_000_000_000, cpu_embed=True, use_int8_kv=True,
        )
        cuda_opts = config["model"]["decoder"]["session_options"]["provider_options"][0]["cuda"]
        assert cuda_opts["enable_cuda_graph"] == "1"
        by_id = {p["id"]: p for p in config["runtime_profiles"]}
        for profile_id in ("gpu-12g-64k", "gpu-16g-128k"):
            sopts = by_id[profile_id]["overlay"]["model"]["decoder"]["session_options"]
            assert sopts["session.moe.offload.cpu_execution"] == "auto"
            assert sopts.get("ep.cuda.enable_cuda_graph") == expected_graph

    no_hybrid = bpg.make_runtime_profiles(
        is_iq4_xs=True, blocks_12g=10, blocks_16g=10, label_16g="8k", blocks_24g=10, label_24g="8k",
        offload_12g_opts={"session.moe.offload.cpu_execution": "disabled"},
        offload_16g_opts={"session.moe.offload.cpu_execution": "disabled"},
    )
    for profile in no_hybrid:
        if profile["id"] in ("gpu-12g-64k", "gpu-16g-8k"):
            assert profile["overlay"]["model"]["decoder"]["session_options"]["ep.cuda.enable_cuda_graph"] == "0"


def test_superbpe_shortlist_vocab_map_and_offline_package_conversion(tmp_path: Path):
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    bpg = _load_tool_module("inkling2_bpg_shortlist", "build_package_gguf.py")
    dkv = _load_tool_module("inkling2_dkv_shortlist", "dspark_kv_calibration.py")

    # Create synthetic SuperBPE multi-stage tokenizer with stage resets at 0, 200, 500
    vocab_size = 768
    vocab: dict[str, int] = {}
    for tid in range(vocab_size):
        if tid in (0, 200, 500):
            tok = {0: "a", 200: "b", 500: " c"}[tid]
        elif tid < 200:
            tok = f"s0_{'x' * (1 + (tid // 25))}_{tid}"
        elif tid < 500:
            tok = f"s1_{'y' * (1 + ((tid - 200) // 30))}_{tid}"
        else:
            # Leading-space SuperBPE multi-word stage
            tok = f" {'z' * (1 + ((tid - 500) // 30))}_{tid}"
        vocab[tok] = tid
    src_pkg = tmp_path / "src_pkg"
    src_pkg.mkdir()
    (src_pkg / "tokenizer.json").write_text(json.dumps({"model": {"vocab": vocab}}), encoding="utf-8")

    with pytest.raises(ValueError, match="multiple of 64"):
        bpg.build_dspark_shortlist_vocab_map(src_pkg, vocab_size, 100)

    smallest = bpg.build_dspark_shortlist_vocab_map(src_pkg, vocab_size, 64)
    np.testing.assert_array_equal(smallest, np.arange(vocab_size - 64, vocab_size))
    (src_pkg / "tokenizer.json").write_text(
        json.dumps({"model": {"vocab": vocab}, "added_tokens": [{"id": 5}]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="cannot include all 65 special token IDs"):
        bpg.build_dspark_shortlist_vocab_map(src_pkg, vocab_size, 64)
    larger = bpg.build_dspark_shortlist_vocab_map(src_pkg, vocab_size, 128)
    assert 5 in larger
    assert set(range(vocab_size - 64, vocab_size)).issubset(larger)

    vmap = bpg.build_dspark_shortlist_vocab_map(src_pkg, vocab_size, 256)
    assert vmap.shape == (256,)
    assert vmap.dtype == np.int32
    assert np.all(np.diff(vmap) > 0), "vocab_map must be strictly sorted ascending"
    # Must include early high-frequency tokens from all 3 SuperBPE stages (including stage >= 500!)
    assert np.any(vmap < 200)
    assert np.any((vmap >= 200) & (vmap < 500))
    assert np.any(vmap >= 500)

    # Build a minimal external-data GGUF-style dspark.onnx package and convert offline to shortlist=256
    blob = bpg.ExternalBlobWriter(src_pkg, "dspark.onnx.data")
    lm_raw = (np.arange(vocab_size * 34, dtype=np.uint8)).reshape(vocab_size, 34)
    fold_q8_raw = (np.arange(vocab_size * 34, dtype=np.uint8)[::-1]).reshape(vocab_size, 34)
    fold_b_raw = np.linspace(-1.0, 1.0, vocab_size, dtype=np.float32)
    inits = [
        blob.write_raw(lm_raw.tobytes(), TensorProto.UINT8, [vocab_size, 34], "model.lm_head.weight"),
        blob.write_raw(fold_q8_raw.tobytes(), TensorProto.UINT8, [vocab_size, 34], "dspark.fold_weight.q8"),
        blob.write_f32(fold_b_raw, "dspark.fold_bias"),
        numpy_helper.from_array(np.array([vocab_size], dtype=np.int64), "const.s_vocab"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), "const.s0"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "const.ax1"),
    ]
    blob.close()

    nodes = [
        helper.make_node(
            "MatMulPacked",
            ["dspark.head_2d", "model.lm_head.weight"],
            ["dspark.base_logits_padded"],
            name="/dspark/lm_head/MatMul",
            domain="com.microsoft",
            K=32,
            N=vocab_size,
            packed_type=8,
        ),
        helper.make_node(
            "Slice",
            ["dspark.base_logits_padded", "const.s0", "const.s_vocab", "const.ax1"],
            ["dspark.base_logits"],
            name="/dspark/lm_head/SliceUnpadded",
        ),
        helper.make_node(
            "InklingMarkovHead",
            [
                "dspark.base_logits",
                "dspark.ctx_proj",
                "input_ids",
                "dspark.markov_w1",
                "dspark.rnn_w_state_prev",
                "dspark.fold_weight.q8",
                "dspark.fold_bias",
            ],
            ["draft_candidate_ids", "draft_scores"],
            name="/dspark/InklingMarkovHead",
            domain="com.microsoft",
            block_size=8,
            num_draft_tokens=7,
            top_k=16,
            markov_rank=32,
            unpadded_vocab_size=vocab_size,
            fold_packed_type=8,
            softcap=30.0,
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "dspark",
        [
            helper.make_tensor_value_info("dspark.head_2d", TensorProto.BFLOAT16, [1, 32]),
            helper.make_tensor_value_info("dspark.ctx_proj", TensorProto.FLOAT, [1, 7, 96]),
            helper.make_tensor_value_info("input_ids", TensorProto.INT64, [8]),
            helper.make_tensor_value_info("dspark.markov_w1", TensorProto.BFLOAT16, [vocab_size, 32]),
            helper.make_tensor_value_info("dspark.rnn_w_state_prev", TensorProto.FLOAT, [96, 64]),
        ],
        [
            helper.make_tensor_value_info("draft_candidate_ids", TensorProto.INT32, [1, 7, 16]),
            helper.make_tensor_value_info("draft_scores", TensorProto.FLOAT, [1, 7, 16, 16]),
        ],
        initializer=inits,
        value_info=[
            helper.make_tensor_value_info("dspark.base_logits_padded", TensorProto.BFLOAT16, [1, vocab_size]),
            helper.make_tensor_value_info("dspark.base_logits", TensorProto.BFLOAT16, [1, vocab_size]),
        ],
    )
    onnx.save_model(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]),
        str(src_pkg / "dspark.onnx"),
    )
    (src_pkg / "genai_config.json").write_text(
        json.dumps({"speculative": {"shared_initializers": [{"model_initializer": "model.lm_head.weight"}]}}),
        encoding="utf-8",
    )

    dst_pkg = tmp_path / "dst_pkg"
    dst_pkg.mkdir()
    generated_names = ("dspark.onnx", "dspark.onnx.data", "genai_config.json")
    source_bytes = {name: (src_pkg / name).read_bytes() for name in generated_names}
    for name in generated_names:
        os.link(src_pkg / name, dst_pkg / name)
        assert os.path.samefile(src_pkg / name, dst_pkg / name)
    dkv.apply_dspark_shortlist_to_package(src_pkg, dst_pkg, shortlist_vocab=256)
    for name in generated_names:
        assert (src_pkg / name).read_bytes() == source_bytes[name]
        assert not os.path.samefile(src_pkg / name, dst_pkg / name)

    conv_model = onnx.load(str(dst_pkg / "dspark.onnx"), load_external_data=True)
    conv_inits = {tp.name: numpy_helper.to_array(tp) for tp in conv_model.graph.initializer}
    assert np.array_equal(conv_inits["dspark.vocab_map"], vmap)
    assert np.array_equal(conv_inits["dspark.lm_head.shortlist_weight"], lm_raw[vmap])
    assert np.array_equal(conv_inits["dspark.fold_weight.q8"], fold_q8_raw[vmap])
    assert np.allclose(conv_inits["dspark.fold_bias"], fold_b_raw[vmap])

    mp_node = next(n for n in conv_model.graph.node if n.op_type == "MatMulPacked")
    assert mp_node.output[0] == "dspark.base_logits"
    assert next(a.i for a in mp_node.attribute if a.name == "N") == 256
    assert not any(n.name == "/dspark/lm_head/SliceUnpadded" for n in conv_model.graph.node)
    logits_info = next(v for v in conv_model.graph.value_info if v.name == "dspark.base_logits")
    assert logits_info.type.tensor_type.shape.dim[-1].dim_value == 256
    assert not any(v.name == "dspark.base_logits_padded" for v in conv_model.graph.value_info)
    onnx.checker.check_model(str(dst_pkg / "dspark.onnx"))

    mh_node = next(n for n in conv_model.graph.node if n.op_type == "InklingMarkovHead")
    assert list(mh_node.input)[7] == "dspark.vocab_map"
    assert next(a.i for a in mh_node.attribute if a.name == "unpadded_vocab_size") == 256

    conv_cfg = json.loads((dst_pkg / "genai_config.json").read_text(encoding="utf-8"))
    assert conv_cfg["speculative"]["shared_initializers"] == []

    with pytest.raises(ValueError, match="already has a dspark vocabulary shortlist"):
        dkv.apply_dspark_shortlist_to_package(dst_pkg, tmp_path / "second_conversion", shortlist_vocab=128)
    assert not (tmp_path / "second_conversion").exists()


def test_full_vocab_export_rejects_or_rebuilds_shortlisted_cached_graph(tmp_path: Path, monkeypatch):
    bpi = _load_tool_module("inkling2_bpi_shortlist_rebuild", "build_package_int4.py")
    cached = tmp_path / "cached"
    out = tmp_path / "out"
    hf = tmp_path / "hf"
    for path in (cached, out, hf):
        path.mkdir()
    markov = helper.make_node(
        "InklingMarkovHead", ["base", "ctx", "ids", "w1", "rnn", "fold", "bias", "map"], ["ids_out", "scores"]
    )
    onnx.save(helper.make_model(helper.make_graph([markov], "cached", [], [])), str(cached / "dspark.onnx"))
    (cached / "dspark.onnx.data").write_bytes(b"cached data")
    with pytest.raises(ValueError, match="required to rebuild the requested dspark vocabulary"):
        bpi.export_int4_int8kv_package(
            hf, tmp_path / "missing.gguf", out, ort_lib_dir="", plugin_dll="", cached_pkg_dir=cached
        )
    assert (cached / "dspark.onnx.data").read_bytes() == b"cached data"

    onnx.save(helper.make_model(helper.make_graph([markov], "existing", [], [])), str(out / "dspark.onnx"))
    (out / "dspark.onnx.data").write_bytes(b"existing data")
    with pytest.raises(ValueError, match="required to rebuild the requested dspark vocabulary"):
        bpi.export_int4_int8kv_package(hf, tmp_path / "missing.gguf", out, ort_lib_dir="", plugin_dll="")
    assert (out / "dspark.onnx.data").read_bytes() == b"existing data"

    (hf / "model-00001-of-00001.safetensors").touch()
    dspark_gguf = tmp_path / "dspark.gguf"
    dspark_gguf.touch()
    (out / "embedding.onnx").touch()
    (out / "embedding.onnx.data").touch()
    monkeypatch.setattr(bpi, "verify_gpu_prepacker_once", lambda device: None)
    monkeypatch.setattr(bpi, "SafetensorsMmap", lambda path: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(bpi, "MmapGgufReader", lambda path: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(bpi, "build_target_int4_onnx", lambda *args, **kwargs: ({}, [], {}))
    monkeypatch.setattr(bpi, "_dspark_rope_cache_info", lambda path: (262400, 64))

    class RebuildCalledError(Exception):
        pass

    def rebuild(*args, **kwargs):
        assert kwargs["shortlist_vocab"] == 0
        raise RebuildCalledError

    monkeypatch.setattr(bpi, "build_dspark_int4_onnx", rebuild)
    with pytest.raises(RebuildCalledError):
        bpi.export_int4_int8kv_package(hf, dspark_gguf, out, ort_lib_dir="", plugin_dll="")

    with pytest.raises(ValueError, match="positive multiple of 64"):
        bpi.export_int4_int8kv_package(
            hf, dspark_gguf, out, ort_lib_dir="", plugin_dll="", dspark_shortlist_vocab=-64
        )


def test_full_vocab_export_reuses_cache_when_only_safetensors_exist(tmp_path: Path, monkeypatch):
    bpi = _load_tool_module("inkling2_bpi_partial_sources", "build_package_int4.py")
    cached, out, hf = (tmp_path / name for name in ("cached", "out", "hf"))
    for path in (cached, out, hf):
        path.mkdir()
    (hf / "model-00001-of-00001.safetensors").touch()
    for name in ("embedding.onnx", "embedding.onnx.data", "dspark.onnx.data"):
        (cached / name).write_bytes(b"cached")
    markov = helper.make_node("InklingMarkovHead", ["base", "ctx", "ids", "w1", "rnn", "fold", "bias"], ["ids_out"])
    attention = helper.make_node(
        "PagedAttention", [f"input_{i}" for i in range(16)], ["present.0.key"], k_quant_type=1, v_quant_type=1
    )
    graph = helper.make_graph(
        [markov, attention], "cached",
        [helper.make_tensor_value_info("past_key_values.0.key", TensorProto.INT8, [1])],
        [helper.make_tensor_value_info("present.0.key", TensorProto.INT8, [1])],
    )
    onnx.save(helper.make_model(graph), str(cached / "dspark.onnx"))
    monkeypatch.setattr(bpi, "verify_gpu_prepacker_once", lambda device: None)
    monkeypatch.setattr(bpi, "SafetensorsMmap", lambda path: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(bpi, "build_target_int4_onnx", lambda *args, **kwargs: ({}, [], {}))
    monkeypatch.setattr(bpi, "_dspark_rope_cache_info", lambda path: (262400, 64))
    monkeypatch.setattr(bpi, "_ensure_dspark_rope_capacity", lambda *args, **kwargs: None)

    class ReusedCacheError(Exception):
        pass

    def finish_after_cache_reuse(*_args, **_kwargs):
        raise ReusedCacheError

    monkeypatch.setattr(bpi, "make_int4_genai_config", finish_after_cache_reuse)
    with pytest.raises(ReusedCacheError):
        bpi.export_int4_int8kv_package(
            hf, tmp_path / "missing.gguf", out, ort_lib_dir="", plugin_dll="", cached_pkg_dir=cached
        )
    reused = onnx.load(str(out / "dspark.onnx"), load_external_data=False)
    assert reused.graph.input[0].type.tensor_type.elem_type == TensorProto.BFLOAT16
    assert reused.graph.output[0].type.tensor_type.elem_type == TensorProto.BFLOAT16
    node = next(n for n in reused.graph.node if n.op_type == "PagedAttention")
    assert node.input[14] == node.input[15] == ""
    assert not node.attribute
    original = onnx.load(str(cached / "dspark.onnx"), load_external_data=False)
    assert original.graph.input[0].type.tensor_type.elem_type == TensorProto.INT8
