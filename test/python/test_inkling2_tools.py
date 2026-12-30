# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import builtins
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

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
        bpg.export_variant("test", tmp_path / "target.gguf", tmp_path / "hf", out)
    with pytest.raises(RuntimeError, match="PyTorch is required"):
        bpi.export_int4_int8kv_package(tmp_path / "hf", out, ort_lib_dir="", plugin_dll="")
    with pytest.raises(RuntimeError, match="PyTorch is required"):
        dkv.calibrate_dspark_kv_scales(out)
    assert marker.read_text(encoding="utf-8") == "unchanged"


def test_int4_256k_config_preserves_target_capacity():
    bpi = _load_tool_module("inkling2_build_package_int4_cfg", "build_package_int4.py")

    cfg = bpi.make_int4_genai_config(
        swa_visits=[0, 1],
        target_info={"unpadded_vocab": 1024, "head_dim": 128, "hidden_size": 2048, "num_heads": 16, "num_kv_heads": 8, "sliding_window": 1024},
        use_int8_kv=True,
        max_context_length=262144,
    )
    assert cfg["engine"]["dynamic_batching"]["num_blocks"] == 1410
    assert "dflash2" not in cfg["model"]
    assert "speculative" not in cfg
    p24 = next(p for p in cfg["runtime_profiles"] if p["id"].startswith("gpu-24g-"))
    assert p24["id"] == "gpu-24g-256k"
    assert p24["overlay"]["engine"]["dynamic_batching"]["num_blocks"] == 1410


def test_dflash2_rope_positions_cover_fixed_context_and_draft_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    torch_stub = ModuleType("torch")
    torch_stub.__path__ = []
    torch_nn_stub = ModuleType("torch.nn")
    torch_nn_functional_stub = ModuleType("torch.nn.functional")
    safetensors_stub = ModuleType("safetensors")
    torch_nn_stub.functional = torch_nn_functional_stub
    torch_stub.nn = torch_nn_stub
    safetensors_stub.safe_open = None
    out_dir = tmp_path / "output"
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "torch", torch_stub)
        patch.setitem(sys.modules, "torch.nn", torch_nn_stub)
        patch.setitem(sys.modules, "torch.nn.functional", torch_nn_functional_stub)
        patch.setitem(sys.modules, "safetensors", safetensors_stub)
        builder = _load_tool_module("inkling2_build_gguf_dflash2_rope", "build_package_gguf_dflash2.py")
        builder.validate_rope_max_positions(builder.DEFAULT_ROPE_MAX_POS)
        with pytest.raises(ValueError, match="draft-query RoPE allowance"):
            builder.validate_rope_max_positions(builder.DEFAULT_ROPE_MAX_POS - 1)
        patch.setattr(
            sys,
            "argv",
            [
                "build_package_gguf_dflash2.py",
                "--gguf",
                str(tmp_path / "model.gguf"),
                "--dflash2-dir",
                str(tmp_path / "draft"),
                "--base-hf-dir",
                str(tmp_path / "hf"),
                "--kv-scales",
                str(tmp_path / "scales.json"),
                "--output",
                str(out_dir),
                "--rope-max-positions",
                "8192",
            ],
        )
        with pytest.raises(ValueError, match="draft-query RoPE allowance"):
            builder.main()
    assert not out_dir.exists()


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
        "model": {"decoder": {"filename": "model.onnx", "session_options": {"keep": "base"}}},
        "speculative": {"max_draft_tokens": 7},
        "runtime_profiles": [
            {
                "id": "gpu-16g-128k",
                "eligibility": {"is_integrated": False, "minimum_total_device_memory_bytes": 15_000_000_000},
                "overlay": {
                    "model": {
                        "decoder": {"session_options": {"session.moe.offload.mode": "required"}},
                        "dflash2": {"filename": "profile-drafter.onnx"},
                    },
                    "engine": {"dynamic_batching": {"num_blocks": 705}},
                    "speculative": {"max_draft_tokens": 4},
                },
            },
            {
                "id": "drafter-only",
                "eligibility": {"is_integrated": True},
                "overlay": {"model": {"dflash2": {"filename": "alt-drafter.onnx"}}},
            },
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
    with vb.prepare_model_config(fake_og, pkg_dir, disable_drafter=True) as cfg_target_only:
        expected = orig_cfg["runtime_profiles"][0]["overlay"] | {
            "model": {
                "decoder": {"filename": "model.onnx", "session_options": {"session.moe.offload.mode": "required"}},
                "dflash2": {},
            }
        }
        assert cfg_target_only.doc["runtime_profiles"][0]["overlay"] == expected
        assert cfg_target_only.doc["runtime_profiles"][1]["overlay"]["model"] == {
            "decoder": {"filename": "model.onnx"},
            "dflash2": {},
        }
        assert cfg_target_only.overlays == [{"model": {"dflash2": {"filename": ""}}}]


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
    for variant, expected_graph in (("UD-IQ4_XS", None), ("UD-IQ2_XXS", "0")):
        config = bpg.make_genai_config(
            {}, [0, 1], target_info,
            variant_name=variant, target_gguf_bytes=13_000_000_000, cpu_embed=True, use_int8_kv=True,
        )
        assert "dflash2" not in config["model"]
        assert "speculative" not in config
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

def test_gguf_export_rejects_outputs_holding_inputs_and_replaces_only_after_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    bpg = _load_tool_module("inkling2_bpg_output_dir", "build_package_gguf.py")
    monkeypatch.setattr(bpg, "torch", SimpleNamespace())
    gguf_dir = tmp_path / "gguf"
    gguf_dir.mkdir()
    target = gguf_dir / "target.gguf"
    target.write_bytes(b"gguf")
    hf = tmp_path / "hf"
    hf.mkdir()
    (hf / "config.json").write_text("{}", encoding="utf-8")
    out = tmp_path / "pkg"
    out.mkdir()
    (out / "package_manifest.json").write_text(json.dumps({"variant": "old"}), encoding="utf-8")
    calibration = out / "kv_scales_int8_per_channel.json"
    calibration.write_text("{}", encoding="utf-8")

    exports = []

    def fake_contents(variant_name, target_gguf, hf_dir, staging, **kwargs):
        exports.append(staging)
        (staging / "package_manifest.json").write_text(json.dumps({"variant": variant_name}), encoding="utf-8")
        if variant_name == "fail":
            raise RuntimeError("export failed")

    monkeypatch.setattr(bpg, "_export_variant_contents", fake_contents)

    # Every resolved input is checked before anything is removed: the checkpoint, GGUF, and calibration file.
    for kwargs in (
        {"target_gguf": target, "hf_dir": hf, "out_dir": hf},
        {"target_gguf": target, "hf_dir": hf, "out_dir": gguf_dir},
        {"target_gguf": target, "hf_dir": hf, "out_dir": tmp_path},
        {"target_gguf": target, "hf_dir": hf, "out_dir": out, "kv_scales_json": calibration},
    ):
        with pytest.raises(ValueError, match="contains input"):
            bpg.export_variant("new", **{**kwargs, "int8_kv": True})
    assert not exports
    assert calibration.read_text(encoding="utf-8") == "{}"
    assert (hf / "config.json").is_file() and target.read_bytes() == b"gguf"

    # A non-empty directory that is not a previous package is never replaced.
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "notes.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="not empty"):
        bpg.export_variant("new", target, hf, foreign)
    assert (foreign / "notes.txt").read_text(encoding="utf-8") == "keep"

    # A failed export leaves the recognized package untouched and removes its staging directory.
    with pytest.raises(RuntimeError, match="export failed"):
        bpg.export_variant("fail", target, hf, out)
    assert json.loads((out / "package_manifest.json").read_text(encoding="utf-8")) == {"variant": "old"}
    assert calibration.is_file()
    assert not exports[-1].exists()

    # A successful export replaces the package only after it completes.
    assert bpg.export_variant("new", target, hf, out) == out.resolve()
    assert json.loads((out / "package_manifest.json").read_text(encoding="utf-8")) == {"variant": "new"}
    assert not calibration.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["foreign", "gguf", "hf", "pkg"]


@pytest.mark.parametrize("change", ["unchanged", "tokenizer", "method", "seq_len", "num_seqs"])
def test_int4_reuse_requires_matching_checkpoint_quantization_packing_and_scale_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str,
):
    bpi = _load_tool_module("inkling2_bpi_provenance", "build_package_int4.py")
    hf = tmp_path / "hf"
    hf.mkdir()
    (hf / "config.json").write_text("{}", encoding="utf-8")
    (hf / "tokenizer.json").write_text('{"model": {"vocab": {"a": 0}}}', encoding="utf-8")
    shard = hf / "model-00001-of-00001.safetensors"
    shard.write_bytes(b"A" * 64)
    fingerprint = bpi.checkpoint_fingerprint(hf)
    shard.write_bytes(b"B" * 64)  # Same size, different weights.
    other_fingerprint = bpi.checkpoint_fingerprint(hf)
    assert fingerprint and other_fingerprint and fingerprint != other_fingerprint
    assert bpi.checkpoint_fingerprint(tmp_path / "missing") is None

    settings = {"moe_quant": "int4", "quant_method": "gptq", "gptq_seqs": 64, "gptq_seq_len": 256}
    provenance_settings = {**settings, "gptq_tokenizer_hash": bpi.tokenizer_fingerprint(hf)}
    expected = bpi.weights_provenance(other_fingerprint, **provenance_settings)
    cache = tmp_path / "cache"
    cache.mkdir()

    # A cache that only matches the quantization label is never reused.
    (cache / "package_manifest.json").write_text(json.dumps({"moe_quant": "int4"}), encoding="utf-8")
    assert bpi.reusable_weights_provenance(cache, expected) is None

    def record(provenance):
        bpi.write_provenance(cache, bpi.WEIGHTS_PROVENANCE_FILE, provenance)

    record(bpi.weights_provenance(fingerprint, **provenance_settings))
    assert bpi.reusable_weights_provenance(cache, expected) is None  # Different checkpoint.
    record(bpi.weights_provenance(other_fingerprint, **{**provenance_settings, "gptq_seqs": 32}))
    assert bpi.reusable_weights_provenance(cache, expected) is None  # Different quantization.
    record({**expected, "packing": {**bpi.INT4_WEIGHT_PACKING, "version": 0}})
    assert bpi.reusable_weights_provenance(cache, expected) is None  # Different packing.
    record({**expected, "moe_scale_source": "mse"})
    assert bpi.reusable_weights_provenance(cache, expected) is None  # Different scale provenance.
    record(expected)
    assert bpi.reusable_weights_provenance(cache, expected) == expected
    # Without checkpoint weights the remaining provenance is checked, and the cached fingerprint is kept.
    assert bpi.reusable_weights_provenance(cache, bpi.weights_provenance(None, **provenance_settings)) == expected
    assert bpi.reusable_weights_provenance(cache, bpi.weights_provenance(None, **settings)) is None

    # Export flow: a cache from a different checkpoint and stale KV scales in out_dir are both rebuilt.
    record(bpi.weights_provenance(fingerprint, **provenance_settings))
    (cache / "model.onnx.data").write_bytes(b"stale weights")
    (cache / "embedding.onnx").write_bytes(b"stale embedding")
    (cache / "embedding.onnx.data").write_bytes(b"stale embedding data")
    (cache / "kv_scales_int8_per_channel.json").write_text('{"from": "cache"}', encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    (out / "package_manifest.json").write_text(
        '{"variant": "INT4_QMoE_INT4_MatMulNBits_INT8KV_CpuEmbed"}', encoding="utf-8"
    )
    (out / "kv_scales_int8_per_channel.json").write_text('{"from": "stale out"}', encoding="utf-8")
    bpi.write_provenance(
        out,
        bpi.KV_SCALES_PROVENANCE_FILE,
        bpi.kv_scales_provenance(
            bpi.weights_provenance(fingerprint, **provenance_settings), calib_method="mse", calib_seq_len=1024, calib_num_seqs=24
        ),
    )

    weights_sources = []

    def fake_build_target(hf_dir, st, out_dir, device, *, kv_scales, cached_weights_dir, provenance, **kwargs):
        weights_sources.append(cached_weights_dir)
        if cached_weights_dir is not None:
            inits = bpi.reuse_target_weights(cached_weights_dir, out_dir, provenance)
            init = inits["weight"]
        else:
            init = _write_int4_test_data(bpi, out_dir, "model.onnx", b"fresh weights")
            bpi.write_target_weight_metadata(out_dir, {"weight": init}, provenance)
        _write_int4_test_graph(bpi, out_dir, "model.onnx", init, int8=kv_scales is not None)
        return {}, [], {}

    def fake_embedding(st, out_dir):
        init = _write_int4_test_data(bpi, out_dir, "embedding.onnx", b"fresh embedding data")
        _write_int4_test_graph(bpi, out_dir, "embedding.onnx", init)

    calibrations = []

    def fake_calibrate(*, out_json, **kwargs):
        calibrations.append(kwargs)
        Path(out_json).write_text('{"from": "calibration"}', encoding="utf-8")

    calibration_module = ModuleType("kv_cache_calibration")
    calibration_module.calibrate_kv_scales = fake_calibrate
    monkeypatch.setitem(sys.modules, "onnxruntime_genai.models.quantization.kv_cache_calibration", calibration_module)
    monkeypatch.setattr(bpi, "torch", SimpleNamespace(device=lambda name: name, cuda=SimpleNamespace(empty_cache=lambda: None)))
    monkeypatch.setattr(bpi, "verify_gpu_prepacker_once", lambda device: None)
    monkeypatch.setattr(bpi, "SafetensorsMmap", lambda path: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(bpi, "build_cpu_embedding_onnx", fake_embedding)
    monkeypatch.setattr(bpi, "build_target_int4_onnx", fake_build_target)
    monkeypatch.setattr(bpi, "make_int4_genai_config", _int4_test_config)
    monkeypatch.setattr(bpi, "setup_windows_dlls", lambda *args: None)

    bpi.export_int4_int8kv_package(
        hf, out, ort_lib_dir="", plugin_dll="", cached_pkg_dir=cache, reuse_kv_scales=True, **settings
    )
    assert weights_sources[0] is None
    assert weights_sources[1].parent == out.parent and weights_sources[1] != out
    assert (out / "model.onnx.data").read_bytes() == b"fresh weights"
    assert (out / "embedding.onnx.data").read_bytes() == b"fresh embedding data"
    assert len(calibrations) == 1
    assert json.loads((out / "kv_scales_int8_per_channel.json").read_text(encoding="utf-8")) == {"from": "calibration"}
    manifest = json.loads((out / "package_manifest.json").read_text(encoding="utf-8"))
    assert manifest["weights_provenance"] == expected
    assert manifest["kv_scale_provenance"]["weights"] == expected
    assert (cache / "model.onnx.data").read_bytes() == b"stale weights"

    # Cache and local-output reuse must both compare the complete calibration identity.
    bpi.write_provenance(cache, bpi.KV_SCALES_PROVENANCE_FILE, manifest["kv_scale_provenance"])
    calibration_settings = {}
    if change == "tokenizer":
        (hf / "tokenizer.json").write_text('{"model": {"vocab": {"b": 0}}}', encoding="utf-8")
    elif change == "method":
        calibration_settings["calib_method"] = "percentile"
    elif change == "seq_len":
        calibration_settings["calib_seq_len"] = 512
    elif change == "num_seqs":
        calibration_settings["calib_num_seqs"] = 12
    for local in (False, True):
        if not local:
            (out / "kv_scales_int8_per_channel.json").unlink()
        else:
            bpi.write_provenance(out, bpi.KV_SCALES_PROVENANCE_FILE, manifest["kv_scale_provenance"])
        before = len(calibrations)
        bpi.export_int4_int8kv_package(
            hf, out, ort_lib_dir="", plugin_dll="", cached_pkg_dir=cache, reuse_kv_scales=True,
            **settings, **calibration_settings,
        )
        assert len(calibrations) == before + (change != "unchanged")


def _write_int4_test_data(tool, path, name, data):
    (path / f"{name}.data").write_bytes(data)
    return tool.make_ext_init("weight", f"{name}.data", 0, 1, tool.TensorProto.UINT8, [1])


def _write_int4_test_graph(tool, path, name, init, *, int8=False):
    dtype = tool.TensorProto.INT8 if int8 else tool.TensorProto.BFLOAT16
    kv_inputs = [tool.helper.make_tensor_value_info("past_key_values.0.key", dtype, [1])] if name == "model.onnx" else []
    graph = tool.helper.make_graph([], name, kv_inputs, [], [init])
    tool.onnx.save(tool.helper.make_model(graph), str(path / name))


def _int4_test_config(*args, **kwargs):
    return {"model": {"decoder": {"filename": "model.onnx"}, "embedding": {"filename": "embedding.onnx"}}}


@pytest.mark.parametrize(
    ("variant", "extra_file"),
    [
        ("inkling2_gguf_dflash2", "dflash2.onnx"),
        ("INT4_QMoE_INT4_MatMulNBits_INT8KV_CpuEmbed", "custom.txt"),
    ],
)
def test_int4_export_preserves_files_it_does_not_own(tmp_path, monkeypatch, variant, extra_file):
    bpi = _load_tool_module("inkling2_bpi_ownership", "build_package_int4.py")
    monkeypatch.setattr(bpi, "torch", object())
    out = tmp_path / "package"
    out.mkdir()
    (out / "package_manifest.json").write_text(json.dumps({"variant": variant}), encoding="utf-8")
    (out / extra_file).write_bytes(b"keep this file")
    with pytest.raises(ValueError, match="Refusing to replace"):
        bpi.export_int4_int8kv_package(tmp_path / "hf", out, ort_lib_dir="", plugin_dll="")
    assert (out / extra_file).read_bytes() == b"keep this file"
    assert not list(tmp_path.glob(".package.*"))


@pytest.mark.parametrize("failure", ["calibration", "validation"])
def test_int4_failed_export_preserves_published_package(tmp_path, monkeypatch, failure):
    bpi = _load_tool_module("inkling2_bpi_staging", "build_package_int4.py")
    hf, out = tmp_path / "hf", tmp_path / "package"
    hf.mkdir()
    out.mkdir()
    (hf / "tokenizer.json").write_text("{}", encoding="utf-8")
    (hf / "model-00001-of-00001.safetensors").write_bytes(b"checkpoint")
    (out / "package_manifest.json").write_text(
        '{"variant": "INT4_QMoE_INT4_MatMulNBits_INT8KV_CpuEmbed"}', encoding="utf-8"
    )
    for name in ("model.onnx", "model.onnx.data", "genai_config.json", bpi.WEIGHTS_INDEX_FILE):
        (out / name).write_bytes(f"original {name}".encode())
    old_files = {file.name: file.read_bytes() for file in out.iterdir()}

    def fake_build_target(hf_dir, st, staging, device, *, kv_scales, provenance, **kwargs):
        assert staging != out and staging.parent == out.parent
        init = _write_int4_test_data(bpi, staging, "model.onnx", b"new weights")
        bpi.write_target_weight_metadata(staging, {"weight": init}, provenance)
        # Leave the baseline BF16 input in place to trigger final package validation.
        _write_int4_test_graph(bpi, staging, "model.onnx", init)
        return {}, [], {}

    def fake_embedding(st, staging):
        init = _write_int4_test_data(bpi, staging, "embedding.onnx", b"new embedding")
        _write_int4_test_graph(bpi, staging, "embedding.onnx", init)

    def fake_calibrate(*, model_path, out_json, **kwargs):
        assert Path(model_path).parent != out
        assert {file.name: file.read_bytes() for file in out.iterdir()} == old_files
        if failure == "calibration":
            raise RuntimeError("injected calibration failure")
        Path(out_json).write_text("{}", encoding="utf-8")

    calibration_module = ModuleType("kv_cache_calibration")
    calibration_module.calibrate_kv_scales = fake_calibrate
    monkeypatch.setitem(sys.modules, "onnxruntime_genai.models.quantization.kv_cache_calibration", calibration_module)
    monkeypatch.setattr(bpi, "torch", SimpleNamespace(device=lambda name: name, cuda=SimpleNamespace(empty_cache=lambda: None)))
    monkeypatch.setattr(bpi, "verify_gpu_prepacker_once", lambda device: None)
    monkeypatch.setattr(bpi, "SafetensorsMmap", lambda path: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(bpi, "build_cpu_embedding_onnx", fake_embedding)
    monkeypatch.setattr(bpi, "build_target_int4_onnx", fake_build_target)
    monkeypatch.setattr(bpi, "make_int4_genai_config", _int4_test_config)
    monkeypatch.setattr(bpi, "setup_windows_dlls", lambda *args: None)

    error = (RuntimeError, "injected calibration failure") if failure == "calibration" else (ValueError, "INT8 KV inputs")
    with pytest.raises(error[0], match=error[1]):
        bpi.export_int4_int8kv_package(hf, out, ort_lib_dir="", plugin_dll="", quant_method="mse")
    assert {file.name: file.read_bytes() for file in out.iterdir()} == old_files
    assert not list(tmp_path.glob(".package.*"))


def test_int4_gptq_export_uses_cached_tokenizer_and_keeps_package_permissions(tmp_path, monkeypatch):
    bpi = _load_tool_module("inkling2_bpi_gptq_tokenizer", "build_package_int4.py")
    hf, cache, out = tmp_path / "hf", tmp_path / "cache", tmp_path / "package"
    for path in (hf, cache, out):
        path.mkdir()
    (hf / "model-00001-of-00001.safetensors").write_bytes(b"checkpoint")
    # The checkpoint has no tokenizer assets, so GPTQ calibration must tokenize with the cached package's.
    (cache / "tokenizer.json").write_text('{"model": {"vocab": {"a": 0}}}', encoding="utf-8")
    (out / "package_manifest.json").write_text(
        '{"variant": "INT4_QMoE_INT4_MatMulNBits_INT8KV_CpuEmbed"}', encoding="utf-8"
    )
    out.chmod(0o755)
    out_mode = out.stat().st_mode

    tokenizer_dirs = []

    def fake_build_target(hf_dir, st, staging, device, *, kv_scales, provenance, gptq_tokenizer_dir, **kwargs):
        tokenizer_dirs.append(gptq_tokenizer_dir)
        init = _write_int4_test_data(bpi, staging, "model.onnx", b"new weights")
        bpi.write_target_weight_metadata(staging, {"weight": init}, provenance)
        _write_int4_test_graph(bpi, staging, "model.onnx", init, int8=kv_scales is not None)
        return {}, [], {}

    def fake_embedding(st, staging):
        init = _write_int4_test_data(bpi, staging, "embedding.onnx", b"new embedding")
        _write_int4_test_graph(bpi, staging, "embedding.onnx", init)

    def fake_calibrate(*, out_json, **kwargs):
        Path(out_json).write_text("{}", encoding="utf-8")

    calibration_module = ModuleType("kv_cache_calibration")
    calibration_module.calibrate_kv_scales = fake_calibrate
    monkeypatch.setitem(sys.modules, "onnxruntime_genai.models.quantization.kv_cache_calibration", calibration_module)
    monkeypatch.setattr(bpi, "torch", SimpleNamespace(device=lambda name: name, cuda=SimpleNamespace(empty_cache=lambda: None)))
    monkeypatch.setattr(bpi, "verify_gpu_prepacker_once", lambda device: None)
    monkeypatch.setattr(bpi, "SafetensorsMmap", lambda path: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(bpi, "build_cpu_embedding_onnx", fake_embedding)
    monkeypatch.setattr(bpi, "build_target_int4_onnx", fake_build_target)
    monkeypatch.setattr(bpi, "make_int4_genai_config", _int4_test_config)
    monkeypatch.setattr(bpi, "setup_windows_dlls", lambda *args: None)

    bpi.export_int4_int8kv_package(hf, out, ort_lib_dir="", plugin_dll="", cached_pkg_dir=cache)
    assert tokenizer_dirs == [cache, cache]
    assert (out / "tokenizer.json").read_bytes() == (cache / "tokenizer.json").read_bytes()
    # The published directory is not the 0o700 mode of a TemporaryDirectory.
    assert out.stat().st_mode == out_mode
    assert not list(tmp_path.glob(".package.*"))


@pytest.mark.parametrize("graph_only", [False, True])
def test_int4_weight_import_overwrites_existing_index_with_matching_offsets(tmp_path, graph_only):
    bpi = _load_tool_module("inkling2_bpi_weight_import", "build_package_int4.py")
    source, staging = tmp_path / "source", tmp_path / "staging"
    source.mkdir()
    staging.mkdir()
    stale_init = _write_int4_test_data(bpi, staging, "model.onnx", b"old weight data")
    bpi.write_target_weight_metadata(staging, {"weight": stale_init}, {"checkpoint_fingerprint": "old"})
    (source / "model.onnx.data").write_bytes(b"new weight data")
    new_init = bpi.make_ext_init("weight", "model.onnx.data", 4, 1, bpi.TensorProto.UINT8, [1])
    provenance = {"checkpoint_fingerprint": "new"}
    if graph_only:
        _write_int4_test_graph(bpi, source, "model.onnx", new_init)
    else:
        bpi.write_target_weight_metadata(source, {"weight": new_init}, provenance)

    bpi.reuse_target_weights(source, staging, provenance)
    assert (staging / "model.onnx.data").read_bytes() == b"new weight data"
    assert bpi.read_weight_index(staging) == [bpi._shared_init_descriptor(new_init)]
    assert bpi.read_provenance(staging, bpi.WEIGHTS_PROVENANCE_FILE, "weights_provenance") == provenance


@pytest.mark.parametrize("asset", ["tokenizer.json", "chat_template.jinja"])
def test_int4_gptq_tokenizer_and_template_changes_invalidate_weight_reuse(tmp_path, asset):
    bpi = _load_tool_module("inkling2_bpi_gptq_tokenizer", "build_package_int4.py")
    (tmp_path / asset).write_text("before", encoding="utf-8")

    def provenance(method):
        return bpi.weights_provenance(
            "checkpoint", moe_quant="int4", quant_method=method, gptq_seqs=64, gptq_seq_len=256,
            gptq_tokenizer_hash=bpi.tokenizer_fingerprint(tmp_path),
        )

    before_mse = provenance("mse")
    bpi.write_provenance(tmp_path, bpi.WEIGHTS_PROVENANCE_FILE, provenance("gptq"))
    assert bpi.reusable_weights_provenance(tmp_path, provenance("gptq")) is not None
    (tmp_path / asset).write_text("after", encoding="utf-8")
    assert bpi.reusable_weights_provenance(tmp_path, provenance("gptq")) is None
    assert provenance("mse") == before_mse


def test_dflash2_export_publishes_target_and_drafter_transactionally(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("torch")
    safetensors_stub = ModuleType("safetensors")
    safetensors_stub.safe_open = None
    monkeypatch.setitem(sys.modules, "safetensors", safetensors_stub)
    tool = _load_tool_module("inkling2_gguf_dflash2_transaction", "build_package_gguf_dflash2.py")
    out = tmp_path / "package"
    out.mkdir()
    (out / "package_manifest.json").write_text('{"format": "inkling2_gguf_dflash2"}', encoding="utf-8")
    (out / "model.onnx").write_bytes(b"old target")
    (out / "dflash2.onnx").write_bytes(b"old drafter")
    hf = tmp_path / "hf"
    draft = tmp_path / "draft"
    hf.mkdir()
    draft.mkdir()
    args = SimpleNamespace(
        output=out, gguf=tmp_path / "target.gguf", base_hf_dir=hf, dflash2_dir=draft,
        kv_scales=tmp_path / "scales.json", expert_profile=None,
    )
    args.gguf.write_bytes(b"gguf")
    args.kv_scales.write_text("{}", encoding="utf-8")
    writes = []

    def contents(options, staging):
        writes.append(staging)
        (staging / "model.onnx").write_bytes(b"new target")
        if fail:
            raise RuntimeError("drafter failed")
        (staging / "dflash2.onnx").write_bytes(b"new drafter")
        (staging / "package_manifest.json").write_text('{"variant": "inkling2_gguf_dflash2"}', encoding="utf-8")

    monkeypatch.setattr(tool, "_export_contents", contents)
    for input_path in (args.gguf, hf, draft, args.kv_scales):
        original = args.output
        args.output = input_path if input_path.is_dir() else input_path.parent
        with pytest.raises(ValueError, match="contains input"):
            tool.export_package(args)
        args.output = original
    assert not writes
    fail = True
    with pytest.raises(RuntimeError, match="drafter failed"):
        tool.export_package(args)
    assert (out / "model.onnx").read_bytes() == b"old target"
    assert (out / "dflash2.onnx").read_bytes() == b"old drafter"
    assert not writes[-1].exists()
    fail = False
    assert tool.export_package(args) == out.resolve()
    assert (out / "model.onnx").read_bytes() == b"new target"
    assert (out / "dflash2.onnx").read_bytes() == b"new drafter"
    assert not writes[-1].exists()


def test_dflash2_rejects_same_width_permuted_target_taps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    torch_stub = ModuleType("torch")
    torch_stub.__path__ = []
    torch_nn_stub = ModuleType("torch.nn")
    torch_nn_functional_stub = ModuleType("torch.nn.functional")
    safetensors_stub = ModuleType("safetensors")
    torch_nn_stub.functional = torch_nn_functional_stub
    torch_stub.nn = torch_nn_stub
    safetensors_stub.safe_open = None
    draft = tmp_path / "draft"
    draft.mkdir()

    def write_config(target_layer_ids):
        config = {
            "hidden_size": 8,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "intermediate_size": 16,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 10000.0},
            "dflash_config": {
                "block_size": 8,
                "conv_kernel_size": 2,
                "conv_group_size": 8,
                "selector_rank": 4,
                "selector_top_k": 4,
                "mask_token_id": 1,
                "target_layer_ids": target_layer_ids,
            },
        }
        (draft / "config.json").write_text(json.dumps(config), encoding="utf-8")

    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "torch", torch_stub)
        patch.setitem(sys.modules, "torch.nn", torch_nn_stub)
        patch.setitem(sys.modules, "torch.nn.functional", torch_nn_functional_stub)
        patch.setitem(sys.modules, "safetensors", safetensors_stub)
        common = _load_tool_module("inkling2_dflash2_common_taps", "dflash2_package_common.py")
        assert list(common.TARGET_AUX_TAP_LAYER_IDS) == [5, 23, 41, 48]
        common.validate_target_layer_ids([5, 23, 41, 48])
        # Same width as the target's aux output, but the taps are read from the wrong layers.
        write_config([23, 5, 41, 48])
        with pytest.raises(ValueError, match="do not match the ordered taps"):
            common.build_dflash2_onnx(draft, {}, None, None, 16, tmp_path / "out", None)
        with pytest.raises(ValueError, match="do not match the ordered taps"):
            common.validate_target_layer_ids([5, 23, 41, 47])
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(("drafted", "actual"), [([7, 9, 3], "9"), ([7], "<end>")])
def test_dflash2_parity_reports_first_different_token(drafted, actual):
    tool = _load_tool_module("inkling2_validate_and_bench_parity", "validate_and_bench.py")
    tool.check_greedy_parity("model_int8kv.onnx", [7, 8, 3], [7, 8, 3])
    with pytest.raises(RuntimeError, match=rf"model_int8kv\.onnx: first mismatch at generated token 2: 8 vs {actual}"):
        tool.check_greedy_parity("model_int8kv.onnx", [7, 8, 3], drafted)


def _fake_dflash2_parity(tmp_path, monkeypatch, generate):
    tool = _load_tool_module("inkling2_validate_and_bench_base_parity", "validate_and_bench.py")
    (tmp_path / "genai_config.json").write_text(json.dumps({
        "model": {"decoder": {"filename": "base.onnx"}},
        "runtime_profiles": [
            {"id": "none", "overlay": {"model": {"decoder": {"filename": "profile.onnx"}}}},
            {"id": "shared-decoder", "overlay": {"model": {"decoder": {"session_options": {"enable_cuda_graph": "1"}}}}},
        ],
    }), encoding="utf-8")
    runs = []

    class Config:
        def __init__(self, path):
            doc = json.loads((Path(path) / "genai_config.json").read_text(encoding="utf-8"))
            self.decoder = doc["model"]["decoder"]["filename"]
            self.profile_id = None
            for profile in doc.get("runtime_profiles", []):
                if profile["id"] == os.environ["ORTGENAI_ENABLE_RUNTIME_PROFILE"]:
                    self.profile_id = profile["id"]
                    self.decoder = profile["overlay"]["model"]["decoder"].get("filename", self.decoder)
            self.speculative = True

        def clear_providers(self):
            pass

        def append_provider(self, _provider):
            pass

        def overlay(self, raw):
            if json.loads(raw).get("model", {}).get("dflash2", {}).get("filename") == "":
                self.speculative = False

        def get_speculative_stats(self):
            return {"rounds": int(self.speculative)}

    og = SimpleNamespace(
        Config=Config, Model=lambda config: config, Engine=lambda model: model,
        Tokenizer=lambda _: SimpleNamespace(encode=lambda _: [1, 2]),
    )
    monkeypatch.setitem(sys.modules, "onnxruntime_genai", og)
    monkeypatch.setattr(tool, "clear_cuda_last_error", lambda: None)
    monkeypatch.setattr(tool, "_validate_spec_run", lambda *_: None)

    def run(engine, _og, prompt, _generate, use_spec):
        runs.append((engine.profile_id, engine.decoder, engine.speculative, prompt, use_spec))
        return {"generated": generate(engine.profile_id, use_spec)}

    monkeypatch.setattr(tool, "run_engine_single", run)
    return tool, runs


def test_dflash2_parity_tests_base_and_profiles_sharing_a_decoder(tmp_path, monkeypatch, capsys):
    tool, runs = _fake_dflash2_parity(tmp_path, monkeypatch, lambda *_: [7, 8, 9])
    monkeypatch.setenv("ORTGENAI_ENABLE_RUNTIME_PROFILE", "previous")
    args = SimpleNamespace(generate=2, plugin="", model=tmp_path, prompt="sample")
    with pytest.raises(ValueError, match="at least three generated tokens"):
        tool.cmd_dflash2_parity(args)
    args.generate = 3
    tool.cmd_dflash2_parity(args)
    assert runs == [
        (None, "base.onnx", False, [1, 2], False),
        (None, "base.onnx", True, [1, 2], True),
        ("none", "profile.onnx", False, [1, 2], False),
        ("none", "profile.onnx", True, [1, 2], True),
        ("shared-decoder", "base.onnx", False, [1, 2], False),
        ("shared-decoder", "base.onnx", True, [1, 2], True),
    ]
    output = capsys.readouterr().out
    assert "PASS profile 'shared-decoder' (base.onnx)" in output
    assert "3 tested, 3 passed, 0 failed, 0 skipped" in output
    assert os.environ["ORTGENAI_ENABLE_RUNTIME_PROFILE"] == "previous"


def test_dflash2_parity_reports_mismatch_and_keeps_testing(tmp_path, monkeypatch, capsys):
    def generate(profile_id, use_spec):
        return [7, 4, 9] if profile_id is None and use_spec else [7, 8, 9]

    tool, _ = _fake_dflash2_parity(tmp_path, monkeypatch, generate)
    monkeypatch.delenv("ORTGENAI_ENABLE_RUNTIME_PROFILE", raising=False)
    args = SimpleNamespace(generate=3, plugin="", model=tmp_path, prompt="sample")
    with pytest.raises(SystemExit) as exc:
        tool.cmd_dflash2_parity(args)
    assert exc.value.code == 1
    output = capsys.readouterr().out
    assert "FAIL base (base.onnx): DFlash2 vs. target-only: first mismatch at generated token 2: 8 vs 4" in output
    assert "PASS profile 'none' (profile.onnx)" in output
    assert "PASS profile 'shared-decoder' (base.onnx)" in output
    assert "3 tested, 2 passed, 1 failed, 0 skipped" in output
    assert "ORTGENAI_ENABLE_RUNTIME_PROFILE" not in os.environ


@pytest.mark.parametrize("generated", [[], [7]])
def test_dflash2_parity_reports_a_short_target_only_generation(tmp_path, monkeypatch, capsys, generated):
    tool, runs = _fake_dflash2_parity(tmp_path, monkeypatch, lambda *_: generated)
    args = SimpleNamespace(generate=3, plugin="", model=tmp_path, prompt="sample")
    with pytest.raises(SystemExit) as exc:
        tool.cmd_dflash2_parity(args)
    assert exc.value.code == 1
    assert "FAIL base (base.onnx): target-only generation hit EOS or the turn limit" in capsys.readouterr().out
    assert len(runs) == 3
    assert all(not use_spec for *_, use_spec in runs)


def test_evaluate_kv_packages_protocol_profile_and_bench_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ekp = _load_tool_module("inkling2_evaluate_kv_packages", "evaluate_kv_packages.py")
    vb = _load_tool_module("inkling2_validate_and_bench_kv", "validate_and_bench.py")

    # 1. Native library discovery includes Linux (.so/.so.*) and macOS (.dylib) as well as Windows.
    rt = tmp_path / "runtime"
    (rt / "onnxruntime" / "capi").mkdir(parents=True)
    (rt / "onnxruntime_genai").mkdir(parents=True)
    ort_so = rt / "onnxruntime" / "capi" / "libonnxruntime.so.1.24"
    genai_dylib = rt / "onnxruntime_genai" / "libonnxruntime-genai.dylib"
    ort_so.write_bytes(b"ort-v1")
    genai_dylib.write_bytes(b"genai-v1")
    bins_v1 = ekp.collect_runtime_binaries(rt)
    assert set(bins_v1) == {
        "onnxruntime/capi/libonnxruntime.so.1.24",
        "onnxruntime_genai/libonnxruntime-genai.dylib",
    }
    ort_so.write_bytes(b"ort-v2")
    assert ekp.collect_runtime_binaries(rt) != bins_v1

    # 2. Package graph hashes detect ONNX graph replacement even when genai_config.json is unchanged.
    pkg = tmp_path / "pkg_k8v4"
    pkg.mkdir()
    (pkg / "genai_config.json").write_text("{}", encoding="utf-8")
    graph = pkg / "model.onnx"
    graph.write_bytes(b"graph-v1")
    graphs_v1 = ekp.collect_package_graphs({"k8v4": str(pkg)})
    assert set(graphs_v1["k8v4"]) == {"model.onnx"}
    graph.write_bytes(b"graph-v2")
    assert ekp.collect_package_graphs({"k8v4": str(pkg)}) != graphs_v1

    # 3. Validator rejects drafter failures, disables, fallbacks, and silent zero-round speculation.
    ok_res = {
        "generated": [1, 2, 3],
        "spec": {
            "rounds": 2,
            "draft_tokens_evaluated": 4,
            "dflash2_failures": 0,
            "dflash2_disables": 0,
            "standard_fallback_steps": 0,
        },
    }
    assert vb._validate_spec_run("bench warmup", ok_res, ok_res["spec"])["drafter_failures_or_fallbacks"] == 0
    with pytest.raises(RuntimeError, match="failed or fell back"):
        vb._validate_spec_run(
            "bench warmup",
            {"generated": [1, 2], "spec": {"rounds": 1, "draft_tokens_evaluated": 1, "dflash2_disables": 1}},
        )
    with pytest.raises(RuntimeError, match="cumulative failures or disablement"):
        vb._validate_spec_run("bench measurement", ok_res, {"dflash2_disables": 1})
    with pytest.raises(RuntimeError, match="no speculative rounds"):
        vb._validate_spec_run(
            "bench measurement", {"generated": [1, 2, 3], "spec": {"rounds": 0, "draft_tokens_evaluated": 0}}
        )

    # 4. Bench validation in evaluate_kv_packages rejects fallback/missing counters and accepts clean output.
    good_bench_rec = {
        "generated_tokens": 128,
        "steps": 40,
        "acceptance_rate": 0.65,
        "dflash2_failures": 0,
        "dflash2_disables": 0,
        "standard_fallback_steps": 0,
        "drafter_failures_or_fallbacks": 0,
        "cumulative_drafter_failures_or_fallbacks": 0,
    }
    ekp.validate_bench_results([good_bench_rec], [512], tmp_path / "bench.json")
    with pytest.raises(RuntimeError, match="Speculative failures/fallbacks"):
        ekp.validate_bench_results([{**good_bench_rec, "dflash2_disables": 1}], [512], tmp_path / "bench.json")
    with pytest.raises(RuntimeError, match="missing speculative counter"):
        ekp.validate_bench_results(
            [{"generated_tokens": 128, "steps": 40, "acceptance_rate": 0.5}], [512], tmp_path / "bench.json"
        )

    # 5. evaluate_kv_packages sets ORTGENAI_ENABLE_RUNTIME_PROFILE=none and writes package_graphs_sha256.
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text("{}\n", encoding="utf-8")
    validator = tmp_path / "validator.py"
    validator.write_text("# stub\n", encoding="utf-8")
    packages_json = tmp_path / "packages.json"
    packages_json.write_text(json.dumps({"k8v4": str(pkg)}), encoding="utf-8")
    out_dir = tmp_path / "out"
    captured_env: dict[str, str] = {}

    def fake_run_logged(command, log, env):
        captured_env.update(env)
        out_file = Path(command[command.index("--out") + 1])
        out_file.write_text(json.dumps([good_bench_rec]), encoding="utf-8")
        return {"process_wall_seconds": 0.1, "peak_system_vram_mib_sampled_1s": 100}

    monkeypatch.setattr(ekp, "run_logged", fake_run_logged)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_kv_packages.py",
            "--packages",
            str(packages_json),
            "--runtime",
            str(rt),
            "--validator",
            str(validator),
            "--prompts",
            str(prompts),
            "--out",
            str(out_dir),
            "--phase",
            "bench",
            "--contexts",
            "512",
        ],
    )
    ekp.main()
    assert captured_env["ORTGENAI_ENABLE_RUNTIME_PROFILE"] == "none"
    proto = json.loads((out_dir / "protocol.json").read_text(encoding="utf-8"))
    assert "package_graphs_sha256" in proto
    assert "k8v4" in proto["package_graphs_sha256"]
    assert "onnxruntime/capi/libonnxruntime.so.1.24" in proto["binaries_sha256"]


def _write_kv_eval_source(root: Path) -> Path:
    source = root / "pkg"
    source.mkdir(parents=True)
    offload = {"session.moe.offload.mode": "auto"}
    config = {
        "model": {"decoder": {"filename": "model_int8kv.onnx", "session_options": {}}},
        "runtime_profiles": [
            {
                "id": "gpu-24g-256k-int8kv-offload",
                "overlay": {"model": {"decoder": {"session_options": offload}}},
            }
        ],
    }
    (source / "genai_config.json").write_text(json.dumps(config), encoding="utf-8")
    (source / "model.onnx").write_bytes(b"fp16 graph")
    (source / "model_int8kv.onnx").write_bytes(b"int8 graph")
    return source


def _install_variant_tool(monkeypatch: pytest.MonkeyPatch, tool) -> None:
    module = ModuleType("onnxruntime.tools.kv_cache_format_variant")
    module.make_kv_cache_format_variant = tool
    tools = ModuleType("onnxruntime.tools")
    tools.kv_cache_format_variant = module
    package = ModuleType("onnxruntime")
    package.tools = tools
    for name, value in (
        ("onnxruntime", package),
        ("onnxruntime.tools", tools),
        ("onnxruntime.tools.kv_cache_format_variant", module),
    ):
        monkeypatch.setitem(sys.modules, name, value)


def test_kv_eval_packages_fail_before_creating_directories(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    kv = _load_tool_module("inkling2_kv_eval_preflight", "build_kv_eval_packages.py")
    source = _write_kv_eval_source(tmp_path)
    out = tmp_path / "out"

    monkeypatch.setitem(sys.modules, "onnxruntime.tools.kv_cache_format_variant", None)
    with pytest.raises(RuntimeError, match=r"not available .*048b64ed7f13"):
        kv.build_packages(source, out)
    assert not out.exists()

    def without_model_path(model, kv_format=None, layer_formats=None, strict=True, target_providers=None):
        raise AssertionError("an incompatible tool must not run")

    _install_variant_tool(monkeypatch, without_model_path)
    with pytest.raises(RuntimeError, match="does not accept model_path"):
        kv.build_packages(source, out)
    assert not out.exists()

    def rejects_k8v4(model, kv_format=None, *, model_path=None):
        if kv_format == "k8v4":
            raise RuntimeError("cannot apply k8v4")
        return b"variant"

    _install_variant_tool(monkeypatch, rejects_k8v4)
    with pytest.raises(RuntimeError, match="cannot apply k8v4"):
        kv.build_packages(source, out)
    assert not out.exists()

    # A failure while writing packages removes the ones this run created, so the same command can be retried.
    _install_variant_tool(monkeypatch, lambda model, kv_format=None, *, model_path=None: b"variant")
    with monkeypatch.context() as patch:
        write_package = kv.write_package

        def fail_on_bf16(source, destination, variant, *args):
            write_package(source, destination, variant, *args)
            if variant == "bf16":
                raise OSError("disk full")

        patch.setattr(kv, "write_package", fail_on_bf16)
        with pytest.raises(OSError, match="disk full"):
            kv.build_packages(source, out, ("fp16", "bf16"))
    assert list(out.iterdir()) == []
    assert (source / "model.onnx").read_bytes() == b"fp16 graph"
    assert set(kv.build_packages(source, out)) == set(kv.VARIANTS)


def test_kv_eval_manifest_hashes_the_selected_graph(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    kv = _load_tool_module("inkling2_kv_eval_manifest", "build_kv_eval_packages.py")
    source = _write_kv_eval_source(tmp_path)

    def tool(model, kv_format=None, *, model_path=None):
        assert model_path == str(source / "model.onnx")
        return None if kv_format == "bf16" else model + b" " + kv_format.encode()

    _install_variant_tool(monkeypatch, tool)
    packages = kv.build_packages(source, tmp_path / "out", ("fp16", "int8", "bf16", "k8v4"))
    expected = {
        "fp16": ("model.onnx", b"fp16 graph", "exported graph", False),
        "int8": ("model_int8kv.onnx", b"int8 graph", "exported graph", False),
        "bf16": ("model.onnx", b"fp16 graph", "source graph (the format leaves it unchanged)", True),
        "k8v4": ("model_k8v4.onnx", b"fp16 graph k8v4", "graph variant", False),
    }
    for variant, (filename, graph, selection, unchanged) in expected.items():
        package = Path(packages[variant])
        manifest = json.loads((package / "package_manifest.json").read_text(encoding="utf-8"))
        config = json.loads((package / "genai_config.json").read_text(encoding="utf-8"))
        assert config["model"]["decoder"]["filename"] == manifest["target_graph"] == filename
        assert (package / filename).read_bytes() == graph
        assert manifest["target_graph_sha256"] == hashlib.sha256(graph).hexdigest()
        assert manifest["target_format_selection"] == selection
        assert manifest["source_graph_unchanged"] is unchanged


def test_kv_eval_packages_with_the_installed_variant_tool(tmp_path: Path):
    pytest.importorskip("onnxruntime.tools.kv_cache_format_variant")
    onnx = pytest.importorskip("onnx")
    kv = _load_tool_module("inkling2_kv_eval_real_tool", "build_kv_eval_packages.py")
    source = _write_kv_eval_source(tmp_path)
    helper, fp16, int32 = onnx.helper, onnx.TensorProto.FLOAT16, onnx.TensorProto.INT32
    cache = ["blocks", 16, 2, 64]
    node = helper.make_node(
        "PagedAttention",
        ["q", "k", "v", "past_key_values.0.key", "past_key_values.0.value", "seqlens", "past_lens", "block_table"],
        ["y", "present.0.key", "present.0.value"],
        domain="com.microsoft",
        num_heads=2,
        kv_num_heads=2,
    )
    graph = helper.make_graph(
        [node],
        "paged",
        [helper.make_tensor_value_info(name, fp16, ["tokens", 128]) for name in ("q", "k", "v")]
        + [helper.make_tensor_value_info(f"past_key_values.0.{side}", fp16, cache) for side in ("key", "value")]
        + [
            helper.make_tensor_value_info("seqlens", int32, ["batch"]),
            helper.make_tensor_value_info("past_lens", int32, ["batch"]),
            helper.make_tensor_value_info("block_table", int32, ["batch", "max_blocks"]),
        ],
        [helper.make_tensor_value_info("y", fp16, ["tokens", 128])]
        + [helper.make_tensor_value_info(f"present.0.{side}", fp16, cache) for side in ("key", "value")],
    )
    opsets = [helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
    onnx.save(helper.make_model(graph, opset_imports=opsets, ir_version=10), source / "model.onnx")

    packages = kv.build_packages(source, tmp_path / "out", ("k8v4",))
    variant = onnx.load(Path(packages["k8v4"]) / "model_k8v4.onnx")
    inputs = {value.name: value.type.tensor_type.elem_type for value in variant.graph.input}
    assert inputs["past_key_values.0.key"] == onnx.TensorProto.FLOAT8E4M3FN
    assert "past_key_values.0.key_side" in inputs
    attributes = {attribute.name for attribute in variant.graph.node[0].attribute}
    assert {"k_cache_format", "v_cache_format"} <= attributes
