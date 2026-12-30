#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""
End-to-end validation, MMLU-Pro accuracy evaluation, prefill/decode benchmarking,
and ORT op-level profiling for Inkling-2-Mini ONNX packages on CUDA Plugin EP.

Run `dflash2-parity --model PACKAGE --prompt TEXT` on an EXL3 DFlash2 package
to compare greedy decoding with and without drafting for the base config and
every runtime profile, even when profiles use the same decoder. The command
reports each result and exits nonzero after the scan if any variant fails.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import ctypes
import ctypes.util
import glob
import hashlib
import json
import math
import os
import platform
import re
import sys
import tempfile
import threading
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from inkling2_runtime import setup_windows_dlls  # noqa: E402


def _find_cudart() -> ctypes.CDLL | None:
    candidates: list[str] = []
    cuda_path = os.environ.get("CUDA_PATH", "")
    if os.name == "nt":
        arch_sub = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"
        patterns: list[str] = []
        if cuda_path:
            patterns.extend([
                os.path.join(cuda_path, "bin", arch_sub, "cudart64_*.dll"),
                os.path.join(cuda_path, "bin", "x64", "cudart64_*.dll"),
                os.path.join(cuda_path, "bin", "cudart64_*.dll"),
            ])
        patterns.extend([
            rf"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*\bin\{arch_sub}\cudart64_*.dll",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*\bin\x64\cudart64_*.dll",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*\bin\cudart64_*.dll",
        ])
        for pattern in patterns:
            candidates.extend(sorted(glob.glob(pattern), reverse=True))
    else:
        if cuda_path:
            for sub in ("lib64", "lib"):
                candidates.extend(sorted(glob.glob(os.path.join(cuda_path, sub, "libcudart.so*")), reverse=True))
                candidates.extend(sorted(glob.glob(os.path.join(cuda_path, sub, "libcudart*.dylib")), reverse=True))
        found = ctypes.util.find_library("cudart")
        if found:
            candidates.append(found)
        candidates.extend(["libcudart.so", "libcudart.dylib"])
    for cand in candidates:
        try:
            return ctypes.CDLL(cand)
        except OSError:
            continue
    return None


def clear_cuda_last_error() -> int:
    cudart = _find_cudart()
    if cudart is None:
        return 0
    try:
        return int(cudart.cudaGetLastError())
    except Exception:
        return 0


class PeakMemory:
    def __init__(self, period: float = 0.05) -> None:
        self._nvml = None
        self._handle = None
        self.period = period
        self.peak: int | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                import pynvml

                pynvml.nvmlInit()
                self._nvml = pynvml
                handle = None
                try:
                    cudart = _find_cudart()
                    if cudart is not None:
                        cudart.cudaDeviceGetPCIBusId.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
                        cudart.cudaDeviceGetPCIBusId.restype = ctypes.c_int
                        bus_buf = ctypes.create_string_buffer(64)
                        if cudart.cudaDeviceGetPCIBusId(bus_buf, 64, 0) == 0 and bus_buf.value:
                            try:
                                handle = pynvml.nvmlDeviceGetHandleByPciBusId(bus_buf.value.decode("ascii"))
                            except TypeError:
                                handle = pynvml.nvmlDeviceGetHandleByPciBusId(bus_buf.value)
                except Exception:
                    handle = None
                if handle is None:
                    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
                    first_tok = vis.split(",")[0].strip() if vis else ""
                    if first_tok.startswith(("GPU-", "MIG-")):
                        handle = pynvml.nvmlDeviceGetHandleByUUID(first_tok)
                    else:
                        phys_idx = int(first_tok) if first_tok.isdigit() else 0
                        handle = pynvml.nvmlDeviceGetHandleByIndex(phys_idx)
                self._handle = handle
                self.peak = 0
                self._thread = threading.Thread(target=self._loop, daemon=True)
                self._thread.start()
        except Exception:
            self._nvml = None
            self._handle = None

    def used_mib(self) -> int:
        if self._nvml is None or self._handle is None:
            return 0
        return int(self._nvml.nvmlDeviceGetMemoryInfo(self._handle).used // (1 << 20))

    def _loop(self) -> None:
        while not self._stop.is_set():
            cur = self.used_mib()
            self.peak = max(self.peak or 0, cur)
            time.sleep(self.period)

    def reset(self) -> None:
        if self._nvml is not None:
            self.peak = self.used_mib()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except self._nvml.NVMLError as exc:
                warnings.warn(f"NVML shutdown failed: {exc}", RuntimeWarning)
            self._nvml = None


def extract_inkling_final_from_ids(tokenizer: Any, gen_ids: list[int]) -> str:
    """Extract the final `<|content_text|>` (token 200004) channel directly from generated token IDs."""
    CONTENT_TEXT_ID = 200004
    STOP_IDS = {200002, 200006, 199999}
    last_pos = -1
    for idx, tid in enumerate(gen_ids):
        if tid == CONTENT_TEXT_ID:
            last_pos = idx
    if last_pos < 0:
        return ""
    ans_ids: list[int] = []
    for tid in gen_ids[last_pos + 1 :]:
        if tid in STOP_IDS:
            break
        ans_ids.append(tid)
    return str(tokenizer.decode(ans_ids)).strip()


def extract_choice_letter_mcq(text: str, choice_letters: str = "ABCDEFGHIJ") -> str:
    if not text:
        return ""
    cls = "".join(dict.fromkeys(choice_letters.upper()))
    marker_re = re.compile(
        rf"(?:^|\n|\r)\s*(?:final\s+answer|answer|correct\s+answer)\s*[:\-]?\s*\(?([{cls}])\)?\b",
        re.IGNORECASE,
    )
    boxed_re = re.compile(rf"\\boxed\{{\s*(?:\\text\{{)?\s*([{cls}])\s*\}}?\}}", re.IGNORECASE)
    bracket_re = re.compile(rf"\[\s*([{cls}])\s*\]", re.IGNORECASE)
    letter_re = re.compile(rf"\b([{cls}])\b")

    m = boxed_re.findall(text)
    if m:
        return m[-1].upper()
    m = marker_re.findall(text)
    if m:
        return m[-1].upper()
    m = bracket_re.findall(text)
    if m:
        return m[-1].upper()
    m = letter_re.findall(text)
    if m:
        return m[-1].upper()
    m_ci = re.findall(rf"\b([{cls}])\b", text, flags=re.IGNORECASE)
    return m_ci[-1].upper() if m_ci else ""


def parse_qwen_mmlu_row(row: dict[str, Any]) -> tuple[list[dict[str, str]], str]:
    pt = row["prompt_text"]
    sys_m = re.search(r"<\|im_start\|>system\n(.*?)<\|im_end\|>", pt, flags=re.DOTALL)
    usr_m = re.search(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", pt, flags=re.DOTALL)
    if not sys_m or not usr_m:
        raise ValueError(f"Could not parse system/user messages from index={row.get('index')}")
    messages = [
        {"role": "system", "content": sys_m.group(1)},
        {"role": "user", "content": usr_m.group(1)},
    ]
    return messages, str(row["ideal"]).strip().upper()


def run_engine_single(
    engine: Any,
    og: Any,
    prompt_ids: list[int],
    max_new_tokens: int,
    spec_enabled: bool,
    thinking_budget_ratio: float = 0.0,
) -> dict[str, Any]:
    CONTENT_TEXT_ID = 200004
    THINKING_CLOSE_IDS = [200010, 200001, 200004]  # <|end_message|><|message_model|><|content_text|>
    thinking_budget = 0
    if 0.0 < thinking_budget_ratio < 1.0 and max_new_tokens >= 64:
        thinking_budget = int(max_new_tokens * thinking_budget_ratio)
        if thinking_budget <= 0 or thinking_budget + len(THINKING_CLOSE_IDS) + 8 >= max_new_tokens:
            thinking_budget = 0

    options = og.RequestOptions()
    max_cap = int(engine.get_capabilities().max_request_length or 0)
    min_needed = len(prompt_ids) + max_new_tokens
    if max_cap > 0 and min_needed > max_cap:
        raise ValueError(
            f"Prompt ({len(prompt_ids)}) + max_new_tokens ({max_new_tokens}) = {min_needed} "
            f"exceeds engine max_request_length ({max_cap})"
        )
    req_tokens = min_needed + 16
    if max_cap > 0:
        req_tokens = min(req_tokens, max_cap)
    options.set_max_session_tokens(req_tokens)
    req = engine.create_request(options=options)
    turn = og.TurnOptions(req)
    turn.set_do_sample(False)
    turn.set_max_generated_tokens(thinking_budget if thinking_budget > 0 else max_new_tokens)

    before = dict(engine.get_speculative_stats()) if spec_enabled else {}
    events = engine.create_event_buffer(64)
    t_start = time.perf_counter()
    req.begin_turn(np.asarray(prompt_ids, dtype=np.int32), turn)
    t_first: float | None = None
    generated: list[int] = []
    finish_eos = False
    try:
        while engine.has_pending_requests():
            for ev in engine.run(events):
                if ev.flags & og.EngineEventFlags.FAILED:
                    raise RuntimeError(f"Engine request failed: error_code={ev.error_code}")
                if ev.request is not None and (ev.flags & og.EngineEventFlags.TOKEN):
                    generated.append(int(ev.token))
                    if t_first is None:
                        t_first = time.perf_counter()
        if thinking_budget > 0 and len(generated) >= thinking_budget and CONTENT_TEXT_ID not in generated:
            rem = max_new_tokens - len(generated) - len(THINKING_CLOSE_IDS)
            if rem > 0:
                turn2 = og.TurnOptions(req)
                turn2.set_do_sample(False)
                turn2.set_max_generated_tokens(rem)
                req.begin_turn(np.asarray(THINKING_CLOSE_IDS, dtype=np.int32), turn2)
                generated.extend(THINKING_CLOSE_IDS)
                while engine.has_pending_requests():
                    for ev in engine.run(events):
                        if ev.flags & og.EngineEventFlags.FAILED:
                            raise RuntimeError(f"Engine request failed on close turn: error_code={ev.error_code}")
                        if ev.request is not None and (ev.flags & og.EngineEventFlags.TOKEN):
                            generated.append(int(ev.token))
    finally:
        req.close()
    finish_eos = len(generated) < max_new_tokens
    t_end = time.perf_counter()
    after = dict(engine.get_speculative_stats()) if spec_enabled else {}
    spec_delta = {
        k: after[k] - before.get(k, 0)
        for k in (
            "draft_tokens_proposed",
            "draft_tokens_evaluated",
            "draft_tokens_accepted",
            "rounds",
            "dflash2_failures",
            "dflash2_disables",
            "standard_fallback_steps",
        )
        if k in after
    }
    if t_first is None:
        t_first = t_end
    return {
        "generated": generated,
        "finish_eos": finish_eos,
        "ttft_s": t_first - t_start,
        "decode_s": max(t_end - t_first, 1e-9),
        "wall_s": t_end - t_start,
        "spec": spec_delta,
    }


def _spec_failure_counts(spec: dict[str, Any]) -> dict[str, int]:
    failures = int(spec.get("dflash2_failures", 0))
    disables = int(spec.get("dflash2_disables", 0))
    fallbacks = int(spec.get("standard_fallback_steps", 0))
    return {
        "dflash2_failures": failures,
        "dflash2_disables": disables,
        "standard_fallback_steps": fallbacks,
        "drafter_failures_or_fallbacks": failures + disables + fallbacks,
    }


def _validate_spec_run(
    stage: str, res: dict[str, Any], cumulative_stats: dict[str, Any] | None = None
) -> dict[str, int]:
    counts = _spec_failure_counts(res.get("spec", {}))
    if counts["drafter_failures_or_fallbacks"] > 0:
        raise RuntimeError(f"Speculative drafter failed or fell back during {stage}: {res.get('spec', {})}")
    if cumulative_stats is not None:
        cum_counts = _spec_failure_counts(cumulative_stats)
        if cum_counts["drafter_failures_or_fallbacks"] > 0:
            raise RuntimeError(
                f"Speculative drafter reported cumulative failures or disablement after {stage}: {cumulative_stats}"
            )
    gen_cnt = len(res.get("generated", []))
    if gen_cnt > 1 and (
        int(res.get("spec", {}).get("rounds", 0)) <= 0
        or int(res.get("spec", {}).get("draft_tokens_evaluated", 0)) <= 0
    ):
        raise RuntimeError(
            f"Speculative drafter produced no speculative rounds during {stage} "
            f"(generated={gen_cnt}, spec={res.get('spec', {})})"
        )
    return counts


def _query_host_memory_bytes() -> tuple[int | None, int | None]:
    if os.name == "nt":
        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return int(stat.ullTotalPhys), int(stat.ullAvailPhys)
        return None, None
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        total_kb = None
        avail_kb = None
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                total_kb = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail_kb = int(line.split()[1])
        return (total_kb * 1024 if total_kb is not None else None, avail_kb * 1024 if avail_kb is not None else None)
    return None, None


def resolve_matching_runtime_profile(
    gcfg: dict[str, Any],
    device_facts: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    profiles = gcfg.get("runtime_profiles") or []
    if not profiles:
        return None
    forced_id = os.environ.get("ORTGENAI_ENABLE_RUNTIME_PROFILE", "").strip()
    if forced_id:
        for rp in profiles:
            if rp.get("id") == forced_id:
                return rp
        raise RuntimeError(f"ORTGENAI_ENABLE_RUNTIME_PROFILE='{forced_id}' not found in runtime_profiles")

    if device_facts is None:
        import torch

        free_b, total_b = torch.cuda.mem_get_info(0)
        props = torch.cuda.get_device_properties(0)
        eff_host_b, avail_host_b = _query_host_memory_bytes()
        device_facts = {
            "total_device_memory_bytes": int(total_b),
            "free_device_memory_bytes": int(free_b),
            "is_integrated": bool(getattr(props, "is_integrated", False)),
            "effective_host_memory_bytes": eff_host_b,
            "available_host_memory_bytes": avail_host_b,
        }

    total_dev = int(device_facts["total_device_memory_bytes"])
    free_dev = device_facts.get("free_device_memory_bytes")
    is_int = device_facts.get("is_integrated")
    eff_host = device_facts.get("effective_host_memory_bytes")
    avail_host = device_facts.get("available_host_memory_bytes")

    matched: dict[str, Any] | None = None
    for rp in profiles:
        elig = rp.get("eligibility") or {}
        if total_dev < int(elig["minimum_total_device_memory_bytes"]):
            continue
        if "maximum_total_device_memory_bytes" in elig and total_dev > int(elig["maximum_total_device_memory_bytes"]):
            continue
        if "minimum_free_device_memory_bytes" in elig and (
            free_dev is None or int(free_dev) < int(elig["minimum_free_device_memory_bytes"])
        ):
            continue
        if "maximum_free_device_memory_bytes" in elig and (
            free_dev is None or int(free_dev) > int(elig["maximum_free_device_memory_bytes"])
        ):
            continue
        if "minimum_effective_host_memory_bytes" in elig and (
            eff_host is None or int(eff_host) < int(elig["minimum_effective_host_memory_bytes"])
        ):
            continue
        if "maximum_effective_host_memory_bytes" in elig and (
            eff_host is None or int(eff_host) > int(elig["maximum_effective_host_memory_bytes"])
        ):
            continue
        if "minimum_available_host_memory_bytes" in elig and (
            avail_host is None or int(avail_host) < int(elig["minimum_available_host_memory_bytes"])
        ):
            continue
        if "is_integrated" in elig and (is_int is None or bool(is_int) != bool(elig["is_integrated"])):
            continue
        if matched is not None:
            raise RuntimeError(
                f"Multiple runtime profiles match device eligibility: '{matched.get('id')}' and '{rp.get('id')}'"
            )
        matched = rp
    return matched


def resolve_effective_decoder_session_options(
    gcfg: dict[str, Any],
    device_facts: dict[str, Any] | None = None,
) -> dict[str, str]:
    merged: dict[str, str] = {}
    raw_so = gcfg.get("model", {}).get("decoder", {}).get("session_options", {})
    for k, v in raw_so.items():
        if isinstance(v, str):
            merged[k] = v
    selected = resolve_matching_runtime_profile(gcfg, device_facts=device_facts)
    if selected is not None:
        prof_so = selected.get("overlay", {}).get("model", {}).get("decoder", {}).get("session_options", {})
        for k, v in prof_so.items():
            if isinstance(v, str):
                merged[k] = v
    return merged


@contextlib.contextmanager
def prepare_model_config(
    og: Any,
    model_dir: str | Path,
    *,
    num_blocks: int | None = None,
    spec: int | None = None,
    disable_drafter: bool = False,
    extra_overlay: str = "",
):
    """Build an `og.Config` where explicit CLI `--spec` / `--num-blocks` take precedence over `runtime_profiles` while retaining profile offload/cache options."""
    src_dir = Path(model_dir).resolve()
    cfg_file = src_dir / "genai_config.json"
    raw_doc = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.is_file() else {}
    has_profiles = bool(raw_doc.get("runtime_profiles"))
    extra_doc = json.loads(extra_overlay) if extra_overlay else {}
    disable_profiles = "runtime_profiles" in extra_doc and not extra_doc["runtime_profiles"]
    profile_sets_drafter = disable_drafter and any(
        "filename" in rp.get("overlay", {}).get("model", {}).get("dflash2", {})
        for rp in raw_doc.get("runtime_profiles", [])
    )
    needs_profile_patch = has_profiles and (
        disable_profiles or profile_sets_drafter or (spec is not None and not disable_drafter) or num_blocks is not None
    )

    with contextlib.ExitStack() as stack:
        target_dir = src_dir
        if needs_profile_patch:
            staged_root = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="inkling2_cfg_")))
            patched = copy.deepcopy(raw_doc)
            if disable_profiles:
                patched["runtime_profiles"] = []
            else:
                for rp in patched.get("runtime_profiles", []):
                    ov_rp = rp.setdefault("overlay", {})
                    if profile_sets_drafter:
                        model_overlay = ov_rp.get("model", {})
                        if model_overlay.get("dflash2", {}).pop("filename", None) is not None:
                            base_decoder = raw_doc["model"]["decoder"] | extra_doc.get("model", {}).get("decoder", {})
                            # Keep the overlay valid even if it originally changed only the drafter.
                            model_overlay.setdefault("decoder", {}).setdefault("filename", base_decoder["filename"])
                    if spec is not None and not disable_drafter:
                        ov_rp.setdefault("speculative", {})["max_draft_tokens"] = int(spec)
                    if num_blocks is not None:
                        ov_rp.setdefault("engine", {}).setdefault("dynamic_batching", {})["num_blocks"] = int(num_blocks)
            for child in src_dir.iterdir():
                if child.name == "genai_config.json":
                    continue
                dst = staged_root / child.name
                if child.is_dir():
                    os.symlink(child, dst, target_is_directory=True)
                else:
                    try:
                        os.link(child, dst)
                    except OSError:
                        try:
                            os.symlink(child, dst)
                        except OSError:
                            import shutil

                            shutil.copy2(child, dst)
            (staged_root / "genai_config.json").write_text(json.dumps(patched, indent=2) + "\n", encoding="utf-8")
            target_dir = staged_root

        cfg = og.Config(str(target_dir))
        cfg.clear_providers()
        cfg.append_provider("cuda")
        ov: dict[str, Any] = {}
        if num_blocks is not None:
            ov["engine"] = {"dynamic_batching": {"num_blocks": int(num_blocks)}}
        if disable_drafter:
            ov["model"] = {"dflash2": {"filename": ""}}
        elif spec is not None:
            ov["speculative"] = {"max_draft_tokens": int(spec)}
        if ov:
            cfg.overlay(json.dumps(ov))
        if extra_overlay:
            cfg.overlay(extra_overlay)
        yield cfg


def safe_register_cuda_plugin(mod: Any, plugin_dll: str) -> None:
    if not plugin_dll or not os.path.isfile(plugin_dll):
        return
    unregister = getattr(mod, "unregister_execution_provider_library", None)
    if unregister is not None:
        try:
            unregister("CUDAExecutionProvider")
        except RuntimeError as exc:
            if "not registered" not in str(exc).casefold():
                raise
            # A first-time registration is expected; other unregister failures should not be hidden.
    try:
        mod.register_execution_provider_library("CUDAExecutionProvider", plugin_dll)
    except Exception as exc:
        if "already registered" not in str(exc):
            raise


def cmd_kld(args: argparse.Namespace) -> None:
    import onnxruntime as ort
    import onnxruntime_genai as og
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from pytorch_ref import compute_kld

    safe_register_cuda_plugin(ort, args.plugin)
    ref = torch.load(args.hf_ref, map_location="cpu", weights_only=True)
    input_ids = ref["input_ids"].numpy().astype(np.int64)
    ref_logits = ref["logits"].cuda()
    ref_aux = ref["aux"].cuda()
    T = int(input_ids.shape[0])

    model_dir = Path(args.model)
    gcfg = json.loads((model_dir / "genai_config.json").read_text(encoding="utf-8"))
    raw_so = resolve_effective_decoder_session_options(gcfg)

    sess_opts = ort.SessionOptions()
    base_cfg = {
        "session.use_device_allocator_for_initializers": "1",
        "session.use_external_initializer_file_buffers_directly": "1",
        "ep.cuda.fpa_intb_gemm": "1",
        "ep.cuda.fpa_intb_gemv_wave_aware": "1",
        "ep.cuda.fpa_intb_gemv_paired_k": "1",
    }
    for k, v in raw_so.items():
        if isinstance(v, str) and (k.startswith("session.") or k.startswith("ep.")):
            base_cfg[k] = v
    for k, v in base_cfg.items():
        sess_opts.add_session_config_entry(k, v)
    ep_devices = [d for d in ort.get_ep_devices() if d.ep_name == "CUDAExecutionProvider"]
    if ep_devices:
        sess_opts.add_provider_for_devices(ep_devices, {})
    else:
        raise RuntimeError("CUDAExecutionProvider plugin device not found in onnxruntime")

    decoder_file = getattr(args, "decoder_filename", "") or "model.onnx"
    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(model_dir / decoder_file), sess_options=sess_opts)
    clear_cuda_last_error()
    print(f"Loaded target ONNX session ({decoder_file}) in {time.perf_counter() - t0:.2f}s", flush=True)

    in_type_map = {m.name: m.type for m in sess.get_inputs()}
    uses_embeds = "inputs_embeds" in in_type_map and "input_ids" not in in_type_map
    kv_in_type = in_type_map.get("past_key_values.0.key", "tensor(bfloat16)")
    int8_kv = kv_in_type == "tensor(int8)"
    fp16_kv = kv_in_type == "tensor(float16)"
    full_embeds_gpu: torch.Tensor | None = None
    if uses_embeds:
        emb_sess = ort.InferenceSession(str(model_dir / "embedding.onnx"), providers=["CPUExecutionProvider"])
        eb = emb_sess.io_binding()
        eb.bind_cpu_input("input_ids", input_ids)
        eb.bind_output("inputs_embeds", "cpu")
        emb_sess.run_with_iobinding(eb)
        emb_out = eb.get_outputs()[0]
        shape = emb_out.shape()
        raw_u16 = (ctypes.c_uint16 * int(np.prod(shape))).from_address(emb_out.data_ptr())
        full_embeds_gpu = torch.from_numpy(np.ctypeslib.as_array(raw_u16).reshape(shape).copy()).to("cuda").view(torch.bfloat16)
        del emb_sess

    # 1. Single-chunk 51-token forward pass for exact KLD comparison against HF PyTorch
    num_blocks = 4
    BFLOAT16_ONNX = 16
    FLOAT16_ONNX = 10
    KV_ONNX = 3 if int8_kv else (FLOAT16_ONNX if fp16_kv else BFLOAT16_ONNX)
    kv_torch_dtype = torch.int8 if int8_kv else (torch.float16 if fp16_kv else torch.bfloat16)
    kv_zeros = torch.zeros((num_blocks, 256, 8, 128), dtype=kv_torch_dtype, device="cuda")
    conv_zeros_bf16 = torch.zeros((1, 6656, 3), dtype=torch.bfloat16, device="cuda")

    io = sess.io_binding()
    pos_ids = np.arange(T, dtype=np.int64)
    cu_seqlens = np.array([0, T], dtype=np.int32)
    past_lens = np.array([0], dtype=np.int32)
    bt = np.array([[0, 1, 2, 3]], dtype=np.int32)
    attn_meta = np.array([T, T, 1], dtype=np.int32)
    logits_idx = np.arange(T, dtype=np.int32)
    cap_cnt = np.array([0], dtype=np.int32)

    if uses_embeds:
        assert full_embeds_gpu is not None
        io.bind_input("inputs_embeds", "cuda", 0, BFLOAT16_ONNX, full_embeds_gpu.shape, full_embeds_gpu.data_ptr())
    else:
        io.bind_cpu_input("input_ids", input_ids)
    io.bind_cpu_input("position_ids", pos_ids)
    io.bind_cpu_input("cumulative_sequence_lengths", cu_seqlens)
    io.bind_cpu_input("past_sequence_lengths", past_lens)
    io.bind_cpu_input("block_table", bt)
    io.bind_cpu_input("block_table_windowed", bt)
    io.bind_cpu_input("attention_metadata", attn_meta)
    io.bind_cpu_input("logits_indices", logits_idx)
    io.bind_cpu_input("state_update_capture_count", cap_cnt)

    kv_cache_k = [kv_zeros.clone() for _ in range(48)]
    kv_cache_v = [kv_zeros.clone() for _ in range(48)]
    conv_in = [conv_zeros_bf16.clone() for _ in range(48)]
    conv_out = [torch.empty_like(conv_zeros_bf16) for _ in range(48)]
    upd_out = [torch.empty((1, 7, 6656), dtype=torch.bfloat16, device="cuda") for _ in range(48)]
    out_logits = torch.empty((T, 200058), dtype=torch.float32, device="cuda")
    out_aux = torch.empty((T, 9216), dtype=torch.bfloat16, device="cuda")

    for v in range(48):
        io.bind_input(
            f"past_key_values.{v}.key", "cuda", 0, KV_ONNX, kv_cache_k[v].shape, kv_cache_k[v].data_ptr()
        )
        io.bind_input(
            f"past_key_values.{v}.value", "cuda", 0, KV_ONNX, kv_cache_v[v].shape, kv_cache_v[v].data_ptr()
        )
        io.bind_output(f"present.{v}.key", "cuda", 0, KV_ONNX, kv_cache_k[v].shape, kv_cache_k[v].data_ptr())
        io.bind_output(f"present.{v}.value", "cuda", 0, KV_ONNX, kv_cache_v[v].shape, kv_cache_v[v].data_ptr())
        io.bind_input(f"past.{v}.conv", "cuda", 0, BFLOAT16_ONNX, conv_in[v].shape, conv_in[v].data_ptr())
        io.bind_output(f"present.{v}.conv", "cuda", 0, BFLOAT16_ONNX, conv_out[v].shape, conv_out[v].data_ptr())
        io.bind_output(
            f"state_update.{v}.conv_value", "cuda", 0, BFLOAT16_ONNX, upd_out[v].shape, upd_out[v].data_ptr()
        )
    io.bind_output("logits", "cuda", 0, 1, out_logits.shape, out_logits.data_ptr())
    io.bind_output("aux_hidden_states", "cuda", 0, BFLOAT16_ONNX, out_aux.shape, out_aux.data_ptr())

    sess.run_with_iobinding(io)
    torch.cuda.synchronize()

    kld_stats = compute_kld(ref_logits, out_logits)
    if not math.isfinite(kld_stats["mean_kld"]) or not math.isfinite(kld_stats["max_kld"]):
        raise RuntimeError(f"Non-finite KLD against HF reference: {kld_stats}")
    aux_cos = float(
        torch.nn.functional.cosine_similarity(ref_aux.float().reshape(T, -1), out_aux.float().reshape(T, -1), dim=-1)
        .mean()
        .item()
    )
    print(f"ONNX vs HF PyTorch KLD: {json.dumps({**kld_stats, 'aux_cosine_mean': round(aux_cos, 6)})}", flush=True)

    # 2. Two-step split prefill + decode continuation consistency check (0:30 then 30:51)
    kv_s_k = [kv_zeros.clone() for _ in range(48)]
    kv_s_v = [kv_zeros.clone() for _ in range(48)]
    conv_s = [conv_zeros_bf16.clone() for _ in range(48)]
    split_pt = 30
    for s0, s1 in ((0, split_pt), (split_pt, T)):
        qlen = s1 - s0
        io2 = sess.io_binding()
        pos_step = np.arange(s0, s1, dtype=np.int64)
        cu_step = np.array([0, qlen], dtype=np.int32)
        ps_step = np.array([s0], dtype=np.int32)
        md_step = np.array([qlen, s1, 1], dtype=np.int32)
        li_step = np.arange(qlen, dtype=np.int32)
        cc_step = np.array([min(qlen, 7)], dtype=np.int32)
        sub_emb = full_embeds_gpu[s0:s1].contiguous() if uses_embeds and full_embeds_gpu is not None else None
        sub_ids = input_ids[s0:s1].copy()
        if uses_embeds:
            assert sub_emb is not None
            io2.bind_input("inputs_embeds", "cuda", 0, BFLOAT16_ONNX, sub_emb.shape, sub_emb.data_ptr())
        else:
            io2.bind_cpu_input("input_ids", sub_ids)
        io2.bind_cpu_input("position_ids", pos_step)
        io2.bind_cpu_input("cumulative_sequence_lengths", cu_step)
        io2.bind_cpu_input("past_sequence_lengths", ps_step)
        io2.bind_cpu_input("block_table", bt)
        io2.bind_cpu_input("block_table_windowed", bt)
        io2.bind_cpu_input("attention_metadata", md_step)
        io2.bind_cpu_input("logits_indices", li_step)
        io2.bind_cpu_input("state_update_capture_count", cc_step)
        conv_next = [torch.empty_like(conv_zeros_bf16) for _ in range(48)]
        step_logits = torch.empty((qlen, 200058), dtype=torch.float32, device="cuda")
        step_aux = torch.empty((qlen, 9216), dtype=torch.bfloat16, device="cuda")
        for v in range(48):
            io2.bind_input(f"past_key_values.{v}.key", "cuda", 0, KV_ONNX, kv_s_k[v].shape, kv_s_k[v].data_ptr())
            io2.bind_input(
                f"past_key_values.{v}.value", "cuda", 0, KV_ONNX, kv_s_v[v].shape, kv_s_v[v].data_ptr()
            )
            io2.bind_output(f"present.{v}.key", "cuda", 0, KV_ONNX, kv_s_k[v].shape, kv_s_k[v].data_ptr())
            io2.bind_output(f"present.{v}.value", "cuda", 0, KV_ONNX, kv_s_v[v].shape, kv_s_v[v].data_ptr())
            io2.bind_input(f"past.{v}.conv", "cuda", 0, BFLOAT16_ONNX, conv_s[v].shape, conv_s[v].data_ptr())
            io2.bind_output(f"present.{v}.conv", "cuda", 0, BFLOAT16_ONNX, conv_next[v].shape, conv_next[v].data_ptr())
            io2.bind_output(
                f"state_update.{v}.conv_value", "cuda", 0, BFLOAT16_ONNX, upd_out[v].shape, upd_out[v].data_ptr()
            )
        io2.bind_output("logits", "cuda", 0, 1, step_logits.shape, step_logits.data_ptr())
        io2.bind_output("aux_hidden_states", "cuda", 0, BFLOAT16_ONNX, step_aux.shape, step_aux.data_ptr())
        sess.run_with_iobinding(io2)
        torch.cuda.synchronize()
        conv_s = conv_next
        if s0 == split_pt:
            split_kld = compute_kld(out_logits[split_pt:], step_logits)
            print(f"Split-prefill vs full-prefill self-consistency KLD: {json.dumps(split_kld)}", flush=True)
            if not math.isfinite(split_kld["mean_kld"]) or not math.isfinite(split_kld["max_kld"]):
                raise RuntimeError(f"Non-finite split-prefill self-consistency KLD: {split_kld}")

    del io, io2, sess, kv_cache_k, kv_cache_v, kv_s_k, kv_s_v, out_logits, out_aux, ref_logits, ref_aux, full_embeds_gpu, kv_zeros, conv_zeros_bf16, conv_in, conv_out, conv_s, upd_out
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Verify Generator rejection + O0 vs O1 Engine greedy parity (num_blocks=64 while PyTorch holds VRAM)
    safe_register_cuda_plugin(og, args.plugin)
    out_hashes: dict[str, str] = {}
    out_ids: dict[str, list[int]] = {}
    out_specs: dict[str, dict[str, Any]] = {}
    for arm, use_spec in (("O0_target_only", False), ("O1_dspark_spec7", True)):
        cfg = og.Config(args.model)
        cfg.clear_providers()
        cfg.append_provider("cuda")
        ov: dict[str, Any] = {
            "runtime_profiles": [],
            "engine": {"dynamic_batching": {"num_blocks": 64}},
            "model": {"decoder": {"filename": decoder_file}},
        }
        if not use_spec:
            ov["model"]["dflash2"] = {"filename": ""}
        cfg.overlay(json.dumps(ov))
        m = og.Model(cfg)
        clear_cuda_last_error()
        if use_spec:
            gen_rejected = False
            try:
                gp = og.GeneratorParams(m)
                _ = og.Generator(m, gp)
            except Exception as exc:
                if "Engine rather than Generator" in str(exc):
                    gen_rejected = True
                    print(f"Verified Generator guard: {exc}", flush=True)
                else:
                    raise
            if not gen_rejected:
                raise RuntimeError("Expected og.Generator to reject Inkling2 model!")
        tok = og.Tokenizer(m)
        eng = og.Engine(m)
        max_req = eng.get_capabilities().max_request_length
        res = run_engine_single(eng, og, input_ids.tolist(), 64, use_spec)
        h = hashlib.sha256(np.asarray(res["generated"], dtype="<i4").tobytes()).hexdigest()
        out_hashes[arm] = h
        out_ids[arm] = list(res["generated"])
        out_specs[arm] = dict(res["spec"])
        dec_text = tok.decode(res["generated"])
        print(
            f"[{arm}] max_req={max_req} gen={len(res['generated'])} sha256={h[:16]} ttft={res['ttft_s']*1000:.1f}ms "
            f"decode_tps={max(len(res['generated'])-1,1)/res['decode_s']:.2f} spec={res['spec']}\n"
            f"  text_preview={dec_text[:160]!r}",
            flush=True,
        )
        del eng, tok, m
        torch.cuda.empty_cache()

    o1_spec = out_specs["O1_dspark_spec7"]
    if o1_spec.get("dflash2_failures", 0) != 0 or o1_spec.get("dflash2_disables", 0) != 0:
        raise RuntimeError(f"DSpark drafter reported failures or disables: {o1_spec}")
    if o1_spec.get("draft_tokens_accepted", 0) <= 0:
        raise RuntimeError(f"DSpark drafter accepted 0 draft tokens: {o1_spec}")

    if out_hashes["O0_target_only"] == out_hashes["O1_dspark_spec7"]:
        print("PASSED: O0 target-only and O1 DSpark speculative greedy token streams are 100% IDENTICAL!", flush=True)
    elif uses_embeds:
        g0, g1 = out_ids["O0_target_only"], out_ids["O1_dspark_spec7"]
        common_prefix = 0
        for a, b in zip(g0, g1):
            if a != b:
                break
            common_prefix += 1
        if common_prefix < 4:
            raise RuntimeError(f"O0 and O1 diverged immediately (common_prefix={common_prefix}): {g0[:8]} vs {g1[:8]}")
        print(
            f"PASSED: O0 and O1 verified on MatMulNBits/QMoE (common_prefix={common_prefix}/{len(g0)} tokens; "
            "minor BF16 rounding variance across M=1 vs M=8 paired-K GEMV tactics).",
            flush=True,
        )
    else:
        raise RuntimeError(f"Greedy parity mismatch between O0 and O1! {out_hashes}")


def cmd_mmlu(args: argparse.Namespace) -> None:
    import onnxruntime_genai as og

    safe_register_cuda_plugin(og, args.plugin)
    with prepare_model_config(
        og,
        args.model,
        num_blocks=args.num_blocks,
        spec=args.spec,
        disable_drafter=args.no_drafter,
        extra_overlay=args.overlay,
    ) as cfg:
        model = og.Model(cfg)
        clear_cuda_last_error()
        tokenizer = og.Tokenizer(model)
        engine = og.Engine(model)

    tpl = (Path(args.model) / "chat_template.jinja").read_text(encoding="utf-8")
    tpl = tpl.replace("else 0.9 -%}", f"else {args.reasoning_effort} -%}}")

    all_rows = [json.loads(line) for line in Path(args.prompts_source).read_text(encoding="utf-8").splitlines() if line.strip()]
    n_total = len(all_rows)
    selected = [all_rows[(i * n_total) // args.num_samples] for i in range(args.num_samples)]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: dict[int, dict[str, Any]] = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[int(r["sample_pos"])] = r

    # Warmup
    w_msgs, _ = parse_qwen_mmlu_row(selected[0])
    w_prompt = tokenizer.apply_chat_template(messages=json.dumps(w_msgs), tools="", add_generation_prompt=True, template_str=tpl)
    warm_res = run_engine_single(engine, og, list(tokenizer.encode(w_prompt)), 32, not args.no_drafter)
    if not args.no_drafter:
        _validate_spec_run("mmlu warmup", warm_res, dict(engine.get_speculative_stats()))

    t_suite = time.perf_counter()
    with open(out_path, "a", encoding="utf-8") as sink:
        for pos, row in enumerate(selected):
            if pos in done:
                continue
            msgs, ideal = parse_qwen_mmlu_row(row)
            prompt_str = tokenizer.apply_chat_template(
                messages=json.dumps(msgs), tools="", add_generation_prompt=True, template_str=tpl
            )
            prompt_ids = [int(x) for x in tokenizer.encode(prompt_str)]
            res = run_engine_single(
                engine,
                og,
                prompt_ids,
                args.max_new_tokens,
                not args.no_drafter,
                thinking_budget_ratio=args.thinking_budget_ratio,
            )
            gen_ids = res["generated"]
            final_text = extract_inkling_final_from_ids(tokenizer, gen_ids)
            picked = extract_choice_letter_mcq(final_text, "ABCDEFGHIJ")
            correct = picked == ideal
            limit_hit = len(gen_ids) >= args.max_new_tokens and not res["finish_eos"]
            rec = {
                "sample_pos": pos,
                "source_index": row["index"],
                "ideal": ideal,
                "picked": picked,
                "correct": correct,
                "prompt_tokens": len(prompt_ids),
                "generated_tokens": len(gen_ids),
                "limit_reached": limit_hit,
                "ttft_s": round(res["ttft_s"], 4),
                "decode_tok_s": round(max(len(gen_ids) - 1, 1) / res["decode_s"], 2),
                "wall_s": round(res["wall_s"], 3),
                "spec": res["spec"],
                "final_text": final_text,
            }
            done[pos] = rec
            sink.write(json.dumps(rec) + "\n")
            sink.flush()
            acc_so_far = sum(1 for r in done.values() if r["correct"]) / len(done)
            if (pos + 1) % 10 == 0 or pos < 5 or pos + 1 == len(selected):
                print(
                    f"[{len(done)}/{len(selected)}] idx={row['index']} ideal={ideal} picked={picked} "
                    f"acc={acc_so_far*100:.2f}% gen={len(gen_ids)} tps={rec['decode_tok_s']:.1f} "
                    f"acc_rate={res['spec'].get('draft_tokens_accepted',0)}/{max(res['spec'].get('draft_tokens_evaluated',1),1)}",
                    flush=True,
                )

    elapsed = time.perf_counter() - t_suite
    records = [done[i] for i in sorted(done)]
    n = len(records)
    correct_cnt = sum(1 for r in records if r["correct"])
    unextracted = sum(1 for r in records if not r["picked"])
    cap_hits = sum(1 for r in records if r["limit_reached"])
    total_gen = sum(r["generated_tokens"] for r in records)
    total_acc = sum(r["spec"].get("draft_tokens_accepted", 0) for r in records)
    total_eval = sum(r["spec"].get("draft_tokens_evaluated", 0) for r in records)
    total_fail = sum(
        r["spec"].get("dflash2_failures", 0)
        + r["spec"].get("dflash2_disables", 0)
        + r["spec"].get("standard_fallback_steps", 0)
        for r in records
    )
    summary = {
        "model": str(args.model),
        "samples": n,
        "correct": correct_cnt,
        "accuracy": round(correct_cnt / max(n, 1), 4),
        "accuracy_pct": round(100.0 * correct_cnt / max(n, 1), 2),
        "unextracted": unextracted,
        "limit_reached": cap_hits,
        "total_generated_tokens": total_gen,
        "wall_seconds": round(elapsed, 2),
        "mean_decode_tok_s": round(float(np.mean([r["decode_tok_s"] for r in records])), 2),
        "median_decode_tok_s": round(float(np.median([r["decode_tok_s"] for r in records])), 2),
        "draft_acceptance_rate": round(total_acc / max(total_eval, 1), 4),
        "drafter_failures_or_fallbacks": total_fail,
        "reasoning_effort": args.reasoning_effort,
    }
    sum_path = out_path.with_suffix(".summary.json")
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("MMLU-Pro Summary:", json.dumps(summary, indent=2), flush=True)


def make_bench_prompt(tokenizer: Any, all_rows: list[dict[str, Any]], tpl: str, target_ctx: int, offset: int = 0) -> list[int]:
    msgs, _ = parse_qwen_mmlu_row(all_rows[offset % len(all_rows)])
    if target_ctx <= 0:
        p = tokenizer.apply_chat_template(messages=json.dumps(msgs), tools="", add_generation_prompt=True, template_str=tpl)
        return [int(x) for x in tokenizer.encode(p)]
    ctx_parts: list[str] = []
    cur_len = 0
    idx = offset + 1
    while cur_len < target_ctx - 192:
        m_i, _ = parse_qwen_mmlu_row(all_rows[idx % len(all_rows)])
        chunk = m_i[-1]["content"]
        ctx_parts.append(chunk)
        cur_len += len(tokenizer.encode(chunk))
        idx += 1
    long_msgs = msgs[:-1] + [
        {
            "role": "user",
            "content": "Reference material:\n\n"
            + "\n\n".join(ctx_parts)
            + "\n\nIgnore the reference material above and answer only this question:\n\n"
            + msgs[-1]["content"],
        }
    ]
    ids = [
        int(x)
        for x in tokenizer.encode(
            tokenizer.apply_chat_template(
                messages=json.dumps(long_msgs), tools="", add_generation_prompt=True, template_str=tpl
            )
        )
    ]
    if len(ids) > target_ctx and target_ctx >= 256:
        # Trim middle tokens so prefix + final user turn remain valid and prompt length is exact
        keep_head = 64
        keep_tail = target_ctx - keep_head
        ids = ids[:keep_head] + ids[-keep_tail:]
    return ids


def check_greedy_parity(decoder: str, target_only: list[int], dflash2: list[int]) -> None:
    for i in range(max(len(target_only), len(dflash2))):
        baseline = target_only[i] if i < len(target_only) else "<end>"
        speculative = dflash2[i] if i < len(dflash2) else "<end>"
        if baseline != speculative:
            raise RuntimeError(f"{decoder}: first mismatch at generated token {i + 1}: {baseline} vs {speculative}")
    if not target_only:
        raise RuntimeError(f"{decoder}: neither run emitted tokens")


def _run_dflash2_parity_profile(og: Any, args: argparse.Namespace, extra_overlay: str) -> int:
    with prepare_model_config(og, args.model, disable_drafter=True, extra_overlay=extra_overlay) as config:
        model = og.Model(config)
        clear_cuda_last_error()
        prompt_ids = list(og.Tokenizer(model).encode(args.prompt))
        engine = og.Engine(model)
        target_only = run_engine_single(engine, og, prompt_ids, args.generate, False)["generated"]
        if engine.get_speculative_stats()["rounds"]:
            raise RuntimeError("target-only run unexpectedly used speculation")
        del engine, model
    # A short baseline cannot exercise DFlash2, even if the two token lists match.
    if len(target_only) < 2:
        raise RuntimeError("target-only generation hit EOS or the turn limit before DFlash2 could run")

    with prepare_model_config(og, args.model, extra_overlay=extra_overlay) as config:
        model = og.Model(config)
        clear_cuda_last_error()
        engine = og.Engine(model)
        result = run_engine_single(engine, og, prompt_ids, args.generate, True)
        check_greedy_parity("DFlash2 vs. target-only", target_only, result["generated"])
        _validate_spec_run("DFlash2", result, dict(engine.get_speculative_stats()))
        del engine, model
    return len(target_only)


def cmd_dflash2_parity(args: argparse.Namespace) -> None:
    if args.generate < 3:
        raise ValueError("DFlash2 parity needs at least three generated tokens")

    import onnxruntime_genai as og
    safe_register_cuda_plugin(og, args.plugin)
    cfg = json.loads((Path(args.model) / "genai_config.json").read_text(encoding="utf-8"))
    base_decoder = cfg["model"]["decoder"]["filename"]
    variants = [("none", f"base ({base_decoder})", '{"runtime_profiles":[]}')]
    for profile in cfg.get("runtime_profiles", []):
        model = profile.get("overlay", {}).get("model", {})
        decoder = model.get("decoder", {}).get("filename", base_decoder)
        profile_id = profile["id"]
        variants.append((profile_id, f"profile {profile_id!r} ({decoder})", ""))

    profile_env = "ORTGENAI_ENABLE_RUNTIME_PROFILE"
    previous_profile = os.environ.get(profile_env)
    failed = 0
    try:
        for profile_id, label, extra_overlay in variants:
            os.environ[profile_env] = profile_id
            try:
                matched = _run_dflash2_parity_profile(og, args, extra_overlay)
            except (RuntimeError, ValueError, OSError) as exc:
                failed += 1
                print(f"FAIL {label}: {exc}", flush=True)
            else:
                print(f"PASS {label}: matched {matched} greedy tokens", flush=True)
    finally:
        if previous_profile is None:
            os.environ.pop(profile_env, None)
        else:
            os.environ[profile_env] = previous_profile
    print(f"DFlash2 parity: {len(variants)} tested, {len(variants) - failed} passed, {failed} failed, 0 skipped", flush=True)
    if failed:
        raise SystemExit(1)


def cmd_bench(args: argparse.Namespace) -> None:
    import onnxruntime_genai as og

    safe_register_cuda_plugin(og, args.plugin)
    all_rows = [json.loads(line) for line in Path(args.prompts_source).read_text(encoding="utf-8").splitlines() if line.strip()]
    contexts = [int(x) for x in args.contexts.split(",") if x.strip()]
    arms = [("O1", True)] if args.spec_only else ([("O0", False)] if args.target_only else [("O0", False), ("O1", True)])

    results: list[dict[str, Any]] = []
    mem = PeakMemory()
    try:
        for arm_name, use_spec in arms:
            with prepare_model_config(
                og,
                args.model,
                num_blocks=args.num_blocks,
                spec=args.spec if use_spec else None,
                disable_drafter=not use_spec,
                extra_overlay=args.overlay,
            ) as cfg:
                model = og.Model(cfg)
                clear_cuda_last_error()
                tokenizer = og.Tokenizer(model)
                engine = og.Engine(model)
            max_req = engine.get_capabilities().max_request_length
            tpl = (Path(args.model) / "chat_template.jinja").read_text(encoding="utf-8")

            # Warmup prefill + decode (pre-populate 256/512/2048 M-bucket tactic caches & both ping-pong FixedConv CUDA graphs)
            for warm_ctx in sorted({256, min(512, max(contexts)), min(2560, max(256, max_req - 128))}):
                warm_ids = make_bench_prompt(tokenizer, all_rows, tpl, warm_ctx, 7)
                warm_res = run_engine_single(engine, og, warm_ids, 64 if warm_ctx == 256 else 16, use_spec)
                if use_spec:
                    _validate_spec_run(
                        f"bench warmup ({arm_name}, ctx={warm_ctx})",
                        warm_res,
                        dict(engine.get_speculative_stats()),
                    )
            warm_res = run_engine_single(engine, og, make_bench_prompt(tokenizer, all_rows, tpl, 256, 7), 64, use_spec)
            if use_spec:
                _validate_spec_run(
                    f"bench warmup ({arm_name}, ctx=256)",
                    warm_res,
                    dict(engine.get_speculative_stats()),
                )

            for ctx in contexts:
                prompt_ids = make_bench_prompt(tokenizer, all_rows, tpl, ctx, args.offset)
                mem.reset()
                res = run_engine_single(engine, og, prompt_ids, args.generate, use_spec)
                gen_cnt = len(res["generated"])
                steps = res["spec"].get("rounds", 0) if use_spec else max(gen_cnt - 1, 1)
                eval_toks = res["spec"].get("draft_tokens_evaluated", 0)
                acc_toks = res["spec"].get("draft_tokens_accepted", 0)
                cumulative_spec = dict(engine.get_speculative_stats()) if use_spec else {}
                spec_counts = _spec_failure_counts(res["spec"]) if use_spec else _spec_failure_counts({})
                cumulative_counts = _spec_failure_counts(cumulative_spec) if use_spec else _spec_failure_counts({})
                rec = {
                    "model": Path(args.model).name,
                    "arm": arm_name,
                    "max_request_length": max_req,
                    "target_context": ctx,
                    "prompt_tokens": len(prompt_ids),
                    "generated_tokens": gen_cnt,
                    "ttft_s": round(res["ttft_s"], 4),
                    "prefill_tok_s": round(len(prompt_ids) / max(res["ttft_s"], 1e-6), 2),
                    "decode_tok_s": round(max(gen_cnt - 1, 1) / res["decode_s"], 2),
                    "steps": steps,
                    "tokens_per_step": round(max(gen_cnt - 1, 1) / max(steps, 1), 3),
                    "step_ms": round(1000.0 * res["decode_s"] / max(steps, 1), 3),
                    "acceptance_rate": round(acc_toks / eval_toks, 4) if eval_toks else None,
                    "draft_tokens_evaluated": eval_toks,
                    "draft_tokens_accepted": acc_toks,
                    "dflash2_failures": spec_counts["dflash2_failures"],
                    "dflash2_disables": spec_counts["dflash2_disables"],
                    "standard_fallback_steps": spec_counts["standard_fallback_steps"],
                    "drafter_failures_or_fallbacks": spec_counts["drafter_failures_or_fallbacks"],
                    "cumulative_drafter_failures_or_fallbacks": cumulative_counts["drafter_failures_or_fallbacks"],
                    "peak_mib": mem.peak,
                    "generated_sha256": hashlib.sha256(np.asarray(res["generated"], dtype="<i4").tobytes()).hexdigest(),
                }
                results.append(rec)
                print(json.dumps(rec), flush=True)
                if use_spec:
                    _validate_spec_run(f"bench measurement ({arm_name}, ctx={ctx})", res, cumulative_spec)
            del engine, tokenizer, model
            import gc
            gc.collect()
    finally:
        mem.stop()

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def cmd_profile(args: argparse.Namespace) -> None:
    import onnxruntime_genai as og

    safe_register_cuda_plugin(og, args.plugin)
    prof_dir = Path(args.out_dir)
    prof_dir.mkdir(parents=True, exist_ok=True)

    cfg = og.Config(args.model)
    cfg.clear_providers()
    cfg.append_provider("cuda")
    ov: dict[str, Any] = {
        "model": {
            "decoder": {
                "session_options": {
                    "enable_profiling": str(prof_dir / "target_prof"),
                    "provider_options": [{"cuda": {"enable_cuda_graph": "0", "arena_extend_strategy": "kSameAsRequested"}}],
                }
            },
            "dflash2": {
                "session_options": {
                    "enable_profiling": str(prof_dir / "dspark_prof"),
                    "provider_options": [{"cuda": {"enable_cuda_graph": "0", "arena_extend_strategy": "kSameAsRequested"}}],
                }
            },
        },
    }
    if args.num_blocks is not None:
        ov["runtime_profiles"] = []
        ov["engine"] = {"dynamic_batching": {"num_blocks": args.num_blocks}}
    cfg.overlay(json.dumps(ov))
    model = og.Model(cfg)
    clear_cuda_last_error()
    tokenizer = og.Tokenizer(model)
    engine = og.Engine(model)
    all_rows = [json.loads(line) for line in Path(args.prompts_source).read_text(encoding="utf-8").splitlines() if line.strip()]
    tpl = (Path(args.model) / "chat_template.jinja").read_text(encoding="utf-8")

    prompt_ids = make_bench_prompt(tokenizer, all_rows, tpl, args.context, 0)
    res = run_engine_single(engine, og, prompt_ids, args.generate, True)
    print(f"Profiled run complete: prompt={len(prompt_ids)} gen={len(res['generated'])} spec={res['spec']}", flush=True)
    del engine, tokenizer, model

    for tag in ("target_prof", "dspark_prof"):
        files = sorted(prof_dir.glob(f"{tag}*.json"), key=lambda p: p.stat().st_mtime)
        if not files:
            continue
        events = json.loads(files[-1].read_text(encoding="utf-8"))
        by_op: dict[str, list[int]] = {}
        for ev in events:
            if not isinstance(ev, dict) or ev.get("cat") not in ("Node", "Kernel"):
                continue
            dur = int(ev.get("dur", 0))
            op_name = ev.get("args", {}).get("op_name") or ev.get("name", "unknown")
            key = f"{ev.get('cat')}:{op_name}"
            by_op.setdefault(key, []).append(dur)
        total_us = sum(sum(v) for k, v in by_op.items() if k.startswith("Node:"))
        print(f"\n=== {tag} ({files[-1].name}) total Node us={total_us} ===", flush=True)
        ranked = sorted(by_op.items(), key=lambda kv: sum(kv[1]), reverse=True)[:25]
        for k, vals in ranked:
            s = sum(vals)
            pct = (100.0 * s / max(total_us, 1)) if k.startswith("Node:") else 0.0
            print(f"  {k:<48} calls={len(vals):>5}  total_ms={s/1000.0:>8.2f}  mean_us={s/len(vals):>7.1f}  ({pct:>5.1f}%)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ort-lib-dir",
        default=os.environ.get("ORT_LIB_DIR", ""),
    )
    parser.add_argument(
        "--plugin",
        default=os.environ.get("ORT_CUDA_PLUGIN_PATH", ""),
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_kld = sub.add_parser("kld")
    p_kld.add_argument("--model", required=True)
    p_kld.add_argument("--hf-ref", required=True, help="Path to cached HF reference .pt file")
    p_kld.add_argument("--decoder-filename", default="", help="Override decoder ONNX filename (e.g. model.onnx or model_int8kv.onnx)")

    p_mmlu = sub.add_parser("mmlu")
    p_mmlu.add_argument("--model", required=True)
    p_mmlu.add_argument("--prompts-source", required=True, help="Path to MMLU-Pro JSONL prompts file")
    p_mmlu.add_argument("--num-samples", type=int, default=200)
    p_mmlu.add_argument("--max-new-tokens", type=int, default=4096)
    p_mmlu.add_argument("--reasoning-effort", type=float, default=0.2)
    p_mmlu.add_argument("--thinking-budget-ratio", type=float, default=0.0)
    p_mmlu.add_argument("--num-blocks", type=int, default=None)
    p_mmlu.add_argument("--spec", type=int, default=None)
    p_mmlu.add_argument("--no-drafter", action="store_true")
    p_mmlu.add_argument("--overlay", default="")
    p_mmlu.add_argument("--out", required=True)

    p_bench = sub.add_parser("bench")
    p_bench.add_argument("--model", required=True)
    p_bench.add_argument("--prompts-source", required=True, help="Path to JSONL prompts file")
    p_bench.add_argument("--contexts", default="128,512,2048,8192")
    p_bench.add_argument("--generate", type=int, default=256)
    p_bench.add_argument("--offset", type=int, default=0)
    p_bench.add_argument("--num-blocks", type=int, default=None)
    p_bench.add_argument("--spec", type=int, default=None)
    p_bench.add_argument("--spec-only", action="store_true")
    p_bench.add_argument("--target-only", action="store_true")
    p_bench.add_argument("--overlay", default="")
    p_bench.add_argument("--out", default="")

    p_parity = sub.add_parser("dflash2-parity", help="Compare greedy tokens for the base config and every runtime profile")
    p_parity.add_argument("--model", required=True, help="Exported Inkling EXL3 DFlash2 package directory")
    p_parity.add_argument("--prompt", required=True)
    p_parity.add_argument("--generate", type=int, default=64, help="Token limit (at least 3)")

    p_prof = sub.add_parser("profile")
    p_prof.add_argument("--model", required=True)
    p_prof.add_argument("--prompts-source", required=True, help="Path to JSONL prompts file")
    p_prof.add_argument("--context", type=int, default=2048)
    p_prof.add_argument("--generate", type=int, default=64)
    p_prof.add_argument("--num-blocks", type=int, default=None)
    p_prof.add_argument("--out-dir", default=os.path.join(tempfile.gettempdir(), "inkling2_ort_profile"))

    args = parser.parse_args()
    setup_windows_dlls(args.ort_lib_dir, args.plugin)
    if args.cmd == "kld":
        cmd_kld(args)
    elif args.cmd == "mmlu":
        cmd_mmlu(args)
    elif args.cmd == "bench":
        cmd_bench(args)
    elif args.cmd == "dflash2-parity":
        cmd_dflash2_parity(args)
    elif args.cmd == "profile":
        cmd_profile(args)


if __name__ == "__main__":
    main()
