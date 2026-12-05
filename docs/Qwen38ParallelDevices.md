# Qwen3.8-Flash-Next Multi-GPU Parallel Co-Execution (`parallel_devices`, 2–8 GPUs)

This document describes the architecture, configuration, device-ranking rules, CUDA Graph execution model,
and performance characteristics of **Multi-GPU Parallel Co-Execution (`parallel_devices`)** for
`model.type = "qwen38_flash_graph"` models through the GenAI `Engine` API (`og.Engine` / `OgaEngine`).

Unlike sequential two-stage pipeline splitting ([`Qwen38PipelineDevices.md`](./Qwen38PipelineDevices.md)),
`parallel_devices` runs an **unsplit** `model.onnx` / `model_int8kv.onnx` graph on a **Primary GPU** while
recruiting **1 to 7 Peer GPUs** (`2` to `8` CUDA GPUs total, including heterogeneous combinations such as
Blackwell `sm_120` + Ampere `sm_86`) to execute **disjoint Mixture-of-Experts (`QMoE` / `MoEPacked`) slabs and
parallel prefill waves simultaneously on every layer**.

---

## 1. Source Map

| Area | Primary Files |
|---|---|
| Configuration schema (`parallel_devices`) | [`src/config.h`](../src/config.h), [`src/config.cpp`](../src/config.cpp) |
| Runtime profile multi-GPU device guard | [`src/models/runtime_profiles.cpp`](../src/models/runtime_profiles.cpp) |
| `2..8` GPU parser & `"auto"` heterogeneous selector | [`src/models/qwen38_graph_split.h`](../src/models/qwen38_graph_split.h), [`src/models/qwen38_graph_split.cpp`](../src/models/qwen38_graph_split.cpp) |
| Session wiring, auxiliary session isolation & startup telemetry | [`src/models/qwen38_graph.cpp`](../src/models/qwen38_graph.cpp) |
| C++ unit tests (`2..8` GPUs) | [`test/cpp/engine/qwen38_graph_model_tests.cpp`](../test/cpp/engine/qwen38_graph_model_tests.cpp) |
| Companion ORT kernel & planner design | `onnxruntime`: `docs/moe-cpu-offload/moe_parallel_multi_gpu.md` |

---

## 2. Architectural Comparison: `parallel_devices` vs. `pipeline_devices`

```mermaid
flowchart TB
    subgraph Parallel["parallel_devices = '0,1[,2..7]' (2..8 GPUs, Concurrent Every Layer)"]
        direction LR
        P_G0["Primary GPU d0 (Fastest / Largest VRAM)<br/>48-Layer Dense Backbone + KV/GDN + lm_head + DFlash2<br/>+ Tier-0 Hot MoE Experts"]
        P_Peers["Peer GPUs d1 .. dP (1..7 GPUs, Zero Dense/KV Overhead)<br/>Disjoint Tier-1..P MoE Experts + Parallel Prefill Waves"]
        P_CPU["Host CPU AVX-512 Pool<br/>Residual Cold Tail (0% when sum(VRAM) >= Model)"]
        P_G0 <-->|"Zero-Copy Mapped Doorbells<br/>(1+P Synchronized 48-Layer CUDA Graphs)"| P_Peers
        P_G0 <-->|"Doorbell (Skipped when cold==0)"| P_CPU
    end
```

| Dimension | `pipeline_devices` (Sequential Stage Split) | `parallel_devices` (Parallel MoE Co-Execution) |
|---|---|---|
| **Supported GPU Count** | Exactly `2` GPUs (`Stage 0 -> Stage 1`) | **`2` to `8` GPUs** (`1` Primary + `1..7` Peer GPUs) |
| **ONNX Graph Handling** | Wire-splits `model.onnx` into `model_stage0.onnx` + `model_stage1.onnx` | **Zero graph splitting**; loads canonical `model.onnx` / `model_int8kv.onnx` directly |
| **Decode GPU Concurrency** | Sequential (`Stage 0` runs while `Stage 1` waits, then `Stage 1` runs while `Stage 0` waits) | **100% concurrent on every layer** (`Primary || Peer 0 .. Peer P-1 || CPU`) |
| **Peer GPU Non-MoE Overhead** | Duplicates ORT arena, Stage-0 dense weights, KV cache, and recurrent GDN banks on secondary GPU | **Zero dense weights, zero KV cache, zero GDN state on Peer GPUs** (`~10.8–11.2 GiB` usable for experts on a `12 GB` card) |
| **Admitted GPU Expert Slots (`RTX 5060 Ti 16G + RTX 3060 12G`)** | `8,045` (`8K`) $\to$ `7,481` (`64K`) on `RC6`; `6,410` on `UD-IQ3_XXS` | **`9,398` (`8K`) $\to$ `8,609` (`64K`) on `RC6` (`+1,128..+1,353` slots); `8,103` (`8K`) / `7,974` (`64K`) on `UD-IQ3_XXS` (`+1,564..+1,693` slots)** |
| **Long-Context (`64K`+) KV Scaling** | Both GPUs allocate KV slices (`Stage 0` loses expert slots at `64K`) | Only Primary GPU holds KV (demand-paged via CUDA VMM); **Peer GPUs lose `0` expert slots at `32K`/`64K`** |
| **Bit-Exactness vs. Single-GPU** | Small BF16 drift if `Stage 0` and `Stage 1` have different SM architectures | **Bit-for-bit SHA-256 match** with single-GPU on initial greedy turns (all dense ops stay on Primary GPU; route combine order `k=0..K-1` is preserved) |
| **When to Prefer** | Ultra-long contexts (`128K–256K`) where a single Primary GPU cannot fit 48 layers of dense weights + KV cache simultaneously | **Default recommendation for `2..8` GPUs up to `64K`–`128K` context** (highest expert residency, lowest verify latency, scales cleanly to 8 GPUs) |

---

## 3. Configuration & Environment Overrides

### 3.1 `genai_config.json`

Configure `parallel_devices` under `model.qwen38_graph` (which automatically binds the Primary GPU and populates `session.moe.offload.peer_device_ids` on the target session), or set `session.moe.offload.peer_device_ids` (`"auto"` or `"1,2,..."`) directly inside `model.decoder.session_options` when `device_id` is already pinned to the Primary GPU:

```json
{
  "model": {
    "qwen38_graph": {
      "parallel_devices": "auto"
    }
  }
}
```

| Value | Meaning |
|---|---|
| `""`, `"off"`, `"none"`, `"single"` | Disabled (single-GPU execution). |
| `"auto"` | Discovers all Ampere+ (`compute_major >= 8`, `>= 6 GiB` total VRAM) CUDA devices, sorts them by `(total_vram_bytes DESC, sm_count * clock_khz DESC, device_id ASC)`, caps at `8` GPUs (`kQwen38MaxParallelDevices`), binds `devices[0]` as `primary` (`decoder` + `dflash2`), and passes `devices[1..N-1]` to ORT via `session.moe.offload.peer_device_ids`. Falls back to single-GPU when `< 2` eligible GPUs are visible. |
| `"d0,d1[,d2,...,d7]"` | Explicit ordered list of `2..8` distinct CUDA ordinals: `d0` is the **Primary GPU** and `d1..dN` are **Peer GPUs** in priority order for STRP popularity water-filling. |

> **Note on Device Ordering Convention**:
> - In `pipeline_devices = "1,0"`, `first` (`1`) is `Stage 0` (smaller GPU) and `second` (`0`) is `Stage 1` (primary GPU with `lm_head`).
> - In `parallel_devices = "0,1[,2,...]"`, `first` (`0`) is the **Primary GPU** (faster/larger GPU hosting the dense backbone + `lm_head` + `DFlash2`) and `1,2,...` are the **Peer MoE Co-Processor GPUs** ordered from largest/fastest to smallest. `"auto"` handles this automatically in both modes.
> - Enabling both `pipeline_devices` and `parallel_devices` simultaneously is rejected at config preparation with `std::invalid_argument`.

### 3.2 Environment Variables

| Variable | Description |
|---|---|
| `ORT_QWEN38_PARALLEL_DEVICES` | Overrides `model.qwen38_graph.parallel_devices` (`"auto"`, `"0,1"`, `"0,1,2,3"`, `"off"`). |
| `ORT_QWEN38_PEER_EXPERT_BYTES` | Optional override forwarded to `session.moe.offload.peer_device_expert_bytes` (`"auto"` by default). |
| `ORT_QWEN38_CONTEXT_LENGTH` | Context tier (`"8k"`, `"16k"`, `"32k"`, `"64k"`). |
| `ORT_QWEN38_VMM_KV` | `"1"` (default) enables demand-paged `2 MiB` CUDA VMM KV physical mapping + elastic Primary-GPU expert slabs. |

---

## 4. Session Initialization & Auxiliary Session Isolation

1. **Pre-Session Primary Binding (`PrepareQwen38ModelConfig`)**:
   - Before `Model` constructs `p_device_`, `PrepareQwen38ModelConfig` queries visible GPUs through `libqwen38_plane`, resolves `parallel_devices`, rewrites `provider_options["cuda"]["device_id"]` on both `model.decoder` and `model.dflash2` to `devices[0]` (`primary`), and permits non-zero primary ordinals in `runtime_profiles.cpp`.
2. **Target vs. Auxiliary Session Isolation (`Qwen38GraphModel`)**:
   - Only `session_target_` receives `session.moe.offload.peer_device_ids = "d1[,d2,...]"`.
   - Every auxiliary session (`head_s1`, `head_s2`, `head_r2`, `prefill.dense`, `prefill.head_kv`) explicitly sets `session.moe.offload.mode = "disabled"` and `session.moe.offload.peer_device_ids = "disabled"` so auxiliary heads never allocate streams or slabs on Peer GPUs.
3. **VMM Demand-Paged KV Synergy**:
   - On `Reset()`, `ShrinkKvPhysicalCapacityToFloor` unmaps excess KV physical pages on the Primary GPU (`devices[0]`) and restores evicted elastic experts on `devices[0]`, while Peer GPUs (`devices[1..N-1]`) retain 100% of their permanent Tier-1..N expert slabs across turns with zero churn.

---

## 5. Scaling Behavior from 2 GPUs to 8 GPUs

For Qwen3.8-Flash-Next (`48` layers $\times$ `512` experts = `24,576` experts):

| Workstation Topology | Aggregate VRAM | `RC6 2b375` (`17.3 GiB` MoE) Residency | `UD-IQ3_XXS` (`39.8 GiB` MoE) Residency | Execution Regime |
|---|---:|---|---|---|
| `1x 16 GB` (`RTX 5060 Ti`) | `16 GB` | `~2,700` slots (`~33%` hit) | `~2,794` slots (`~40%` hit) | CPU-tail bound (`111–137 ms/cycle`) |
| `1x 16 GB + 1x 12 GB` (`parallel="0,1"`) | `28 GB` | **`9,398` slots (`78%` hit)** | **`8,103` slots (`74%` hit)** | 3-way `GPU0 \|\| GPU1 \|\| CPU` (`61–76 ms/cycle`, **`34–81 tok/s`**) |
| `3x 16 GB` (`parallel="0,1,2"`) | `48 GB` | **`24,576` slots (`100%` GPU!)** | `~18,500` slots (`~92%` hit) | `RC6` hits **zero-CPU-tail full-GPU regime** (`zero_cold_bypass` active on all 48 layers) |
| `4x 16 GB` (`parallel="0,1,2,3"`) | `64 GB` | **`24,576` slots (`100%` GPU!)** | **`24,576` slots (`100%` GPU!)** | Both `RC6` & `UD-IQ3_XXS` run **100% in GPU VRAM** across 4 synchronized CUDA Graphs |
| `8x 12 GB` (`parallel="0,1,2,3,4,5,6,7"`) | `96 GB` | **`24,576` slots (`100%` GPU, peers `0..1` saturate, `2..6` idle)** | **`24,576` slots (`100%` GPU across Primary + 4 Peers)** | Full-checkpoint GPU residency even on 12 GB cards + long-context headroom |

---

## 6. Reference Heterogeneous Benchmark Summary (`RTX 5060 Ti 16 GB` || `RTX 3060 12 GB`)

Measured on Windows 11 WDDM (`cudaDeviceCanAccessPeer = 0`, DFlash2 speculative decoding enabled, `new_tokens = 64`):

| Package | Context | 1-GPU (`5060 Ti`) | 2-GPU Sequential (`pipeline="1,0"`) | **2-GPU Parallel (`parallel="0,1"`)** |
|---|---:|---|---|---|
| `RC6 2b375` | `8K` | `26.96 tok/s` (`41.23` warm) · `12.57 s` TTFT | `30.06–35.77 tok/s` (`53.57` warm) · `10.28 s` TTFT | **`34.37 tok/s` (`81.32` warm)** · **`9.24–9.51 s` TTFT** (`9,398` slots) |
| `RC6 2b375` | `32K` | `25.81 tok/s` · `52.66 s` TTFT | `31.59–33.73 tok/s` · `38.33–60.47 s` TTFT | **`39.02–54.31 tok/s`** · **`39.00–40.40 s` TTFT** (`8,939` slots) |
| `RC6 2b375` | `64K` | `15.87 tok/s` · `105.67 s` TTFT | `23.93–29.12 tok/s` · `74.50–117.54 s` TTFT | **`29.96–40.14 tok/s`** · **`80.59 s` TTFT** (`8,609` slots) |
| `UD-IQ3_XXS` | `8K` | `19.96 tok/s` (`23.42` warm) · `13.70 s` TTFT | `29.48–30.01 tok/s` (`33.66` warm) · `10.06 s` TTFT | **`34.15 tok/s` (`40.17` warm)** · **`8.79 s` TTFT** (`8,103` slots) |
| `UD-IQ3_XXS` | `32K` | `20.95 tok/s` · `56.90 s` TTFT | `29.39–29.91 tok/s` · `36.23–57.09 s` TTFT | **`33.75 tok/s`** · **`44.52 s` TTFT** (`7,974` slots) |
| `UD-IQ3_XXS` | `64K` | `16.43 tok/s` · `116.00 s` TTFT | `19.76–26.52 tok/s` · `72.09–118.38 s` TTFT | **`30.76 tok/s`** · **`82.09 s` TTFT** (`7,974` slots) |
