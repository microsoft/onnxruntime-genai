# Qwen3.8-Flash-Next two-GPU pipeline devices architecture

This document describes the architecture, configuration, memory-planning formulas, ONNX graph-splitting
contract, and device-synchronization invariants for two-GPU pipeline execution (`pipeline_devices`) of
`model.type = "qwen38_flash_graph"` models through the GenAI `Engine` API (`og.Engine` / `OgaEngine`).

Two-GPU pipeline mode partitions a unified Qwen3.8-Flash-Next target ONNX graph (`model.onnx` or
`model_int8kv.onnx`, either `com.microsoft::QMoE` or GGUF `com.microsoft::MoEPacked`) dynamically across two
CUDA GPUs—including heterogeneous architectures such as Ampere (`sm_86`) + Blackwell (`sm_120`)—into two
independent `OrtSession` instances before session creation, without rewriting or duplicating external weight
shards.

For **concurrent multi-GPU MoE co-execution across 2–8 GPUs without ONNX graph splitting** (`parallel_devices`),
see [`Qwen38ParallelDevices.md`](./Qwen38ParallelDevices.md).

## Source map

| Area | Primary files |
| --- | --- |
| Configuration schema | [`src/config.h`](../src/config.h), [`src/config.cpp`](../src/config.cpp) |
| Runtime profile device checks | [`src/models/runtime_profiles.cpp`](../src/models/runtime_profiles.cpp) |
| Device selection, VRAM planner, and wire-format ONNX splitter | [`src/models/qwen38_graph_split.h`](../src/models/qwen38_graph_split.h), [`src/models/qwen38_graph_split.cpp`](../src/models/qwen38_graph_split.cpp) |
| Plane multi-GPU ABI & exports | [`src/qwen38_plane/qwen38_plane_abi.h`](../src/qwen38_plane/qwen38_plane_abi.h), [`src/qwen38_plane/qwen38_plane.cu`](../src/qwen38_plane/qwen38_plane.cu), [`src/ep/cuda/symbols.def`](../src/ep/cuda/symbols.def), [`src/ep/cuda/exported_symbols.lst`](../src/ep/cuda/exported_symbols.lst) |
| Plane loader & RAII device guards | [`src/models/qwen38_graph_plane.h`](../src/models/qwen38_graph_plane.h), [`src/models/qwen38_graph_plane.cpp`](../src/models/qwen38_graph_plane.cpp) |
| Dual-session model load, CUDA-graph decode, replay, and prefix snapshots | [`src/models/qwen38_graph.h`](../src/models/qwen38_graph.h), [`src/models/qwen38_graph.cpp`](../src/models/qwen38_graph.cpp) |
| Two-GPU unified chunked prefill | [`src/models/qwen38_graph_prefill.cpp`](../src/models/qwen38_graph_prefill.cpp) |
| Filtered GGUF initializer registration | [`src/models/model.h`](../src/models/model.h), [`src/models/model.cpp`](../src/models/model.cpp) |
| Unit tests | [`test/cpp/engine/qwen38_graph_model_tests.cpp`](../test/cpp/engine/qwen38_graph_model_tests.cpp), [`test/cpp/engine/qwen38_plane_tests.cpp`](../test/cpp/engine/qwen38_plane_tests.cpp) |

## Motivation

Large sparse Mixture-of-Experts (MoE) checkpoints such as Qwen3.8-Flash-Next (48 layers, 256 experts/layer)
exceed the VRAM of a single 12–16 GB consumer GPU (`~40–52 GiB` quantized weights). On a single 16 GB GPU,
after reserving dense weights, KV/GDN state, `dflash2` speculative drafter, and prefill logits workspace,
only `~5.5–7.5 GiB` remains for resident MoE expert slots (`~25–34%` expert hit rate), making cold-expert CPU
execution or PCIe streaming the primary decode bottleneck.

Pooling a second GPU in the same host (for example, an RTX 3060 12 GB + RTX 5060 Ti 16 GB = 28 GB aggregate
VRAM) splits the dense weights and KV/GDN state across two devices while keeping `lm_head` and `dflash2` on
Stage 1 only. Because the non-MoE overhead does not double, the **residual VRAM available for hot GPU MoE
experts expands by `3.0x–4.2x`**, lifting aggregate GPU expert hit rates from `~25–34%` to `~65–72%` while
preserving captured CUDA Graphs on both GPUs.

## Component topology

```mermaid
flowchart LR
    subgraph GPU_Stage1_Prep["Stage 1 GPU (Primary p_device_)"]
        Prep["PLE gather + PrepRow / ple_rows"]
        S1["session_target_ (Layers K..47 + lm_head + SpeculativePrefixCommit)"]
        DFlash["DFlash2 Drafter (dflash2.onnx)"]
    end

    subgraph GPU_Stage0["Stage 0 GPU (Secondary stage0_device_id_)"]
        S0["session_target_stage0_ (Layers 0..K-1 + early dflash_aux)"]
    end

    Prep -->|"cudaMemcpyPeerAsync + ev_inputs_ready"| S0
    S0 -->|"cudaMemcpyPeerAsync (bridge_tensors) + ev_stage0_done"| S1
    S1 -->|"aux_hidden_states + accepted prefix"| DFlash
    DFlash -->|"draft tree tokens"| Prep
```

### Stage placement asymmetric roles

- **Stage 0 (`stage0_device_id_`, `session_target_stage0_`)**:
  - Hosts lower transformer layers `0 .. split_layer - 1` (both GatedDeltaNet recurrent layers and QSA
    attention layers in that prefix), `ple_embeddings.1` consumption, `inputs_embeds` / `embed_tokens`
    consumption, and any `dflash_aux/layer_<L>/{Reshape,ReduceMean}` tap whose input residual was produced
    within Stage 0 (`L + 1 < split_layer`).
  - Owns its own dedicated non-blocking CUDA stream (`stage0_stream_`), `OrtMemoryInfo` (`stage0_memory_info_`),
    KV/index-key cache (`stage0_->store`, `stage0_->shared`), recurrent/conv/indexer ping-pong banks
    (`stage0_->banks`), compact state-update replay descriptors (`stage0_->slot_replay_descs_dev`), and
    per-(rows, bank) captured CUDA Graphs (`stage0_->dirs`).
- **Stage 1 (`stage1_device_id_`, primary `p_device_`, `session_target_`)**:
  - Hosts upper transformer layers `split_layer .. num_layers - 1`, remaining `dflash_aux` taps and the final
    `aux_hidden_states` concatenation, final RMSNorm + `lm_head`, `past_position_ids -> present_position_ids`,
    `SpeculativePrefixCommit` (`fold.*`), and the `DFlash2` speculative drafter (`dflash2.onnx`).
  - Keeps host-staged PLE (`Qwen38PleTable`) bound strictly to `stage1_device_id_` so global PLE staging cache
    pointers are never dereferenced across CUDA contexts.

When `pipeline_devices` is set to `"auto"`, `ResolveQwen38PipelineDevices` selects the two highest-capacity
Ampere+ (`compute_major >= 8`, `>= 6 GiB` VRAM) GPUs and assigns the **smaller/slower GPU to Stage 0** and the
**larger/faster GPU to Stage 1**, compensating for Stage 1's `lm_head` + `dflash2` footprint.

## Configuration and environment overrides

### `genai_config.json`

Configure pipeline execution under `model.qwen38_graph`:

```json
{
  "model": {
    "qwen38_graph": {
      "pipeline_devices": "1,0",
      "split_layer": 0
    }
  }
}
```

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `pipeline_devices` | `string` | `""` | `""`, `"off"`, `"none"`, or `"single"` disables pipeline splitting. `"auto"` selects `[secondary_gpu, primary_gpu]` automatically when `>= 2` eligible GPUs exist. `"d0,d1"` (for example `"1,0"`) explicitly assigns Stage 0 to CUDA device `d0` and Stage 1 to CUDA device `d1`. |
| `split_layer` | `int` | `0` | `0` enables dynamic VRAM- and popularity-guided layer partitioning. `1 .. num_layers - 1` forces an explicit cut before `layers.<split_layer>`. |

The partitioned Stage 0 and Stage 1 `ModelProto` buffers are always loaded directly from memory (`OrtSession::Create`
from memory); loading a package writes no files.

### Environment overrides

Environment variables take precedence over `genai_config.json` when non-empty:

- `ORT_QWEN38_PIPELINE_DEVICES`: overrides `model.qwen38_graph.pipeline_devices` (`"auto"`, `"1,0"`, `"off"`).
- `ORT_QWEN38_SPLIT_LAYER`: overrides `model.qwen38_graph.split_layer` (`"auto"`, `"0"`, or `1 .. L - 1`).
- `ORT_QWEN38_SPLIT_MODEL_DIR` (diagnostic, no `genai_config.json` equivalent): an absolute directory into which the model
  also writes `model_stage0.onnx`, `model_stage1.onnx`, and `split_manifest.json` for inspection. Invalid paths (including
  relative paths) skip the best-effort dump with a warning, not model loading. Each file is opened atomically in
  create-new mode: an existing file or a concurrent writer can never be overwritten.

The preflight resolves the pipeline specification once (an `"auto"` that finds fewer than two eligible GPUs resolves to
no pipeline) and stores the resulting device pair in `model.qwen38_graph.pipeline_devices`; the KV cache policy, the
session creation and the runtime profiles all follow that stored layout, so a single visible GPU keeps the single-GPU
elastic KV cache.

When `pipeline_devices` is active, `PreflightQwen38GraphModelConfig` rewrites the primary decoder and `dflash2`
CUDA provider `device_id` to `stage1_device_id_`, and `ApplyRuntimeProfileForSelectedDevice` permits that
non-zero primary `device_id` without requiring `CUDA_VISIBLE_DEVICES` remapping.

## Dynamic VRAM- and profile-guided split planning

Before creating either `OrtSession`, `InspectQwen38OnnxLayerFootprint` scans the wire-format protobuf framing
of `model.onnx` (supplemented by `Model::GetGgufInitializerByteSizes()` for GGUF packages) without reading
multi-gigabyte external weight payloads from disk. For each layer $l \in [0, L)$, it computes:

- `dense_weight_bytes[l]`: attention/GDN projections, norms, router, and shared-expert initializers.
- `moe_expert_bytes[l]` and `moe_base_bytes[l]`: routed expert weights (`QMoE` or `MoEPacked`) and fixed GPU
  lookup-table overhead.
- `kv_state_bytes[l]`: per-layer KV cache, QSA `index_key`, and recurrent/conv/indexer ping-pong bank slices at
  the target `kv_capacity`.
- `pre_layer_dense_bytes` and `post_layer_dense_bytes`: embedding (zeroed when UVA host-mapped) and final
  norm + `lm_head` weights.

`PlanQwen38DualGpuSplit` then evaluates candidate cuts $k \in [2, L - 2]$ against live `cudaMemGetInfo` free
VRAM on both GPUs (`stage0_gpu.free_vram_bytes`, `stage1_gpu.free_vram_bytes`):

1. **Asymmetric post-session reserves**:
   - **Stage 0 reserve**: $\sum_{l < k} \text{kv\_state}[l] + \text{chunk\_act}_0 + \text{wddm\_margin}_0$,
     where $\text{chunk\_act}_0 \approx 192\text{ MiB per }1024\text{ prefill tokens}$ (no `lm_head`).
   - **Stage 1 reserve**: $\sum_{l \ge k} \text{kv\_state}[l] + \text{dflash\_bytes} + \text{chunk\_act}_1 + \text{wddm\_margin}_1$,
     where $\text{chunk\_act}_1 \approx 608\text{ MiB per }1024\text{ prefill tokens}$ (includes BF16
     `[1, chunk, vocab_size]` `lm_head` logits workspace) and $\text{dflash\_bytes} = 1024\text{ MiB}$ when
     `dflash2` is configured.
2. **Per-stage MoE budget**:
   Each stage must satisfy $\text{free\_vram}_s > \text{dense}_s + \text{reserve}_s + \text{working}_s + \text{moe\_base}_s$.
   Remaining VRAM up to $\text{full\_moe}_s$ forms $\text{exp\_budget}_s$.
3. **Popularity-weighted cost model**:
   When `expert-profile.bin` (`STRP` v1 header, 4-byte or 8-byte ranked `(layer, expert)` entries) is present,
   `PlanQwen38DualGpuSplit` simulates greedy slot admission into Stage 0 ($l < k$) and Stage 1 ($l \ge k$)
   weighted by an empirical Zipfian routing distribution $w(r) = (r + 64)^{-0.55}$, minimizing:

   $$\text{cost}(k) = C_{\text{miss}} (1 - M_{\text{held}}(k)) + k \cdot t_{\text{layer},0} + (L - k) \cdot t_{\text{layer},1} + \lambda \left|\frac{\text{exp\_budget}_0}{\text{full\_moe}_0} - \frac{\text{exp\_budget}_1}{\text{full\_moe}_1}\right|$$

   Without a profile file, `PlanQwen38DualGpuSplit` falls back to maximizing total weighted resident MoE
   fraction $(\text{exp\_budget}_0 + \text{exp\_budget}_1) / (\text{full\_moe}_0 + \text{full\_moe}_1)$ with
   fractional VRAM balance.
4. **Live post-dense ORT admission**:
   Both sessions set `"session.moe.offload.device_expert_bytes" = "auto"` alongside their computed per-stage
   `"session.moe.offload.reserve_device_bytes"` and `"session.moe.offload.device_working_bytes"` (`384 MiB` on
   `< 15 GiB` GPUs, `560 MiB` on `>= 15 GiB` GPUs), so `QMoESessionController` admits the exact live VRAM left
   after each stage's dense initializers finish loading.

## Wire-format ONNX graph partitioning contract

`SplitQwen38OnnxModel` partitions a unified Qwen3.8 `ModelProto` at `cut_idx` (the first node referencing
`layers.<split_layer>`) directly at the protobuf wire level, requiring no `libprotobuf` schema dependency:

1. **Node assignment**:
   - `capture.seqlens_k` (`Add(committed_length, sequence_length_minus_one)`): duplicated into **both** Stage 0
     and Stage 1 so each stage computes its scalar device sequence length locally without an extra scalar copy.
   - `past_position_ids -> present_position_ids` (`Identity`): placed exclusively in **Stage 1**.
   - Nodes before `cut_idx`: placed in **Stage 0**.
   - `dflash_aux/layer_<L>/*`: placed in **Stage 0** if and only if its input residual tensor was already
     produced in Stage 0 (`HyperConnectionLowRankMix` at the start of Layer $L + 1$ produces Layer $L$'s
     post-mix 4-branch residual, so tap $L$ belongs to Stage 0 iff $L + 1 < \text{split\_layer}$). Running the
     4-branch `ReduceMean` on Stage 0 shrinks each Stage 0 DFlash tap **4x** (`10240 -> 2560` BF16 elements per
     token) before crossing PCIe.
   - All remaining nodes (`layers.<split_layer> .. layers.<L-1>`, remaining `dflash_aux` taps + `Concat`, final
     norm, `lm_head`, and `SpeculativePrefixCommit`): placed in **Stage 1**.
2. **Bridge tensors (`bridge_specs_`)**:
   - Every tensor produced in Stage 0 and consumed in Stage 1 becomes a `GraphProto.output` of Stage 0 and a
     matching `GraphProto.input` of Stage 1.
   - Element type and trailing dimension are resolved from `GraphProto.value_info` when present, or from the
     Qwen3.8 operator contract (`[batch, sequence_length, 4 * hidden_size]` BF16 for the 4-stream hyper-connection
     residual, `[batch, sequence_length, hidden_size]` BF16 for reduced `dflash_aux` taps, `[1]` INT32 for
     validation scalars).
   - At decode verify width $R = 16$, the entire inter-GPU payload is `~328–368 KiB` per verify cycle.
3. **External initializers**:
   - Both stages set `session.model_external_initializers_file_folder_path` to the original package root so
     `model.onnx.data`, `gguf_small_weights.data`, and `.gguf` shards are referenced zero-copy in place.
   - GGUF initializers (`Model::AddGgufInitializers`) and UVA-mapped embeddings (`stage0_embed_values_`) are
     filtered to each stage's `stage0_initializers` / `stage1_initializers` set.

## Execution, synchronization, and state lifecycle

### Decode cycle (`RunTarget`)

Both Stage 0 and Stage 1 capture CUDA Graphs (`gpu_graph_id`) independently on their respective user compute
streams (`stage0_stream_` on `stage0_device_id_`, `stream_` on `stage1_device_id_`). Each decode/verify cycle
executes without host-blocking GPU synchronization between stages:

```mermaid
sequenceDiagram
    participant Host as Engine Thread
    participant S1 as Stage 1 Stream (GPU d1)
    participant S0 as Stage 0 Stream (GPU d0)

    Host->>S1: PrepRow / EmbedRows into stage1_row_dyn_arena_
    Host->>S1: cudaMemcpyPeerAsync(stage0.row_dyn_arena <- stage1_row_dyn_arena_)
    Host->>S1: cudaEventRecord(ev_inputs_ready)
    Host->>S0: cudaStreamWaitEvent(ev_inputs_ready)
    Host->>S0: session_target_stage0_.Run() [CUDA Graph replay]
    Host->>S0: cudaMemcpyPeerAsync(stage0.bridge_in_arena <- stage0.bridge_out_arena)
    Host->>S0: cudaEventRecord(ev_stage0_done)
    Host->>S1: cudaStreamWaitEvent(ev_stage0_done)
    Host->>S1: session_target_.Run() [CUDA Graph replay + SpeculativePrefixCommit]
```

- All dynamic per-step inputs (`input_ids`, `position_ids`, `committed_length`, optional `inputs_embeds`, and
  `ple_embeddings.<layer>`) are packed into a single 256-byte-aligned contiguous `stage1_row_dyn_arena_[r]` so
  Stage 1 -> Stage 0 input handoff requires **one** `cudaMemcpyPeerAsync` (`~40–125 KiB`).
- All Stage 0 -> Stage 1 bridge outputs (`4-stream residual` + Stage 0 `dflash_aux` taps) are bound into a
  single 256-byte-aligned contiguous `bridge_out_arena[r]` / `bridge_in_arena[r]` so Stage 0 -> Stage 1 handoff
  requires **one** `cudaMemcpyPeerAsync`.
- At model load, `qwen38_plane_enable_peer_access` enables bidirectional hardware P2P DMA (`NVLink` or PCIe
  `BAR1`) whenever `cudaDeviceCanAccessPeer` reports support, and cleanly falls back to driver-staged
  `cudaMemcpyPeerAsync` on non-P2P topologies (such as consumer WDDM GPUs).
- Every cross-device host call is wrapped in `ScopedPlaneDevice`, guaranteeing that the calling thread's active
  CUDA device is restored to `stage1_device_id_` even if an exception unwinds the stack.

### Unified chunked prefill (`FastAppend`)

- **Short prompts ($n \le \text{chunk}$)**:
  1. Stage 1 computes `ple_rows` on `stream_`, copies `input_ids`, `idx` metadata, and `ples` to Stage 0 via
     `cudaMemcpyPeerAsync`, and records `ev_inputs_ready`.
  2. Stage 0 waits on `ev_inputs_ready`, runs `session_target_stage0_` eagerly (`gpu_graph_id = "-1"`), commits
     its Stage 0 recurrent bank (`banks[1] -> banks[0]`), peer-copies the `[1, m, *]` bridge arena to Stage 1,
     and records `ev_stage0_done`.
  3. Stage 1 waits on `ev_stage0_done`, runs `session_target_` eagerly, commits Stage 1 `banks_[0]`, and feeds
     `aux_hidden_states` into `DFlash2` when within the drafter's sliding context window.
- **Multi-chunk pipelined prompts ($n > \text{chunk}$, default `ORT_QWEN38_PIPELINE_PREFILL=1`)**:
  - `PrefillChunkTokens()` scales to `min(max_safe, chunk * 8)` when the Stage 0 pipeline worker is active so
    `Qwen38GraphSession` delivers multi-chunk batches into `FastAppend`, which decomposes them into full `chunk`-sized
    (`4,096` / `8,192`) pipeline stages across two ping-pong slots (`b = c & 1`) without multiplying cold-expert
    PCIe wave transfers.
  - A persistent Stage 0 worker thread (`s0_worker`) drives `session_target_stage0_->Run()` on `stage0_device_id_`
    concurrently while the main thread drives `session_target_->Run()` on `stage1_device_id_`, overlapping
    **Stage 0 chunk $c + 1$** with **Stage 1 chunk $c$** across both GPUs and independent PCIe links without
    holding the process-wide `Qwen38OrtEnvScope` lock (`800–950 tok/s` across `8K`–`64K` on `RTX 3060 + RTX 5060 Ti`).

### Demand-paged CUDA VMM KV cache & elastic MoE expert slabs

- When CUDA Driver VMM (`qwen38_plane_vmm_*`) is supported on the host (`ORT_QWEN38_VMM_KV=1` default) and
  `kv_capacity` exceeds the initial `8,456`-token watermark (`ORT_QWEN38_VMM_INITIAL_TOKENS`), `BuildTarget()`
  and `BuildStage0Target()` reserve the full `kv_capacity` virtual address space via `PlaneVmmTensor`
  (`cuMemAddressReserve`) while mapping physical `2 MiB` pages only for active `(head, position)` slices.
- When paired with an `onnxruntime_providers_cuda` build exporting `OrtCudaMoeSetDeviceElasticReclaimBytes`,
  both Stage 0 and Stage 1 size their initial MoE offload `reserve_device_bytes` for the `8K` watermark and pass
  `session.moe.offload.elastic_reclaim_bytes` for maximum KV growth. As `EnsureKvPhysicalCapacity` expands KV
  watermarks on long turns, ORT unmaps tail read-only VMM expert pages (`d_expert_to_slot[e] = -1`, zero D2H
  copy) without recapturing CUDA Graphs, and `Reset()` shrinks KV pages back to the `8K` floor and restores
  elastic GPU experts.

### Speculative state replay, prefix snapshots, and reset

- **Compact state-update replay (`ReplayStateUpdatesSlot`)**: When a verify step of width $R$ accepts fewer than
  $R$ tokens (`kept_count < verify_rows_`), `ReplayStateUpdatesSlot` launches `qwen38_plane_replay_state_updates`
  on **both** `stage0_->stream` (for layers $< \text{split\_layer}$) and `stream_` (for layers $\ge \text{split\_layer}$),
  keeping recurrent GDN states, causal conv states, and QSA `index_buffer` / `index_lengths` identical across
  both stages.
- **Prefix caching (`CapturePrefix` / `RestorePrefix`)**: Single-slot prefix snapshots capture Stage 1's state
  through `StateCheckpointDescription` (`PrefixSnapshotCache`) and capture Stage 0's active sequence slices
  (`stage0_->store` and `stage0_->shared` up to `ledger_.Length()`, plus `stage0_->banks`) into host buffers on
  `PrefixState` after synchronizing `stage0_->stream`. `RestorePrefix` restores both stages atomically before
  resuming prefill or decode.
- **Reset & teardown (`Reset`, `ResetSlot`, `Drain`, `DestroyDecodeState`)**: `Drain` synchronizes both
  `stage0_->stream` and `stream_`; `Reset` and `ResetSlot` zero KV/shared stores, recurrent banks, and muted
  indexer lengths on both GPUs; `DestroyDecodeState` releases Stage 0 and Stage 1 `OrtIoBinding`s and CUDA events
  before destroying `session_target_stage0_` and `session_target_`.
  Stage 0 and prefill events have move-only `PlaneEvent` owners from creation, so a later setup failure also releases
  every earlier event on its creating device, even before the partially initialized state is published to the engine.

## Current limitations and error contracts

Invalid configurations fail deterministically during `PreflightQwen38GraphModelConfig` or `Qwen38GraphModel`
construction before running inference:

- **CUDA EP required**: Non-CUDA execution providers throw `std::runtime_error` when `pipeline_devices` is set.
- **Updated plane exports required**: Loading a legacy standalone `qwen38_plane` binary that predates the
  multi-GPU exports (`SupportsMultiGpu() == false`) throws `std::runtime_error` naming the plane library path.
- **Single request slot (`max_batch_size == 1`)**: Multi-slot batching (`max_batch_size > 1`) is currently
  rejected when `pipeline_devices` is active.
- **Unified target graph required**: Packages with a separate disaggregated `model.qwen38_graph.prefill.dense.filename`
  are rejected; all unified RC5/RC6 `QMoE` and GGUF `MoEPacked` packages are supported.
- **Distinct visible GPUs and sufficient combined VRAM**: Specifying duplicate, negative, malformed, or
  invisible device IDs, or requesting a `split_layer` outside `[1, num_layers - 1]` or beyond available VRAM,
  throws `std::invalid_argument`, `std::out_of_range`, or `std::runtime_error` with an actionable message.

## Reference benchmark summary (`RTX 3060 12 GB sm_86` + `RTX 5060 Ti 16 GB sm_120`)

Measured on Windows 11 (`64 GB` DDR4, PCIe Gen3 x8 per GPU, `"pipeline_devices": "1,0"`, demand-paged CUDA VMM KV
cache + pipelined `4,096`-token prefill, greedy lossless DFlash2 speculative decoding):

| Model Package | Context | 1-GPU Prefill / Decode (`tok/s`) | 2-GPU Prefill (`tok/s`) | 2-GPU Decode (`tok/s`) | Peak VRAM (`5060 Ti` / `3060`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `RC6 2b375` (`QMoE`, `model_int8kv.onnx`) | 8K | 651.7 / 26.96 | **797.0 (`1.22x`)** | **35.77 (`53.57`–`66.72` warm)** | 15,676 / 11,657 MiB |
| `RC6 2b375` (`QMoE`, `model_int8kv.onnx`) | 32K | 622.2 / 25.81 | **854.9 (`1.37x`)** | **31.59 (`1.22x`)** | 15,276 / 11,783 MiB |
| `RC6 2b375` (`QMoE`, `model_int8kv.onnx`) | 64K | 620.2 / 15.87 | **879.6 (`1.42x`)** | **29.12 (`46.33` multi-turn, `1.83x`)** | 15,046 / 12,030 MiB |
| `UD-IQ3_XXS` (`GGUF MoEPacked`, `model.onnx`) | 8K | 598.0 / 19.96 | **814.2 (`1.36x`)** | **29.48 (`40.72`–`45.62` warm)** | 15,112 / 12,021 MiB |
| `UD-IQ3_XXS` (`GGUF MoEPacked`, `model.onnx`) | 32K | 575.9 / 20.95 | **904.4 (`1.57x`)** | **29.39 (`1.40x`)** | 15,116 / 11,966 MiB |
| `UD-IQ3_XXS` (`GGUF MoEPacked`, `model.onnx`) | 64K | 565.0 / 16.43 | **909.1 (`1.61x`)** | **26.52 (`32.16` multi-turn, `1.61x`)** | 15,402 / 11,919 MiB |
