# GenAI Engine Benchmark

Native benchmark harness for the ONNX Runtime GenAI engine. Scenarios are described in a JSON config
and results are written to per-scenario JSON files.

See [benchmark-design.md](docs/benchmark-design.md) for the architecture and
[benchmark-requirements.md](docs/benchmark-requirements.md) for the metrics contract.

**Note:** currently hardcoded for linux platform, tested on a100 linux-x64 vm

## Environment setup

Create and activate a Conda environment, then install the Python dependencies used by the
ONNX Runtime GenAI build and the `patchelf` utility required to rewrite the staged libraries'
RPATH:

```bash
conda create -n engine-benchmark-venv python=3.11 -y
conda activate engine-benchmark-venv

python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pip install -r benchmark/requirements.txt

python --version
patchelf --version
```

The benchmark requirements file must be installed because it provides the `patchelf` dependency
used while staging the benchmark's runtime libraries.

Run these commands from the `onnxruntime-genai` repository root. The CUDA Toolkit and a C++20
compiler must also be installed separately for a CUDA build.

## Build

Opt in with `--build_engine_benchmark`; it is not built by default:

```bash
python build.py --update --build --config RelWithDebInfo --parallel --skip_tests --skip_examples \
  --build_engine_benchmark --cuda_home <cuda_home>
```

The build stages the benchmark's runtime dependencies next to the executable in
`build/Linux/RelWithDebInfo/benchmark/engine/`:

- ONNX Runtime and the CUDA plugin EP, downloaded at the versions pinned in
  `tools/python/util/dependency_resolver.py` and cached under `benchmark/engine/dependencies/`
- the locally built `libonnxruntime-genai.so` and `libonnxruntime-genai-cuda.so`

Delete the `dependencies/` folder to force a re-download after changing the pinned versions.

`patchelf` must be on `PATH` (`pip install patchelf`) so the staged GenAI libraries load the pinned
ONNX Runtime rather than the one baked into their build-time RPATH.

### Prefix-cache and scheduler microbenchmark

The model-free prefix-cache benchmark and CPU scheduler benchmark are built into
`engine_unit_tests` and disabled during normal test runs. Build the tests in `Release` or
`RelWithDebInfo`, then run:

```bash
build/Linux/Release/engine_unit_tests \
  --gtest_also_run_disabled_tests \
  --gtest_filter='PrefixCacheBenchmark.*:SchedulerBenchmark.*'
```

`PrefixCacheBenchmark` fills a 16,384-block cache with 128 independent 4,096-token prefixes before
timing cold misses, partial hits, and full hits. `SchedulerBenchmark` reports the CPU time spent
planning steady-state decode steps at batch sizes 1, 8, and 32. That planning time is one component
of inter-token latency; use the model-backed `decode_baseline` scenario for end-to-end inter-token
latency, which also includes model execution, sampling, synchronization, and event delivery.

### Recompute-preemption serving microbenchmark

The same test executable includes a disabled production-policy serving benchmark:

```powershell
.\build\Windows\Release\Release\engine_unit_tests.exe --gtest_also_run_disabled_tests --gtest_filter=RecomputePreemptionBenchmark.*
```

Use the equivalent executable path on Linux. The workload submits two long Requests followed by six
short ones under an identical two-block, 64-slots-per-block budget. Completed Requests are closed,
as in a serving application. It compares wait-only behavior with quantum-one and quantum-eight
opt-in policies, including the new committed-step aging.

TTFT covers the six short arrivals; ITL covers every generated sequence. Output includes both
deterministic model-invocation-step latencies and measured CPU host milliseconds, host tokens/s,
completions, query tokens, nonresident scheduler wait, published preemptions, committed recomputed
tokens and long-request slowdown. Event-drain-only API calls do not advance model-step time.
Five measured repetitions follow warm-up.

Only model execution is replaced by scripted logits. These wall-clock results measure host policy,
cache, Search and event-processing overhead, not attention kernels or deployed LLM throughput.
Real-model/provider qualification and model-backed serving measurements remain separate.

## Run

```bash
export LD_LIBRARY_PATH=<cuda_home>/lib64:$PWD/build/Linux/RelWithDebInfo/benchmark/engine

python benchmark/engine/run.py \
  --executable build/Linux/RelWithDebInfo/benchmark/engine/engine_benchmark \
  --config benchmark/engine/configs/config.json \
  --out benchmark/engine/out \
  --cuda_visible_devices 0,1,2,3
```

Use `run.py` for configs containing multiple scenarios. It runs each entry in a separate
`engine_benchmark` process, so CUDA, ONNX Runtime allocators, and the paged-cache capacity check
start cleanly for every scenario. The wrapper preserves numbered result files such as
`decode_baseline_results_001.json` and `long_prefill_results_002.json`.

For a single scenario, the executable can still be run directly:

```bash
build/Linux/RelWithDebInfo/benchmark/engine/engine_benchmark \
  --config benchmark/engine/configs/config.json \
  --out benchmark/engine/out
```

To run scenarios in parallel across selected GPUs, pass a comma-separated list. Each scenario
waits for an available GPU, acquires its per-GPU slot, and receives that GPU through
`CUDA_VISIBLE_DEVICES`, so no scenario uses more than one GPU:

```bash
python benchmark/engine/run.py \
  --executable build/Linux/RelWithDebInfo/benchmark/engine/engine_benchmark \
  --config benchmark/engine/configs/config.json \
  --out benchmark/engine/out \
  --cuda_visible_devices 0,1,2,3
```

The runner requires `--executable`, `--config`, `--out`, and `--cuda_visible_devices`. Verbose
child benchmark output is opt-in with `--verbose`.

## Configuration

The `configs/` directory contains the complete matrix in `config.json`, individual scenario
matrices in `decode-baseline.json`, `long-prefill.json`, `mixed-workload.json`,
`capacity-pressure.json`, and `continuation.json`, and a smoke test in `smoke-test.json`.
`qwen3.8-27b-amdgpu-dflash2-4k.json` and `qwen3.8-27b-amdgpu-dflash2-32k.json` run Qwen3.8-27B
INT4 with DFlash2 on the AMDGPU EP; update their `model_path` values to your exported models.
`decode-baseline-forced-generation.json` is a `decode_baseline` matrix that sets
`force_generation_tokens`, so every request generates exactly `generation_tokens`. It is not part
of `config.json`.

Each config is a list of scenario entries:

```json
[
  {
    "scenario": "decode_baseline",
    "concurrency": 1,
    "prompt_length_k": 4,
    "model_path": "/models/qwen2.5-0.5b-instruct",
    "execution_provider": "cuda",
    "execution_provider_library": "build/Linux/RelWithDebInfo/libonnxruntime_providers_cuda.so",
    "generation_tokens": 64
  }
]
```

| Field | Notes |
| --- | --- |
| `scenario` | `decode_baseline`, `long_prefill`, `mixed_workload`, `capacity_pressure`, or `continuation`. |
| `concurrency` | Requests issued per run. One of 1, 2, 4, 8; `long_prefill` requires 1. |
| `prompt_length_k` | RULER prompt length in thousands of tokens; active decode length for `mixed_workload`. Required by scenarios that use it and rejected by `capacity_pressure`, which has a fixed prompt profile. |
| `alternate_prompt_length_k` | Optional `long_prefill` mode for adaptive DFlash2. Set `prompt_length_k` to 4 and the alternate to 32, 64, or 128. Requires an even `measured_runs` and at least nine generated tokens. |
| `model_path` | Folder containing the ONNX model and `genai_config.json`. |
| `execution_provider` | e.g. `cuda` or `amdgpu`. `amdgpu` is built in and needs no `execution_provider_library`; its backend and provider options come from the model's `genai_config.json`. |
| `execution_provider_library` | Path to the provider plugin. Required for `cuda`, registered once per process. |
| `generation_tokens` | Tokens generated per request. |
| `force_fixed_generation_length` | For `decode_baseline`, request exactly `generation_tokens`, suppressing early EOS. Defaults to false; requires a backend that supports minimum generated tokens. |
| `require_speculation` | For `long_prefill`, require speculative work and no DFlash2 failures or disables on every run, including warmup. Defaults to false for target-only runs. |
| `force_generation_tokens` | Optional, default `false`. `decode_baseline` only. When `true`, each turn sets a minimum of `generation_tokens` generated tokens, so an end-of-sequence token cannot end a request early. Without it, a request that finishes early fails the run. The execution backend must support a per-turn minimum; otherwise the turn is rejected. |

`decode_baseline`, `long_prefill`, and `mixed_workload` truncate a RULER prompt that would leave no
room for generation within the model-configured session limit, reporting both requested and actual
token counts.
`capacity_pressure` does not truncate; over-ceiling prompts are reported as rejected admissions.

For `long_prefill`, TTFT starts after `BeginTurn` and ends at the first token event. Decode TPS
excludes that first token and uses the time between the first and last token events.
`speculative_stats_per_run` reports counter deltas for measured requests, excluding warmup.

`configs/dflash2-mixed-context.json` alternates 4K and 32K requests, one at a time on the same
Engine (including warmup). Set the paths to a paged DFlash2 package that opts into adaptive
drafting and to the selected provider plugin if required. Actual tokenized lengths must keep
decode on opposite sides of 16K; the scenario fails if speculation or adaptive width choices
are missing. `contexts_per_run` labels the measured runs. `by_context` reports aggregate decode
tokens/s (total tokens after TTFT divided by total first-to-last-token time) and a histogram of
the published 2-, 4-, and 7-draft choices. `speculative_stats_per_run` shows the same counts per
request, including choices issued during prefill or before a CUDA graph is warm; those choices
are not necessarily timing samples. Prompt text and greedy settings repeat deterministically,
so compare width distributions, throughput, and generated token IDs under the same model,
provider, and warmup settings.

For `decode_baseline`, `scenario_metrics.decode_tps` is a per-request, decode-only rate: generated
tokens after the first divided by the time from the first to the last token event. `decode_ms` and
`decode_token_counts` provide the corresponding intervals and counts; a request with fewer than two
generated tokens has a null rate. Arrays are ordered by measured run, then request. The existing
`tokens_per_s` metric is end-to-end throughput including prefill and is not decode-only throughput.

`mixed_workload` runs one long-prefill request alongside active decode requests. The full and
focused matrices request a 128K prefill at concurrency 4 and 8; the prompt is capped to leave room
for generation within the model's configured session limit. The smoke test uses the smallest 0.5B,
concurrency-4 entry. In this scenario, the long-prefill request is intentionally capped to one
generated token while decode requests keep `generation_tokens`; this keeps the prefill request from
pushing max-length/context usage into unstable CUDA/KV-pressure territory while still measuring
prefill-vs-decode interference.

`continuation` runs three appended turns for each logical request. Each turn submits the previous
turn's generated tokens as part of the next prompt, so the benchmark measures session-cache reuse
under concurrency 4 and 8.

`capacity_pressure` submits eight concurrent prompts that ramp from 32K toward 128K. This first
version measures explicit admission under memory pressure: admitted requests generate one token,
and rejected admissions are reported in `scenario_metrics`. Preemption is intentionally not modeled
yet and will be added in a later benchmark iteration.

## Adding a scenario

Scenarios self-register with `ScenarioBase::Create`, so the dispatcher needs no changes:

1. Create `scenarios/my_scenario.h`/`.cpp` with a class inheriting `ScenarioBase` (see
   `decode_baseline.h`/`.cpp` for reference).
2. At file scope in the `.cpp`, add:
   ```cpp
   static const ScenarioBase::Registrar<MyScenario> kRegistrar("my_scenario");
   ```
3. Add both files to `engine_benchmark_srcs` in `CMakeLists.txt`.

A config entry with `"scenario": "my_scenario"` will then dispatch to it automatically.

## Output

```
out/
└── decode_baseline_results_001.json
```

Each result file contains the run status, config metadata, TTFT / inter-token latency percentiles,
per-request records, and scenario-specific metrics.

`decode_baseline` reports these latency metrics:

- `ttft_ms`: per request, from the start of the run (all requests are submitted together) to the
  first generated token, so it includes queueing behind other requests' prefill.
- `inter_token_latency_ms`: every gap between consecutive tokens of a request, pooled over all
  requests and measured runs, summarized as `p50`, `p95` and `mean`. Tokens that arrive in the same
  engine step contribute zero-length gaps.
- `tpot_ms` (per request in `raw_requests`): the mean of that request's gaps, which is
  `(last token time - first token time) / (generated tokens - 1)`. The first token is excluded.
- `tokens_per_s` (in `scenario_metrics`, one value per run): all generated tokens divided by the wall
  time of the run, including prefill. It is not a decode-only rate; `1000 / tpot_ms` gives a
  request's own decode rate.

Device memory is sampled on a background thread while the scenario runs. NVML is loaded lazily, so
`peak_device_memory_mb` and `steady_state_device_memory_mb` are 0 on machines without an NVIDIA
driver. When the driver reports per-process usage those numbers are attributed to this process;
otherwise they are the device-wide growth since before the model was loaded, so run on an otherwise
idle GPU for meaningful values. Note that ONNX Runtime and the CUDA driver cache allocations, so
these measure reserved rather than live memory.
