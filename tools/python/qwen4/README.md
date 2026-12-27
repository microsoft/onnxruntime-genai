# Qwen3.8-Flash CUDA-graph decode with MTP and DFlash2 speculation through the GenAI Engine

`model.type = "qwen4_graph"` runs the Qwen3.8-Flash-Next static-capture graphs (fixed in-place KV, a recurrent-state bank
ring, a device-side draft -> verify -> commit loop with an MTP head and, in the DFlash2 packages, a DFlash2 drafter) behind the
**Engine API** (`og.Engine` / `OgaEngine`). The Engine hosts it as a static backend that selects its own tokens (see "Static
backend that selects its own tokens" in `docs/paged_attention_engine.md`): the device holds `model.qwen4_graph.max_batch_size`
slots (default 1), and one Engine step is one prompt chunk or one whole cycle that commits up to S greedy tokens (S = 2 for MTP(1),
up to 8 for DFlash2); EOS, limits, stop strings, turns, cancellation and statistics are the Engine's. There is no Generator API
support for this model type.

## Build

CUDA builds require a toolkit with C++20 support and a host standard library providing `std::atomic_ref`
(GCC 11+ with libstdc++, or Visual Studio 2022). GCC 8/9 are not supported, including when selected separately
as nvcc's host compiler. Configuration probes this feature through the CUDA compiler for both the built-in
and standalone plane.

```bash
cmake ... -DUSE_CUDA=ON                                  # Linux + CUDA; the plane is compiled into onnxruntime-genai-cuda
make onnxruntime-genai onnxruntime-genai-cuda python
```

The CUDA data plane (`src/qwen4_plane`: per-row input preparation with the host-registered PLE gather, argmax, verify epilogue,
head launch preparation, INT8 embedding rows) is compiled into `onnxruntime-genai-cuda`, which the model loads next to GenAI;
GenAI itself never links the CUDA runtime for it. `-DENABLE_QWEN4_PLANE=ON` additionally builds a standalone
`libqwen4_plane.so`, which `model.qwen4_graph.plane_library` can name (a path inside the model folder; an empty value or a
missing file selects the built-in plane). The model needs the plugin CUDA EP (`og.register_execution_provider_library`) and an ORT
whose CUDA provider supports the S=2 target graphs and `arena_extend_strategy=kSameAsRequested`, plus the custom-op libraries of
the export (all listed in `session_options.custom_ops_libraries`, resolved inside the model folder).

### Real-plugin regression gates

`test/python/test_qwen4_graph_lifecycle.py` includes opt-in attention parity gates, not just synthetic KV storage tests.
Use a unified-prefill exported package containing `DynamicSparseAttention`, a matching GenAI build from this tree,
and its CUDA Plugin/custom-op libraries. Set `ORT_QWEN4_TEST_MODEL` and `ORT_QWEN4_TEST_CUDA_PLUGIN`;
set `ORT_QWEN4_TEST_PIPELINE_DEVICES=1,0` for the two-GPU gate (Stage 0 on GPU 1, Stage 1 on GPU 0).
Set `ORT_QWEN4_TEST_BATCH_MODEL` to a 40-layer compact-state export to also exercise the status binding with two requests,
and with three requests whose middle one finishes first (an inactive slot between two active ones).
Set `ORT_QWEN4_TEST_BOUNDARY_MODEL` to a default procedural export (no `--max-context-length`) to decode up to the context
limit; optionally set `ORT_QWEN4_TEST_LEGACY_BOUNDARY_MODEL` to the same export made without the lookahead rows, which must fail.

```bash
python -m pytest test/python/test_qwen4_graph_lifecycle.py -k "cold_cache_attention or multichunk_prefill or batched_status_binding" -v
```

The gates compare greedy output across two consecutive requests, with a 293-token prompt split into three chunks
(128/128/37), then 32 generated tokens. The cold-cache gate compares all-device KV with a 64-token resident window
and verifies that all exported QSA layers stream; the pipeline gate compares one GPU with two GPUs with prefill overlap
enabled. Runtime logs must confirm the selected paths, so silently disabling streaming/pipelining cannot pass.
These tests load the real package sequentially and need exclusive GPU capacity; unset variables skip the corresponding
gate. Missing/incompatible artifacts after opting in are failures, not passes. Diagnostic split dumps use atomic
create-new files and remain best-effort, including when their environment path is invalid.

## External artifacts

The Engine backend, the plane library and these scripts are in this repository. What a package needs on top is not:

| artifact | where it comes from |
| --- | --- |
| custom-op libraries of the exported graphs (fused attention, hyper-connection, GEMM, fold and MTP-head ops, guarded DSA and packed QSA indexer; domains `qwen.capture`, `qwen.fused*`, `qwen.static`, `qwen.mtp`) | build them from https://github.com/tianleiwu/qwen4-flash-ops (`sm_90` builds) and list them in `session_options.custom_ops_libraries` of the package (resolved inside the model folder) |
| the exported static-capture graphs (target, MTP head, and for the v12b stack the folded, dense, head-R2 and head-KV graphs plus `weights_pool.txt` and the QSA constants) | exported from the Qwen3.8-Flash-Next NVFP4 checkpoint together with the libraries above; see "Package" for the layout the scripts expect |
| a CUDA execution provider that supports the S=2 target graphs, NVFP4 MoE and `arena_extend_strategy=kSameAsRequested` | the plugin CUDA EP, registered with `og.register_execution_provider_library` (`--provider`, `$QWEN_PROVIDER` or `<package>/provider/`; one provider path per process) |
| `libqwen4_plane.so` (optional) | `make qwen4_plane` of this tree (`-DENABLE_QWEN4_PLANE=ON`); without it the model uses the plane built into `onnxruntime-genai-cuda` |
| natural-text pools for the benchmark and gate prompts | any natural text of at least ~40k tokens, as `--text-pool` (and `--prose-pool` for the gate's `prose` case; or `$QWEN4_TEXT_POOL` / `$QWEN4_PROSE_POOL`): a text file or a `.npy` of token ids |
| reference streams for the identity gate | a recording of the same prompts from another runner, or of this backend with `--no-mtp` / `--force-reject` (see `engine_gate.py`) |
| research inputs of `mmlu_engine_eval.py`, `lcb_engine_eval.py` and `test_plane_kernels.py` | the research helper modules (`eval_lib`, `eval_mcq_genai`; `$QWEN4_EVAL_PATHS` or `PYTHONPATH`), the MMLU-Pro and LiveCodeBench prompts, samples and tests, an HF checkpoint folder, and for the kernel tests `mobius`, `torch` and the research runner; the other scripts need none of them |

## Package

A package is a model folder: `genai_config.json` with `model.qwen4_graph`, `target/`, `mtp_head/`, `libs/`, `ple/` +
`ple_table.txt` and the tokenizer files; the v12b stack below adds its own graphs. Every script takes the folder as its first
argument and overlays config values for the run: `--no-mtp` is `mtp.enabled=false` (the plain S=1 graph decode) and
`--prefill steps|fast` is `prefill.enabled`. Config overlays append to `eos_token_id`, so a fixed-length benchmark ("ignore EOS")
needs its own package whose stop id is an ordinary id that is never generated (`248319`).

`--no-mtp` requires a non-folded package with compatible S=1 graphs. The tools reject this mode when the effective
`fold.enabled` is true (including v12b/rc4/rc5 folded packages). For a folded package's greedy identity reference, record
`engine_gate.py --force-reject`; forced rejection keeps the folded execution path and does not measure S=1 performance.

## v12b stack: folded cycle + fast prefill + shared weights

With `model.qwen4_graph.fold.enabled` the decoder session is the **fold** model (verify S=2 body + MTP head + glue): one CUDA-graph
launch per cycle, the cycle record is published mid-graph into a pinned ring that `WaitCycle` spins on. A standalone R=2 head
session (`fold.head_r2`) serves the prompt context and the first draft. With `prefill.enabled` the prompt goes through the dense
chunked prefill session (`prefill.chunk` tokens, default 8192; the Engine delivers the prompt in chunks of that size and the dense
state continues across the chunks), is handed over to the packed decode state in `BeginDecode` (KV rows, GDN state, conv / PLE
state, pooled compressed index keys; the `qwen4_plane` kernels `ple_rows`, `pool_keys`, `transpose_f32`) and the head KV is
prefilled in batches by the KV-only `prefill.head_kv` model. The initializers that several sessions share (`prefill.weights_pool`,
a text manifest) are loaded once to the device and handed to every session with `AddInitializer` (one copy of the weights).
`prefill.enabled=false` keeps the bit-exact muted-fold S=2-step prompt path (the token gate reference); the fast prefill is
tolerance level and not run-to-run reproducible. The test hook `ORT_QWEN4_FORCE_REJECT=1` (an environment variable of the process,
read once when the Engine is constructed; it is not a `genai_config.json` key) replaces every draft, so the stream is the no-MTP greedy
stream (a tree package verifies the root of its tree alone); `engine_gate.py --force-reject` and `mmlu_engine_eval.py --force-reject` set it for their Engine and clear an inherited value
otherwise.

### DFlash2 S=8 packages (rc4): `SpeculativePrefixCommit` contract

The `qwen4_graph` fold model of the DFlash2 packages commits each verified cycle with one
`com.microsoft::SpeculativePrefixCommit` node (ORT PR #33474; 3 <= `head_rows` <= 8). The runtime wires it as follows:

| Graph I/O | Binding |
|---|---|
| in `next_tokens`, `input_ids`, `validation.aggregate` | regular row inputs / target outputs |
| in `fold.ctl` (16 int64 per slot), `fold.ctx_commit` (2 per slot), `fold.ctx_a` (`2 * head_rows` per slot, slot stride 16), `fold.ptrs` | persistent device control block (`ctl_`, `ctx_commit_`, `ctx_a_`) and `{result ring address, ring size}` |
| out `fold.tail_done` (`head_c`, int32 `[batch]`) | allocated by the engine |
| out `fold.ctl_out` (`updated_ctl`), `fold.ctx_commit_out` (`updated_ctx_commit`) | **required**; bound in place over the same `ctl_` / `ctx_commit_` buffers as `fold.ctl` / `fold.ctx_commit` (the op is alias safe) so the state update is never lost |

`fold.ctx_b`, the rotary caches and the `head.capture.*` / `fold.sel` outputs of the rc3 node are gone; rc3 packages (10-input /
7-output node) are not loadable by this runtime. The same bindings apply to the target decode graphs (single slot, batched
`B = 2..max_batch`) and the unified prefill graphs (muted slot: the op rewrites the unchanged state in place). A package is
upgraded from rc3 with `scripts/qwen_flash_next/derive_rc4_from_rc3.py` of the packaging repo (no re-quantization).

## Engine usage

```python
og.register_execution_provider_library("CUDAExecutionProvider", PROVIDER_SO)
model = og.Model(og.Config(PKG))
engine = og.Engine(model)
buffer = engine.create_event_buffer(16)
request = engine.create_request()
turn = og.TurnOptions(request)
turn.set_do_sample(False)                  # greedy DFlash/MTP fast path; True uses lossless sampled DFlash2 (or target-only without DFlash2)
turn.set_max_generated_tokens(256)
request.begin_turn(prompt_tokens, turn)
while engine.has_pending_requests():
    for event in engine.run(buffer):       # one Run = one prompt chunk or one cycle (1-2 tokens)
        ...
```

## Scripts

All need a package; the ones that build prompts need a text pool (`--text-pool`, see above).

Calibration registers each dense/head-KV session's configured `custom_ops_library` and `custom_ops_libraries` before loading
its graph, resolving relative paths from the package and falling back to the decoder's libraries if neither field is set.
Graphs that take `inputs_embeds` run the package's CPU `model.embedding` graph with its configured input/output names:
dense prefill receives the prompt embeddings, and head-KV receives the shifted embeddings for tokens 1 through N-1.
The embedding graph is not loaded when both calibration graphs take `input_ids`.
Both output quantizations use `--method minmax` or `percentile`; MSE is rejected because its integer rounding objective does
not model FP8. Incomplete K/V layer pairs and non-finite captures, scales or statistics are rejected before either scale file
is written.

The gate requires an explicit `--prefill steps|fast` with `--reference`, and matching prompt hashes whenever the reference
provides them, in addition to checking prompt lengths. Prompt-length comparisons require equal, non-empty length sets.
MMLU and LiveCodeBench resume protocols record the effective (new or legacy spelling, see "Migrating from the `qwen38`
names") parsed `$QWEN4_OVERLAY_JSON` and any launcher host-expert byte budget;
MMLU also records `--force-reject`, while LiveCodeBench records the inherited `$ORT_QWEN4_FORCE_REJECT` hook. Changing these
settings requires a fresh output. Older protocol files without these fields also require a fresh output.
LiveCodeBench rejects prompts that leave no generation budget and requires disjoint, complete grading shards with matching
`.protocol.json` metadata (apart from the shard index). Evaluation wall time ends at turn completion, including EOS-first
turns; when the stop token is appended to the recorded count, decode timing includes the terminal EOS run.
Grading still saves accuracy when no decode interval, acceptance rounds or delivered first token can be measured:
unavailable aggregate performance metrics are JSON null.

`engine_behaviours.py` requires the single-slot baseline (`configured_max_batch_size=1`, `max_request_length=33024`); it rejects
other configurations before running probes. Its 20K prefill, 40K capacity and sequential queueing probes assume that baseline.
The decode benchmark requires `--new` to be at least 2 and reports cycle timing without speculative acceptance statistics
when no drafts were proposed. Stop-string probes use fresh tokenizer streams so split UTF-8 tokens match the Engine's text,
and lost-residency probes require the specific "no longer resident" diagnostic rather than accepting arbitrary exceptions.
Completed turn usage counters are owned snapshots, not references to the reused Engine event buffer.
`bench_ttft_engine.py` raises an explicit benchmark error if EOS arrives before any token is delivered; `smoke.py` reports the
completed zero-token turn with unavailable latency/throughput and raises on failed or capacity-blocked Engine events.

| script | purpose |
| --- | --- |
| `qwen4_engine_util.py` | helpers shared by the scripts: CUDA EP registration and model loading with config overlays (`$QWEN4_OVERLAY_JSON`), the natural-text prompt pools, and `run_turn` (one greedy turn through `og.Engine`); registers the DLL directories on Windows |
| `calibrate_qwen4_kv.py` | calibrate per-channel INT8 and FP8 KV-cache scales for the 12 target sparse-attention layers and 1 MTP-head sparse-attention layer; `--out` receives the `--quant-type` scales and the other quantization is written beside it under the name with the quantization token swapped (`kv_scales_int8_per_channel.json` -> `kv_scales_fp8_per_channel.json`, `scales.json` -> `scales.fp8_per_channel.json`), so the two files never collide (a collision is an error before any work) |
| `calibrate_qwen4_dense.py` | collect the input statistics for `build_package.py --int4-dense --dense-calibration` from calibration texts (section 3 of the package builder); needs PyTorch with CUDA and the `onnxruntime` package, with a plugin CUDA EP in `--provider` or `$QWEN_PROVIDER` |
| `smoke.py` | minimal example, prints the stream, speed and speculative statistics |
| `engine_gate.py` | token-identity gate: greedy streams of the gate prompts against a `--reference` (a recording of `--no-mtp` or `--force-reject`, i.e. MTP == no-MTP, or another runner's streams); `--prefill steps` must be identical, `--prefill fast` is checked for an equal first token, equal prompt length and an identical prefix of at least `--min-fast-prefix` tokens and reported as agreement statistics; EOS mode and `--ignore-eos` fixed length |
| `engine_behaviours.py` | (`--prefill steps\|fast`) stop tokens, limits, stop strings, cancel during prefill/decode, second request queued, continuation, rewind, capability errors, statistics |
| `bench_engine_mtp.py` | vLLM-protocol decode benchmark (exact prompt length, 256 new tokens, 1 warm-up + 3 runs, TPS = 255 tokens / time between first and last token); the acceptance statistics are the difference of the two full acceptance-length histograms taken around the run (rounds of different draft widths keep their own bins), and an inconsistent snapshot is an error |
| `bench_ttft_engine.py` | time to first token at several prompt lengths (+ optional MMLU-Pro prompt ids from `--mmlu-prompts`): begin_turn to the Run that delivers the token |
| `engine_prompt_lengths.py` | `run` the same greedy turns for 1 .. 20000-token prompts (dense chunk boundaries 8191/8192/8193, ...) with `--prefill steps` and `--prefill fast`, then `compare` (first token equal, shared prefix) |
| `mmlu_engine_eval.py` | MMLU-Pro 800 through the Engine (shards, resumable) and the MTP == no-MTP stream check (`--check-items`, `--force-reject`, `--compare`); a run stops before generating when an Engine prompt differs from the canonical prompt ids/text, and `--compare A B` (A an MTP run, B a `--force-reject` run) exits non-zero unless both cover the same items and every stream is identical |
| `lcb_engine_eval.py` | LiveCodeBench v6 (175 problems) through the Engine, generated in resumable `--shard K --shards N` runs; with `--grade --arms name=glob ...` the completed shards are graded in the `lcb-grader` Docker sandbox at each cap of `--caps` (default 16K and 32K) and the arms are compared with a paired exact McNemar test |
| `test_plane_kernels.py` | kernel tests of the plane's fast prefill kernels (`ple_rows`, `pool_keys`, `transpose_f32`) against the research implementations; uses ABI 3 and checks the PLE CUDA return status before inspecting outputs |
| `run_with_ram_budget.py` | runs a command (for example `bench_engine_mtp.py`) with a bounded host expert cache for a QMoE-offload package: the legacy `$ORT_QMOE_HOST_CACHE_MIB` / `$ORT_QMOE_HOST_CACHE_LAYERS` and `$QWEN4_HOST_EXPERT_BYTES` from `--ram-budget-gib` minus `--reserve-gib`; the shared model loader applies the byte budget to decoder session options and all runtime-profile overrides. With `--enforce`, a `systemd-run --user` cap bounds the whole command; `test_ram_budget.py` is its unit test (`python -m unittest test_ram_budget`) |

A qualification pass of a package: `engine_gate.py` with `--force-reject --prefill steps` (record), then without `--force-reject`
with `--prefill steps --reference` of that recording (MTP stream == no-MTP stream); `engine_behaviours.py --prefill steps`; `bench_engine_mtp.py` on
the fixed-length package; `bench_ttft_engine.py`; `engine_prompt_lengths.py` with both prefill modes; and, for accuracy,
`mmlu_engine_eval.py` and `lcb_engine_eval.py`.

The RAM launcher's session-option budget applies to commands that use `qwen4_engine_util.load_model`. It takes precedence
over package, environment-overlay and CLI-overlay budgets, including runtime profiles. The loader uses a temporary config
with links to the original assets and keeps it alive for the process; it never edits the original package.
Creating the config view requires symlink support (on Windows, Developer Mode or the usual symlink privilege).
Other commands must apply `session.moe.offload.host_expert_bytes` themselves or use `--enforce` for a total process limit.
`--ram-budget-gib 0` clears the launcher override and leaves the package's session options unchanged.

The provider-side settings the numbers in the PR descriptions were taken with are
`CUDA_MODULE_LOADING=EAGER ORT_ENABLE_FP4_GEMV=1 ORT_NVFP4_FC1_EXPERT_REUSE=0 ORT_FORCE_DETERMINISTIC_MOE=1`
(provider-branch switches; they are not read by GenAI).

The logic that does not need a GPU is covered by `test/cpp/engine/qwen4_graph_*_tests.cpp` (scripted device, real Engine); the pure logic of
the qualification scripts (acceptance histogram, calibration output names, the MMLU prompt check and `--compare`) by
`test/python/builder/test_qwen4_qualification_tools.py` (`cd test/python/builder && python -m pytest -q test_qwen4_qualification_tools.py`).
`test/python/builder/test_qwen4_calibration_embeddings.py` additionally runs tiny CPU ONNX embedding graphs (including BF16)
and checks dense/head-KV token and embedding bindings without a GPU or research checkpoint.
`test_qwen4_dense_calibration.py` there covers the statistics and the rounding of calibrated INT4 projections.
`engine_unit_tests --gtest_also_run_disabled_tests --gtest_filter='*RunOverhead*'` measures the host cost of one Engine step with
an instantly answering device.

## Limitations (each is a clear error)

* Sampled turns (`do_sample=true`, unless `top_k=1` or `temperature=0`) use the shared GenAI
  temperature/top-k/top-p sampler and Request-owned RNG. The first token is sampled from the last prompt
  row. When DFlash2 is attached and `model.dflash2.sampled_proposal` is not `"none"`, sampled turns draft
  speculative blocks (`lattice`, `independent`, or `greedy_path`) and verify all `verify_rows` target
  logit rows via lossless rejection sampling (or target-draw matching for `greedy_path`), replaying
  compact recurrent/indexer state for the committed prefix. Without DFlash2 (or with
  `sampled_proposal: "none"`), sampled turns decode one target row per step. Greedy turns retain the
  device-side DFlash/MTP fast path. Sampling skips prefix snapshots so restored argmax predictions cannot
  replace the sampled first token. Model-configured `search.random_seed` controls the request-local RNG
  streams; per-turn seeds remain unsupported. Identical logits reproduce the same draws, but
  floating-point differences from batching or CPU/GPU placement can change the text. A sampled proposal
  that cannot be sampled (malformed or incomplete lattice/distributions, non-finite scores) is dropped for
  that slot only, whose next step verifies the target row alone; other slots keep their drafts.
* Repetition penalty, no-repeat n-grams, `min_generated_tokens`, per-turn seeds and guidance are rejected by `BeginTurn`.
* One resident Request per slot (`model.qwen4_graph.max_batch_size`, default 1); further Requests queue behind the resident ones.
  One Engine per model at a time.
* No prefix cache and no caller-supplied draft tokens.
* A continued turn and the replay after `RewindToStartOfTurn` re-ingest the whole history (a fast prefill with `prefill.enabled`,
  S=2 step speed otherwise).
* Sessions up to `kv_capacity - 4` tokens (33,024 with the default capacity).
* CUDA only (Linux and Windows); other platforms compile the sources but creating the model fails with a clear message.

## Migrating from the `qwen38` names

The `qwen38` / `qwen38_flash_next` names were renamed to `qwen4`. The old entry points keep working as thin shims; new code
should use the new names:

| old | new | compatibility |
| --- | --- | --- |
| `-DENABLE_QWEN38_PLANE=ON`, target `qwen38_plane`, `libqwen38_plane.so` / `qwen38_plane.dll` | `-DENABLE_QWEN4_PLANE=ON`, target `qwen4_plane`, `libqwen4_plane.so` / `qwen4_plane.dll` | the old flag builds `qwen4_plane` and its `qwen38_plane` target emits the same library under the old file name beside it (deprecation warning at configure time). This filename alias requires the renamed Qwen4 core: it exports `qwen4_plane_*`, not the symbols required by an older Qwen3.8 core. The new loader also accepts older external libraries that only export `qwen38_plane_*` symbols |
| `model.type = "qwen38_flash_graph"`, `model.qwen38_graph`, `runtime_profiles[*].overlay.model.qwen38_graph` | `"qwen4_graph"`, `model.qwen4_graph` | accepted by the runtime; one `model` object may not use both section spellings (distinct documents, such as a package and an overlay, may). The builders rewrite a legacy section to `qwen4_graph` and reject a config with both |
| `$ORT_QWEN38_*`, `$QWEN38_OVERLAY_JSON`, `$QWEN38_HOST_EXPERT_BYTES`, `$QWEN38_TEXT_POOL`, `$QWEN38_PROSE_POOL` | `$ORT_QWEN4_*`, `$QWEN4_OVERLAY_JSON`, `$QWEN4_HOST_EXPERT_BYTES`, `$QWEN4_TEXT_POOL`, `$QWEN4_PROSE_POOL` | read when the new name is unset or empty (the new name wins); the scripts record the effective value, and `--force-reject` / its absence and `run_with_ram_budget.py` replace both spellings |
| `tools/python/qwen38_flash_next/build_package.py`, `build_package_gguf.py` | `tools/python/qwen4/build_package.py`, `build_package_gguf.py` | the old paths forward to the new scripts with the same arguments; the other scripts moved without a shim |
| `models.builders.qwen3_8` (and its submodules), `models.loaders.qwen3_8.Qwen38ModeloptModel` | `models.builders.qwen4`, `models.loaders.qwen4.Qwen4ModeloptModel` | the old modules re-export the new ones, including the `Qwen38*Loader` mixin names |

`test_qwen4_legacy_entry_points_*` in `test/python/builder/test_qwen4_package_builders.py` and
`Qwen4PlaneTest.TheDeprecatedQwen38PlaneArtifactIsTheQwen4PlaneUnderItsOldName` (built with `-DENABLE_QWEN38_PLANE=ON`) check
this contract.

---

# Qwen3.8-Flash-Next (`qwen4_graph`) Package Builder

`tools/python/qwen4/build_package.py` procedurally constructs self-contained ONNX Runtime GenAI model packages for **Qwen3.8-Flash-Next** (`model.type: "qwen4_graph"`) + **DFlash2** (`S=8`, 7-draft speculative decoding) directly from the two Hugging Face checkpoints (`Qwen3.8-Flash-Next` and `Qwen3.8-Flash-Next-DFlash2`), without depending on any pre-exported `.onnx` model.

The default standard-RoPE export with unified caches supports:
- **Single unified `model.onnx` across all context lengths (`32K` / `128K` / `256K`)**: cache capacity dimensions (`kv_capacity` and `state_capacity`) are symbolic and `contrib_const_dsa_total_seq` is set to `[262152]`, so a single `model.onnx` serves `32K` (`num_blocks: 142`), `128K` (`num_blocks: 525`), and `256K` (`num_blocks: 1037`) without duplicate `model_128k.onnx` / `model_256k.onnx` files.
- **Pure GPU execution & continuous batching (`B = 1..8`)** up to **256K (`262,144`) context length** on datacenter GPUs (`gpu-32k-b{1,2,4,8}`, `gpu-128k{,-b2,-b4,-b8}`, `gpu-256k{,-b2,-b4,-b8}` -> `model.onnx`, using exact `num_blocks(B, L_ctx) = B * ceil(L_ctx / 256) + (6B + 7)`).
- **Unified-memory GPUs** (`is_integrated: true`, e.g. NVIDIA DGX Spark): they report host RAM as total device memory, so `integrated-gpu-*` profiles apply the matching `gpu-*` overlays when the same thresholds hold for free device memory (`minimum_free_device_memory_bytes`).
- **QMoE CPU/GPU hybrid offload** on 16–36.5 GB consumer GPUs (`consumer-gpu-16g`, `consumer-gpu-16g-host-48g`, `consumer-gpu-24g`, `consumer-gpu-24g-host-64g`, `consumer-gpu-30g-ram-48g-32k`, `consumer-gpu-32g` -> `model.onnx` / `model_int8kv.onnx` + `expert-profile.bin`).
- **Authoritative protocol boundary token IDs** (`bot_token_id: 248058`, `eot_token_id: 248059`, `bor_token_id: 248068`, `eor_token_id: 248069`) and **Engine dynamic batching** (`max_batch_size: 1`, `max_scheduled_tokens: 8192`).

Opt-in fixed-capacity exports instead select one target graph and disable
automatic context profiles and Engine dynamic batching (see section 4).

The target graph stores its sparse-attention K/V cache as INT8. The builder embeds calibrated per-channel scales for
Qwen3.8-Flash-Next only; other architectures (for example Qwen4-35B-A3B) must pass `--kv-scale-file` with calibrated
scales, and the build fails before writing any bank otherwise. A calibration file's
`qmax` is respected when converting scales to INT8 (for example INT4 scales with
`qmax=8` are multiplied by `8/128`); omitted `qmax` means scales already match INT8.

Built and reused packages record the target / drafter architectures and the projection bit width (`--linear-bits`)
in `bank_metadata.json`. `--reuse-banks-from` and `--base-pkg` recover the architectures from there (legacy packages:
from `genai_config.json`, the bank shapes, or `--hf-dir` / `--dflash-dir`; the dimensions recoverable from legacy banks
must match `--hf-dir` / `--dflash-dir` when given, or the banks are rebuilt), and `--linear-bits` defaults to the width
of the reused banks; requesting another width rebuilds the banks from `--hf-dir`, or fails without a checkpoint.
With `--reuse-banks-from`, omitted checkpoint paths are left unset, so compatible banks can be reused offline.
Explicit checkpoint paths are checked for valid shard structure before the old output is replaced. Their recorded
fingerprints must match for reuse; a bank with no verifiable fingerprint is rebuilt when both checkpoints are available,
not relabelled as verified merely because its architecture matches. The builder checks dtype support only for tensors it
reads, so an unused tensor in a matching checkpoint does not prevent bank reuse.

---

## 1. Building Predefined RC5 Packages from the Hugging Face Checkpoints

```bash
# Build all 4 core RC5 packages directly from /data/tlwu/Qwen3.8-Flash-Next and /data/tlwu/Qwen3.8-Flash-Next-DFlash2:
python tools/python/qwen4/build_package.py \
  --hf-dir /data/tlwu/Qwen3.8-Flash-Next \
  --dflash-dir /data/tlwu/Qwen3.8-Flash-Next-DFlash2 \
  --models-root /home/tianlei/models \
  --link-root /data/tlwu \
  --presets rc5_all

# Or build a single predefined preset (e.g., 2b375_x02_y14_z32_dp23_b64):
python tools/python/qwen4/build_package.py \
  --hf-dir /data/tlwu/Qwen3.8-Flash-Next \
  --dflash-dir /data/tlwu/Qwen3.8-Flash-Next-DFlash2 \
  --preset 2b375_x02_y14_z32_dp23_b64 \
  --out /data/tlwu/qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_2b375_x02_y14_z32_dp23_b64
```

| Preset Name | Alias | `(x INT4, y INT3, z INT2)` | KL Mode | Avg Bits | QMoE Size | 128K Peak VRAM (`num_blocks=525`) | 256K Peak VRAM (`num_blocks=1037`) | Min VRAM (`gpu-128k` / `gpu-256k`) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `qwen_flash_next_int4_int8_rc5_contrib_dflash2` | `all_int4` | `(48, 0, 0)` | `rank` | `4.000` | `63.28 GiB` | `75.42 GiB` (`80.99 GB`) | `77.90 GiB` (`83.65 GB`) | `83 GB` / `87 GB` |
| `qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_top16_44_33_b64` | `top16` | `(16, 32, 0)` | `rank` | `3.333` | `51.56 GiB` | `64.79 GiB` (`69.57 GB`) | `67.63 GiB` (`72.62 GB`) | `72 GB` / `76 GB` |
| `qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_top08_44_33_b64` | `top08` | `(8, 40, 0)` | `rank` | `3.167` | `48.63 GiB` | `61.87 GiB` (`66.43 GB`) | `64.71 GiB` (`69.48 GB`) | `69 GB` / `73 GB` |
| `qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_2b375_x02_y14_z32_dp23_b64` | `2b375` | `(2, 14, 32)` | `dp23` | `2.375` | `37.06 GiB` | `50.30 GiB` (`54.01 GB`) | `52.00 GiB` (`55.84 GB`) | `57 GB` / `61 GB` |

---

## 2. Building Custom `(x INT4 + y INT3 + z INT2)` QMoE Partitions Sorted by KL Similarity

```bash
python tools/python/qwen4/build_package.py \
  --hf-dir /data/tlwu/Qwen3.8-Flash-Next \
  --dflash-dir /data/tlwu/Qwen3.8-Flash-Next-DFlash2 \
  -x 2 -y 14 -z 32 --kl-mode dp23 \
  --out /home/tianlei/models/qwen_flash_next_custom_2_14_32
```

---

## 3. Component Precision Options (`precision_options.py`)

`build_package.py` and `build_package_gguf.py` accept `--precision-profile {default,fp32,fp32_fp16kv,fp32_fp16kv_v2,fp32_int8kv_v2}` as well as individual per-component flags (`--kv-cache-dtype`, `--rotary-cache-dtype`, `--qsa-qkv-dtype`, `--indexer-dtype`, `--gdn-gate-dtype`, `--gdn-precision`, `--ple-engram`, `--ple-norm-dtype`, `--small-weights-source`, `--emit-int8kv-variant`, `--consolidate-data-files`). A `--qsa-qkv-dtype` other than `default` requires `--indexer-dtype fp32` (all `*_v2` profiles set both), because the FP16 QSA projections replace the fused INT8 projection that also produces the indexer projection. Precision overrides are applied after the base package is built; context-tier graphs (`--context-tiers`) are rebuilt from the transformed `model.onnx`, and files hard-linked from `--base-pkg` are replaced rather than modified in place.

- **Dual-ONNX (`model.onnx` + `model_int8kv.onnx`) & Consolidated External Data (`model.onnx.data`)**:
  - With `--precision-profile fp32_fp16kv_v2` (or `--emit-int8kv-variant`), the builder emits **both** `model.onnx` (`FP16` KV cache) and `model_int8kv.onnx` (`INT8` KV cache with inline `node_GuardedDSA_*_{k,v}_scale` initializers) in the same package directory, sharing the exact same external weight files.
  - `genai_config.json` `runtime_profiles` automatically select `"filename": "model_int8kv.onnx"` for VRAM-constrained offload profiles (`consumer-gpu-16g`, `consumer-gpu-24g`, `consumer-gpu-32g`, etc., where `session.moe.offload.mode == "required"`) and inherit `"model.onnx"` (`FP16` KV cache) for full-VRAM profiles (`gpu-128k`, `gpu-256k`). 16 GB consumer profiles additionally set `search.chunk_size: 4096`, `max_scheduled_tokens: 4096`, and `max_snapshots: 0` to keep activation and snapshot VRAM within 16 GB WDDM budgets.
  - With `--external-data-layout {per-model,separate}` (**default: `per-model`**, ON by default; `--consolidate-data-files` / `--no-consolidate-data-files` remain as compatible aliases) and `--ple-num-files <N>`:
    - `per-model` (default): merges all target decoder `.data` files into a single `4096`-byte aligned `model.onnx.data`, folds any extra drafter `.data` files (such as `dflash2_lmhead_*.data`) into `dflash2.onnx.data`, keeps `embedding.onnx.data` separate (required for zero-copy UVA exact-size mapping), and emits/merges INT8 PLE shards into a single **`65536`-byte (64 KiB) aligned `ple_int8.data`** (matching Windows `MapViewOfFile` granularity, Linux 4K/64K pages, and NVMe SSD read blocks) — **4 `.data` files total**. Clean export also copies inherited target-owned drafter tensors into the drafter's own file. Consolidation visits tensor attributes, sparse tensors and nested graphs, stages and byte-verifies the data, reloads every graph's external references before publishing, and rolls back replacement failures.
    - Every graph keeps its own weights in its own `.data` file (the drafter is never merged into `model.onnx.data`), every graph and `weights_pool.txt` that references a merged file is rewritten, and each merged blob is staged and verified against its sources before it replaces existing data.
    - An explicit `--ple-num-files <N>` is kept: fresh builds emit `N` 64 KiB-aligned files and `--clean-from` exports rewrite the source package's PLE shards into `N` files (`N = 1` gives `ple_int8.data`, otherwise `ple/ple_int8_00..{N-1}.data`). A PLE-only relayout skips unchanged layouts and stages only the PLE table and affected shard files.
    - `separate` (`--no-consolidate-data-files`): keeps separate per-bank `.data` files and `10` `ple/ple_int8_00..09.data` shards.

Bundled Qwen4-35B runtime profiles select `model_int8kv.onnx` only when that graph exists; fresh builds, precision conversion and clean export use the base decoder otherwise. Clean export preserves attention operations rather than fusing a saved graph. New CUDA exports emit the fused DSA Q/K normalization, rotary inputs and output gate during graph construction and require ORT's fused `output_gate` ABI (ORT #34462).
- **Tree verification (`--tree-budget N`)**: exports a target that verifies trees of `N` (2..7) drafts of the package's DFlash2 drafter instead of chains (UBTree, see `src/python/py/models/docs/qwen4.md`), writes `tree_qsa_constants.{txt,bin}` (`tree_package.py`) and configures one request slot in the base config and in every runtime profile. It needs float32 index caches (an `fp32*` precision profile or `--indexer-dtype fp32`); convert an existing package with `tools/python/qwen4_ubtree/build_ubtree_package.py` instead of `--base-pkg` / `--clean-from`.
- **Clean Runtime-Only Model Packages (`--clean-package` / `--clean-from` / `rc8_*` presets)**:
  - Pass `--clean-package` to `build_package.py` or `build_package_gguf.py` (or `--clean-from <existing_pkg> --out <clean_pkg>` to `build_package.py`) to emit a clean model-data package without bundled `provider/*` runtime binaries, `*.matmulnbits_fpa_intb.tsv` / `*.lock` sidecars, `bank_metadata.json`, `qmoe_bank_metadata.json`, `package_manifest.json`, or `generation_config.json`.
  - `--clean-from` recovers the source target/drafter architecture, refreshes standard hardware tiers, and preserves custom profile IDs and their referenced graphs/data. Exported profiles win over source profiles with the same ID; a source-only profile whose eligibility overlaps an exported profile (the runtime would reject the ambiguity) is omitted, and each omitted ID is printed with the exported profile IDs it conflicts with and returned in `omitted_source_profiles`. Expert popularity files are optional; an existing source filename is reused when present. Qwen4 batched tiers use architecture-specific drafter reservations, not the Qwen3.8-only `6B + 7` formula.
  - `genai_config.json` sets `model.qwen4_graph.plane_library = ""` (selecting the plane built into `onnxruntime-genai-cuda`), sets `ep.cuda.gemm_tactic_cache_to_model = "0"` across `decoder` and `dflash2` sessions so inference leaves no `.tsv` / `.tsv.lock` sidecars in the model directory, and emits production-only monotonic `runtime_profiles` (omitting `32k` / `64k` / `128k` full-VRAM profiles so full-VRAM GPUs always get `256k` context across `B = 1, 2, 4, 8`, while routing `consumer-gpu-*` offload profiles to `model_int8kv.onnx` + `expert-profile.bin`).
  - `--dflash-dir <checkpoint>` replaces the DFlash2 drafter of a package that verifies chains by another checkpoint for the same target (`drafter_package.py`). The checkpoint must read the same target features: its `feature_tap_mode` is `attn_mix` for a target that exports the opening mix of the next layer. The package keeps its drafts per step, so a causal drafter that was trained with a longer block, such as 16 rows, uses the first 8 of them. Start from a package before `--fused-kernels`; both options can be given together.
- **Fused CUDA kernels for Qwen4-35B-A3B (`--fused-kernels`)**: `--clean-from <package> --fused-kernels` also rewrites the exported graphs (`fused_kernels.py`). The weights of the target model stay the same:
  - The drafter's LM head keeps the first 98,304 and the last 320 tokens.
  - Verify steps compute only the rows of the drafted tokens. The engine decides on them for a target that verifies trees, so only the graph of a chain gets this change.
  - `GatedDeltaNetMixer` replaces the token mixer of a Gated DeltaNet layer and gets the `pending_state_update.*` inputs: the accepted transitions of a verify step are applied at the start of the next one, and the engine no longer replays them.
  - `QMoE` computes the shared expert: the `MatMulNBits` and `GatedAdd` behind it become its inputs 21 to 24 (INT8 weights).
  - `EngramInjection` adds the n-gram embeddings to the streams behind the first layer, in place of about 30 nodes.
  - The drafter runs everything between two projections of a sublayer in one `ShiftMixTransition`, and everything behind its LM head in one `DraftCandidateScores`.
  - The source must be a package with one target graph and a DFlash2 or UBTree drafter. The export fails without output when a graph does not have the expected form.
  - `--int4-dense --hf-dir <checkpoint>` also converts 48 dense projections from INT8 to INT4, quantized from the checkpoint with a scale search: the LM head, the inputs of all token mixers (without the columns nothing reads), and the attention outputs except those of layers 11, 15 and 19. The recurrence outputs and the shared experts stay INT8. This is a trade: on an RTX 5090 a verify step takes 4.5 instead of 5.1 ms, and the KLD of the logits against the unquantized model rises from 0.05 to 0.08 in verify steps. The source package needs INT8 projections (the default `--linear-bits`), and `--hf-dir` must be the checkpoint it was built from: its INT8 weights are recomputed and compared first.
  - `--dense-calibration <statistics.npz>` halves that loss at the same size and speed: the KLD in verify steps is 0.069 instead of 0.083. The columns of a weight are rounded one after the other, and the later ones compensate the error that each leaves in the output (GPTQ). This takes input statistics, which `calibrate_qwen4_dense.py` collects by running the source package over calibration texts. Use texts like those that the model will read and write, including its answers. The numbers are for 65,000 tokens of chats with answers of the model. 14,000 of them give most of the gain, 70,000 tokens of Markdown and source code about 60% of it. One file serves all packages of a checkpoint with INT8 projections, whatever the format of their experts. Statistics that were collected with other INT8 projections are rejected. If the GPU holds the source package only with offloaded experts, pass one of its runtime profiles to `calibrate_qwen4_dense.py`, for example `--runtime-profile consumer-gpu-16gb`.
  - With INT4 projections the session option `ep.cuda.matmul_nbits_w8a8_prefill=2` selects their INT8 prompt kernel on SM 12.0. With the default of `1` only INT8 projections take it, and prompts run about 20% slower on an RTX 5090.
  - The Engine section and, without `--runtime-profiles`, the runtime profiles of the source package are kept. Profiles that keep every expert on the GPU get prompt chunks of up to 8,192 tokens, or 10,240 with one slot, which are 6 to 10% faster than chunks of 4,096; the engine takes smaller ones when a long context needs the memory (`min_chunk`, see `src/python/py/models/docs/qwen4.md`). Those with one slot also move the snapshot of a prompt to host memory when it would leave less than 1 GiB free, unless they have memory settings of their own. On an RTX 5090 this keeps contexts of 256K tokens within the memory. They also get `verify_row_cost`, by which the engine sizes the verify steps, unless they set it: 0.045 of a step with one row, or 0.08 for a chain whose selector does not have 16 candidates. The opt-in profile `gpu-single-request` is added, unless its eligibility overlaps that of another profile: with `max_batch_size` 1 the engine defers state updates and drafts ahead, which it does not do with more slots. Select it with `ORTGENAI_ENABLE_RUNTIME_PROFILE=gpu-single-request` when only one request runs at a time.
  - The result needs an ONNX Runtime with these operators, inputs and option values. Prompts use the fused recurrence kernel when the session options set `ep.cuda.gated_delta_net_bf16_precision` to `bf16`. Set `ORT_CUDA_GEMM_TACTIC_CACHE_DIR` to a writable directory to keep the GEMM tuning results between processes: it cuts the load time and the first request of a process.
- **Coexisting `model.onnx` (`256K` Standard RoPE) + `model_1m.onnx` (`1M` YaRN-4) (`--emit-1m-yarn-variant` / `rc8_*` presets)**:
  - Long-context capacity must be demonstrated by the selected graph's exported capacity metadata and bounded by its rotary tables. Renaming a legacy symbolic graph to `model_1m.onnx` does not qualify it for `512K` or `1M`.
  - The YaRN variant is constructed through shared `OnnxSourceModel`/`Model` emission: capacity, cache shapes, indexer attributes, and rotary initializers are supplied during construction, not patched into an exported graph. Existing weight slices retain their external references; saving the new header does not overwrite another component's `.onnx.data` file. This path requires the shared Python model-builder dependencies and uses the repository's `src/python/py/models` import path. CPU ORT rotary-table/capacity reload tests are not CUDA custom-op or full-model hardware parity evidence.
  - Pass `--emit-1m-yarn-variant` (enabled by default in `--presets rc8_all` / `--preset rc8_2b375_fp32`, `rc8_top16_fp32`, `rc8_all_int4_fp32`) to emit a unified-cache `model_1m.onnx` (`1,048,576` logical context, `kv_capacity = 1,048,584`, `state_capacity = 262,147`, YaRN-4 `factor = 4.0`) coexisting alongside `model.onnx` (`262,144` Standard RoPE) and `model_int8kv.onnx` in the same package directory.
  - All weights and rotary caches consolidate into `model.onnx.data` (`+768 MiB` for `FP32` `1M` YaRN tables), `dflash2.onnx` + `dflash2.onnx.data` extends standard-RoPE coverage to `1,048,592` rows, and `weights_pool.txt` pools only cross-session shared weights (`lm_head` / `embed_tokens`) so each selected target graph loads only its own rotary tables. Default auto-selection uses `model.onnx` (`256K`); opt into `512K` or `1M` via `ORT_QWEN4_CONTEXT_LENGTH=512k` / `1m` (with `ORTGENAI_ENABLE_RUNTIME_PROFILE=gpu-256k` / `none` or custom `num_blocks` overlay). A `512k` / `1m` request is only served by a graph exported for it (`model_1m.onnx`): when the package has none, model creation fails instead of stretching the `256K` `model.onnx` past its DSA capacity and rotary tables.

```bash
# Export a clean package directly from an existing built RC6 package:
python tools/python/qwen4/build_package.py \
  --clean-from /data/tlwu/qwen_flash_next_rc6_2b375_fp32 \
  --out /data/tlwu/qwen_flash_next_rc7_2b375_fp32

# Rewrite a Qwen4-35B-A3B package for the fused CUDA kernels:
python tools/python/qwen4/build_package.py \
  --clean-from /data/tlwu/qmoe_nvfp4_dflash2 \
  --out /data/tlwu/qmoe_nvfp4_dflash2_fused \
  --fused-kernels

# The same with INT4 instead of INT8 weights in 48 dense projections:
python tools/python/qwen4/build_package.py \
  --clean-from /data/tlwu/qmoe_nvfp4_dflash2 \
  --out /data/tlwu/qmoe_nvfp4_dflash2_fused_int4 \
  --fused-kernels --int4-dense \
  --hf-dir /data/tlwu/Qwen4-35B-A3B

# The same with compensated rounding errors. Every line of texts.jsonl is a chat {"messages": [...]} or {"text": "..."}:
python tools/python/qwen4/calibrate_qwen4_dense.py \
  --package /data/tlwu/qmoe_nvfp4_dflash2 \
  --texts texts.jsonl \
  --out dense_statistics.npz
python tools/python/qwen4/build_package.py \
  --clean-from /data/tlwu/qmoe_nvfp4_dflash2 \
  --out /data/tlwu/qmoe_nvfp4_dflash2_fused_int4 \
  --fused-kernels --int4-dense --dense-calibration dense_statistics.npz \
  --hf-dir /data/tlwu/Qwen4-35B-A3B

# The same with another DFlash2 drafter for the target:
python tools/python/qwen4/build_package.py \
  --clean-from /data/tlwu/qmoe_nvfp4_dflash2 \
  --out /data/tlwu/qmoe_nvfp4_new_drafter_fused_int4 \
  --dflash-dir /data/tlwu/Qwen4-35B-A3B-DFlash2-new \
  --fused-kernels --int4-dense --dense-calibration dense_statistics.npz \
  --hf-dir /data/tlwu/Qwen4-35B-A3B

# The same with a UBTree drafter. The first command makes the source package verify trees of up to 7 drafts:
python tools/python/qwen4_ubtree/build_ubtree_package.py \
  --source /data/tlwu/qmoe_nvfp4_dflash2 \
  --out /data/tlwu/qmoe_nvfp4_ubtree \
  --drafter /data/tlwu/Qwen4-35B-A3B-UBTree \
  --tree-budget 7 --supertree-width 7 --selector-top-k 16
python tools/python/qwen4/build_package.py \
  --clean-from /data/tlwu/qmoe_nvfp4_ubtree \
  --out /data/tlwu/qmoe_nvfp4_ubtree_fused_int4 \
  --fused-kernels --int4-dense --dense-calibration dense_statistics.npz \
  --hf-dir /data/tlwu/Qwen4-35B-A3B

# Or build a clean RC6 package directly from checkpoints:
python tools/python/qwen4/build_package.py \
  --hf-dir /data/tlwu/Qwen3.8-Flash-Next \
  --dflash-dir /data/tlwu/Qwen3.8-Flash-Next-DFlash2 \
  --preset rc6_2b375_fp32 \
  --clean-package \
  --out /data/tlwu/qwen_flash_next_rc7_2b375_fp32

# Build all 3 RC6 dual-ONNX packages (FP32-GDN calibrated QMoE + model.onnx [FP16 KV] + model_int8kv.onnx [INT8 KV] + consolidated model.onnx.data):
python tools/python/qwen4/build_package.py \
  --hf-dir /data/tlwu/Qwen3.8-Flash-Next \
  --dflash-dir /data/tlwu/Qwen3.8-Flash-Next-DFlash2 \
  --presets rc6_all \
  --models-root /data/tlwu

# Or build a single RC6 package (e.g. rc6_2b375_fp32):
python tools/python/qwen4/build_package.py \
  --hf-dir /data/tlwu/Qwen3.8-Flash-Next \
  --dflash-dir /data/tlwu/Qwen3.8-Flash-Next-DFlash2 \
  --preset rc6_2b375_fp32 \
  --out /data/tlwu/qwen_flash_next_rc6_2b375_fp32

# Build rc5_top16_fp32_fp16kv_v2, rc5_all_int4_fp32_fp16kv_v2, and rc5_2b375_fp32_fp16kv_v2
# (emits both model.onnx [FP16 KV] and model_int8kv.onnx [INT8 KV] + consolidated model.onnx.data):
python tools/python/qwen4/build_package.py \
  --hf-dir /data/tlwu/Qwen3.8-Flash-Next \
  --dflash-dir /data/tlwu/Qwen3.8-Flash-Next-DFlash2 \
  --preset top16_44_33_b64,qwen_flash_next_int4_int8_rc5_contrib_dflash2,2b375_x02_y14_z32_dp23_b64 \
  --precision-profile fp32_fp16kv_v2 \
  --consolidate-data-files \
  --out /data/tlwu/qwen_flash_next_rc5_v2

# Build rc5_all_int4_fp32_fp16kv (FP16 KV cache + FP32 rotary cache + FP32 GDN/indexer/PLE norms + Q8_0 engram):
python tools/python/qwen4/build_package.py \
  --hf-dir /data/tlwu/Qwen3.8-Flash-Next \
  --dflash-dir /data/tlwu/Qwen3.8-Flash-Next-DFlash2 \
  --preset qwen_flash_next_int4_int8_rc5_contrib_dflash2 \
  --precision-profile fp32_fp16kv \
  --out /data/tlwu/qwen_flash_next_rc5_all_int4_fp32_fp16kv

# Build rc5_2b375 with BF16 KV cache + FP32 GDN/indexer/PLE norms:
python tools/python/qwen4/build_package.py \
  --hf-dir /data/tlwu/Qwen3.8-Flash-Next \
  --dflash-dir /data/tlwu/Qwen3.8-Flash-Next-DFlash2 \
  --preset 2b375_x02_y14_z32_dp23_b64 \
  --precision-profile fp32 \
  --out /data/tlwu/qwen_flash_next_rc5_2b375
```

## 4. Configurable YaRN and context capacity (RC5 exporter)

The original command in section 1 remains the standard-RoPE export path. Without
`--rope-config`, `--max-context-length` or `--cache-layout fixed`, target/QSA tables
remain exactly 262144 rows, DFlash2 tables remain 262148 rows, and the existing
unified-cache profiles are retained. The decoder configuration now correctly
reports the graph's **24 query heads**, not 32; graph architecture is unchanged.

A fresh export requires the original BF16 **target and DFlash2 checkpoints**,
their configuration files, and tokenizer assets. Quantized ONNX banks are not
substitutes for missing BF16 checkpoints when quantization is required.

YaRN is an optional export-time dependency. Install the exact qualified upstream
reference in the export environment:

```bash
python -m pip install -r tools/python/qwen4/requirements-yarn.txt
```

The adapter verifies the SHA-256 of Transformers' `modeling_rope_utils.py` at
revision `598d8ba8baaec7fec5a22da0e2844c7bf4ea20e1` before calling
`ROPE_INIT_FUNCTIONS["yarn"]`. It fails rather than silently accepting another
implementation. Standard-RoPE exports do not require Transformers.

Export an independent 1M YaRN4 package:

```bash
python tools/python/qwen4/build_package.py \
  --hf-dir /checkpoints/Qwen3.8-Flash-Next \
  --dflash-dir /checkpoints/Qwen3.8-Flash-Next-DFlash2 \
  --preset 2b375_x02_y14_z32_dp23_b64 \
  --rope-config tools/python/qwen4/yarn4.json \
  --max-context-length 1048576 --cache-layout fixed \
  --precision-profile default --prefill-chunk 512 --copy \
  --tactic-cache-dir /model-caches/qwen4-yarn4 \
  --out /models/qwen4-yarn4-1m
```

`--rope-config` accepts a JSON object with the fields shown in `yarn4.json`.
Supported types are `default` and `yarn`; scaling factors must be finite and at
least one. The specialized graph requires head dimension 256, partial rotary
factor 0.25 (effective dimension 64), and MRoPE sections `[11,11,10]`. These are
the text-position table layout, not a new multimodal position-input interface.
YaRN beta parameters and optional `attention_factor` are configurable. The
included factor-4 configuration yields correction bounds 14-22 and magnitude
`1.138629436111989`. Frequencies, phases, trigonometry and magnitude use FP32
before BF16 conversion. Magnitude is applied once in the tables, not again in
attention scaling. QSA tables duplicate the target's 32 columns to 64.

**Context capacity is independent of the YaRN factor.** With logical length `C`:

| Capacity | Formula | C = 1048576 |
|---|---|---:|
| KV and position history | C + 8 | 1048584 |
| QSA compressed state | floor((C + 8) / 4) + 1 | 262147 |
| Positional coverage | C + 16 | 1048592 |

Coverage includes verification and speculative lookahead. DFlash2 uses its own
standard RoPE (head 128, theta 10000), computed in FP64 then converted to FP32
and BF16. It receives the extended row count, **not target YaRN scaling**.
Default 256K procedural exports also reserve the 16 lookahead rows for both
graphs without changing the configured context length or cache layout. Older
exports may have only 256K target rotary rows and fail validation near the end
of a full-context decode. Rebuild those exports from the checkpoints or verified
weight banks; converting or cleaning an existing graph does not add the rows.

`--cache-layout fixed` constructs numeric cache dimensions directly and emits
only the selected target, `model_1m.onnx` for this example. The config explicitly
selects it. Automatic smaller-context profiles and Engine block-budget resizing
are disabled. Fixed qualification uses BF16 GDN arithmetic, disabled graph
optimization and conservative 512-row GEMM chunks. No generic builder, CUDA
operator or runtime change is required.

Unified caching remains the default. Explicit unified capacities must be
multiples of 256; the exporter sizes the single-slot block budget including the
existing DFlash2 reservation and disables automatic lower-capacity profiles.
New unified capacities require separate GPU qualification. Explicit context/RoPE
exports currently support **default component precision only**. Other precision
profiles/overrides and `--context-tiers` are rejected before export. The legacy
`--base-pkg` graph-conversion route is also rejected for this mode, including
incoming explicit-capacity packages when the new options are omitted.

For safe weight-bank reuse, replace the checkpoint arguments with:

```text
--reuse-banks-from /models/verified-original-rc5 --copy
```

The source must contain complete matching RC5 weight banks. Missing quantized
banks still require real BF16 checkpoints; they are never invented. With a
checkpoint, banks are reused only if their recorded checkpoint fingerprint, a
SHA-256 over the weight map and the complete contents of every shard, matches.
Each reuse check rehashes the shards in parallel without a stat-based digest
cache: writable memory mappings can change checkpoint bytes without updating
file timestamps. Keep checkpoints unchanged throughout a package build.
The drafter checkpoint (`--dflash-dir`) is fingerprinted the same way and
recorded as `dflash_checkpoint_fingerprint`; banks whose drafter fingerprint
differs, or that record none, are rebuilt (or rejected without `--hf-dir`).
Banks fingerprinted by earlier builders, which hashed only parts of large
shards, are rebuilt once. Reuse validates all six source positional tables,
descriptors and recorded coverage.
Legacy banks without positional provenance must match standard-RoPE mathematics.
The builder then constructs new positional assets using `BinaryBlobWriter`,
regenerates descriptors/pool metadata, and constructs the graphs without
requantizing unchanged weights. Nonstandard legacy tables with no verifiable
provenance are rejected. `bank_metadata.json`, graph metadata and the package
manifest record the resolved positional configuration and reference revision.

Explicit-capacity exports disable tactic writes into model directories. The
default writable cache is a sibling `<output-name>-cache`; an explicit
`--tactic-cache-dir` must be separate from every model/checkpoint directory.
The base package build stages its output beside the destination and replaces an existing
output only after the new base package has been built. Rebuilding in place requires space
for the staged package and the previous output at the same time.
Do not pass a protected model as `--out`. Keep `--rope-config` outside every
output directory; overlapping resolved paths are rejected before any output
is replaced, including when building multiple presets.

### Tests and qualification

Run the fast, GPU-free suite after installing its ordinary test dependencies and
the optional pinned reference:

```bash
python -m pytest --confcutdir=test/python/builder \
  test/python/builder/test_qwen4_package_builders.py -q
```

To additionally compare actual graph contracts and **every row of all six
positional tables** with a preserved prototype:

```bash
QWEN4_REFERENCE_PACKAGE=/models/validated-yarn4-1m \
  python -m pytest --confcutdir=test/python/builder \
  test/python/builder/test_qwen4_package_builders.py -q
```

Also set `QWEN4_EXPORTED_PACKAGE=/models/new-yarn4-1m` to compare a complete
new export's three graphs, external extents, logical tables, pool bindings and
critical configuration with that prototype. This check reads positional tensors
and graph headers, not all quantized weights.

The inherited RC5 graphs have raw stock-ONNX-checker limitations: the target
logits output has no declared shape, and DFlash2 uses two default-domain ORT
`SimplifiedLayerNormalization` nodes. Checker-only qualification may add the
symbolic output shape and custom-domain aliases in a temporary copy. These
adjustments must not rewrite the exported/runtime graphs.

The fast suite does not need a full checkpoint export. Package qualification
must separately verify every external range, pool binding, initializer shape,
capacity/selection setting and logical table hash against the reference.
Compare logical tensors and normalized graph contracts, not physical file
offsets or repeated multi-hundred-GB weight-file comparisons.

For GPU qualification, use the pinned native ORT
`8c1f2936809a17054d793aeba309c6b0e5236a85` and GenAI
`f022ff6c897e7a13e6eac1d37dd384ff79d6665e` and verify their loaded paths.
Keep writable caches outside model directories. Progress through short/4K,
131K, 524K, 768K, 900K and **1048544 input + 32 generated** tokens with initial
512-token prefill chunks. Check finite logits, validation statuses, QSA bounds,
absolute positions, actual GPU table consumption and high-position rotations,
DFlash2 execution, phase-specific device/process memory, timings and acceptance.
Run lightweight retrieval diagnostics only after execution passes.

The exporter-generated **fixed-capacity 1M YaRN4 package** passed
**1048544 input + 32 generated tokens** on an **A100 80GB**, matching the
post-export-patched prototype's generated tokens and final logits. Qualification
used validated weight-bank reuse, default component precision, the pinned native
runtime above and 512-token prefill chunks. All six positional tables matched
the prototype bit-for-bit; GPU table readbacks, sampled rotary/QSA checks and
DFlash2 execution passed with zero observed operator validation errors.

The full-capacity campaign used target capture threshold **4**. The package's
default threshold **2** was exercised separately at 4K and in near-1M retrieval
diagnostics with facts at 1%, 50% and 90% depth. These results establish engineering
execution correctness for the qualified configuration, not comprehensive
long-context model quality or performance certification. They do not automatically
qualify other exports, precision modes or unified layouts. Fresh checkpoint
quantization remains unqualified because the original BF16 checkpoints were
unavailable. Broad long-context quality and exact DFlash2 speculative losslessness
remain unproven; the known width-dependent discrepancy is deferred.
The original 128K/256K VRAM estimator is not used as admission evidence for new
explicit-capacity packages.

## 5. Exporting Zero-Copy GGUF Model Packages (`build_package_gguf.py`)

`tools/python/qwen4/build_package_gguf.py` exports `unsloth/Qwen3.8-Flash-Next-GGUF` quantization variants (`UD-IQ1_S`, `UD-IQ2_XS`, `UD-IQ3_XXS`) and the `IQ4_NL` or `Q8_0` n-gram (`engram`) GGUF directly to `qwen4_graph` packages using `GatherPacked`, `MatMulPacked`, and `MoEPacked`, sharing dynamic cache surgery (`ensure_unified_dynamic_cache_model`), protocol boundary tokens, and config migration helpers with `build_package.py`:

```bash
python tools/python/qwen4/build_package_gguf.py \
  --gguf-root ~/models/qwen_flash_next_ggufs \
  --base-pkg ~/models/qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_2b375_x02_y14_z32_dp23_b64 \
  --out-root ~/models \
  --variants UD-IQ1_S,UD-IQ2_XS,UD-IQ3_XXS
```

### Package Contents & Runtime Library Resolution

Exported GGUF packages contain **model assets only**:
- **ONNX graphs**: `model.onnx` (plus `model_int8kv.onnx` when `--emit-int8kv-variant` is enabled), `dflash2.onnx`, and `embedding.onnx`.
- **Weight & cache blobs**: hard-linked (or cross-filesystem copied) `.gguf` model shards and `Qwen3.8-Flash-Next-engram-{IQ4_NL,Q8_0}.gguf`, output-owned `gguf_small_weights.data` and `attn_consts.data` (or consolidated `model.onnx.data` with `--consolidate-data-files`), `dflash2.onnx.data`, and `expert-profile.bin`.
- **Configuration & tokenizer metadata**: `genai_config.json`, `package_manifest.json`, `ple_table.txt`, `weights_pool.txt`, `chat_template.jinja`, `generation_config.json`, `tokenizer.json`, and `tokenizer_config.json`.

Runtime distribution binaries (`libonnxruntime*`, `libonnxruntime_providers_cuda*`, `libonnxruntime_providers_shared*`) and standalone plane binaries (`libqwen4_plane*`) are **excluded** from exported model packages:
- **ONNX Runtime & CUDA EP plugin**: loaded from the separately installed `onnxruntime` / `onnxruntime-genai` environment, or registered via `og.register_execution_provider_library("CUDAExecutionProvider", ...)` (`--provider` or `$QWEN_PROVIDER` in the qualification scripts; Windows search directories via `$ORT_GENAI_DLL_DIRS`, `$CUDA_PATH`, and `$CUDNN_HOME`).
- **CUDA data plane (`qwen4_plane`)**: `model.qwen4_graph.plane_library` is set to `""` so `qwen4_graph` loads the built-in plane compiled into `libonnxruntime-genai-cuda.so` / `onnxruntime-genai-cuda.dll` next to `onnxruntime-genai` (or override `model.qwen4_graph.plane_library` via config overlay when testing a standalone `-DENABLE_QWEN4_PLANE=ON` library).

| GGUF Variant | Total GPU Weights | 32K Peak VRAM (`num_blocks=142`, min `141`, `chunk_size=4096`) | 64K Peak VRAM (`num_blocks=270`, min `269`) | 128K Peak VRAM (`num_blocks=525`) | 256K Peak VRAM (`num_blocks=1037`) | `runtime_profiles` Min VRAM (`gpu-32k` / `gpu-64k` / `gpu-128k` / `gpu-256k`) |
|---|---:|---:|---:|---:|---:|---:|
| **`UD-IQ1_S`** | `35.66 GiB` (`38.29 GB`) | `41.39 GiB` (`44.45 GB`) | `41.74 GiB` (`44.82 GB`) | `42.85 GiB` (`46.00 GB`) | `45.54 GiB` (`48.90 GB`) | `47 GB` / `48 GB` / `49 GB` / `52 GB` |
| **`UD-IQ2_XS`** | `44.46 GiB` (`47.74 GB`) | `50.14 GiB` (`53.84 GB`) | `50.49 GiB` (`54.21 GB`) | `51.59 GiB` (`55.39 GB`) | `54.28 GiB` (`58.28 GB`) | `56 GB` / `57 GB` / `58 GB` / `61 GB` |
| **`UD-IQ3_XXS`** | `51.73 GiB` (`55.55 GB`) | `57.44 GiB` (`61.68 GB`) | `57.79 GiB` (`62.05 GB`) | `58.89 GiB` (`63.24 GB`) | `61.59 GiB` (`66.13 GB`) | `64 GB` / `65 GB` / `66 GB` / `69 GB` |

`gpu-32k` sets `overlay.search.chunk_size = 4096` to match its 4096-token prefill memory calibration. Unified-memory GPUs (`is_integrated: true`) report host RAM as total device memory, so `integrated-gpu-32k` / `integrated-gpu-64k` / `integrated-gpu-128k` / `integrated-gpu-256k` apply the same overlays when these thresholds hold for free device memory.

Discrete GPUs with 14–25 GiB of device memory select MoEPacked CPU/GPU hybrid offload tiers with `ep.cuda.moe_packed_cpu_q8_dot = "1"` at 32K: `consumer-gpu-16g` / `consumer-gpu-24g` with at least 60 GiB of host memory, and `consumer-gpu-16g-host-48g` / `consumer-gpu-24g-host-64g` (which cap host expert memory at 16 GiB) with less. A dual-ONNX package (FP16 KV `model.onnx` + `model_int8kv.onnx`) routes every `consumer-gpu-*` tier to `model_int8kv.onnx`.

Discrete GPUs with more than 25 GiB and at most 34 GiB of device memory (RTX 5090) and at least 60 GiB of host memory select `consumer-gpu-32g`: MoEPacked expert offload (`session.moe.offload.mode=required`, `placement=adaptive`, `cpu_execution=auto`, `device_expert_bytes` = 13.5 GiB, `popularity_file=expert-profile.bin` when the base package provides it) at 256K (`num_blocks=1037`). It reserves 4 GiB of device memory with an INT8 KV cache and 7 GiB with an FP16/BF16 one. The profile also turns on the opt-in CUDA EP decode kernels, which change results slightly and fall back to the default kernels where their hardware or shape conditions do not hold:

| Session option | Effect |
|---|---|
| `ep.cuda.moe_packed_cpu_q8_dot` | MoEPacked experts that run on the CPU take Q8_0 activations, which also lets prefill run them on the CPU |
| `ep.cuda.hyper_connection_hc8` | INT8 hyper-connection weights with one FP16 scale per 32 rows (568 MiB less device memory) |
| `ep.cuda.router_gate_up_shexp_q8` | INT8 shared-expert columns in `RouterGateUpProj` (sm_90+ fused kernel) |
| `ep.cuda.small_m_cluster_gemv` | Thread-block cluster GEMV for 16-bit MatMuls with a constant weight and at most 8 rows (sm_90+) |

Runtime profiles only overlay the target decoder's session options, so `model.dflash2.session_options` sets the drafter's opt-in kernels for every GPU: `ep.cuda.small_m_cluster_gemv` and the BF16/INT4 `MatMulNBits` short GEMM `ep.cuda.fpa_intb_short_gemm` (sm_12x). They only change the drafts, not the verified tokens. The `gpu-*` and `integrated-gpu-*` profiles keep the default kernels. ONNX Runtime builds without these options ignore them.

`consumer-gpu-32g` also sets the MoEPacked offload runtime settings measured on an RTX 5090 desktop. They decide where and when experts move and how the CPU expert pool runs, and approximate nothing:

| Session option | Value (default) | Effect |
|---|---|---|
| `ep.cuda.moe_packed_cpu_wide_rows` | `1` (`0`) | A CPU expert that three to eight rows route to decodes its weights once for all of them |
| `ep.cuda.moe_packed_cross_layer` | `1` (`0`) | Promotions can move hot experts into slots that other layers lend |
| `ep.cuda.moe_packed_slot_policy` | `pooled` (`legacy`) | Layers that lend slots share their spare pinned host slots |
| `ep.cuda.moe_packed_promo_max` / `ep.cuda.moe_packed_promo_per_layer` | `32` / `4` (`16` / `2`) | Expert promotions per decode step and per layer |
| `ep.cuda.moe_packed_host_vmm_prefault` | `1` (`0`) | Reads the host expert pages in ahead of decode, so the CPU experts do not page-fault |
| `ep.cuda.moe_packed_cpu_spin_us` | `10000` (`2000`) | Idle CPU expert workers spin 10 ms before they sleep, so they stay awake between decode cycles |
| `ep.cuda.moe_packed_l2_prefetch` | `1` (`0`) | Prefetches the next dense weights into L2 while the GPU waits for the CPU experts |
| `ep.cuda.moe_packed_cpu_thread_priority` | `highest` (`normal`) | The CPU expert threads run at `THREAD_PRIORITY_HIGHEST` on Windows, so other threads do not preempt them on their cores; while they work, the other applications' threads on those cores wait |

Each overrides the environment variable named after it (`ORT_MOE_PACKED_CPU_WIDE_ROWS` and so on; `ORT_QMOE_CPU_THREAD_PRIORITY` for the thread priority). The builder also sets `model.qwen4_graph.verify_active_rows_margin` to `1`: with MoE offload every verify row adds cold experts, so a decode cycle computes at most one row more than the previous cycle accepted (three more when that cycle accepted every row it computed). The margin is ignored without offload unless `ORT_QWEN4_VERIFY_ACTIVE_ROWS_MARGIN` is set; that environment setting takes precedence over the package. Adaptive verification trims a graph that sets `SpeculativePrefixCommit.use_active_verify_rows=1` in every run. An older graph without that attribute trims only with CUDA graphs and warmup enabled, and only when `ORT_QWEN4_VERIFY_ACTIVE_ROWS_PROVIDER_COMMIT=1` declares that the loaded CUDA EP's commit honors the captured active rows (onnxruntime#34551); the CUDA EP does not report that fix, so the ONNX Runtime core version is not used. Otherwise it verifies at full width. Packages with this field need an onnxruntime-genai that knows it.

`build_package_gguf.py` also supports the component precision options of section 3 (including `v_rc5_fp16`, `kv_fp16`, and `fp16` rewrites on packed QSA projections, `--ple-engram {default,iq4_nl,q8_0}` resolved under `<gguf-root>/engram/` or `--engram-gguf`, and `--consolidate-data-files`; RC5-only INT8 overrides `--ple-engram int8`, `--indexer-dtype int8`, and `--gdn-gate-dtype int8` are rejected), and automatically recalculates `vram_and_blocks` and `runtime_profiles` VRAM thresholds after precision overrides:

```bash
# Build GGUF UD-IQ3_XXS and UD-IQ2_XS with Q8_0 engram, FP32 long-context path, and FP16 KV cache:
python tools/python/qwen4/build_package_gguf.py \
  --gguf-root ~/models/qwen_flash_next_ggufs \
  --base-pkg ~/models/qwen_flash_next_int4_int8_rc5_contrib_dflash2_qmoe_top16_44_33_b64_unified \
  --hf-dir ~/models/Qwen3.8-Flash-Next \
  --out-root ~/models \
  --variants UD-IQ3_XXS,UD-IQ2_XS \
  --precision-profile fp32_fp16kv \
  --pkg-suffix _q8_engram_fp32_fp16kv
```

`--gdn-mixer` fuses the token mixer of each Gated DeltaNet layer, `CausalConvWithState` → `GatedDeltaNet` → value-head transpose → `GatedRMSNorm` (with the Splits that cut the projections and the gates out of merged tensors), into one `com.microsoft.GatedDeltaNetMixer` node in every decoder graph of the package (`model.onnx` and `model_*.onnx`). The CUDA execution provider computes a verify window of up to 8 tokens in one kernel on sm_90 and newer and runs the composition otherwise, so such a package needs an ONNX Runtime with that contrib op; state names, compact state updates and the GenAI runtime are unchanged. `gdn_mixer.apply_gdn_mixer_to_package(<package>)` applies the same pass to an existing package.

## 6. Exporting Native EXL3 Model Packages (`build_package_exl3.py`)

`tools/python/qwen4/build_package_exl3.py` exports a native EXL3 Qwen4 checkpoint (for example `Qwen4-35B-A3B-exl3` or
`turboderp/Qwen3.8-Flash-Next-exl3`) to a `qwen4_graph` package with the DFlash2 drafter. A finished `qwen4_graph`
package (either a consolidated package such as `cptc_var_3.1bpw_dflash2` or a GGUF package from `build_package_gguf.py`)
is the template: it supplies the graph topology, the DFlash2 weights, the engram/PLE table, the RoPE and indexer caches,
and the runtime configuration. Every target weight comes from the EXL3 checkpoint:

Templates with fused `--gdn-mixer` layers or fused FP16 QSA projections (`kv.weight_t.fp16`, `qkv.weight_t.fp16`,
`o_proj.weight_t.fp16`) are rejected; per-layer `v.rc5_deq.fp16` is regenerated from EXL3 `v_proj`. Sampling defaults
and template compatibility are checked before anything is written. The package is built and validated in a sibling
staging directory (`.<output>.staging-*`) and replaces an existing `--output` only after the export succeeds, so a failed
export leaves the previous package intact.

- Routed experts: `MoEPacked` with EXL3 type IDs, one contiguous slab per expert (trellis, `suh`, `svh`). MoE offload
  works as for GGUF: cold experts run on the CPU (AVX2 trellis kernel when available).
- Dense projections (`MatMulPacked`, plus `MatMulNBits` `shared_expert.down_proj` when present) and the LM head:
  EXL3 `MatMulPacked` (or F16 `MatMulPacked` for dense F16 PLE projections). Consolidated templates write all target
  weights into a single 64 KiB-aligned `model.onnx.data`; non-consolidated GGUF templates read trellises in place from
  linked safetensors shards and write `exl3_experts.data` + `exl3_small_weights.data`.
- Token embedding & drafter: rewritten when the template uses inline `GatherPacked` / shared `lm_head` and the
  checkpoint provides dense BF16 `embed_tokens.weight`; otherwise standalone `embedding.onnx` and dedicated
  `dflash2.onnx` are reused directly from the template. Templates with inline embeddings (such as
  `cptc_var_3.1bpw_dflash2`) have no `embedding.onnx`; the output then has none either. A template needs either a
  standalone `embedding.onnx` or an inline `GatherPacked` `model.embed_tokens.weight` in its decoder.
- Small weights come from the checkpoint's F16/BF16 (or decoded EXL3) tensors and are checked against the template values.

```bash
python tools/python/qwen4/build_package_exl3.py \
  --exl3-dir ~/models/Qwen4-35B-A3B-exl3-3.17bpw \
  --base-pkg ~/models/Qwen4-35B-A3B-ONNX/cptc_var_3.1bpw_dflash2 \
  --output ~/models/Qwen4-35B-A3B-ONNX/exl3_3.17bpw_dflash2
```

The package needs an ONNX Runtime with EXL3 `GatherPacked`, `MatMulPacked`, and `MoEPacked` support.
Dense projections may use 1..8 bpw (for example 7 bpw, type 117); routed experts must be 1..6, 2.5, or 3.5 bpw because
`MoEPacked` does not accept types 117 and 118.

`--sampling` writes the checkpoint's `generation_config.json` sampling defaults (`do_sample`, `temperature`, `top_k`,
`top_p`) into the package `search` section instead of the template's greedy settings. Parameters the file omits take
the Hugging Face defaults (`temperature` 1.0, `top_k` 50, `top_p` 1.0).

`test_qwen4_exl3_export.py` checks the EXL3 type IDs, the expert slab layout, the Hadamard helper, and the trellis
decoder against a bit-by-bit reference (`python -m unittest test_qwen4_exl3_export`).

## 7. Two-GPU Pipeline Execution (`pipeline_devices`)

Unified `qwen4_graph` packages (`RC5`/`RC6` `QMoE` and `GGUF` `MoEPacked`) can also be partitioned dynamically across two CUDA GPUs (including mixed compute capabilities such as `sm_86` + `sm_120`, when built with matching `CMAKE_CUDA_ARCHITECTURES`) by setting `model.qwen4_graph.pipeline_devices` in a config overlay or `ORT_QWEN4_PIPELINE_DEVICES`:

```json
{
  "model": {
    "qwen4_graph": {
      "pipeline_devices": "auto",
      "split_layer": 0
    }
  }
}
```

- `"pipeline_devices": "auto"` (or explicit `"1,0"`) places Stage 0 (`layers 0 .. split_layer - 1`) on the first-listed / smaller-VRAM GPU and Stage 1 (`layers split_layer .. 47` + `lm_head` + `SpeculativePrefixCommit` + `dflash2`) on the second-listed / larger-VRAM GPU, expanding total resident GPU MoE expert capacity across both devices while keeping CUDA Graphs enabled on both GPUs.
- `"split_layer": 0` selects the optimal cut dynamically from live GPU VRAM and `expert-profile.bin`. The partitioned `ModelProto` buffers are loaded directly from memory; for inspection, the host-side diagnostic `ORT_QWEN4_SPLIT_MODEL_DIR=<absolute dir>` also writes `model_stage0.onnx`, `model_stage1.onnx`, and `split_manifest.json` there (never overwriting existing files).
- See [`docs/Qwen4ParallelDevices.md`](../../../docs/Qwen4ParallelDevices.md) for the recommended **2–8 GPU parallel MoE co-execution (`"parallel_devices": "auto"` or `ORT_QWEN4_PARALLEL_DEVICES="0,1[,2..7]"`)** mode (zero graph splitting, concurrent decode & prefill across up to 8 GPUs), and [`docs/Qwen4PipelineDevices.md`](../../../docs/Qwen4PipelineDevices.md) for the sequential two-stage pipeline-splitting contract.

## 8. Long-Context QSA KV Cache Streaming (`>= 64K`)

When MoE CPU/GPU offload is enabled on single-slot unified targets (`max_batch_size == 1`), `qwen4_graph` supports **QSA KV cache streaming** for long-context runs (`kv_capacity >= 65536`), keeping authoritative `past_key_values.<L>.key|value` tensors in pinned, device-mapped host RAM (`cudaHostAllocMapped`) with an on-GPU CLOCK second-chance hot-block cache (`ep.cuda.dsa_kv_hot_cache_tokens`):

- **Resident in VRAM**: Fixed-size GDN recurrent/convolution banks (36 layers), QSA `PackedSparseAttentionIndexer` compressed `index_key`s (12 layers, still eligible for elastic VMM), `dflash2` sliding-window KV, and a fixed hot-block cache per streamed QSA layer (minimum `16,448` tokens / `4,112` 4-token blocks for zero-overflow `S=8` verification, default `32,768` tokens at `>= 64K`).
- **Streamed from pinned host RAM**: Authoritative `past_key_values.<L>.key|value` buffers (`cudaHostAllocMapped`), avoiding long-context KV VRAM growth and MoE expert eviction at `100K`–`256K` context. On hosts with `< 48 GiB` physical RAM, `ResolveQwen4StreamedQsaLayers` caps pinned host KV at `~1/18` of physical RAM (accounting for `INT8` vs `FP16`/`BF16` KV element size) so cold MoE experts retain OS standby page-cache headroom.
- **Activation & overrides**: Auto-activates at `kv_capacity >= 65536` when elastic VMM KV is unavailable; when elastic VMM KV is active, short-context `<= 32K` sessions keep elastic VMM by default and long-context streaming can be enabled explicitly via `ORT_QWEN4_KV_STREAMING=on` (or `ep.cuda.dsa_kv_hot_cache_tokens` / `ORT_QWEN4_KV_RESIDENT=<tokens>`), plus `ORT_QWEN4_KV_STREAM_LAYERS=<0..12>`.

### Prefix snapshots of long prompts

The engine saves the state of a prompt for later requests with the same prefix: 2.9 GB for 255K tokens of Qwen4-35B. The Qwen4-35B profile `consumer-gpu-32gb` keeps 1 GiB of device memory free when it saves one and moves a snapshot that does not fit to host memory (up to 4 GiB). Beyond about 170K tokens, a snapshot in device memory would fill the card, and Windows would page device memory while decoding.

## 9. DSpine2 Packages (`build_dspine2_package.py`)

`build_dspine2_package.py` turns a Qwen4-35B-A3B DFlash2 package into one that speculates with the Tencent DSpine2 b8 drafter
(`Qwen4-35B-A3B-DSpine2-b8`: 8-row blocks, 7 draft tokens). The recommended package drafts a **tree** and takes its target from a
UBTree package, which has the same weights as the DFlash2 one plus the `tree_parent_ids` wiring:

```bash
python tools/python/qwen4/build_dspine2_package.py \
  --source /data/models/Qwen4-35B-A3B-ONNX-v2/qmoe_int4_Q4_ubtree \
  --out /data/models/Qwen4-35B-A3B-ONNX-v2/qmoe_int4_Q4_dspine2_tree \
  --drafter /data/models/Qwen4-35B-A3B-DSpine2-b8 --target-hf /data/models/Qwen4-35B-A3B \
  --quant int4 --fused all --tree-temperature 1.75 \
  --notes-dir ~/git/dev/models/Qwen4-35B-A3B/qmoe_int4_Q4_dspine2_tree
```

Without `--tree-temperature` and with a DFlash2 source the drafter proposes its greedy chain:

```bash
python tools/python/qwen4/build_dspine2_package.py \
  --source /data/models/Qwen4-35B-A3B-ONNX-v2/qmoe_int4_Q4_dflash2-dymoo \
  --out /data/models/Qwen4-35B-A3B-ONNX-v2/qmoe_int4_Q4_dspine2 \
  --drafter /data/models/Qwen4-35B-A3B-DSpine2-b8 --target-hf /data/models/Qwen4-35B-A3B \
  --quant int4 --fused all \
  --notes-dir ~/git/dev/models/Qwen4-35B-A3B/qmoe_int4_Q4_dspine2
```

Without `--quant` and `--fused` (the defaults are `none`) the drafter is the plain BF16 ONNX graph: it runs on every GPU the target
runs on, and it is slow (a step of 9.2 ms against 4.5 ms for DFlash2 on an H200). `--quant int4 --fused all` is the recommended
build; it needs an sm_90 GPU (H100, H200), and the INT4 tail op at least 128 SMs (H100 SXM and H200 have 132, H100 PCIe 114).

DSpine2 is not a drop-in replacement of the DFlash2 drafter. It has no draft cache of its own: it reads the INT8 QSA KV cache of
the target, the committed Gated DeltaNet states of layers 34 and 38, and, for the last verified row, the feature taps, the input of
the LM head (`h_prev`) and the block selection of the five QSA indexers. The package therefore differs from its source in four ways:

| Change | Detail |
|---|---|
| `model_int8kv.onnx` | the `aux_hidden_states` output is widened from 10,240 to 21,504 columns per row: `[0, 10240)` the feature taps of layers 20/24/28/32/36, `[10240, 14336)` the Gated DeltaNet taps of layers 34 and 38, `[14336, 16384)` `h_prev`, `[16384, 21504)` the first-token block ids of the indexers of layers 23/27/31/35/39 (`id = first_token / 4 + 1`, 0 is padding) as exact bf16 pairs `[hi, lo]` with `hi = id / 256`, `lo = id % 256`. A run keeps the last `min(S, 8)` rows of every part (`Slice` nodes, the rows `h_prev` already has), so a prefill chunk of more than 8 rows still concatenates. The new nodes only read tensors the graph already computes; with `--fused` one op, `Dspine2AuxRows`, builds the whole output in 3 µs, otherwise it is about 14 small kernels and 8 copies (40 µs per step); the builder finds the taps structurally and fails without output when the graph does not have the expected form |
| `dspine2.onnx` + `dspine2.onnx.data` | the drafter, exported from the checkpoint with the embedding and the LM head of `--target-hf` and the INT8 KV scales of the target graph, so it must be re-exported for every source package (`--reuse-drafter` takes an earlier export of the same source). `--quant` and `--fused` (below) change its weights and nodes |
| `genai_config.json` | `model.dflash2` becomes `model.dspine2` (same session options, CUDA graph included); `max_batch_size` and `num_blocks` leave every runtime profile because the DSpine2 verify and drafter run with one request slot |
| `weights_pool.txt` | the `session dflash2` lines are dropped; the drafter owns its weights |
| `libdspine2_ops.so` | only with `--fused`: the fused drafter ops and `Dspine2AuxRows`, registered by `custom_ops_library` in the `session_options` of `model.dspine2` and `model.decoder` |

### Drafter weights: `--quant`

The drafter streams 3.2 GB of BF16 weights per step. `--quant int4` (also `p1`, `int8`, `none` or rules such as
`'lm_head_w=4,*=8'`) rewrites its GEMMs to prepacked SM80 `MatMulNBits` (block 32, `weight_prepacked=1`, BF16 scales; unfused: all
98 weights, 2.3 GB become 0.65 GB; with `--fused all` the ONNX GEMMs that remain are 40 weights, 2.16 GB become 0.61 GB). The
embedding table and the weights multiplied in FP32 stay as they are
(`dspine2_quantize.NEVER`). INT4 of every weight does not change the teacher-forced acceptance length measured by
`dspine2_tf_eal.py --quant` (INT8: the same). The builder packs on the GPU: give it a CUDA device (`CUDA_VISIBLE_DEVICES`),
packing on the CPU takes minutes.

### Fused drafter ops: `--fused`

The unfused drafter is about 2,100 ONNX nodes and 1,550 CUDA kernels per step. `--fused all` (or a list of the regions of
`dspine2_onnx.FUSED_REGIONS`) replaces regions by the custom ops of [`dspine2_ops/`](dspine2_ops/README.md) (for the
GPU of the package, see `--arch` of `dspine2_ops/build.py`; `--custom-ops-lib` takes a prebuilt library, otherwise the builder
compiles one with `nvcc`). The drafter becomes 128
nodes; its CUDA graph takes 0.92 ms on an H200 (unfused about 5 ms, DFlash2: 0.43 ms). The GEMMs of the fused
regions stay ONNX nodes so that `--quant` still rewrites them, with two exceptions: the GEMMs of the tail (`tail` region: the seven
sequential steps after the shortlist) run inside the op, which streams them as packed 4-bit weights when `--quant` gives all six
of them 4 bits (the op `Dspine2TailStepsQ4`, needs at least 128 SMs; any other policy keeps BF16 weights and the op
`Dspine2TailSteps`), and the fused Gated DeltaNet projection `gdn_w_all_*` has 17 rows: `--quant int4` relies on the tensor-core
GEMV of ONNX Runtime for 17 to 24 rows of that shape. With an ONNX Runtime that lacks it, keep those weights in BF16
(`--quant "gdn_w_all_*=16,*=4"`), which is faster there.

### Tree drafts: `--tree-temperature`

The tail of the drafter is a sequential model: each draft depends on the tokens before it, so it gives real conditional
probabilities. `Dspine2TailStepsQ4` uses them for a best-first search: from the pending token it repeatedly adds the most probable
continuation of any path, until the tree has seven tokens, which is the same eight verify rows as the chain. The temperature only
softens the probabilities that rank the nodes; 1.75 accepted most in teacher-forced replays, sampled and greedy
(`dspine2_tf_eal.py --tail chain tree:7:1.75`: T=1 3.07 to 3.64, greedy 3.32 to 4.03 tokens per step). The kernel evaluates four
nodes per round, the known ones and guesses from the first pass, so a tree takes about three rounds instead of seven; the guesses
change the time and never the tree.

The config of a tree package sets `sampled_proposal` `shared_noise`: a sampled turn draws with noise that the drafter knows, which
the tail op adds to the scores of its candidates (input `draft_noise`). On an RTX 5090 that accepts 5% more tokens per step at T=1
than `greedy_path`.

`tree_budget` is 7 in the config. The runtime drops the last nodes of a tree when they are not worth a verify row; with all
experts on the GPU DSpine2 trees use a row cost of 0.01, so that is rare.

### Performance (H200, one request, SPEED-Bench harness)

Against the DFlash2 package `qmoe_int4_Q4_dflash2-dymoo`: 6 suites, 139 requests, 1,024 new tokens per request, CUDA graphs, base
config (`ORTGENAI_ENABLE_RUNTIME_PROFILE=none`), sampling at T=1, top-k 20, top-p 0.95. AL = tokens per verify step, speed in
decode tokens per second. The tree package, both packages on the same ONNX Runtime and GenAI build (T=1: mean of three paired
runs, x1.081, x1.081 and x1.062; the others: one pair):

| Sampling | DFlash2 AL / tok/s / ms per step | DSpine2 tree AL / tok/s / ms per step | AL | tok/s |
|---|---:|---:|---:|---:|
| T=1 | 2.909 / 643.0 / 4.524 | 3.590 / 691.3 / 5.194 | x1.234 | **x1.075** |
| greedy | 3.164 / 691.8 / 4.573 | 3.995 / 769.9 / 5.189 | x1.263 | **x1.113** |
| T=1, 100K context | 2.751 / 544.7 / 5.051 | 3.555 / 609.3 / 5.834 | x1.292 | **x1.119** |
| greedy, 100K context | 3.002 / 587.3 / 5.112 | 4.066 / 697.9 / 5.827 | x1.354 | **x1.188** |

The gain grows with the context, because the acceptance does and the step does not. At T=1 the short qualitative prompts (about 100
tokens) are 4% slower than with DFlash2 (x0.961), 1K prompts x1.027, 2K x1.062, 8K x1.086, 16K x1.102 and 32K x1.141.

These numbers need an ONNX Runtime whose `PackedSparseAttentionIndexer` merges the path blocks of a tree when it emits the
selection and whose `MatMulNBits` has the 17 to 24 row tensor-core GEMV; without them a step takes 0.12 ms longer (x1.053 at T=1).

The chain package (`--source` a DFlash2 package, no `--tree-temperature`):

| Sampling | DFlash2 AL / tok/s / ms per step | DSpine2 chain AL / tok/s / ms per step | AL | tok/s |
|---|---:|---:|---:|---:|
| T=1 | 2.885 / 642.1 / 4.493 | 3.202 / 603.8 / 5.304 | x1.110 | **x0.940** |
| greedy | 3.155 / 692.3 / 4.557 | 3.717 / 705.0 / 5.273 | x1.178 | **x1.018** |

A chain accepts 11% (T=1) to 18% (greedy) more tokens per step, and the gain grows with the context (greedy: x1.095 at the
qualitative prompts, x1.265 at 32K), but its step is about 0.7 ms longer: the drafter takes 0.92 ms against 0.43 ms, the verify
with the widened `aux_hidden_states` 0.22 ms longer (4.23 ms against 4.01), and the commit, the fold and the gaps between the two
graphs 0.06 ms longer (CUDA-graph trace of the 2K suite, greedy; the GPU is busy for 98% of the step). Net, greedy decoding is
1.8% faster (x1.090 at 32K, x1.062 at 16K, x0.947 at the short qualitative prompts)
and T=1 decoding is 6% slower (only the 32K suite wins, x1.038). The same package without `--quant` and `--fused` runs at x0.54
(T=1), with `--quant int4` only at x0.59.

The output of a greedy run of the chain package is token identical to the one of the DFlash2 package for 133 of 139 requests (the
others diverge at numerical near ties). A tree package, a UBTree one as well, is not comparable token by token: its target computes
the Gated DeltaNet recurrence with another, equivalent formula, so the tokens depend at rounding level on how they were grouped into
steps. The tokens a step accepts do not depend on the other branches of its tree. The INT4 drafter picks its CUTLASS GEMM tactics by timing at the first run of a
session, so its proposals, and with them the tokens at near ties and AL (T=1: +-3% between sessions), vary at rounding level.
`ep.cuda.gemm_tactic_cache_prefix` with `ep.cuda.gemm_tactic_cache_mode` `save` (once) and `load` pins them for A/B comparisons.

### Running a DSpine2 package

* The path serves one request at a time: the load rejects `max_batch_size` other than 1, a split (dual-GPU)
  target, streamed KV and suffix lookup, and `sampled_proposal` other than `greedy_path`, `shared_noise` (trees) or `none`. Prefix snapshots of prompts are
  off (the tap history of the drafter is not part of a snapshot).
* The package accepts sessions of up to `kv_capacity - 4` tokens (`model.qwen4_graph.kv_capacity` is 33,032). A 256K session needs
  a config overlay `{"model": {"qwen4_graph": {"kv_capacity": 262152}}}` (`og.Config.overlay`); the `num_blocks` of the package
  cover it.
* On a device with more than 30 GB the runtime selects one of the profiles `consumer-gpu-32gb` / `-48gb` / `-64gb`, which set
  `prefill.min_chunk` to 2048 (the base config has none). With it decoding fails with an illegal memory access; the DFlash2 v2
  package fails the same way, and the cause is not known. Run these packages with `ORTGENAI_ENABLE_RUNTIME_PROFILE=none`, which
  selects the base config.

The target weights, PLE data and tokenizer files are hard linked from the source package. The exporter needs torch with CUDA, `onnx`,
`onnx_ir`, `onnxscript` and `safetensors`; the tests of the graph surgery and the package transform need only `onnx`:

```bash
cd test/python/builder && python -m pytest test_qwen4_dspine2_package.py -q
```

The drafter graph (`dspine2_onnx.py`) is checked against the PyTorch reference of the checkpoint (`dspine2_reference.py`), and
`dspine2_tf_eal.py` measures its acceptance length with teacher-forced replays of recorded rollouts.
