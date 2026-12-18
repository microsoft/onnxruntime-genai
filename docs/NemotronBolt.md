# Native Nemotron-3.5 Bolt / LiLiCorr

`nemotron_bolt` implements single-CUDA-device greedy generation through
both the batch-one Model / Generator API and the `Engine` API (`og.Engine`).
`Generator` accepts dense `GroupQueryAttention` caches (`[1, 2, capacity, 128]`) as well as
`com.microsoft:PagedAttention` block pools (`[num_blocks, 256, 2, 128]`).
Dense and single-bank targets run on `og.Engine` through a single-slot adapter that shares
the Generator's native execution state. Multi-request `og.Engine` batching requires a
dynamic-prefill `com.microsoft:PagedAttention` target graph with
banked `Mamba2Verify` recurrent state (`past_conv.%d` `[num_state_banks, 8, 10240, 3]`,
`past_ssm.%d` `[num_state_banks, 8, 128, 128, 64]`, `state_row` `[batch_size]`,
`state_slots` `[batch_size]`, `logit_rows`, and `aux_rows`), supporting `max_batch_size`
in `1..64` with continuous batching over the shared `PagedAttention` block pool and
batched DFlash2 drafter (mixed chunked prefill + speculative decode and CUDA-graph
batched decode) plus `runtime_profiles`.
The implementation runs the R8 verification / dynamic-R prefill target and the
LiLiCorr DFlash2 drafter directly in C++ with ORT. No Python inference bridge or
synthetic logits are involved.

## Package configuration

Use `model.type: "nemotron_bolt"`, `model.vocab_size: 131072`,
and `model.decoder.filename: "model.onnx"`.
For converted `com.microsoft:PagedAttention` packages (`examples/python/nemotron-bolt-prefill.py`),
`model.context_length` and `search.max_length` are promoted to `max_position_embeddings`
(`262144` / `256K`), `block_table` columns are bounded per sequence to
`ceil((context_length + 8) / 256)` (`1025` blocks = `262,400` KV slots), and disjoint
`runtime_profiles` automatically size `max_batch_size` (`1, 2, 4, 8`) and `num_blocks`
(`133, 261, 1029, 2058, 4116, 8231`) by GPU VRAM (`24 GiB` through `> 84 GiB` RTX PRO 6000 / H200 / B200).
For legacy fixed-R8 dense-KV graphs with KV capacity 135168, use
`model.context_length: 135160`; dense-KV `context_length`
must reserve at least eight scratch positions below the graph's KV capacity.
`search.max_length` includes the prompt and must not exceed `context_length`.
Usual BOS/PAD/EOS fields apply, including an EOS list such as `[2, 11]`.

When deriving configuration from graph metadata, subtract eight from the reported
KV capacity in **both** `model.context_length` and an explicit `search.max_length`.
Omitting `search.max_length`, or setting it to zero in JSON, defaults it to the
model context length. The reserve is conservative fixed-block scratch space:
even a final partially delivered round executes all eight target rows.
It does not reduce the allocated KV tensor or the CPU `total_sequence_length`
input, which both retain the graph's full capacity of 135168.

Configure the LiLiCorr `model.dflash2` section with five layers,
block size 8, seven drafts, top-k 8, mask 990, sliding window 1024, and
`inputs.anchor_row_index: "anchor_row_index"`. Set its filename to the packaged
drafter ONNX path. For speculative decoding, configure **both** sessions with
the CUDA provider and `enable_cuda_graph: "1"`. The legacy plugin provider's
`min_num_runs_before_cuda_graph_capture: "2"` option is not supported by the
built-in CUDA provider; do not carry it into that configuration.
Set `ep.cuda.arena.use_cuda_mempool: "1"` in both session-options objects.
On loaded ORT runtimes 1.32 or newer, native Bolt automatically defaults the drafter
session config entry `session.paged_attention.skip_input_sanitizer` to `"1"`,
enabling padded drafter replay. Explicit entries are preserved: set `"0"` to opt
out. Older or unrecognized loaded runtimes keep partial-row proposals unpadded
and uncaptured, even with an explicit `"1"`. This policy uses the loaded runtime
version, not the build headers or negotiated API table. Fixed-request
packing requires a windowed drafter; full-attention DSpark keeps its existing
non-fixed execution path.
Legacy custom-op graphs require their matching `custom_ops_library` or
`custom_ops_libraries` registrations. Graphs converted to the corresponding
`com.microsoft` contrib operators require an ORT build containing those kernels
instead. Remove custom-library registration only after converting and validating
both target and drafter graphs.
Provider-specific memory/GEMM settings from the
reference runtime may be retained. Decoder cache name mappings and
layer counts are not used: the native state validates the actual graph metadata.
The standard decoder input keys `past_sequence_length: "seqlens_k"` and
`total_sequence_length: "total_sequence_length"` are accepted, but do not
override these native bindings. No decoder `state_groups`, `sliding_window`, or
Engine settings are needed for Generator execution. Decoder `sliding_window` is rejected.
For dense targets, optional `engine.dynamic_batching` settings with
`max_batch_size: 1` configure native snapshot and memory policy for both APIs;
`num_blocks` and `max_batch_size > 1` require a PagedAttention target (see
[Engine and PagedAttention](#engine-and-pagedattention)). See
[native Bolt prefix caching](paged_attention_engine.md#native-bolt-prefix-caching)
for checkpoint retention, enablement, and memory limits.
The drafter's internal paged cache and sliding window do
not make the target paged or windowed.
There are no Bolt-specific JSON fields.
Set `speculative.max_draft_tokens: 7` for speculative decoding; the verify width
is fixed, not adaptive. Ordinary greedy decoding accepts `max_draft_tokens: 0`
and executes fixed-R8 target blocks, committing only the first row. Configuring
the model itself with zero draft tokens skips loading the drafter; requesting
zero draft tokens from a model configured with a drafter leaves its weights
loaded. These are different memory-measurement configurations.
Target-only decoding permits capture to be disabled. Requesting capture requires
a capture-enabled target session; speculative decoding requires both a loaded
drafter and capture.

With a plugin CUDA EP, register its library **before** constructing the model:

```python
import onnxruntime_genai as og

og.register_execution_provider_library("CUDAExecutionProvider", "/runtime/libonnxruntime_providers_cuda.so")
model = og.Model("/models/bolt")
params = og.GeneratorParams(model)
params.set_search_options(do_sample=False, max_length=4096)
generator = og.Generator(model, params)
generator.append_tokens(prompt_ids)
while not generator.is_done():
    generator.generate_next_token()
tokens = generator.get_sequence(0)
stats = generator.get_speculative_stats()  # Python dictionary
```

For the built-in CUDA EP, omit the execution-provider-library registration.
Provider-library registration and custom-operator-library registration are
separate mechanisms.

The plugin, ORT runtime, GenAI core/CUDA add-on, and custom operators must be
mutually compatible. ORT API 27 or later is required to release captured graphs.
Point `ORT_LIB_PATH` at the compatible runtime library.
Set `ORT_ENABLE_CUDNN_FLASH_ATTENTION=0` before loading the runtime, as in the
reference environment; the cuDNN attention path is not capture-safe
for this fixed-R8 graph.
The build-local bare `onnxruntime_genai` extension can be imported directly by
putting `build/cuda/src/python` on `PYTHONPATH`; make the GenAI libraries and CUDA
dependencies available to the dynamic loader. This does not require installing
or replacing any global Python package. Keep the CUDA plugin registered for the
process lifetime with the supplied ORT build: explicit unregistration can
invalidate ORT's shared allocators and fail during runtime shutdown, even after
all models have been destroyed. Normal Python module cleanup tears down GenAI.

## External operator contract and provenance

The target exporter and `bolt` custom operators are external dependencies.
Tensor names, types, and shapes are necessary checks, not proof of compatibility.
Package labels such as "v9", "v10", or "qualified" and the filename
`libbolt_ops.so` are not immutable version pins.

The exporter and operators must satisfy all of the following:

- **Aliased state:** each `past_*` input and corresponding `present_*` output
  have exactly the same backing allocation. Operators must support this aliasing,
  not assume disjoint input/output storage. Allocations remain alive and at
  stable addresses throughout all executions and captured-graph replays.
- **Recurrent rows:** `state_row` selects the initial convolution and SSM state
  from the previous call, in the range 0 through 7. That selected state must be
  read before an in-place write can overwrite it. Output row `r` is the state
  after consuming input rows 0 through `r`. After accepting `m` drafts, the next
  call selects row `m` and advances the logical KV length by `m + 1`; rejected
  recurrent rows must never influence the committed continuation.
- **Dense KV and padding:** for logical past length `L`, a call processes eight
  tokens starting at `L`, passes device `seqlens_k = L + 7`, and passes the full
  allocation capacity as the CPU scalar `total_sequence_length`. Attention must
  remain causal for each row and ignore stale KV beyond the logical prefix.
  Later calls overwrite rejected positions. A padded final prompt chunk commits
  only its valid rows and selects its last valid recurrent row.
- **Capture and streams:** all operator work must follow the CUDA EP stream and
  be capture/replay safe. Captured work must read mutable input values, including
  `state_row`, on every replay rather than baking in their warmup values.
  The current runtime executes four dummy target runs and four dummy drafter
  proposals with capture delay two, discards their outputs, and synchronously
  resets caches before ingesting a real prompt. Changing adapters is unsupported.
  Graph resources must be releasable when a generator is destroyed without
  invalidating the model-owned sessions or another sequential generator.

Independent package qualification requires a published manifest containing:

- Immutable source URLs and full commit IDs for the exporter, custom operators,
  GenAI, ORT, and CUDA EP; any source patch hashes; and the export/build commands.
- SHA-256 hashes for the target graph and **all** external weight files, drafter
  graph/weights, configuration, tokenizer, custom-op library, runtime libraries,
  and GenAI binaries. Drafter weights and auxiliary-layer selection must match
  the target checkpoint.
- Independently generated prompt/expected-token fixtures, with the reference
  implementation revision and model/checkpoint hashes, rather than tokens
  generated by this runtime or its target-only verification helper.

This PR does not currently publish that manifest or independent token fixtures.
The configuration above describes the required interface, not a certified
exporter/library/model combination. Package compatibility remains unverified
until those artifacts are supplied.

## State and public-token semantics

Prompt ingestion uses the same fixed-R8 target, eight tokens per call. Intermediate
chunks execute asynchronously without host readback; the final chunk is padded
but only valid rows are committed, and its last valid row selects the recurrent
state and first generated anchor. The drafter then ingests the prompt's trailing
sliding-window suffix (`<= context_window`) in a single proposal pass after the
final prompt chunk. Target `past_*` and `present_*` share the same allocation. Verification consumes `[anchor, seven drafts]`,
advances dense KV length by `accepted + 1`, and selects recurrent row `accepted`.
Only accepted context reaches the drafter. Its packed row maps preserve the real
last-context `anchor_row_index`, even when padded to eight rows for graph replay.

### Prompt chunk size

A target whose `input_ids` row dimension is symbolic (`[1, target_rows]`) ingests prompts in
larger uncaptured chunks; the R8 verification graph and its CUDA graph are unchanged. Set the
rows per chunk with the standard `search.chunk_size` option, either in `genai_config.json`
(`"search": {"chunk_size": 2048}`) or per generator with
`params.set_search_options(chunk_size=2048)`.

| `search.chunk_size` | Prompt ingestion |
|---|---|
| absent | 4,096 rows per chunk |
| 1–8 | fixed R8 path |
| > 8 | that many rows per chunk, capped at the KV capacity minus 8 |

Fixed `[1, 8]` targets accept only `search.chunk_size <= 8` and reject larger values.

### Engine and PagedAttention

Dense and single-bank targets run on `og.Engine(model)` through a single-slot
fixed-slot adapter (`max_batch_size: 1`) that shares the Generator's native state,
including [native Bolt prefix caching](paged_attention_engine.md#native-bolt-prefix-caching).

Target graphs converted to `com.microsoft:PagedAttention` expose
`past_key_values.%d.{key,value}` / `present.%d.{key,value}` with shape
`[num_blocks, 256, 2, 128]` plus `cumulative_sequence_lengths`,
`past_sequence_lengths`, `block_table`, and `attention_metadata`. Paged targets skip
KV zeroing on reset and the 128-key split-K boundary double-verification. A banked
dynamic-prefill PagedAttention target runs on a multi-slot fixed-slot executor with
`engine.dynamic_batching.max_batch_size` (or `engine.static_batching.max_batch_size`)
in `1..64`. Every `Engine::Run()` step admits resident decoders first (one speculative
round of `1..8` greedy tokens each), then prefill chunks, honoring stop strings, EOS,
turn token budgets, and `engine.get_speculative_stats()`. The step's
`engine.dynamic_batching.max_scheduled_tokens` budget is shared: each decoder costs eight
rows, and prefill is capped by both the remaining budget and `search.chunk_size`
(which defaults to `max_scheduled_tokens`). The first admitted row may exceed the
budget so every step makes progress.

All slots share one `256`-token block pool. Its size comes from, in priority order,
`device_memory_budget_bytes` (with `device_memory_headroom_bytes`),
`num_blocks`, or `gpu_utilization_factor`. `num_blocks` is the whole paged budget, so the
DFlash2 pool and embedding reservations are deducted from it; automatic sizing runs after the
DFlash2 session is loaded and also deducts banked recurrent state. Without any of these settings the pool holds `max_batch_size`
full-context requests (`max_batch_size * ceil((context_length + 8) / 256)` blocks).
When a turn's prefill is first admitted, it reserves its worst-case block count
(`ceil((prompt + remaining turn budget + 8) / 256)`), so resident requests can always
finish; a new turn waits until enough unreserved blocks exist, preserving arrival order.
Size `num_blocks` for `max_batch_size` concurrent requests at their expected
`prompt + max_new_tokens` (each request needs at least one block); a smaller pool remains
correct but serializes requests whose reservations do not fit together.
`prefix_caching: true` requires a dense target with `max_batch_size: 1`.

A new turn on the same Engine `Request` resets its slot (recurrent banks, KV blocks,
and drafter context) and re-prefills the whole conversation history from position 0.
Output is unchanged, but follow-up TTFT grows with history length; reusing the
previous turn's committed state is a planned follow-up.

The pinned native H128 Flash attention route partitions split-K work in 128-key tiles using the
padded endpoint of each R8 call. Crossing a tile boundary inside a speculative
block can therefore change BF16 attention arithmetic relative to target-only
row zero, even with identical queries and valid-prefix KV. Speculative decode
segments such blocks at the arithmetic boundary. Each segment still executes
the native R8 graph with its own live state; all eight logical recurrent
snapshots, logits, prediction IDs and auxiliary rows are merged on device before acceptance.
Prefill and ordinary decoding are unchanged. A segmented verification round
uses two actual target passes, which are included in `target_forward_passes`
and `target_verify_forward_passes`; acceptance and round counters still describe
the single seven-draft proposal. No reference routes, logits or caches are used.
Temporary snapshot workspace contains only the prefix rows and is released
after the merge completes on the device stream. Tail rows move in place using
non-overlapping row copies; all graph-bound buffer addresses remain unchanged.

Target and drafter capture/warm on dummy state, then reset before processing the
real prompt. Each generator owns independent buffers and graph annotations.
Drive generators sequentially; concurrent calls on a shared model are unsupported.
Speculative blocks are buffered internally but each `generate_next_token()`
exposes exactly one token. EOS and the total-length budget stop public delivery
without leaking lookahead. `get_speculative_stats()` reports actual forward
passes and acceptance counts; it does not estimate a baseline speedup.
Timing and estimated-speedup fields remain zero; use external wall-clock timing
for throughput rather than interpreting those fields as measurements.

Generator construction includes fixed-capacity allocation, target and drafter
warmup/capture, and cache resets. TTFT measured only after construction excludes
all of those costs. A performance report must record model loading, allocation,
target capture, drafter capture, reset, TTFT, and warm decode separately; capture
subphases require instrumentation inside construction, not subtraction of
unrelated wall-clock measurements. Publish the harness, exact prompt IDs, warmup
and EOS/budget rules, raw results, hardware/software versions, and before/after
runtime and custom-op revisions. Hold custom-op bytes fixed to attribute a gain
to the runtime alone; combined runtime/kernel changes are not an isolated
runtime speedup. No reproducible startup-cost or before/after performance
evidence is currently published with this PR.

Only reset-to-zero rewind is supported: `generator.rewind_to(0)` clears target
state, drafter context, and pending tokens. Continuing with a second
`append_tokens()` requires this reset or a new generator. Sampling, beams,
guidance, nontrivial penalties, external speculative strategies,
nonzero rewinds, extra inputs, and logits access/replacement are explicitly
unsupported. In particular `get_logits()` fails rather than fabricating scores.

## Focused native tests

`engine_unit_tests --gtest_filter='NemotronBolt.*'` runs CPU-only acceptance,
EOS, budget, search-option, public-token, and reset tests. To additionally check
sequential generators and resets with the real CUDA graphs, set
`ORTGENAI_BOLT_TEST_MODEL` to the package directory and run
`engine_unit_tests --ep_dir /runtime --gtest_filter='NemotronBoltGPU.*'`.
These opt-in GPU tests check repeatability and compare speculative decoding with
the same target implementation; neither comparison is an independent reference
oracle. Qualification additionally needs pinned expected-token checks after
reset and at every output-budget boundary, terminal EOS, every recurrent
acceptance row, and prompt lengths immediately below/at/above an eight-row chunk,
the drafter context window, and the supported capacity (with rejection above
capacity). Those independent real-graph checks remain outstanding.

The compact prefix/tail merge also has a standalone CUDA regression using the
tiny GPT-2 fixture rather than a Bolt package. Set
`ORTGENAI_TEST_CUDA_PREFIX_MERGE=1` and select
`NemotronBoltGPU.VerificationPrefixMergePreservesAllRowsWithCompactScratch`.
It checks every split from one through seven rows, including the full supported
FP32 recurrent-state shape, and verifies unchanged graph-bound addresses.

`IdenticalCandidatePrefixReplay` compares sequential and block logits plus every
recurrent and valid-prefix KV boundary from byte-validated identical prior state.
`LiveOrdinarySpeculativeBoundaryStates` compares complete finite cache/logit
boundaries using two independently advancing live generators, repeats requests
after reset, and checks full token identity against supplied `expected_ordinary`
fixtures. Set `ORTGENAI_BOLT_TEST_CASES` to a JSON object containing `cases`
(`case_id`, integer `prompt_ids`, `max_new_tokens`, `expected_ordinary`) and
`ORTGENAI_BOLT_OUTPUT` to an owned report prefix. These remain same-runtime
consistency tests, not independent HuggingFace execution.

The original custom-op package's benchmark scores remain scoped to its pinned
runtime. Migration checks compare custom-op and contrib-op results in the same
decoding mode. A pre-existing ordinary-versus-speculative sequence difference
must be disclosed separately; passing migration checks does not establish
ordinary/speculative equivalence or final release readiness.

## Direct GGUF weight loading (`gguf_initializers`)

A Bolt package can omit `model.onnx.data` entirely and map all 843 target weight
tensors directly from `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf` by setting
`"gguf_initializers": "gguf_initializers.json"` under `model.decoder` and
`"gguf_initializers": "dflash2_gguf_initializers.json"` under `model.dflash2`.
Shared tensors (`token_embd.weight` and `output.weight`) marked with `"share": true`
are uploaded once to GPU memory and shared across the target and drafter sessions.
See [GGUFInitializers.md](./GGUFInitializers.md) for the complete schema and format details.
