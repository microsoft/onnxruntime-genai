# Paged Attention Engine

This document describes how the paged attention engine and continuous batching work in the current codebase. It is intended to be the living architecture guide for this part of ONNX Runtime GenAI.

Update this document whenever a change affects request admission, scheduling, paged KV-cache ownership, model input packing, sampling, transaction behavior, request completion, or failure handling. Keep model deployment recipes, validation reports, and historical performance measurements outside this guide; it describes the behavior that exists on the current branch.

## Scope

The `Engine` can use either static batching or dynamic batching. This document focuses on the dynamic path used by models configured with `engine.dynamic_batching`, because that path provides continuous batching and uses the paged KV cache.

The dynamic path manages paged KV decoder state together with per-request search and sampler state. When the decoder manifest also declares `fixed_conv` or `fixed_recurrent` state groups, `PagedCacheManager` owns a `FixedStatePool` and reserves, stages, and commits its per-request slots inside the same transaction as the paged blocks. `HybridDecoderIO` binds those fixed tensors alongside the existing packed variable-length contract. Execution is selected from manifest capabilities rather than model names, and every Engine-owned mutable state participates in the same transaction boundary.

`model.decoder.kv_cache.format` declares the KV cache format the decoder graph stores. The
format is part of the model (the attention nodes' `k_cache_format` / `v_cache_format` attributes,
the cache storage types, and the side planes); ONNX Runtime does not change it when it creates a
session, and GenAI rejects `session.kv_cache.*` session options. A package ships each format as a
graph variant written by `python -m onnxruntime.tools.kv_cache_format_variant` next to the shared
weights, and a runtime profile selects a variant and declares its format together
(`overlay.model.decoder.filename` and `overlay.model.decoder.kv_cache`). Writing a variant needs an
ONNX Runtime Python package built from `main` at or after commit `048b64ed7f13`; the 1.32 wheels do
not include the tool. Running one needs the CUDA plugin execution provider from the same revision or
later, built with the format's kernels.

Profiles do not switch the graphs of a decoder pipeline: each `model.decoder.pipeline` stage names
its own file, so a pipeline needs a separate `genai_config.json` for each set of stage variants.
Selecting a profile that sets `decoder.filename` or `decoder.kv_cache` for a pipeline fails. When
`qwen4_graph.prefill.dense.filename` names the base decoder graph (unified prefill), it follows the
profile's decoder graph, so prefill stays unified.

The declaration is resolved after automatic runtime-profile selection. With `strict=true` (the
default), session creation checks it against the session's tensor storage types, packed head
extents, and side-plane types and extents. The side plane it checks is the one the paged cache
binds: `<cache>_side`, or the configured scale cache, which a variant can keep under its original
name and in rank 3. Qwen4 checks the selected target graph, including both dual-GPU partitions and
recreated sessions, against each partition's own paged layers. Qwen4 runs another graph of the
package in place of the decoder graph (a context tier, an MTP draft count, or an offload target)
only when that graph is known to store the decoder graph's KV cache formats, so a variant a profile
selected stays in effect. The comparison covers storage types and legacy quantization as well as the
format attributes, so an INT8 graph exported without them is kept too. It does not compare the
values of static scales, because the chosen graph writes and reads its caches with its own. Only an
undeclared native decoder graph can be replaced by a graph with another format. Graphs whose
sessions share the MTP head cache (the fold target and `fold.head_r2`, or the S=1 and S=2 heads)
must store it in the same format and, for a format with static scales (`PER_TENSOR` or
`PER_CHANNEL`), with equal key scales and equal value scales. The scales are read from the FP32
initializers of the graphs, inline or external; a shared cache whose scales cannot be read, or whose
scale initializer the weight pool or a GGUF mapping replaces, is refused. The scales in
`prefill.constants` must likewise equal those of the target graph, whose caches the separate prefill
quantizes. When an Engine on another thread takes over a model, the sessions are recreated from the
package files, which must keep the formats, static scales and cache tensors of the graphs the model
was created with, including graphs the caller supplied from memory. The strict declaration checks
are **layout checks, not codec attestation**: ORT's session tensor metadata does not expose the
effective attention codec or rotation, so equal-layout codecs such as rotated and unrotated INT8
cannot be distinguished. `strict=false` accepts a graph whose layout differs from the declaration;
Qwen4 then treats a graph it cannot read as possibly CPTC.
Preset names that the shared grammar parks (`bf16k_fp16v`, `int8_token_head`, `int4_token_head`,
`sealkv_*`) still declare their formats.

Qwen4 runtime-format side planes are in-place stores, including on Stage 0 of a
dual-GPU target. Each side-plane output shares its corresponding input allocation
across ring phases and subsequent decode calls; it does not rotate with recurrent
state banks. Separate dense prefill (`FastHandoff`) does not support packed or
side-plane KV caches and rejects them at load time, for the target's caches and
for the MTP head cache that `prefill.head_kv` fills; use unified prefill or set
`prefill.enabled=false` instead.

> **Experimental low-level API:** An Engine creates model-bound Requests. `BeginTurn()` queues both
> initial input and later continuation input and snapshots an opaque `TurnOptions` object. Request
> creation can also snapshot a prompt-plus-generated session-token limit. Successful Turns receive
> nonzero, monotonically increasing request-local IDs; zero means no Turn. `Run()` performs
> synchronous progress and writes zero or more typed `EngineEvent` records into caller-provided
> storage; capacity one preserves one-event pacing. Token and completion payloads are selected by
> event flags.
> `CancelTurn(turn_id)` stops only the named Turn.
> `RewindToStartOfTurn(turn_id)` retains the prefix before a named Turn after the current completed
> attempt's events are drained. The next Turn replays that prefix with its new input.
> The operation is `OgaRequestRewindToStartOfTurn` in C and `rewind_to_start_of_turn` in Python.
> `Close()` releases Engine resources.
> `OgaCreateEngine` retains shared ownership of the underlying Model, so the caller may release its
> `OgaModel` handle after successful Engine creation. The Model remains alive until Engine teardown
> and the release of any other retaining objects.
>
> **Single-owner requirement:** One host-owned thread must perform all Engine and Request operations,
> including request creation, `BeginTurn()`, `Run()`, `CancelTurn()`, `RewindToStartOfTurn()`,
> and `Close()`. Other host threads marshal commands and copied inputs to that owner. The
> Engine enforces its owner thread and has no worker thread. Final
> Request-handle release may occur on another thread because it only publishes abandonment work.
> External handle zero/one transitions serialize the C-API self-owner and abandonment state, so a
> concurrent final release and handle reacquisition cannot lose the Request lifetime. The Engine
> strongly retains the Request until cleanup runs at the next serialized Engine boundary.

The main implementation is under `src/engine/`:

| Responsibility | Main files |
| --- | --- |
| Top-level orchestration and transaction handling | `engine.h`, `engine.cpp` |
| Request lifecycle and per-request search state | `request.h`, `request.cpp` |
| Batch planning and request admission | `scheduler.h`, `scheduler.cpp`, `decode_first_scheduler_policy.*` |
| KV-cache capacity planning and ownership | `cache_manager.h`, `cache_manager.cpp`, `paged_key_value_cache.h`, `paged_key_value_cache.cpp` |
| Speculative cache reservation | `paged_cache_reservation.h`, `paged_cache_reservation.cpp` |
| Fixed recurrent and convolutional state slots | `fixed_state_pool.h`, `fixed_state_pool.cpp` |
| Packed model inputs and logits selection | `decoders/varlen_decoder_io.h`, `decoders/varlen_decoder_io.cpp` |
| Model execution boundary | `model_executor.h`, `model_executor.cpp`, `decoders/simple_decoder.cpp` |
| Batched token sampling | `scheduled_requests.h`, `scheduled_requests.cpp` |
| Planned work and transaction outcomes | `step_plan.h` |
| State consistency checks | `engine_invariants.h`, `engine_invariants.cpp` |
| Prepared media, bounded ownership, encoding, and positions | `media.h`, `media.cpp` |

## Vision inputs

Compatible packed vision packages support `request.begin_turn(formatted_prompt, turn_options, images=images)` in Python, `OgaRequest::BeginTurn(formatted_prompt, options, images)` in C++, and `OgaRequestBeginTurnWithImages` in C. The original token overload is unchanged. The prompt overload also accepts text without images. Engine types remain independent of Generator parameters and state; callers do not create a multimodal processor.

Text-only packages reject image inputs and cannot configure a vision encoder. A complete Engine vision export must include the supported encoder, processor assets, pure CPU token lookup, and packed decoder. Changing the type label or retaining image markers in a tokenizer does not add vision support. The runtime validates these component and position contracts before accepting images; ordinary Generator vision packages retain their separate execution path.

The input is an explicitly formatted **incremental turn**, not messages or unformatted text. The Engine applies no chat template. Use the package's chat template to supply its image markers in input-image order; do not pre-expand them. Only PNG/JPEG images with inspectable dimensions and a supported processor are accepted. Audio, video, streaming, cross-attention, and Generator merge-embedding packages are not enabled by this interface.

On a vision Engine, the token-only overload rejects image-marker IDs. Image markers require the formatted prompt and matching ordered image inputs; they cannot silently fall back to token embeddings.

Packed vision with MTP is not enabled. Supported block drafters, CUDA capture, cache formats, execution providers, and resource profiles depend on the exported model; see the [Model Builder guide](../src/python/py/models/README.md). Vision-targeted adapters are rejected rather than silently discarded; merge them into the source checkpoint before export. Text-only adapters can still accompany packed vision.

Admission synchronously inspects dimensions, validates marker counts and session limits, and preprocesses into owned canonical host patches. Exact expanded tokens are checked before decoding pixels, including room for a generated row; raw-token counts plus image rows need not equal the final prompt length. Invalid admission preserves prior history and the next Turn ID. After success, callers may release the image handle. Neural vision encoding happens during `Run()`, outside decoder reservation. When no decoder work is ready, one `Run()` can encode one image and produce **zero events** without advancing request tokens, RNG, cache state, or positions. Continue while `has_pending_requests()` is true. Runnable text/decode peers take priority over preparation; the existing decode-first starvation limitation is unchanged.

There is no encoder aging rule or reserved preparation step: sustained runnable text traffic can indefinitely delay image preparation. Once that traffic drains or becomes non-executable, pending image preparation can proceed. Applications requiring bounded image latency must bound competing work; this feature does not change the Engine's strict priority policy.

The scheduler checks prospective prefix hits before requesting features. Prefill ranges split at media boundaries whether features are cold or resident, so feature-cache residency does not change recurrent-state chunking. Individually fitting images need not coexist. Whole images are encoded even when a chunk or prefix hit starts inside one. The decoder still performs its pure CPU token lookup, then replaces exactly the image rows with projected features. Cache lengths, token usage, and session limits count expanded decoder rows, not rotary-coordinate extents. Model-specific positions derive from retained image geometry for prefill, generated text, continuation, and rewind. Encoder/prefill execution is eager; eligible decode/speculative steps retain the existing CUDA graph path.

Rotary-history bindings retain fixed architecture-context geometry; their initialization and transfer are not bounded by the current prefill chunk.

Exact canonical content and geometry are interned within the Engine. Private row identities feed only the existing collision-checked prefix cache, never the model, tokenizer, policies, or drafter. Different image content cannot adopt media-dependent state or descendants. Optional identity eviction may cause a safe cache miss. Hybrid fixed-state and DFlash checkpoints use the same enriched prefix lineage. When the cache enables prefix reuse, media-bearing prefills align to the furthest complete block within their assigned budget when one fits, so matching hybrid snapshots can be published.

### Media limits and failures

`engine.dynamic_batching.media_host_bytes` defaults to 536870912 (512 MiB) and bounds retained canonical patches/identities plus a conservative synchronous preprocessing reservation. `media_device_bytes` defaults to 134217728 (128 MiB) and bounds reclaimable projected features. Both are positive integer byte counts, accept ordinary overlays and runtime profiles, and share the parser's maximum exact integer limit of 9007199254740991 (also limited by platform `size_t`). Features are charged to the feature limit on their encoder's actual device, including CPU if configured there; they are not also charged to the canonical-host limit.

Media prefix identities also have an Engine-lifetime limit: at most 2147483646 image-feature rows can be cumulatively assigned private identities. Reusing an interned image does not allocate new identities, but evicting media does not recycle them because cached prefixes can still reference old identities. Failed admissions can also consume identities after preprocessing. Exhaustion rejects subsequent admissions needing new identities without reusing IDs or corrupting cached prefixes; recreate the Engine to reset this limit. The host/device byte limits bound retained memory, not this cumulative count.

The feature allowance is reserved before automatic KV sizing only when the encoder and KV cache use the same device, and loaded encoder weights participate in startup memory measurement. Explicit `num_blocks` pools are not reduced by this media allowance; existing auxiliary-cache deductions are unchanged. These are application tensor limits, **not an ORT allocator quota**: encoder workspace, provider-owned transfer scratch, and temporary session allocations require profiled device headroom. Caller-side image loading/encoded storage also precedes admission and is outside its host reservation. Canonical host inputs survive feature eviction for replay; close/rewind release discarded request ownership, while bounded optional interning can retain reusable items.

Shared image loading, including Generator callers, accepts at most 512 MiB of encoded bytes per image collection. File lengths and the combined buffer size are checked before payload allocation, reading or copying. This separate loading limit is not raised by `media_host_bytes`; the file-buffer path still temporarily holds both its snapshot and the Extensions-owned copy.

Known admission size/shape violations reject before mutation. Classified ORT BFC allocation pressure evicts features and permits one clean encoder retry; a second failure terminates the identified request through the existing failure event path. Unknown encoder errors remain shared-fatal. Preparation never enters or weakens the decoder's existing reservation/publication transaction.

### Formatting continuation and replay

`examples/python/engine/vision-qa.py` uses structured image/text messages and the package's chat template. An optional follow-up re-renders the complete conversation in a fresh Request, including the image inputs. This avoids assuming a universal incremental template suffix. It may replay work; applications can implement a verified incremental protocol for their chosen template.

Do not render a tool message in isolation or assume a full-history template is append-compatible: templates can regroup messages or alter earlier reasoning. For incremental turns, compare **tokenized** retained prefixes. If earlier tokens change, rewind to an available turn boundary and replay the retained prefix plus newly rendered suffix; when no such boundary represents that history, recreate the Request and replay the full rendering. Requests do not retain EOS; closing an assistant message after EOS or truncation is an application formatting policy. The Engine deliberately does not infer roles, tools, or replay edits.

See the [Model Builder guide](../src/python/py/models/README.md) for supported models, package construction, and deployment settings.

## The main idea

Continuous batching allows requests to enter and leave the active batch independently. The engine does not create one fixed batch and run it until every sequence is finished. Instead, every engine step builds a new batch from the requests that can make progress at that moment.

Each request keeps its own sequence, search options, random state, completion state, and sequence-length counters. The engine combines only the work needed for the current model invocation.

For rewind, the Request records one compact boundary for each successful `BeginTurn()`. Each
boundary stores the Turn ID and the token-prefix length that existed before that Turn. Rewind does
not record per-token random-stream checkpoints and does not restore sampling state. Stochastic
sampling continues from the Request's current CPU or device stream.

The paged KV cache makes this practical. A request does not need one large contiguous cache allocation sized for its maximum sequence length. It owns a block table that points to smaller physical KV-cache blocks. Blocks are added as the sequence grows and returned to the pool when the request leaves the engine.

CUDA VMM demand-paged pools fail closed after an incomplete trim, including when a later
request fits below the previously mapped block count. Target and DSpark pools both check health
before reusing that count. Failed mapping cleanup is fatal, not retryable capacity pressure:
the pool retains each allocation's handle and mapped/unmapped cleanup phase until release
succeeds. Teardown can retry a handle release without unmapping its address twice.
When cleanup fails, the Engine stops using that pool: later growth, tail pins, and resets
throw instead of mapping more pages, so the Engine must be closed. Closing the Engine retries
the release; any pages the driver still refuses to unmap keep the elastic reclaim target in
effect for the lifetime of the device's coordinator, because that VRAM is still in use.
A pool's pinned reclaim requirement and the floor retained for abandoned pages can cover
different allocations, so while both exist the coordinator keeps the current reclaim target
instead of lowering it to the larger of the two.

Elastic reclaim-floor reductions and pool removal take the same device-wide lease as mapping,
so expert memory cannot expand into memory another pool is still mapping. Target-empty
notifications identify the Engine's cache pool, not its shared Model. Drafter teardown detaches
its notification and waits for in-flight callbacks before destroying callback-accessible state.

At a high level, one dynamic engine step is:

```text
drain pending Engine events up to caller capacity, if any exist
    |
plan a runnable batch, possibly committing validated recompute suspensions
    |
reserve all paged and fixed decoder state needed by that plan
    |
preflight event publication bookkeeping
    |
checkpoint request and sampler state
    |
pack request tokens into one variable-length model input
    |
run the ONNX decoder once
    |
sample and stage one result per request
    |
commit search state, cache state, and request bookkeeping
    |
write committed events up to caller capacity and retain overflow
```

The model step is transactional after planning. Reservation, execution, and fixed-state
preparation do not change committed state; recoverable failure restores request/search state and
releases all reservations. Once publication begins, containment is **fail-stop**, not rollback:
request/search, paged, fixed, and request-bookkeeping publication is ordered and prevalidated, but
an unexpected internal failure may occur after an earlier component publishes. The Engine then
becomes permanently unhealthy rather than exposing the partially published state to further steps.

With optional recompute preemption, planning can first publish a separate, validated suspension
boundary. The model transaction starts after that boundary; rollback retains the suspension and
does not resurrect released KV. Preemption is off by default and supports only full-attention
paged KV without fixed, ring, model-managed, or speculative auxiliary state.

## How the dynamic path is selected

`Engine::CreateDependencies()` creates three collaborators from the model:

1. A `CacheManager`.
2. A `Scheduler` that uses that cache manager.
3. A `ModelExecutor` that also uses that cache manager.

When `model->config_->engine.dynamic_batching` is present:

- `CacheManager::Create()` returns `PagedCacheManager`.
- `PagedCacheManager::SupportsDynamicBatching()` returns `true`.
- `Scheduler::Create()` returns `DynamicBatchScheduler`.
- `SimpleDecoder` uses `VarlenDecoderIO`.
- `Engine::Run(output)` calls `RunDynamic()` when no retained events exist.

Dynamic batching limits scheduled rows with `max_batch_size` and limits the total
query tokens in one model run with `max_scheduled_tokens`. The token limit defaults
to 2048. Both limits are positive and independent.

For standalone MLX sessions, set `ORTGENAI_MLX_PAGED_HOST_VIEWS=1` before loading the model to opt in to
binding a smaller view of host KV storage. It does not resize the allocation
or change physical block IDs. The view covers the highest referenced block
and grows in power-of-two buckets by default, up to the full pool. To refine
the growth step when `ORTGENAI_MLX_PAGED_HOST_VIEWS=1` is active, set either
`ORTGENAI_MLX_PAGED_HOST_TIGHT_VIEWS=1` (32-block steps above 32 blocks) or
`ORTGENAI_MLX_PAGED_HOST_EXACT_VIEWS=1` (exact highest-referenced block count);
the two options are mutually exclusive. This is limited to
file-backed primary decoder ONNX graphs up to 16 MiB that consume each KV pair exclusively
through validated PagedAttention bindings with a dynamic block axis (including static
per-tensor INT8 KV scale initializers). External
weight files are not subject to the graph-size limit. Decoder `session_options`
must also disable CPU EP fallback by setting `"session.disable_cpu_ep_fallback": "1"`
(and `ORT_LOAD_CONFIG_FROM_MODEL` must not be `"1"`). Prefix
caching, windowed caches, symlinked graphs, and unsupported graphs retain full bindings. When
GenAI warnings are enabled, an unsupported opt-in is logged at engine creation along with
the specific fallback reason.
All three `ORTGENAI_MLX_PAGED_HOST_*` flags are validated eagerly at model load when dynamic batching is configured; invalid or mutually exclusive values throw `std::invalid_argument`.

### macOS direct-disk Engram fast path

On Apple platforms, dynamic-batching decoders with a file-backed CPU Engram
submodel (`NGramHashMapping` + `GatherBlockQuantized` + `Cast` on an external
2D `FLOAT8E4M3FN` table, producing `FLOAT16` embeddings) default to a direct
`F_NOCACHE` `pread` fast path instead of loading an ONNX Runtime Engram session:

- `ORTGENAI_FAST_ENGRAM`: Boolean environment variable (default `true`; accepts
  case-sensitive `"1"`, `"true"`, `"0"`, or `"false"`). Set to `0` or `false` to
  force the ONNX Runtime Engram session; any other non-empty value throws
  `std::invalid_argument`.
- `ORTGENAI_ENGRAM_CACHE_ROWS`: Optional non-negative integer overriding the
  2-way set-associative hot-row cache capacity in rows. When unset, the cache
  targets a 32 MiB byte budget (`32 MiB / row_width_bytes`), capped at the
  table's row count, 4,194,304 rows, and 512 MiB. Set to `0` to disable caching;
  malformed non-empty values throw `std::invalid_argument`.

Models that use in-memory assets, non-CPU providers, custom ops, explicit run
options, or unsupported graph wiring fall back to the ONNX Runtime Engram
session and log the fallback reason when GenAI warning logging is enabled.

### Device-memory budget and conservative headroom

Set `engine.dynamic_batching.device_memory_budget_bytes` before loading a model
to size its CUDA paged cache against a per-model allowance. The package also supplies
`device_memory_headroom_bytes`, a conservative allowance for additional GPU memory:

```json
{
  "engine": {
    "dynamic_batching": {
      "device_memory_budget_bytes": 25769803776,
      "device_memory_headroom_bytes": 3221225472
    }
  }
}
```

The example is a 24-GiB budget with 3 GiB of headroom, not 24 GB. The headroom
is illustrative, not a validated value for every model. Both values are integer
byte counts no greater than 9007199254740991, the existing JSON parser's exact
integer range. The budget must be positive; headroom must be non-negative.
Budgeted Engine construction requires explicit headroom; zero is accepted only
as an explicit choice, not substituted for missing profiling data.
Existing configuration overlays, including `OgaConfigOverlay`, can set the
budget before Model creation; there is no separate budget API.

The paged path supports one initial load of a CUDA paged decoder Model/Engine,
including an enabled windowed DFlash 2 drafter. CPU embedding is supported.
Other paged devices/backends and enabled MTP or DSpark auxiliary models are rejected
during Engine construction when this field is set.

Native Bolt and Qwen also support these controls, but cap snapshot VRAM after fixed-state
warmup instead of resizing exported graph caches. See [native memory-budget rules](#native-bolt-prefix-caching);
the remaining sizing rules and table in this section describe paged decoders.

An explicit budget overrides `num_blocks` and `gpu_utilization_factor`, including
block counts supplied by runtime profiles. Other profile and execution settings
remain unchanged. The user budget is not a runtime-profile overlay setting.
Packages may override headroom through a runtime profile's
`overlay.engine.dynamic_batching.device_memory_headroom_bytes`.
Omitting the user budget preserves existing sizing behavior, even when headroom
is configured.

Runtime profiles are applied first, using actual hardware facts. Cache sizing
then uses the effective configuration in this order:

| Settings | Cache sizing behavior |
|---|---|
| User budget and explicit headroom | Subtract observed startup usage, headroom, and pending reservations before choosing blocks. Ignore `num_blocks` and `gpu_utilization_factor`. |
| No user budget; `num_blocks` is set | Use the configured target-equivalent cache allowance. With auxiliary caches, the resolved target block count can be smaller. Ignore `gpu_utilization_factor`. |
| No user budget or `num_blocks`; `gpu_utilization_factor` is set | Use that fraction of currently free GPU memory, with the existing 10% reserve, then deduct pending reservations. |
| Runtime profile supplies `num_blocks` | Use that count unless a user budget is set. Other execution settings from the profile still apply. |
| Runtime profile supplies headroom | Use that headroom only when a user budget is set. |
| Headroom without a user budget | Ignore headroom and keep the existing sizing behavior. |

For example, `num_blocks: 407` does not necessarily mean 407 target blocks when
a drafter is enabled: the draft caches share the equivalent byte allowance.
Use Engine capabilities for the resolved request-length limit.

After device initialization and before loading model initializers/sessions,
the Model records free GPU memory. Cache sizing subtracts the observed startup
consumption, including draft-model weights, allocated draft caches, and already
allocated fixed state, from the allowance and clamps the remainder to current
free memory. Configured headroom is then subtracted, followed by pending window
storage, graph buffers, capture block tables, and sampler startup buffers,
before dividing by the graph-derived cache bytes per block. The explicit headroom
replaces the generic 10% reserve only in the user-budget path; the legacy path
retains that reserve. An insufficient budget after deducting configured headroom
and reservations, or a zero resulting block count, is an initialization error.
Successful initialization does not certify that the supplied headroom covers
every later allocation.
Budgeted key/value payloads use allocator `Reserve` storage, following the scale
cache ownership pattern, rather than growing the shared arena in larger chunks.
The default allocation path is unchanged when the budget is omitted.

Headroom covers additional peak usage not already counted in the startup delta
or pending reservations, including lazy inference workspace, allocator growth,
and any initialization overhead excluded by the baseline. Do not charge already
allocated Engine state or known reservations twice. Package authors should profile
cold initialization and representative mixed workloads at the supported context,
batch, prefill, speculative, and graph-capture limits, then add a conservative margin.
A shared value may cover supported GPU families; a run on one GPU alone does not
establish that it is sufficient elsewhere. Revalidate it when the shipped execution
configuration or runtime changes.

After successful initialization, use Engine capabilities to read the actual
maximum request length. This is a prompt/history-plus-generation structural
limit for exclusive cache use, not current free capacity or a concurrency
guarantee. Neither a pre-load estimate nor live resizing is provided.

This is an incremental device-wide startup measurement, not allocation
ownership accounting, an exclusive reservation, or a hard VRAM quota. Other
GPU activity and reuse of shared or retained allocator storage can affect the
measurement. Later logits, sampling workspace, and provider allocations are
covered only to the extent allowed for by the packaged headroom; it is not an
allocation-enforced peak limit. Reload-aware accounting and physical
reclamation are outside this initial scope.

The budget sizes the pool at initialization; it does not enable recompute
preemption. On a supported layout, preemption releases a suspended Request's
references to blocks in that same pool. Reclaimable blocks can then be reused
without resizing the pool, returning its backing allocation to CUDA, or changing
the configured budget or headroom.

### Prefix caching

Dynamic batching caches prefixes by default for supported non-sliding target layouts.
Target sliding-window models require explicit `prefix_caching: true`; a sliding-window
drafter alone does not change the target's default.
Set `engine.dynamic_batching.prefix_caching` to `false` to disable it. A lookup
compares both the token contents and the complete parent-block identity; hash
equality alone is never accepted as a match. The final prompt token always runs
through the model, and partial blocks are never shared.

The cache retains indexed blocks after their producing request releases them.
Every matching full block may be adopted. Retained blocks use the same paged KV
pool as active requests and are reclaimed in least-recently-used order under
admission pressure; prefix retention never reserves a separate share of the
pool. Blocks being adopted by an in-flight reservation are protected by
reservation-owned references.

Rewinding a completed request releases its reference to every paged block,
including blocks shared with other requests. Full indexed blocks keep the
prefix cache's reference and become reclaimable once no request holds them;
unindexed tail blocks return to the pool immediately. A later turn replaying
the retained prefix can adopt matching cached blocks on admission.

Prefix adoption participates in the normal Engine transaction. Planning stages
the request's processed-token cursor at the matched block boundary, reservation
takes references to the shared blocks, rollback restores the cursor and releases
those references, and commit transfers them to the request's block table. Newly
completed full blocks are indexed only after the cache and request transaction
commits.

For a hybrid target with `fixed_conv` or `fixed_recurrent` groups, a paged-block
match is usable only when the same prefix identity owns an immutable checkpoint
of every fixed-state tensor. The fixed-state pool preallocates
`max_batch_size` checkpoint rows before the paged cache is sized. A successful
prefill step whose committed boundary is block-aligned copies the request's
published fixed state into one of those rows. Checkpoint payloads have their own
bounded LRU lifetime: dropping one leaves the paged blocks indexed, but a hybrid
lookup skips paged-only descendants and adopts the deepest boundary where both
components remain available. Hybrid targets index only blocks completed during
prefill; decode and reasoning steps do not publish paged identities without matching
fixed-state checkpoints.

For text-only requests, hybrid prefix caching does not reduce the configured prefill chunk size.
Media-bearing requests additionally end chunks at cache-block boundaries so they can publish
matching fixed-state checkpoints; missing features also bound chunks at image boundaries.
A checkpoint is attached only when a successful step's committed endpoint is
block-aligned and a checkpoint row is available. Newly completed blocks remain
private until that checkpoint can be published with the entire new suffix;
partial chunks and exhausted checkpoint capacity do not index orphan blocks.
Failed suffix publication rolls back its new identities without changing the
request's committed state. When replacing a retained checkpoint, suffix metadata,
checkpoint ownership metadata, and tensor-copy views are allocated before
reclaiming its row, so a metadata allocation failure preserves the earlier hit.
When prompts branch between fixed-state checkpoints, an identical intermediate KV
block can belong to an older suffix that the new request cannot adopt. With
capacity for multiple checkpoints, the index may retain distinct physical
histories for the same logical tokens. Logical identity verifies token content;
physical ancestry identifies the exact KV chain that belongs with a checkpoint.
Physical variants share immutable logical token metadata rather than retaining
duplicate token arrays. Paged-only identities store their tokens directly and
do not allocate a separate logical-identity chain.
A hybrid match selects a complete checkpointed history, never a mixture of
blocks from different histories.

Checkpoint reclamation prefers intermediate checkpoints in the publishing
history before independent deep endpoints. This allows two warm branches to
remain reusable without increasing the configured block or checkpoint budgets.
A usable checkpoint at the same complete logical boundary still prevents
redundant publication. When only one checkpoint or insufficient block capacity
is available, publication stages its replacement before retiring an unleased
conflicting suffix. Active block owners, pending fixed-state matches, and leased
draft snapshots protect the old history. Metadata or capture-allocation failure
preserves earlier hits; a later publication may retry after capacity or leases
change. Recomputed private KV is never spliced into a different physical history.
After adoption, prefill resumes at that checkpoint and may
process the full configured chunk, so later checkpoint positions can shift
relative to the original request's chunk boundaries. A match pins both its
paged blocks and fixed checkpoint through reservation. The fixed reservation
gathers the checkpoint into the newly admitted row instead of gathering zero,
and its baseline committed-token count is the same as the paged match. Existing
prepare/publish ordering then advances both components atomically; rollback
discards the provisional fixed row, releases adopted paged references, and
restores the request cursor.

A windowed DFlash2 drafter without a matching optional draft checkpoint can ingest
the recomputed target suffix into a fresh ring. Drafting and draft-checkpoint
capture remain disabled until that ring holds a complete attention window.
Full-attention DFlash drafters can instead reuse their immutable context through
the target's physical block IDs. A hit requires a compatible paired checkpoint
whose lease protects the complete target/drafter ancestry. Query spills remain private,
and non-proposal turns still ingest context so later greedy turns can reuse it.

Admission charges an adopted retained block against reclaimable capacity only when
that block contributes to the prefix cache's reclaimable capacity. Ordinary admission
uses the current reclaimable set; preemption feasibility uses reference counts after
the proposed resident releases, without changing cache ownership. Fixed-state and draft
checkpoint leases protect their complete physical ancestry from reclamation. Such a
protected block already occupies committed pool capacity and is not charged again;
an exact-fit request may therefore adopt it and reserve the remaining free blocks.
Unleased retained blocks remain charged so selecting one request cannot let a later
request plan against capacity that the first request's adoption has protected.

The implementation applies only to newly admitted requests and does not splice
a prefix into resident continuation turns. For target sliding-window paged models,
explicit `prefix_caching: true` retains every layer in full-sequence paged storage
instead of a mutable ring. Both block-table inputs use the same physical block IDs;
the model's sliding attention mask is unchanged. This costs more KV memory per
retained token but allows reuse at every complete block, including prefixes older
than a ring could retain. Omitting the setting or setting it to `false` preserves
ring storage with prefix caching disabled. Builders emit an explicit `false`
opt-out for these models.

Full-attention DFlash prefix reuse defaults on for non-sliding targets; explicit
`false` disables it. Sliding-window targets still require explicit opt-in and a
nonzero `snapshot_cache` byte budget. Their KV rings and quantization scales are
snapshotted at paired boundaries and restored into private rings on adoption.
Zero snapshot counts or an explicit all-zero storage policy disable paired reuse.
DSpark and unsupported target-state combinations remain rejected when caching
is explicitly enabled, and default to caching disabled when the setting is omitted.
A fixed-size Engine-hosted auxiliary pool
can coexist with target prefix caching. For a windowed DFlash 2 drafter, an
optional ring checkpoint can be attached to the exact indexed target boundary
after its fixed-state checkpoint and the complete drafter proposal succeed.
The ring is restored into newly allocated drafter blocks before a cached request
joins at a nonzero position.

### Tiered snapshot cache

Snapshot storage uses one Engine-owned policy, not separate limits keyed by
`decoder`, `dflash2`, `mtp`, or other component names. Configure
`engine.dynamic_batching.snapshot_cache` with any combination of
`vram_bytes`, `ram_bytes`, and `disk_bytes`; within an explicit object, omitted
limits default to zero and disable that tier. Omitting the entire object preserves
legacy device-resident DFlash snapshots, count-limited and reserved from the
existing cache budget. An explicit empty object or all-zero budgets disable
snapshot storage on CPU/CUDA without disabling legacy target-only prefix caching.
Full-attention paired DFlash reuse requires enabled snapshot storage.
`max_snapshots`, when present, is the shared count cap, not a per-component
allowance. It is unbounded when omitted. Separate Engine instances have
independent policies; these are not process-wide limits.

**Current integration: drafter and target-window snapshots.** DFlash ring payloads
and paired target sliding-window KV/scale payloads share this policy.
These limits do not cover retained
target KV, hybrid fixed-state checkpoints, active drafter rings, or total process
memory. Target KV and fixed state remain device-resident under their existing
budgets. CPU execution supports explicit RAM and disk tiers; explicit VRAM
storage requires CUDA.

WebGPU keeps snapshots device-resident and ignores all three tier byte budgets.
When nonzero byte budgets are configured, each Engine logs one warning if warning
logging is enabled. The byte limits are not enforced on WebGPU; `prefix_caching`,
`dflash2_max_snapshots`, and `max_snapshots` still apply. Snapshot capacity remains
bounded by the existing device cache reservation, and unleased snapshots are
reclaimed at the count limit. Target KV and fixed-state reclamation are unchanged.

```json
{
  "engine": {
    "dynamic_batching": {
      "prefix_caching": true,
      "dflash2_max_snapshots": 8,
      "max_snapshots": 8,
      "snapshot_cache": {
        "vram_bytes": 104857600,
        "ram_bytes": 209715200,
        "disk_bytes": 419430400
      }
    }
  }
}
```

`dflash2_max_snapshots` defaults to one and adds a DFlash-only count ceiling
across all tiers. Zero disables DFlash snapshots and full-attention paired reuse,
but preserves legacy target-only prefix caching. The DFlash count is also capped by the
hybrid fixed-state checkpoint
capacity (`max_batch_size`). `max_snapshots` is an optional additional count cap
shared by every producer; zero disables all snapshot publication. Neither count
increases a tier budget or enables storage when an explicit policy sets all byte
budgets to zero on CPU or CUDA. Without an explicit policy, device-resident
snapshots retain the previous residency and count defaults, but not the previous
eviction order (see below). WebGPU does not require byte budgets.
Snapshot counts must be integers from zero through 2147483647; byte limits must
be non-negative exact integers no greater than 9007199254740991 and fit the
platform's `size_t`. Prefix caching may be enabled without enabling any draft
snapshot tier.

The Engine owns one `PrefixSnapshotCache` and supplies it to snapshot producers;
the drafter does not create a private policy. `PrefixCache` owns prefix identity.
New snapshots enter the fastest tier with available capacity. Under pressure,
unleased least-recently-used payloads are demoted from VRAM to RAM to disk;
when no lower tier can retain them they are evicted. Committed restoration
refreshes eviction recency; it does not promote a payload to a faster tier.
At the count cap, the oldest unleased snapshot is replaced, reusing compatible
storage in its current tier without reusing the old checkpoint identity. A leased snapshot cannot
move or be overwritten, and its bytes continue counting against its tier.
If all suitable capacity is leased, publication is refused and counted in the
existing prefix-publication refusal metric.

**Intentional behavior change:** LRU replacement also applies when `snapshot_cache`
is omitted. The previous descendant-before-ancestor preference is not retained:
an older, shorter checkpoint can be evicted before a newer descendant during
chunked prefill. A target-prefix hit at that shorter boundary can therefore lack
a draft snapshot and require draft-context rebuilding. This policy favors recent
capture/restore activity, not prefix breadth; it is not a claim that LRU wins for
every branching workload. Target-prefix identity and target KV eviction are unchanged.

VRAM snapshot capacity is rounded down to whole rings and reserved from the
shared target/drafter KV budget before target sizing. It is reduced when necessary
to preserve at least one target block, for both `num_blocks` and automatic sizing.
Construction-time reserves, including graph-capture buffers, are subtracted before
choosing device snapshot capacity and remain charged when sizing target blocks.
RAM and disk do not consume that GPU reserve. CUDA RAM payloads use pinned memory.
CPU/CUDA capture and restore transfer only selected ring blocks and synchronize before
publication. WebGPU stages each backing buffer once per layer, gathers/scatters
the selected blocks on the CPU, and uploads the destination once. Tier moves copy into separately budgeted destination storage before
releasing the source. A failed move leaves its source intact; completed independent
demotions remain valid even if a later operation fails. If a disk demotion fails
operationally, the policy then evicts that unleased source when no usable lower
tier remains, allowing admission to continue.

Pinned allocation and release (`cudaHostAlloc`/`cudaFreeHost`) can implicitly
synchronize and take milliseconds for large rings. They occur on the serving
path during cold capture, demotion, eviction and lazy transfer-scratch creation;
compatible count replacement reuses storage but does not eliminate these costs.
Allocations use `cudaHostAllocPortable` for CUDA-context portability. These
operations must run outside an active CUDA stream capture. This implementation
does not preallocate the RAM tier or provide a pinned-buffer pool, and byte
budgets are not allocation-latency guarantees.

Disk spill files are uniquely owned, Engine-local temporary payloads, never a persistent
cache. `directory` optionally names an existing parent directory; otherwise the
system temporary directory is used. With disk enabled, Engine construction
resolves this path to an absolute path, checks that it is an existing directory,
and creates, writes and removes a private probe payload to check usability.
Configuration errors name `engine.dynamic_batching.snapshot_cache.directory`;
later working-directory changes do not redirect spill. Only the manager's own generated files and
directories are removed after their final owners release them. A lease may outlive
the drafter, including its disk storage. A process crash can leave `oga-prefix-*`
directories behind. There is no startup sweep because another live Engine may own
them; operators may remove confirmed orphan directories only after ensuring that
no live process or outstanding owner is using them. Disk transfer scratch is bounded to
one reusable 1 MiB buffer per cache manager and is separate from retained payload budgets;
tensor/index metadata and filesystem allocation overhead are also excluded.
Adjacent disk ranges share transfer-buffer batches instead of synchronizing per
ring block, and capture flushes once before publishing the complete snapshot.
Disk I/O remains synchronous and can increase inference-loop latency; budgets
are capacity limits, not latency guarantees.
Explicit RAM/disk tiering is a **latency-tolerant opt-in**. Allocation, copies,
disk I/O, synchronization and source release run on the Engine loop and can
delay unrelated decoding requests. No bounded pinned-buffer pool is provided.
An operational disk allocation or demotion failure disables further disk writes
for that Engine and logs a warning when warning logging is enabled. Recreating the
Engine is required to re-enable disk writes. Existing disk snapshots remain readable,
but their storage is not reused for new captures. RAM/VRAM admission can reclaim
unleased victims rather than repeatedly retrying the failing disk path; leased
payloads remain protected. A disk-only policy refuses subsequent captures.
Other operational disk failures refuse capture or discard the failed restore snapshot,
without clearing healthy drafter context or spending its proposal-failure budget.
Contract violations and device failures still propagate.
Cleanup failures are logged as warnings.
Spill directories request owner-only filesystem permissions. Windows inherits
the parent directory's ACL, so a custom parent must restrict access appropriately.

Runtime-profile overlays accept `prefix_caching`, `dflash2_max_snapshots`,
`max_snapshots`, and `snapshot_cache`. A profile's snapshot-cache object replaces
the base object completely, so omitted tier limits disable those tiers in that
profile.

CUDA add-ons must be built for the same device-interface version as the core
library. Install matching core/add-on packages together; older add-on binaries
are rejected rather than loaded with an incompatible C++ layout.

#### Snapshot diagnostics

Enable the existing GenAI logger with `SetLogBool("enabled", true)` to receive
`engine_snapshot_cache` events. No separate logging option or public metrics
interface is required. Storage events report effective tier limits, current
retained payload bytes, the shared count ceiling, and whether legacy
device-resident storage is selected. Tier numbers are `0` for VRAM, `1` for RAM,
`2` for disk, and `3` when no entry is associated with an event.
For device-resident storage, count limits and the existing cache reservation
apply instead of the tier byte limits.

`allocated`, `reused`, `demoted`, `evicted`, and `discarded` describe storage
decisions. `refused` distinguishes disabled counts, payloads too large for any
tier, and capacity protected by component-count, shared-count, or tier leases.
`move_staged` reports occupancy while both source and destination are charged;
`demoted` reports occupancy after source release. These bytes exclude transfer
scratch, metadata, allocator overhead, and active inference memory.
Successful DFlash `capture` and `restore`, and storage `demoted` events, include
host elapsed microseconds through transfer synchronization. Capture timing also
includes admission and any required demotions; these are synchronous operation
times, not independent disk bandwidth or end-to-end request latency measures.

See [prefix-cache validation](prefix-cache-validation.md#snapshot-tier-validation) for snapshot-tier testing and benchmark instructions.

The generic configuration and shared Engine ownership establish the policy for
future snapshot-producing components without creating component-specific controls.
The storage manager is deliberately independent of token identity and tensor
semantics. Integrating retained target KV and fixed state requires shared
accounting and coordinated eviction even if those payloads remain in VRAM.
Offloading them additionally requires a coordinated
checkpoint bundle, physical-block reallocation on restore, per-component lease
protection, and transactional publication of the complete bundle. This PR does
not integrate or offload those components, and the configured budgets do not yet
bound the entire retained prefix.

If the matching draft checkpoint is absent, the request retains the full
target hit, but cannot immediately resume DFlash drafting at that boundary.
An eligible windowed drafter with a free ring can start ingesting auxiliary
hidden states from target tokens executed **after** the cached boundary. It
does not replay or reconstruct the skipped prefix. DFlash drafts remain disabled
until those newly executed tokens cover its required context window
(`model.dflash2.sliding_window + model.dflash2.block_size`). Only then can
drafting resume, subject to the normal turn eligibility and generation limits.
A short request may finish before reaching that threshold and use no DFlash
drafts at all. A matching snapshot avoids this warm-up.
Full-attention DSpark remains target-only
after a nonzero-position prefix hit.

The selected runtime profile overrides the base configuration (default `1`),
including an explicit `0` to disable drafter snapshots. The Engine allocates its
snapshot pool from the resolved GenAI configuration; there is no separate
Engine-construction API override. This is Engine-wide resource policy, not a
property of the ONNX graph or a per-session, per-Request, or per-Turn setting.
The pool is not resized during active request processing.

For example, retain up to four snapshots on a larger device while preserving
the one-snapshot base count ceiling. Both configurations explicitly enable
prefix caching and share a RAM byte budget, which can further limit the count:

```json
{
  "engine": {
    "dynamic_batching": {
      "num_blocks": 512,
      "max_batch_size": 8,
      "prefix_caching": true,
      "dflash2_max_snapshots": 1,
      "snapshot_cache": {"ram_bytes": 1073741824}
    }
  },
  "runtime_profiles": [{
    "id": "larger-snapshot-pool",
    "eligibility": {"minimum_total_device_memory_bytes": 34359738368},
    "overlay": {
      "engine": {"dynamic_batching": {"dflash2_max_snapshots": 4}}
    }
  }]
}
```

For operator-run boundary, request-order, branching, lease, cancellation, and
bounded-pool checks on the intended GPU stack, see
[Prefix-cache validation](prefix-cache-validation.md). The dedicated runner
compares exact greedy output against cache-disabled references and checks
post-release reuse progress independently of timing.

Without dynamic batching, the engine uses the older static batching path. Static batching allocates and advances a batch as a unit. It does not use the transaction flow described below.

## Decoder state manifest

`model.decoder.state_groups` can describe decoder-owned state without identifying a model family. The supported group kinds are `paged_kv`, `fixed_conv`, and `fixed_recurrent`. Each group contains logical layer IDs. Tensor name templates live in the decoder's existing `inputs` and `outputs` objects: paged KV uses the key/value templates, while the two fixed kinds use their corresponding convolution or recurrent templates. Every referenced template contains one `%d` placeholder for the logical layer ID. A layer may own more than one group, and layers omitted from a group do not own that kind of state.

The group kind defines the state transition:

- Paged KV grows by appending token slots and commits by advancing logical occupancy.
- Fixed convolution and recurrent state replace one request-indexed state value and require a staged output to be published at commit.

Configuration loading rejects unknown kinds, malformed decoder templates, duplicate IDs or logical layers, and conflicting resolved names. Overlay application validates a complete copy and publishes it only on success. When `state_groups` is absent, the typed configuration retains the legacy dense paged-KV behavior over `0..num_hidden_layers-1` using the existing decoder key/value templates; it does not insert a synthetic group into the parsed configuration.

When an explicit manifest is present, model loading resolves each group's decoder templates, expands every name, and verifies that its decoder input and output exist with compatible dtype and shape. Paged tensors must also have compatible rank-four geometry throughout their group.

The dynamic Engine requires exactly one `paged_kv` group. It allocates cache tensors only for that group's logical layer IDs, expands their exact binding names without renumbering, and sizes an automatic block pool using the number of participating full-attention layers after reserving storage for participating sliding-window layers. Key and value caches are sized and allocated independently per layer and side, so K and V (and layers with per-layer format overrides) may use different element types and physical head widths (for example, BF16 K / FP16 V or INT8 K / packed NVFP4 V). Within each layer and side, the past input and its corresponding present output must still report the same element type so in-place binding aliases them safely; a past/present disagreement on either side is rejected at construction, and side-plane or scale caches likewise require matching past/present pairs. Every configured sliding-window layer must belong to the paged group. Multiple paged groups are rejected because the Engine currently owns one shared paged pool. The synthesized legacy group preserves dense sequential behavior when no explicit manifest exists.

`fixed_conv` and `fixed_recurrent` groups may accompany the required `paged_kv` group. `ValidateDynamicEngineCompatibility` accepts them (it still rejects any configuration without exactly one `paged_kv` group), and `PagedCacheManager` constructs a `FixedStatePool` with `max_batch_size` slots when at least one fixed group is present. The composite manager reserves and commits fixed slots together with the paged blocks (see "Fixed request-state pools" below), while `HybridDecoderIO` binds either direct bank views or gathered/staged fallback tensors alongside the packed variable-length inputs. Expanded fixed bindings must resolve to real session inputs and outputs; the pool rejects absent or incompatible bindings.

Fixed state currently requires `engine.dynamic_batching`; static batching is rejected because
`StaticBatchDecoderIO` does not own request-indexed fixed-state bindings.

## Request lifecycle

A `Request` is one sequence. It derives its own private search parameters from the model, so the
single-sequence invariants are properties of the Engine rather than of a caller-supplied
configuration:

- `search.batch_size` is forced to 1, because the Engine batches Requests, not rows within one.
- `search.num_beams` is forced to 1, and a model that configures anything else is rejected at
  Request creation instead of silently decoding one beam (see "Model configuration the Engine
  rejects" below).
- Every `BeginTurn()` needs at least one input token.

The engine creates throughput by batching several independent requests, not by placing several sequence rows inside one request.

The important request states are:

```text
Unassigned (Created) -- BeginTurn(tokens, turn_options) --> Assigned (Queued) -- schedule --> Active
                              ^                                           |
                              |                                           | turn stops
                              +----- BeginTurn(tokens, turn_options) -- TurnComplete

Unassigned (Created) -+
Assigned (Queued) ----+
Active ---------------+-- Close() --> Closed
TurnComplete ---------+
```

`CancelTurn(turn_id)` moves the matching assigned or active Turn to `TurnComplete`, preserving
committed state and publishing one `TurnFinished/Cancelled` event. It is an owner-thread operation
between `Run()` calls, not a cross-thread interrupt. Stale, unknown, and completed IDs succeed with
`false`; cancellation before the first Turn or after `Close()` is an error.

### `Unassigned`

The request is already bound to its creating Engine but has no scheduler or cache membership.
`BeginTurn()` copies the initial input, snapshots the turn options, and establishes submission
order. Resident-session policy -- the session token limit -- is fixed at creation; generation policy
is not fixed at all, and is resolved anew for every turn from the model's search defaults plus that
turn's explicit overrides. The caller does not need to keep either the input or options storage
alive after the call.

First-turn admission is transactional. Device input allocation, Search append, scheduler storage,
and per-request sampler acquisition must all succeed before the new Turn is committed. The
scheduler reserves its request container before it creates sampler state, and its final insertion
and sampler-state install are nonthrowing. A failure restores the Search checkpoint, host token
mirror, counters, status, and turn metadata, leaving the Request `Unassigned` and retryable without
duplicating the prompt.

### `Assigned`

This is the queued state. A successful first or later `BeginTurn()` moves a Request here while its
copied input waits for execution. `BeginTurn()` is rejected while already queued or active. Input must leave room for at least one
generated token below the Request's `max_session_tokens`.

`max_session_tokens` is the cumulative total
sequence limit for the entire Request: the initial
prompt, generated output, and every continuation input all count against the same limit. It defaults
to the model-configured `search.max_length` capped by a nonzero Engine `max_request_length`. An
explicit value may exceed `search.max_length` but cannot exceed a nonzero `max_request_length`. When
the capability is zero, `search.max_length` remains the ceiling. The limit is not reset by `BeginTurn()`.
It is the Request's one session limit: Search completion, static cache sizing, speculative bounds,
and the `MaxSessionTokens` finish reason all read the same value.

Opaque nullable `TurnOptions` are separate. Null, or setting `max_generated_tokens` to zero, means
that no per-Turn limit applies beyond the cumulative Request limit. The current Turn counts only
generated tokens appended as output. Initial
input, continuation input, and the previously generated token replayed during continuation prefill
do not count. A later turn may begin whenever its input still leaves room for at least one generated
token under the cumulative limit, and it may choose a different per-Turn limit.

`OgaRequestOptions` is an opaque, reusable handle carrying resident-session policy only. Null
options and zero `max_session_tokens` use the model-configured `search.max_length` capped by the
Engine's `max_request_length` when that capability is nonzero. A zero capability preserves
`search.max_length` as both the default and ceiling. Request creation takes no generation parameters
at all: the Engine builds each Request's private, Model-derived search configuration itself, forcing
one sequence and one beam.

`OgaTurnOptions` is opaque and reusable and carries the whole generation policy of one turn;
`BeginTurn()` snapshots it. See "Per-turn generation policy" below.

#### Model configuration the Engine rejects

Request creation validates the model configuration it is about to derive from, and rejects what it
would otherwise have to reinterpret or silently override. Each rejection names a route the caller
can take without editing the model directory -- overlaying the value on the `Config` before creating
the Model:

- A nonzero `search.min_length`, because it is a session-absolute floor while the Engine's minimum
  is per turn: `OgaConfigOverlay(config, "{\"search\":{\"min_length\":0}}")`, or
  `config.overlay('{"search": {"min_length": 0}}')` in Python, and then `min_generated_tokens` per
  turn.
- A `search.num_beams` other than 1, because beam search never overrides the deferred-completion
  contract and its next tokens would never be copied back. Forcing it to one would decode something
  the caller never asked for, so it is rejected instead:
  `config.overlay('{"search": {"num_beams": 1}}')`, and batch across Requests.
- A `search.max_length` of zero or less, since it supplies the default Request length.
- A nonzero `search.chunk_size` when static batching is selected. Chunking is an Engine/model
  scheduler policy, so this is rejected at Engine creation; disable it with
  `config.overlay('{"search": {"chunk_size": 0}}')`.

`search.batch_size` is deliberately not rejected. The Engine batches Requests rather than rows, so a
wider configured batch simply means "configured for the classic Generator"; the Request derives its
own single-row search and decodes exactly one sequence either way.

`search.max_length` supplies the default Request length. A caller may set a larger
`max_session_tokens` explicitly when a nonzero `EngineCapabilities.max_request_length` permits it.
The capability is derived from the resolved target cache and model context after Engine
construction. Zero means that cache-backed ceiling is unavailable, so `search.max_length` remains
the ceiling.

### `Active`

The current turn is executable and owned by the Engine. It normally has one unprocessed token at
the beginning of a decode step: the token sampled by the previous step.

### `Suspended`

With recompute preemption enabled, an unfinished Turn can temporarily relinquish cache residency.
The Request keeps its complete logical token sequence, Search and RNG state, Turn ID, generation
policy, generated-token count, guidance and stop-string state. Its physical processed cursor returns
to zero. It remains executable and is admitted through bounded prefill, optionally adopting a
matching cached prefix, before decoding resumes.

`BeginTurn()` remains invalid while suspended. `CancelTurn()` and `Close()` remain valid. After
cancellation and terminal-event draining, continuation and rewind accept the nonresident Request's
explicit cache-replay marker even when it had processed real tokens before suspension.
Turn-complete residents can also relinquish KV, but keep `TurnComplete` and their terminal metadata;
they do not start replay until the caller begins another Turn.

### `TurnComplete`

The current Turn reached an end condition. A `TurnFinished` event reports `Eos`, `StopString`,
`MaxGeneratedTokens`, `MaxSessionTokens`, `Cancelled`, or `Failed`, plus per-Turn usage. For the
same generated token, precedence among the reasons Request-level classification can choose between
is `StopString`, then `MaxGeneratedTokens`, then `MaxSessionTokens`: a token that would otherwise
end the turn on the turn or context limit still reports `StopString` when it also completes a
match. `Eos` sits outside that ordering: Search decides whether a sampled token is EOS and never
appends it to a single-sequence Request's history before Request-level stop-string classification
ever runs, so an EOS token's bytes never reach the matcher. This is not a practical gap -- GenAI
tokenizers default to `skip_special_tokens=true` and register EOS as a special added token, so a
real EOS token always decodes to zero bytes and could never independently complete a stop match. A
generated EOS token is not appended to the logical sequence or emitted as a token event; a
stop-matching token is appended, emitted, and counted like any other generated token, even though
bytes after the match inside that token's decoded text are never trimmed from it.
The next continuation fragment is therefore responsible for any turn-boundary tokens required by
the model's chat template.

`BeginTurn(tokens, turn_options)` appends the next input fragment and moves a resident Request back
to `Assigned`. The completed Turn's terminal event must first be drained; calling `BeginTurn()`
while any event for the Request is pending fails without mutation. Turn-scoped
generated count and limit reset only after all validation, input allocation, Search append, and
scheduler preparation succeeds.

`RewindToStartOfTurn(turn_id)` is valid only in `TurnComplete`, after every event for that Request
has been drained. The current Turn must not have failed. The named Turn must have been successfully
begun and must remain in the active branch. The operation also rejects queued or active Turns,
closed Requests, and model state that is unexpectedly nonresident. A first Turn canceled before
admission is supported while it still has scheduler ownership and has processed no model tokens.
A Request already rewound but not yet restarted is also eligible for another rewind to an earlier
Turn remaining in its active branch, even though it is no longer resident. The discarded Turn ID
cannot be rewound again. Rewind does not cancel or replace an active Turn and emits no event.

The operation retains the token prefix that existed immediately before the named Turn's
`BeginTurn()`, then discards that Turn and all later Turn boundaries. It preserves Request identity
and leaves the current completed attempt's historical Turn ID and finish reason observable until
the next `BeginTurn()`. Turn IDs are never reused, so that call receives the monotonic next ID.
Rewind clears speculative drafts and resets the guidance cursor for the next Turn.

Unlike rollback of an in-flight Engine transaction, completed-turn rewind does not restore
sampling state. CPU and device stochastic sampling continue from their current random streams
rather than returning to the retained token boundary.

Rewind deliberately releases all resident physical model state instead of cropping it in place.
Dynamic Requests return their complete paged KV block table, paired fixed-state slot, and auxiliary
MTP or DFlash/DSpark state, if present. A later `BeginTurn()` re-admits the same Request and prefills the retained
prefix together with new input, rebuilding paged KV, sliding-window rings, fixed convolution state,
and fixed recurrent state from the token sequence. The MTP shadow state is recreated when drafting
resumes. The request's physical state is released without persistent rewind checkpoints; indexed
prefix blocks may stay cached until reused or reclaimed under pressure. Static
Requests use the same strategy only when they are the sole resident row; multi-row static rewind
fails before mutation because a row cannot be removed from the shared contiguous cache allocation.

Cancellation itself still does not rewind Search or cache state. A canceled Request can either
continue from retained state after draining its terminal event or explicitly rewind first.

Every completed Turn publishes exactly one terminal event. A final visible token and completion may
be combined in one event. An unserviceable Request receives `TurnFinished | Failed`; fatal Engine
failure emits `TurnFinished | Failed` for every affected Turn and makes later progress calls
rethrow the stored failure. A fatal failure with no affected Turn returns a request-null `Failed`
event.

A turn-complete request remains Engine-owned. Once admitted, it normally remains resident; a turn
canceled before initial admission has not allocated cache state. `Close()` ends logical ownership
immediately and releases dynamic cache resources; static batch storage may remain until batch
recycling. If every external handle is released instead, the request is marked abandoned and
reclaimed at the next serialized Engine boundary, including `HasPendingRequests()`. An atomic
Engine-level pending flag makes the common no-abandonment boundary allocation-free.

Planning skips turn-complete residents and does not release their cache. Retained requests still
consume paged-cache blocks and a batch slot, so applications must call `Close()` when they no
longer need continuation. Dynamic resources are reclaimed immediately; static resources remain
until the shared batch is recycled.
Call `RewindToStartOfTurn()` instead when retaining the prefix before an active-branch Turn while
releasing capacity for replay.

### `Close()`

`Close()` is legal from every state, is sequentially idempotent, and moves the request to terminal
`Closed`. The Engine immediately excludes it from scheduling and removes any undrained pending
events for that request. On the dynamic path, close also immediately releases committed paged-cache
ownership and, for a composite model, the request's committed fixed-state slot. Search, guidance,
sampler, parameter, and token-mirror state are then released before the Engine drops its strong
Request reference.

A resident static row cannot release all runtime objects independently because the static decoder
and shared cache allocation still read its Search sequence, parameters, host token mirror, and
length metadata while another row executes. Static close releases sampling-only state immediately
but retains that row-essential state, without logical execution or event delivery, until the
complete static batch is recycled on the Engine owner thread. The Engine then releases the retained
runtime state and drops its strong Request reference, leaving any surviving public handle as a
lightweight closed tombstone. A nonresident static Request completes physical close immediately.
Final-handle abandonment performs the same logical removal and event purge at the next owner-thread
boundary and follows the same dynamic-immediate or static-retained physical cleanup.

Events already copied by the host remain host-owned. Destroying the Engine terminalizes every bound
Request through a teardown-specific no-throw detach path that does not rely on the Request's expired
weak Engine reference. Scheduler/cache ownership and Request runtime state are released first;
surviving external handles are lightweight closed tombstones and still must be destroyed.

### `Closed`

`Closed` is distinct from `Unassigned` because close may already have destroyed residency and
scheduler ownership. Returning to `Unassigned` would imply that the same logical sequence could be
submitted as a new request. A closed static-batch row may remain physically allocated until the
shared batch is recycled, but it is no longer sampled or returned.

## The request length counters

Request progress uses these values:

| Value | Meaning |
| --- | --- |
| `CurrentSequenceLength()` | Number of tokens currently held by the request's search sequence |
| `processed_sequence_length_` | Number of sequence tokens already represented in the committed KV cache |
| `turn_prompt_tokens_` | Input tokens accepted by the current Turn |
| `turn_generated_tokens_` | Generated output tokens committed during the current turn; reset only by a successful `BeginTurn()` |
| `current_turn_id_` | Request-local `uint64_t` ID assigned after successful Turn admission; starts at 1 and increases monotonically; 0 means no Turn |
| `finish_reason_` | Strongly typed reason for current-turn completion; `None` while generation is in progress |

Turn IDs use the nonzero `uint64_t` range. Once `UINT64_MAX` has been assigned, a later
`BeginTurn()` fails before mutation rather than wrapping to zero.

The turn also snapshots an optional `max_generated_tokens`. This is Request bookkeeping, not
Search's cumulative sequence limit. Transaction staging computes whether the next generated count
completes the turn without changing committed Request state; `CommitStep()` publishes the count
together with the token, request status, and processed length.

`tokens_host_` mirrors the complete logical sequence, including prompt, generated output, and
continuation input. Public generated-token delivery is event-based; committed event records capture
the token, Request, and Turn ID together.

The unprocessed tokens are:

```text
[processed_sequence_length_, CurrentSequenceLength())
```

The dynamic plan sends a non-empty prefix of that interval. For a newly
assigned request, `processed_sequence_length_` is zero, so the whole prompt is
initially unprocessed and the first model run is prefill.

Partial prefill commits advance `processed_sequence_length_` by the planned
count without sampling. When the final prefill contribution commits, the prompt
is marked processed and the newly sampled token is appended to the search
sequence. That sampled token is not in the KV cache yet, so it becomes the one
unprocessed token for the next decode step.

The same pattern repeats during decoding:

```text
before the model run:
    cache contains tokens [0, N)
    search contains tokens [0, N + 1)
    token N is the current model input

after a successful commit:
    cache contains tokens [0, N + 1)
    search contains tokens [0, N + 2), unless generation completed without appending
    token N + 1 is the next model input
```

This separation between search length and processed length is what lets each model run consume the token produced by the previous run.

## `Engine::Run()` and event draining

The low-level engine API advances through repeated calls to synchronous bulk `Run()`. The canonical
C operation receives an Engine-bound `OgaEngineEventBuffer` whose capacity was allocated once.
After Run, count and indexed access expose borrowed opaque `OgaEngineEvent` views. The C++ wrapper
provides RAII Buffer ownership and borrowed event/usage getters. Python exposes
`Engine.create_event_buffer(capacity)` and a sequence-like `Engine.run(buffer)` result.

The Buffer is permanently bound to its creating Engine and stores only a weak Engine reference.
Run requires both handles to remain live and rejects a Buffer from another Engine. After handle,
binding, and owner-thread validation, Run invalidates every previously borrowed event and usage view
from that Buffer, resets its count, and reuses the preallocated internal event storage without
constructing a per-Run
vector.

Capacity zero is an owner-thread-validated no-op: count remains zero and no reclamation, draining,
scheduling, or model work occurs. A permanently unhealthy Engine still returns its stored fatal
error.

A positive-capacity call is strictly drain-or-execute:

1. Validate the owner thread and reclaim abandoned Requests.
2. If `pending_events_` contains retained output, drain up to capacity in FIFO order and return.
   Do not execute another model transaction even when the caller buffer has spare slots.
3. Otherwise execute at most one static step or one dynamic transaction.
4. Move up to capacity produced events into the Buffer and retain overflow in `pending_events_`.

A transient allocation failure while reclaiming abandoned Requests leaves completed cleanup intact,
re-arms reclamation, and retries the remaining work at the next owner-thread boundary. An ownership
invariant failure during reclamation is fatal: `Run()` drains the retained terminal failure events
through the supplied Buffer before later calls rethrow the stored Engine error.

When capacity covers the complete affected batch, one call returns all of that transaction's
events. Capacity one expresses one-event-at-a-time behavior through the same implementation: the
first call executes once and later calls drain retained overflow without more model execution.
Each retained event owns its Request internally until it is copied; the public pointer remains
borrowed. A Buffer event holds the Request internally for the lifetime of that view, but the
returned `const OgaRequest*` is never an independently owned handle and is invalidated with the
event.

A committed step emits zero or more ordered token events and may emit a terminal event or combine
`TurnFinished` with its final visible token event. EOS can emit terminal completion without a
visible token. Event delivery does not mutate the Request's retained logical sequence. A
speculative step emits each accepted draft and its correction or bonus as a separate token event,
up to `kMaxGeneratedTokensPerStep` events per affected Request. If speculative verification accepts
a visible draft immediately before an accepted EOS ends the Turn, the accepted visible token and
terminal completion share that combined event; the EOS itself is never emitted as a token.

A chunked partial-prefill transaction can commit cache and Request progress without producing an
event. `Run()` then returns count zero while `HasPendingRequests()` remains true. It does not loop
internally to force a token event.

This distinction is important:

- One positive-capacity call either drains retained events or attempts at most one model
  transaction.
- Draining a previously committed batch does not change model or cache state.
- `Request::Close()` purges undrained events for that Request.
- `HasPendingRequests()` first reclaims abandoned Requests, then is true while either the pending
  event queue or scheduler contains work.

If the engine has previously encountered a fatal transaction or execution failure, `Run()` rethrows
the stored error instead of attempting more work.

## Speculative drafts

The dynamic Engine can verify a continuation together with a request's next decode token. A caller
can propose tokens before the next step with `Request::SetDraftTokens` (`OgaRequestSetDraftTokens`
in C or `Request.set_draft_tokens` in Python). When `model.mtp` names an auxiliary draft head, the
Engine also maintains an internal shadow Request and automatically proposes a chained greedy
continuation after each committed target step. Alternatively, `model.dflash2` (or its `model.dspark`
alias) runs a block drafter over the target's packed auxiliary hidden states. A model cannot
configure more than one automatic drafter.

Query the internal `Engine::MaxDraftTokensPerStep` capability through
`OgaEngineMaxDraftTokensPerProposal`, `OgaEngine::MaxDraftTokensPerProposal`, or
`Engine.max_draft_tokens_per_proposal` before proposing work. Zero means that the decoder does not
return one logits row per packed token or that its cache/state cannot commit an accepted prefix.
The reported value is a capability limit, not a guarantee that every proposed token fits the next
step's global token budget or current cache capacity. Automatic drafters also leave room for the
target's correction token and cap each proposal by the Request's session limit and remaining Turn
token budget. The proposal width an automatic drafter aims for is model/Engine configuration
(`model.speculative.max_draft_tokens`); it is not a public Request or Turn option.

The request must already belong to the Engine, have completed prefill, and be ready to decode.
Verification supports greedy target selection and random target sampling with a positive `top_k`;
proposals remain deterministic. Whole-turn guidance, a `repetition_penalty` other than 1,
or no-repeat-ngram processing makes a turn
ineligible for drafts, because the verification rows do not reproduce those logits processors.
Minimum generated-token counts are supported: each target verification row, including the
correction/bonus row, masks EOS using its own logical sequence position before argmax or sampling.
Delimited guidance permits drafts outside its constrained regions: proposals stop before the
opening marker, drafts pause inside the region, and resume after the closing marker. Automatic
MTP drafting remains disabled throughout a delimited turn. Eligibility is per turn: the next turn
that drops an ineligible option can draft again. Passing an empty sequence clears a pending
proposal.

For a decode with K scheduled drafts, the packed input is the request's one unprocessed token
followed by the K drafts. The decoder must return K+1 logits rows for that request. Row `i` predicts
draft `i`; verification accepts the longest prefix whose tokens equal the target argmax. The first
nonmatching row supplies the replacement token, or row K supplies a bonus token when every draft is
accepted. Under random target sampling, each target row is sampled and the deterministic draft is
accepted when it matches that sample; the first mismatch is the correction token. Accepted drafts
and the correction or bonus are published together, so one model run can
publish several ordered token events. If the caller's event buffer cannot hold all of them, `Run()`
retains the overflow and drains it on subsequent calls before executing the model again. Callers
must process all returned events before reusing the buffer.

Draft rows are optional scheduler work. Admission first reserves one mandatory token for every
selected request, then distributes remaining `max_scheduled_tokens` and cache capacity to drafts.
If the optimistic draft width does not fit, the scheduler shortens or removes draft work without
dropping another selected request's mandatory decode, and gives the tokens it releases to chunk
work. Prefill never verifies drafts. On a model with fixed recurrent state, a step with a selected
prefill plans no drafts at all, and the tokens they would have used go to chunk work instead.

A committed decode consumes the complete proposal, including drafts omitted by budgeting. A
retryable rollback restores the request and leaves the proposal pending for retry. During commit,
the cache reservation is narrowed from the scheduled K+1 slots to the accepted prefix plus the
request's mandatory token; paged KV and fixed recurrent state publish at that same boundary.

A proposal never outlives the turn it was made under. `Request::ReleaseTurnResources()` discards it
at every terminal boundary -- normal completion, stop match, cancellation, and a failed turn --
alongside that turn's stop controller, guidance cursor, and pending reseed. Eligibility is per turn,
so a proposal produced under one turn's guidance, minimum, repetition penalty, and n-gram blocking
can never be verified under a later turn that resolved a different policy.

### Irregular draft trees (UBTree)

In addition to linear draft chains, a decode-ready request can verify an irregular rooted draft
tree in a single target pass. UBTree verification is enabled either when `Request::SetDraftTree`
stages an explicit tree (`tokens`, topological `parent_ids` with root `-1` at node `0`, positive
child `depths`, and optional per-node `TargetTokenSelection` distributions for sampled ratio
verification) or automatically when `model.dflash2.tree_budget > 0` builds a top-scoring supertree
from the DFlash 2 candidate lattice. The tree ranks paths by accumulating conditional log
probabilities, normalizing each predecessor's selector row before scoring. Greedy turns and sampled
turns in `greedy_path` mode use a deterministic tree from `BuildUbTreeProposal`. Sampled turns in `lattice` mode use
`SampleUbTreeProposal` for a stochastic tree when sampled UBTree proposals are enabled.
These are tree proposal modes, distinct from the linear DFlash 2 paths below.
Intermediate prefill can use the CUDA append-only drafter attention path only in eager runs,
not in runs that capture or replay a CUDA graph.

Tree settings in `model.dflash2` (or `model.ubtree`) besides `tree_budget`:
- `tree_temperature` (default 1) divides the selector scores before each predecessor's
  log-softmax ranks the paths. Above 1 it spends more of the budget on siblings near the root;
  Muse Glimmer's DFlash 2 chain selector verifies its best trees at 1.5.
- `tree_tail_temperature` (default 1): in a sampled tree, a node's last child is drawn from the
  rest of the node's row at the turn's temperature times this factor, and verification tests it
  against that distribution, so the output keeps the target's sampling distribution.
- The beam search keeps `supertree_width` paths per depth but drops a path once `tree_budget`
  nodes outscore it, since none of its descendants can then be selected. This changes only the
  work (about 7 us instead of 80 us for 15 nodes from a 16-candidate, 15-step lattice), not the
  tree.
- `adaptive_tree_budget` (default 0, off) with `adaptive_tree_cost_ratio`: a single request
  verifies its `tree_budget`-node tree only when the drafter expects it to yield more tokens per
  round than the tree's best `adaptive_tree_budget` nodes by more than `adaptive_tree_cost_ratio`
  (the round cost of the full tree relative to the smaller one) times a margin of 1.25
  (`ORTGENAI_UBTREE_ADAPTIVE_MARGIN`) for the drafter's overconfidence; otherwise it verifies the
  smaller tree. The expected tokens are one plus the drafts' path probabilities at temperature 1.
  The deterministic tree decides, so a sampled tree is drawn only after its size is fixed, and the
  smaller tree's steps replay a captured graph like the full ones. `ORTGENAI_UBTREE_ADAPTIVE=0`
  disables the choice.

On H200, Muse Glimmer 1.5 30B with `tree_budget` 15 verifies 16 rows per round. Its DFlash 2
drafter with `tree_temperature` 1.5, `adaptive_tree_budget` 7 and `adaptive_tree_cost_ratio` 1.22
raises the SPEED-Bench c1 (greedy) output throughput to 314.1 tok/s from 297.4 for adaptive-width
linear drafting (geometric mean over the eight cells). The UBTree drafter accepts 20-27% more
tokens per round with the full tree, but 16-row rounds cost as much more than the mostly 8-row
rounds of the adaptive drafters (299.5 tok/s); with the adaptive size it reaches 313.4 tok/s.

Any prefill in a batch reduces tree verification in that batch to the mandatory token only.
Commit consumes the pending tree even when no draft nodes were scheduled; a retryable
rollback still preserves it. Engine-hosted UBTree does not support prefix caching:
it defaults to disabled and explicitly enabling it is rejected.
Tree verification is also disabled for engines with an MTP head: MTP requires contiguous target
hidden states and cannot consume an accepted path containing noncontiguous tree nodes.

Target verification requires transactional Engine execution and a decoder that provides
per-token logits. The decoder graph must also expose the `int32[total_tokens]`
`model.decoder.inputs.tree_parent_ids` tensor (`-1` at a tree root, `0..W-2` for intra-request
parent offsets, and `-2` for non-tree requests in the same packed batch). Scheduling a draft tree
against a target model that omits `tree_parent_ids` is rejected before execution rather than
falling back to linear prefix semantics. Each request's verification tree is bounded to at most
**32 packed nodes** (`kMaxDraftTokensPerStep + 1`: the request's mandatory anchor token at node `0`
plus up to 31 draft nodes), matching the 32-bit ancestor-mask capacity of the CUDA tree attention,
causal-conv, and GatedDeltaNet kernels.
The effective draft limit is also at most `state_update_capacity - 1` for fixed-state targets
and at most the paged KV per-request query limit minus one when that limit is nonzero. Both
limits count the mandatory anchor in the target query.

Greedy tree verification is lossless except at near-ties. A verification row runs through wider
kernels than a one-token decode (matrix products over all packed rows, tree attention), so its logits
can differ from the linear ones by a few steps of the logits data type even though the committed KV and
recurrent state are correct. When the top two tokens are that close, either can win, as they can when a
target-only request runs at another batch size or with CUDA graph capture turned on. On H200, the
top-two margin of a Qwen3.8-27B INT4 target differs between linear and tree verification by about one
FP16 step (0.016) on average over 1,024 generated tokens. Without drafts, it differs as much between
batch sizes 1 and 4.

To qualify a Qwen3.8-27B INT4 UBTree export, set
`ORTGENAI_UBTREE_CUDA_MODEL` to the package directory and run
`python -m pytest test/python/test_onnxruntime_genai_hybrid_engine.py -k ubtree_cuda`.
The test runs the same decoder with and without the drafter, for one and four
requests and with CUDA graph capture off and on, and compares the target row
behind every generated token. Different tokens pass only as a rounding-level tie
in both runs, and the average difference of the winner's lead on the other rows is
bounded as well, so corrupted state fails even while the tokens still agree. Each
case has to compare the row of an accepted draft and a row of a later step, which
reads the state that the tree committed. The rows come from the
`ubtree_target_row` records of `ORT_GENAI_TRACE_SPECULATIVE=1`: `position` is
absolute, `node=-1` denotes a linear row and `node>=0` the packed verifier node,
and `past` shows whether a difference appears within a verification step or on the
next step after committing the accepted path.

Report same-weight prefill separately from decode throughput. Run the Engine
benchmark's `long_prefill` scenario at `prompt_length_k=32`, `concurrency=1`
and `generation_tokens=1` for exports from the same target checkpoint, with
identical quantization and session settings, differing only in the tree
input. Disable the drafter and `engine.dynamic_batching.prefix_caching` in
both benchmark configurations. Compare the actual prompt lengths, generated
token IDs, and median TTFT rather than comparing full request times.

The tree-enabled graph feeds `tree_parent_ids` on linear steps too, with every row `-2`. Whether prefill
then keeps the linear kernels depends on the ONNX Runtime build. In eager steps, which include prefill,
the CUDA operators can treat such an input as absent: PagedAttention does, and GatedDeltaNet does in
builds with microsoft/onnxruntime#34735. VarlenCausalConvWithState needs microsoft/onnxruntime#34822,
which is not part of ONNX Runtime yet; without it, the convolution runs its slower tree kernel on every
prefill chunk. Median TTFT on H200 for Qwen3.8-27B INT4 with 1,024-token chunks, where the last column
was measured with both patches applied:

| Prompt | No tree input | Tree input, before #34735 | Tree input, with #34735 | Tree input, #34735 and #34822 patches |
|---|---|---|---|---|
| 2K | 247 ms | 787 ms | 298 ms | 250 ms |
| 8K | 1,036 ms | 3,181 ms | 1,231 ms | 1,044 ms |
| 32K | 4,794 ms | 13,382 ms | 5,573 ms | 4,842 ms |

Verification walks from root node `0` down child edges (`parent_ids[child] == cur`), accepting
matching greedy children or performing multi-draft residual rejection sampling across sibling
proposals until a mismatch, stop token, or turn token budget is reached. For full-vocabulary
target distributions, verification indexes the target row once so each rejection subtracts only
the proposal's support before renormalizing. It emits the accepted
tokens and, on a mismatch or leaf with no stop condition and budget remaining, a target
correction or bonus token. Acceptance statistics count the siblings examined for each retained
output token; a leaf bonus evaluates no proposal. Because the accepted root-to-node path
`accepted_nodes = [0, n_1, n_2, ...]` need not occupy contiguous packed indices `0, 1, 2, ...`,
`CacheStepReservation::CommitTreePath` compacts state in place before narrowing the reservation to
`accepted_nodes.size()` slots:

- **Fixed state (`FixedStatePool`)**: replays only the compact convolution and recurrent state
  transitions at `accepted_nodes` in root-to-leaf order into the request's committed slot.
  Tree verification requires nonzero state-update capacity and causal-convolution or GatedDeltaNet
  replay support for every fixed-state tensor. Targets with fixed PLE or indexer state are unsupported.
- **Paged KV and scale caches (`PagedKeyValueCache`)**: `DeviceInterface::CompactTableRows` copies
  each non-identity accepted node `accepted_nodes[j]` (`j >= 1`) from `past_slots + accepted_nodes[j]`
  into `past_slots + j`, resolving full-attention layers through the primary block table and
  sliding-window KV/scale layers through `FillWindowBlockTable` ring addressing, and similarly
  compacts `aux_hidden_states` rows for subsequent block-drafter conditioning, followed by
  `CommitPrefix(request_id, step_tokens, accepted_nodes.size())`.

On CUDA, the compaction and fixed-state replay descriptor arrays are allocated after the KV pool
has been sized. Automatic sizing reserves both arrays before choosing the block count: up to four
compaction descriptors per decoder layer plus one for `aux_hidden_states`, and one replay descriptor
per fixed-state tensor per active request. Each allocation is rounded up separately to 2 MiB.
An explicit `num_blocks` pins the pool and must leave that headroom itself.

### Engine-hosted MTP head: operational contract

`model.mtp` turns the head on automatically for every request the dynamic Engine decodes when
`enabled` is `true` or omitted. Setting `model.mtp.enabled` to `false` prevents the Engine from
loading or running that head. The flag does not affect an `MtpGenerator` constructed explicitly by
the application. Server authors should size capacity and handle failures against the following
behaviors.

**Selected logits.** An MTP graph can expose an optional
`model.mtp.inputs.logits_indices` input containing int32 packed-row indices.
Gathering those hidden-state rows before the vocabulary projection avoids
computing logits for auxiliary cache-update rows that drafting does not sample.
This binding belongs to the head and is not inherited from
`model.decoder.inputs.logits_indices`; target and head graphs may select logits
independently. Target verification must still project every required draft and
correction/bonus row.

**Auxiliary memory accounting.** The head is a second paged pool that always holds the same block
count as the target pool, so both are sized from one budget. With
`engine.dynamic_batching.gpu_utilization_factor`, the auxiliary bytes per block are folded into the
capacity computation. With an explicit `engine.dynamic_batching.num_blocks`, that value is the
combined budget: the target pool is scaled down so target plus head together cost what the
configured block count would have cost without a head. A `num_blocks` too small to leave at least
one block for each pool is rejected at Engine construction.

**Head-local contracts.** The projected head clears target-only selected-logits inputs
and compact replay capacity. Its disabled fixed-indexer payload capacity is resolved from
the head's actual session outputs, not the target manifest. Resolution still validates
the full state, dtype, buffer, and capture-control bindings, and malformed metadata does
not publish a partial configuration. Enabled target replay contracts remain unchanged.

**Failure isolation.** The target decode is mandatory; MTP drafting is optional acceleration. A
recoverable head failure (cache pressure, shape mismatch, binding or session error) releases only
MTP state, and the target step still commits — without drafts for that step — and increments
`standard_fallback_steps` and `mtp_failures` in the speculative statistics. The first failure is
logged, and three consecutive failures disable automatic MTP drafting for that Engine. Only a
contract violation, or a failure to roll MTP state back, marks the Engine unhealthy. A persistent
head failure therefore degrades to ordinary decoding without repeatedly running a broken head.

**Shadow lifecycle.** The head's shadow Request mirrors only the suffix the target committed during
the current turn. Beginning a continuation and canceling a turn both drop the shadow and release its
auxiliary blocks, so the next drafted step rebuilds it from the new turn's suffix. Rewinding also
drops the shadow before releasing the target's model state because neither the shadow sequence nor
its auxiliary cache remains authoritative for the retained prefix. Closing the request releases it
as well.

**Mixed prefill batches.** Drafts are proposed only for requests that committed a decode token in
the step. A request that was prefilling, finished its turn, or has a proposal the Engine cannot
verify is skipped for that step and picks drafting back up on its next decode step.

**Seeded sampling.** A turn seed reproduces output for a given decode path, not across
decode paths. A verified drafted step draws its target tokens from the Request's own host random
stream because acceptance is sequential, while an ordinary batched step draws from the device
sampler state. Whether drafts are admitted depends on batch composition and cache pressure, so a
seeded run is only bit-reproducible against another run with the same supplied drafts and scheduling
path. Disabling `model.mtp` does not make caller-provided drafts scheduling-independent; exact
repeatability requires replaying the same proposals and schedule.

**Telemetry thread ownership.** `Engine::GetSpeculativeStats` (`OgaEngineGetSpeculativeStats`,
`Engine.get_speculative_stats`) reads counters that `Run()` mutates without synchronization. Like
every other Engine query, it must be called from the Engine's owner thread and throws otherwise.

## One dynamic step in detail

`Engine::RunDynamic()` coordinates the complete transaction.

### 1. Identify active and waiting requests

`DynamicBatchScheduler::PlanStep()` skips `TurnComplete` residents and builds candidates from
executable residents plus waiting requests.

The cache manager checks whether those candidates fit alongside dormant turn-complete requests.
Without recompute preemption, retained residency that prevents admission or cache growth reports
capacity backpressure; the application decides which conversation to release with `Close()`.
Enabled preemption may instead commit validated suspensions during planning as described below.

### 2. Build the initial step plan

The scheduler snapshots requests that already belong to the paged cache. Executable residents may
be `Active` or `Assigned`; an `Assigned` resident is a queued continuation.

It then snapshots nonresident waiting requests from the scheduler pool. These are `Assigned` or
`Suspended` and are marked as newly admitted candidates.

The scheduler orders candidates with decodes first. Order remains stable among
decodes and among prefills. Each candidate initially contributes one provisional
token so cache feasibility can be decided before a large prefill consumes the
global token budget.

When recompute preemption is enabled, committed-step aging precedes this ordering; decode-first
ordering still breaks ties. Newly submitted Requests start at the current committed epoch, while
suspended Requests retain their earlier service epoch. An aborted transaction does not advance
service age or decode credit.

For each candidate, the scheduler records a `RequestStepPlan` containing:

- The request identity.
- The sequence length before the transaction.
- The provisional number of unprocessed tokens.
- The number of cache slots required after the model run.
- Whether the work is prefill.
- Whether the request is newly admitted.

At this point, the plan contains candidates. It has not yet been reduced to the requests that fit or expanded to the final token counts.

### 3. Plan paged-cache resources and admission

`PagedKeyValueCache::PlanStepResources()` evaluates the candidate plan against:

- The configured maximum batch size.
- The provisional scheduled-row limit.
- The number of free physical blocks.
- Blocks already committed to active requests.
- Additional blocks each request needs for this step.
- The maximum block-table width supported by graph-capture buffers, when graph capture is enabled.

The planner considers candidates in the scheduler's decode-first order. It may
skip an infeasible candidate and continue to later candidates, so a blocked
prefill does not hide smaller work that can run. It matches residents by request
identity rather than block-table position, and the plan may contain an ordered
subset of residents.

Scheduled rows cannot exceed `max_batch_size`. Separately, all committed
residents, including omitted ones, count toward residency capacity. A new
admission is allowed only when the committed resident count plus selected new
admissions remains within `max_batch_size`.

Selected entries are compacted to the beginning of the plan. Apart from explicitly selected
preemption victims, deferred entries remain unchanged in committed state:

- An existing request keeps its current block table and stays `Active`.
- A new request stays `Assigned` and owns no cache blocks.
- Both can be considered again by the next engine step.

The planner distinguishes temporary capacity pressure from a request that can never fit:

- `CapacityDeferred` means the request could run later if capacity becomes available.
- `UnserviceableRequest` means the request would exceed the total cache or supported block-table width even if the cache were otherwise empty.

If at least one request fits, the step is executable even when other requests were deferred or found unserviceable. This allows useful work to continue instead of letting one request block the whole engine.

### 4. Finalize the packed token layout

After cache planning selects the batch, every selected request keeps its one-token contribution and
decode rows add their drafts. The remaining tokens go to chunk work (prefill chunks and decode rows
with unread guidance fast-forward tokens) in plan order, so earlier prompts finish prefill first.
In a step with a fast-forward catch-up row, the row that has waited longest for spare tokens goes
first instead: starting a turn counts as service, so new prompts queue behind waiting ones, and only
the first row served and rows that read their whole chunk count as served; a row cut short keeps
its place. A prefill chunk is bounded by its remaining prompt, the model-configured
`search.chunk_size` when present, the cache's per-request query cap, and `max_scheduled_tokens`; a
fast-forward row by its unread tokens and the same query cap and budget. In a step that verifies
drafts, a fast-forward row reads one unread token.

The scheduler recomputes cache targets and assigns each request:

- `packed_token_offset`: the first row occupied by the request in the flattened token input.
- `logits_row_index`: the row containing logits for the request's final input token.

For example, if the selected requests contribute 3, 1, and 2 tokens:

```text
flat input rows:       [A0 A1 A2 B0 C0 C1]
packed offsets:         0        3  4
selected logits rows:   2        3     5
```

Only the logits for the last input token of each request are used to sample its next token.

`RequestStepPlan::unprocessed_token_count` is authoritative on the dynamic path.
`ScheduledRequests` validates that every count is positive and no larger than
the request's remaining tokens, then binds those counts before decoder input or
chunk-completion logic reads the request.

The scheduler also marks whether the step is eligible for CUDA graph capture. A capturable step must be past prefill and give every request the same number of tokens: one, or one plus its drafts. Prefill, chunked prefill, mixed prefill/decode, rows reading several guidance fast-forward tokens, and steps whose requests carry different draft widths all run eagerly.

Before `PlanStep()` returns, enabled recompute preemption validates every selected victim and
stages prefix adoption before publishing the no-throw cache releases and replay markers. This is
a separate committed suspension boundary, not part of the model transaction that follows.
Reservation, checkpointing, and execution start from that post-planning state. A subsequent
recoverable execution failure leaves victims valid, cold, and marked for replay; rollback neither
restores their discarded KV nor reverses their suspension counters.

### 5. Reserve the complete cache transaction

`PagedCacheManager::ReserveStep()` creates a composite reservation: a `PagedCacheReservation` and, when the model has `fixed_conv` or `fixed_recurrent` groups, a `FixedStateReservation`. Both use the same scheduled row order.

The paged sub-reservation:

- Reserves every new physical block required by the selected plan.
- Records how far each request's committed slot count would advance.
- Creates provisional block tables for newly admitted requests.
- Leaves the committed block tables and allocated-request list unchanged.

Reservation is all-or-nothing. If all planned blocks cannot be reserved, the engine treats that as an execution contract failure because planning had already declared the step executable.

The fixed sub-reservation, when present, admits the same rows in the same order. A request that already owns a committed fixed slot keeps it; every other request is admitted provisionally into a free slot. After resource selection and token-budget assignment, an all-resident batch is ordered by fixed slot before packed offsets are calculated. When those slots form a contiguous interval, the pool normalizes any minority bank rows to a canonical active bank, then binds that bank interval directly as model input and the corresponding inactive-bank interval as model output. New admissions and fragmented intervals retain the gather/output staging fallback. Free slots have no visible bank, so admission aligns their bank selector with a coherent resident cohort; this prevents stale parity from a previous owner from unnecessarily disabling the next direct reservation.

AMDGPU uses the staged fixed-state path with synchronous ORT tensor copies and
synchronous Engine runs. It does not enable offset tensor views or compact
state-update replay. AMDGPU logits are bound to CPU memory for conversion and
sampling, rather than to the host-accessible input allocator.

Physical execution ordering does not change event ordering. Each row retains its logical scheduler
rank, and the Engine restores that order when it publishes the transaction's events after commit.

The fixed `target_tokens` mirror the paged `target_cache_slots`, so both states commit at one token boundary. `StepPlan::fixed_state` records the fixed row count, new-slot count, and binding footprint; `Engine::RunDynamic()` then proves the reservation matches that plan exactly -- required flag, row count, new-slot count, bytes, and per-row request identity -- and fails fatally on any mismatch. A composite reservation wraps exactly one paged reservation and the Engine holds at most one at a time, so the paged split-commit contract (its constructor reserves its own `committed_tables_` headroom, and the pool permits a single live reservation) holds without any cross-reservation aggregate check.

While the reservation is active, decoder input preparation can view a combined block table containing:

- Blocks already committed to each active request.
- Blocks held by this transaction's reservation.

This allows the model to write into the future cache layout without publishing that layout as committed state.

After reservation, `ScheduledRequests` validates the selected requests and preflights their
generated-output index capacity. If that allocation fails, the reservation is released before
request checkpointing, model execution, or cache commit.

### 6. Checkpoint request and sampler state

Before model execution, `ScheduledRequests::BeginTransaction()` checkpoints every selected
request's Search state, processed cursor, host-token length, guidance state, and host RNG.

If the device supports transactional batched sampling, the scheduler-owned sampler state is checkpointed as well. Each request keeps its own persistent sampler state, including its random stream, even though sampling work can be batched.

These checkpoints allow the engine to undo mutations caused by logits processing and sampling if a later part of the step fails.

### 7. Prepare paged cache state for the model

`DecoderModelExecutor::Decode()` first asks the cache manager to prepare the step.

On the transactional dynamic path, `PagedCacheManager::PrepareStep()` updates the model-facing KV-cache state using the active reservation and the block-table width selected during planning. This does not commit the reservation.

The physical key and value cache tensors are long-lived. What changes per step is the block table that maps each request's logical sequence blocks to physical cache blocks.

`ExecutionContext` also exposes the fixed slot handles, state bindings, and binding-byte count in the exact scheduled request order. `HybridDecoderIO` adopts the complete `VarlenDecoderIO` contract and appends these fixed bindings without changing packed token order or logits processing.

### 8. Pack variable-length model inputs

`SimpleDecoder` chooses `VarlenDecoderIO` for paged-only models and `HybridDecoderIO` (which
composes `VarlenDecoderIO`) when fixed state groups are present.

`VarlenDecoderIO` builds three coordinated inputs:

```text
input_ids                    all requests' unprocessed tokens concatenated
cumulative_sequence_lengths  boundaries of each request in the flat token array
past_sequence_lengths        committed KV length and write position for each request
```

When the graph declares `position_ids`, it also builds int64 positions for each packed
token. For text-only history, a token at local offset `j` receives position
`past_sequence_lengths[i] + j`. Models may consume either `[num_tokens]` or multi-axis rotary
`[3, num_tokens]` geometry; the latter repeats each text position across all three axes
for text-only history. The packed vision path instead derives per-axis coordinates from
retained image grids, including the resulting offset for subsequent text and generated
tokens. Cache offsets and token budgets still count expanded decoder rows, not MRoPE extents.
The StepPlan row, token count, and packed offset are validated before this optional
tensor is copied to the model-input device.
This representation allows one model invocation to mix requests with different sequence lengths and different amounts of pending work. A step can contain a long prefill for one request and single-token decoding for other requests without padding every request to the same query length.

The decoder also prepares a CPU `int32[3]` attention metadata input:

```text
[max_query_len_bound, max_kv_len_bound, max_kv_len_lower_bound]
```

The first two values are upper bounds. The third is a lower bound on the longest per-request KV sequence and lets the paged attention operator decide whether split-KV decode is worthwhile. Supplying these values lets the operator choose its backend and size its work without reading sequence lengths back from the device. Models using this contract must expose the three-element input; the Engine no longer emits the legacy two-element form. This requires ONNX Runtime commit `0d291bc5d39d8e62150c2c30f174812834344b48` or a later package containing the three-element PagedAttention metadata contract.

Pure-decode steps and mixed prefill/decode steps may select different numerically valid CUDA
backends. Floating-point reassociation can therefore flip a near-tied greedy token when batch
composition changes even though request state and continuation are correct.
Bitwise token equality across batch compositions is available only when every selected backend is
batch-invariant.

After logits processing, greedy selection must return a token with a maximum score in the current
row. Selecting a lower-scoring token or using results from an earlier step is a correctness error,
not expected floating-point variability.

### 9. Run the decoder once

`SimpleDecoder::Decode()` calls the ONNX Runtime decoder session once for the complete scheduled batch.

The outputs include one logits row for every flattened input token. The decoder state is attached to `ScheduledRequests` so post-processing can select the rows that belong to each request.

For eligible decode shapes, the decoder may capture or replay a CUDA graph. Prefill and other variable shapes run eagerly. Eager steps report exact bounds, so the KV upper and lower values are equal. A captured CPU input is read only while the graph is captured, so captured steps instead report bounds valid for every replay in the graph's block-table bucket. Capturable decode steps reserve exactly `ceil(current_kv_length / block_size)` blocks, allowing the Engine to report KV upper bound `block_table_columns * block_size`, and KV lower bound `1` for the minimum or a capacity-clamped sub-minimum bucket, or `(preceding_power_of_two_columns * block_size) + 1` for larger and truncated final buckets. The query upper bound is the step's own per-request token count, which is `1` for plain decode and `1 + drafts` for a verify step; every step sharing the graph carries that same count because uniformity is what made the step eligible. If a future reservation policy allocates ahead of the live KV length, the Engine conservatively reports a lower bound of `1`.

### 10. Select logits and stage next tokens

`VarlenDecoderIO::ProcessLogits()` uses each plan entry's `logits_row_index` to return one vocabulary-sized logits span per request. When `model.decoder.allow_zero_selected_logits` is enabled for a single-request eager intermediate prefill chunk (see [Prefill](#prefill)), it binds zero `logits_indices` rows and returns an empty placeholder span because incomplete prefill chunks are never sampled.

`ScheduledRequests::GenerateNextTokensForTransaction()` then:

1. Applies each request's logits processors to its own logits row.
2. Samples a next token using the scheduler-owned batched sampler when supported, otherwise uses the per-request search path. A greedy request that verified drafts this step skips sampling: verification already applied the row-specific EOS floor before computing argmax, so the token for the row after the accepted prefix is committed directly.
3. Runs the per-request sequence and EOS handling.
4. Produces a `RequestStepResult` for each request.

The reusable batched-sampling plan records each sampled Request's scheduled result index. Batched
completion therefore places results directly in linear time without searching the scheduled batch
again for every sampled Request.

The result records:

- The sampled token, if a token was appended.
- Whether a token was appended.
- Whether the turn is complete.

These results are staged. The request's host token mirror, processed-length counter, per-turn
generated count, and internal lifecycle state are not updated yet.

Requests that appended a token or became complete produce staged events. Events are not exposed until the complete transaction commits.

### 11. Commit the transaction

The commit order in `Engine::RunDynamic()` is deliberate:

1. Prepare the reservation: validate every ownership and capacity precondition of both sub-reservations, stage full-step fixed outputs in inactive banks as needed, and synchronize the preparation work without publishing anything. If speculative verification keeps only a prefix, compact replay reconstructs the accepted state from the untouched input snapshot into the inactive bank; this work may be queued for a later pool operation instead of executing during preparation. A preparation failure is fatal even though committed state is intact, because a partially written inactive bank cannot be proven consistent for a retry. The publication operations below do only host-side work; they can still throw on a state-machine misuse (for example a double publish), and the Engine treats any such throw as fatal too.
2. Commit the request search checkpoints and sampler checkpoint.
3. Publish the reservation: paged occupancy first, then the fixed bank flip.
4. Commit each request's lightweight bookkeeping.
5. Publish the staged events.

Publication can precede physical execution of deferred replay. Before a later reader can consume
the published bank, a pool operation executes replay or enqueues it ahead of that reader on the
same device stream. If deferred replay fails, the triggering operation throws and the pool becomes
unhealthy and unusable; already published metadata is not rolled back, and subsequent state
readers are rejected rather than allowed to consume unreplayed state.

Everything after step 1 crosses the commit boundary and is never retried. This is a fail-stop
publication interval: a throw is fatal and the Engine is not used again; already published
components are not rolled back.

Committing the cache reservation:

- Flips each selected fixed slot to its prepared or replay-pending bank, advances its state generation and committed token boundary, and publishes provisional fixed-slot ownership (`FixedStateReservation::PublishCommit()` is `noexcept`).
- Adds reserved blocks to existing block tables.
- Adds provisional block tables for newly admitted requests.
- Advances committed cache-slot counts.
- Adds newly admitted requests to the cache manager's allocated-request list.

Paged publication (`PagedCacheReservation::CommitValidated()`) is deliberately not `noexcept`, but for this single validated reservation it performs no fallible allocation or device work, so it cannot leave paged and fixed state at different token boundaries in practice; the Engine still treats any throw at this point as fatal.

Committing request bookkeeping:

- Appends the staged token to the host token mirror.
- Increments the current turn's generated-token count only when that output token was appended.
- Sets `processed_sequence_length_` to the sequence length that existed before sampling.
- Changes the status to `Active` or `TurnComplete`.

For a new request or queued continuation, this commit is the point where it moves from `Assigned`
to `Active` or `TurnComplete`. The dynamic transaction path does not need a separate visible
scheduling state between those states.

Finally, the engine swaps `staged_events_` into `pending_events_`. The first event is returned immediately, and later calls drain the rest without another model run.

## Constrained decoding and tool calling

Guidance is turn-scoped. `OgaTurnOptionsSetGuidance` supplies one grammar for the next admitted
turn; `OgaTurnOptionsClearGuidance` and an omitted grammar both mean an unguided turn, and guidance
is never inherited from a previous turn or from model state. Concurrent requests, and successive
turns of one request, can therefore use different JSON schemas, regular expressions, or Lark
grammars. Tool definitions and chat-template rendering remain application concerns; the Engine
constrains the generated token stream but does not parse tool calls from the decoded output.

`Engine::BeginTurn` validates the grammar, acquires the cached compiled assets, and constructs the
turn's processor before it mutates anything, so a malformed or unusable grammar leaves the previous
completed turn entirely reusable. The processor is installed only at the turn-admission commit
boundary, and every terminal path -- completion, stop match, cancellation, failure, and close --
releases it again.

Each guided turn owns an independent constrained-logits processor. Its mask is applied before
minimum-length, repetition-penalty, and no-repeat-ngram processing. If applying the minimum would
mask every guidance-permitted token because only configured EOS tokens remain, guidance termination
takes precedence. After sampling, the selected token advances that turn's grammar cursor.

The grammar cursor participates in the same transaction as search and paged-cache state. A step
checkpoints it before sampling, retains the advanced cursor on commit, and restores the checkpoint
on rollback. Draining an already-pending event does not advance the cursor again.

The model caches immutable tokenizer and compiled-grammar assets, while requests retain independent
copy-on-write cursors. After a dynamic step commits, the Engine submits one parallel llguidance job
for dirty cursors so CPU mask work overlaps the next model forward. Contiguous CUDA logits rows use
one host-to-device mask transfer and one mask kernel; unguided and partial-prefill rows receive
pass-through masks. If speculative mask submission fails, the committed step remains valid and the
dirty cursor retries mask construction when the next step needs it. Transient submission and
future-delivery failures can recover this way; an error reported by llguidance permanently poisons
that cursor and continues to fail rather than allowing generation with a stale mask.

A guided turn does not accept speculative drafts, because a draft's proposals are not produced under
the grammar; the next unguided turn is draft-eligible again. Guidance and stop strings can be
enabled together.

`OgaTurnOptionsSetGuidanceFastForward` lets whole-turn guidance append the tokens its grammar forces
after a sampled token. They pass the same stop-string, EOS, and length checks as sampled tokens; a
forced EOS is not emitted, and `OgaEngineEventGetTerminalTokenId` reports it as for a sampled EOS. A
step publishes at most `kMaxGeneratedTokensPerStep` tokens per Request, counting the sampled token;
the rest of the forced span stays private to the Request, which publishes up to that many more of
it, instead of sampling, on each later step that reads to its tail. The cap does not bound
discovery: llguidance computes the whole span while committing the sampled token, limited only by
its per-commit parser budget (`step_max_items`). The model reads published tokens on later steps
(see [step 4](#4-finalize-the-packed-token-layout)), so the row plans no drafts; while a peer
verifies drafts it reads one published token per step, so peers keep theirs. Rollback restores the
private span together with the grammar cursor; a finished or canceled turn drops it and keeps
everything already published. Fast-forward is off by default because forced token IDs follow the
grammar's tokenization and draw no random numbers, and admission rejects it without whole-turn
guidance or dynamic batching, or with a nonzero `no_repeat_ngram_size`, which forced tokens would
bypass.

Keeping peers' drafts does not make fast-forward latency-neutral for peers. The publication cap is
per Request, not per batch: with N fast-forward turns in one step, their events, up to
N × `kMaxGeneratedTokensPerStep`, can precede a peer's token, and a caller whose event buffer is
smaller than that needs several `Run` calls to reach it (no model step runs while they drain). Steps
that read several tokens also run eagerly. Fast-forward trades fewer model steps for that bounded
extra delivery work and step cost, so enable it per workload after checking it against that
workload's latency targets.

## Per-turn generation policy

Every generation-policy value is resolved anew for each `BeginTurn()`. Nothing carries over
implicitly: a turn that overrides nothing decodes with the model's configured defaults again, even
directly after a turn that overrode everything.

`Engine::BeginTurn` resolves the turn's `EffectiveTurnPolicy` from the model `search` defaults plus
the fields the caller explicitly set on `TurnOptions`, forces the Engine's single-sequence
invariants, validates the complete result, and builds the turn's fallible resources -- its stop
controller and guidance processor -- all before it mutates the Request. Only the turn-admission
commit boundary installs them.

The per-field unset behavior is normative in "Turn options" in `docs/engine_c_api_spec.md`; it is
not repeated here.

`EffectiveTurnPolicy::IsGreedy()` is the one classification every execution path shares, so a policy
can never be greedy for ordinary sampling and sampled for batched sampling, draft verification, or
drafting eligibility.

Under any greedy resolution, admission rejects an explicitly set scalar that contradicts it instead
of silently selecting the top logit: a `temperature` other than 0 or 1, a nucleus `top_p` strictly
between 0 and 1, or a `top_k` above 1. A scalar that itself requests greedy selection
(`temperature == 0`, `top_k == 1`) or that restricts nothing (`top_k == 0`, `top_p` of 0 or 1,
`temperature` of 1) is honored exactly as written, in any combination: `do_sample = false` with
`top_k = 1` is accepted, while `do_sample = false` with `temperature = 0.7`, or `top_k = 1` with
`top_p = 0.9`, is not. The error names every condition that made the policy greedy and every scalar
that contradicted it.

An explicit `do_sample = true` that a model default silently overrides is rejected separately,
because it is the one greedy resolution the caller cannot have meant. A model whose
`search.top_k` is 1 or whose `search.temperature` is 0 keeps every turn greedy, and the caller
cannot see those defaults through `TurnOptions`, so the error names the model-supplied cause and the
turn must override that exact field -- a `top_k` above 1, or a nonzero `temperature` -- to sample.
A turn that spells greedy out itself is unaffected: `do_sample = true` with the turn's own
`top_k = 1` or `temperature = 0` is the caller's own choice and is accepted.

A sampled resolution requires a positive `top_k` or a positive `top_p`; both zero is rejected,
because it selects from nothing and is not the same request as greedy selection.
A sampled resolution also rejects a `top_k` greater than the model vocabulary size. If the resolved
value came from the model's `search.top_k`, the error names that model default so the turn can
override it explicitly.

`no_repeat_ngram_size` is only implemented by the CPU search, so a nonzero value is rejected at
admission by a core-owned capability predicate keyed by the scoring device type, rather than
throwing after the model has already run. A `repetition_penalty` other than 1, a nonzero
`no_repeat_ngram_size` also disables speculative drafting for that turn,
because verification rows do not reproduce those logits processors.

`min_generated_tokens` masks the end-of-sequence token until the turn has generated that many
tokens. Admission rejects a minimum that exceeds the turn maximum or does not fit between the
turn's prompt length and the Request's session limit. The absolute sequence floor `ApplyMinLength`
uses is derived from the committed turn's prompt length plus its minimum rather than stored, so it
cannot disagree with the policy the turn actually resolved to. An extendable accepting grammar
continues under the minimum, but once guidance permits EOS and no continuation token, guidance
termination takes precedence rather than leaving the turn with no legal token.

### Per-turn seeds

The Request carries a durable seed basis, initialized once at construction, plus an optional pending
reseed for the admitted turn. A model that configures `search.random_seed` supplies the basis
directly; the default unset (negative) configuration draws a generated 64-bit basis from
`std::random_device` instead, so an unseeded Request is not reproducible across processes but its
own later turns still continue one stream rather than redrawing.

- An omitted turn seed continues the current streams.
- An explicit turn seed records a new pending basis. Zero is a valid deterministic seed, so
  `ClearSeed` -- not a sentinel value -- removes a pending reseed.
- A greedy step consumes neither the host stream nor the persistent device sampler state, so a
  greedy turn does not shift the random draws used by a later unseeded sampled turn.
- Seeds are full-width `uint64_t`. A value below 2^32 seeds the host generator exactly as the
  classic `search.random_seed` did; a nonzero high half mixes both halves through a seed sequence.
  CUDA receives the complete 64-bit value.

A sampler state is always created from the durable basis, never from the pending reseed, because
only a reseed applied inside the step transaction can be rolled back with it.

`ScheduledRequests::GenerateNextTokensForTransaction` applies the pending reseed strictly after
every Request and sampler checkpoint and strictly before the first host or device random consumer.
The host generator is checkpointed by every `SaveState*ForTransaction` variant, so it is always safe
to reseed. A device sampler state is reseeded in place -- keeping its pooled index -- and
`BeginTransaction` therefore extends its sampler checkpoint beyond the batched sampling plan to
cover every state a pending reseed targets, including requests that sample their draft verification
on the host or whose plan was abandoned. That is an invariant, not a preference:
`Request::ApplyPendingSeedForTransaction` fails the step if it is ever handed an existing device
state the step did not checkpoint, because reseeding it could not be rolled back and skipping it
would promote the seed to the durable basis while that stream still ran the old one.

The pending marker is promoted to the durable basis only when the sampling step commits. Rollback
restores both random streams and leaves the marker pending, so the retry reseeds identically.
A turn that is canceled, fails, or otherwise reaches a terminal boundary before a sampling step
commits discards the marker in `Request::ReleaseTurnResources()` without promoting it; because the
rolled back step also restored both streams, the Request continues from exactly the position it held
before the turn. Determinism is still scoped to the same scheduling path, because which drafts are
admitted -- and therefore how many draws a turn makes -- depends on batch composition.

Because `BatchedSampler` and `BatchedSamplerState` objects are constructed by the dynamically loaded
CUDA add-on and called through by core, widening their seed interface required a
`kDeviceInterfaceVersion` bump. That constant must be incremented whenever the virtual layout of
`DeviceInterface`, or the virtual or data layout of any type crossing the add-on boundary, changes.

## Decoded stop strings

`OgaTurnOptionsSetStopStrings` copies a Turn's decoded UTF-8 stop strings, validated and bounded by
`StopStringMatcher` (at most 16 entries, 16 KiB total, each entry nonempty valid UTF-8). An empty
array clears/disables stop strings; a null array is rejected. Matching is exact byte matching, with
no normalization, trimming, or case folding, and only considers text this Request generates during
the active turn -- prompt tokens, continuation input, and earlier-turn history never reach the
matcher.

When a turn enables stop strings, `Engine::BeginTurn` resolves the Engine-owned `Tokenizer`
(created once, on the first stop-enabled `BeginTurn`, via `Model::CreateTokenizer()`, and shared by
every Request) and builds this turn's complete, ready-to-use `StopStringController` before touching
the Request, its MTP shadow, or anything else -- so a tokenizer/stream construction failure leaves
everything completely unchanged for the caller to retry. That controller owns one `TokenizerStream`
and one `StopStringMatcher`; it decodes each generated token exactly once and feeds the resulting
bytes to the matcher. The `TokenizerStream` is freshly created for this turn's controller (see
`StopStringController`'s constructor and `RebuildStream()`), so its decoding context begins at the
first generated token of the active turn: the turn's prompt/continuation input tokens are never fed
to it, not even solely to seed detokenizer state before the first generated token is observed. This
is the exact generated-output decoding boundary a host must mirror if it runs its own incremental
decoder to hide stop text from published output -- see "Stop strings" in `docs/engine_c_api_spec.md`
for why a host that instead decodes its own copy of the whole prompt+generation as one continuous
stream can get different bytes for the first generated token (context-sensitive first-piece
spacing) than what the Engine's matcher actually saw. Ownership passes into
`RequestTurnAdmission::pending_stop_controller` (null
for a no-stop turn, which never touches the tokenizer or a controller at all -- the no-stop fast
path is unchanged from before this feature existed): `Request::PrepareTurnAdmission` and
`Request::SaveStateForNewTurnTransaction` never construct or otherwise touch the Request's stop
controller, only checkpoint bookkeeping for it. Only `Request::CommitTurnAdmission` installs the
prebuilt controller as the live `stop_controller_`, discarding whatever the Request had before
(a prior turn's controller, or null); `Request::RollbackTurnAdmission` (and simply an admission
attempt never reaching commit) instead just discards the not-yet-installed controller, so a failed
attempt -- whether it would have enabled stop strings or cleared them -- never touches the
Request's actual, already-committed stop_controller_ at all. This is what "modularity" means here:
Engine performs the fallible construction and infrastructure lookup, Request performs only the
plain, infallible move at the commit boundary.

`Request::StageGeneration` observes a newly generated token through the controller only when the
step actually appended one (see below for why an EOS token is not observed). Among the reasons this
observation can preempt, precedence is `StopString`, then `TurnLimit`, then `ContextLimit`: a token
that would otherwise end the turn on the turn or context limit still reports `StopString` when it
also completes a match. The raw token whose decoded bytes complete the match is retained, emitted as
a visible token, and counted toward generated usage exactly like any other token; bytes after the
match inside that token's decoded text are not trimmed from the Engine's raw history. The match, and
its caller-facing index into the turn's stop-string list, are not externally visible until the
step's transaction commits. A publication layer that hides stop text must run its own incremental
decoded-text matcher and hold back possible stop prefixes, then use the reported index to verify and
trim its published bytes; the Engine does not expose a byte offset within the match-completing
token.

The controller's own token history participates in the same transaction as Search, RNG, and
guidance state. Every `SaveState*ForTransaction()` variant checkpoints the controller's committed
token count; a direct `RestoreStateForTransaction()` or the queued
`QueueStateRestoreForTransaction()`/`CompleteStateRestoreForTransaction()` pair (the latter is where
the actual replay happens, matching how the queued path defers other non-trivial restoration) undoes
a speculatively observed token by recreating the `TokenizerStream` from scratch and replaying every
retained current-turn token through it, in order -- the ORT Extensions detokenizer cache backing a
stream cannot be cloned, so full replay is the only correctness-preserving way to undo a step. A
replay failure is treated exactly like any other rollback failure in this document: fatal, marking
the Engine unhealthy. `Request::CommitStep` copies the staged match's index into the Request only
after the transaction commits. `Request::MatchedStopStringIndex()` is otherwise always -1: a
committed StopString match makes the Request `TurnComplete` in the very same step that stages its
terminal event, and cancellation (`CanCancelFromEngine`) and fatal-failure handling
(`Engine::MarkUnhealthyAndThrow`) only ever force-terminate a Request that is still executable --
neither can run on a Request whose turn already ended in a committed match, so neither ever has an
existing match to clear; the field is simply never set on that path to begin with. The engine
invariant validator (`ValidateRequestInvariants`) enforces the resulting contract directly: a
Request's finish reason is `StopString` if and only if its matched index is nonnegative.

**Recovery cost bound.** A retryable whole-batch abort (see "Recoverable rollback" below) rolls back
every Request in the failing batch together, not just one. Every stop-enabled Request among them
that staged an observed token this step must independently recreate its `TokenizerStream` and
replay its full current-turn token history, so one retryable abort's recovery cost for the
stop-string component alone is `O(active stop-enabled requests in the batch x each request's
generated current-turn token count)` -- linear in the number of such requests, and, per request,
linear in how deep into the turn it already is. This follows from the required per-request replay;
speculative draft verification can observe up to `kMaxGeneratedTokensPerStep` tokens for one
request in a single step rather than the ordinary path's one, but this does not change the bound
above: it is already stated in terms of the replayed turn depth (the checkpoint the step began at),
not the number of tokens observed within the failing step itself. A Request many thousands of tokens
into a long turn pays a proportionally larger replay on every retryable abort that touches it, and
a batch with several such requests pays that cost once per request, every time. No batching or
amortization across requests exists for this replay today. Recovery runs synchronously on the
Engine owner thread, so repeated aborts of deep turns can delay unrelated requests.

Stop strings require an Engine configured for dynamic batching. Static batching completes generation
through `ScheduledRequests::GenerateNextTokens`, a non-transactional path that cannot stage, roll
back, or replay a match, so `Engine::BeginTurn` rejects a stop-enabled turn on a static-batching
Engine before any Request mutation.

Speculative draft verification observes target-accepted tokens through the same
`StopStringController` a stop-enabled Request already uses for its ordinary one-token path, so a
stop-enabled turn drafts and verifies exactly like any other request; no producer needs any special
casing for stop strings. Greedy verification
(`Request::CommitAcceptedDraftsForTransaction`) observes each accepted draft in commit order, but
only the ones that actually append -- an accepted draft that turns out to be EOS commits without
appending (`GreedySearch_Cpu::CommitToken` marks the search done, leaving the sequence length
unchanged), and that gate excludes it from the controller exactly like `StageGeneration`'s
`token_appended` check excludes an unappended EOS on the ordinary path; a match stops verification
(and discards every later draft, including the trailing bonus/replacement row) the instant one
completes; `Request::StageDraftCompletionForTransaction` then reports `StopString` ahead of the
ordinary `TurnLimit`/`ContextLimit` checks for that same round, mirroring `StageGeneration`'s own
precedence. Because greedy's loop increments `accepted_draft_count_` before checking for a match, a
matching draft is always included in it -- it is a genuinely target-confirmed draft, indistinguishable
from any earlier accepted one, whatever ends the round.

Sampled and batched-sampler verification (`ScheduledRequests::GenerateNextTokensForTransaction`'s
per-stage loop) reuses `StageGenerationForTransaction`/`StageGeneration` unchanged, one stage at a
time: `Request::AppendAcceptedSampledToken` incrementally records every stage before the one that
completes a match (or the round's natural last stage) so `accepted_draft_count_` reflects "prior
stages only" while that call runs, which is what lets the per-stage baseline stay a single, uniform
formula (`plan.sequence_length_before + accepted_draft_count_`) regardless of which stage turns out
to match. Once a stage's own `StageGenerationForTransaction()` result is in hand, though, the caller
still needs to decide whether *that* stage's own token is itself a genuinely confirmed draft (as
opposed to a trailing replacement/bonus token, which is never one of the proposed drafts) before
handing the result to `CommitStep`: `SelectSampledRows`'s `confirmed_draft_counts` output (the
sequential draw loop's own confirmed-prefix length, computed independently of any stop string) tells
the caller which case applies. When the finishing stage is a confirmed draft, `Request::
PromoteFinalStageAsAcceptedDraft` folds it into `accepted_draft_count_` (reusing
`AppendAcceptedSampledToken`) and clears the result's `token_appended` so `CommitStep` does not also
append the same token a second time. This applies whether the round ends via a stop match or, with
no stop strings at all, the turn/context limit landing exactly on a confirmed draft with no bonus
token ever drawn -- both cases would otherwise under-count `AcceptedDraftTokenCount()` (and, since
`RunDynamic()`'s target-reservation `CommitPrefix` and `Engine::RecordSpeculativeCommit`'s telemetry
read it before `CommitStep` resets it, under-retain the confirmed draft's own KV slot in the paged
cache and under-report it in `SpeculativeStats`). A match found mid-round also
truncates that request's `selected_tokens` to the matching stage, so later stages simply never
iterate it again -- no separate discard step is needed. Because a committed `StopString` result
always has `done == true`, it structurally prevents a subsequent draft block for that request
without any stop-specific check: `Engine::PrepareMtpStep`'s existing
`result.done` gate already skips proposing a new automatic draft, and `Request::SetDraftTokens`'s
existing `IsExecuting(status_)` check already rejects a manual proposal once the request is
`TurnComplete`. The controller's per-token observation, wherever it runs inside a step, is covered by
the same whole-step transaction checkpoint/replay described above, so rollback and retry work
identically whether the observed token came from the ordinary path or from draft verification.
Static batching's rejection of a stop-enabled turn (above) is unrelated and unaffected.

**RNG fidelity for a stop-truncated sampled round.** `SelectSampledRows`'s sequential draw loop
samples every candidate token for a randomly-sampled request's whole proposed draft (and its
trailing bonus/replacement, if reached) up front, before the later per-stage loop can possibly know
that a stop match will truncate the round early. Left alone, this would permanently advance
the host verification `rng_` for tokens beyond the match that never become visible. To avoid this,
`SelectSampledRows` checkpoints a plain copy of `rng_` after every draw, but only for a request with
an active stop controller (`stop_controller_ != nullptr`) -- this
is an intentional, reserved-up-front allocation and copy for that request's checkpoints (that
request's own inner vector is `reserve()`d to the call's exact upper bound, `draft_count + 1`,
before any draws happen, so growing it never reallocates or re-copies an already-captured
checkpoint). The outer checkpoint vector itself is left completely empty -- no allocation at all --
unless a pre-scan finds at least one random-sampled drafted request in the whole step that needs it;
only then is it sized once, to the request count. A step with no drafts, no random sampling, or no
stop-enabled request among them never allocates either the outer vector or any inner one, so the
no-stop, greedy, and non-drafted paths pay nothing for this. When the per-stage loop truncates a
request's `selected_tokens` at a stop match, it also restores `rng_` to the checkpoint captured
right after that stage's own draw, discarding the effect of every later draw the sequential loop
made for a now-invisible token. This is unrelated to, and layered on top of, the pre-existing
whole-step `rng_`/`transaction_rng_` checkpoint a retryable batch abort already restores
unconditionally (see "Recoverable rollback"
below); that mechanism alone already undoes every draw a failed attempt made, stop strings or not.

**Telemetry: `draft_tokens_evaluated`.** `Request::EvaluatedDraftTokenCount()` tracks, directly in
the verification commit path, how many of this round's *proposed* draft positions were logically
resolved as accepted or rejected before the round's terminal boundary -- never inferred afterward
in `Engine::RecordSpeculativeCommit` from
`accepted`/`finish_reason`/`token_appended`, and never counting a trailing replacement/bonus token
itself (which is not one of the proposed drafts). It is always `>= AcceptedDraftTokenCount()`, reset
and advanced at exactly the same transaction boundaries, and read before `CommitStep()` resets it,
the same way `AcceptedDraftTokenCount()` is. Greedy target comparisons may have been precomputed
for later proposal rows, but rows beyond a committed stop/limit boundary are not part of this
logical evaluated count.

Greedy verification (`CommitAcceptedDraftsForTransaction`) increments it once per loop iteration,
regardless of that iteration's append/match/turn-limit outcome; if the loop completes normally (no
match, EOS, or turn/context limit interrupted it) and the caller proposed more drafts than were
confirmed, the rejected position beyond the confirmed prefix is counted too, even though the loop
itself never processes it (that comparison already happened in the caller). Sampled/batched
verification advances it identically to `accepted_draft_count_` for every non-finishing stage
(`AppendAcceptedSampledToken`) and for a finishing stage that is itself a confirmed draft
(`PromoteFinalStageAsAcceptedDraft`); a finishing stage that is instead a logically resolved but
non-accepted proposal (a rejection with a replacement, or EOS without an append) advances only
this count, via `MarkFinalStageAsEvaluatedNonAcceptedDraft`, never `accepted_draft_count_`. A
finishing stage beyond the whole proposed range (a trailing bonus token after full acceptance)
advances neither.

This gives exactly: an ordinary rejection after `k` accepted drafts evaluates `k + 1`; full
acceptance (with or without a bonus token) evaluates the full proposed count; a stop match that
completes on a genuinely confirmed draft evaluates exactly the retained confirmed prefix; a stop
match on the ordinary replacement following a rejected draft evaluates `accepted + 1`, identically
to a non-stop rejection; and, critically, a round the turn/context limit (not a rejection) truncates
before any further proposal can enter the committed logical result -- e.g. 5 proposed drafts,
budget for 2, both confirmed -- evaluates exactly 2, not `accepted + 1 = 3`: no third proposal
position belongs to that result. The counters are advanced while verification resolves each
proposal because `token_appended` and `finish_reason` alone cannot distinguish budget exhaustion
from a confirmed final draft or a rejected proposal.

**Token commit paths.** The per-stage loop's `can_batch_commits` branch (used
when every active request's `Search` supports device-side batched commit) and the non-batched
fallback use different token-commit mechanisms, then call the same stage-finalization code for
counters, checkpoints, promotion, stop truncation, and result publication.

## Rollback and failure handling

The dynamic path separates failures into recoverable batch failures and fatal engine failures.

### Recoverable rollback

Request validation and post-processing failures are treated as retryable batch aborts. Model execution can also explicitly report a retryable failure. A recognized execution-memory capacity failure follows the same rollback path but has its own outcome.

Rollback performs both parts:

1. Restore request search state and sampler state from their checkpoints.
2. Release the composite reservation: discard any staged fixed outputs and provisional fixed slots (leaving resident slots untouched), and release every block held by the paged-cache reservation.

Step 1 restores every request in the failing batch, not just one; for a stop-enabled request that
staged an observed token this step, restoring its search state also replays its stop-string
controller (see "Decoded stop strings" above), so a batch containing several stop-enabled requests
deep into their turns pays that per-request replay cost once per request on every retryable abort --
see that section's "Recovery cost bound" for the resulting complexity and owner-thread latency.

After a successful rollback, committed request state and committed cache state match the state
before the step began. `Run()` translates `RetryableBatchAbort` into a `Retryable` event and
`ExecutionCapacityExceeded` into a `CapacityBlocked` event; the engine remains healthy. Calling
`Run()` again with unchanged memory availability and workload composition may produce the same
failure.

Restoring a Request truncates `tokens_host_` to the saved transaction boundary while restoring the
processed cursor, Search, guidance, host RNG, and transactional sampler state together. New-Turn
admission uses the same additive checkpoint, so a failed continuation cannot leave the host
sequence, guidance cursor, or either random stream at a newer transaction boundary.

Planning allocation failures occur before reservation or request mutation. They propagate to the
caller without marking the Engine unhealthy, so a later `Run()` may retry. A
`StepPlanningConsistencyError`, by contrast, proves that committed paged and fixed ownership
disagree and is fatal.

In particular, rollback does not change the turn's generated-token count, lifecycle status,
pending-event queue or continuation state. A retry therefore observes
the same turn boundary and output stream as if the failed attempt had not run.

The model may have written data into reserved cache memory and into fixed output staging or an inactive direct bank before the failure. Discard is safe because neither was published as committed ownership or state: reserved blocks were never added to committed block tables, and the fixed active bank was never changed. Future users overwrite that storage before treating it as valid.

### Fatal failure

The engine becomes unhealthy when it cannot prove that all components still agree on state. Examples include:

- Reservation fails after an executable plan was produced.
- The reservation does not match the planned fixed-state resources (required flag, row count, new-slot count, staging bytes, or per-row request identity).
- Preparing the composite commit fails (for example a fixed staging copy fails while writing an inactive bank).
- An unknown model execution failure occurs.
- Rollback itself fails.
- Any part of the commit boundary fails.
- Planning detects inconsistent committed paged and fixed state.
- The scheduler returns an invalid planning outcome.
- Abandoned-Request cleanup detects inconsistent cache or scheduler ownership.

The engine stores the fatal error and marks every executable Turn complete with reason `Failed`.
Before rethrowing the stored error on later `Run()` calls, it emits one
`TurnFinished | Failed` event per affected Turn with the Turn's Request, ID, usage, and Engine
failure code. A fatal failure with no affected Turn emits one request-less Engine failure event.
At publication time, an externally abandoned Request is omitted from request-bearing events on a
best-effort basis; final-handle release may race with that snapshot, but any event already selected
retains the Request safely. Other executable Turns are still terminalized. `HasPendingRequests()`
returns true while these retained fatal events need draining. Request creation and `BeginTurn()`
also reclaim abandonment; an invariant failure from either operation throws the fatal
`EngineStepError` while retaining terminal events for the next positive-capacity `Run()`.
Continuing would risk using request search state and cache block tables from different logical
steps.

### Step outcomes

`step_plan.h` defines the main outcome categories:

| Outcome | Meaning |
| --- | --- |
| `NoWork` | No runnable work remains |
| `CapacityDeferred` | Pending work exists, but none of it fits the current free capacity |
| `UnserviceableRequest` | A request cannot fit the configured cache even at full availability |
| `Committed` | An executable plan was produced and is expected to commit |
| `RetryableBatchAbort` | The transaction was rolled back and may be retried |
| `ExecutionCapacityExceeded` | Execution exceeded available memory; the transaction was rolled back and the engine remains healthy |
| `ExecutionContractFailure` | Collaborators disagreed about planned or committed state |
| `FatalExecutionFailure` | Execution or rollback failed in a way that makes continued use unsafe |

When some requests fit and others are deferred, the step still executes the fitting subset. `capacity_deferred` is also recorded in transaction metrics for that successful planning pass.

If a continuation `BeginTurn()` fails while appending tokens and its Search checkpoint also cannot be restored, the request is closed and the Engine is marked fatally unhealthy. Reusing either would risk combining committed KV state with corrupted Search state.

## Paged KV-cache ownership

The paged cache has three useful ownership states:

### Free blocks

The block pool owns these blocks. They can be reserved by a future transaction.

### Transaction-reserved blocks

A `PagedCacheReservation` temporarily owns these blocks. They can appear in model-facing block tables for the current run, but they are not part of committed request ownership.

### Committed request blocks

A request's `PagedCacheBlockTable` owns these blocks. The table records:

- The request identity.
- The number of slots containing committed tokens.
- The ordered physical blocks used by the request.

Every physical block must be in exactly one of these states. The invariant helpers under `engine_invariants.*` validate total accounting, single ownership, valid block identifiers, reservation accounting, and consistency between request progress and cache progress. For a composite model, `ValidateCompositeStateInvariants()` additionally requires paged and fixed committed ownership to name the same requests and each request's fixed committed-token boundary to equal its paged committed-slot count.

Paged-cache publication exposes a validate/publish split used by the current composite transaction.
Paged-only execution can still use the `Commit()` convenience wrapper.
`ValidateCommit()` is repeatable and mutates nothing; it verifies request ownership, token
boundaries and scalar table/pool mutation generations, unique committed request tables, empty
reserved blocks, reserved-span accounting, touched-block mappings and occupancy, resident window
rings, and preallocated vector capacity. It also snapshots every committed resident table in order,
including requests omitted from the step, and requires its request identity, generation, block
mapping storage, committed-token boundary, and full/window mapping sizes to remain unchanged
through publication. Table replacement advances the destination generation even when vector
storage is reused. These
checks are independent of already-committed context blocks; their work is proportional to resident
request tables, scheduled requests, current growth, and the fixed window ring.
`CommitValidated()` allocation-free preflights every resident snapshot, delta, and captured growth
mapping again before publishing the already-validated block handles and advancing committed slots.
`Commit()` remains the single-reservation convenience wrapper that calls both phases.

A future composite transaction must validate every participating state reservation before
publishing any of them. Changing cache ownership, slot occupancy, block identity, or vector
headroom after validation invalidates the publish preconditions and is a fatal
transaction-contract error. A transaction must aggregate all paged-cache changes that share a
block pool into one `PagedCacheReservation`. This is a caller-enforced precondition: pool
generations reject overlapping reservations that allocate, free, or advance block occupancy.
`Block` identity and occupancy cannot be assigned through exposed handles; only the pool, cache,
and reservation mutation paths can advance occupancy, and each records the change in the pool
generation.

## Per-token quantized scale caches

A model whose paged KV cache is quantized per token stores one scale per (block, slot, KV head) alongside the packed key and value payload. The Engine owns these scale buffers exactly as it owns the key and value caches.

### Configuration surface

Four decoder templates declare them, each containing exactly one `%d` for the logical layer ID:

- `model.decoder.inputs.past_key_scale_names`, `model.decoder.outputs.present_key_scale_names`
- `model.decoder.inputs.past_value_scale_names`, `model.decoder.outputs.present_value_scale_names`

The past and present template of a side are required as a pair: declare both or neither. A side with only one of the two is rejected at construction. Binding only the past name would let ORT allocate a separate buffer for the graph's present output, so the scales a step produced would be discarded and the next step would dequantize the block it had just written against stale data. The two sides are independent — a model may bind key scales and leave value scales unbound.

Each scale template must also expand to names distinct from every key, value, and other scale name bound for the group; a collision is rejected.

An Engine-hosted MTP head does not support per-token quantized caches. The head is always an unquantized full-attention layer, there is no `model.mtp` scale-name configuration surface, and a config that tries to declare one is rejected as an unknown key. Because `CreateMtpDecoderConfig()` projects a copy of the target configuration, it clears all four scale templates on the projected decoder; otherwise a quantized target would make the head's sizing and binding look up scale tensor names that exist only in the target session. A block drafter is likewise unsupported: `ValidateDflash2ModelCompatibility()` rejects a non-empty `model.dflash2` scale template, because `Dflash2Drafter::AllocateCache()` builds only key and value buffers from the drafter's logical head size and would leave a declared scale input unbound.

### Shape, addressing, and type

A scale tensor has rank three, `[num_blocks, block_size, num_kv_heads]` — the key/value shape with the trailing head-width dimension dropped. Block and slot addressing is therefore identical, and the block table the model already receives indexes the payload and its scales the same way. The scale tensors are additional model inputs and outputs, but they require no additional indexing input.

Validation of each declared scale binding checks, with a distinct message per failure:

- Rank three.
- Dimension 1 equal to `engine.dynamic_batching.block_size` and dimension 2 equal to `model.decoder.num_key_value_heads`, when the graph resolves them. A negative dimension is symbolic and is accepted; allocation resolves it from the configured geometry. The model builder emits `["num_blocks", "block_size", num_kv_heads]`, so the leading two dimensions are normally symbolic.
- Element type `float16` or `float32`.
- The present output exists, has the same element type as the past input, and has a wildcard-compatible shape. Shape comparison uses `StateShapesCompatible()`, the same rule every other shared model-state binding uses: a symbolic dimension on either side matches a resolved one.
- Dimension 0, when resolved, equal to the block count actually allocated for that layer.

The scale type is resolved per layer and per side and may differ from the key/value type — a `uint8` packed cache with `float16` scales is the expected combination. The key/value type must be uniform across the whole group; scale types need not be.

Scale bindings are validated by the paged cache, not by `ModelStateManifest`. `StateBindingsFor(PagedKeyValue)` still returns only the key and value templates, so scale tensors do not participate in manifest rank and geometry validation.

### Ownership, aliasing, and initialization

The Engine allocates one buffer per (layer, declared side) from the KV-cache allocator, wraps it in an `OrtValue`, and holds it for the lifetime of the cache. Every step binds that one `OrtValue` as both the past input and the present output, exactly as it does for key and value caches, so the model updates scales in place. The buffer is never reallocated between steps and its device pointer is stable for the life of the cache.

Each buffer is zeroed once at allocation. Blocks are not re-zeroed when they are freed and handed to another request: a slot's scale is only read after the model has written that slot, which is the same rule the key and value payload already follows.

Binding layout, in `BindCache()`:

| Range | Contents |
| --- | --- |
| `[0, 2L)` | Key and value caches, key before value, in layer order, for `L` participating layers |
| `[2L, 2L + S)` | Scale caches, key before value, in layer order, skipping undeclared sides, for `S` scale buffers |
| `[2L + S, ...)` | Block table, then the windowed block table when the model has one |

Model inputs and outputs share the first two ranges; only the block tables are input-only. The block table index is therefore `cache_.size() * 2 + scale_cache_.size()`.

### Sizing

`PagedKeyValueCacheBytesPerBlock()` returns what one block costs across every full-attention layer of the paged group. Per layer:

```
block_size * num_kv_heads * (key_head_width + value_head_width) * sizeof(kv_type)
  + block_size * num_kv_heads * sizeof(scale_type)   for each declared scale side
```

`key_head_width` and `value_head_width` are the trailing dimensions the graph declares, not `model.decoder.head_size`. A 4-bit cache packs two elements per byte, so its physical width is half the logical head size, and reading the graph is what keeps sizing correct for both packed and unpacked caches. Every multiplication is overflow-checked.

The resulting per-block cost feeds `ComputePagedBlockCapacityFromBytes()`, which divides the memory budget after the fragmentation allowance, the utilization factor, reserved fixed-state bytes, and any auxiliary per-block cost from an MTP head or block drafter. Scales therefore reduce the block count directly: with `block_size 4`, one KV head, unpacked `float32` key and value of width 1, and two `float16` scale sides, a layer costs 32 bytes per block without scales and 48 with them, so the same budget holds two-thirds as many blocks.

### Sliding-window layers

Scale caches follow their layer's mapping. A windowed layer's scale tensor is allocated with `num_window_blocks` leading entries and a full-attention layer's with `num_blocks`, matching that layer's key and value tensors, and each is indexed by the block table that layer already uses — the windowed block table for ring layers, the primary block table for the rest.

In ring mode, the two budgets stay separate in the same way. `PagedKeyValueCacheBytesPerBlock()` skips ring-backed windowed layers, and the windowed reservation is computed as `num_window_blocks * BytesPerBlock(layer)` per windowed layer, which includes that layer's scale bytes. Windowed storage is taken off the top before the full-attention block count is derived, so a quantized windowed layer shrinks the ring's budget rather than the full-attention pool's per-block cost.

With explicit `prefix_caching: true`, there is no separate ring allocation:
windowed payloads and scales use full paged storage and are included in
`PagedKeyValueCacheBytesPerBlock()`. Automatic memory sizing therefore yields
fewer blocks for the same byte budget. An explicit `num_blocks` still specifies
the number of target blocks, so keeping that count increases allocated bytes.

## Sliding-window paged layers

The runtime can store selected sliding-window layers in a fixed ring instead of growing their KV
cache through the full context. This path is enabled only when all of the following are true:

- `model.decoder.sliding_window` identifies the window size and layer indices.
- `model.decoder.inputs.block_table_windowed` is configured and is an input of the exported model.
- `search.chunk_size` is configured to a value greater than zero.
- At least one decoder layer keeps the full sequence.
- `engine.dynamic_batching.prefix_caching` is omitted or `false`. Explicit `true`
  uses full paged storage for all layers to make retained prefix blocks immutable.

Models without the windowed block-table input continue to use the normal full-sequence paged cache
for every layer. The layer indices must be within the decoder layer range and the window size must be
positive.

Let $C$ be the model chunk size, $W$ the sliding-window size, and $B$ the paged-cache block size. A
step can write $C$ new positions while its earliest query still reads $W - 1$ preceding positions,
so each request receives

$$
R = \left\lceil \frac{C + W - 1}{B} \right\rceil
$$

window blocks at admission. The window blocks come from a separate pool and remain a fixed cost for
the request. The window block table repeats those $R$ block IDs: column $j$ uses block
$j \bmod R$, so position $p$ resolves to slot $p \bmod (R B)$. Positions outside the live window
are overwritten in place.

The dynamic scheduler treats $C$ as a physical per-request query limit. A configured
`search.chunk_size` that is absent, zero, or larger than $C$ is capped to $C$; a smaller positive
value is preserved. This prevents a transactional step from wrapping the ring while older positions are
still live.

Window blocks participate in the same reservation, rollback, commit, removal, and invariant checks
as full-context blocks, but accounting is validated independently for the two pools. CUDA graph
capture is supported: the runtime builds a persistent window block table with the same bucketed
shape as the full-context table.

## Fixed request-state pools

`FixedStatePool` is a model-independent owner for the manifest's `fixed_conv` and
`fixed_recurrent` groups. It validates the manifest
against session metadata and, for every fixed binding, additionally checks that
the input and output describe one per-request row of identical, statically known,
non-batch geometry with a batch axis (axis 0) that is either dynamic or a positive
fixed extent. Geometry validation recognizes fixed extents so it can diagnose asymmetric
bindings, but the continuous-batching pool requires a dynamic batch axis and rejects every
positive fixed extent before allocating device storage. It also rejects a zero batch,
two different fixed batch extents on input and output,
dynamic or mismatched non-batch axes, and dtype mismatches. Every dtype and
per-request row size is derived from that validated geometry, and state is
allocated with the model state-device allocator. Devices are admitted only when
they provide the allocation, fill, ranged-copy, tensor-binding, and synchronization
semantics needed to publish state transactionally. CPU, CUDA, WebGPU, and AMDGPU satisfy
that contract. CPU and CUDA bind offset tensor views directly; WebGPU uses staging
bindings. Compact partial-acceptance replay is device-native on CUDA. WebGPU's
`ReplayStateUpdates` processes descriptors in their supplied order: FP32
GatedDeltaNet descriptors with one shared backing owner for their
decay/key/delta capsule sections invoke ORT's `com.microsoft::GatedDeltaNetStateReplay`
(version 1). Convolution descriptors and FP32 recurrent descriptors with separate
capsule backing owners retain CPU staging, `ReplayStateUpdatesOnCpu`, and upload.
Each descriptor finishes before the next one reads its inputs. Non-FP32 recurrent
state and unknown replay kinds are rejected; the CPU recurrent reference also
requires FP32. Invalid GPU views, helper-session creation errors, and failed ORT runs
propagate without retrying on CPU. Consecutive CPU-fallback descriptors share one
host mirror per backing, observe earlier writes, and upload each modified backing
once, preserving untouched rows and bytes. Those mirrors are uploaded before a GPU
descriptor runs and refreshed after it, so mixed replay preserves device ordering.

AMDGPU compact capture/replay supports FP32 GatedDeltaNet state with key/value
width 128 and capture capacity up to 7. Its private helper session invokes
HIP EP's `com.amd::GatedDeltaNetStateReplay`; convolution, snapshot and indexer
descriptors share the ordered CPU-staging helper. The GPU operator validates
metadata before writing and preserves untouched destination backing elements.
The helper reuses the actual allocator memory information and retains its
allocator-initialization provider options. ORT 1.31's Model Editor path does not
load the plugin schema, so this helper uses an embedded one-node serialized
ONNX graph through the ordinary session-loading API. Errors propagate rather
than silently retrying on CPU.

AMDGPU's DFlash2 ring also reserves history for the discarded ingest-query rows
computed by the HIP attention kernel, not just the trailing query block.
Pool sizing and per-request ring sizing use the same calculation, including
prefix-checkpoint accounting. For window 2048, query block 8 and page size 256,
this requires 18 pages per request instead of the trailing-query-only 10.

The replay invocation remains private to the WebGPU device interface.
The device owns its lazily created helper session, cloned from the fully configured
allocator-initialization session options, with graph capture disabled. This first
version supports context 0 only and requires an ORT build containing the operator.
Full backing allocations are bound as rank-1 tensors; absolute logical byte offsets
from `DeviceSpan::ByteOffset()` are converted to FP32-element metadata offsets.
The output is prebound to the same inactive destination allocation as its input.
The operator's checked completion makes a successful helper return a GPU-completion
boundary; ORT failures propagate to the caller. The helper serializes its own runs,
but callers must order target-session work before replay and keep borrowed
buffer owners alive through the call. There is one helper `Session::Run` and one
checked-completion boundary per recurrent descriptor, with no batching or GPU
convolution replay. It does not publish or flip a state bank. `PrepareCommit` queues
compact replay, and `PublishCommit` publishes bank metadata before the next pool
operation flushes that replay ahead of all state readers. Preparation failures leave
active banks unchanged and fail the reservation. A deferred replay error propagates
from the next reader and marks the pool unhealthy, preventing further reservations
or checkpoint capture from observing incomplete state.
The source must be the incoming state before capsule capture, and capsule geometry
and original capture capacity must match the producer; `kept_count` selects only
the leading transitions, not a different capsule layout.

Each resident request owns a stable slot identified by request identity and an
allocation generation. A released and reused slot receives a new generation, so
old handles are rejected. Each slot also tracks a `state_generation` (bumped on
every commit) and a `committed_tokens` count (the processed-token length baked
into its committed state). Admission is reservation-driven: the caller passes a
`request_id` and a `target_tokens` per scheduled row, and the pool infers
ownership. A request that already owns a committed slot is treated as resident and
keeps that slot; any other identity is admitted provisionally into a free slot
that is not discoverable as committed ownership until commit. There is no separate
allocation surface.

A reservation accepts requests in scheduled row order and exposes ordered handles,
bindings, and target tokens. A contiguous resident interval binds its active bank
directly as model input and its inactive bank as model output. When
`search.past_present_share_buffer` is enabled on CUDA, the append-only fixed-indexer key
input and output instead alias the same buffer; the separately double-buffered
indexer length remains the publication boundary. If resident banks
differ, the pool first copies only minority rows into a canonical bank and changes
their selectors after synchronization; this representation-only normalization does
not advance request state. New admissions and fragmented intervals gather committed
or zero state into contiguous model inputs and use staged outputs. The indexer key
uses one shared staging buffer under the same option; other state keeps distinct
input and output staging. No mutable visibility metadata is bound over visible
committed state. The reservation reports its input/output
binding footprint through the retained `PlannedStagingBytes` API; direct views overlap
storage already counted by `PersistentBytes`.

Every tensor is normally backed by two persistent `[capacity, row...]` banks, and each slot
records which bank is currently active (holds its visible committed state). This
double buffering lets the commit be split into three phases so that a composite
Engine transaction can validate and stage all of its resources, synchronize once,
and then publish them at a single infallible boundary. The fixed-indexer key is the
one exception when sharing is enabled: `PackedSparseAttentionIndexer` only appends
keys, while its separately banked state length determines the committed prefix. A
discard can therefore leave unreferenced appended bytes without exposing them.

- **`ValidateCommit()`** is `const`, mutates nothing, and performs every host-side
  precondition check before device work begins. It proves every checkpointed slot
  is exactly where the reservation
  left it (ownership, identity, generation, and reservation id), that publishing it
  cannot overflow a generation, and that no row regresses below its slot's
  `committed_tokens`.
- **`PrepareCommit()`** is the fallible preparation phase: it re-validates,
  copies full-step fallback outputs into the **inactive** bank, and synchronizes the
  work it performs. A partially accepted compact update may instead queue replay
  from the untouched input snapshot into the inactive bank. The pool's next operation
  (`Reserve()`, `CapturePrefixCheckpoint()`, or the next `PrepareCommit()`) executes
  that replay before allowing a later reader to proceed, or enqueues it ahead of the
  reader on the same device stream. Discarding the prepared reservation drops its
  deferred replay. A fully accepted direct output needs no state copy. Preparation
  does not write the active (visible) bank, except for append-only shared indexer-key
  writes bounded by separately published committed lengths, so a failure during preparation leaves
  committed state exactly as it was; the pool drains the device and marks itself
  unhealthy because the inactive banks may be left partially written. A
  deferred replay that later fails also throws and marks the pool unhealthy, even
  if publication has already occurred; subsequent state readers are rejected. The
  reservation becomes `Prepared` without necessarily executing deferred replay.
- **`PublishCommit()`** is `noexcept` and performs no fallible or device work: it
  flips each slot to its prepared or replay-pending bank, advances `state_generation`, sets
  `committed_tokens` to the row's `target_tokens`, and publishes provisional
  ownership. Ownership and committed-token metadata become visible at this flip;
  physical replay may still be pending.

`Commit()` is a convenience wrapper that runs the three phases in order. `Discard()`
is valid from either `Reserved` or `Prepared`: it preserves every resident slot's
active state, generation, and committed tokens, and returns only provisional slots
to the free pool. A failed `PrepareCommit` also returns the reservation's
provisional slots to the pool and marks the pool unhealthy (it leaves state
consistent but cannot prove the inactive banks are whole), and `Discard()` on a
failed reservation is a no-op.

Only one reservation is live at a time. A reservation holds the pool's
single-reservation lock and its input/output binding backing for its whole
lifetime, and both are released when the reservation object is destroyed (an
uncommitted or prepared reservation also discards itself then). The retained
`ActiveStagingBytes` API tracks the live binding footprint, which overlaps persistent
banks for a direct reservation. The caller admits the next batch by letting
the previous reservation go out of scope after committing or discarding it; a
committed reservation's accessors stay valid until then because they read
reservation-owned storage.

Zeroing is minimized. Only the reusable per-tensor zero row is zeroed at
construction; it is the gather source for freshly admitted rows. A slot's active
bank is written by the commit that publishes it before it is ever gathered, and a
slot's inactive bank is only ever written (never read) before it becomes active, so
the persistent banks never need construction-time zeroing. The pool therefore does
not zero on release, and does not zero gather or staged tensors. It reports its
persistent bytes (normally both state banks and both staging buffers; one of each for
a shared indexer key), reusable zeroing scratch bytes, and
the active reservation's input/output binding footprint separately. The two-bank design trades roughly double
the persistent footprint for a publish that is a host-only bank flip with no device
copy, which is what lets `PublishCommit()` be `noexcept`.

`PagedCacheManager` owns this pool (with `max_batch_size` slots) whenever the
decoder has `fixed_conv` or `fixed_recurrent` groups, and integrates it into the dynamic transaction:
`PlanStepResources()` plans fixed rows atomically with paged blocks, `ReserveStep()`
reserves both, `PrepareCommit()`/`Commit()` stage and publish both, and
`Deallocate()` validates and then releases both through a no-throw publication boundary. Explicit
removal and abandoned-request reclamation release a request's fixed slot together with its paged
blocks; a completed turn remains resident until one of those lifecycle events. `HybridDecoderIO` composes the packed
`VarlenDecoderIO` inputs and logits handling with the reservation's fixed input and
output bindings. Fixed-state models are capturable: packed position ids live in a persistent buffer
and the reservation's binding layout is part of the graph key, so a graph is only replayed against
the bank and binding set it was recorded with.

The pool allocates capacity-sized gather and output staging buffers at construction, before paged
KV auto-sizing queries available memory. Fallback reservations create exact-row tensor views over
that storage; eligible resident reservations instead view exact intervals of the persistent banks.
This keeps fallback staging inside the model's memory budget and prevents a planned step from
failing later because its fixed-state device buffers could not be allocated.

Fixed slots and paged block tables each maintain a preallocated flat request index. Ownership
publication updates these indexes without allocation, while planning resolves every resident and
selected row in O(1)-average lookup time. The composite request/paged/fixed consistency sweep is
therefore linear in resident and scheduled request counts rather than quadratic; this claim does
not cover unrelated queue ordering or bulk-removal compaction.

## Prefill, decode, and mixed batches

The engine uses the same transaction flow for prefill and decoding.

### Prefill

A prefill contributes as many pending prompt tokens as the remaining global
budget allows, bounded by the model-configured `search.chunk_size` when present. A prompt can
therefore span several committed steps even when `search.chunk_size` is absent. Chunking is
model/Engine configuration, not per-Request policy: a static-batching Engine cannot resume a
half-written prompt, so `Engine::CreateDependencies` rejects a chunking model when it builds the
static dependencies, and `StaticBatchScheduler::AddRequest` independently rejects a chunking Request
at admission. The second check is what protects an Engine assembled from injected dependencies,
which never runs the first.

Admitting a new prefill still reserves blocks for its whole prompt. Only the
executed contribution advances committed slots. This prevents another request
from taking the capacity needed to finish an admitted partial prefill.

**Zero-row intermediate prefill logits (`model.decoder.allow_zero_selected_logits`).**
`model.decoder.allow_zero_selected_logits` defaults to `false` (and is always
cleared to `false` on projected MTP heads). Dynamic ONNX dimensions on
`model.decoder.inputs.logits_indices` (`[num_selected]`) and `logits`
(`[num_selected, vocab_size]`) do not by themselves prove that an exported graph
and its target execution provider support a zero-row LM head: downstream gather,
normalization, matmul, or EP lowering paths can reject zero-sized tensors or
alter side-effecting state updates. When explicitly set to `true`,
`VarlenDecoderIO` binds zero rows on `logits_indices` — skipping the vocabulary
projection while still updating KV and fixed states — only when all of the
following hold:

- The decoder graph uses selected logits (`model.decoder.inputs.logits_indices`)
  with a dynamic 1D `logits_indices` shape and a dynamic 2D `logits` row
  dimension.
- The step executes eagerly (not CUDA graph capture/replay) with CPU model
  inputs (`DeviceType::CPU`).
- The batch contains a single non-speculative request running an incomplete
  prefill chunk (`is_prefill`, `draft_token_count == 0`, and `!IsChunkComplete()`).
  Final prefill chunks, decode steps, and multi-request/mixed batches still
  project selected logits normally.

Before enabling `allow_zero_selected_logits` in a model package, packagers
should run a multi-chunk prefill on the target execution provider(s) with the
flag set to `false` and `true` and verify that both the final prefill chunk's
logits and the resulting committed KV and fixed/recurrent state match without
shape or kernel errors.

### Decode

An active request normally contributes one token: the token sampled by its previous committed step.

### Mixed batch

The scheduler can place prefill and decode requests in the same model invocation if cache and batch capacity allow it. `VarlenDecoderIO` packs their different query lengths without padding.

Mixed batches are not eligible for the CUDA graph path, which requires every request in the step to contribute the same token count, but they remain valid eager executions.

## Batched sampling

Continuous batching requires each request to retain independent search behavior, but the GPU sampling work can still be batched.

The scheduler owns a reusable `BatchedSampler`. Each request owns its persistent `BatchedSamplerState`, so request-specific random streams survive changes in batch order and membership.

Sampler state is prepared as part of scheduler admission rather than being installed incrementally
on the Request. CUDA sampler-index acquisition is likewise failure-atomic: free-list capacity is
reserved before an index is published, initialization failure leaves the pool unchanged, and a
failure constructing the owning state wrapper releases the acquired index without allocation.

`ScheduledRequests` resolves each request's sampling configuration, groups compatible work inside the sampler, and submits the logits rows together. The implementation can handle heterogeneous request parameters without turning the requests into one shared `Search`.

If batched sampling or transactional sampler checkpoints are unsupported on the active device or search implementation, the code falls back to per-request sampling while preserving the same engine transaction boundary. A per-turn seed is rejected at admission when a device batched sampler exists but cannot checkpoint and restore its RNG state; a host-only path with no batched sampler remains supported.

Logits processing remains per request. Minimum length, repetition penalty, no-repeat n-gram processing, EOS handling, maximum length, and sequence ownership continue to use each request's own state.

Sampled deterministic-draft verification is sequential and therefore consumes the Request's host
RNG once per evaluated target row. On CUDA, the already selected tokens can still use Search's
externally bound token slot for batched commit, but that staging operation does not consume or
advance the scheduler-owned batched-sampler state.

## CUDA graph capture

CUDA graph capture is an optimization for stable decode shapes.

A dynamic step is graph-capture eligible only when every selected request:

- Is past prefill.
- Contributes the same number of tokens as every other request in the step.
- Reads one committed token, plus its drafts on a verify step: a row reading several guidance
  fast-forward tokens needs one logits row, not one per token.

That second condition is what a single captured graph can describe: one token per request for plain
decode, or `1 + drafts` for a speculative verify step whose requests all carry the same draft width.
A step that mixes widths runs eagerly.

### Graph identity

Each distinct decode shape gets its own annotation id, keyed on:

| Key component | Why a captured graph depends on it |
|---|---|
| Batch size | Packed tensor shapes and per-row launch dimensions |
| Tokens per request | Packed row count, and the query bound reported through `attention_metadata` |
| Block-table width bucket | Block-table tensor shape and the attention launch configuration |
| Fixed-state binding layout | The device addresses HybridDecoderIO binds for fixed decoder state |

The cache planner buckets block-table columns to powers of two, with a minimum bucket width of eight
columns, so a run producing steadily longer sequences settles on a handful of widths instead of a
new one per appended block. A cache can only ever offer `{8, 16, 32, ...}` below its configured
maximum plus that maximum, which is what makes the bucket exponent an injective name for a width.

`FixedStateReservation::BindingLayoutKey()` supplies the last component. A contiguous all-resident
cohort binds a persistent bank directly at a slot offset, and the active bank flips on every commit,
so the bound device pointer alternates between two addresses; the key reports which one, together
with whether the compact `state_update` outputs are part of the binding set. Staged bindings always
view pool-lifetime buffers and share one key, and a model with no fixed state reports zero.

Ids come from a process-wide counter and are never recycled. ORT stores captured graphs on the
session, and the public API allows two Engines over one Model, so an id space that restarted per
decoder would let the second Engine replay the first Engine's graph against its own buffers.
`SimpleDecoder`'s destructor releases every id it was handed before its persistent buffers are
freed, so a destroyed Engine leaves no graph pointing at released memory.

### Budget and fallback

At most 64 shapes are captured per decoder. A shape past that budget runs eagerly rather than
growing capture memory without bound. A step also runs eagerly when it does not fit the persistent
buffers, which are sized for the configured maximum batch and for one token plus the largest draft
width the cache can roll back. Prefill and mixed-token steps use graph id `-1`, which tells the CUDA
execution provider to run eagerly.

Because these buffers are allocated after the cache has chosen its block count, the Engine subtracts
their bytes from the automatic free-memory budget before the paged cache is sized. An explicit
`engine.dynamic_batching.num_blocks` is left alone: pinning the pool means owning that budget.

Before allocation or byte reservation, the shared graph-buffer planner rejects zero or
overflowing packed batch-row counts before applying the scheduled-token cap, and rejects
position-plane products exceeding `int64_t` tensor dimensions after applying the cap.
These checks protect both sizing paths and do not change graph capture behavior for valid
configurations.

### Buffers and lifetime

Graph buffers are allocated once at configured limits and reshaped as static views, so their device
addresses stay fixed while their shapes track the current step. That covers `input_ids`,
`cumulative_sequence_lengths`, `past_sequence_lengths`, packed `position_ids` in either geometry,
`logits`, and the optional hidden-state and auxiliary hidden-state tensors. Stable device addresses
are what allow ONNX Runtime to replay the captured graph.

### Cost

The provider warms up a new shape eagerly before capturing it, so a new shape pays a one-time
capture stall before it starts replaying. A workload that keeps producing new shapes therefore pays
that stall repeatedly, and the persistent buffers are a fixed memory cost whether or not any step is
ever captured.

### Diagnostics

`SetLogBool("graph_capture", true)` reports each newly assigned annotation id and each change of
eager-fallback reason, including budget exhaustion and steps that exceed the persistent buffers.
Steady state repeats neither, so a healthy run goes quiet after warmup.

An Engine-hosted DFlash 2 or DSpark block drafter consumes the packed auxiliary hidden-state tensor
named by `model.dflash2.main_aux_hidden_states` or `model.dspark.main_aux_hidden_states`.
`model.dspark` is a configuration alias for the shared DFlash 2 runtime, and both sections cannot
appear in one configuration. DFlash 2 uses `block_size - 1` draft rows because its first row is an
anchor; DSpark predicts from all `block_size` rows.

For a single Engine request whose next proposal may use every configured draft token, adaptive
drafting cuts the proposal to one of three widths by the drafter's per-step confidence and the
measured cost of each verification width: two, four, or seven of seven drafts, or three, seven,
or fifteen of fifteen drafts (four-, eight-, and sixteen-row verification; on H200 eight rows cost
about 1.3 ms less per round than sixteen). DFlash 2 additionally requires `selector_top_k >= 8`.
Greedy requests adapt both geometries. Sampled requests adapt fifteen-draft blocks of the default
`sampled_proposal: "lattice"`. Their width comes from the confidences along the lattice's greedy walk
and is fixed before any candidate is sampled. A width that read the sampled path would keep a draft
depending on its own value and bias the verified distribution. Other sampled requests (including
`"greedy_path"`), requests limited to fewer drafts, and batches keep the full-width proposal.
The Engine opts each proposal in explicitly, so other block-drafter hosts, such as the
Nemotron Bolt and Qwen3.8 graph executors, always receive all of their drafts. The corresponding
target verification buckets can reuse CUDA graphs. Set `ORTGENAI_DFLASH2_ADAPTIVE_DRAFT=0` or
`ORTGENAI_DSPARK_ADAPTIVE_DRAFT=0` before process startup to disable the respective controller, or
`ORTGENAI_DFLASH2_ADAPTIVE_SAMPLED_DRAFT=0` to keep sampled requests at full width. DFlash 2
confidence calibration uses exponent 1.25 below 16K context and 1.0 at or above 16K;
`ORTGENAI_DFLASH2_ADAPTIVE_GAMMA` overrides the exponent at every context length, and
`ORTGENAI_DFLASH2_ADAPTIVE_SAMPLED_GAMMA` overrides it for sampled requests. If the override cannot
be read, DFlash 2 uses the default exponents and attempts to emit one warning per process when
warning logging is enabled. The Engine whose adaptive proposal observed the failure logs it at the
end of `Engine::Run`, after the step's events are published to the caller's buffer, so log callbacks
never run inside a proposal or its step error handlers. If the caller's buffer cannot hold all of
the step's events, the warning waits for the later `Run` that drains the last queued event. While
the callback runs, a `Run` on the Engine that is logging the warning is rejected. The guard is per
Engine, so the callback can still run a different Engine. Callback log streams are isolated per
thread, but callbacks can run concurrently on different Engine threads. Synchronize any shared state
used by the callback, and configure logging before starting those threads. DFlash 2 keeps separate
online verification costs for each width below and at or above 16K, using the same context length as
confidence calibration: processed tokens plus the anchor, before any drafted rows. Unseen widths use
the priors, scaled only by a measured width in the same context class. A timing sample covers an
untruncated, single-request adaptive verification and its next adaptive proposal after the target
step commits. The Engine excludes budget-truncated tails, steps crossing 16K and the eager warmup
and capture runs for each target or drafter CUDA graph ID, which would otherwise price their width
out for good. Backend prewarm calls do not record Engine timing samples. DSpark keeps its existing
context-independent calibration and shared per-width cost estimates. Batched partial steps do not
gain adaptive-bucket graph eligibility merely because the model enables it. The Engine's
`dflash2_adaptive_width_{2,3,4,7,15}` counters count published DFlash 2 choices, separately from
timing samples.

Concurrent requests can bound their speculation with `model.dflash2.max_drafting_requests` and
`model.dflash2.max_verify_rows` (0, the default, means no limit; the environment variables
`ORTGENAI_DFLASH2_MAX_DRAFTING_REQUESTS` and `ORTGENAI_DFLASH2_MAX_VERIFY_ROWS` override them). A
step with more decoding requests than `max_drafting_requests` drafts nothing, and otherwise each
request drafts at most `max_verify_rows / requests - 1` tokens. That keeps a step's target
projections in the short-row GEMV range rather than a full GEMM. The capped verification width is
the steady width of its batch size, so it is graph-captured. The Engine applies the limits when it
drafts, for the requests of the step that just finished, and the scheduler applies them again to the
batch it selects for the next step, before it assigns the token budget and reserves cache blocks.
Those batches can differ: a request deferred for capacity keeps its proposal while another one
drafts alone. The scheduler then cuts each proposal to the cap of the new batch (a chain to its first
tokens, a tree to its shallowest nodes) and offers the freed tokens to prompt chunks. The limits only
remove drafts and never defer a request. Every decoding request verifies its anchor row, so a step
with more than `max_verify_rows` decoding requests runs one row per request and exceeds
`max_verify_rows` by those rows alone. Both limits also bound draft trees
(`tree_budget > 0`): a tree request verifies at most `max_verify_rows / requests - 1` nodes, where
it would otherwise verify its full tree. Muse Glimmer DFlash 2 trees on H200 at 2 / 4 / 8 / 16
requests: 590 / 762 / 1,049 / 1,573 tok/s with the limits, 553 / 723 / 859 / 895 without. The drafter still ingests every
request's context while no request drafts. With `model.dflash2.context_only_steps` (environment
override `ORTGENAI_DFLASH2_CONTEXT_ONLY_STEPS`), such a step runs the drafter on the context rows
alone. Without it, the step borrows one request's 16-row query block, whose output it then drops.
A context-only step's block-row path (attention output, MLP, head, selector) runs on zero rows, so
the drafter graph's ops must accept zero block rows. ONNX Runtime's `VarlenCausalConvWithState`
does so from the empty-batch change onward. Graphs with a `q_row_map` or `anchor_row_index` input,
and fixed single-request drafters, keep the borrowed block.

A drafting request costs a whole query block however few of its drafts the step verifies. So a
draft limit of one token per request loses to no drafting once context-only steps are available.
On H200 with Muse Glimmer (conversation, structured-output and prose prompts, `max_verify_rows` 16):
- 6 requests: 755 tok/s with one draft each, 818 without drafting.
- 8 requests: 956 vs. 1,051.

The builder therefore writes `max_drafting_requests: 5` with `context_only_steps: true`.

A drafter that steps aside still costs its context-only pass, so that drafting can resume when requests
finish. Steady decoding on H200 (ONNX Runtime main, `max_drafting_requests` 5), for one Muse Glimmer
package with and without its drafter, as the mean of four pairs of runs on a GPU without other processes:

| Decoding requests | With the drafter | Without | Remaining cost (range of the pairs) |
|---:|---:|---:|---:|
| 6 | 6.13 ms, 980 tok/s | 5.81 ms, 1,034 tok/s | 0.32 ms (0.26 to 0.38), 5% of the step |
| 8 | 6.29 ms, 1,273 tok/s | 5.96 ms, 1,342 tok/s | 0.32 ms (0.26 to 0.40), 5% |
| 16 | 7.65 ms, 2,097 tok/s | 7.15 ms, 2,239 tok/s | 0.50 ms (0.40 to 0.60), 7% |

Most of it is the drafter graph, which projects the auxiliary hidden states and runs the K/V projection
and an attention kernel in each drafter layer. The rest is the second graph launch and the copy of the
context rows. A deployment that always serves more than
`max_drafting_requests` requests avoids the whole cost with an empty `model.dflash2.filename` in
`genai_config.json` or in a config overlay (a runtime profile cannot set an empty one). The step then
takes as long as with a package built without a drafter.

Target decode steps bind that auxiliary output through persistent graph buffers and remain eligible
for CUDA graph capture, including the uniform-width verify steps a block drafter produces; only
prefill stays eager. Engine
construction validates the output's rank, element type, and static width against the drafter input.
It also validates the drafter's lattice outputs and every paged-cache input/output, including the
page size, before allocating cache resources. The drafter run is synchronous because its packed
inputs and outputs are owned by one proposal call, so its run options cannot disable
execution-provider synchronization.

The direct drafter session captures uniform shapes with stable proposal buffers, including
batches containing a request restored from a DFlash2 prefix checkpoint. Graph replay requires
a CUDA plugin EP version `v0.2.0` or later, which includes the per-session device-arena fix in
[microsoft/onnxruntime#32807](https://github.com/microsoft/onnxruntime/pull/32807).
Older plugin EPs share an arena across target and drafter sessions, allowing
one session to overwrite memory retained by another's captured graph. GenAI cannot detect
this at runtime: bad or missing drafts, reduced target accuracy, or a hang can result.
No graphs are discarded on cached admission.
On ORT builds without per-graph release, graph captures retired by buffer growth still live
until their session is destroyed.
See [prefix-cache validation](prefix-cache-validation.md#snapshot-tier-validation)
for real-model graph-restore regression instructions.

If this optional post-commit drafter run fails, the Engine discards any partial proposal
and still publishes the already committed target events.
A recoverable failure also makes the drafter forget every request it is currently tracking,
because the step whose rows it failed to ingest leaves its cached context no longer contiguous with
the target. Those in-flight requests finish without block drafts while requests admitted afterwards
still get them, and the retry budget is therefore spent on real drafter failures: three consecutive
failures disable the drafter for the Engine, and a proposal contract violation disables it at once.
`dflash2_failures` and `dflash2_disables` report those events.

Greedy turns draft the greedy lattice path. How sampled turns draft is set by
`model.dflash2.sampled_proposal`; every mode preserves the target distribution and they differ only
in how many drafts the target accepts.

| Value | Proposal | Verification |
|---|---|---|
| `lattice` (default) | A path sampled through the lattice: each slot draws from the edge-score row its predecessor's draw selects, tempered and truncated with the turn's own temperature, top-k and top-p. | $\min(1, p(x) / q(x))$, residual on rejection. |
| `greedy_path` | The same greedy lattice path a greedy turn drafts. | Sample the target row and accept while it matches the draft. |
| `independent` | Each slot samples independently from its own sparse top-k distribution. | $\min(1, p(x) / q(x))$, residual on rejection. |
| `none` | Sampled turns do not draft. | - |

Sampled-only draft verification computes target top-k scores without a separate argmax
or its host readback. Mixed batches still compute argmax when a greedy turn has drafts.

With `none`, a request joins on its position-zero step only when the current turn is greedy; with
any other mode, a sampled turn also joins, provided its top-k is positive (draft validation rejects
top-p-only sampled turns). If an ineligible first turn executes that step, eligibility is not reconsidered during the same residency
and the request decodes without block drafts until rewind or close. Once a request has joined,
later sampled turns continue feeding their committed context into its cache without requesting
drafts, so a subsequent greedy turn can resume drafting without a cache hole. These ingest-only
steps still execute the drafter session to preserve that continuity.

`independent_sampling: true` is the older spelling of `sampled_proposal: "independent"`. A
section that sets both keys must agree (`independent_sampling` is true exactly when
`sampled_proposal` is `"independent"`); otherwise the config is rejected, whatever the key order.
That mode's proposal defaults to temperature `0.1`, top-p `0.95`, and min-p `0.3`; override them with
`sampling_temperature`, `sampling_top_p`, and `sampling_min_p` in the same section. Min-p
truncates only the proposal distribution; verification continues to use the target model's
canonical distribution for the current turn. `lattice` ignores these three settings and uses the
turn's policy, so $q$ approximates $p$ wherever the drafter is calibrated.

A windowed block drafter (DFlash 2) owns a fixed ring of cache blocks per maximum batch row, so its
pool is sized for `max_batch_size` rings and its footprint is independent of context length. With
automatic sizing, that pool is allocated before the target measures free memory. When `num_blocks`
is explicit, its fixed footprint is instead validated and deducted from the byte budget represented
by that baseline target block count before either cache pool is allocated.
A windowed DFlash 2 model with hybrid target prefix caching reserves one
additional ring per retained snapshot, independent of context length.
`engine.dynamic_batching.dflash2_max_snapshots` (default `1`, with `0` disabling
draft snapshots) caps only DFlash snapshots. The configured VRAM, RAM, and disk
byte budgets take effect first, and can reduce that count to zero. An optional
`max_snapshots` applies a further shared count cap without changing any
component-specific limit.

VRAM snapshots reserve only the whole rings that fit their VRAM byte budget and
the shared target-cache budget, while preserving at least one target paged
block. RAM and disk snapshots do not reduce target cache capacity. CUDA RAM
snapshots use pinned host storage; capture downloads selected ring blocks and
restore uploads them into a request's active ring. CPU execution uses ordinary
RAM or disk storage. These transfers add capture and prefix-hit latency, not
per-token transfers during steady-state decoding.

Readers lease immutable snapshots through admission; replacement cannot move or
overwrite an in-flight adopter, and leased bytes remain charged to their tier.
A lease keeps storage alive after the drafter or Engine manager is destroyed.
Compatible storage is reused only after the previous snapshot's last lease
ends. Allocation failure leaves target-only prefix reuse available. Without a
matching draft snapshot, the target prefix still hits, but DFlash cannot draft immediately.
It can ingest newly executed target tokens into a fresh windowed ring and resume
drafting only after those tokens fill the required context window; a short
request can remain target-only throughout. The skipped prefix is not rebuilt.
A full-attention block
drafter (DFlash 2 or DSpark) instead mirrors the target pool: its bytes per target block and its fixed
query-spill bytes are charged against the same budget before target capacity is selected, using the
cache element type reported by the graph. That trade is explicit -- a DSpark drafter with the same
layer geometry as the target roughly halves the target's paged-cache capacity for the same GPU
memory budget, and it attends the whole resident sequence on every step rather than a window.

Both pools are only sufficient while at most `max_batch_size` requests are tracked. A request denied
cache blocks at its join point is skipped until rewind or close and decodes without block drafts;
the drafter keeps serving requests that already hold blocks. This makes `max_batch_size` the
drafter's service-capacity limit across both active and idle long-lived requests, not merely the
per-step scheduler limit. `dflash2_admission_misses` reports requests denied cache blocks because
that capacity was occupied. A tracked request remains part of this capacity while a sampled turn is
ingest-only, because retaining its cache is what lets a later greedy turn resume drafting.
Rewind releases any tracked DFlash/DSpark state, including its cache blocks. On replay, a request
that was previously sampled or admission-denied can try to join again if its new position-zero
step is draft-eligible and capacity is available. A nonzero-position hit also joins a windowed
DFlash 2 drafter immediately when its exact target boundary still has a draft checkpoint and a
free ring. Without a matching checkpoint, an eligible windowed drafter can claim a free ring but
must ingest a full required context window of newly executed target tokens before proposing
drafts. Full-attention DSpark cannot join at a nonzero position without its prior context.
Rewind therefore does not guarantee renewed drafting.

## Backpressure and fairness

Continuous batching does not mean every pending request runs on every step.

Backpressure can come from:

- Maximum batch size.
- Maximum scheduled tokens.
- Free paged-cache blocks.
- Per-request block growth.
- Graph-capture block-table width limits.

The current ordering policy is:

1. Consider decodes first, preserving their resident order.
2. Consider prefills afterward, preserving resident order and then scheduler-pool order.
3. Give every feasible selected row one token, then decode rows their drafts.
4. Share the remaining tokens among selected prefills in selection order. In a step with a
   fast-forward catch-up row, prefills and catch-up rows share them instead, the one that has
   waited longest since its turn started or it was last served first.

Requests skipped because of token, row, or temporary cache capacity remain pending for a later step. Selection does not rotate or promote waiting prefills, so sustained decode demand can keep a prefill from being selected. In a step without a catch-up row, prompts take spare tokens in selection order: each reads one token per step until the prompts selected before it finish their prefill, so earlier prompts reach their first token sooner. Beside a catch-up row, a chunk-work row is served before every row that was served or started a turn after it last was, so neither new prompts nor fast-forward work can keep it waiting.

The optional policy below adds committed-step aging and selective KV reclamation. Without the
explicit opt-in, the ordering and capacity-deferral behavior above remain unchanged.

If no request can run because of temporary capacity, `RunDynamic()` reports `CapacityDeferred` instead of returning `nullptr`. Returning `nullptr` would incorrectly tell the caller that no work remains.

## Recompute preemption

Prefer the opt-in, versioned **experimental runtime construction options** below. Only `Default`
(existing ordering and wait-only capacity behavior) and `AgeBasedRecovery` (committed-service aging
and bounded recompute reclamation) are implemented. The no-options Engine constructor is unchanged:
it inherits the resolved legacy configuration and remains wait-only unless that configuration opts in.

The existing permanent compatibility inputs remain supported in `engine.dynamic_batching`, either
in the base configuration or a runtime-profile overlay:

| Field | Default | Meaning |
| --- | --- | --- |
| `enable_recompute_preemption` | `false` | Enable committed-step aging and recompute preemption |
| `max_preemptions_per_step` | `1` | Compatibility default for shared `recompute_limits.max_victims_per_step` |
| `min_decode_steps_before_preemption` | `8` | Compatibility default for the age policy's decode quantum |

Both numeric limits must be positive integers representable by the configuration parser. Actual
victim count is also bounded by resident count. These fields are construction-time policy, not
mutable per-Request or per-Turn settings.

### Policy selection and compatibility

`OgaExperimentalEngineOptions::Create(1)` / `ExperimentalEngineOptions(version=1)` explicitly opts
into experimental contract revision **1**. The opaque C handle, experimental names, explicit revision,
and separate creation entry point form the experimental boundary; no new model/profile JSON keys
are introduced. This runtime API may evolve incompatibly or be retired in a future release.
Unsupported revisions fail explicitly rather than being silently reinterpreted. Callers must
check compatibility when updating the library. This does **not** make permanent `genai_config`
keys removable or repurposable, including the three legacy fields above. They retain their defaults,
numeric validation and age-policy meaning; no deprecation or removal of those keys is introduced.

The option groups have independent responsibilities:

| Runtime setter | Default | Responsibility |
| --- | --- | --- |
| `SetPolicy` / `set_policy` | Inherit resolved legacy flag; otherwise `Default` | Choose one construction-time policy |
| `SetRecomputeLimits` / `set_recompute_limits` | `max_victims_per_step = 1`, or legacy value | Shared recompute-planning victim cap, not an age quantum |
| `SetAgeBasedRecovery` / `set_age_based_recovery` | `min_decode_steps_before_preemption = 8`, or legacy value | Age-specific service quantum and existing global-stall exception |

Both runtime numeric values must be positive and fit `size_t`; actual victims remain bounded by
resident count. If the victim cap cannot free enough capacity, no victims are released and admission
waits. The cap does not change policy ordering. Future policies need their own tuning group rather
than inheriting the age quantum.

Resolution is model configuration, then the selected runtime profile, then runtime options. A
profile's explicit `false` overrides base `true`. An unset runtime policy inherits the effective
legacy flag: `false` maps to `Default`, `true` permanently maps to `AgeBasedRecovery`. An explicit
runtime selection must agree with an explicitly configured effective legacy flag, including
explicit `false`; an omitted/default `false` is not a contradictory selection and permits runtime
`AgeBasedRecovery`. Profile numeric overrides alone do not turn an omitted flag into an explicit
selection. Runtime numeric setters override the corresponding resolved legacy defaults.

Runtime tuning groups are rejected for effective `Default`, even when set to their usual defaults;
they are never silently ignored. In contrast, existing legacy numbers remain validated but inactive
when legacy selection is false, preserving old configuration behavior. Unknown policies, including
unimplemented `ForegroundFirst`, and unsupported model/cache/backend combinations fail explicitly
without fallback. A policy cannot be changed on a running Engine.

```cpp
auto options = OgaExperimentalEngineOptions::Create(1);
options->SetPolicy(OgaExperimentalEnginePolicy_AgeBasedRecovery);
options->SetRecomputeLimits(1);
options->SetAgeBasedRecovery(8);
auto engine = OgaEngine::Create(*model, *options);
auto capabilities = engine->GetCapabilities();
auto effective_policy = capabilities->ExperimentalPolicy();
bool supported = capabilities->SupportsExperimentalPolicy(OgaExperimentalEnginePolicy_AgeBasedRecovery);
```

```python
options = og.ExperimentalEngineOptions(version=1)
options.set_policy(og.ExperimentalEnginePolicy.AGE_BASED_RECOVERY)
options.set_recompute_limits(max_victims_per_step=1)
options.set_age_based_recovery(min_decode_steps_before_preemption=8)
engine = og.Engine(model, experimental_options=options)
capabilities = engine.get_capabilities()
effective_policy = capabilities.experimental_policy
supported = capabilities.supports_experimental_policy(og.ExperimentalEnginePolicy.AGE_BASED_RECOVERY)
```

The C equivalents are `OgaCreateExperimentalEngineOptions`, the
`OgaExperimentalEngineOptionsSet*` setters, and `OgaCreateEngineWithExperimentalOptions`.
Creation copies the resolved values; changing or destroying options does not change existing
Engines or the shared Model defaults. Capability snapshots report the effective policy (including
legacy selection) and supported policies for that Engine's actual model, backend and cache.
`Default` is always supported; `AgeBasedRecovery` is reported only for the supported dense paged
subset below. These are structural capabilities, not production qualification or current capacity.
Manual speculative proposals report zero supported draft tokens and are rejected under
`AgeBasedRecovery`, including when the legacy enable flag was omitted.

### Policy scope and host integration

This is **age-based capacity recovery, not host-designated foreground handoff**. Committed service
age orders waiting work; a fresh interactive request does not automatically outrank an older
background or suspended request. There are no foreground/background tiers, equal-tier residency
rules, per-invocation deadlines, replacement identities, or mutable Request importance controls.
The construction options and compatibility fields above select this Engine-wide policy, not application urgency.

Preemption is cooperative between complete execution steps; it never interrupts an in-flight
model call. An unfinished resident still in initial prefill or cache replay is not an eligible
victim, even at a chunk boundary. Chunk and query-token budgets bound work per step but do not
provide an interactive latency bound or let a new arrival interrupt lower-priority replay.
Admission plans retained history and the current execution step, not a foreground output-growth
entitlement or the entire requested output ceiling.

Hosts should cancel superseded or expired work through the Engine owner using its current Turn ID,
rather than preserve obsolete work for replay. Cancellation also completes a suspended Turn and
queues its terminal event without requiring another model token. Suspension itself is not a finish
reason; a still-valid suspended Turn resumes automatically, whereas an evicted completed session
remains logically complete until a later `BeginTurn`.

A foreground policy and its host integration require a separate runtime contract for importance,
deadline/replacement handling, interruption of lower-tier prefill/replay, bounded growth and
buffering, and consumer backpressure. This opt-in does not supply that contract or make a general
starvation guarantee. Support for hybrid/windowed reconstruction and hosted auxiliary decoders
also remains outside the supported subset below; paged-KV reclamation alone does not qualify those
other state components for eviction.

### Supported state

This version supports full-attention paged KV and its shared prefix-cache references. Engine
construction rejects opt-in with fixed convolution/recurrent state, sliding-window or model-managed
state, hosted MTP/DFlash/DSpark, or n-gram speculative configuration. Manual draft proposals are
also rejected. Static or injected non-reclaiming cache managers reject opt-in rather than ignoring
it. Target graph-capture buffers remain part of automatic memory sizing but are not auxiliary
decoder state and do not disable preemption. Those unsupported layouts retain their existing
behavior when the feature is disabled.

Native Bolt and Qwen4 graph reject an enabled legacy preemption setting during model loading,
before dynamic-batching settings are normalized to model-managed caches. An omitted or explicitly
disabled setting retains the existing native behavior; runtime `AgeBasedRecovery` is unsupported.

### Plan, validate, then publish

The scheduler first builds the normal feasible plan. For omitted work, it probes that exact
beneficiary first without releasing anything. If ordering alone could run it, no KV is discarded.
Otherwise it tries a bounded, deterministic victim set: idle Turn-complete residents first, then
the most recently serviced eligible residents, breaking ties by latest residency order.
If that preferred set cannot help, each eligible resident is tried as the first victim, growing
the set in cyclic policy order up to `max_preemptions_per_step`. This tries every eligible singleton
and retains cumulative shared-owner sets rather than discarding an individually ineffective owner.
Per beneficiary, release probes are bounded by eligible resident count times the smaller of that
count and the victim limit; the search does not enumerate all subsets.
Active victims must have earned their decode quantum and must not still be rebuilding KV. If
the entire batch is stalled, one committed generated token since admission is sufficient to permit
a suspension before the full quantum rather than requiring KV progress to earn eligibility.

`CacheManager::PlanStepAfterReleasing()` dry-runs the current resource planner. It subtracts the
proposed residency and reference counts without mutating physical ownership. A shared block is
newly available only when all Request references disappear; a remaining prefix-cache reference
makes it reclaimable, not immediately free. Adopted retained blocks are charged once and cannot
also fund private suffix growth. The exact beneficiary must fit after the proposed releases, and
unrelated new admissions are not added to that probe. An insufficient victim set is discarded
without releasing any KV.

Every fallible planning, layout, and release-validation operation runs before suspension
publication. `CommitPreemption()` reuses the validated rewind-release primitives to publish cache
release and the Request replay boundary without allocation or device work. Shared owners and
indexed prefix identities remain intact. Search, RNG, Turn counters and logical tokens are not
rewound or replaced. The physical cursor alone returns to zero.

`PlanStep()` publishes that suspension boundary before returning to the Engine. It is not a
read-only planning API: a later model-step rollback preserves these committed suspensions.

The selected beneficiary's admission preference survives an execution abort until it commits cache progress
or its Turn is canceled, closed, or replaced. This avoids immediately returning reclaimed capacity
to the victim on the caller's next `Run()`. This is an internal planner preference, not application
priority, and does not add an execution-capacity retry loop.

A queued image Request whose features are missing is not a decoder-step candidate until encoded,
and encoding cannot release decoder capacity. If its admission probe is capacity-deferred, no
other preparation is ready, and no other work can execute, the same victim policy and release
probe run for that one-token admission alone. Validated suspensions are published, the image
becomes the pending beneficiary, and `PlanStep()` returns its preparation; a later step admits it.
While an earlier beneficiary remains pending, no further image reclamation occurs. Runnable text
work still takes priority over image preparation, as described under media inputs.

### Replay and observable behavior

Replay follows the existing chunk and global query-token budgets. Intermediate chunks do not
sample, emit tokens, advance guidance/stop matching, or count as generated output. The final chunk
consumes the previously sampled pending token and samples its successor. Prefix adoption during
the same Turn does not count the replayed history as a second cached prompt. Rollback restores
staged prefix adoption and leaves all service/fairness counters unchanged.

`Request::PreemptionCount()` counts published suspensions. `RecomputedTokenCount()` counts only
discarded KV tokens actually re-executed by committed replay steps; cached-prefix adoption does
not count as recomputation. Cancellation and another eviction during a partial rebuild preserve
the outstanding discarded-KV boundary, so repeated committed replay work is counted on each pass.
These internal observations do not change the public event ABI.

The guarantee is identical logical context and preserved sampling state, **not bit-identical
model output**. Replaying former one-token decodes as prefill changes query shape, disables decode
graph capture, and can select different floating-point attention kernels. Provider/model
qualification is still required before production enablement. This mechanism neither swaps KV to
CPU/disk nor shifts context or discards prompt tokens.

### Coverage and measurement

`test/cpp/engine/recompute_preemption_tests.cpp` covers shared-reference planning, bounded replay,
seeded RNG continuity, executed synthetic-graph output, aging, cancellation/continuation/rewind,
idle residency, alternative victim search and its probe bound, preflight allocation failure,
and retryable/execution-capacity aborts.
The disabled `RecomputePreemptionBenchmark` lives alongside the existing prefix-cache and scheduler
microbenchmarks. It measures staggered concurrent serving under a fixed KV budget with production
policy/cache/Search/event code and scripted logits. Model-step latency excludes event-drain-only
calls. CPU host timings and tokens/s from this instrument are not LLM or GPU throughput.

Production foreground claims need a separate comparison on actual supported models/providers with
identical arrival traces, including superseded/expired work and arrivals during prefill or replay.
Measure valid output delivered before expiry, foreground TTFT/inter-token tails, repeated replay
work, useful background progress, and total throughput. Neither replay volume nor device utilization
alone establishes useful interactive progress; the current tests and scripted benchmark do not
qualify a foreground policy or unsupported model layouts.

## Static engine path

The static engine path is intentionally separate.

`StaticBatchScheduler` builds a fixed batch, `StaticCacheManager` allocates one cache configuration for that batch, and `StaticBatchDecoderIO` prepares traditional batched inputs. Individual requests cannot release cache resources until the static batch is complete.

`RunStatic()` performs decode and sampling directly without the dynamic transaction and reservation protocol.

A resident static request queued by `BeginTurn()` returns to `Active` without reallocating the
batch. Static cache rows still cannot be released independently, and an all-turn-complete batch may
be recycled for new work. Static continuation is therefore valid only while the original
single-request batch remains resident. The per-turn generated-token budget and the resolved scalar
turn policy both apply on this path, although static execution does not use the dynamic
reservation/checkpoint transaction. Because it cannot stage, roll back, or replay, static admission
rejects stop strings and a per-turn seed before mutating the Request.

`RewindToStartOfTurn()` is supported for a sole resident static Request. It destroys that one-row
contiguous cache allocation, retains the prefix before the named Turn, and lets the next
`BeginTurn()` allocate a fresh static batch and replay that prefix with the new input. Rewind is
rejected when two or more rows remain resident because releasing the shared allocation would also
destroy peers' continuation state. A logically closed peer remains resident until the static batch
recycles and therefore can temporarily keep another completed Request from rewinding.

Close or abandonment logically removes a Request from scheduling and purges its undelivered events.
A closed Request that is already resident in a static batch nevertheless remains part of that
shared physical allocation until the batch is recycled. It is not sampled or returned again, but
its row and cache allocation can remain alive for the lifetime of the batch. The Request's Search,
parameters, host token mirror, and length metadata remain available only to keep that physical row
safe; sampling-only state is released at logical close. When the whole batch is recycled, the Engine
releases the retained state on its owner thread and the closed Request becomes a lightweight
tombstone.

Changes to shared types such as `Request`, `ScheduledRequests`, `ModelExecutor`, or `SimpleDecoder` should be checked against both paths. This document should be updated only where behavior is shared or where the dynamic path changes.

### Enabling prefix caching for another native backend

Native backends share state-description-driven capture/restore, snapshot storage, and
checkpoint publication, not an execution layout.
Qwen and Bolt use the following internal integration contract:

1. Configure snapshot storage and memory limits before clearing or normalizing the public
   `engine.dynamic_batching` section. Keep model-specific capacity and chunk mapping separate.
   Pass the full model configuration to `CreateNativePrefixSnapshotCache` and the batching settings to
   `NativeDeviceMemoryBudget::Configure`. Configure the budget before loading weights/sessions;
   the base Model captures its before-load free-memory baseline. Refresh after native warmup and
   before checkpoint admission, including when prefix caching is disabled.
2. Define safe capture boundaries and the complete resumable state. Include token identity,
   pending predictions, positions, recurrent state, and any speculative-context features, not
   just KV tensors. Register `StateCheckpointDescription` bindings alongside the existing state
   allocations: whole buffers, sequence prefixes (including compressed rows), selected committed
   rows, owned tensor maps, and typed host values. Bind live address/extent getters so restoration
   does not depend on the source allocation surviving. The shared implementation plans packed
   ranges, validates destination compatibility before copying, and performs tier-independent transfers.
3. Use `PrefixCheckpointIndex<Entry>` with entries exposing `Tokens()` and `IsResident()`.
   `Find` returns a borrowed match without creating a lease or refreshing recency. Acquire a
   strong checkpoint reference before restoring; touch storage only after successful adoption.
   Keep identity model-local and preserve the backend's owner scope: Qwen indexes belong to an
   Engine session, while Bolt uses `StateCheckpointCache` at Model scope, shared with Generators.
4. Publish through `TryPublish`: prepare token identity before capture, return an optional entry,
   and use a non-throwing move for final publication. The shared helper reserves index capacity,
   handles optional allocation/spill failures, and prunes/counts stale entries even after refusal.
   `StateCheckpointDescription` discards partially written storage before a transfer exception
   escapes; the caller preserves the backend's synchronization and handoff requirements. Device/restore
   failures must still fail execution; optional caching must not corrupt live state.
5. Restore the backend's full state and perform its required handoff. Separate dense prefill
   restores dynamically sized dense tensors before rebuilding packed decode storage; unified
   prefill restores its already-active packed buffers. Do not retain idle packed buffers as a
   substitute for dense state, and do not infer a new model's layout from tensor names alone.

The shared index/policy and `state-checkpoint-tests.cpp` suites cover identity, lease/recency,
tier/count settings, layouts, typed host state, owned-map recreation, and publication failure cleanup.
A new backend should add focused tests for its boundary rules,
state geometry and restore/handoff, plus native inference parity and cached-token accounting.
The tiny Qwen CUDA fixture exercises real dense ONNX prefill, RAM/disk checkpoint restoration,
compression-boundary handoff and resumed decode through the public native device interface of a
folded package. The fixture independently validates packed target/head state during decode.
Large-model Bolt/Qwen probes remain an additional validation layer.

These are internal helpers, not a new public configuration or automatic support for arbitrary
models. Paged execution retains its separate block identity and scheduling contracts.

### Native Bolt prefix caching

The `nemotron_bolt` CUDA backend supports the single-slot Engine as well as the classic Generator.
It selects greedy tokens internally; sampling, penalties, guidance, per-turn seeds, external prefill
chunking, and multi-slot batching remain unsupported. The Engine applies its normal EOS, stop-string,
and per-turn token limits. A new turn replays the Request's authoritative history, never buffered
speculative tokens from the previous turn. As with other fixed-slot backends, displaced Requests
cannot continue until their history is explicitly replayed in a new Request.

Prefix reuse defaults on when single-slot native memory/snapshot policy is configured, and is
shared by Generators and Engines using the same Model:

```json
{
  "engine": {
    "dynamic_batching": {
      "max_batch_size": 1,
      "max_snapshots": 2,
      "snapshot_cache": {
        "ram_bytes": 2147483648
      }
    }
  }
}
```

For Bolt this configuration selects native memory/snapshot policy, not paged execution. `num_blocks`
is unsupported because the exported target has fixed cache shapes. Fixed-R8 targets consume
eight-token blocks. Dynamic-prefill packages use `search.chunk_size` (4,096 by default) for
large eager target passes and captured R8 for short tails and speculative verification;
one Engine prefill step still processes the complete prompt synchronously.
Both native Bolt and Qwen accept `device_memory_budget_bytes`, configured before model loading,
with an explicit `device_memory_headroom_bytes` allowance (zero is allowed). Fixed model weights,
native state, and warmed graph allocations are charged first; remaining bytes cap retained VRAM
snapshots, including the default device-resident policy. A fixed layout that cannot fit fails rather
than silently shrinking the graph's caches. Checks run after native state warmup and before snapshot
publication. Fixed-state validation also runs when prefix caching is disabled; Bolt warms that state
lazily on its first execution.

Without a byte budget, `gpu_utilization_factor` limits snapshot VRAM to that fraction of remaining
free memory, with the same 0.9 fragmentation allowance as paged caching. A standalone
`device_memory_headroom_bytes` is reserved before applying that fraction. An explicit byte budget
takes precedence over the utilization factor. These are sizing/admission controls, not a hard
allocator quota; profile headroom for lazy execution allocations and avoid concurrent external
allocations while measuring the budget.

The effective VRAM snapshot limit is the smaller of this allowance and an explicit
`snapshot_cache.vram_bytes`. RAM/disk limits remain independent. A reduced allowance demotes or
evicts unleased snapshots; protected checkpoints cannot be invalidated to satisfy a budget.
For example, add `"device_memory_budget_bytes": 68719476736` and
`"device_memory_headroom_bytes": 2147483648` inside `dynamic_batching` for a 64-GiB total allowance
with 2 GiB reserved headroom; choose values that fit the actual model and native state.
Snapshot storage uses the existing `snapshot_cache` VRAM/RAM/disk byte budgets and count limit.
Without an explicit storage policy, at most one device-resident checkpoint is retained.
`prefix_caching: false`, `max_snapshots: 0`, or explicitly zero storage budgets disable reuse.
A windowed DFlash2 drafter is required.

Only the last complete eight-token prompt boundary is published. A hit restores both dense KV heads,
the committed recurrent row, the pending target prediction, and the trailing committed auxiliary
features needed to rebuild the drafter. Prefill passes split at the checkpoint boundary regardless
of chunk size; dynamic passes select recurrent slot 7 and gather only the needed auxiliary rows.
An unaligned tail is recomputed through R8. Changing chunk size can change prefill floating-point
arithmetic; qualify the actual package/runtime rather than assuming bitwise parity with fixed-R8.
The longest exact token-prefix match is used; divergent suffixes are
prefilled normally. Snapshots survive Request close and Generator reset/destruction, but not Model
destruction. Snapshot allocation or spill-publication failures refuse caching without failing
generation; restoration and device errors still fail the operation.
The eight-token alignment is an execution boundary, not a capture frequency: at most one checkpoint
is captured per prefill, and an already-resident exact checkpoint is not republished.

Engine turn usage reports only cached tokens belonging to the current input, not replayed history
from earlier turns. `prefix_cache_stats` reports successful Engine adoptions. The classic Generator
benefits from reuse but does not expose Engine turn-usage accounting.

### Static backends that select their own tokens

A static backend may select and verify tokens internally rather than return logits. It declares planned rows through `ScheduledRequests::BeginBackendStep`, stages owned `BackendRowResult` records, and receives `TokenCommitAck` after the Engine applies EOS, stop strings and turn/session limits. Preparation-only rows produce no token events.

This backend does not support the full-attention paged-KV recompute preemption policy.
The opt-in is rejected before dynamic-batching settings are mapped or cleared for this backend.

Such a backend owns its fixed-state, replay and device-lifetime contracts; it does not inherit dynamic paging or transactional rollback. Capabilities determine supported policies and request limits. Known device failures must be reported before a slot is reset or reused, and an unsafe failure poisons the shared execution context.

See the [backend-specific documentation](../src/python/py/models/docs/qwen4.md#static-backend-that-selects-its-own-tokens) for concrete graph, slot and deployment requirements.

## Experimental low-level public API shape

The language bindings currently expose the same basic low-level loop. Production hosts are expected to wrap this surface or use its replacement rather than expose it as their stable API:

```python
request_options = og.RequestOptions()
request_options.set_max_session_tokens(4096)
request = engine.create_request(options=request_options)
turn_options = og.TurnOptions(request)
turn_options.set_max_generated_tokens(128)
turn_options.set_do_sample(True)
turn_options.set_top_k(40)
turn_options.set_seed(1234)
turn_id = request.begin_turn(initial_tokens, turn_options)

event_buffer = engine.create_event_buffer(8)
while engine.has_pending_requests():
    for event in engine.run(event_buffer):
        if event.flags & og.EngineEventFlags.FAILED:
            if (
                event.request is None
                or event.error_code not in (
                    og.EngineErrorCode.REQUEST_UNSERVICEABLE,
                    og.EngineErrorCode.GUIDANCE_DEAD_END,
                )
            ):
                raise RuntimeError(
                    f"Engine failure: flags={event.flags}, error_code={event.error_code}"
                )
            # This Request cannot make progress, but the Engine and other Requests remain healthy.
            event.request.close()
            continue
        if event.request is None:
            if event.flags & (
                og.EngineEventFlags.CAPACITY_BLOCKED
                | og.EngineEventFlags.RETRYABLE
            ):
                # No progress committed. The Engine remains healthy and pending work can retry.
                continue
            raise RuntimeError(
                f"Engine-level event: flags={event.flags}, error_code={event.error_code}"
            )
        if event.flags & og.EngineEventFlags.TOKEN:
            # event.request is a borrowed identity alias; event.turn_id is Request-local.
            token = event.token
            # Stream or process the token.
        if event.flags & og.EngineEventFlags.TURN_FINISHED:
            reason = event.finish_reason

turn_options.set_max_generated_tokens(64)
turn_id = request.begin_turn(next_turn_tokens, turn_options)

# Repeat engine.run(event_buffer), then close when continuation is no longer needed.
request.close()
```

An event buffer with capacity one provides capacity-one behavior; larger buffers return the
complete transaction output when it fits. A run returning no events can represent committed
partial-prefill progress, so callers
continue while `has_pending_requests()` remains true. Flags are a bitmask, so callers test the
`TOKEN` bit rather than comparing flags for equality; `TOKEN | TURN_FINISHED` can be combined, and
`event.token` is consumed only when `TOKEN` is set. `event.request` is a borrowed alias of the
caller-owned Request handle, while `event.turn_id` identifies the Request-local Turn. A
turn-complete dynamic request remains cache-resident until explicit close, which releases dynamic
cache ownership immediately.

## Keeping this document current

When changing the engine, update the relevant sections of this document in the same pull request.

The document needs review when a change affects any of the following:

- Request states or sequence counters.
- Admission order, fairness, preemption, or prefill chunking.
- Batch planning or packed token layout.
- Cache block accounting, reservation, commit, release, or eviction.
- Paged cache buffer ownership, per-block byte accounting, or input/output aliasing, including the per-token quantized scale caches.
- Model inputs required by paged attention.
- Sampling, logits processing, or random-state ownership.
- Transaction checkpoints, rollback, failure classification, or commit ordering.
- Ready-result behavior or public engine API semantics.
- CUDA graph eligibility or graph shape bucketing.

Prefer describing current behavior directly. If a design is proposed but not implemented, label it clearly as future work or keep it in a separate design document. Remove or revise statements that stop matching the code.

Tests under `test/cpp/engine/` provide focused coverage for scheduler planning, paged-cache resources, per-token scale-cache validation, sizing, and input/output aliasing, request and cache invariants, transaction rollback, fatal failures, and Engine-event draining. When behavior changes, update both the tests and this document so they continue to describe the same contract.
