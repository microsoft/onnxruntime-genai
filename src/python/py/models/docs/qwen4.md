# Qwen3.8 Model Builder Design

Qwen3.8 builders live in the [`builders/qwen4/`](../builders/qwen4/) package. They inherit from the base `Model` infrastructure for graph initialization, node/value creation, initializers, quantization, and serialization.

## Components

- `model.py` coordinates the package and exports the standalone Engram component.
- `text.py` builds the decoder, sparse attention, hidden-state-dependent Engram processing, and hyper connections.
- `mtp.py` builds the one-layer MTP head with the same text-building infrastructure.
- `graph.py` supplies the shared companion builder.
- `embedding.py`, `engram.py`, and `vision.py` build their corresponding components.

Component loaders remain in `loaders/`. Shared standard-ONNX decompositions are registered from `builders/expansions/standard.py`; model-specific graph emission remains in the owning builder.

Non-paged CUDA sparse attention emits Q/K normalization, rotary inputs and the pre-sigmoid output gate directly on `DynamicSparseAttention`, using the fused `output_gate` ABI from ORT #34462. The shared output projection consumes that gated result without a second Sigmoid/Mul. Paged attention and other providers retain their separate output gate. Clean package export does not rewrite legacy attention graphs.

## Index Sharing

Paged MTP graphs declare index-sharing inputs and outputs during initialization. Sparse attention emits the projection-row Gather, index merge, packed indexer, and status output directly. Index sharing is not a separate graph or a conversion pass over a serialized model.

The existing `max_draft_tokens` setting controls the exported draft budget, bounded by the kernel's supported capacity. Main and MTP graphs retain their ordinary cache and state contracts.

## Embeddings and Storage

`Qwen4ExpEngramModel` owns all token hashing and embedding-table lookup for non-paged and paged execution. The decoder always receives `engram_embeddings`; it contains no hash operator, quantized table lookup, or Engram embedding table. The former `Qwen4Engram` decoder helper is removed.

The decoder retains projections, hidden-state-dependent gating, padding masking, convolution, and residual addition because those execute inside the decoder layer. Its small token-history bindings preserve the runtime state interface, and standard-ONNX gathers capture accepted-prefix token history for speculative rollback without duplicating hashing or lookup.

Non-paged decoder token history is an unchanged input/output value using the same binding name, not an `Identity` node. Paged decoding continues to forward the standalone component's `present` history directly. Named hidden-state and companion outputs use their actual producer values rather than added pass-through nodes.

The same standalone lookup pipeline serves both decoder layouts: `NGramHashMapping`, `GatherBlockQuantized`, an optional dtype `Cast`, and the final output `Reshape`. Token IDs and history are rank two, and embeddings are rank three. The Engine invokes this component per request and packs its output rows for the paged decoder; no dense-to-varlen shape adaptation is needed inside either graph. Each exported component owns one external-data file, and only the standalone Engram graph stores the Engram lookup table.

## Configuration and Layout

Operator settings belong in the existing sparse-indexer, PLE, hyper-connection, attention, and quantization dictionaries. Weight packing is selected explicitly for the deployment target, not inferred from the export host. Integer QMoE, NVFP4, and FP8 have distinct layout contracts; see [packing options](../README.md#qmoe-weights-prepacked) and [quantization design](../quantization/QUANTIZATION.md).

For model-specific command-line examples, see [Model-specific Export Options](model-specific-options.md). General architecture and naming guidance remain in [DESIGN.md](../DESIGN.md).

## Sampled DFlash2 proposals

On Qwen3.8-27B with temperature 1.0, top-k 20 and top-p 0.95 (MMLU-Pro, 800 prompts, batch 1),
`lattice` averaged 5.01 tokens per target step against 4.78 for `greedy_path` and 4.66 for
`independent`, and decoded 3.1x faster than `none`.

These measurements motivate the default `sampled_proposal` policy. See the [Engine guide](../../../../../docs/paged_attention_engine.md) for the general proposal and verification contracts.

## UBTree tree verification

A `qwen4_graph` package whose target graph has the int32 `tree_parent_ids` input (wired to every GatedDeltaNet,
CausalConvWithState and QSA PackedSparseAttentionIndexer node) and
whose `model.dflash2` drafter has a `tree_budget` verifies a token tree instead of a chain: the UBTree drafter's
candidate lattice becomes a pruned tree of `tree_budget` nodes (`supertree_width` beams per depth, at most
`verify rows - 1`), the target verifies it in one step (row 0 the pending token, parents in `tree_parent_ids`, row
depth added to the position), the host walks it (greedy: the argmax; sampled: the target's sample, following the
matching child, or with `sampled_proposal` `lattice` a hybrid tree checked by recursive rejection), and the plane copies
the accepted path's captured rows, QSA KV rows and re-pooled index keys into place before it replays the kept state
updates or, for a target with `pending_state_update.*` inputs, leaves them to the next step.
`tools/python/qwen4/build_package.py --tree-budget N` exports such a package from the checkpoints: the exporter
emits the tree inputs and one capture row per verify row, and the package drafts with its DFlash2 drafter.
`tools/python/qwen4_ubtree/build_ubtree_package.py` builds one from a DFlash2 package, optionally with a trained UBTree
drafter; a chain target of an older package is migrated to the same graph (`make_tree_target.py`). The tree operators need ONNX Runtime with tree verification on CausalConvWithState and the QSA PackedSparseAttentionIndexer
([microsoft/onnxruntime#34735](https://github.com/microsoft/onnxruntime/pull/34735)).

- `sampled_proposal` `shared_noise` is the fastest way to sample with a tree. The target picks the token with the largest
  log p + noise, where p is its distribution after temperature, top-k and top-p, and the noise is a standard Gumbel value that
  is a function of the turn, the position and the token (`src/qwen4_plane/qwen4_sample_noise.h`). That is an exact sample of
  p. The drafter ranks its candidates by (log q + `tree_noise_weight` * noise) / `tree_noise_temperature` with the same
  noise, so it foresees part of the draw: UBTree accepts about 4% more tokens per step than with `greedy_path`. With `top_k` from 2
  to 128 and bfloat16 logits the device samples the rows, and the next tree is drafted without the host, as for a greedy turn;
  otherwise the host samples with the same noise. Together that is 7% to 9% more tokens per second on an RTX 5090. The defaults
  (0.5 and 1.1) fit UBTree; a DSpine2 drafter accepts most at 0.7 and 1.4.
- The experimental multi-slot UBTree path on one GPU requires unified folded prefill, GPU-accessible PLE,
  compact state update captures and a stateless KV format. Greedy parity with serial execution is not guaranteed
  across CUDA settings and quantization variants. DSpine2 and staged PLE still require one slot. A drafter that reads the KV
  cache of the target works with several slots when its graph has the int32 input `target_kv_base` (`[batch_size]`): the row
  of the cache where the first KV head of a request begins.
  Tree verification needs a `sampled_proposal` other than
  `none` (sampled turns draft their tree from the features prefill saves for the proposal), and does not support KV
  hot-cache streaming: the builders set `ep.cuda.dsa_kv_hot_cache_tokens` to `0`. `build_ubtree_package.py` also leaves
  target variants that only verify chains (`model*.onnx`, `target/model_s*.onnx`) out of the package and points the
  profiles that named them, or another drafter file, at the graphs of the package.
- `--tree-budget` lies in 2..7: the folded `SpeculativePrefixCommit` serves 3..8 verify rows (`head_rows`, equal to the
  capture rows). Without `--lm-head-bits` the trained drafter uses the source DFlash-2 drafter's
  INT4 LM head when it has one, otherwise the target's INT8 head. QSA key norms and rotary tables may be float32,
  float16 or bfloat16 (written as float32), and every indexer must use the same epsilon and tables; the index caches must
  be float32, as an fp32 precision profile of `build_package.py` exports them (for example `fp32_int8kv_v2`).
- `build_ubtree_package.py` refuses a source target with fused `GatedDeltaNetMixer` nodes (fuse them afterwards, with
  `build_package.py --clean-from <tree package> --fused-kernels`) and a `--drafter` checkpoint trained on other target
  layers or another vocabulary. It builds the package in a sibling staging folder and replaces a previous package at
  `--out` as a whole once the new one is complete.
- A pool of several slots (`num_blocks`) is cut to one slot's share plus the drafter's reservation, so the slot keeps its
  context. Each runtime profile is resolved with the settings it inherits first: a profile that already served one slot from
  the base `num_blocks` gets those blocks written out.
- `speculative.max_draft_tokens` limits the tree nodes of a step below `tree_budget`. A target pass over several
  request slots verifies `model.qwen4_graph.tree_batch_rows` rows in total (16 to 64, default 16); a runtime profile can set
  it. The rows go to the draft nodes with the best scores of all requests, at most 8 to each: a request whose
  continuation is easy to foresee gets more of them. That needs a target whose operators take `row_offsets`
  (GatedDeltaNetMixer, EngramInjection and DynamicSparseAttention), wired to `cumulative_sequence_lengths` and announced by
  the metadata entry `com.microsoft.genai.tree_row_offsets` = `1`. For other targets, or with
  `model.qwen4_graph.share_tree_rows` set to `false`, the rows are split evenly: with 16, four slots get 4 rows each and
  eight get 2. The number of rows of a pass never changes, so captured graphs serve every split. With INT4 experts on an
  H200, eight requests are fastest with 32 rows and four with 24. When the target has `pending_state_update`
  inputs, each slot's next pass applies its accepted recurrent and convolution updates instead of a separate replay.
  Guided turns decode without drafts: a single-slot engine uses linear rows and a multi-slot engine uses a root-only tree.
- A sampled hybrid tree draws its tails from the request's draft generator, so a seeded request is reproducible. The walk
  stops at a stop token and at the last token the turn or session may still produce: it draws nothing for tokens that would
  be dropped, so a later turn of the request continues the random stream where the output ended.
- `ORT_QWEN4_FORCE_REJECT=1` verifies the root of every tree alone and does not run the drafter, in greedy and sampled
  turns.
- The host knows the rows of a tree step, and those of a chain whose drafts it sampled, before the step starts. With one
  request slot and a PLE table on the GPU, the plane therefore takes the rows as kernel arguments (`prep_tree`) and writes
  the result to pinned host memory from a kernel (`publish_tree`). Such a step needs no copies between host and GPU:
  each of them leaves the GPU idle for about 40 us, because it has to change from its compute to its copy engine and back.
- Greedy steps draft ahead. Behind the target run of a step, and before its result is known, the engine queues the walk of
  the tree (`walk_tree`), the drafter on the path that the walk accepts and the next tree (`build_tree`), and the next step
  takes its rows from there (`prep_tree_rows`). So the GPU waits for the host at neither end of the drafter, which costs
  about 0.15 ms per step on Windows. The host repeats the walk on its copy of the tree; when a stop token or the token
  limit ends the walk early, the draft is dropped. This needs one request slot, captured graphs, a PLE table on the GPU
  and at most 32 candidates per draft. A chain of greedy drafts does the same with `start_draft` and
  `dflash_select_req`. `ORT_QWEN4_DRAFT_AHEAD=0` turns it off for both.
- The engine hands the work of a decode step to the GPU at once (`submit`), and its sessions leave that to it
  (`ep.cuda.defer_graph_submission`). Without hardware-accelerated GPU scheduling, Windows gives the GPU only the next
  submission in advance: a step of several short ones waits about 40 us at most of them.
- A sampled turn whose policy has a `top_k` of 2 to 128 reads only the `top_k` largest BFLOAT16 logits of every verify row
  (`top_logits`), which the GPU selects. Every other sampled turn reads the rows as a whole. With several slots and
  `shared_noise`, the GPU also samples the rows of all requests of a pass (`sample_pass`).
- With a staged PLE table the rows of a tree step are prepared by the plane's `prep_tree_staged` after one read of the
  committed length and root context. Each row's context follows its parent. What the call batches is host work: it
  gathers the table rows of all tree rows together through the decode PLE cache, and on Windows it prefetches the pages of
  the cache misses together (the effect of that prefetch on a table that is not resident has not been measured). The GPU
  work is not batched: every row still has a kernel launch of its own. With an unstaged table, the engine falls back to
  preparing rows individually.
- `ORT_QWEN4_TREE_PROFILE=1` prints the host time of the tree phases (draft, enqueue, wait, commit) at every reset;
  `2` also reports slow drafter runs.

## DSpine2 drafter

A `qwen4_graph` package with a `model.dspine2` section (an alias of the block-drafter section `model.dflash2`, built by
`tools/python/qwen4/build_dspine2_package.py`) speculates with the DSpine2 drafter, which owns no draft cache. The target
graph writes a 21,504-column `aux_hidden_states` row per verified token (the feature taps, the Gated DeltaNet taps of layers
34 and 38, `h_prev` and the QSA block ids; see the builder README). After every verify step the engine commits the Gated
DeltaNet state updates first, then runs the drafter session on its own stream with the last `min(rows, 8)` aux rows of the
step, the pending token, the committed length, the committed recurrent states of layers 34 and 38 and the INT8 key and value
buffers of the QSA layers 23, 27, 31, 35 and 39. The three-row history of the Gated DeltaNet taps that the drafter needs
travels from step to step in a static buffer, so with `enable_cuda_graph` in the drafter's `session_options` the session is
captured once and replayed. The drafter proposes either a greedy chain of seven tokens or, with `tree_budget` (1 to 7), a
best-first tree of seven tokens. A chain goes through the same selection as a DFlash2 chain (`sampled_proposal`
`greedy_path`, the default, or `none`). A tree is verified like a UBTree one: the target needs `tree_parent_ids`, the walk
takes the target's own token at every node and follows the child that equals it, so sampling stays exact. `shared_noise` needs
the drafter input `draft_noise` (int64 [4]), which the builder adds to a drafter that proposes trees.

- The geometry is fixed by the package contract: `block_size` 8, `num_draft_tokens` 7 and `selector_top_k` 1 (a key left out
  takes this value, another value is an error), and the `lattice` and `independent` proposals are rejected. `tree_budget` has
  to match the package: a drafter with the output `draft_parents` needs it and a target with `tree_parent_ids`, any other
  drafter rejects it. A budget below 7 verifies the best nodes of the tree.
- The tree stays in device memory: the plane prepares the verify rows from it (`prep_drafted_tree`), so the verify graph is
  enqueued right behind the drafter, and the host reads the tree with the results of the step. A plane without that export,
  or a staged PLE table, reads the tree back first.
- Every run of the target graph returns only the last `min(S, 8)` aux rows of its `S` rows; the engine reads no other row.
- The drafter serves one request slot: `engine.dynamic_batching.max_batch_size` must be 1. The folded unified fast path is
  required. A second GPU, KV streaming and suffix lookup are not available, a chain has no active verify rows, and there is
  no draft-ahead: the drafter needs the state the verify step has just committed, so every step runs the verify graph and
  then the drafter graph. The Gated DeltaNet updates of a `pending_state_update.*` target are deferred to the next step as
  for DFlash2; only those of layers 34 and 38 are also replayed at once, into the drafter's own state buffers.
- Prefix caching is off: the history of the Gated DeltaNet taps is not part of a prefix snapshot.

## Static backend that selects its own tokens

The `qwen4_graph` model type (Qwen3.8-Flash CUDA-graph decode with a built-in multi-token-prediction loop: an MTP head
proposes up to three draft tokens per cycle, a DFlash2 drafter up to seven) runs on the static path through a `ModelExecutor`
that chooses its own tokens, instead of attaching decoder state with logits. Its state is fixed in-place KV, a
recurrent-state bank ring and a device-side draft -> verify -> commit loop that cannot be paged or cropped to an arbitrary
token. The device holds `model.qwen4_graph.max_batch_size` slots (default 1), one resident Request per slot.
`CreateEngineBackend` (`src/engine/backend_factory.h`) and `CreateQwen4GraphDependencies`
(`src/engine/qwen4_graph_executor.h`) assemble it:

- Single-slot native prefix reuse defaults on when `engine.dynamic_batching.max_batch_size` is `1`
  (the dynamic-batching default is 16). Set `engine.dynamic_batching.prefix_caching` to `false` to disable it.
  Target sliding-window metadata requires explicit `true`; a windowed drafter alone does not disable reuse.
  Set `model.qwen4_graph.prefill.chunk` (or `engine.dynamic_batching.max_scheduled_tokens`) explicitly:
  if both `prefill.chunk` and `search.chunk_size` are unset, creating this section supplies its default
  2,048-token scheduling budget as the prefill chunk, replacing the separate dense-prefill default of 8,192.
  Keep the effective chunk identical in cache-off/on cold-TTFT comparisons.
  Within one Engine, it restores committed prompt checkpoints across turns and separate Requests, including after `Close()`;
  it does not restore speculative decode state. Exact hits reuse the saved next-token prediction without an empty
  prefill. Partial hits ingest only the remaining suffix. `cached_prompt_tokens` counts reused tokens from the current
  turn's input, not retained earlier-turn history.
  Separate dense-prefill checkpoints save the dense graph's populated state. They omit the idle, zero-initialized
  decode KV/index buffers and recurrent banks: after restoration, `FastHandoff()` rebuilds those packed buffers from
  the dense state before decoding. Unified prefill populates the packed buffers directly and must checkpoint them.
  The existing `max_snapshots` and `snapshot_cache` VRAM/RAM/disk limits bound checkpoint storage; without explicit
  tier budgets or a count, at most one device-resident checkpoint is retained. `max_snapshots: 0` disables publication.
  Native `device_memory_budget_bytes`, `device_memory_headroom_bytes`, and `gpu_utilization_factor`
  follow the [native memory-budget rules](../../../../../docs/paged_attention_engine.md#native-bolt-prefix-caching):
  configure a byte budget before model loading with explicit headroom. Fixed weights, native buffers,
  and warmed graphs are charged first; the remainder caps VRAM checkpoints without resizing the target's
  fixed layout. Without a byte budget, the utilization factor limits remaining snapshot VRAM instead.
  RAM/disk snapshot limits remain independent. Budget validation also runs with prefix caching disabled.
  With warning logging enabled, an explicit opt-in that is inactive because of multiple slots, zero snapshot count,
  or all-zero tier budgets emits a warning.
  DFlash checkpoints must retain enough target features to reconstruct its complete context window (or start at
  position zero). A short final prefill chunk can therefore reuse an earlier eligible checkpoint instead of the
  entire prompt. Intermediate captures are skipped except for the last eligible DFlash checkpoint when the final
  chunk cannot reconstruct the drafter. Several-slot configurations retain replay-only behavior.
  Reuse beyond the first chunk requires an effective `prefill.chunk >= sliding_window + block_size`
  for the DFlash drafter; unified prefill otherwise defaults to 2,048 tokens. For a 2,048-token sliding
  window, that default is too small, so a repeated long prompt reuses only the first chunk.
  Unified prefill caps chunks at 8,192 tokens (4,096 when KV capacity exceeds 65,536) unless `prefill.max_chunk` sets
  another cap. With warning logging enabled, Engine initialization warns
  once when the effective chunk is smaller than the drafter context window.
  The H100 prefix-reuse checks reported in #2937 used an explicit 8,192-token prefill chunk, including
  the 8,192- and 10,450-token checkpoint results; those are not results for the default chunk.
- With one slot, a prompt longer than the chunk is split into runs of about equal length. The host launches every run in
  about 20 ms, which a run of a few hundred tokens at the end would not hide. The first token is returned before the
  engine captures the snapshot of the prompt and starts the first verify step.
- Large prompt chunks are faster but need more device memory for their buffers. Qwen4-35B-A3B holds 1.9 GB for chunks of
  8,192 tokens on an RTX 5090, 1.0 GB for 4,096 and 0.7 GB for 2,048, and a prompt is 6 to 8% faster with 8,192 than with
  4,096. The KV cache of a long context needs that memory, and Windows then pages device memory out instead of refusing an
  allocation, which makes every step many times slower. With `model.qwen4_graph.prefill.min_chunk` below the chunk, the
  engine therefore chooses the chunk for each prompt call: the largest of chunk, chunk / 2, ... whose buffers fit into the
  free memory besides the KV pages that the call and the next one need and a reserve of 512 MiB. When the KV pages need the
  memory of buffers, a short run gives them back to the driver, also while an answer grows. Before a chunk gets smaller, the
  engine gives up pages that a longer context left behind and moves snapshots out of the device memory, if
  `device_memory_headroom_bytes` or another memory setting bounds them. It measures the buffers when it is created, which
  takes a third of a second and leaves those of the largest chunk ready for the first prompt. This needs every expert on one
  GPU and an ONNX Runtime CUDA EP whose arena keeps the memory of captured graphs when it shrinks. A profile can set
  `min_chunk`. Another chunk size rounds differently, so the text of a greedy answer can depend on the free memory.
- `enable_mem_pattern: false` in the session options of the decoder saves as much memory again as the buffers of a chunk
  take: with the pattern, ORT allocates them a second time, in one block, when a prompt length repeats.
- MoE offload requires an explicit `session.moe.offload.mode` of `required`, `auto`, `1` or `on` (case-insensitive).
  A budget alone does not enable offload, matching ORT's disabled default; `disabled`, `0` and `off` preserve that behavior.
  Only enabled offload changes target-graph selection, synthetic warmup options or session budgets.
  When the prompt length is known, GenAI signals the final prefill run using `ep.cuda.qmoe_prefill_handoff_done`.
  VMM-paged KV can reclaim GPU expert memory through the loaded CUDA provider when growing the cache, including
  with `ORT_QWEN4_ELASTIC_KV=0`.
  By default, offload uses a fixed-layout estimate for the Flash-Next NVFP4 package. `ORT_QWEN4_ADAPTIVE_CTX_BUDGET`
  keeps it on when unset, empty, `1` or `true`, turns it off when `0` or `false`, and makes model creation fail on any
  other value. The estimate assumes 12 attention layers,
  two KV heads of 256 channels, one-byte K/V caches, int64 position IDs, and a 128-float index-key row per four positions
  per layer. It charges 16 KiB per position per request slot, relative to one slot of 33032 positions. These are not bytes
  measured from the selected graph, and do not account for every state tensor, workspace or allocator overhead.
  The filename tier estimates include the package's padding:

  | Filename component | Estimated KV positions |
  | --- | ---: |
  | `_2k` | 2312 |
  | `_8k` | 8456 |
  | `_16k` | 16648 |
  | `_32k` | 33032 |
  | `_64k` | 65800 |
  | `_128k` | 133128 |
  | `_256k` | 262152 |

  Other names, including `model.onnx` and `model_dynamic_ctx.onnx`, are estimated from the target ONNX graph's declared
  cache shapes, read from the protobuf before the session exists without loading any initializer. A graph that declares a
  static KV length uses that length. A graph whose cache lengths are symbolic uses the tier named by an explicit
  `ORT_QWEN4_CONTEXT_LENGTH` (a tier such as `2k` or its token count); without that variable, or when the graph cannot be
  parsed (for example an ORT-format model), the estimate uses the configured `model.qwen4_graph.kv_capacity`.
  The loaded graph remains authoritative for execution capacity. With model logging enabled, adaptive offload reports
  a capacity mismatch, but cannot resize budgets on an already-created session. Different cache layouts/dtypes or padding
  require disabling adaptive budgets and configuring suitable explicit budgets; this estimate does not guarantee that a
  model fits in device memory.
- With a DFlash2 drafter (one slot, more than three verify rows), each decode cycle can compute only the verify rows that
  the device selector picks from the drafter's scores, down to two. The ORT CUDA EP must export
  `OrtCudaDecodeActiveRowsRunConfigKey`: the verify Runs pass the device address of the active-row word in that run
  config entry, so only their captured graphs read it. A graph whose `SpeculativePrefixCommit` sets
  `use_active_verify_rows=1` trims in every run. A graph without that attribute trims only when its commit can read the
  captured active-row count (onnxruntime#34551): the decoder must enable CUDA graphs and `model.qwen4_graph.warmup`, and
  the KV capacity must leave room for the target warmup, so every live verify run replays a captured graph. The CUDA EP
  is loaded independently of the ONNX Runtime core and does not report whether it contains that fix, so such graphs trim
  only when `ORT_QWEN4_VERIFY_ACTIVE_ROWS_PROVIDER_COMMIT=1` declares that the CUDA EP in use has it. Otherwise they run
  the full verify width. The default depends on where the target session's experts were
  placed after the peer (`parallel_devices`) and pipeline (`pipeline_devices`) layouts applied their session options:
  - Single-GPU expert offload with `session.moe.offload.mode` `required` (or `1`, `on`) or an explicit
    `session.moe.offload.device_expert_bytes`: the `raw_rate` rule with a row cost of 0.120, because every extra row adds cold
    experts the CPU computes.
  - Offload disabled (every expert on the GPU), with a plane that exports `dflash_select_req`: the calibrated `cal_rate` rule with a
    row cost of 0.030 when the plane has the `dflash_rule_mode` capability and `model.dflash2.selector_top_k` is 16,
    otherwise `raw_rate` with a row cost of 0.050. Without `dflash_select_req` the full GPU verifies every row.
  - An unconstrained `auto` offload, and peer, split and unknown layouts: `raw_rate`, with the offload or full-GPU
    cost chosen from the package's `session.moe.offload.mode`, as before the calibrated rules existed. Under `auto` the
    CUDA EP keeps every expert on the GPU when they fit in the free VRAM it measures at session creation, but it does
    not report that outcome, so the session keeps the offload cost either way. A session known to keep every expert
    resident can set `ORT_QWEN4_DFLASH_RULE=cal_rate` and `ORT_QWEN4_VERIFY_ROW_COST=0.03`.

  Environment settings (values are case-insensitive):
  - `ORT_QWEN4_VERIFY_ACTIVE_ROWS`: `auto` (the default) or `off` (also `0`, `false`), or a fixed row floor from 2 to the
    verify row count minus one. Any other value fails model creation.
  - `ORT_QWEN4_DFLASH_RULE`: `auto` (the default above), `raw_rate`, `cal_rate` or `cal_curve`. Any other value fails
    model creation. `cal_rate` and `cal_curve` need the plane's `dflash_rule_mode` capability and a top-16 selector.
  - `ORT_QWEN4_VERIFY_ROW_COST`: for `raw_rate` and `cal_rate`, the cost of each verify row past the first, as a
    fraction of a single-row target step, from 0.001 to 4.095 (rounded to thousandths).
  - `ORT_QWEN4_DFLASH_CURVE_SCALE`: for `cal_curve`, a multiplier of the measured full-GPU verify latency curve
    T(t) / T(2) - 1, from 0.001 to 4.095. It defaults to 1.0.

  A cost or scale of 0, or one that rounds to 0, is rejected: the device selector reads a zero field as "use the
  built-in default", so it cannot mean "rows are free". To verify every row, set `ORT_QWEN4_VERIFY_ACTIVE_ROWS=off`.
  A row cost given to `cal_curve`, a curve scale given to a rate rule, and a rule, cost or scale given while trimming is
  off are rejected. A fixed row floor, a rule other than `auto`, a row cost or a curve scale is an explicit request: when
  the run cannot honor it (no folded DFlash2 stack, several slots, three or fewer verify rows, a plane without active
  verify rows, or a CUDA EP without the export), model creation fails instead of silently verifying every row. With
  model logging enabled, the log reports the rule, cost or scale, floor, margin and placement that a run uses, or why
  trimming is off.

  `model.qwen4_graph.verify_row_cost` (0.001 to 4.095) replaces the default row cost of the placement, so a runtime profile
  can set it for its device; `ORT_QWEN4_VERIFY_ROW_COST` overrides it. A UBTree package uses the same cost to size its
  trees: it keeps the n best nodes for which (1 + the sum of their path probabilities) / (1 + n * cost) is
  largest, and the verify kernels skip the rows after them (DSpine2 trees default to a cost of 0.01 when all experts are
  on the GPU). A tree has no other rule, no margin and no curve scale;
  `ORT_QWEN4_VERIFY_ACTIVE_ROWS=off` verifies all of its rows. A chain of drafts that were sampled from their
  distributions (`sampled_proposal` `lattice` or `independent`) also uses the same cost, whatever the rule: it ends before
  the first draft whose chance of being accepted, estimated from its distribution, is not worth another row.

  `model.qwen4_graph.verify_active_rows_margin` (a non-negative integer, applied only under offload) adds an acceptance
  feedback: the next cycle computes at most the accepted length plus the margin, plus two when the cycle accepted every
  row it computed; 0 turns the feedback off. `ORT_QWEN4_VERIFY_ACTIVE_ROWS_MARGIN` (a non-negative integer) overrides it
  on any placement; without either, the automatic floor has no feedback and a fixed floor uses a margin of 2. The target
  still verifies every committed token, so greedy output does not change.
- Qwen4 target sessions default the CUDA EP prefill options `ep.cuda.matmul_nbits_w8a8_prefill`,
  `ep.cuda.hyper_connection_hc8_fused_up`, `ep.cuda.hyper_connection_hc8_w8a8_down_prefill`, and
  `ep.cuda.router_gate_up_w8a8_prefill` to `1`, including both partitions in split prefill. An explicit session entry
  of `0` disables any of them. On a Hopper GPU (SM 9.x) `ep.cuda.hyper_connection_hc8_fused_up` is left unset instead,
  because the INT8 up kernel is slower there than the CUDA EP's default path; an explicit `1` still enables it.
- The shared embedding table (`*embed_tokens*` pools of `weights_pool.txt`) is on the GPU, or in host memory with expert
  offload, and the GPU then reads its rows from there. `model.qwen4_graph.host_embedding` (`true` or `false`) replaces that
  default, so a runtime profile can set it for GPUs with little memory; `ORT_QWEN4_HOST_MAP_EMBED` (`0` or `1`) overrides
  both. For Qwen4-35B-A3B without offload on an RTX 4090 the step time stays the same, and the 0.5 GB let a 200K prompt fit:
  28 s to the first token instead of 148 s, when Windows had to page device memory.
- With expert offload on one GPU, the KV cache maps memory for 18432 positions and grows with the prompt. Experts leave the
  GPU for it when memory gets short, and return after a request of more than 64K tokens. `MoEPacked` experts can always do
  that. For a graph with `QMoE` nodes the model sets `session.moe.offload.elastic_reclaim_bytes` (a value in the session
  options is kept) to the growth of the KV cache plus 1152 MiB; this needs a CUDA EP that exports
  `OrtCudaMoeEnsureFreeVram` and `OrtCudaMoeRestoreVram`. With an older one, or with peer GPUs, `QMoE` experts keep their
  memory, and a long prompt needs a larger `session.moe.offload.device_working_bytes`. The log reports the released bytes.
- On Windows, automatic PLE pinning retries with staged reads if CUDA cannot register or map the PLE table for device
  access. An explicit `ORT_QWEN4_PIN_PLE=1` still requires pinning; use `0` to choose staged reads explicitly.
- On Linux, a driver that cannot register the read-only PLE mapping (the 580 open kernel modules return
  `cudaErrorNotSupported` for `cudaHostRegisterReadOnly` on any memory, and a writable pin of the read-only mapping
  fails with `cudaErrorInvalidValue`) gets private copies of the shards pinned instead, like `Qwen4FileMapping`: each
  shard is remapped `MAP_PRIVATE` writable, its copy-on-write pages are materialized and pinned with
  `cudaHostRegisterMapped`. The host memory is the same as pinning the file's pages and the file is not modified; other
  registration errors keep the staged fallback.
- `ORT_QWEN4_DEVICE_PLE=1` copies the PLE table into VRAM (11.5 GB for Qwen4-35B-A3B) instead of pinning it in host
  memory. On H200 both run at the same speed. It is POSIX only (Windows rejects it) and conflicts with an explicit
  `ORT_QWEN4_PIN_PLE=0`.
- The slot count is an integer in 1..8 (`Config::Model::Qwen4Graph::kMaxBatchSize`): the JSON parser rejects any other
  `max_batch_size` and names the key and the value, and the other settings that can choose the count
  (`engine.dynamic_batching.max_batch_size`, `search.batch_size`) are held to the same range at model creation instead
  of being clamped silently. `engine.static_batching` never chooses the count: it configures the Engine's static path in
  general, which this backend has always ignored, so a package that carries it (with the Engine's default of 4 or a
  value of its own) keeps its single slot and keeps loading on a stack that cannot serve several. Only a setting that
  asks for slots opts in. Several slots are served by the batched fold target and only
  work with: the folded MTP stack (`fold.enabled`), drafted by the DFlash2 drafter (`model.dflash2.filename`) when the stack has an
  internal head (`fold.head_r2.filename`), whose state and drafting are not slot-addressed; the unified fast prefill, i.e. `prefill.enabled` without a separate dense
  graph (the prompts are ingested chunk by chunk through the fold target, slot by slot; a configuration with
  `prefill.enabled` false or with a dense prefill graph is single-slot); a compact-state target (the exporter's
  `state_update.*` outputs; a ring-bank target with `present_mid*` outputs keeps one bank per row count for the whole batch and
  is single-slot); and a plane library with the `batched_prep` capability (`qwen4_plane_prep_batched`, which takes the row
  count and the slot count as arguments) and the `ctx_slot_stride` capability (slot `s` of its `ctx_out` is at word `16 * s`,
  see the next item). The model checks the first two before the plane library is loaded and any weight is
  uploaded, the plane capabilities when the library has been loaded and before any weight is uploaded, and the compact-state
  property on the output names of the target graph, which it reads from the model file (`ReadQwen4OnnxOutputNames`: the
  protobuf framing of `ModelProto.graph` and `GraphProto.output`, skipping every initializer) before any weight is uploaded
  too. A model file the reader cannot parse (an ORT-format model, say) is left to the same check on the output names of the
  target session, which runs as soon as that session exists, before the other sessions and any device state are created.
  Each failure is a `std::runtime_error` that names the setting. A plane library without `batched_prep` or `ctx_slot_stride`
  still loads packages with one slot.
- The fold stack reads the n-gram contexts of the verify rows of every slot from one buffer (`ctx_a`) that
  `com.microsoft::SpeculativePrefixCommit` takes as its `prefixes` input. The op divides the size of the input by the slot count
  and reads slot `s` at `s` times that many words, and the engine binds `batch * 16` words (2 words for each of the 8 rows of the
  largest verify step), so every writer of the buffer puts slot `s` at word `16 * s` (`QWEN4_PLANE_CTX_WORDS_PER_SLOT`)
  whatever the number of verify rows (3 to 8): the resident and the host-staged paths of `qwen4_plane_prep_batched` do, and the
  words of a slot past its `2 * rows` are left untouched. The one-slot prep writes slot 0 only. A plane library from before
  this layout wrote slot `s` at word `2 * rows * s` (the same offset only for 8 rows) and does not report `ctx_slot_stride`:
  the model refuses it for several slots, because the n-gram context a slot commits would otherwise be read from the wrong
  words with no error.
- The fold model takes exactly the four graph inputs of the `SpeculativePrefixCommit` contract of ORT #33474: `fold.ctl`,
  `fold.ctx_commit`, `fold.ctx_a` and `fold.ptrs`. The engine owns a device buffer for each of them and for nothing else, so
  when it builds the target it refuses a model with any other `fold.*` input, such as the `fold.ctx_b` of the node of an earlier
  export, with a `std::runtime_error` that names the input; export the model package again for the contract.
- The compact `state_update` replay corrects the recurrent, convolution and indexer state of a slot after a partial
  acceptance. The verify step reads the state bank `k` and writes the state it ends in, after all of its rows, to the other
  bank `k ^ 1` (the two banks alternate from one cycle to the next); the replay recomputes the state of the rows that were
  accepted from bank `k`, which the step left untouched, and the updates the step captured, and writes it over the state in
  bank `k ^ 1`, so it reads and writes different buffers. A `CausalConvWithState` state is replayed in either physical layout,
  `[batch, channels, history]` (what the exporter writes) or `[batch, history, channels]`: `ValidateQwen4ReplayDescriptor`
  takes the channel count from the last dimension of the `state_update` value, finds the layout from the dimension of the
  state that has it, and
  `MakeQwen4ConvReplayDescriptor` passes it to the plane in `Qwen4StateReplayDesc::layout`. A state with as many steps as
  channels cannot be told apart and is taken as channel-first. Only a package with a history-first conv state needs a plane
  library with the `conv_history_first_replay` capability; the model checks it while it builds the target, before any request,
  and the error names the capability, the state and the library. A channel-first package keeps loading with a library without it.
- `FixedSlotCacheManager` (`Qwen4GraphCacheManager`, `src/engine/fixed_slot_scheduler.h`) holds one row per slot (`SlotOf`,
  `ResidentRequestCount`). `FixedSlotScheduler` queues further Requests and replaces a slot as soon as its turn is over, so a
  short prompt or answer does not wait for a long one, and `CacheManager::SupportsContinuousMultiSlotDecoding()` lets a
  resident Request continue its turn while others are resident. `RewindToStartOfTurn` releases the slot; a continued turn
  (`BeginTurn` on the resident Request) and the replay after a rewind re-ingest retained history (through the same
  chunked prefill as a new prompt), because the look-ahead cycle and the bank ring cannot be rolled back.
  With single-slot native prefix reuse enabled, a matching committed prompt checkpoint can skip the cached prefix.
- `Qwen4GraphExecutor::SelectsOwnTokens()` is true. One Engine step is one prompt chunk (the size the device asks for,
  `Qwen4DecodeDevice::PrefillChunkTokens()`: `model.qwen4_graph.prefill.chunk` when set, otherwise 8192 tokens with the
  dense prefill (`prefill.enabled`) and 2048 per step through the decode graphs, see `EffectiveQwen4PrefillChunkTokens`; the
  device clamps it to the capacity of the loaded graph, which a context tier can leave below the configured chunk, so that
  case is not a configuration error;
  the decode-graph path needs an even chunk; a step that only advances the prompt delivers no event, so `CancelRequest`
  stays responsive; the dense prefill state continues across the chunks and is handed over to the decode state in the step that
  ingests the last one) or one whole cycle (with `fold.enabled`: one CUDA-graph launch per contiguous active-slot interval).
  The executor tells the device the
  prompt length of the turn (`Qwen4DecodeDevice::ExpectPrefillTokens`, after `Reset()` and before the first chunk; with
  several slots `ExpectPrefillTokensSlot(slot, total)`, after `ResetSlot(slot)` and before the first `PrefillChunkSlot` of
  that slot); the device hands it to the ORT QMoE kernels with every chunk of that turn and drops it at
  `Reset()`/`ResetSlot()`/`BeginDecode()`/`BeginDecodeSlot()`. The value is state of the device and, with several slots, of
  the slot: nothing is published through the process environment by the executor, so Engines of different models and slots
  that ingest their prompts in interleaved chunks never see each other's value. The device itself publishes the QMoE hints
  (`ORT_QMOE_PREFILL_NEW_TURN`, `ORT_QMOE_PREFILL_TOTAL_TOKENS`, `ORT_QMOE_CURRENT_MAX_COMPACT_EXPERTS`,
  `ORT_QMOE_PREFILL_HANDOFF_DONE`, `ORT_QMOE_IN_WARMUP`), only for the duration of one ORT Run (`Qwen4OrtEnvScope`, one process-wide lock,
  the previous values are restored): the values of a prompt chunk are computed from that chunk's slot alone, never kept or
  max-merged across Runs, and a Run publishes the new-turn and hand-off notices of the slots it serves only (a prompt chunk
  serves its slot, a batched decode the slots that decode in it).
  Every Run also carries `ep.cuda.qmoe_in_warmup=1` during synthetic warmup and `0` afterwards; current ORT reads that entry
  rather than `ORT_QMOE_IN_WARMUP`. Reused run options are updated only when the value changes, including the reset to `0`
  before live runs. With warmup enabled (the default), the first offloaded target warmup for each direction uses its normal
  `gpu_graph_id` and captures while the device is muted. Subsequent synthetic warmups use `gpu_graph_id=-1`, including
  batched shapes: captured replays bypass the per-run control and would otherwise score and promote dummy-token experts.
  Captured graphs are provider- and thread-owned. Acquiring the device on another thread (a model loaded on one thread and
  driven by an Engine on another) therefore recreates the capturing sessions and the decode state on the acquiring thread and
  repeats the muted warmup there before any live request; a thread that reuses an exited thread's operating-system ID still
  counts as a new thread. Engines on the owning thread reuse its captures. A failed recreation discards the partial state and
  releases the lease, so the next acquisition retries.
  With several slots a step advances every slot (`Qwen4GraphSession::StepBatch`): it commits the in-flight batched cycle of
  the decoding slots, prefills the next chunk of the slots that have not started decoding and enqueues the next batched
  cycle. The executor declares its step plan via `ScheduledRequests::BeginBackendStep` and stages owned `BackendRowResult`
  records (`PrefillProgress` and/or `SelectedTokenBlock`, up to `kMaxGeneratedTokensPerStep` candidate tokens) via
  `ScheduledRequests::StageBackendRow`; `GenerateNextTokens` validates the whole batch before mutating any Request, commits
  candidates through `Request::CommitExternalTokens` (observing stop strings, EOS, turn limit, and context limit in order),
  and records `TokenCommitAck` counts (consumed, appended, and staged for events) settled through `TokenProducingSession`
  before events are published. Stop strings are therefore accepted on this static path; every other static executor still
  rejects them.
- The next cycle is enqueued before a step returns, so the GPU runs it while the Engine delivers the previous tokens. A stop
  string can only be known after delivery, so one cycle may be wasted; the next request and Engine teardown wait for it with
  `Qwen4DecodeDevice::Drain()`, and so does a rewind of a single-slot device. With several slots a rewind's `ReleaseSlot()` does
  the same when a cycle is unchecked: it drains the device and reads the status of every slot before the slot is returned, so a
  failing look-ahead fails the rewind before the Request is mutated (the failure is kept for retries and the next step). The
  replacement of a slot (`ReleaseSlotForTeardown()`: a cancellation, a new Request taking over a finished turn) does not wait;
  the new prompt waits for the device in `BeginSlot()`, before it resets the slot. The record of such a
  cycle is never consumed, so its status is read from the device instead: `CheckDecodeStatus()` right after `Drain()` reports
  the error bits accumulated by every cycle since the last
  `Reset()`, also when a record was left unconsumed. The executor always runs `Drain()` and then `CheckDecodeStatus()` before
  `Reset()` (which clears the bits): a cancellation or stop-string match that leaves a cycle behind therefore still fails the
  next request or the rewind when that cycle went wrong. The same holds for `ResetSlot()` with several slots: the bits of a
  batched cycle are kept per slot, `ResetSlot()` clears the ones of its slot, and `CheckDecodeStatus()` reads every slot that
  started a decode (slot 0 or not) and names the slots with bits set. A slot handed to a new request, whose previous request
  was canceled or finished while a batched cycle was in flight, is therefore only reset once the stream was drained and the
  status of all the slots was read (a status that was already read since the last cycle, as at the end of a chain of cycles,
  is not read again). A device error is fatal to the Engine, as every executor failure is, so a reported status is never
  consumed twice, and a fatal execution failure poisons the mutable device context across Engine leases until the model is
  reloaded. At Engine teardown the executor drains the device and reads its status too, but nobody is left to report an error
  to, so a failure poisons the device context instead (the next Engine over the model fails).
- Ready slots decode between prompt chunks, including when a new long prompt joins resident decoders. Phase 1 defers the
  next cycle only until phase 2 has ingested one chunk per prefilling slot; phase 2 then enqueues all ready decoders.
  The device splits active slots into contiguous intervals and uses fixed-address bindings for each interval, including
  its offset KV, indexer, recurrent state, control block, context and result ring. A slot outside those intervals is never
  an idle row of a target Run, so neither its prompt KV nor its recurrent state is overwritten. Each prefilling slot keeps
  its own recurrent bank independent of the decode ring phase; its final hand-off copies that slot's recurrent state to the
  current decode bank before it joins the ready slots. Target graph ids include the first slot as well as batch size and
  bank phase, and warm-up covers those offset bindings. Contiguous ready slots still share one target forward; separated
  intervals run separately, without waiting for the prompts between them. Auxiliary features are bound directly to persistent
  per-slot slices, so both shared and deferred DFlash proposals consume the right slot's features. Each interval binding owns
  its validation aggregate, and each slot retains the direction of its in-flight target Run so completion errors report that
  Run's status codes even after later intervals execute.
- With several slots the DFlash2 drafter proposes for one slot after the other without waiting for the device in between.
  A step tensor larger than a launch can carry (4032 bytes: the block table of a long context) is uploaded from its host
  mirror when the device reaches the copy, so one shared mirror per tensor would be rewritten by the next slot's proposal
  before the previous upload ran, and the first slot would read another request's block ids. The engine therefore asks the
  drafter for a fresh mirror per upload (`Dflash2Drafter::SetFreshStagingMirrors`, `Dflash2HostStaging`): the pinned-mirror
  pool hands a mirror out again only after the upload that read it has run, and never waits for the device to do so. A
  single-slot engine keeps one mirror per tensor, as before.
- `ModelExecutor::ValidateTurn` and `BackendCapabilities` reject, before any Request mutation, what the device loop cannot do:
  repetition penalty, no-repeat n-grams, `min_generated_tokens`, and per-turn seeds. Guidance-enabled builds support greedy whole-turn guidance only, without stop strings, delimited guidance, or grammar fast-forward. Guided slots use target-only decoding and fail independently of their peers. Sampled turns (`do_sample` with
  temperature / top-k / top-p) are admitted whenever the device can sample (`SupportsSampling()`; the model's device always
  can) and draw from the Request's random streams seeded by `search.random_seed`; only a device without sampling rejects
  them. A sampled DFlash2 proposal that cannot be sampled (an incomplete or malformed lattice, greedy path or set of draft
  distributions, non-finite scores) is dropped for its slot alone, whose next step then verifies the target row only; the
  draws it took from the draft random stream stay consumed, and ingestion, device and Request-state errors stay fatal.
  `MaxDraftTokensPerStep()` is
  zero (the caller cannot attach drafts). `GetCapabilities()` reports the resolved slot count and `max_request_length` =
  KV capacity - reserved tail, clamped to `model.context_length` when that is configured, so it is the smaller of the two.
- `GetSpeculativeStats()` includes the executor's counters (`ModelExecutor::AddSpeculativeStats`): one round per slot and
  cycle, one or more proposed drafts per round (the fold verifies 1..3), accepted drafts, bonus and correction tokens, the
  acceptance-length histogram. Target forwards are counted per physical Run (one per contiguous ready-slot interval), not
  per slot. A shared batched DFlash proposal counts one draft forward across its surviving rows; independent startup and
  deferred-seed proposals still count separately. An explicit zero draft-forward count stays zero. The counters describe
  what the Engine consumed, as `Engine::RecordSpeculativeCommit` does for sampled MTP: a turn that ends inside a cycle (turn or
  session limit, stop string, EOS) only accepts the drafts it delivered,
  `draft_tokens_evaluated` counts the draft positions examined up to the terminal token (every accepted draft consumed, an EOS
  draft included, plus the rejected position only when the turn got as far as the correction token), so `acceptance_rate` is not
  diluted by drafts after the end of the turn. Rounds are classified like `Engine::RecordSpeculativeCommit` does, by the number
  of accepted drafts that were delivered: none is a zero-accept round, all of the proposed ones a full-accept round and anything
  in between a partial-accept round (`partial_accept_rounds`, counted whether or not a correction token was delivered). A
  tree step reports its walk: `draft_tokens_evaluated` counts the siblings compared at each node up to the confirmed one, and
  the token after the last confirmed draft is a bonus when that draft has no children, otherwise a correction.
- The model's device state is leased to one Engine at a time (`Qwen4GraphModel::AcquireDevice`); a second Engine over the same
  model fails with a clear error until the first one is destroyed, and a poisoned context cannot be leased again. The model has
  no Generator API support.
