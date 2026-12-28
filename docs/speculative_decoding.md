# Speculative Decoding in ONNX Runtime GenAI

This document describes the speculative-decoding runtimes in onnxruntime-genai:

1. **Draft-model speculative decoding** — a separate, smaller ONNX model proposes tokens that the
   main ("target") model verifies. Driven by `DecodingStrategy` and configured through
   `model.draft` in `genai_config.json`.
2. **MTP (Multi-Token Prediction) self-speculative decoding** — a single extra decoder layer
   exported alongside the main model drafts from the main model's own last hidden state. Driven by
   `MtpGenerator` (`OgaMtpGenerator` / `og.MtpGenerator`).
3. **UBTree draft-tree verification** — in the continuous-batching Engine, a block drafter's
   candidate lattice is searched for a tree of draft tokens, and the target verifies the whole tree in
   one step through its `tree_parent_ids` input. Configured through `model.dflash2` (or
   `model.ubtree`) with `tree_budget > 0`; see [section 5](#5-ubtree-draft-tree-verification-engine).

The two `Generator` runtimes share the same sampling, penalty, verification and statistics code so
that their outputs match plain autoregressive decoding. The Engine's tree verification reuses the
acceptance primitives of section 2.

The continuous-batching Engine does not use the `Generator` round state machine. Besides the tree
verification of section 5, it has a lower-level interface for caller-supplied greedy drafts. See
[Speculative decoding: Engine caller-supplied proposals](SpeculativeDecoding.md#engine-caller-supplied-proposals)
and [Paged Attention Engine](paged_attention_engine.md#caller-supplied-speculative-drafts).

---

## 1. Why speculative decoding

Autoregressive decode is memory-bandwidth bound: each token requires a full pass over the model
weights to produce one token. Speculative decoding amortizes that pass by:

1. **Draft** — cheaply propose `K` candidate tokens `d_0 .. d_{K-1}`.
2. **Verify** — run the target model once over `[t, d_0 .. d_{K-1}]`, which yields `K+1` logit rows
   for the price of roughly one decode step.
3. **Accept** — keep the longest prefix the target agrees with, plus one free "bonus" token from
   the last accepted row.

If `a` drafts are accepted, the round emits `a + 1` tokens from one target forward. Correctness is
preserved by the acceptance rule, not by the draft's quality — the draft only affects speed.

---

## 2. Shared building blocks

| Component | File | Role |
|---|---|---|
| `SampledCategorical` | [src/sampling_distribution.h](../src/sampling_distribution.h) | Sparse truncated distribution: kept ids + renormalized probs |
| `ComputeSampledCategorical` | [src/sampling_distribution.h](../src/sampling_distribution.h) | Builds the top-k / top-p / temperature truncated distribution. `top_k > 1` enables top-k; `0 < top_p < 1` enables the nucleus cutoff |
| `FindNucleus` | [src/sampling_distribution.h](../src/sampling_distribution.h) | Adaptive partial-sort nucleus search with a log-space tail bound (avoids the O(V) softmax partition) |
| `LogitsPenaltyProcessor` | [src/sampling_distribution.h](../src/sampling_distribution.h) | Applies min-length, repetition penalty and no-repeat-ngram to one logits row, identical to `Search_Cpu` |
| `ComputeAcceptProb` | [src/decoding/speculative_sampling.h](../src/decoding/speculative_sampling.h) | `min(1, p_target / p_draft)` |
| `GetSparseTokenProbability` | [src/decoding/speculative_sampling.h](../src/decoding/speculative_sampling.h) | O(K) probability lookup in a sparse distribution |
| `SampleSparseToken` | [src/decoding/speculative_sampling.h](../src/decoding/speculative_sampling.h) | Draw from a sparse categorical |
| `SampleCorrectionToken` | [src/decoding/speculative_sampling.h](../src/decoding/speculative_sampling.h) | Draw from the normalized residual `max(0, p - q)` over the target's support |
| `ComputeTargetTokenSelection` | [src/decoding/speculative_sampling.h](../src/decoding/speculative_sampling.h) | Penalties + greedy argmax or truncated sampling for one target row |
| `SpeculativeStats` | [src/decoding/speculative_stats.h](../src/decoding/speculative_stats.h) | Counters, timings and derived rates reported by both runtimes |

### Acceptance rules

**Greedy** (`do_sample=false`, or `temperature == 0`): accept `d_i` iff `d_i == argmax(p_i)`.

**Sampling** (`do_sample=true`, `temperature > 0`): the Leviathan/Chen rejection test.

$$
\text{accept } d_i \text{ with probability } \min\!\left(1, \frac{p_i(d_i)}{q_i(d_i)}\right)
$$

On the first rejection at position `a`, redraw from the normalized residual

$$
\tilde{p}_a(x) \;=\; \frac{\max\!\left(0,\; p_a(x) - q_a(x)\right)}{\sum_y \max\!\left(0,\; p_a(y) - q_a(y)\right)}
$$

and if every draft is accepted, draw a bonus token from `p_K`. This makes the emitted sequence a
draw from the same distribution as plain top-k/top-p sampling, so near-tie numeric differences
between the wide verify forward and a 1-token decode become valid draws rather than mismatches.

Both `p_i` and `q_i` are the **truncated** distributions (same `top_k` / `top_p` / `temperature`),
which keeps the residual sparse — it lives on the target's support only, so the reject path never
materializes two full-vocab vectors.

---

## 3. Draft-model speculative decoding

### Strategy selection

`MakeDecodingStrategy(Generator&)` in [src/decoding/decoding_strategy.cpp](../src/decoding/decoding_strategy.cpp)
picks the strategy once per `Generator`:

```
IsTransducer(model.type)  -> TransducerDecodingStrategy
config.model.draft        -> BaseSpeculativeStrategy
otherwise                 -> StandardDecodingStrategy
```

`DecodingStrategy` (see [src/decoding/decoding_strategy.h](../src/decoding/decoding_strategy.h)) exposes
`Step`, `Reset`, `GetStats`, `PrepareForAppend`, `TryGetExternalLogits` and `PrepareForSetLogits`.
`Generator::GenerateNextToken` calls `Step` exactly once per user-visible token, so speculative
decoding is transparent to callers.

### Configuration

```jsonc
{
  "model": {
    "decoder": { "filename": "model.onnx", "...": "..." },
    "draft":   { "filename": "draft.onnx", "...": "..." }
  },
  "speculative": { "max_draft_tokens": 4 }
}
```

`model.draft` is an `std::optional<Decoder>` in [src/config.h](../src/config.h), so it carries the
same `filename`, `session_options`, `run_options`, `inputs.*` and `outputs.*` fields as the main
decoder. The top-level `speculative.max_draft_tokens` sets `K` (default 4, validated to a small
positive range at parse time).

### Round structure

`SpeculativeDecodingStrategy` ([src/decoding/speculative_decoding_strategy.h](../src/decoding/speculative_decoding_strategy.h))
owns the round state machine and defers to two virtuals implemented by `BaseSpeculativeStrategy`:

- `Proposal Propose(Generator&, int K, int seed_length)` — run the draft model `K` times, applying
  the same penalties as the target, and return the `K` tokens plus (in sampling mode) the sparse
  `q_i` per position.
- `void Advance(Generator&, const Proposal&, int n_direct, int32_t final_token, int seed_length)` —
  bring the draft model's KV cache in line with what was actually committed.

`Step` drives:

```
Step()
 ├─ round idle?  -> RunRound()   : Propose -> target verify -> accept -> buffer tokens
 └─ DrainOne()                   : emit exactly one buffered token
```

`RoundState::Phase` moves `kIdle -> kDraining -> kFinalizing -> kIdle`, with a `kReconcilePending`
phase for the case where the caller interrupts a partially drained round (e.g. `AppendTokens`
mid-stream or an external `SetLogits`).

Two notable optimizations:

- **Re-anchor fold** — `pending_anchor_token_` carries the round's own committed token into the next
  round's verify batch (width `K+1`), saving one target forward per round when the target emits one
  logits row per input token.
- **Guidance rounds** — `RunGuidanceRound` / `FinalizeGuidanceRound` verify drafts against a
  grammar-masked target and carry grammar-forced tokens across rounds in `ff_carry_`.

State lives in `SpeculativeDecodingState` ([src/models/speculative_decoding.h](../src/models/speculative_decoding.h)),
a dual-state container exposing `target_state()` and `draft_state()` plus a reusable
`draft_pending_logits_` buffer so no allocation happens per round.

---

## 4. MTP self-speculative decoding

### Model shape

MTP (Qwen3.6 / DeepSeek style) needs no second model. The main model is exported with its final
hidden state as an extra output, and a **one-layer** head (`mtp.onnx`) consumes that hidden state
plus the just-emitted token to predict the *next-next* token:

```
h_i          = main_model(t_0 .. t_i)          # last hidden state, [1, S, H]
h'_i         = mtp.fc( concat(mtp.norm_h(h_i), mtp.norm_e(embed(t_{i+1}))) )
h''_i        = mtp.layer(h'_i)                 # one attention + MLP/MoE block
logits       = lm_head( mtp.norm(h''_i) )      # predicts t_{i+2}
```

Because the head reuses the main model's embedding and `lm_head`, a draft step costs roughly
`1/num_layers` of a main forward.

`genai_config.json` for the main model declares the hidden-state output (and, for the model
builder's benefit, an `mtp` block):

```jsonc
{
  "model": {
    "decoder": {
      "filename": "model.onnx",
      "outputs": {
        "logits": "logits",
        "hidden_states": "hidden_states"      // required: feeds the MTP head
      }
    },
    "mtp": {
      "filename": "mtp.onnx",
      "num_hidden_layers": 1,
      "num_key_value_heads": 16,
      "head_size": 256,
      "main_hidden_states": "hidden_states",
      "outputs": { "hidden_states": "hidden_states_out" }
    }
  }
}
```

The head is loaded as a standalone `og.Model` from its own folder, whose `genai_config.json`
declares `model.decoder.inputs.hidden_states` (and, for `N > 1` chaining, an extra
`hidden_states_out` output produced by exporting with `mtp_emit_hidden=true`).

See [examples/python/qwen-3.6-mtp.md](../examples/python/qwen-3.6-mtp.md) for the full export
recipe and [examples/python/qwen-3.6-mtp.py](../examples/python/qwen-3.6-mtp.py) for a runnable
example.

### Runtime

`MtpGenerator` ([src/generator/mtp_generator.h](../src/generator/mtp_generator.h),
[src/generator/mtp_generator.cpp](../src/generator/mtp_generator.cpp)) composes two ordinary `Generator`s — the main
decoder and the head — on the **shared compute stream**, and keeps the hidden-state handoff
device-to-device. Constraints enforced at construction: `batch_size == 1`, `num_beams == 1`,
`num_return_sequences == 1`, no guidance, and matching device type / vocab size / hidden size /
hidden-state dtype between the two models.

`GenerateNextToken()` emits exactly one token per call; an internal round may commit several, which
are buffered in `pending_tokens_` and drained one per call. The exposed sequence is
`emitted_sequence_`.

#### Loop-carried state

| Field | Meaning |
|---|---|
| `length_` | Committed main-model cache length `L` |
| `next_token_` | Token predicted for position `L`, committed at the top of the next round |
| `hidden_slice_` | `[1,1,H]` device buffer holding the main hidden paired with `next_token_` |
| `head_out_hidden_` | `[1,1,H]` capture of the head's own post-norm output, fed back when chaining `N > 1` drafts |
| `head_len_` | Number of committed generated tokens in the head's KV cache |

#### Round: `N == 1` (greedy)

```
draft   d = head(hidden_slice_, t)                     # 1 head forward
verify  main([t, d])                                   # 1 main forward, 2 logit rows
accept  d == argmax(row 0)?
  yes -> commit d, bonus = argmax(row 1), length_ += 2
         DraftTwo(hidden, d, bonus)                    # fused KV-advance + next draft
  no  -> RewindToLength(L), re-run [t], length_ += 1
```

The accept path fuses the post-accept head KV-advance and the *next* round's draft into one
2-token head forward (`DraftTwo`), and stashes the result in `pending_draft_`, so a fully accepted
stream costs one main forward and one head forward per two tokens.

#### Round: `N > 1` (greedy)

The single head module is chained `N` times, feeding its own post-norm hidden forward
(`head_out_hidden_`), the way vLLM's `AutoRegressiveSpeculator` does. Then `[t, d_0 .. d_{N-1}]` is
verified in one `N+1`-wide main forward, `a` = length of the greedy-matching prefix, and one of three
finalize branches runs:

| Branch | Condition | Cost |
|---|---|---|
| All accepted | `a == N` | No extra forward; bonus is verify row `N` |
| Windowed direct commit | `a < N` and windowed recurrent state | Crop to `L+a+1`; bonus is verify row `a` |
| Snapshot rewind + replay | `a < N` otherwise | `RewindToLength(L)` + replay `[t, d_0 .. d_{a-1}]` |

Re-materializing the `a` accepted drafts in the head's KV and drafting the next round's first token
both consume *main-model* hidden states over consecutive positions, so they are **deferred and
fused** into one `(a+1)`-token head forward issued at the top of the next round
(`pending_refeed_count_`, `merged_tokens_`, `refeed_multi_`). The head KV is therefore left in its
speculative state between rounds and rewound lazily — nothing reads it in between.

#### Round: sampling (`do_sample=true`, any `N`)

Same structure, but each draft is sampled from its truncated `q_k` (recorded in
`draft_idx_`/`draft_prob_`), each verify row yields a truncated `p_k`
(`target_idx_`/`target_prob_`), and acceptance uses the rejection test of §2. Because rejection
sampling corrects the *output distribution* regardless of small numeric drift in the wide verify
forward, the reject path can crop instead of replaying whenever the recurrent state is windowed.

#### Numerical caveat

A wide (`M = N+1`) verify forward is numerically close to, but not bit-identical to, `M = 1` decode
(different GEMM tiling; XQA vs. Flash attention). Only the **last** row of a forward matches a
1-token decode. Greedy MTP is therefore "lossless modulo near-ties." On a partial accept, a
windowed model commits verify row `a` directly because replaying from recurrent state produced by
the same wide verify is not more decode-consistent; a non-windowed model restores its pre-verify
snapshot and replays the committed prefix. Under sampling this is a non-issue by construction.

### Device offloads

MTP adds five `DeviceInterface` virtuals ([src/smartptrs.h](../src/smartptrs.h), CUDA
implementations in [src/ep/cuda/interface.cpp](../src/ep/cuda/interface.cpp)). All are appended at the end
of the struct for vtable/ABI stability and return `false` on devices without an implementation, so
every call site has a host fallback.

| Virtual | Purpose |
|---|---|
| `ArgMax(logits, type, num_rows, vocab_size, out_tokens)` | On-device greedy argmax; only token ids leave the GPU |
| `ArgMaxDevice(..., DeviceSpan<int32_t> out_tokens)` | Same, but the result stays on device to feed the next chained head forward |
| `TopKScores(..., k, out_tokens, out_scores)` | Per-row top-`k` ids + raw fp32 scores, so speculative sampling never copies full-vocab logits |
| `CopyStateSlots(descs_device, count, src_slot, dst_slot)` | One kernel replaces the 60+ `cudaMemcpyAsync` calls of the per-tensor window-slot promote loop |

Because the add-on is loaded dynamically, `kDeviceInterfaceVersion` in
[src/smartptrs.h](../src/smartptrs.h) is exported as `GetInterfaceVersion` and checked in
`OrtGlobals::LoadCudaInterface` *before* `GetInterface` is resolved, so a mismatched
`onnxruntime-genai-cuda` package fails loudly instead of calling through a shifted vtable.
The rotary-history/configuration and device-span replay interface changes use device-interface version
13. The ranged CPU-to-device upload (`DeviceBuffer::CopyCpuRangeToDevice`, used for the DFlash2 drafter
staging buffers) adds a virtual method to `DeviceBuffer` and uses version 18, after version 17 added the
`qwen4_graph` member to `Config::Model`, version 16 added `SelectDevice` to `DeviceInterface` and version 15 added
the pinned-host copies to `DeviceInterface`.
The multi-slot Qwen3.8 graph backend adds `Config::Model::Qwen4Graph::max_batch_size`, which changes the layout
of `Config`, and uses version 19.
Rebuild provider add-ons against the matching core; do not reuse a binary compiled against the earlier layout.

### Hybrid (linear-attention) models

Models like Qwen3.6 interleave GQA layers with GatedDeltaNet layers. The attention KV cache can be
cropped to any length, but the recurrent state cannot — it is a single tensor that has already
absorbed every token of the forward. `RecurrentState`
([src/models/io/recurrent_state.h](../src/models/io/recurrent_state.h)) offers two rollback mechanisms:

- **Snapshot / restore** — `Snapshot(position)` copies the live conv + recurrent buffers before a
  speculative forward; `RewindTo` restores them in place (in place, so buffer addresses stay stable
  for CUDA-graph replay). Always available, but costs `2 * num_layers` device copies per step.
- **Windowed state** — when the model is exported with `state_window = W`, the state
  tensors carry a window axis of `W` per-token states, right-aligned: slot `j` holds the state after
  token `seq_len - W + j`, and slot `W-1` is the one the ops read. `CropToPosition(position)` then
  commits a partial accept by promoting the slot for `position` into slot `W-1` — one batched kernel
  instead of a replay forward. `IsWindowed()` reports availability; `SetForwardLength()` records the
  current forward's length so positions map to slots.

`Generator` exposes this as `SnapshotState()`, `CanCropRecurrentState()` and
`CropToAccepted(new_length, recurrent_position)`
([src/generator/generators.h](../src/generator/generators.h)). `MtpGenerator` snapshots before each wide greedy verify
when a replay or compact-state baseline is required. Legacy windowed states can
commit directly without the snapshot copies; compact capsules require a saved
baseline in both greedy and sampling paths. A rejected single-token draft is
replayed through a single-token target forward to preserve decode-consistent
numerics for existing Qwen3.5/3.6 models.

Legacy rank-5 recurrent windows remain supported alongside rank-4 recurrent
state with compact update capsules. Convolution and recurrent window widths
must agree for the legacy format. Crop validation happens before search, KV,
position, or convolution state is changed.
Unsupported recurrent/PLE/indexer rewinds are likewise validated before the
Generator rewinds search or any decoder cache, so a rejected rewind leaves the
existing sequence and its state usable.

`RecurrentState::GraphCaptureVariant()` feeds the graph-capture annotation id so a double-buffered
recurrent state never replays a graph bound to the other buffer.
The CPU `state_update_active` control is also part of the annotation variant:
capturing without updates cannot replay the same graph after a snapshot enables
them. Dense indexers whose `past_sequence_length` is read on the host run
eagerly, with a warning, instead of replaying a stale cache position; paged
execution retains CUDA graph support.

### Qwen3.8 multimodal rotary history

Multimodal decoder and MTP exports use `inputs.rotary_position_ids` for the full
T/H/W coordinate history in addition to current-step `position_ids`. The
Generator retains a fixed-capacity `[3, batch_beam_size, search.max_length]`
history with stable device storage. Actual image/video prompt coordinates are
retained across decoding; unused rows forecast ordinary generated-token
coordinates and remain within the model's rotary-table bounds. Rewinding keeps
the retained prefix and regenerates the forecast. Rewind to zero resets the
multimodal position state for a new prompt.

MTP receives the main state's history, including the prompt's actual spatial
coordinates and the generated-coordinate forecast. It must not independently
reconstruct the image prompt as text token indices. The graph recomposes
request-specific indexer rotary tables from this history, while current Q/K
are normalized and rotated before sparse attention.

The dynamic Engine's existing text-only packed-position restriction is
unchanged. For packed text execution requiring the history binding, each T/H/W
plane is the chronological token-index sequence; its persistent history buffer
is included in the graph-buffer memory budget. Multimodal packed graph callers
must supply actual per-request coordinates rather than using the Engine's
text-only position producer.

### IndexShare runtime contract

Index sharing is a property of the exported main/MTP graphs, not an enable
flag. The host control names `mode`, `projection_rows`, `base_row_indices`,
`range_starts`, and `range_ends` are fixed graph ABI names. The configurable
selection bindings remain mapped by the MTP `inputs`/`outputs` sections.
The runtime derives the supported draft capacity from the graph's output
shape and clamps each request's budget to it; there is no second user-supplied
IndexShare draft limit. Nonzero device merge status rejects the tentative
drafts and follows the recoverable MTP fallback path, without marking the
Engine unhealthy.

IndexShare stage scratch is included before KV auto-sizing. Stage views and
layout identities are retained across decode rounds, and failure paths
synchronize queued device work before destroying per-step tensor views.

### CUDA graph capture across two shapes

Ordinary decode captures one graph for `sequence_length == 1`. MTP also runs the `N+1`-wide verify
shape, so `GeneratorParams::max_graph_capture_length` is set to `num_speculative_tokens + 1` and:

- `input_ids`, `logits`, `position_ids` and the hidden-state feeders use static buffers for every
  length in `[1, max_graph_capture_length]`, pre-sized to the largest captured length through
  `Tensor::CreateTensor(shape, make_static, static_capacity_bytes)`, so the base address is stable
  across shapes while ORT still sees only the bytes of the current shape.
- `State::GraphIdForLength(length, variant)` hands out a distinct random annotation id per
  `(length, recurrent variant)` pair, so ORT captures and replays an independent graph per shape.

`HiddenStatesInputs` / `HiddenStatesOutputs`
([src/models/io/hidden_states.h](../src/models/io/hidden_states.h)) keep one dedicated
static buffer per captured length and a single shared dynamic buffer for everything else (prompt
prefill), so the prompt does not leave a per-length buffer behind. `HiddenStatesInputs::Update`
validates the source element type and byte count, then prefers a stream-ordered device-to-device
copy, falling back to a host-staged copy only when ORT placed the source on the CPU.

---

## 5. UBTree draft-tree verification (Engine)

A linear draft is lost from its first wrong token on. A draft tree spends the same verification rows
on alternatives: where the drafter is unsure, it verifies several candidates for a position, so a
rejected token can still have an accepted sibling. The continuous-batching Engine builds such a tree
from a block drafter's candidate lattice each round. The target verifies the whole tree in one
forward, where every node attends only to its ancestors. The accepted root-to-leaf path is then
committed as an ordinary sequence. The implementation is in [src/block_drafter.cpp](../src/block_drafter.cpp)
(tree search) and [src/engine/](../src/engine/) (verification and commit). See
[Paged Attention Engine](paged_attention_engine.md) for the Engine-level contract.

### Drafter and lattice

Any Engine-hosted block drafter whose graph emits a candidate lattice can draft trees:

- `draft_candidate_ids` `[batch, steps, K]`: the `K` best candidates for each of the block's draft
  positions.
- `draft_scores` `[batch, steps, K, K]`: the score of candidate `j` at step `d` following candidate
  `i` at step `d - 1`. Step 0's rows follow the anchor token.

DFlash 2 drafters (unary logit plus a selector pair term) and UBTree-trained drafters (a selector
trained for trees) both qualify, and the runtime treats them the same.
`model.dflash2.selector_top_k` must equal the graph's `K`. Tree drafting is on when
`model.dflash2.tree_budget > 0`. Naming the section `model.ubtree` instead of `model.dflash2` is an
alias that also marks the drafter as UBTree; it does not select another code path.

### Building the tree

`BuildUbTreeProposal` searches the lattice:

- A path's score is the sum of its edges' log-probabilities. Each predecessor's row is divided by
  `tree_temperature` and log-softmaxed over its `K` candidates. Normalizing per row makes raw logits
  (DFlash 2) and log-probability scores (UBTree) comparable.
- A beam search keeps `supertree_width` paths per depth. The tree is the `tree_budget` best nodes by
  score plus `tree_depth_bonus * depth`. A child never outscores its parent, so the selection is
  closed under parents.
- Node 0 is the anchor, with parent `-1`. The nodes keep a topological order, so a parent always has
  the smaller index.
- The search drops a beam path once `tree_budget` nodes outscore it, since none of its descendants
  can be selected. This prunes work, not nodes: about 7 us instead of 80 us for 15 nodes from a
  16-candidate, 15-step lattice.
- `tree_temperature` above 1 spends more of the budget on siblings near the root. It suits
  overconfident raw-logit selectors (1.5 for a DFlash 2 selector tuned on H200); UBTree drafters
  use 1.

Sampled turns follow `model.dflash2.sampled_proposal`:

| `sampled_proposal` | Sampled-turn tree |
|---|---|
| `lattice` (default) | `SampleUbTreeProposal` keeps the deterministic tree's shape. At a node with `k` children, the first `k - 1` are the row's top candidates, and the last is drawn from the rest of the row at the turn's temperature (after its top-k / top-p) times `tree_tail_temperature`. Each node carries the distribution it was drawn from. |
| `greedy_path` | The deterministic tree; also used for `lattice` when `ORTGENAI_UBTREE_SAMPLED_DRAFT=0`. |
| `none` | Sampled turns do not draft. |
| `independent` | Rejected when `tree_budget > 0`. |

### Verification and acceptance

The target processes the anchor and the tree nodes as one sequence of at most 32 query tokens. The
packed `int32` `tree_parent_ids` input gives each token's parent row within its request:

- `-1` marks the root.
- `-2` marks every token of a request without a tree in the same batch.

Each token attends to the cached positions, its ancestors and itself. It takes the rotary position
`past + depth`, but its K/V is written at its row's slot `past + row`. The walk then starts at node 0
and goes down child edges until a mismatch, a stop token or the turn's token budget:

- **Greedy:** follow the child whose token is the target's argmax at the current node. The argmax at
  the last node is the correction or bonus token.
- **Sampled, sampled tree:** multi-draft residual rejection across siblings. Test the children in
  order: accept child `c` with `min(1, p(c) / q_c(c))`; on rejection, replace `p` with the normalized
  residual `max(0, p - q_c)`. If every child is rejected, draw the correction token from the
  residual. The emitted tokens are draws from the target's distribution.
- **Sampled, deterministic tree:** sample the target at the current node and follow the child that
  holds the sampled token. This is lossless because the tree does not depend on the target's samples.

`draft_tokens_evaluated` counts every sibling examined for a retained token. A leaf's bonus token
evaluates none. The acceptance-length histogram has 32 bins.

### Committing the accepted path

The accepted nodes `[0, n_1, n_2, ...]` need not occupy rows `0, 1, 2, ...`, so
`CacheStepReservation::CommitTreePath` compacts state before it narrows the step's reservation:

- **Paged KV and scale caches:** `DeviceInterface::CompactTableRows` copies node `n_j`'s slot
  `past + n_j` to `past + j` in every layer. Sliding-window layers resolve through the window ring's
  block table. The same launch moves the matching `aux_hidden_states` rows that condition the block
  drafter.
- **Fixed (recurrent) state:** `FixedStatePool` replays the causal-convolution and GatedDeltaNet
  transitions of the accepted nodes in root-to-leaf order. This needs a state-update capacity of at
  least the tree size plus the anchor: hybrid UBTree targets export `state_update_capacity=32`.

The drafter and every later step then see a linear sequence.

### Adaptive tree size

With `adaptive_tree_budget > 0`, a single request at its full budget chooses each round between the
`tree_budget`-node tree and its best `adaptive_tree_budget` nodes. The smaller tree's steps replay a
captured graph like the full ones. `TrimUbTreeProposal` cuts the built tree, so each round searches
the lattice once.

- The expected tokens of a tree are one plus its drafts' path probabilities at temperature 1.
- The full tree is verified only when its expected tokens exceed the smaller tree's by more than
  `adaptive_tree_cost_ratio` times a margin of 1.25 (`ORTGENAI_UBTREE_ADAPTIVE_MARGIN`).
  - `adaptive_tree_cost_ratio` is the round cost of the full tree relative to the smaller one; it is
    required when `adaptive_tree_budget` is set.
  - The margin discounts the drafter's overconfidence.
- The deterministic tree decides, so a sampled tree is drawn only after its size is fixed.
- `ORTGENAI_UBTREE_ADAPTIVE=0` disables the choice.

The ratio is configured rather than measured online. Step-time averages include eager and capturing
steps of a new graph shape, which once priced the smaller tree out for good.

### Copies of earlier text

With `copy_min_match > 0`, trees also draft from the request itself. `CopyDrafter` indexes the committed
tokens, prompt included. Where the last `copy_min_match` tokens occurred before, the tokens that followed
them are drafted as a path from the root, which shares the nodes that the tree already has.

- A first copy takes up to half of the nodes beside the best nodes of the drafter's tree. Once a copy
  kept eight tokens, or when 48 tokens match, copies take the whole tree.
- After two misses in a row, copies pause for 2, 4, ... 32 rounds. A match of 48 tokens ends a pause.
- Sampled turns take only copies that replace the tree. The target samples each token and follows the
  path while it agrees, so the output distribution stays that of the target.

The gain depends on the text: a source file repeated with an edit advances by up to 32 tokens per round,
and a conversation does not change. On SPEED-Bench qualitative, 1K and 8K prompts (27 requests, greedy, 31
nodes, RTX 5090) copies raised decoding from 449 to 474 tok/s.

### Runtime profiles

A runtime profile may overlay `adaptive_tree_budget` and ONNX Runtime entries of `session_options` in
`model.dflash2`, for trees and prompt kernels that depend on the GPU.

### Concurrent requests and long contexts

- `tree_budget_multibatch` caps the budget while more than one request decodes.
- `tree_budget_long_context` caps a single request's budget from 16K committed tokens on. `0`
  derives a cap for EXL3 trellis targets only; `ORTGENAI_UBTREE_LONG_KV_SINGLE_TILE=0` disables it.
- The tree kernels serve at most 32 query tokens per sequence across the whole batch. So a step that
  also carries a prefill chunk schedules only the anchor of every tree request, and the tree is
  drafted again the next step.

### Requirements and restrictions

- **Target graph.** It needs an `int32[num_tokens]` `tree_parent_ids` input bound to input 23 of
  every `PagedAttention` node, and to input 13 of every `VarlenCausalConvWithState` and
  `GatedDeltaNet` node of a hybrid model. `model.decoder.inputs.tree_parent_ids` names it.
  - The model builder adds it with `--extra_options tree_verification=true` (CUDA EP and paged
    attention).
  - The Engine refuses `tree_budget > 0` at construction if the input is missing. With the input but
    no `tree_budget`, steps stay linear and every row is fed `-2`.
- **Engine.**
  - Execution must be transactional, and the target must produce per-token logits.
  - A request verifies at most 31 draft nodes (32 rows with the anchor). Fixed-state targets allow at
    most `state_update_capacity - 1`, and the paged per-request query limit also applies.
  - Not available with an MTP head, which needs contiguous hidden states.
  - Prefix caching is unsupported: it defaults to off, and enabling it explicitly is rejected.
- **ONNX Runtime.** Tree-aware `PagedAttention` (and, for hybrids, the convolution and GatedDeltaNet
  kernels) on the CUDA EP.
- **Long prompts.** With `tree_budget > 0` the drafter does not rejoin mid-sequence. A ring drafter
  then ingests every prompt chunk instead of only its last window: about 1% more time to first token
  at 32K-100K tokens for a 30B target with a 2048-token drafter window on H200.

### Configuration

```jsonc
{
  "model": {
    "decoder": {
      "filename": "model.onnx",
      "inputs": { "tree_parent_ids": "tree_parent_ids", "...": "..." }
    },
    "dflash2": {
      "filename": "dflash2.onnx",
      "selector_top_k": 16,
      "tree_budget": 15,
      "tree_temperature": 1.5,
      "adaptive_tree_budget": 7,
      "adaptive_tree_cost_ratio": 1.22,
      "...": "..."
    }
  },
  "speculative": { "max_draft_tokens": 15 }
}
```

| `model.dflash2` key | Default | Range | Effect |
|---|---|---|---|
| `tree_budget` | `0` | 0-31 | Draft nodes per tree (verify rows minus one); `0` drafts linear paths |
| `supertree_width` | `12` | > 0 | Beam paths kept per depth |
| `tree_depth_bonus` | `0` | <= 0 | Added per depth to the selection score |
| `tree_temperature` | `1` | > 0 | Divides the lattice scores before ranking paths |
| `tree_tail_temperature` | `1` | > 0 | Sampled trees: sharpens (< 1) the distribution of each node's last child |
| `adaptive_tree_budget` | `0` | 0-31, < `tree_budget` | Smaller tree of the adaptive size choice; `0` is off |
| `adaptive_tree_cost_ratio` | | > 0 | Round cost of the full tree over the smaller one; required with `adaptive_tree_budget` |
| `copy_min_match` | `0` | 0, 4-48 | Matching tokens from which trees draft copies of earlier text; `0` is off |
| `tree_budget_multibatch` | `0` | 0-31 | Budget cap while more than one request decodes |
| `tree_budget_long_context` | `0` | 0-31 | Single-request cap from 16K tokens; `0` is automatic |

### Debugging

Set `ORT_GENAI_TRACE_SPECULATIVE=1` to print one `ubtree_target_row` record for each target row that a
greedy turn's acceptance walk visits: the root, then each accepted node, up to the row whose target
token matches no child. The other rows of the tree are verified but not traced, so a step prints fewer
records than it has packed nodes. A greedy step without drafts, such as the end of the prompt, prints
one record for its linear row. Sampled turns and linear draft paths print none. Each record holds the
position, the packed node (`-1` for a linear row), the target token and its logit, and the runner-up.
To find where a tree run diverges from a linear one, compare the records at the same absolute position
after the matching prefix.

Greedy outputs are lossless modulo near-ties: tree steps round differently from linear steps.
Compare long greedy generations over many prompts rather than one prompt. A single flipped near-tie
sends the continuation down a different path, with different acceptance.

---

## 6. API surface

### C

```c
OgaResult* OgaCreateMtpGenerator(const OgaModel* main_model, const OgaModel* mtp_model,
                                 const OgaGeneratorParams* params, OgaMtpGenerator** out);
OgaResult* OgaMtpGenerator_AppendTokens(OgaMtpGenerator*, const int32_t* input_ids, size_t count);
OgaResult* OgaMtpGenerator_GenerateNextToken(OgaMtpGenerator*);
bool       OgaMtpGenerator_IsDone(const OgaMtpGenerator*);
size_t     OgaMtpGenerator_GetSequenceCount(const OgaMtpGenerator*);
const int32_t* OgaMtpGenerator_GetSequenceData(const OgaMtpGenerator*);
size_t     OgaMtpGenerator_GetForwardCount(const OgaMtpGenerator*);
size_t     OgaMtpGenerator_GetAcceptCount(const OgaMtpGenerator*);
size_t     OgaMtpGenerator_GetTrialCount(const OgaMtpGenerator*);
OgaResult* OgaMtpGenerator_GetSpeculativeStats(const OgaMtpGenerator*, OgaSpeculativeStats** out);
void       OgaDestroyMtpGenerator(OgaMtpGenerator*);
```

Two `OgaGenerator` entry points support building an MTP-style loop by hand:

```c
OgaResult* OgaGenerator_SnapshotState(OgaGenerator*);
OgaResult* OgaGenerator_SetHiddenStates(OgaGenerator*, OgaTensor* hidden_states);
```

`OgaGenerator_SnapshotState` is a no-op for models without recurrent state;
`OgaGenerator_SetHiddenStates` is a no-op for models without a `hidden_states` input.

### C++

`OgaMtpGenerator` in [src/ort_genai.h](../src/ort_genai.h) is the usual RAII wrapper
(`Create`, `AppendTokens`, `GenerateNextToken`, `IsDone`, `GetSequenceCount`, `GetSequenceData`,
`GetForwardCount`, `GetAcceptCount`, `GetTrialCount`, `GetSpeculativeStats`). `OgaGenerator` gains
`SnapshotState()` and `SetHiddenStates()`.

### Python

```python
import onnxruntime_genai as og

main_model = og.Model(main_model_path)
mtp_model  = og.Model(mtp_model_path)

params = og.GeneratorParams(main_model)
params.set_search_options(max_length=1024, do_sample=False)

gen = og.MtpGenerator(main_model, mtp_model, params)
gen.append_tokens(prompt_tokens)          # numpy int32, 1-D
while not gen.is_done():
    gen.generate_next_token()

tokens = gen.get_sequence()               # numpy int32
stats  = gen.get_stats()                  # dict
```

`Generator` also gains `snapshot_state()` and `set_hidden_states(ndarray)` for building a
speculative loop in Python (see the reference implementation in
[examples/python/qwen-3.6-mtp.py](../examples/python/qwen-3.6-mtp.py)).

---

## 7. Statistics

Both runtimes report the same `SpeculativeStats` schema
([src/decoding/speculative_stats.h](../src/decoding/speculative_stats.h)), surfaced as a dict in Python and through
`OgaSpeculativeStatsGetCount` / `OgaSpeculativeStatsGetNumber` / `OgaSpeculativeStatsGetBool` in C.

| Group | Fields |
|---|---|
| Rounds | `rounds`, `completed_rounds`, `interrupted_rounds`, `active_rounds` |
| Draft tokens | `draft_tokens_proposed`, `draft_tokens_evaluated`, `draft_tokens_accepted` |
| Emitted tokens | `correction_tokens`, `bonus_tokens`, `tokens_queued`, `tokens_emitted`, `tokens_discarded`, `tokens_buffered` |
| Forwards | `draft_forward_passes`, `target_forward_passes` |
| Timings | `total_draft_ms`, `total_target_ms`, `total_reconciliation_ms`, `avg_draft_ms_per_token`, `avg_target_ms_per_round` |
| Derived | `acceptance_rate`, `avg_draft_tokens_per_round`, `mean_emitted_tokens_per_round`, `expected_tokens_per_round`, `target_baseline_ms_per_token`, `target_overhead_ratio`, `estimated_speedup`, `observed_speedup`, `formula_supported` |

`MtpGenerator` populates the counters plus `acceptance_rate`, `avg_draft_tokens_per_round` and
`mean_emitted_tokens_per_round`; timing fields are left zero. `MtpGenerator.get_stats()` in Python
additionally aliases `forwards`, `accepts` and `trials` for convenience.

The single most useful number is `acceptance_rate`. With `N` drafts per round and a per-token
acceptance probability `α`, the expected tokens per round is

$$
E[\text{tokens}] = \frac{1 - \alpha^{N+1}}{1 - \alpha}
$$

so speedup saturates quickly in `N` unless `α` is high — increasing `max_draft_tokens`
past the point where `α^N` decays only adds wasted head forwards.

---

## 8. Tuning knobs (MTP)

Both are read once at `MtpGenerator` construction, from the same generator parameters the
draft-model speculative path uses.

| Parameter | Set with | Default | Effect |
|---|---|---|---|
| `speculative.max_draft_tokens` | `SetSpeculativeNumber("max_draft_tokens", N)` | `4` | `N`, the number of chained draft tokens per round. For `N > 1`, `model.mtp.outputs.hidden_states` must name the feedback output exported with `mtp_emit_hidden=true`. `N` is capped at `state_window - 1` on a windowed-state model, whose verify forward is `N + 1` wide. |
| `search.chunk_size` | `SetSearchNumber("chunk_size", n)` | `256` on windowed-state models, `0` otherwise | Max tokens per prompt forward. Bounds the ORT activation arena (measured 54 GB chunked vs. 94 GB unchunked on a 2.8k-token prompt). `0` = single forward |

On a windowed-state model (`state_window > 1`) with at least one accepted draft, the
greedy path crops to the last accepted state and replays only that token with an `M=1` forward.
When no draft is accepted, it restores the snapshot and replays the committed token.

---

## 9. Choosing between the two

| | Draft model | MTP |
|---|---|---|
| Extra artifact | A second, smaller ONNX model | One extra decoder layer (`mtp.onnx`) |
| Draft cost | Full forward of the draft model | ~`1/num_layers` of a main forward |
| Batch / beams | General | `batch_size == 1`, `num_beams == 1` |
| Guided generation | Supported (`RunGuidanceRound`) | Not supported |
| Integration | Transparent: `og.Generator` + `model.draft` in config | Explicit: `og.MtpGenerator(main_model, mtp_model, params)` |
| Acceptance | Depends on how well the draft model tracks the target | Typically high — the head sees the target's own hidden state |

In the continuous-batching Engine, a block drafter (`model.dflash2`) drafts linear paths by default.
With a target that exposes `tree_parent_ids`, it can verify trees instead
([section 5](#5-ubtree-draft-tree-verification-engine)).

---

## 10. Testing

| Test | Coverage |
|---|---|
| [test/cpp/sampling_distribution_tests.cpp](../test/cpp/sampling_distribution_tests.cpp) | `ComputeSampledCategorical`, `FindNucleus`, the three logits penalties |
| [test/cpp/speculative_sampling_tests.cpp](../test/cpp/speculative_sampling_tests.cpp) | `ComputeAcceptProb`, sparse lookup/sampling, correction sampling, densification |
| [test/python/models/test_speculative_decoding.py](../test/python/models/test_speculative_decoding.py) | End-to-end draft-model speculative decoding, config validation, stats schema |
| [test/cpp/dflash2_config_test.cpp](../test/cpp/dflash2_config_test.cpp) (`*UbTree*`) | Tree config parsing and the `model.ubtree` alias, tree search (topology, normalization, temperature, best-first selection, trimming), sampled trees preserving the target distribution |
| [test/cpp/engine/engine_run_tests.cpp](../test/cpp/engine/engine_run_tests.cpp) (`DraftTree*`) | Greedy and sampled tree verification against a sequential reference, mixed batches, malformed trees, stop and budget truncation, rollback, MTP rejection |
| [test/cpp/engine/paged_key_value_cache_tests.cpp](../test/cpp/engine/paged_key_value_cache_tests.cpp), [test/cpp/engine/fixed_state_pool_tests.cpp](../test/cpp/engine/fixed_state_pool_tests.cpp) | Accepted-path compaction of paged and window-ring caches, tree-indexed recurrent replay |
| [test/python/test_onnxruntime_genai_hybrid_engine.py](../test/python/test_onnxruntime_genai_hybrid_engine.py) (`-k ubtree_cuda`) | Greedy parity of a real UBTree package with and without the drafter (`ORTGENAI_UBTREE_CUDA_MODEL`) |

When changing either runtime, the load-bearing invariant to test is **distributional equivalence to
plain decoding**, not token-for-token parity: a one-ULP difference can flip a top-k selection and
change the whole continuation. Compare teacher-forced logits/NLL over a fixed token sequence, and
run an identity control (the same model twice) first to confirm the noise floor is zero.
