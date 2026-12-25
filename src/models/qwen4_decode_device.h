// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Device-side contract of the Qwen3.8-Flash CUDA-graph decode loop, independent of CUDA, ORT and the Engine. The real
// implementation is Qwen4GraphEngine (qwen4_graph.h); the Engine-hosted executor (src/engine/qwen4_graph_executor.h)
// and its tests only see this interface.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "span.h"

namespace Generators {

inline constexpr int32_t kQwen4GuidanceDeadEnd = -1;
enum class Qwen4DecodeContinuation : uint8_t { Stop,
                                               LookAhead,
                                               AwaitCommit };

// The next run of a prompt that has `remaining` tokens left, with at most `limit` tokens per run. The runs are about
// equally long rather than full with a short one at the end: the host launches every run in about the same time, up to
// what the device needs for 1,000 tokens, and only a long run hides that.
inline size_t NextQwen4PromptRun(size_t remaining, size_t limit) {
  constexpr size_t kMultiple = 64;
  if (remaining <= limit) return remaining;
  const size_t runs = (remaining + limit - 1) / limit;
  const size_t equal = (remaining + runs - 1) / runs;
  return std::min(limit, (equal + kMultiple - 1) / kMultiple * kMultiple);
}

struct Qwen4PrefixState {
  virtual ~Qwen4PrefixState() = default;
  virtual bool IsResident() const = 0;
};

// A sampled DFlash2 proposal that cannot be turned into drafts: a malformed or incomplete lattice, greedy path or set of
// draft distributions, or one with non-finite scores. The draft samplers of Qwen4DecodeDevice::SampledDraftCallbacks
// throw it for such a proposal. It is recoverable: the device discards that slot's proposal and runs the slot's next step
// target-only, and the other slots keep their results. Device, ingestion and Request-state errors are not of this type and
// stay fatal.
struct Qwen4DraftProposalError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// Graph I/O of the fold model's com.microsoft::SpeculativePrefixCommit node (rc4 contract, ORT PR #33474). The op reads the
// persistent control state (fold.ctl, fold.ctx_commit) and always writes the updated state to two required outputs. The
// runtime binds each state output to the device buffer of the matching input (in place), otherwise the update is lost.
// Other fold inputs: fold.ctx_a (prefixes) and fold.ptrs (result ring address, ring size); output fold.tail_done is head_c.
inline constexpr const char* kQwen4FoldCtl = "fold.ctl";
// Speculative-tree verification input of a tree-capable target (int32 [batch * rows]; -2 marks a linear request).
inline constexpr const char* kQwen4TreeParentIds = "tree_parent_ids";
// The number of pending_state_update.* rows of each slot that the target applies to its recurrent states before the
// tokens.
inline constexpr const char* kQwen4PendingStateUpdateCount = "pending_state_update_count";
inline constexpr const char* kQwen4FoldCtxCommit = "fold.ctx_commit";
inline constexpr const char* kQwen4FoldCtxA = "fold.ctx_a";
inline constexpr const char* kQwen4FoldPtrs = "fold.ptrs";
inline constexpr const char* kQwen4FoldCtlOut = "fold.ctl_out";
inline constexpr const char* kQwen4FoldCtxCommitOut = "fold.ctx_commit_out";

// Throws std::runtime_error unless `input_name`, an input of the fold model, is one of the four inputs of that node. The
// engine owns a device buffer for each of them and for nothing else, so a package exported for an earlier contract (the rc3 node
// also took fold.ctx_b) is refused here, naming the input, instead of failing on a container lookup when the target is built.
inline void RequireQwen4FoldInput(std::string_view input_name) {
  if (input_name == kQwen4FoldCtl || input_name == kQwen4FoldCtxCommit || input_name == kQwen4FoldCtxA ||
      input_name == kQwen4FoldPtrs) {
    return;
  }
  throw std::runtime_error("qwen4_graph: the fold model has the input '" + std::string(input_name) +
                           "', which is not an input of the SpeculativePrefixCommit contract of ORT #33474 (" + kQwen4FoldCtl +
                           ", " + kQwen4FoldCtxCommit + ", " + kQwen4FoldCtxA + ", " + kQwen4FoldPtrs +
                           "); export the model package again for that contract");
}

// Throws std::runtime_error unless a fold model declares all four required fold.* inputs (fold.ctl, fold.ctx_commit,
// fold.ctx_a, fold.ptrs), no unknown fold.* inputs, and both required state outputs (fold.ctl_out, fold.ctx_commit_out).
inline void RequireQwen4FoldContract(std::span<const std::string> input_names,
                                     std::span<const std::string> output_names) {
  for (const auto& name : input_names) {
    if (name.rfind("fold.", 0) == 0) {
      RequireQwen4FoldInput(name);
    }
  }
  for (const char* required_in : {kQwen4FoldCtl, kQwen4FoldCtxCommit, kQwen4FoldCtxA, kQwen4FoldPtrs}) {
    if (std::find(input_names.begin(), input_names.end(), required_in) == input_names.end()) {
      throw std::runtime_error(std::string("qwen4_graph: the fold model is missing the required input '") + required_in +
                               "' of the SpeculativePrefixCommit contract of ORT #33474 (" + kQwen4FoldCtl + ", " +
                               kQwen4FoldCtxCommit + ", " + kQwen4FoldCtxA + ", " + kQwen4FoldPtrs +
                               "); export the model package again for that contract");
    }
  }
  for (const char* required_out : {kQwen4FoldCtlOut, kQwen4FoldCtxCommitOut}) {
    if (std::find(output_names.begin(), output_names.end(), required_out) == output_names.end()) {
      throw std::runtime_error(std::string("qwen4_graph: the fold model is missing the required state output '") +
                               required_out + "' of the SpeculativePrefixCommit contract of ORT #33474 (" +
                               kQwen4FoldCtlOut + ", " + kQwen4FoldCtxCommitOut +
                               "); export the model package again for that contract");
    }
  }
}

// The fold input a state output is bound in place over; nullptr when `output_name` is not a state output.
inline const char* Qwen4FoldStateInput(std::string_view output_name) {
  if (output_name == kQwen4FoldCtlOut) return kQwen4FoldCtl;
  if (output_name == kQwen4FoldCtxCommitOut) return kQwen4FoldCtxCommit;
  return nullptr;
}

// How the walk of a tree verify step (UBTree) went. It commits the accepted root-to-leaf path as a chain cycle commits its
// accepted prefix, but the drafts it examined and the kind of its last token do not follow from the accepted count.
struct Qwen4TreeVerification {
  std::array<int, 8> examined{};  // drafts compared with the target up to and including the i-th produced token
  // The last produced token is itself a draft, confirmed but not followed: a stop token, or the last token that the turn
  // may still produce.
  bool ends_on_draft{};
  bool ends_past_leaf{};  // the last token follows a row without drafts below it: a bonus, not a correction
};

// What one draft -> verify -> commit cycle published. The verify step ran the target on [pending token, draft0, ...,
// draft(R-2)], R = 2 .. 8 rows: pred0..pred7 are the target's greedy predictions at each verify row (those past row R - 1 are
// unused). The longest matching prefix of drafts is accepted (accepted_count in 0 .. R - 1; 1 + accepted_count tokens are
// committed, and the bank ring advances by 1 + accepted_count, or by one bank when the compact replay ping-pongs between two).
struct Qwen4CycleRecord {
  int64_t pred0{};
  int64_t pred1{};
  int64_t pred2{};
  int64_t pred3{};
  int64_t pred4{};
  int64_t pred5{};
  int64_t pred6{};
  int64_t pred7{};
  bool accepted{};
  int accepted_count{};
  int proposed_count{1};
  int draft_forward_count{1};     // independent drafter executions, or the shared count when draft_forward_shared is true
  bool draft_forward_shared{};    // one batched drafter execution serves all records with this flag
  size_t target_forward_group{};  // records of the same target Run share a group (the first physical slot of that Run)
  int64_t new_pending{};          // device view after the commit (checked against the host ledger)
  int64_t new_length{};
  std::optional<Qwen4TreeVerification> tree;  // of a tree verify step

  size_t TokenCount() const {
    return accepted_count > 0 ? static_cast<size_t>(1 + accepted_count) : (accepted ? 2 : 1);
  }
};

// The walk of one verified tree. Rows are topological: row 0 is the root and parents[row] < row.
struct Qwen4TreeWalk {
  std::vector<int32_t> path;    // accepted rows, root first
  std::vector<int32_t> tokens;  // the token after each row of the path
  Qwen4TreeVerification verification;
};

// Decides the token after `row` given the rows of its children in row order, and sets `accepted` to the index of the
// child that token confirms (-1: none).
using Qwen4TreeNodeVerifier = std::function<int32_t(int row, std::span<const int> children, int& accepted)>;

// Walks the tree from its root along the confirmed children and stops at the first row without one, at a stop token, or
// with `max_tokens` (1 .. 8) tokens. It asks for no token beyond those: every one a sampled turn draws advances the random
// stream that a later turn of the request continues.
Qwen4TreeWalk WalkQwen4Tree(std::span<const int32_t> parents, size_t max_tokens, const Qwen4TreeNodeVerifier& verify_node,
                            const std::function<bool(int32_t)>& is_stop);

struct Qwen4DecodeStats {
  size_t cycles{};
  size_t accepted{};
  size_t tokens{};
};

// The loop the Engine executor drives. Single-threaded: every method runs on the Engine owner thread.
class Qwen4DecodeDevice {
 public:
  // The target logits of a row: all of them in token order, or, with `tokens`, only the largest ones in decreasing order.
  // The device passes the latter to sampled turns alone, and then at least their top_k entries.
  struct LogitsRow {
    LogitsRow(std::span<const float> row) : logits{row} {}
    LogitsRow(const std::vector<float>& row) : logits{row} {}
    LogitsRow(std::span<const float> largest, std::span<const int32_t> tokens_of_largest)
        : logits{largest}, tokens{tokens_of_largest} {}
    operator std::span<const float>() const noexcept { return logits; }
    std::span<const float> logits;
    std::span<const int32_t> tokens;
  };
  using TokenSampler = std::function<int32_t(const LogitsRow&)>;
  struct SampledDraftVerification {
    int32_t token{};
    bool accepted{};
    bool is_stop{};
  };
  using LatticeDraftSampler = std::function<void(
      size_t top_k, std::span<const int32_t> candidate_ids, std::span<const float> scores,
      size_t steps, std::vector<int32_t>& out_tokens,
      std::vector<std::vector<int32_t>>& out_dist_indices,
      std::vector<std::vector<float>>& out_dist_probs)>;
  using DistributionDraftSampler = std::function<int32_t(
      std::span<const int32_t> indices, std::span<const float> probs)>;
  using DraftVerifier = std::function<SampledDraftVerification(
      const LogitsRow& logits, int32_t draft_token,
      std::span<const int32_t> draft_indices, std::span<const float> draft_probs)>;
  // The turn's sampled target distribution of one logits row (after temperature, top-k and top-p): sparse ids and
  // probabilities summing to one.
  using TargetDistribution = std::function<void(const LogitsRow& logits, std::vector<int32_t>& indices,
                                                std::vector<float>& probs)>;
  // A uniform draw in [0, 1) from the turn's sampling generator.
  using UniformSampler = std::function<float()>;
  // The request's draft generator (owned by the request, reseeded with it): hybrid tree proposals draw from it.
  using DraftRng = std::function<std::mt19937&()>;
  // Whether a token ends the turn: a tree walk stops before following a stop token.
  using StopToken = std::function<bool(int32_t)>;
  struct SampledDraftCallbacks {
    LatticeDraftSampler sample_lattice;
    DistributionDraftSampler sample_distribution;
    DraftVerifier verify_draft;
    // Tree verification (recursive rejection over a node's children) needs the target distribution itself.
    TargetDistribution target_distribution;
    UniformSampler uniform;
    DraftRng draft_rng;
    StopToken is_stop;
    float temperature{1.0f};
    int top_k{0};
    float top_p{1.0f};
    explicit operator bool() const noexcept { return static_cast<bool>(verify_draft); }
  };
  virtual ~Qwen4DecodeDevice() = default;
  virtual bool SupportsSampling() const { return false; }
  virtual void SetTokenSampler(size_t slot, TokenSampler sampler) {
    if (sampler) throw std::logic_error("This Qwen device does not support sampling.");
    (void)slot;
  }
  virtual void SetSampledDraftCallbacks(size_t slot, SampledDraftCallbacks callbacks) {
    (void)slot;
    (void)callbacks;
  }
  virtual int32_t SelectPendingToken(size_t slot) { return PendingTokenSlot(slot); }

  // Fatal execution invalidates mutable state across Engine leases; reset does not recover it.
  virtual void MarkContextFailed() noexcept {}
  virtual bool ContextIsHealthy() const noexcept { return true; }
  virtual bool PrefixCachingEnabled() const { return false; }
  virtual bool ShouldCapturePrefix(size_t remaining) const { return remaining == 0; }
  virtual std::shared_ptr<const Qwen4PrefixState> CapturePrefix() { return nullptr; }
  virtual void RestorePrefix(const Qwen4PrefixState&, std::span<const int32_t>) {
    throw std::logic_error("This Qwen device does not support prefix restoration.");
  }

  // Largest sequence (prompt + generated) the fixed KV store holds is MaxSequenceLength() = Capacity() - ReservedTail().
  virtual int Capacity() const = 0;
  virtual bool MtpEnabled() const = 0;

  // Waits for every enqueued cycle, then clears all state: the device is empty (length 0) afterwards.
  virtual void Reset() = 0;
  // Waits for every enqueued cycle without clearing anything; must not throw.
  virtual void Drain() noexcept = 0;

  // Ingests prompt tokens and leaves PendingToken() = the greedy token after the last ingested one. Consecutive calls
  // continue the same prompt; every chunk but the last has an even size unless PrefillChunkTokens() says otherwise. Only
  // valid before BeginDecode. Synchronous.
  virtual void PrefillChunk(std::span<const int32_t> tokens) = 0;
  virtual int32_t PendingToken() const = 0;
  // Size of the prompt chunks the device ingests most efficiently (the fast prefill keeps one dense chunk resident); 0 when
  // it has no preference. The executor then delivers prompts in chunks of this size, any chunk size being valid.
  virtual size_t PrefillChunkTokens() const { return 0; }
  // Announces the total prompt length (0 = unknown) of the turn that the following PrefillChunk() calls ingest in
  // chunks. Call it after Reset() and before the first chunk; Reset() and BeginDecode() drop it. The device hands it to
  // the ORT QMoE kernels with every prompt chunk instead of the length seen so far. This replaces publishing
  // ORT_QMOE_PREFILL_TOTAL_TOKENS from the caller: the device never reads that variable, and the caller never touches
  // the process environment.
  virtual void ExpectPrefillTokens(size_t total_tokens) { (void)total_tokens; }
  // The same for the turn of `slot` of a multi-slot device: the length is that slot's own state, so the prompts of
  // several slots that are ingested in interleaved chunks never see each other's length. Call it after ResetSlot(slot)
  // and before the first PrefillChunkSlot(slot, ...); ResetSlot(slot) and BeginDecodeSlot(slot, ...) drop it. The device
  // hands it to ORT only with the Runs that ingest a chunk of that slot. Slot 0 of a single-slot device is
  // ExpectPrefillTokens().
  virtual void ExpectPrefillTokensSlot(size_t slot, size_t total_tokens) {
    if (slot != 0) throw std::logic_error("Single-slot device only supports slot 0.");
    ExpectPrefillTokens(total_tokens);
  }
  // Optional hint providing the next prompt chunk and its two preceding context tokens so staged host PLE
  // gathering can overlap behind the current chunk's GPU execution.
  virtual void HintNextPrefillPle(std::span<const int32_t> next_tokens, int32_t ctx0, int32_t ctx1) {
    (void)next_tokens;
    (void)ctx0;
    (void)ctx1;
  }

  // Starts decoding after the prompt: hands the prompt state over to the decode state (fast prefill), prepares the head and,
  // when `run_cycle`, enqueues the first cycle. A single-slot session returns the first token before this call.
  virtual void BeginDecode(bool run_cycle) = 0;
  // The tokens that the slot's turn may still produce, announced before WaitCycle: the walk of a tree verify step, which
  // draws the tokens of a sampled turn on the host, stops there.
  virtual void SetTokenBudget(size_t slot, size_t tokens) {
    (void)slot;
    (void)tokens;
  }
  // Spins on the pinned record of the cycle in flight. Throws when the device reports a validation failure.
  virtual Qwen4CycleRecord WaitCycle() = 0;
  // Commits `record` on the host and, when `want_more`, enqueues the next cycle (look-ahead).
  virtual void Advance(const Qwen4CycleRecord& record, bool want_more) = 0;
  // Throws when the device accumulated a validation error over the decode: from the target and, outside the fold
  // stack, from the standalone head, whose status the cycle record does not carry. Valid once BeginDecode ran, also
  // right after Drain() while the record of the last cycle is still unconsumed (cancellation, stop string): it
  // synchronizes the stream itself, so the error of a cycle nobody waited for is reported here instead of being
  // cleared by the next Reset() or ResetSlot(). A device with several slots reports the error of every slot that
  // started a decode, not only slot 0's; the executor calls it, after Drain(), before it resets a slot.
  virtual void CheckDecodeStatus() {}

  // Positions at the end of the KV store that are never filled: a verify step of R rows writes R rows past the committed length,
  // and no device keeps fewer than kReservedTail free. A device that verifies more rows reports a larger ReservedTail().
  static constexpr int kReservedTail = 4;
  virtual int ReservedTail() const { return kReservedTail; }
  // The tail can leave nothing (a store smaller than the rows one verify step writes): 0 then, never a wrapped negative count.
  size_t MaxSequenceLength() const {
    const int room = Capacity() - ReservedTail();
    return room > 0 ? static_cast<size_t>(room) : 0;
  }

  // Multi-slot / batched execution contract (defaults to single-slot slot 0).
  virtual size_t MaxBatchSize() const { return 1; }

  virtual void ResetSlot(size_t slot) {
    if (slot != 0) throw std::logic_error("Single-slot device only supports slot 0.");
    Reset();
  }
  virtual void PrefillChunkSlot(size_t slot, std::span<const int32_t> tokens) {
    if (slot != 0) throw std::logic_error("Single-slot device only supports slot 0.");
    PrefillChunk(tokens);
  }
  virtual void PrefillChunksContiguous(size_t first_slot,
                                       std::span<const std::span<const int32_t>> chunks) {
    for (size_t i = 0; i < chunks.size(); ++i) {
      PrefillChunkSlot(first_slot + i, chunks[i]);
    }
  }
  virtual int32_t PendingTokenSlot(size_t slot) const {
    if (slot != 0) throw std::logic_error("Single-slot device only supports slot 0.");
    return PendingToken();
  }
  virtual void BeginDecodeSlot(size_t slot, bool want_more) {
    if (slot != 0) throw std::logic_error("Single-slot device only supports slot 0.");
    BeginDecode(want_more);
  }
  virtual void EnqueueBatchDecode(std::span<const size_t> active_slots) {
    (void)active_slots;
  }
  virtual void WaitBatchDecode(std::span<const size_t> active_slots,
                               std::span<Qwen4CycleRecord> records) {
    if (active_slots.size() == 1 && active_slots[0] == 0 && !records.empty()) {
      records[0] = WaitCycle();
      return;
    }
    throw std::logic_error("Single-slot device does not implement WaitBatchDecode for multiple slots.");
  }
  virtual void AdvanceBatchDecode(std::span<const size_t> active_slots,
                                  std::span<const Qwen4CycleRecord> records,
                                  std::span<const Qwen4DecodeContinuation> continuation,
                                  bool defer_next_cycle = false) {
    (void)defer_next_cycle;
    if (active_slots.size() == 1 && active_slots[0] == 0 && !records.empty() && !continuation.empty()) {
      Advance(records[0], continuation[0] == Qwen4DecodeContinuation::LookAhead);
      return;
    }
    throw std::logic_error("Single-slot device does not implement AdvanceBatchDecode for multiple slots.");
  }
};

// Host mirror of the device loop's committed state: how many tokens are committed and which recurrent bank of the ring the
// next target step reads. A target step reading bank k writes its committed state into bank (k + step) % num_banks (step = rows
// committed, 1 .. max_step), so a ring of max_step + 1 banks holds the bank being read, the mid-states of the step and the
// result (kBanks = 3 for the S=2 verify). The compact replay (SetCompactPingPong) instead reads the committed state of one bank
// and writes the state after the accepted rows into the other, so two banks that swap on every step suffice for any row count.
class Qwen4DecodeLedger {
 public:
  static constexpr int kBanks = 3;

  explicit Qwen4DecodeLedger(int capacity, int num_banks = kBanks)
      : capacity_{capacity}, num_banks_{num_banks}, max_step_{static_cast<size_t>(num_banks - 1)} {}

  void SetNumBanks(int num_banks) {
    num_banks_ = num_banks;
    max_step_ = static_cast<size_t>(num_banks - 1);
    ping_pong_ = false;
  }
  void SetCompactPingPong(bool enabled, int max_step) {
    ping_pong_ = enabled;
    num_banks_ = enabled ? 2 : (max_step + 1);
    max_step_ = static_cast<size_t>(max_step);
  }
  int NumBanks() const { return num_banks_; }

  void Reset() {
    bank_ = 0;
    length_ = 0;
  }

  int Bank() const { return bank_; }
  size_t Length() const { return length_; }

  void SetBank(int bank) {
    if (bank < 0 || bank >= num_banks_)
      throw std::out_of_range("qwen4_graph: invalid ledger bank " + std::to_string(bank));
    bank_ = bank;
  }

  // Commits `step` rows (1 .. max_step_).
  void Advance(size_t step) {
    if (step < 1 || step > max_step_)
      throw std::logic_error("qwen4_graph: a step commits 1 to " + std::to_string(max_step_) + " rows, not " +
                             std::to_string(step));
    bank_ = ping_pong_
                ? static_cast<int>((static_cast<size_t>(bank_) + 1) % static_cast<size_t>(num_banks_))
                : static_cast<int>((static_cast<size_t>(bank_) + step) % static_cast<size_t>(num_banks_));
    length_ += step;
  }

  // Commits `rows` prompt rows at once (the dense prefill: no bank rotation, the hand-off writes bank 0).
  void AdvancePrompt(size_t rows) {
    if (bank_ != 0) throw std::logic_error("qwen4_graph: a dense prompt chunk needs the committed bank 0");
    length_ += rows;
  }

  // Throws unless `rows` more positions fit. `tail` extra positions must stay free (see kReservedTail).
  void RequireRoom(size_t rows, const char* what, size_t tail = 0) const {
    if (length_ + rows + tail > static_cast<size_t>(capacity_))
      throw std::runtime_error(std::string("qwen4_graph: ") + what + " exceeds the KV capacity of " + std::to_string(capacity_));
  }

  // The device published its own committed length; it must equal the host's.
  void CheckDeviceLength(int64_t device_length) const {
    if (static_cast<int64_t>(length_) != device_length)
      throw std::runtime_error("qwen4_graph: device length " + std::to_string(device_length) + " differs from host length " +
                               std::to_string(length_));
  }

 private:
  int capacity_;
  int num_banks_{kBanks};
  size_t max_step_{kBanks - 1};
  bool ping_pong_{false};
  int bank_{};
  size_t length_{};
};

}  // namespace Generators
