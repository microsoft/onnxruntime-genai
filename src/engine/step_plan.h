// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace Generators {

struct Request;
struct PrefixCacheMatch;
struct MediaItem;

using StepTransactionId = uint64_t;

struct StepPlanningConsistencyError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// Thrown while preparing a step when the device memory backing the step's cache pages could not be
// obtained and every provisional mapping has been rolled back. No committed state changed, so the
// Engine rolls back the transaction and defers the step instead of failing.
struct StepCapacityDeferredError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// Upper bound on the speculative drafts a single request may attach to one decode step. Tree
// verification (UBTree) may verify up to 31 drafts because the tree-aware recurrent operators
// capture up to 32 tokens; linear speculative paths verify at most a 16-token block (a DFlash 2
// drafter's anchor and 15 drafts).
inline constexpr size_t kMaxDraftTokensPerStep = 31;
inline constexpr size_t kMaxLinearDraftTokensPerStep = 15;
inline constexpr size_t kMaxGeneratedTokensPerStep = kMaxDraftTokensPerStep + 1;
// Grammar-forced tokens a step publishes at most (guidance fast-forward): the historical 8-token step.
inline constexpr size_t kMaxGrammarCommitTokensPerStep = 8;

// Model-specific verification ceiling used to size persistent per-step buffers and reservations,
// so models without tree verification do not pay for the 32-token tree ceiling.
inline constexpr size_t MaxDraftTokensPerStepCeiling(bool tree_verification) {
  return tree_verification ? kMaxDraftTokensPerStep : kMaxLinearDraftTokensPerStep;
}

// The most drafts a request may verify in a step that `decoding_requests` requests decode: none above
// `max_drafting_requests` (when positive), else max_verify_rows / decoding_requests - 1 (when max_verify_rows is
// positive), so the step's rows over all requests stay within max_verify_rows; otherwise unlimited. The limits only
// remove drafts: with more than max_verify_rows requests every one still decodes its anchor row, and the step exceeds
// max_verify_rows by those rows alone. The Engine applies the cap when it drafts and the scheduler again to the batch it
// selects, which can hold other requests.
inline size_t Dflash2ConcurrencyDraftCap(size_t decoding_requests, int max_drafting_requests, int max_verify_rows) {
  if (decoding_requests == 0) return std::numeric_limits<size_t>::max();
  if (max_drafting_requests > 0 && decoding_requests > static_cast<size_t>(max_drafting_requests)) return 0;
  if (max_verify_rows > 0) {
    const size_t rows = static_cast<size_t>(max_verify_rows) / decoding_requests;
    return rows > 0 ? rows - 1 : 0;
  }
  return std::numeric_limits<size_t>::max();
}

// The draft nodes that `decoding_requests` requests share with model.dflash2.shared_tree_budget: all rows of the step but the one
// that every request verifies anyway. 0 when there is nothing to share.
inline size_t SharedTreeNodes(size_t decoding_requests, int max_drafting_requests, int max_verify_rows) {
  if (decoding_requests < 2 || max_verify_rows <= 0 ||
      Dflash2ConcurrencyDraftCap(decoding_requests, max_drafting_requests, max_verify_rows) == 0) {
    return 0;
  }
  return static_cast<size_t>(max_verify_rows) - decoding_requests;
}

// The depth that every request drafts for a shared tree budget: one and a half times its equal share of the rows. Sharing gains
// little without room for a deeper tree.
inline size_t SharedTreeDepth(size_t decoding_requests, int max_verify_rows) {
  const size_t rows = static_cast<size_t>(max_verify_rows);
  return (3 * rows + 2 * decoding_requests - 1) / (2 * decoding_requests) - 1;
}

// A non-negative integer from the environment variable `name`, else `fallback`.
inline int EnvLimitOr(const char* name, int fallback) {
  const char* v = std::getenv(name);
  if (v == nullptr || *v == '\0') return fallback;
  const int parsed = std::atoi(v);
  return parsed >= 0 ? parsed : fallback;
}

// The configured multi-request draft limits {max_drafting_requests, max_verify_rows} (Config::Model::Dflash2), each
// overridable by ORTGENAI_DFLASH2_MAX_DRAFTING_REQUESTS / ORTGENAI_DFLASH2_MAX_VERIFY_ROWS.
inline std::pair<int, int> Dflash2ConcurrencyLimits(int max_drafting_requests, int max_verify_rows) {
  return {EnvLimitOr("ORTGENAI_DFLASH2_MAX_DRAFTING_REQUESTS", max_drafting_requests),
          EnvLimitOr("ORTGENAI_DFLASH2_MAX_VERIFY_ROWS", max_verify_rows)};
}

enum class StepOutcomeKind {
  NoWork,
  PreparationProgress,
  CapacityDeferred,
  UnserviceableRequest,
  Committed,
  RetryableBatchAbort,
  ExecutionCapacityExceeded,
  ExecutionContractFailure,
  FatalExecutionFailure,
};

enum class ExecutionFailureKind {
  RetryableAbort,
  CapacityExceeded,
  Unknown,
};

struct StepOutcome {
  StepOutcomeKind kind{StepOutcomeKind::NoWork};
  StepTransactionId transaction_id{};
  const void* request_id{};
};

struct StepPlanningResult {
  bool executable{};
  bool capacity_deferred{};
  const void* unserviceable_request_id{};
  StepOutcome outcome;
  std::shared_ptr<Request> preparation_request;
  std::shared_ptr<MediaItem> preparation_item;
};

struct RequestStepPlan {
  std::shared_ptr<Request> request;
  const void* request_id{};
  int64_t sequence_length_before{};     // Search length before this transaction appends a token.
  size_t unprocessed_token_count{};     // Prompt chunk, or a decode row's unread tokens plus drafts.
  size_t draft_token_count{};           // Trailing speculative tokens of that count, verified this step.
  size_t packed_token_offset{};         // First row for this request in the flat varlen input.
  size_t logits_row_index{};            // Last packed row; its logits produce this request's next token.
  size_t target_cache_slots{};          // Committed KV slots required after the model run succeeds.
  size_t whole_sequence_cache_slots{};  // KV slots the whole sequence needs; admitted and reserved on this.
  bool is_prefill{};
  bool newly_admitted{};
  size_t scheduling_order{};  // Logical scheduler order before physical execution ordering.
  // Nonzero when this row starts a turn or counts as served for spare chunk tokens; CommitStep()
  // records it.
  uint64_t chunk_service_stamp{};
  std::shared_ptr<const PrefixCacheMatch> prefix_match;

  // Reads more than one token plus its drafts: a prefill chunk, or a decode row reading committed
  // tokens (guidance fast-forward) it has not read yet. Such a row selects one logits row, not one
  // per token.
  bool ReadsSeveralCommittedTokens() const { return unprocessed_token_count > draft_token_count + 1; }
};

// Fixed decoder-state demand for a step, planned atomically with the paged-block demand so the
// Engine can prove the reservation matches the plan before any state is published. Row order
// mirrors StepPlan::requests exactly. `required` is false (and every count zero) when the model has
// no fixed groups, which keeps the dense paged path unchanged.
struct FixedStateResourcePlan {
  bool required{};          // The plan needs fixed slots this step (the model has fixed groups).
  size_t row_count{};       // Fixed rows the reservation must expose, one per scheduled request.
  size_t new_slot_count{};  // Rows that admit a fresh request and consume a free fixed slot.
  size_t staging_bytes{};   // Input/output binding footprint; direct views overlap persistent banks.
};

struct StepPlan {
  StepTransactionId transaction_id{};
  std::vector<RequestStepPlan> requests;
  size_t scheduled_request_limit{};  // Provisional rows cache feasibility may select.
  size_t token_count{};
  size_t proposed_block_table_columns{};
  FixedStateResourcePlan fixed_state;
  bool graph_capture_eligible{};
  // Set for a step whose requests share one tree budget (model.dflash2.shared_tree_budget): its rows over all requests, and the
  // most that one request can have. How many each request verifies changes from step to step, so a captured graph may depend on
  // these two only.
  size_t shared_rows{};
  size_t max_shared_rows_per_request{};

  bool Empty() const { return requests.empty(); }
};

class EngineStepError : public std::runtime_error {
 public:
  EngineStepError(StepOutcome outcome, std::string message)
      : std::runtime_error{std::move(message)},
        outcome_{outcome} {}

  const StepOutcome& Outcome() const { return outcome_; }

 private:
  StepOutcome outcome_;
};

}  // namespace Generators
