// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <array>
#include <limits>
#include <string>
#include <vector>

#include "generator/generators.h"
#include "request_status.h"
#include "engine_invariants.h"
#include "step_plan.h"
#include "turn_policy.h"
#include "media.h"
#include "../decoding/speculative_sampling.h"

/**
 * @file request.h
 * @brief Defines the request class that manages the state for each incoming user request.
 *        It handles the lifecycle of a request, from creation to completion.
 */

namespace Generators {

namespace test {
struct EngineRunTestAccess;
struct RequestGuidanceTestAccess;
}  // namespace test

struct Request;
struct ScheduledRequests;
struct Tokenizer;
class StopStringController;

// Resident-session policy. Everything here outlives a single turn.
struct RequestOptions {
  // Total tokens (prompt plus generated, across every turn) the Request may ever reach. Defaults to
  // model-configured search.max_length capped by a nonzero Engine max_request_length.
  std::optional<size_t> max_session_tokens;
};

// Per-turn generation policy. Every field is unset by default, and an unset field means "use the
// model-configured default for this turn" -- never "keep whatever the previous turn used". A
// caller may reuse one options object across turns; the Request itself never makes these sticky.
struct TurnOptions {
  std::weak_ptr<Request> request;
  std::optional<size_t> max_generated_tokens;
  std::optional<size_t> min_generated_tokens;
  std::optional<bool> do_sample;
  std::optional<float> temperature;
  std::optional<float> top_p;
  std::optional<int> top_k;
  std::optional<float> repetition_penalty;
  std::optional<int> no_repeat_ngram_size;
  // Seed is the one deliberate exception to non-sticky resolution. Unset means "continue the
  // Request's existing host and device RNG streams"; set means "reseed both streams for this turn".
  // Zero is a valid deterministic seed, which is why clearing is a distinct operation rather than a
  // sentinel value.
  std::optional<uint64_t> seed;
  // Copied UTF-8 stop strings for this turn. Empty means stop strings are disabled (or, when set on
  // an already-configured turn, cleared). Bounds and UTF-8 validity are enforced by
  // OgaTurnOptionsSetStopStrings (via StopStringMatcher) before this is populated.
  std::vector<std::string> stop_strings;
  // Copied whole-turn grammar. Both empty means no whole-turn guidance; guidance is never
  // inherited from a previous turn or from model/Request state.
  std::string guidance_type;
  std::string guidance_data;
  // Appends the forced span the whole-turn grammar produces instead of sampling it one token per
  // step. Opt-in because the grammar tokenizes forced text itself, so token IDs, and therefore later
  // output, may differ from a turn without it.
  bool guidance_fast_forward{};
  // The marker-scoped grammar is owned by these options and is mutually exclusive with
  // whole-turn guidance. Keeping all three values together prevents partial configurations.
  struct DelimitedGuidance {
    int32_t opening_token;
    int32_t closing_token;
    std::string grammar;
  };
  std::optional<DelimitedGuidance> delimited_guidance;

  void ValidateOwnerThread() const;
  // Restores every option to its unset state, leaving the bound Request alone.
  void Reset();
};

struct RequestStepResult {
  int32_t token{};
  bool token_appended{};
  bool done{};
  GenerationFinishReason finish_reason{GenerationFinishReason::None};
  // Caller-facing index into the turn's stop-string list, or -1 unless this step's committing
  // token completed a match (finish_reason == StopString).
  int32_t matched_stop_string_index{-1};
  std::array<int32_t, kMaxGeneratedTokensPerStep> visible_tokens{};
  size_t visible_token_count{};
  // Internal commit feedback, independent of stop buffering and caller event-drain rate.
  size_t candidates_consumed{};
  size_t tokens_appended{};
  // A grammar-forced EOS that ended the turn. `token` cannot carry it: the step may already have
  // appended its sampled token there.
  std::optional<int32_t> forced_eos_token;
};

struct RequestTurnAdmission {
  // Declared (not defaulted) because pending_stop_controller's deleter needs the complete
  // StopStringController type, which this header only forward-declares; defined in request.cpp,
  // which includes stop_string_controller.h.
  ~RequestTurnAdmission();

  RequestStatus status{RequestStatus::Unassigned};
  size_t host_token_count{};
  int64_t prompt_sequence_length{};
  int64_t processed_sequence_length{};
  bool transaction_started{};
  // This turn's fully resolved generation policy. Built and validated before the attempt starts and
  // installed by Request::CommitTurnAdmission(). Value-initialized (an inert greedy policy) so it
  // is never indeterminate between constructing the admission and assigning the resolved policy.
  EffectiveTurnPolicy policy{};
  // The complete stop controller this turn will have once committed (null when the turn has no
  // stop strings). The caller builds this -- including any tokenizer/stream construction, which
  // can throw -- before starting this admission attempt, so it is never itself a source of
  // mutation-after-partial-failure. It is moved into Request's live stop_controller_ only by
  // Request::CommitTurnAdmission(); Request::RollbackTurnAdmission() and this struct's own
  // destructor otherwise simply discard it, leaving whatever stop_controller_ the Request had
  // before this attempt (from a prior committed turn, or null) completely untouched.
  std::unique_ptr<StopStringController> pending_stop_controller;
  // This turn's guidance processor, or null for an unguided turn. Built by the caller under exactly
  // the same pre-mutation rules as pending_stop_controller: grammar validation, cache acquisition,
  // and processor construction all happen before the attempt begins, so an invalid grammar leaves
  // the previous completed turn's Request entirely reusable.
  std::unique_ptr<ConstrainedLogitsProcessor> pending_guidance;
};

struct RequestTurnCounters {
  uint64_t prompt_tokens{};
  uint64_t generated_tokens{};
};

// Fully prepared Request-local state for an externally requested rewind. Engine prepares this
// before releasing cache ownership, then publishes it through Request::CommitRewind at a no-throw
// boundary.
struct RequestRewindState {
  RequestRewindState();
  RequestRewindState(RequestRewindState&&) noexcept;
  RequestRewindState& operator=(RequestRewindState&&) noexcept;
  ~RequestRewindState();

  std::unique_ptr<Search> search;
  size_t sequence_length{};
  size_t retained_turn_count{};
};

/**
 * @class Request
 * @brief Manages the state and lifecycle of a user request within the engine.
 *
 * The Request class tracks the progress of a user request, including its status,
 * input tokens, and generated outputs. It provides interfaces for adding tokens,
 * querying newly generated tokens, and interacting with the engine. Requests are
 * processed concurrently by the Engine, which dynamically batches them for efficient
 * model execution.
 */
struct Request : std::enable_shared_from_this<Request>,
                 LeakChecked<Request>,
                 ExternalRefCounted<Request> {
  /**
   * @brief Constructs a Request bound to a model and a session token limit.
   * @param model The model this Request decodes with. Its configuration supplies the generation
   *              defaults every turn resolves from.
   * @param max_session_tokens Total tokens (prompt plus generated, across every turn) this Request
   *              may ever reach.
   *
   * The Request derives its own private search parameters from the model: batch size and beam count
   * are forced to one, the search length limit is the session limit, and no caller-supplied
   * generation policy is retained. Per-turn policy arrives through TurnOptions instead.
   */
  Request(
      const Model& model,
      size_t max_session_tokens,
      std::shared_ptr<std::atomic<bool>> abandonment_pending =
          std::make_shared<std::atomic<bool>>(false));
  ~Request();

  /**
   * @brief Updates the status of the request to Active and prepares it for processing.
   */
  void Schedule();

  uint64_t BeginTurn(
      std::span<const int32_t> tokens,
      std::optional<size_t> max_generated_tokens = std::nullopt);
  uint64_t BeginTurn(
      std::span<const int32_t> tokens,
      const TurnOptions& options);
  uint64_t BeginTurn(const std::string& prompt, const TurnOptions& options, const Images* images);
  // Rewinds a completed Request to the sequence boundary before the identified Turn began.
  // Turn IDs are never reused; the next BeginTurn replays the retained prefix.
  void RewindToStartOfTurn(uint64_t turn_id);
  void ValidateOwnerThread() const;
  void AttachToEngine(std::shared_ptr<Engine> engine) noexcept;
  bool BelongsTo(const Engine& engine) const noexcept;
  bool IsAwaitingFirstTurn() const noexcept;
  bool IsRestartableCanceledTurn() const noexcept;
  bool NeedsReplayAfterRewind() const noexcept {
    return needs_replay_after_rewind_;
  }
  void ValidateTurnAdmission(
      std::span<const int32_t> tokens,
      const TurnOptions& options) const;
  void ValidateContinuousDecodingSupport() const;
  void PrepareTurnAdmission(
      std::span<const int32_t> tokens,
      RequestTurnAdmission& admission);
  uint64_t CommitTurnAdmission(
      const TurnOptions& options,
      RequestTurnAdmission& admission);
  void RollbackTurnAdmission(RequestTurnAdmission& admission);
  bool CanCancelFromEngine(
      const Engine& engine,
      uint64_t turn_id) const;
  RequestTurnCounters CompleteCancelFromEngine(
      const Engine& engine,
      uint64_t turn_id) noexcept;
  // Publishes logical close without destroying runtime state that a resident static row still
  // needs. CompleteCloseFromEngine finishes both logical and physical close.
  void MarkClosedFromEngine(const Engine& engine) noexcept;
  void CompleteCloseFromEngine(const Engine& engine) noexcept;
  void MarkFailedFromEngine(const Engine& engine) noexcept;
  void CompleteFailedTurnFromEngine(const Engine& engine) noexcept;

  // Engine-hosted MTP head requests mirror a target request's committed tokens in a
  // scheduler-private shadow the Engine owns outright. They never sample and never enter the
  // public turn API, so they are admitted through this factory instead of BeginTurn.
  static std::shared_ptr<Request> CreateAuxiliaryDecoderRequest(
      const Model& model,
      size_t max_session_tokens,
      std::shared_ptr<std::atomic<bool>> abandonment_pending,
      const std::shared_ptr<Engine>& engine,
      std::span<const int32_t> tokens);
  void AppendTokensForAuxiliaryDecoder(std::span<const int32_t> tokens);
  void AppendTokensForAuxiliaryDecoder(DeviceSpan<int32_t> tokens);
  void RewindAuxiliaryDecoderTo(size_t sequence_length);
  void CommitAuxiliaryDecoderStep() noexcept;

  /**
   * @brief Total tokens (prompt plus generated) this request may ever reach.
   *
   * This is the Request's one session limit: Search completion, static cache sizing, speculative
   * bounds, and the MaxSessionTokens finish reason all use it.
   */
  size_t MaxSessionTokens() const noexcept { return max_session_tokens_; }

  /**
   * @brief The generation policy the currently admitted turn resolved to.
   */
  const EffectiveTurnPolicy& TurnPolicy() const noexcept { return turn_policy_; }
  int32_t SampleExternalLogits(std::span<const float> logits);

  struct ExternalDraftVerification {
    int32_t token{};
    bool accepted{};
    bool is_stop{};
  };
  void SampleExternalDraftLattice(size_t top_k, std::span<const int32_t> candidate_ids,
                                  std::span<const float> scores, size_t steps,
                                  std::vector<int32_t>& out_tokens,
                                  std::vector<std::vector<int32_t>>& out_dist_indices,
                                  std::vector<std::vector<float>>& out_dist_probs);
  int32_t SampleExternalDraftDistribution(std::span<const int32_t> indices,
                                          std::span<const float> probs);
  ExternalDraftVerification VerifyExternalSampledDraftRow(
      std::span<const float> logits, int32_t draft_token,
      std::span<const int32_t> draft_indices, std::span<const float> draft_probs);
  // The turn's sampled distribution of one vocabulary-sized logits row (temperature, top-k, top-p), sparse.
  void ExternalTargetDistribution(std::span<const float> logits, std::vector<int32_t>& indices,
                                  std::vector<float>& probs);
  // A uniform draw in [0, 1) from the turn's sampling generator.
  float SampleExternalUniform();
  // The request's draft generator, for draft proposals an executor samples itself (an active sampled turn only).
  std::mt19937& ExternalDraftRng();

  /**
   * @brief Model/Engine-configured prefill chunk size, or nothing when chunking is disabled.
   *
   * Scheduler policy, deliberately kept out of the per-turn generation policy.
   */
  const std::optional<size_t>& PrefillChunkSize() const noexcept;

  /**
   * @brief The speculative-decoding options this request was created with.
   */
  const Config::Speculative& SpeculativeOptions() const;

  /**
   * @brief Why the pending draft proposal cannot be verified, or nullptr when it can.
   *
   * This is the single request-local check every speculative draft producer converges on: manual
   * Request::SetDraftTokens callers get the returned reason as a thrown error, and every automatic
   * in-Engine drafter (e.g. MTP's Engine::PrepareMtpStep) uses the same check to silently skip
   * proposing drafts for this request instead. An active decoded stop-string configuration is not
   * one of these reasons: draft verification observes target-accepted tokens through the request's
   * StopStringController in exactly the same committed order as the ordinary one-token path, so a
   * stop-enabled turn drafts and verifies normally.
   */
  const char* DraftTokenValidationError(bool allow_unbounded_top_k = false) const noexcept;

  /**
   * @brief Returns a span of unprocessed tokens on the device.
   * @return DeviceSpan containing unprocessed token IDs.
   *
   * Unprocessed tokens are those tokens that have not been processed by
   * the model yet. They are used for token generation in the next step.
   */
  DeviceSpan<int32_t> UnprocessedTokens();

  /**
   * @brief Returns the unprocessed tokens from the host-side mirror of the sequence.
   * @return Span of unprocessed token IDs, valid only until the next call that appends to the
   *         sequence (CommitStep, CompleteGeneration, or BeginTurn). Copy it if it must
   *         outlive those.
   *
   * Same tokens as UnprocessedTokens(), but readable without copying them back from the device.
   * Building the next step's input ids is the hot path for this, and a device readback there costs
   * one full stream synchronization per request per step.
   */
  std::span<const int32_t> UnprocessedTokensCpu() const;
  std::span<const int32_t> TokensCpu() const { return tokens_host_; }
  std::span<const int32_t> PrefixTokensCpu() const;
  std::span<const MediaSpan> Media() const { return media_; }
  std::array<int64_t, 3> Position(size_t row) const;
  void ReserveMedia(size_t count);
  void AppendMedia(std::span<const MediaSpan> media) noexcept;
  bool RetryMediaPreparation(const std::shared_ptr<MediaItem>& item) noexcept;
  void ClearMediaPreparationFailure() noexcept;
  void StagePrefixAdoption(size_t adopted_tokens);
  void RollbackPrefixAdoption() noexcept;
  void CommitPrefixAdoption() noexcept { prefix_adoption_staged_ = false; }
  size_t AdoptedPrefixLength() const noexcept { return adopted_prefix_length_; }
  size_t TurnCachedPromptTokens() const noexcept { return turn_cached_prompt_tokens_; }

  /**
   * @brief Launches the generation of the next token based on the provided logits.
   * @param logits DeviceSpan containing logits for token generation.
   *
   * The work is only launched here. CompleteGeneration() must be called afterwards to pick up the
   * results and to update the request status. Splitting the two lets the engine launch every
   * scheduled request's token selection before it synchronizes with the device once.
   */
  void GenerateNextTokens(DeviceSpan<float> logits, bool guidance_applied = false);

  /**
   * @brief Proposes speculative draft tokens for this request's next step.
   * @param tokens Draft continuation of the sequence, in order. An empty span clears the proposal.
   *
   * The request must be ready to decode. The next step then runs 1 + tokens.size() rows, verifies
   * each draft against the target model's own prediction, and keeps the accepted prefix. Greedy
   * requests compare argmax tokens; sampled requests draw from each target row's bounded
   * top-k/top-p distribution.
   *
   * Seeded sampled output is reproducible only when both the supplied drafts and scheduling path
   * are the same. Draft admission changes which random stream performs target sampling.
   *
   * The proposal applies to the current turn's next committed decode step. A rolled back step
   * leaves it pending, while canceling the turn discards it.
   */
  void SetDraftTokens(std::span<const int32_t> tokens);

  // Samples one token from each independent draft distribution and retains the sparse q(x)
  // distributions for probability-ratio verification. Learned-lattice DFlash2 continues to call
  // SetDraftTokens.
  void SetDraftTokenDistributions(std::span<const TargetTokenSelection> distributions);

  // Stages drafts the caller already drew, with the distribution each was drawn from, for
  // probability-ratio verification.
  void SetSampledDraftTokens(std::span<const int32_t> tokens,
                             std::span<const TargetTokenSelection> distributions);
  void SetDraftTree(std::span<const int32_t> tokens,
                    std::span<const int32_t> parent_ids,
                    std::span<const int32_t> depths,
                    std::span<const TargetTokenSelection> distributions = {});
  bool HasDraftTree() const noexcept { return !draft_tree_parent_ids_.empty(); }
  std::span<const int32_t> DraftTreeParentIds() const noexcept { return draft_tree_parent_ids_; }
  std::span<const int32_t> DraftTreeDepths() const noexcept { return draft_tree_depths_; }
  void StageAcceptedTreePath(std::span<const int32_t> accepted_draft_tokens,
                             std::span<const int32_t> accepted_nodes);
  bool WasTreeVerified() const noexcept { return !accepted_tree_nodes_.empty(); }
  std::span<const int32_t> AcceptedTreeNodes() const noexcept {
    const size_t n = std::min(accepted_tree_nodes_.size(), accepted_draft_count_ + 1);
    return std::span<const int32_t>{accepted_tree_nodes_.data(), n};
  }

  /**
   * @brief Draft tokens proposed for the next step but not yet sent through the model.
   */
  size_t PendingDraftTokenCount() const noexcept { return draft_tokens_.size(); }

  /**
   * @brief Drafts of the step in flight that the target model accepted.
   */
  size_t AcceptedDraftTokenCount() const noexcept { return accepted_draft_count_; }

  /**
   * @brief Proposed draft positions logically resolved before this step's terminal boundary.
   *
   * For a linear draft, this is the confirmed prefix plus at most one non-accepted proposal.
   * For a tree, it counts each sibling examined for a retained output token. A bonus token
   * is not a proposal. Always >= AcceptedDraftTokenCount().
   */
  size_t EvaluatedDraftTokenCount() const noexcept { return evaluated_draft_count_; }

  /**
   * @brief Sequence length excluding any drafts staged by the step in flight.
   */
  int64_t CommittedSequenceLength() const;

  void AppendDraftsForTransaction(size_t draft_count);
  std::span<const int32_t> StagedDraftTokens() const;
  std::span<const TargetTokenSelection> StagedDraftTokenDistributions() const;
  void CommitAcceptedDraftsForTransaction(size_t accepted_count,
                                          std::span<const size_t> tree_evaluated = {});
  bool DraftVerificationCompletedGeneration() const noexcept {
    return draft_verification_.completed_generation;
  }
  bool IsStopToken(int32_t token) const;
  void RewindDraftsForTransaction(size_t accepted_count);
  // Incrementally records one more sampled-path token that is not this round's finishing stage.
  // Called once per stage, strictly after that stage's StageGenerationForTransaction() call, for
  // every stage except the one that turns out to end the round (a stop match, the turn/context
  // limit, or the request's natural last stage) -- so accepted_draft_count_ always reflects prior
  // stages only, and the following stage's token_appended check (and any stop-string observation
  // nested in it) sees exactly one newly appended token, regardless of which stage that turns out
  // to be. Every stage recorded here is both accepted and evaluated (a non-finishing stage is
  // always a genuinely confirmed draft), so this advances accepted_draft_count_ and
  // evaluated_draft_count_ together. The finishing stage itself is never passed here, whether it is
  // a trailing replacement/bonus token (not one of the proposed drafts) or, when the turn/context
  // limit or a stop match lands exactly on the last proposed draft with no room left for a
  // replacement/bonus token, a genuinely confirmed draft -- see PromoteFinalStageAsAcceptedDraft
  // for that case.
  void AppendAcceptedSampledToken(int32_t token);
  // Called instead of AppendAcceptedSampledToken when the stage that turns out to end this round
  // (a stop-string match, the turn/context limit, or ordinary exhaustion of the proposed drafts) is
  // itself a genuinely target-confirmed draft rather than a trailing replacement/bonus token: folds
  // it into accepted_draft_count_/evaluated_draft_count_/tokens_host_ exactly like an earlier
  // accepted stage would, and suppresses CommitStep()'s own token_appended append of the same token
  // so it is recorded exactly once. Never called for a trailing replacement/bonus token, which
  // stays excluded from both counts exactly as it always has been.
  void PromoteFinalStageAsAcceptedDraft(RequestStepResult& result);
  // Called instead when the finishing stage is a proposed draft position that was logically
  // resolved but not accepted, either because it was rejected (and this stage contains its
  // replacement) or because it is EOS and ends without appending. A trailing bonus token past the
  // proposed range is not a proposal and must not call this. Advances only evaluated_draft_count_;
  // any appended replacement is committed normally through the ordinary token_appended path.
  void MarkFinalStageAsEvaluatedNonAcceptedDraft() noexcept { ++evaluated_draft_count_; }

  void SaveStateForTransaction();
  void SaveStateForNewTurnTransaction();
  void SaveStateForExternalSamplingTransaction();
  RequestStepResult ApplyLogitsForTransaction(DeviceSpan<float> logits,
                                              bool guidance_applied = false);
  void PrepareGenerationForTransaction(DeviceSpan<float> logits,
                                       bool guidance_applied = false);
  RequestStepResult StageGenerationForTransaction(
      const RequestStepPlan& plan);
  RequestStepResult StageDraftCompletionForTransaction();
  // Stages up to kMaxGrammarCommitTokensPerStep more of the forced span instead of sampling.
  // Only valid when PublishesForcedTokens() holds for this step.
  RequestStepResult StageForcedTokensForTransaction();
  void RestoreStateForTransaction();
  void QueueStateRestoreForTransaction();
  void CompleteStateRestoreForTransaction();
  void CommitStateForTransaction();
  void CommitStep(const RequestStepPlan& plan,
                  const RequestStepResult& result) noexcept;

  /**
   * @brief Completes the generation started by GenerateNextTokens().
   *
   * Updates the host-side token mirror and the request status.
   */
  RequestStepResult CompleteGeneration();

  /**
   * @brief Commits tokens an executor selected itself, in sequence order, and reports the step.
   * @param tokens One to kMaxGeneratedTokensPerStep tokens the executor decided to commit.
   *
   * Each token goes through Search::CommitToken, so EOS and the session limit follow the ordinary
   * bookkeeping (an EOS token ends the turn and is not appended). Stop strings observe every
   * appended token. The turn limit, the context limit and a stop match end the turn at the first
   * token that reaches them, with the same precedence as StageGeneration (stop string, EOS, turn
   * limit, context limit); tokens after that one are not committed. The returned step lists the
   * appended tokens only.
   */
  RequestStepResult CommitExternalTokens(std::span<const int32_t> tokens);
  // Whether `token`, the next one that an executor selected for this turn, ends it: a stop token, or one that completes a
  // stop string. An executor that selects several tokens per step on the host asks for each of them, in order, so that it
  // draws none past the end of the turn: the next turn continues the random stream. CommitExternalTokens() does not decode
  // the tokens again that were asked about.
  bool ExternalTokenEndsTurn(int32_t token);
  int32_t SelectGuidedExternalToken(std::span<const float> logits);

  /**
   * @brief Checks if the current generation turn reached a stopping condition.
   * @return True in TurnComplete; the request may still be continued or closed.
   */
  bool IsTurnComplete() const;
  uint64_t CurrentTurnId() const noexcept { return current_turn_id_; }
  bool HasCurrentTurn() const noexcept { return has_current_turn_; }
  GenerationFinishReason FinishReason() const noexcept { return finish_reason_; }
  // Caller-facing index into the turn's stop-string list, valid only when FinishReason() ==
  // StopString. -1 otherwise, including after a cancellation or fatal failure that replaces an
  // undelivered result.
  int32_t MatchedStopStringIndex() const noexcept { return matched_stop_string_index_; }
  size_t TurnPromptTokens() const noexcept { return turn_prompt_tokens_; }
  size_t TurnGeneratedTokens() const noexcept { return turn_generated_tokens_; }
  size_t RemainingTurnTokenBudget() const noexcept {
    const auto& limit = turn_policy_.max_generated_tokens;
    if (!limit) {
      return std::numeric_limits<size_t>::max();
    }
    return turn_generated_tokens_ < *limit ? *limit - turn_generated_tokens_ : 0;
  }

  RequestStatus Status() const noexcept { return status_; }

  void Close();
  bool Cancel(uint64_t turn_id);

  /**
   * @brief Checks if the request is in prefill mode.
   * @return True while the tokens the application supplied have not all been through the model.
   *
   * Stays true across every chunk of a chunked prefill, so callers that treat prefill steps
   * differently from decode steps (graph capture, for one) never mistake a trailing one token
   * prefill chunk for a decode step.
   */
  bool IsPrefill() const;

  /**
   * @brief Gets the current sequence length of the request.
   * @return The current sequence length.
   */
  int64_t CurrentSequenceLength() const;

  /**
   * @brief Captures an immutable snapshot of this request's progress counters.
   * @return A RequestStateSnapshot for invariant validation and state inspection.
   *
   * The snapshot copies out the request's status and sequence-length counters; it holds no
   * reference into the request and does not mutate any state.
   */
  RequestStateSnapshot Snapshot() const;

  /**
   * @brief Number of leading tokens of the sequence whose keys and values are already in the cache.
   *
   * This is the absolute position the next scheduled token will be written at, which is what the
   * decoder has to report to the model as the past sequence length.
   */
  int64_t ProcessedSequenceLength() const;

  /**
   * @brief Chooses the tokens this request contributes to the step that is about to run.
   *
   * Used by static batching before anything reads UnprocessedTokens(). Dynamic batching binds the
   * authoritative count from RequestStepPlan instead.
   */
  void ScheduleTokens();

  /**
   * @brief Binds the token count selected by a dynamic RequestStepPlan.
   */
  void BindScheduledTokenCount(size_t token_count);

  /**
   * @brief Tokens this request contributes to the next step.
   *
   * Equivalent to UnprocessedTokens().size() without constructing a device span.
   */
  size_t ScheduledTokenCount() const;

  // The scheduler clock value at which this request started its turn or last counted as served for
  // spare chunk tokens.
  uint64_t ChunkServiceStamp() const noexcept { return chunk_service_stamp_; }

  /**
   * @brief True when this step's tokens run to the end of the sequence and the Request samples.
   *
   * Only then does the last logits row of this request predict a new token. A partial prefill chunk
   * ends in the middle of the prompt, so its logits are discarded, and so does a row still holding
   * forced tokens it has not published (see PublishesForcedTokens()).
   */
  bool IsChunkComplete() const;

  /**
   * @brief True when this step reads to the end of the sequence while part of the forced span is
   * not yet published, so the step publishes more of it instead of sampling.
   */
  bool PublishesForcedTokens() const;

  /**
   * @brief Moves the cursor past the tokens this step processed.
   */
  void AdvanceChunk();

  RequestStatus status_{RequestStatus::Unassigned};

  /**
   * @brief Binds this request's search to a one-element slot of a caller-owned next-token buffer.
   * @return True if the search accepted the slot, false if it must be sampled on its own.
   *
   * Used by ScheduledRequests to sample a whole batch of requests in one call. See
   * Search::BindNextTokensSlot.
   */
  bool BindNextTokensSlot(DeviceSpan<int32_t> slot);

  bool SupportsBatchedSampling() const;

  /**
   * @brief Runs everything token selection needs before the sampler: sequence bookkeeping,
   *        handing the logits to the search, and applying the logits processors.
   */
  void PrepareGeneration(DeviceSpan<float> logits, bool guidance_applied = false);
  bool HasGuidance() const;
  bool HasDelimitedGuidance() const;
  std::span<const uint32_t> GetReadyGuidanceMask();

  /**
   * @brief Launches the per-sequence tail after a batched sampler has filled the bound slot.
   */
  void OnNextTokensSampled();

  /**
   * @brief Returns this request's persistent random state for the given batched sampler.
   *
   * Always created from the durable seed basis. A turn's reseed is never folded into creation,
   * because only a reseed applied inside the step transaction can be rolled back with it.
   */
  BatchedSamplerState& SamplingState(BatchedSampler& sampler);
  void CommitSamplingState(std::unique_ptr<BatchedSamplerState> state) noexcept;
  RequestRewindState PrepareRewindToStartOfTurn(uint64_t turn_id) const;
  void CommitRewind(RequestRewindState&& state) noexcept;

  /**
   * @brief The durable seed basis a newly created sampler state starts from.
   */
  uint64_t SamplerSeedBasis() const noexcept { return current_seed_basis_; }

  /**
   * @brief Key of the noise that the running turn samples with (model.dflash2.sampled_proposal "shared_noise").
   *
   * Drawn from the draft stream when the turn first needs it, so a seeded turn is reproducible and no two turns share noise.
   */
  uint64_t SharedNoiseKey();

  /**
   * @brief Whether the next token of the running turn has to be sampled with that noise, even in a step without drafts.
   *
   * Once the drafter has ranked candidates with the noise, it decides which steps have drafts (a tree is cut at a guidance
   * marker, for example). Another draw in the steps without drafts would then redraw the tokens that the noise disfavours.
   * Inside a guided region the drafter does not run, and the sampler applies the grammar's mask.
   */
  bool SamplesWithSharedNoise() const noexcept {
    return shared_noise_turn_id_ != 0 && shared_noise_turn_id_ == current_turn_id_ && !turn_policy_.IsGreedy() &&
           !HasGuidance();
  }

  /**
   * @brief True while an admitted turn's reseed is still waiting to be applied or committed.
   */
  bool HasPendingTurnSeed() const noexcept { return pending_reseed_.has_value(); }

  /**
   * @brief This request's existing sampler-owned device RNG state, or null when it has none.
   *
   * Never creates one. The step transaction uses it to checkpoint exactly the states a pending
   * reseed is about to overwrite.
   */
  BatchedSamplerState* ExistingSamplingState(BatchedSampler& sampler) const noexcept;

  /**
   * @brief Applies this turn's pending reseed to the host and device RNG streams.
   *
   * Called inside the step transaction, strictly after every Request and sampler checkpoint and
   * strictly before the first RNG consumer, so a rolled back step restores both streams and leaves
   * the reseed pending for the retry. The pending marker is promoted to the durable basis only by
   * CommitStateForTransaction().
   *
   * @param sampler The batched sampler owning this request's device state, or null when the step
   *                has none.
   * @param device_state_checkpointed Whether this step checkpointed that device state. The caller
   *                guarantees this is true whenever the Request has one, because a reseed the step
   *                could not roll back must not be applied and must not be promoted either; a
   *                violation throws instead of leaving the host and device streams on different
   *                seeds.
   */
  void ApplyPendingSeedForTransaction(BatchedSampler* sampler,
                                      bool device_state_checkpointed);

 private:
  struct TurnBoundary {
    uint64_t turn_id{};
    size_t sequence_length{};
  };

  // The search sequence is partitioned at processed_sequence_length_: tokens before it already
  // have KV entries, and UnprocessedTokens() returns the scheduled prefix of [processed, current).
  // Host-side mirror of the full sequence (prompt + generated tokens). Kept in step with the
  // search's device sequence so that streaming and input-id preparation never read it back.
  std::vector<int32_t> tokens_host_;
  mutable std::vector<int32_t> prefix_tokens_;
  std::vector<MediaSpan> media_;
  std::weak_ptr<MediaItem> failed_media_;
  bool media_preparation_retried_{};
  friend struct Engine;
  friend struct ScheduledRequests;
  friend struct test::EngineRunTestAccess;
  friend struct test::RequestGuidanceTestAccess;

  void CompleteClose() noexcept;
  // Builds the Request's private, Model-derived search parameters. Not caller-created and not
  // publicly visible: it exists only because Search and sequence storage are still constructed from
  // a GeneratorParams.
  static std::shared_ptr<GeneratorParams> CreateRequestParams(
      const Model& model,
      size_t max_session_tokens);
  static DeviceSpan<int32_t> AllocateOnDevice(
      GeneratorParams& params,
      std::span<const int32_t> input_ids);
  static void ValidateAppendLength(
      size_t max_session_tokens,
      size_t current_sequence_length,
      size_t token_count);
  // Releases everything scoped to the turn that just ended: its stop matcher and its guidance
  // cursor. Finish metadata is stored separately, so a completed turn stays fully queryable.
  void ReleaseTurnResources() noexcept;
  // Absolute sequence position below which EOS stays masked, or 0 when the turn set no minimum.
  // Derived rather than stored so it can never disagree with the committed turn's policy or prompt
  // length. The sum fits an int because admission proved the turn's prompt length plus its minimum
  // does not exceed the session limit, which is itself within the internal search length type.
  int TurnEosFloor() const noexcept;
  // Drops whatever the step in flight staged past the committed sequence, leaving the host mirror
  // exactly as long as the search after its own transaction rewind.
  void DiscardStagedDrafts() noexcept;

  int64_t processed_sequence_length_{};
  size_t adopted_prefix_length_{};
  size_t turn_cached_prompt_tokens_{};
  bool prefix_adoption_staged_{};
  // Sequence length the application's tokens reach up to. Everything below it is prompt, so the
  // request is still prefilling while processed_sequence_length_ has not caught up with it.
  int64_t prompt_sequence_length_{};
  size_t scheduled_token_count_{};
  uint64_t chunk_service_stamp_{};
  // The committed turn's resolved policy. The constructor resolves it from the model's own search
  // defaults so an unadmitted Request already has a complete one.
  EffectiveTurnPolicy turn_policy_;
  size_t turn_prompt_tokens_{};
  size_t turn_generated_tokens_{};
  const size_t max_session_tokens_;
  uint64_t current_turn_id_{};
  uint64_t next_turn_id_{1};
  bool has_current_turn_{};
  bool turn_id_exhausted_{};
  std::vector<TurnBoundary> turn_boundaries_;
  GenerationFinishReason finish_reason_{GenerationFinishReason::None};
  // Caller-facing stop-string match index committed by CommitStep(), or -1. Only ever written from
  // CommitStep() (after the commit boundary), so unlike stop_controller_ it needs no transactional
  // checkpoint: a rolled-back step never wrote to it.
  int32_t matched_stop_string_index_{-1};
  // Drafts proposed for the next step, the ones the step in flight staged onto the sequence, and
  // the leading part of those the target model accepted.
  std::vector<int32_t> draft_tokens_;
  std::vector<TargetTokenSelection> draft_token_distributions_;
  std::vector<int32_t> draft_tree_parent_ids_;
  std::vector<int32_t> draft_tree_depths_;
  std::vector<int32_t> accepted_tree_nodes_;
  std::vector<int32_t> transaction_draft_tokens_;
  size_t staged_draft_count_{};
  size_t accepted_draft_count_{};
  // Proposed draft positions whose target acceptance verification has actually examined this
  // round, independent of accept/reject outcome and always >= accepted_draft_count_. Reset and
  // advanced at exactly the same transaction boundaries as accepted_draft_count_ (see the reset
  // sites for that field); read by Engine::RecordSpeculativeCommit before CommitStep() resets it,
  // the same way accepted_draft_count_ is. See EvaluatedDraftTokenCount()'s doc comment above for
  // the exact semantics, and AppendAcceptedSampledToken/PromoteFinalStageAsAcceptedDraft/
  // MarkFinalStageAsEvaluatedNonAcceptedDraft/CommitAcceptedDraftsForTransaction for how each path
  // advances it.
  size_t evaluated_draft_count_{};
  // The forced span: tokens the turn's grammar forced after its last sampled token. The grammar
  // cursor is already past all of it, but a step publishes at most kMaxGrammarCommitTokensPerStep tokens,
  // so the unpublished rest stays private here and the Request samples nothing until it is empty. A
  // step stages the staged_forced_token_count_ tokens after the first published_forced_token_count_,
  // which CommitStep() appends to tokens_host_ and Search already holds. Cleared once fully published
  // or the turn ends.
  std::vector<int32_t> forced_tokens_;
  size_t published_forced_token_count_{};
  size_t staged_forced_token_count_{};
  struct DraftVerificationState {
    bool completed_generation{};
    bool eos{};
    int32_t eos_token_id{-1};
    int32_t stop_match_index{-1};

    void Reset() noexcept { *this = DraftVerificationState{}; }
  };
  // Capture terminal EOS before another request can reuse the batched sampler's next-token slot.
  // CommitAcceptedDraftsForTransaction() also records a stop-string match when one ends greedy
  // draft verification early, giving StopString precedence over the turn/context limit for the
  // same completing token. The sampled/batched path observes stop matches through the same
  // StageGenerationForTransaction()/StageGeneration() path the ordinary one-token step uses, one
  // stage at a time, so it needs no separate bookkeeping here.
  //
  // StageDraftCompletionForTransaction() only ever reads this state (and accepted_draft_count_)
  // to compute its result; it never resets or otherwise mutates it. Only transaction/turn-lifecycle
  // boundaries reset it -- never StageDraftCompletionForTransaction() itself. This is deliberate:
  // ScheduledRequests::GenerateNextTokensForTransaction() can call
  // StageDraftCompletionForTransaction() for the same request twice in one step when the
  // transaction also uses the batched sampler (once from the batched-sampling setup loop, once
  // unconditionally from the final per-request loop), and both calls must produce the exact same
  // result.
  DraftVerificationState draft_verification_{};
  std::shared_ptr<GeneratorParams> params_;
  // Durable seed basis every RNG stream of this Request starts from. Initialized once from the
  // model-configured seed (a generated 64-bit value when the model leaves it unset) and advanced
  // only when a turn's explicit reseed actually commits.
  uint64_t current_seed_basis_{};
  // The reseed the admitted turn asked for, still waiting to be applied (or, once applied, waiting
  // for its step to commit). Survives rollback so the retry reseeds identically, and is discarded
  // by ReleaseTurnResources() if the turn ends before a sampling step commits it.
  std::optional<uint64_t> pending_reseed_;
  bool pending_reseed_applied_{};
  std::mt19937 rng_;
  std::mt19937 draft_rng_;
  uint64_t shared_noise_key_{};
  uint64_t shared_noise_turn_id_{};  // the turn that drew the key, 0: none
  std::mt19937 transaction_rng_;
  int64_t transaction_processed_sequence_length_{};
  size_t transaction_tokens_host_size_{};
  // A step only refills forced_tokens_ when it was empty and never changes it otherwise, so its size
  // is the whole checkpoint.
  size_t transaction_forced_tokens_size_{};
  std::unique_ptr<Search> search_;
  std::unique_ptr<ConstrainedLogitsProcessor> guidance_logits_processor_;
  std::unique_ptr<ConstrainedLogitsProcessor> guidance_transaction_checkpoint_;
  // Null when the active turn has no stop strings (the no-stop fast path: no tokenizer stream, no
  // decode, no matcher work). Request::CommitTurnAdmission() installs the caller-prebuilt
  // controller only after successful admission, so a failed attempt leaves the previous state
  // untouched. Terminal completion releases it because finish metadata is stored separately.
  std::unique_ptr<StopStringController> stop_controller_;
  // Checkpoint for stop_controller_'s replayable token history, saved by every SaveState*
  // ForTransaction() and consumed by RestoreStateForTransaction()/CompleteStateRestoreForTransaction().
  size_t stop_controller_transaction_checkpoint_{};
  std::unique_ptr<BatchedSamplerState> batched_sampler_state_;
  std::weak_ptr<Engine> engine_;
  const Engine* engine_identity_{};
  bool needs_replay_after_rewind_{};

  void SetDraftTokensImpl(std::span<const int32_t> tokens, bool allow_unbounded_top_k);
  void ApplyLogitsProcessors(DeviceSpan<float> logits, bool guidance_applied);
  void SelectNextToken();
  void StageVisibleTokens(RequestStepResult& result,
                          size_t committed_count,
                          std::optional<int32_t> sampled_token,
                          std::span<const int32_t> forced_tokens = {}) const;
  RequestStepResult StageGeneration(int64_t sequence_length_before);
  void CommitGuidanceToken(const RequestStepResult& result);
  bool ReadsToSequenceEnd() const;
  void StageForcedTokens(RequestStepResult& result, size_t limit);
  std::span<const int32_t> StagedForcedTokens() const;
};

}  // namespace Generators
