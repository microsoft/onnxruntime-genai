// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "request.h"

#include <cmath>
#include <unordered_set>
#include <utility>

#include "engine.h"
#include "sequence_positions.h"
#include "../block_drafter.h"
#include "../constrained_logits_processor.h"
#include "../search.h"
#include "../stop_string_controller.h"

namespace Generators {

RequestRewindState::RequestRewindState() = default;
RequestRewindState::RequestRewindState(RequestRewindState&&) noexcept = default;
RequestRewindState& RequestRewindState::operator=(RequestRewindState&&) noexcept = default;
RequestRewindState::~RequestRewindState() = default;

namespace {

std::unique_ptr<Search> CreateRequestSearch(const GeneratorParams& params) {
  // Bolt's classic Generator exposes EOS; Engine Requests retain the ordinary Search contract.
  if (params.config.model.type == "nemotron_bolt")
    return std::make_unique<GreedySearch_Cpu>(params);
  return CreateSearch(params);
}

// Preserves the existing host output for every seed that fits in 32 bits, so an Engine turn seeded
// with a value the classic Generator could also express reproduces exactly the same token stream.
// A seed with a nonzero high half -- which the classic int seed could never express -- mixes both
// halves through a seed sequence.
std::mt19937 MakeHostRandomGenerator(uint64_t seed) {
  if (seed <= std::numeric_limits<uint32_t>::max()) {
    return std::mt19937{static_cast<uint32_t>(seed)};
  }
  std::seed_seq seed_sequence{static_cast<uint32_t>(seed & 0xffffffffu),
                              static_cast<uint32_t>(seed >> 32)};
  return std::mt19937{seed_sequence};
}

std::mt19937 MakeDraftRandomGenerator(uint64_t seed) {
  std::seed_seq seed_sequence{static_cast<uint32_t>(seed & 0xffffffffu),
                              static_cast<uint32_t>(seed >> 32), 0x44464c53u};
  return std::mt19937{seed_sequence};
}

// The model-configured seed initializes the Request's durable basis exactly once. A negative
// configured seed means "pick one", and the drawn value becomes the basis so later turns that omit
// a seed continue that same stream instead of redrawing.
uint64_t InitialSeedBasis(int configured_seed) {
  if (configured_seed >= 0) {
    return static_cast<uint64_t>(configured_seed);
  }
  static thread_local std::random_device random_device;
  const uint64_t high = random_device();
  const uint64_t low = random_device();
  return (high << 32) | low;
}

}  // namespace

std::shared_ptr<GeneratorParams> Request::CreateRequestParams(
    const Model& model,
    size_t max_session_tokens) {
  auto params = std::make_shared<GeneratorParams>(model);
  // A Request is one sequence and the Engine batches Requests, not rows within a Request. These are
  // internal invariants every Request holds, including the scheduler-private MTP shadows built from
  // a second model: several places here read row 0 only, and beam search never overrides the
  // deferred-completion contract. Engine::CreateRequest() separately rejects a public Request whose
  // model configures num_beams != 1, so forcing it here never silently changes what a caller asked
  // for.
  params->search.batch_size = 1;
  params->search.num_beams = 1;
  // The Request's session limit is the only length limit the Search may complete on.
  params->search.max_length = static_cast<int>(max_session_tokens);
  // Generation policy fields such as sampling, penalties, minimum length, and seed are inert
  // constructor storage. Engine generation reads Request::TurnPolicy(); search.chunk_size remains
  // live model-owned scheduler policy and is exposed through Request::PrefillChunkSize().
  // Guidance is turn-scoped and installed at turn admission; the Request itself is never guided.
  return params;
}

DeviceSpan<int32_t> Request::AllocateOnDevice(
    GeneratorParams& params,
    std::span<const int32_t> input_ids) {
  auto device_tokens = params.p_device->Allocate<int32_t>(input_ids.size());
  auto cpu_tokens = device_tokens.CpuSpan();
  std::copy(input_ids.begin(), input_ids.end(), cpu_tokens.begin());
  device_tokens.CopyCpuToDevice();
  return device_tokens;
}

void Request::ValidateAppendLength(
    size_t max_session_tokens,
    size_t current_sequence_length,
    size_t token_count) {
  if (current_sequence_length >= max_session_tokens ||
      token_count >= max_session_tokens - current_sequence_length) {
    throw std::runtime_error(
        "Appending input_tokens_count (" + std::to_string(token_count) +
        ") to current_sequence_length (" +
        std::to_string(current_sequence_length) +
        ") must leave room for at least one generated token before "
        "max_session_tokens (" +
        std::to_string(max_session_tokens) + ").");
  }
}

void TurnOptions::ValidateOwnerThread() const {
  auto bound_request = request.lock();
  if (!bound_request) {
    throw std::runtime_error(
        "Cannot use Turn options after their Request has been destroyed.");
  }
  bound_request->ValidateOwnerThread();
}

void TurnOptions::Reset() {
  auto bound_request = std::move(request);
  *this = TurnOptions{};
  request = std::move(bound_request);
}

void Request::ValidateOwnerThread() const {
  auto engine = engine_.lock();
  if (!engine) {
    if (IsClosed(status_)) {
      throw std::runtime_error("Cannot use a closed request.");
    }
    throw std::runtime_error(
        "Cannot use a Request after its Engine has been destroyed.");
  }
  engine->ValidateOwnerThread();
}

Request::Request(
    const Model& model,
    size_t max_session_tokens,
    std::shared_ptr<std::atomic<bool>> abandonment_pending)
    : ExternalRefCounted<Request>{std::move(abandonment_pending)},
      // Until a turn is admitted the Request decodes under the model's own defaults. Every
      // BeginTurn resolves this again from those defaults plus that turn's explicit overrides.
      turn_policy_{ResolveTurnPolicy(model.config_->search, TurnOptions{})},
      max_session_tokens_{max_session_tokens},
      params_{CreateRequestParams(model, max_session_tokens)},
      current_seed_basis_{InitialSeedBasis(model.config_->search.random_seed)},
      rng_{MakeHostRandomGenerator(current_seed_basis_)},
      draft_rng_{MakeDraftRandomGenerator(current_seed_basis_)},
      search_{CreateRequestSearch(*params_)} {
  draft_tokens_.reserve(kMaxDraftTokensPerStep);

  // The engine drives one independent search per request, so completion is batched: see
  // ScheduledRequests::GenerateNextTokens().
  search_->DeferCompletion(true);
  tokens_host_.reserve(max_session_tokens_);
}

Request::~Request() = default;

void Request::AttachToEngine(std::shared_ptr<Engine> engine) noexcept {
  assert(engine);
  assert(!engine_identity_);
  engine_identity_ = engine.get();
  engine_ = std::move(engine);
}

bool Request::BelongsTo(const Engine& engine) const noexcept {
  return engine_identity_ == &engine;
}

bool Request::IsAwaitingFirstTurn() const noexcept {
  return status_ == RequestStatus::Unassigned;
}

bool Request::IsRestartableCanceledTurn() const noexcept {
  return finish_reason_ == GenerationFinishReason::Canceled &&
         processed_sequence_length_ == 0;
}

// Out-of-line because pending_stop_controller's deleter needs StopStringController complete,
// which this translation unit's #include of stop_string_controller.h provides.
RequestTurnAdmission::~RequestTurnAdmission() = default;

void Request::ValidateTurnAdmission(
    std::span<const int32_t> tokens,
    const TurnOptions& options) const {
  // The single place a zero turn maximum is rejected. The C API's setter treats zero as "unset",
  // so this only fires for a direct in-process TurnOptions that asked for a turn generating
  // nothing; ValidateTurnPolicy() deliberately does not repeat the check.
  if (options.max_generated_tokens && *options.max_generated_tokens == 0) {
    throw std::runtime_error(
        "max_generated_tokens (0) must be greater than zero.");
  }
  if (tokens.empty()) {
    throw std::runtime_error(
        "Expected at least one input token for generation. Received 0.");
  }
  if (turn_id_exhausted_) {
    throw std::overflow_error(
        "The request cannot admit another turn because its uint64 turn id space is exhausted.");
  }

  const bool first_turn = IsAwaitingFirstTurn();
  if (!first_turn && !Generators::IsTurnComplete(status_)) {
    if (IsClosed(status_)) {
      throw std::runtime_error("Cannot begin a turn for a closed request.");
    }
    throw std::runtime_error(
        "BeginTurn is only valid for a new request or after the current turn is complete.");
  }

  const size_t sequence_length =
      first_turn ? 0 : static_cast<size_t>(CurrentSequenceLength());
  if (std::any_of(tokens.begin(), tokens.end(), [](int32_t token) { return token < 0; }))
    throw std::invalid_argument("Prompt tokens must be nonnegative vocabulary IDs.");
  ValidateAppendLength(max_session_tokens_, sequence_length, tokens.size());
  if (tokens_host_.capacity() < tokens_host_.size() + tokens.size()) {
    throw std::logic_error(
        "The request host token mirror does not have reserved turn capacity.");
  }
}

void Request::ValidateContinuousDecodingSupport() const {
  const DeviceType cache_device =
      params_->model_->p_device_kvcache_->GetType();
  if (!SupportsContinuousDecoding(cache_device)) {
    throw std::runtime_error(
        "Continuous decoding is not supported on the selected KV-cache device type (" +
        to_string(cache_device) + ").");
  }
}

void Request::PrepareTurnAdmission(
    std::span<const int32_t> tokens,
    RequestTurnAdmission& admission) {
  auto device_tokens = AllocateOnDevice(*params_, tokens);
  const bool first_turn = IsAwaitingFirstTurn();
  admission.status = status_;
  admission.host_token_count = tokens_host_.size();
  admission.prompt_sequence_length = prompt_sequence_length_;
  admission.processed_sequence_length = processed_sequence_length_;

  if (turn_boundaries_.size() == turn_boundaries_.capacity()) {
    const size_t available = turn_boundaries_.max_size() - turn_boundaries_.size();
    if (available == 0) {
      throw std::length_error("The request cannot record another turn boundary.");
    }
    const size_t growth =
        std::min(std::max<size_t>(turn_boundaries_.size(), 4), available);
    turn_boundaries_.reserve(turn_boundaries_.size() + growth);
  }
  SaveStateForNewTurnTransaction();
  admission.transaction_started = true;
  search_->AppendTokens(device_tokens);
  tokens_host_.insert(tokens_host_.end(), tokens.begin(), tokens.end());
  prompt_sequence_length_ = CurrentSequenceLength();
  if (first_turn) {
    processed_sequence_length_ = 0;
  }
  status_ = RequestStatus::Assigned;
}

uint64_t Request::CommitTurnAdmission(
    const TurnOptions& options,
    RequestTurnAdmission& admission) {
  assert(admission.transaction_started);
  CommitStateForTransaction();
  // The caller built this turn's complete stop controller (or null, for a no-stop turn) and its
  // guidance processor (or null, for an unguided turn) before the admission attempt began and both
  // have been untouched ever since, so installing them here is a plain, infallible move: whatever
  // the Request held before this call is simply discarded now that the new turn is durable.
  stop_controller_ = std::move(admission.pending_stop_controller);
  stop_controller_transaction_checkpoint_ = 0;
  guidance_logits_processor_ = std::move(admission.pending_guidance);
  guidance_transaction_checkpoint_.reset();
  turn_policy_ = admission.policy;
  adopted_prefix_length_ = 0;
  turn_cached_prompt_tokens_ = 0;
  // Every terminal path already discarded the previous turn's pending reseed, so this simply
  // records what this turn asked for: nothing when the seed is omitted, or a new basis that becomes
  // durable only once a sampling step commits.
  pending_reseed_ = options.seed;
  pending_reseed_applied_ = false;
  turn_prompt_tokens_ = tokens_host_.size() - admission.host_token_count;
  turn_generated_tokens_ = 0;
  decode_steps_since_admission_ = 0;
  generated_since_admission_ = false;
  current_turn_id_ = next_turn_id_;
  has_current_turn_ = true;
  turn_boundaries_.push_back(
      TurnBoundary{current_turn_id_, admission.host_token_count});
  if (next_turn_id_ == std::numeric_limits<uint64_t>::max()) {
    turn_id_exhausted_ = true;
  } else {
    ++next_turn_id_;
  }
  finish_reason_ = GenerationFinishReason::None;
  matched_stop_string_index_ = -1;
  admission.transaction_started = false;
  return current_turn_id_;
}

void Request::RollbackTurnAdmission(RequestTurnAdmission& admission) {
  if (!admission.transaction_started) {
    return;
  }
  status_ = admission.status;
  tokens_host_.resize(admission.host_token_count);
  prompt_sequence_length_ = admission.prompt_sequence_length;
  processed_sequence_length_ = admission.processed_sequence_length;
  RestoreStateForTransaction();
  admission.transaction_started = false;
}

bool Request::CanCancelFromEngine(
    const Engine& engine,
    uint64_t turn_id) const {
  if (!BelongsTo(engine)) {
    throw std::runtime_error(
        "Cannot cancel a request that does not belong to this engine.");
  }
  if (IsClosed(status_)) {
    throw std::runtime_error("Cannot cancel a closed request.");
  }
  if (!has_current_turn_) {
    throw std::runtime_error("Cannot cancel a request before a turn has begun.");
  }
  return turn_id == current_turn_id_ &&
         !Generators::IsTurnComplete(status_) &&
         IsExecutable(status_);
}

RequestTurnCounters Request::CompleteCancelFromEngine(
    const Engine& engine,
    uint64_t turn_id) noexcept {
  assert(BelongsTo(engine));
  assert(has_current_turn_);
  assert(turn_id == current_turn_id_);
  assert(!Generators::IsTurnComplete(status_));
  assert(IsExecutable(status_));
  status_ = RequestStatus::TurnComplete;
  finish_reason_ = GenerationFinishReason::Canceled;
  // A cancellation replaces any undelivered result and becomes the sole terminal outcome, so any
  // previously staged/committed stop match no longer applies.
  matched_stop_string_index_ = -1;
  ReleaseTurnResources();
  return {turn_prompt_tokens_, turn_generated_tokens_};
}

void Request::MarkClosedFromEngine(const Engine& engine) noexcept {
  assert(BelongsTo(engine));
  status_ = RequestStatus::Closed;
  needs_replay_after_rewind_ = false;
  needs_replay_after_preemption_ = false;
  guidance_transaction_checkpoint_.reset();
  guidance_logits_processor_.reset();
  stop_controller_.reset();
  stop_controller_transaction_checkpoint_ = 0;
  batched_sampler_state_.reset();
  std::vector<int32_t>{}.swap(draft_tokens_);
  std::vector<TargetTokenSelection>{}.swap(draft_token_distributions_);
  staged_draft_count_ = 0;
  accepted_draft_count_ = 0;
  evaluated_draft_count_ = 0;
  draft_verification_.Reset();
  std::vector<int32_t>{}.swap(forced_tokens_);
  published_forced_token_count_ = 0;
  staged_forced_token_count_ = 0;
}

void Request::CompleteCloseFromEngine(const Engine& engine) noexcept {
  MarkClosedFromEngine(engine);
  CompleteClose();
}

void Request::MarkFailedFromEngine(const Engine& engine) noexcept {
  assert(BelongsTo(engine));
  finish_reason_ = GenerationFinishReason::Failed;
  needs_replay_after_rewind_ = false;
  needs_replay_after_preemption_ = false;
  // A fatal failure replaces any undelivered result and becomes the sole terminal outcome.
  matched_stop_string_index_ = -1;
}

void Request::CompleteFailedTurnFromEngine(const Engine& engine) noexcept {
  assert(BelongsTo(engine));
  assert(IsExecutable(status_));
  status_ = RequestStatus::TurnComplete;
  finish_reason_ = GenerationFinishReason::Failed;
  needs_replay_after_rewind_ = false;
  needs_replay_after_preemption_ = false;
  matched_stop_string_index_ = -1;
  ReleaseTurnResources();
}

// Everything scoped to one turn goes away together at every terminal boundary, so the next turn
// starts from the documented defaults: no stop strings, no guidance, and no draft proposal unless
// it asks for them.
void Request::ReleaseTurnResources() noexcept {
  ClearMediaPreparationFailure();
  stop_controller_.reset();
  stop_controller_transaction_checkpoint_ = 0;
  guidance_transaction_checkpoint_.reset();
  guidance_logits_processor_.reset();
  // A draft proposal is verified under the admitted turn's policy: the drafter produced it knowing
  // that turn's guidance, minimum, repetition penalty, and n-gram blocking. Carrying it across a
  // terminal boundary would let a completed, canceled, or failed turn's proposal be verified under
  // the next turn's different policy, which never validated it. Resetting the staged counters here
  // cannot orphan tokens the sequence still owns: CommitStep() has already folded its accepted
  // prefix into tokens_host_ and repeats these same resets immediately afterwards, cancellation and
  // unserviceable failure happen between steps with nothing staged, and a fatal failure leaves the
  // Request unable to execute again at all.
  draft_tokens_.clear();
  draft_token_distributions_.clear();
  draft_tree_parent_ids_.clear();
  draft_tree_depths_.clear();
  accepted_tree_nodes_.clear();
  transaction_draft_tokens_.clear();
  staged_draft_count_ = 0;
  accepted_draft_count_ = 0;
  evaluated_draft_count_ = 0;
  draft_verification_.Reset();
  // The turn's reseed dies with the turn. A reseed that a sampling step already committed was
  // promoted to current_seed_basis_ by CommitStateForTransaction(), which runs before any terminal
  // boundary; anything still pending here belongs to a turn that ended before it sampled (or whose
  // reseeded step was rolled back), so it is discarded without touching the durable basis.
  pending_reseed_.reset();
  pending_reseed_applied_ = false;
  // The grammar cursor that forced these tokens is gone; output already published stays committed.
  forced_tokens_.clear();
  published_forced_token_count_ = 0;
  staged_forced_token_count_ = 0;
}

void Request::Schedule() {
  if (status_ != RequestStatus::Assigned) {
    throw std::runtime_error("Request cannot be scheduled unless it has been previously added to the engine.");
  }

  if (!search_ || CurrentSequenceLength() == 0) {
    throw std::runtime_error("Cannot schedule a request with no tokens.");
  }

  status_ = RequestStatus::Active;
}

void Request::Close() {
  if (IsClosed(status_)) {
    return;
  }

  auto engine = engine_.lock();
  if (!engine) {
    CompleteClose();
    return;
  }
  engine->CloseRequest(shared_from_this());
}

bool Request::Cancel(uint64_t turn_id) {
  auto engine = engine_.lock();
  if (!engine) {
    throw std::runtime_error(
        "Cannot cancel after the request's engine has been destroyed.");
  }
  return engine->CancelRequest(shared_from_this(), turn_id);
}

void Request::CompleteClose() noexcept {
  engine_.reset();
  engine_identity_ = nullptr;
  status_ = RequestStatus::Closed;
  guidance_transaction_checkpoint_.reset();
  guidance_logits_processor_.reset();
  stop_controller_.reset();
  stop_controller_transaction_checkpoint_ = 0;
  batched_sampler_state_.reset();
  search_.reset();
  params_.reset();
  std::vector<int32_t>{}.swap(draft_tokens_);
  std::vector<TargetTokenSelection>{}.swap(draft_token_distributions_);
  staged_draft_count_ = 0;
  accepted_draft_count_ = 0;
  evaluated_draft_count_ = 0;
  draft_verification_.Reset();
  std::vector<int32_t>{}.swap(forced_tokens_);
  published_forced_token_count_ = 0;
  staged_forced_token_count_ = 0;
  std::vector<int32_t>{}.swap(tokens_host_);
  std::vector<int32_t>{}.swap(prefix_tokens_);
  std::vector<MediaSpan>{}.swap(media_);
  std::vector<TurnBoundary>{}.swap(turn_boundaries_);
}

uint64_t Request::BeginTurn(
    std::span<const int32_t> tokens,
    std::optional<size_t> max_generated_tokens) {
  TurnOptions options;
  options.max_generated_tokens = max_generated_tokens;
  return BeginTurn(tokens, options);
}

uint64_t Request::BeginTurn(
    std::span<const int32_t> tokens,
    const TurnOptions& options) {
  if (IsClosed(status_)) {
    throw std::runtime_error("Cannot begin a turn for a closed request.");
  }
  auto engine = engine_.lock();
  if (!engine) {
    throw std::runtime_error(
        "Cannot begin a turn after the request's engine has been destroyed.");
  }
  return engine->BeginTurn(shared_from_this(), tokens, options);
}

uint64_t Request::BeginTurn(const std::string& prompt, const TurnOptions& options, const Images* images) {
  auto engine = engine_.lock();
  if (!engine) throw std::runtime_error("Cannot begin a turn after the request's engine has been destroyed.");
  return engine->BeginTurn(shared_from_this(), prompt, options, images);
}

void Request::ReserveMedia(size_t count) {
  if (count == 0) return;
  media_.reserve(media_.size() + count);
  prefix_tokens_.reserve(max_session_tokens_);
}

void Request::AppendMedia(std::span<const MediaSpan> media) noexcept {
  media_.insert(media_.end(), media.begin(), media.end());
}

bool Request::RetryMediaPreparation(const std::shared_ptr<MediaItem>& item) noexcept {
  if (failed_media_.lock() != item) {
    failed_media_ = item;
    media_preparation_retried_ = false;
  }
  return !std::exchange(media_preparation_retried_, true);
}

void Request::ClearMediaPreparationFailure() noexcept {
  failed_media_.reset();
  media_preparation_retried_ = false;
}

std::span<const int32_t> Request::PrefixTokensCpu() const {
  if (media_.empty()) return tokens_host_;
  prefix_tokens_.assign(tokens_host_.begin(), tokens_host_.end());
  // These private IDs are never decoder inputs. Exact item interning gives every media row a
  // distinct identity while preserving the cache's collision-checked token and parent comparisons.
  for (const auto& span : media_) {
    const auto end = std::min(tokens_host_.size(), span.start + span.item->rows);
    for (size_t row = span.start; row < end; ++row)
      prefix_tokens_[row] = -span.item->prefix_base - static_cast<int32_t>(row - span.start);
  }
  return prefix_tokens_;
}

std::array<int64_t, 3> Request::Position(size_t row) const {
  return MediaPosition(media_, row);
}

void Request::RewindToStartOfTurn(uint64_t turn_id) {
  if (IsClosed(status_)) {
    throw std::runtime_error("Cannot rewind a closed request.");
  }
  auto engine = engine_.lock();
  if (!engine) {
    throw std::runtime_error(
        "Cannot rewind after the request's engine has been destroyed.");
  }
  engine->RewindRequestToStartOfTurn(shared_from_this(), turn_id);
}

int64_t Request::CurrentSequenceLength() const {
  return search_->GetSequenceLength();
}

int64_t Request::CommittedSequenceLength() const {
  return CurrentSequenceLength() - static_cast<int64_t>(staged_draft_count_);
}

int Request::TurnEosFloor() const noexcept {
  if (turn_policy_.min_generated_tokens == 0) {
    return 0;
  }
  return static_cast<int>(static_cast<size_t>(prompt_sequence_length_) +
                          turn_policy_.min_generated_tokens);
}

const char* Request::DraftTokenValidationError(bool allow_unbounded_top_k) const noexcept {
  if (const auto engine = engine_.lock(); engine && engine->RecomputePreemptionEnabled()) {
    return "Speculative drafts are not supported with recompute preemption.";
  }
  // A stop-enabled turn is not excluded here: draft verification observes target-accepted tokens
  // through stop_controller_ in exactly the same committed order the ordinary one-token path uses
  // (CommitAcceptedDraftsForTransaction for greedy verification, StageGenerationForTransaction for
  // sampled/batched verification), so it drafts and verifies normally.
  if (guidance_logits_processor_ && !guidance_logits_processor_->DelimitedOpeningToken()) {
    return "Speculative draft tokens are not supported with guidance.";
  }

  if (guidance_logits_processor_ && guidance_logits_processor_->IsDelimitedActive()) {
    return "Speculative draft tokens are not supported inside a delimited region.";
  }
  if (!allow_unbounded_top_k && !turn_policy_.IsGreedy() && turn_policy_.top_k <= 0) {
    return "Sampled speculative draft tokens require a positive top_k.";
  }
  if (turn_policy_.repetition_penalty != 1.0f || turn_policy_.no_repeat_ngram_size > 0) {
    return "Speculative draft tokens require repetition_penalty 1 and no_repeat_ngram_size 0.";
  }
  return nullptr;
}

bool Request::HasDelimitedGuidance() const {
  return guidance_logits_processor_ &&
         guidance_logits_processor_->DelimitedOpeningToken().has_value();
}

bool Request::HasGuidance() const {
  return guidance_logits_processor_ &&
         (!HasDelimitedGuidance() || guidance_logits_processor_->IsDelimitedActive());
}

void Request::SetDraftTokens(std::span<const int32_t> tokens) {
  SetDraftTokensImpl(tokens, /*allow_unbounded_top_k=*/false);
}

void Request::SetDraftTokensImpl(std::span<const int32_t> tokens, bool allow_unbounded_top_k) {
  if (staged_draft_count_ != 0) {
    throw std::runtime_error("Cannot replace draft tokens while a step is in flight.");
  }
  if (IsClosed(status_)) {
    throw std::runtime_error("Cannot propose draft tokens for a closed request.");
  }
  if (tokens.empty()) {
    draft_tokens_.clear();
    draft_token_distributions_.clear();
    draft_tree_parent_ids_.clear();
    draft_tree_depths_.clear();
    accepted_tree_nodes_.clear();
    return;
  }
  if (!IsExecuting(status_) || IsPrefill()) {
    throw std::runtime_error(
        "Speculative draft tokens may only be proposed when the request is ready to decode.");
  }
  if (const char* error = DraftTokenValidationError(allow_unbounded_top_k)) {
    throw std::runtime_error(error);
  }
  auto engine = engine_.lock();
  if (!engine) {
    throw std::runtime_error("Cannot propose draft tokens before the request is added to an engine.");
  }
  const size_t max_drafts =
      allow_unbounded_top_k ? engine->MaxDraftTreeTokensPerStep() : engine->MaxDraftTokensPerStep();
  if (max_drafts == 0) {
    throw std::runtime_error("This engine does not support speculative draft verification.");
  }
  if (tokens.size() > max_drafts) {
    throw std::runtime_error(
        "A step accepts at most " + std::to_string(max_drafts) + " draft tokens.");
  }
  if (guidance_logits_processor_) {
    if (const auto opener = guidance_logits_processor_->DelimitedOpeningToken()) {
      const auto boundary = std::find(tokens.begin(), tokens.end(), *opener);
      // The marker itself must be selected by the target in its final sampling row. Verifying
      // it as a draft would also verify the *next* argument row with unguided logits.
      tokens = tokens.first(static_cast<size_t>(boundary - tokens.begin()));
    }
  }
  ValidateAppendLength(
      max_session_tokens_, static_cast<size_t>(CurrentSequenceLength()), tokens.size());
  if (tokens_host_.capacity() < tokens_host_.size() + tokens.size()) {
    throw std::logic_error("The request host token mirror does not have reserved draft capacity.");
  }
  draft_tokens_.assign(tokens.begin(), tokens.end());
  draft_token_distributions_.clear();
  draft_tree_parent_ids_.clear();
  draft_tree_depths_.clear();
  accepted_tree_nodes_.clear();
}

void Request::SetDraftTokenDistributions(
    std::span<const TargetTokenSelection> distributions) {
  std::vector<int32_t> tokens;
  tokens.reserve(distributions.size());
  for (const auto& distribution : distributions) {
    if (distribution.indices.empty() || distribution.indices.size() != distribution.probs.size()) {
      throw std::runtime_error("Each independent draft distribution must be non-empty and aligned.");
    }
    tokens.push_back(SampleSparseToken(distribution.indices, distribution.probs, draft_rng_));
  }
  SetDraftTokens(tokens);
  draft_token_distributions_.assign(distributions.begin(),
                                    distributions.begin() + draft_tokens_.size());
}

void Request::SetSampledDraftTokens(std::span<const int32_t> tokens,
                                    std::span<const TargetTokenSelection> distributions) {
  if (tokens.size() != distributions.size()) {
    throw std::runtime_error("Each sampled draft token needs the distribution it was drawn from.");
  }
  for (const auto& distribution : distributions) {
    if (distribution.indices.empty() || distribution.indices.size() != distribution.probs.size()) {
      throw std::runtime_error("Each sampled draft distribution must be non-empty and aligned.");
    }
  }
  SetDraftTokens(tokens);
  draft_token_distributions_.assign(distributions.begin(),
                                    distributions.begin() + draft_tokens_.size());
}

void Request::SetDraftTree(std::span<const int32_t> tokens,
                           std::span<const int32_t> parent_ids,
                           std::span<const int32_t> depths,
                           std::span<const TargetTokenSelection> distributions) {
  if (tokens.empty()) {
    SetDraftTokens({});
    return;
  }
  if (auto engine = engine_.lock()) {
    const size_t max_tree_drafts = engine->MaxDraftTreeTokensPerStep();
    if (max_tree_drafts == 0) {
      throw std::runtime_error("This engine does not support speculative draft tree verification.");
    }
    if (tokens.size() > max_tree_drafts) {
      throw std::runtime_error(
          "A tree step accepts at most " + std::to_string(max_tree_drafts) + " draft tokens.");
    }
  }
  if (parent_ids.size() != tokens.size() + 1 || depths.size() != tokens.size() + 1) {
    throw std::runtime_error("SetDraftTree requires parent_ids and depths of length tokens.size() + 1.");
  }
  if (!distributions.empty() && distributions.size() != tokens.size()) {
    throw std::runtime_error("SetDraftTree distributions must be empty or match tokens.size().");
  }
  for (size_t i = 0; i < distributions.size(); ++i) {
    const auto& distribution = distributions[i];
    if (distribution.indices.empty() || distribution.indices.size() != distribution.probs.size()) {
      throw std::runtime_error("Each sampled tree draft distribution must be non-empty and aligned.");
    }
    double probability_sum = 0.0;
    bool contains_proposed_token = false;
    std::unordered_set<int32_t> seen;
    for (size_t j = 0; j < distribution.indices.size(); ++j) {
      const auto token = distribution.indices[j];
      const auto probability = distribution.probs[j];
      if (token < 0 || static_cast<size_t>(token) >= static_cast<size_t>(params_->config.model.vocab_size) ||
          !seen.insert(token).second ||
          !std::isfinite(probability) || probability < 0.0f) {
        throw std::runtime_error(
            "Sampled tree draft distributions require valid unique token IDs and finite nonnegative probabilities.");
      }
      probability_sum += probability;
      contains_proposed_token |= token == tokens[i] && probability > 0.0f;
    }
    if (std::abs(probability_sum - 1.0) > 1e-5 || !contains_proposed_token) {
      throw std::runtime_error(
          "Sampled tree draft probabilities must sum to one and assign positive mass to the proposed token.");
    }
  }
  if (parent_ids[0] != -1 || depths[0] != 0) {
    throw std::runtime_error("SetDraftTree root node must have parent -1 and depth 0.");
  }
  for (size_t i = 1; i < parent_ids.size(); ++i) {
    if (parent_ids[i] < 0 || static_cast<size_t>(parent_ids[i]) >= i ||
        depths[i] != depths[static_cast<size_t>(parent_ids[i])] + 1) {
      throw std::runtime_error(
          "SetDraftTree requires topological parent_ids and each child depth equal to its parent depth + 1.");
    }
  }
  SetDraftTokensImpl(tokens, /*allow_unbounded_top_k=*/true);
  const size_t kept = draft_tokens_.size();
  if (kept > 0) {
    draft_tree_parent_ids_.assign(parent_ids.begin(), parent_ids.begin() + kept + 1);
    draft_tree_depths_.assign(depths.begin(), depths.begin() + kept + 1);
    if (!distributions.empty()) {
      draft_token_distributions_.assign(distributions.begin(), distributions.begin() + kept);
    }
  }
}

void Request::StageAcceptedTreePath(std::span<const int32_t> accepted_draft_tokens,
                                    std::span<const int32_t> accepted_nodes) {
  if (accepted_nodes.size() != accepted_draft_tokens.size() + 1 ||
      accepted_draft_tokens.size() > draft_tokens_.size()) {
    throw std::logic_error("StageAcceptedTreePath received mismatched tree acceptance counts.");
  }
  std::copy(accepted_draft_tokens.begin(), accepted_draft_tokens.end(), draft_tokens_.begin());
  accepted_tree_nodes_.assign(accepted_nodes.begin(), accepted_nodes.end());
}

std::span<const int32_t> Request::StagedDraftTokens() const {
  return std::span<const int32_t>{draft_tokens_}.subspan(0, staged_draft_count_);
}

std::span<const TargetTokenSelection> Request::StagedDraftTokenDistributions() const {
  return std::span<const TargetTokenSelection>{draft_token_distributions_}.subspan(
      0, std::min(staged_draft_count_, draft_token_distributions_.size()));
}

bool Request::IsStopToken(int32_t token) const {
  const auto& stop_tokens = params_->config.model.eos_token_id;
  return std::find(stop_tokens.begin(), stop_tokens.end(), token) != stop_tokens.end();
}

void Request::AppendDraftsForTransaction(size_t draft_count) {
  if (draft_count == 0) {
    return;
  }
  if (staged_draft_count_ != 0 || draft_count > draft_tokens_.size()) {
    throw std::logic_error("The step staged more draft tokens than the request proposed.");
  }

  const std::span<const int32_t> drafts{draft_tokens_.data(), draft_count};
  auto device_tokens = AllocateOnDevice(*params_, drafts);
  search_->AppendTokens(device_tokens);
  tokens_host_.insert(tokens_host_.end(), drafts.begin(), drafts.end());
  staged_draft_count_ = draft_count;
  accepted_draft_count_ = 0;
  evaluated_draft_count_ = 0;
  draft_verification_.Reset();
}

void Request::CommitAcceptedDraftsForTransaction(size_t accepted_count,
                                                 std::span<const size_t> tree_evaluated) {
  if (accepted_count > staged_draft_count_) {
    throw std::logic_error("The step accepted more draft tokens than it staged.");
  }
  if (!tree_evaluated.empty() && tree_evaluated.size() != accepted_count + 1) {
    throw std::logic_error("Tree verification did not count proposals for every selected token.");
  }
  const size_t proposed_count = staged_draft_count_;
  const size_t committed_length =
      static_cast<size_t>(CurrentSequenceLength()) - proposed_count;
  tokens_host_.resize(tokens_host_.size() - proposed_count);
  search_->RewindTo(committed_length);
  staged_draft_count_ = 0;
  accepted_draft_count_ = 0;
  evaluated_draft_count_ = 0;
  draft_verification_.Reset();

  if (accepted_count > 1 && !guidance_logits_processor_ && !stop_controller_ &&
      !search_->IsDone() &&
      (!turn_policy_.max_generated_tokens ||
       turn_generated_tokens_ + accepted_count < *turn_policy_.max_generated_tokens) &&
      committed_length + accepted_count < static_cast<size_t>(params_->search.max_length) &&
      committed_length + accepted_count < max_session_tokens_) {
    bool any_eos = false;
    for (size_t offset = 0; offset < accepted_count; ++offset) {
      if (IsStopToken(draft_tokens_[offset])) {
        any_eos = true;
        break;
      }
    }
    if (!any_eos) {
      const std::span<const int32_t> accepted_span{draft_tokens_.data(), accepted_count};
      const int64_t seq_before = CurrentSequenceLength();
      search_->CommitTokens(accepted_span);
      if (CurrentSequenceLength() != seq_before + static_cast<int64_t>(accepted_count)) {
        throw std::logic_error("Committing accepted drafts produced an invalid sequence transition.");
      }
      tokens_host_.insert(tokens_host_.end(), accepted_span.begin(), accepted_span.end());
      staged_draft_count_ = accepted_count;
      accepted_draft_count_ = accepted_count;
      evaluated_draft_count_ = tree_evaluated.empty()
                                   ? accepted_count + (accepted_count < proposed_count ? 1 : 0)
                                   : tree_evaluated.back();
      return;
    }
  }

  for (size_t offset = 0; offset < accepted_count; ++offset) {
    // Include the checks for this token even when it ends generation; later selections are
    // discarded. Linear verification examines one proposal here, whereas a tree may try siblings.
    evaluated_draft_count_ = tree_evaluated.empty() ? evaluated_draft_count_ + 1 : tree_evaluated[offset];
    const int32_t token = draft_tokens_[offset];
    const int64_t sequence_length_before = CurrentSequenceLength();
    search_->CommitToken(token);
    const int64_t sequence_length_after = CurrentSequenceLength();
    if (sequence_length_after == sequence_length_before + 1) {
      tokens_host_.push_back(token);
      ++staged_draft_count_;
      ++accepted_draft_count_;
      if (guidance_logits_processor_) {
        int32_t committed = token;
        guidance_logits_processor_->CommitTokens(std::span<int32_t>{&committed, 1});
      }
      // Only an actually-appended token reaches the matcher here, exactly mirroring the ordinary
      // one-token path's token_appended gate in StageGeneration(): an accepted draft that turns out
      // to be EOS commits (GreedySearch_Cpu::CommitToken marks the search done) without appending,
      // so its bytes must never reach the controller or be able to produce a StopString result.
      if (stop_controller_) {
        if (const auto& match = stop_controller_->ObserveToken(token)) {
          draft_verification_.stop_match_index = static_cast<int32_t>(match->index);
          draft_verification_.completed_generation = true;
          break;
        }
      }
    } else if (sequence_length_after != sequence_length_before ||
               !search_->IsDone()) {
      throw std::logic_error(
          "Committing an accepted draft produced an invalid sequence transition.");
    }
    const bool turn_limit_reached =
        turn_policy_.max_generated_tokens &&
        turn_generated_tokens_ + accepted_draft_count_ >=
            *turn_policy_.max_generated_tokens;
    if (search_->IsDone() || turn_limit_reached) {
      draft_verification_.completed_generation = true;
      draft_verification_.eos =
          search_->IsDone() && contains(params_->config.model.eos_token_id, token);
      if (draft_verification_.eos) {
        draft_verification_.eos_token_id = token;
      }
      break;
    }
  }
  // The loop above only ever runs offsets 0..accepted_count-1 (all already argmax-confirmed by the
  // caller): a genuinely rejected draft at offset accepted_count, if any, is never processed by it
  // at all -- that comparison already happened in the caller (ScheduledRequests::SelectSampledRows)
  // before this function was even called. If the loop completed normally (no stop match, EOS, or
  // turn/context limit interrupted it) and the caller proposed more drafts than were confirmed,
  // that rejected position was examined (compared against the target's own argmax and found not to
  // match) even though it is not processed here, so it counts too.
  if (!draft_verification_.completed_generation) {
    if (!tree_evaluated.empty()) {
      evaluated_draft_count_ = tree_evaluated.back();
    } else if (accepted_count < proposed_count) {
      ++evaluated_draft_count_;
    }
  }
}

void Request::RewindDraftsForTransaction(size_t accepted_count) {
  if (accepted_count > staged_draft_count_) {
    throw std::logic_error("The step accepted more draft tokens than it staged.");
  }
  const size_t rejected_count = staged_draft_count_ - accepted_count;
  accepted_draft_count_ = accepted_count;
  evaluated_draft_count_ = accepted_count;
  if (rejected_count == 0) {
    return;
  }

  staged_draft_count_ = accepted_count;
  tokens_host_.resize(tokens_host_.size() - rejected_count);
  search_->RewindTo(static_cast<size_t>(CurrentSequenceLength()) - rejected_count);
}

void Request::AppendAcceptedSampledToken(int32_t token) {
  if (accepted_draft_count_ >= draft_tokens_.size()) {
    throw std::logic_error("Sampled verification accepted more tokens than were proposed as drafts.");
  }
  tokens_host_.push_back(token);
  ++staged_draft_count_;
  ++accepted_draft_count_;
  ++evaluated_draft_count_;
}

void Request::PromoteFinalStageAsAcceptedDraft(RequestStepResult& result) {
  // Reuses the exact same push/increment AppendAcceptedSampledToken performs for an earlier stage;
  // the only difference is that this token is the one StageGeneration() just staged as this
  // result's own token_appended token, so CommitStep() must not also append it a second time.
  //
  // A confirmed draft this promotes must have actually been appended by StageGeneration() this
  // stage (mirroring the ordinary path's own token_appended semantics): if it were not, the token
  // this mirrors into tokens_host_ below would never have genuinely extended Search's own
  // sequence, silently diverging Request's host mirror from Search. Enforce the
  // confirmed_draft_counts/token_appended invariant before mutating the host mirror.
  if (!result.token_appended) {
    throw std::logic_error(
        "PromoteFinalStageAsAcceptedDraft was called for a stage that never appended a token.");
  }
  AppendAcceptedSampledToken(result.token);
  result.token_appended = false;
}

void Request::DiscardStagedDrafts() noexcept {
  if (staged_draft_count_ != 0) {
    tokens_host_.resize(tokens_host_.size() - staged_draft_count_);
    staged_draft_count_ = 0;
  }
  accepted_draft_count_ = 0;
  evaluated_draft_count_ = 0;
  accepted_tree_nodes_.clear();
  draft_verification_.Reset();
}

RequestStateSnapshot Request::Snapshot() const {
  const int64_t current = CommittedSequenceLength();
  RequestStateSnapshot snapshot;
  snapshot.request_id = this;
  snapshot.status = status_;
  snapshot.current_sequence_length = current;
  snapshot.processed_sequence_length = processed_sequence_length_;
  snapshot.is_prefill = IsPrefill();
  snapshot.has_current_turn = has_current_turn_;
  snapshot.current_turn_id = current_turn_id_;
  snapshot.finish_reason = finish_reason_;
  snapshot.matched_stop_string_index = matched_stop_string_index_;
  snapshot.needs_cache_replay = NeedsCacheReplay();
  snapshot.prefix_adoption_staged = prefix_adoption_staged_;
  snapshot.preemption_count = preemption_count_;
  snapshot.recomputed_token_count = recomputed_token_count_;
  return snapshot;
}

int64_t Request::ProcessedSequenceLength() const {
  return processed_sequence_length_;
}

size_t Request::ScheduledTokenCount() const {
  const size_t unprocessed = static_cast<size_t>(CurrentSequenceLength() - processed_sequence_length_);
  return std::min(scheduled_token_count_, unprocessed);
}

void Request::ScheduleTokens() {
  const size_t unprocessed = static_cast<size_t>(CurrentSequenceLength() - processed_sequence_length_);
  scheduled_token_count_ = Generators::ScheduledTokenCount(unprocessed, PrefillChunkSize());
}

void Request::BindScheduledTokenCount(size_t token_count) {
  // A speculative step also sends the drafts the transaction is about to stage onto the sequence.
  const int64_t remaining = CurrentSequenceLength() - processed_sequence_length_ +
                            static_cast<int64_t>(draft_tokens_.size() - staged_draft_count_);
  if (remaining <= 0 || token_count == 0 ||
      token_count > static_cast<size_t>(remaining)) {
    throw std::runtime_error(
        "The dynamic step token count (" + std::to_string(token_count) +
        ") must be positive and no greater than the remaining token count (" +
        std::to_string(remaining) + ").");
  }
  scheduled_token_count_ = token_count;
}

bool Request::ReadsToSequenceEnd() const {
  return processed_sequence_length_ + static_cast<int64_t>(ScheduledTokenCount()) >= CurrentSequenceLength();
}

bool Request::IsChunkComplete() const {
  return ReadsToSequenceEnd() && forced_tokens_.empty();
}

bool Request::PublishesForcedTokens() const {
  return ReadsToSequenceEnd() && !forced_tokens_.empty();
}

void Request::AdvanceChunk() {
  processed_sequence_length_ += static_cast<int64_t>(ScheduledTokenCount());
}

std::shared_ptr<Request> Request::CreateAuxiliaryDecoderRequest(
    const Model& model,
    size_t max_session_tokens,
    std::shared_ptr<std::atomic<bool>> abandonment_pending,
    const std::shared_ptr<Engine>& engine,
    std::span<const int32_t> tokens) {
  auto request = std::make_shared<Request>(
      model, max_session_tokens, std::move(abandonment_pending));
  request->AttachToEngine(engine);
  // The shadow is never admitted through BeginTurn, so it starts decoding directly and treats the
  // tokens it mirrors from the target as its prompt.
  request->status_ = RequestStatus::Active;
  request->AppendTokensForAuxiliaryDecoder(tokens);
  request->prompt_sequence_length_ = request->CurrentSequenceLength();
  return request;
}

void Request::AppendTokensForAuxiliaryDecoder(std::span<const int32_t> tokens) {
  if (status_ != RequestStatus::Active || tokens.empty() ||
      processed_sequence_length_ != CurrentSequenceLength()) {
    throw std::logic_error(
        "Auxiliary decoder tokens require an active request with no pending rows.");
  }
  ValidateAppendLength(max_session_tokens_, static_cast<size_t>(CurrentSequenceLength()), tokens.size());
  auto device_tokens = AllocateOnDevice(*params_, tokens);
  search_->AppendTokens(device_tokens);
  tokens_host_.insert(tokens_host_.end(), tokens.begin(), tokens.end());
}

void Request::AppendTokensForAuxiliaryDecoder(DeviceSpan<int32_t> tokens) {
  if (status_ != RequestStatus::Active || tokens.empty() ||
      processed_sequence_length_ != CurrentSequenceLength()) {
    throw std::logic_error(
        "Auxiliary decoder tokens require an active request with no pending rows.");
  }
  ValidateAppendLength(max_session_tokens_, static_cast<size_t>(CurrentSequenceLength()), tokens.size());
  search_->AppendTokens(tokens);
  const int32_t non_pad = params_->config.model.pad_token_id == 0 ? 1 : 0;
  tokens_host_.insert(tokens_host_.end(), tokens.size(), non_pad);
}

void Request::RewindAuxiliaryDecoderTo(size_t sequence_length) {
  if (status_ != RequestStatus::Active ||
      processed_sequence_length_ != CurrentSequenceLength() ||
      sequence_length > static_cast<size_t>(processed_sequence_length_)) {
    throw std::logic_error(
        "Auxiliary decoder rewind requires an active request at a processed sequence boundary.");
  }
  search_->RewindTo(sequence_length);
  tokens_host_.resize(sequence_length);
  processed_sequence_length_ = static_cast<int64_t>(sequence_length);
  scheduled_token_count_ = 0;
}

void Request::CommitAuxiliaryDecoderStep() noexcept {
  processed_sequence_length_ += static_cast<int64_t>(ScheduledTokenCount());
  scheduled_token_count_ = 0;
}

DeviceSpan<int32_t> Request::UnprocessedTokens() {
  auto sequence = search_->GetSequence(0);
  return sequence.subspan(processed_sequence_length_, ScheduledTokenCount());
}

std::span<const int32_t> Request::UnprocessedTokensCpu() const {
  const size_t begin = static_cast<size_t>(processed_sequence_length_);
  const size_t end = begin + ScheduledTokenCount();
  if (end > tokens_host_.size())
    throw std::runtime_error("The host token mirror is out of sync with the search sequence.");

  return std::span<const int32_t>{tokens_host_}.subspan(begin, end - begin);
}

void Request::StagePrefixAdoption(size_t adopted_tokens) {
  if (!IsQueued(status_) || prefix_adoption_staged_ ||
      processed_sequence_length_ != 0 || adopted_tokens == 0 ||
      adopted_tokens >= static_cast<size_t>(CurrentSequenceLength()) ||
      adopted_tokens > tokens_host_.size()) {
    throw std::runtime_error(
        "A cached prefix can only be staged for an unprocessed queued request.");
  }
  prefix_adoption_previous_length_ = adopted_prefix_length_;
  prefix_adoption_previous_cached_tokens_ = turn_cached_prompt_tokens_;
  processed_sequence_length_ = static_cast<int64_t>(adopted_tokens);
  adopted_prefix_length_ = adopted_tokens;
  // Re-adopting KV during the same Turn is not another cached prompt admission.
  if (!needs_replay_after_preemption_ || preemption_turn_id_ != current_turn_id_) {
    const size_t turn_start = tokens_host_.size() - turn_prompt_tokens_;
    turn_cached_prompt_tokens_ =
        adopted_tokens > turn_start ? adopted_tokens - turn_start : 0;
  }
  prefix_adoption_staged_ = true;
}

void Request::RollbackPrefixAdoption() noexcept {
  if (!prefix_adoption_staged_) {
    return;
  }
  processed_sequence_length_ = 0;
  adopted_prefix_length_ = prefix_adoption_previous_length_;
  turn_cached_prompt_tokens_ = prefix_adoption_previous_cached_tokens_;
  prefix_adoption_staged_ = false;
  scheduled_token_count_ = 0;
}

bool Request::IsTurnComplete() const {
  return status_ == RequestStatus::TurnComplete;
}

bool Request::IsPrefill() const {
  return processed_sequence_length_ < prompt_sequence_length_ ||
         (needs_replay_after_preemption_ &&
          processed_sequence_length_ < static_cast<int64_t>(recompute_sequence_length_));
}

bool Request::CanSuspendForRecompute() const {
  return (IsExecuting(status_) || Generators::IsTurnComplete(status_)) &&
         finish_reason_ != GenerationFinishReason::Failed &&
         processed_sequence_length_ > 0 && !prefix_adoption_staged_ &&
         draft_tokens_.empty() && staged_draft_count_ == 0 &&
         (Generators::IsTurnComplete(status_) || !IsPrefill());
}

void Request::SuspendForRecompute() noexcept {
  assert(CanSuspendForRecompute());
  recompute_sequence_length_ = tokens_host_.size();
  // A canceled partial replay may be evicted again before rebuilding its earlier discarded KV.
  recompute_processed_length_ = std::max(
      recompute_processed_length_, static_cast<size_t>(processed_sequence_length_));
  preemption_turn_id_ = current_turn_id_;
  processed_sequence_length_ = 0;
  scheduled_token_count_ = 0;
  decode_steps_since_admission_ = 0;
  generated_since_admission_ = false;
  needs_replay_after_preemption_ = true;
  ++preemption_count_;
  if (!Generators::IsTurnComplete(status_)) {
    status_ = RequestStatus::Suspended;
  }
}

void Request::GenerateNextTokens(DeviceSpan<float> logits, bool guidance_applied) {
  PrepareGeneration(logits, guidance_applied);
  SelectNextToken();
}

void Request::SaveStateForTransaction() {
  auto guidance_checkpoint = guidance_logits_processor_
                                 ? guidance_logits_processor_->Clone()
                                 : nullptr;
  search_->SaveStateForTransaction();
  guidance_transaction_checkpoint_ = std::move(guidance_checkpoint);
  transaction_rng_ = rng_;
  transaction_processed_sequence_length_ = processed_sequence_length_;
  transaction_tokens_host_size_ = tokens_host_.size();
  transaction_forced_tokens_size_ = forced_tokens_.size();
  if (HasDraftTree()) {
    transaction_draft_tokens_ = draft_tokens_;
  } else {
    transaction_draft_tokens_.clear();
  }
  stop_controller_transaction_checkpoint_ =
      stop_controller_ ? stop_controller_->TurnTokens().size() : 0;
}

void Request::SaveStateForNewTurnTransaction() {
  // Every terminal path releases the previous turn's guidance cursor and stop controller, and this
  // turn's replacements are installed only by CommitTurnAdmission(), so a rolled back admission has
  // neither to restore. The same paths discard any reseed the previous turn left pending, so this
  // admission cannot promote a stale seed when it commits.
  if (guidance_logits_processor_ || stop_controller_ ||
      pending_reseed_ || pending_reseed_applied_) {
    assert(false && "A new turn cannot inherit resources from the previous turn.");
    throw std::logic_error(
        "Cannot begin a new turn while resources from the previous turn remain active.");
  }
  search_->SaveStateForTransaction();
  guidance_transaction_checkpoint_.reset();
  transaction_rng_ = rng_;
  transaction_processed_sequence_length_ = processed_sequence_length_;
  transaction_tokens_host_size_ = tokens_host_.size();
  transaction_forced_tokens_size_ = forced_tokens_.size();
  transaction_draft_tokens_.clear();
  stop_controller_transaction_checkpoint_ = 0;
}

void Request::SaveStateForExternalSamplingTransaction() {
  auto guidance_checkpoint = guidance_logits_processor_
                                 ? guidance_logits_processor_->Clone()
                                 : nullptr;
  search_->SaveStateForExternalSamplingTransaction();
  guidance_transaction_checkpoint_ = std::move(guidance_checkpoint);
  transaction_rng_ = rng_;
  transaction_processed_sequence_length_ = processed_sequence_length_;
  transaction_tokens_host_size_ = tokens_host_.size();
  transaction_forced_tokens_size_ = forced_tokens_.size();
  if (HasDraftTree()) {
    transaction_draft_tokens_ = draft_tokens_;
  } else {
    transaction_draft_tokens_.clear();
  }
  stop_controller_transaction_checkpoint_ =
      stop_controller_ ? stop_controller_->TurnTokens().size() : 0;
}

RequestStepResult Request::ApplyLogitsForTransaction(DeviceSpan<float> logits,
                                                     bool guidance_applied) {
  const auto sequence_length_before = CurrentSequenceLength();
  PrepareGenerationForTransaction(logits, guidance_applied);
  SelectNextToken();
  return StageGeneration(sequence_length_before);
}

void Request::PrepareGenerationForTransaction(DeviceSpan<float> logits,
                                              bool guidance_applied) {
  ApplyLogitsProcessors(logits, guidance_applied);
}

RequestStepResult Request::StageGenerationForTransaction(
    const RequestStepPlan& plan) {
  // Accepted drafts have already extended the sequence, so the baseline has to match the one
  // ApplyLogitsForTransaction reads after they commit. Without the offset a step that ends on an
  // unappended EOS would look like it appended a token.
  return StageGeneration(
      plan.sequence_length_before + static_cast<int64_t>(accepted_draft_count_));
}

RequestStepResult Request::StageDraftCompletionForTransaction() {
  if (!draft_verification_.completed_generation) {
    throw std::logic_error(
        "Draft completion was staged before verification completed generation.");
  }

  GenerationFinishReason finish_reason = GenerationFinishReason::ContextLimit;
  int32_t matched_stop_string_index = -1;
  // Stop-string precedence over the turn/context limit was already decided when this token was
  // observed, immediately after it was accepted in CommitAcceptedDraftsForTransaction()'s loop --
  // mirroring StageGeneration()'s identical precedence for the ordinary one-token path.
  if (draft_verification_.stop_match_index >= 0) {
    finish_reason = GenerationFinishReason::StopString;
    matched_stop_string_index = draft_verification_.stop_match_index;
  } else {
    const bool turn_limit_reached =
        turn_policy_.max_generated_tokens &&
        turn_generated_tokens_ + accepted_draft_count_ >=
            *turn_policy_.max_generated_tokens;
    // An accepted EOS does not append, so it cannot newly reach the turn limit at the same
    // position. The order here is therefore deliberate but unobservable for a valid turn.
    if (turn_limit_reached) {
      finish_reason = GenerationFinishReason::TurnLimit;
    } else if (draft_verification_.eos) {
      finish_reason = GenerationFinishReason::EosToken;
    }
  }
  RequestStepResult result{
      draft_verification_.eos_token_id,
      false,
      true,
      finish_reason,
      matched_stop_string_index,
  };
  StageVisibleTokens(result, accepted_draft_count_, std::nullopt);
  return result;
}

RequestStepResult Request::StageForcedTokensForTransaction() {
  if (!PublishesForcedTokens()) {
    throw std::logic_error("Forced tokens were staged for a step that does not publish them.");
  }
  RequestStepResult result;
  StageForcedTokens(result, kMaxGrammarCommitTokensPerStep);
  StageVisibleTokens(result, 0, std::nullopt, StagedForcedTokens());
  return result;
}

void Request::RestoreStateForTransaction() {
  search_->RestoreStateForTransaction();
  rng_ = transaction_rng_;
  processed_sequence_length_ = transaction_processed_sequence_length_;
  tokens_host_.resize(transaction_tokens_host_size_);
  if (!transaction_draft_tokens_.empty()) {
    draft_tokens_ = transaction_draft_tokens_;
  }
  accepted_tree_nodes_.clear();
  staged_draft_count_ = 0;
  accepted_draft_count_ = 0;
  evaluated_draft_count_ = 0;
  scheduled_token_count_ = 0;
  draft_verification_.Reset();
  staged_forced_token_count_ = 0;
  forced_tokens_.resize(transaction_forced_tokens_size_);
  // The pending reseed itself is deliberately kept so the retry reseeds identically; only its
  // "already applied to the live streams" marker is undone, because rng_ was just rolled back.
  pending_reseed_applied_ = false;
  if (guidance_transaction_checkpoint_) {
    guidance_logits_processor_ = std::move(guidance_transaction_checkpoint_);
  }
  // Replays the checkpointed token history through a freshly created stream. The tokenizer stream
  // is not cloneable, so this is the only correctness-preserving way to undo a speculatively
  // observed token; a replay failure propagates so the caller can treat rollback as having failed.
  if (stop_controller_) {
    stop_controller_->RollbackTo(stop_controller_transaction_checkpoint_);
  }
}

void Request::QueueStateRestoreForTransaction() {
  search_->QueueStateRestoreForTransaction();
  rng_ = transaction_rng_;
  processed_sequence_length_ = transaction_processed_sequence_length_;
  tokens_host_.resize(transaction_tokens_host_size_);
  if (!transaction_draft_tokens_.empty()) {
    draft_tokens_ = transaction_draft_tokens_;
  }
  accepted_tree_nodes_.clear();
  staged_draft_count_ = 0;
  accepted_draft_count_ = 0;
  evaluated_draft_count_ = 0;
  scheduled_token_count_ = 0;
  draft_verification_.Reset();
  staged_forced_token_count_ = 0;
  forced_tokens_.resize(transaction_forced_tokens_size_);
  pending_reseed_applied_ = false;
  // Deliberately does not replay the stop controller yet: like the guidance checkpoint swap below,
  // that work is deferred to CompleteStateRestoreForTransaction() so this stays lightweight
  // bookkeeping that cannot itself allocate, decode, or throw.
}

void Request::CompleteStateRestoreForTransaction() {
  search_->CompleteStateRestoreForTransaction();
  if (guidance_transaction_checkpoint_) {
    guidance_logits_processor_ = std::move(guidance_transaction_checkpoint_);
  }
  // See RestoreStateForTransaction(): recreates the stream and replays the checkpointed history. A
  // replay failure here propagates through ScheduledRequests::RestoreStateForTransaction() to the
  // Engine's existing rollback-failure handling, which marks the Engine unhealthy and publishes the
  // fatal outcome -- exactly like any other queued-restore-completion failure.
  if (stop_controller_) {
    stop_controller_->RollbackTo(stop_controller_transaction_checkpoint_);
  }
}

void Request::CommitStateForTransaction() {
  search_->CommitStateForTransaction();
  guidance_transaction_checkpoint_.reset();
  // A reseed becomes durable only once the step that consumed it commits, so a rolled back or
  // never-sampled step leaves both the pending marker and the durable basis exactly as they were.
  if (pending_reseed_applied_) {
    current_seed_basis_ = *pending_reseed_;
    draft_rng_ = MakeDraftRandomGenerator(current_seed_basis_);
    pending_reseed_.reset();
    pending_reseed_applied_ = false;
  }
}

void Request::CommitStep(const RequestStepPlan& plan,
                         const RequestStepResult& result) noexcept {
  const size_t processed_before = static_cast<size_t>(processed_sequence_length_);
  // Draft verification has already retained the accepted prefix in the host mirror and Search.
  // tokens_host_ retains its existing max-length reservation, so the final append cannot allocate
  // at this commit boundary.
  const size_t accepted_drafts = accepted_draft_count_;
  turn_generated_tokens_ += accepted_drafts;
  if (plan.chunk_service_stamp != 0) {
    chunk_service_stamp_ = plan.chunk_service_stamp;
  }
  if (result.token_appended) {
    tokens_host_.push_back(result.token);
    ++turn_generated_tokens_;
  }
  // Forced tokens are committed output the model has not read, so processed_sequence_length_ below
  // stops short of them.
  const auto forced_tokens = StagedForcedTokens();
  tokens_host_.insert(tokens_host_.end(), forced_tokens.begin(), forced_tokens.end());
  turn_generated_tokens_ += forced_tokens.size();
  published_forced_token_count_ += forced_tokens.size();
  staged_forced_token_count_ = 0;
  if (published_forced_token_count_ == forced_tokens_.size()) {
    forced_tokens_.clear();
    published_forced_token_count_ = 0;
  }
  // A verify step reserved cache slots for every draft; the rejected ones were never committed.
  processed_sequence_length_ =
      static_cast<int64_t>(plan.target_cache_slots - (plan.draft_token_count - accepted_drafts));
  if (needs_replay_after_preemption_) {
    const size_t processed_after = static_cast<size_t>(processed_sequence_length_);
    recomputed_token_count_ +=
        std::min(recompute_processed_length_, processed_after) -
        std::min(recompute_processed_length_, processed_before);
    if (processed_after >= recompute_sequence_length_) {
      needs_replay_after_preemption_ = false;
      recompute_sequence_length_ = 0;
      recompute_processed_length_ = 0;
    }
  }
  if (result.token_appended) {
    generated_since_admission_ = true;
    if (!plan.is_prefill) {
      ++decode_steps_since_admission_;
    }
  }
  needs_replay_after_rewind_ = false;
  status_ = result.done ? RequestStatus::TurnComplete : RequestStatus::Active;
  if (result.done) {
    finish_reason_ = result.finish_reason;
    matched_stop_string_index_ = result.matched_stop_string_index;
    ReleaseTurnResources();
  }
  draft_tokens_.clear();
  draft_token_distributions_.clear();
  draft_tree_parent_ids_.clear();
  draft_tree_depths_.clear();
  accepted_tree_nodes_.clear();
  transaction_draft_tokens_.clear();
  staged_draft_count_ = 0;
  accepted_draft_count_ = 0;
  evaluated_draft_count_ = 0;
  draft_verification_.Reset();
}

// Records the tokens this step makes externally visible, in sequence order. Accepted drafts are
// already in tokens_host_; a freshly sampled token and any staged forced tokens are only appended by
// CommitStep.
void Request::StageVisibleTokens(RequestStepResult& result,
                                 size_t committed_count,
                                 std::optional<int32_t> sampled_token,
                                 std::span<const int32_t> forced_tokens) const {
  result.tokens_appended =
      committed_count + static_cast<size_t>(sampled_token.has_value()) + forced_tokens.size();
  result.candidates_consumed = result.tokens_appended +
                               static_cast<size_t>(result.finish_reason == GenerationFinishReason::EosToken);
  if (result.tokens_appended > result.visible_tokens.size()) {
    throw std::logic_error(
        "A single engine step produced more visible tokens than it can report.");
  }
  if (committed_count > tokens_host_.size()) {
    throw std::logic_error(
        "The host token mirror is missing tokens this step committed.");
  }
  const auto committed = std::span<const int32_t>{tokens_host_}.last(committed_count);
  std::copy(committed.begin(), committed.end(), result.visible_tokens.begin());
  result.visible_token_count = committed.size();
  if (sampled_token) {
    result.visible_tokens[result.visible_token_count++] = *sampled_token;
  }
  std::copy(forced_tokens.begin(), forced_tokens.end(),
            result.visible_tokens.begin() + static_cast<ptrdiff_t>(result.visible_token_count));
  result.visible_token_count += forced_tokens.size();
}

void Request::ApplyLogitsProcessors(DeviceSpan<float> logits,
                                    bool guidance_applied) {
  search_->SetLogits(logits);
  if (guidance_logits_processor_ && !guidance_applied) {
    guidance_logits_processor_->ProcessLogits(logits);
  }
  const int eos_floor = TurnEosFloor();
  // An extendable accepting grammar still honors the minimum by suppressing its optional EOS.
  // Once EOS is the grammar's only legal token, guidance termination takes precedence over the
  // floor; masking it as well would leave no valid token to select.
  if (eos_floor > CurrentSequenceLength() &&
      !(guidance_logits_processor_ &&
        guidance_logits_processor_->AllowsOnlyTokens(
            0, params_->config.model.eos_token_id))) {
    search_->ApplyMinLength(eos_floor);
  }
  search_->ApplyRepetitionPenalty(turn_policy_.repetition_penalty);
  search_->ApplyNoRepeatNgram(turn_policy_.no_repeat_ngram_size);
}

void Request::SelectNextToken() {
  if (turn_policy_.IsGreedy()) {
    search_->SelectTop();
  } else if (turn_policy_.top_p > 0.0f && turn_policy_.top_p < 1.0f &&
             turn_policy_.top_k > 1) {
    search_->SampleTopKTopP(turn_policy_.top_k, turn_policy_.top_p,
                            turn_policy_.temperature, rng_);
  } else if (turn_policy_.top_k > 1) {
    search_->SampleTopK(turn_policy_.top_k, turn_policy_.temperature, rng_);
  } else {
    search_->SampleTopP(turn_policy_.top_p, turn_policy_.temperature, rng_);
  }
}

RequestStepResult Request::StageGeneration(int64_t sequence_length_before) {
  search_->CompleteGeneration();
  const bool search_done = search_->IsDone();
  const bool token_appended = CurrentSequenceLength() > sequence_length_before;
  const auto next_tokens = search_->GetNextTokens().CpuSpan();
  const int32_t token = next_tokens.empty() ? 0 : next_tokens.back();
  const size_t generated_tokens_after_step =
      turn_generated_tokens_ + accepted_draft_count_ +
      static_cast<size_t>(token_appended);
  const bool turn_limit_reached =
      turn_policy_.max_generated_tokens &&
      generated_tokens_after_step >= *turn_policy_.max_generated_tokens;
  const bool context_limit_reached =
      static_cast<size_t>(CurrentSequenceLength()) >= max_session_tokens_;
  GenerationFinishReason finish_reason = GenerationFinishReason::None;
  int32_t matched_stop_string_index = -1;
  // Stop strings take precedence over the turn/context limit for the same generated token: a token
  // that would otherwise end the turn on one of those limits still reports StopString when it also
  // completes a match. This check is formally ordered before EOS classification, but
  // GreedySearch_Cpu never appends a single-sequence Request's sampled EOS token because its
  // sampling entry points skip appending once SetNextToken marks the Search done. A real EOS
  // token's bytes therefore never reach the matcher here -- consistent with GenAI tokenizers
  // registering EOS as a special, zero-byte-decoding token by default. Prompt/continuation tokens
  // also never reach this point, and stop_controller_ is null on the no-stop fast path.
  if (token_appended && stop_controller_) {
    if (const auto& match = stop_controller_->ObserveToken(token)) {
      finish_reason = GenerationFinishReason::StopString;
      matched_stop_string_index = static_cast<int32_t>(match->index);
    }
  }
  if (finish_reason == GenerationFinishReason::None) {
    if (search_done && !next_tokens.empty() &&
        contains(params_->config.model.eos_token_id, token)) {
      finish_reason = GenerationFinishReason::EosToken;
    } else if (turn_limit_reached) {
      finish_reason = GenerationFinishReason::TurnLimit;
    } else if (context_limit_reached || search_done) {
      finish_reason = GenerationFinishReason::ContextLimit;
    }
  }
  const bool done = finish_reason != GenerationFinishReason::None;
  RequestStepResult result{
      token,
      token_appended,
      done,
      finish_reason,
      matched_stop_string_index,
  };
  CommitGuidanceToken(result);
  if (guidance_logits_processor_ && token_appended && !done) {
    if (!forced_tokens_.empty()) {
      throw std::logic_error(
          "A Request sampled before publishing its whole forced span.");
    }
    // The grammar computed the whole forced span when it committed the sampled token; only its first
    // tokens become visible this step.
    forced_tokens_ = guidance_logits_processor_->GetFFTokens(0);
    StageForcedTokens(result, kMaxGrammarCommitTokensPerStep - 1);
  }
  StageVisibleTokens(result, accepted_draft_count_,
                     token_appended ? std::optional<int32_t>{token} : std::nullopt,
                     StagedForcedTokens());
  return result;
}

void Request::CommitGuidanceToken(const RequestStepResult& result) {
  if (guidance_logits_processor_ && result.token_appended) {
    int32_t token = result.token;
    guidance_logits_processor_->CommitTokens(std::span<int32_t>{&token, 1});
  }
}

// Stages up to `limit` more of the forced span with StageGeneration()'s stop-string, EOS, turn and
// context checks. Reaching `limit` leaves the rest for a later step; a check that ends the turn
// releases the cursor and drops the unpublished rest of the span.
void Request::StageForcedTokens(RequestStepResult& result, size_t limit) {
  const size_t pending_offset = published_forced_token_count_ + staged_forced_token_count_;
  const auto pending = std::span<const int32_t>{forced_tokens_}.subspan(
      pending_offset, forced_tokens_.size() - pending_offset);
  if (pending.empty()) {
    return;
  }
  if (staged_draft_count_ != 0 || accepted_draft_count_ != 0) {
    throw std::logic_error(
        "Grammar-forced tokens cannot be staged in a step that verifies drafts.");
  }

  for (const int32_t forced_token : pending.first(std::min(limit, pending.size()))) {
    const int64_t sequence_length_before = CurrentSequenceLength();
    search_->CommitToken(forced_token);
    if (CurrentSequenceLength() != sequence_length_before + 1) {
      // Search marks EOS done without appending it, exactly as for a sampled EOS.
      if (search_->IsDone() && contains(params_->config.model.eos_token_id, forced_token)) {
        result.done = true;
        result.finish_reason = GenerationFinishReason::EosToken;
        result.forced_eos_token = forced_token;
        return;
      }
      throw std::logic_error(
          "Committing a grammar-forced token produced an invalid sequence transition.");
    }
    ++staged_forced_token_count_;

    if (stop_controller_) {
      if (const auto& match = stop_controller_->ObserveToken(forced_token)) {
        result.done = true;
        result.finish_reason = GenerationFinishReason::StopString;
        result.matched_stop_string_index = static_cast<int32_t>(match->index);
        return;
      }
    }
    const size_t generated_tokens =
        turn_generated_tokens_ + static_cast<size_t>(result.token_appended) + staged_forced_token_count_;
    if (turn_policy_.max_generated_tokens &&
        generated_tokens >= *turn_policy_.max_generated_tokens) {
      result.done = true;
      result.finish_reason = GenerationFinishReason::TurnLimit;
      return;
    }
    if (static_cast<size_t>(CurrentSequenceLength()) >= max_session_tokens_ ||
        search_->IsDone()) {
      result.done = true;
      result.finish_reason = GenerationFinishReason::ContextLimit;
      return;
    }
  }
}

std::span<const int32_t> Request::StagedForcedTokens() const {
  return std::span<const int32_t>{forced_tokens_}.subspan(published_forced_token_count_,
                                                          staged_forced_token_count_);
}

void Request::PrepareGeneration(DeviceSpan<float> logits,
                                bool guidance_applied) {
  processed_sequence_length_ = search_->GetSequence(0).size();
  ApplyLogitsProcessors(logits, guidance_applied);
}

std::span<const uint32_t> Request::GetReadyGuidanceMask() {
  return guidance_logits_processor_ ? guidance_logits_processor_->GetReadyMask()
                                    : std::span<const uint32_t>{};
}

const std::optional<size_t>& Request::PrefillChunkSize() const noexcept {
  return params_->search.chunk_size;
}

const Config::Speculative& Request::SpeculativeOptions() const {
  return params_->speculative;
}

bool Request::BindNextTokensSlot(DeviceSpan<int32_t> slot) {
  return search_->BindNextTokensSlot(slot);
}

bool Request::SupportsBatchedSampling() const {
  return search_->SupportsBatchedSampling();
}

void Request::OnNextTokensSampled() {
  search_->OnNextTokensSampled();
}

BatchedSamplerState& Request::SamplingState(BatchedSampler& sampler) {
  if (!batched_sampler_state_ || !sampler.OwnsState(*batched_sampler_state_))
    batched_sampler_state_ = sampler.CreateState(current_seed_basis_);
  return *batched_sampler_state_;
}

BatchedSamplerState* Request::ExistingSamplingState(
    BatchedSampler& sampler) const noexcept {
  if (batched_sampler_state_ && sampler.OwnsState(*batched_sampler_state_)) {
    return batched_sampler_state_.get();
  }
  return nullptr;
}

void Request::ApplyPendingSeedForTransaction(BatchedSampler* sampler,
                                             bool device_state_checkpointed) {
  if (!pending_reseed_) {
    return;
  }
  auto* device_state = sampler ? ExistingSamplingState(*sampler) : nullptr;
  // A device stream this step did not checkpoint can neither be reseeded (rollback could not undo
  // it) nor be left behind (CommitStateForTransaction() would promote the seed to the durable basis
  // while that stream still runs the old one, so a later turn that omits a seed would silently
  // continue the wrong stream). ScheduledRequests::BeginTransaction() checkpoints every state a
  // pending reseed targets, and Engine admission rejects samplers that cannot checkpoint, so
  // reaching this is an internal contract violation: fail the step instead of promoting a seed
  // only half of the Request honors.
  if (device_state && !device_state_checkpointed) {
    assert(false &&
           "A pending turn seed targeted a device sampler state this step did not checkpoint.");
    throw std::logic_error(
        "A pending turn seed targeted a device sampler state this step did not checkpoint.");
  }
  // rng_ is checkpointed by every SaveState*ForTransaction() variant, so the host stream can always
  // be reseeded here and rewound by the same rollback that rewinds the tokens it produced.
  rng_ = MakeHostRandomGenerator(*pending_reseed_);
  if (device_state) {
    // Reseeding in place keeps the pooled index, so a reseeded turn neither leaks nor churns
    // sampler-pool slots.
    sampler->ReseedState(*device_state, *pending_reseed_);
  }
  pending_reseed_applied_ = true;
}

void Request::CommitSamplingState(std::unique_ptr<BatchedSamplerState> state) noexcept {
  if (state) {
    batched_sampler_state_ = std::move(state);
  }
}

RequestStepResult Request::CompleteGeneration() {
  search_->CompleteGeneration();
  const auto next_tokens = search_->GetNextTokens().CpuSpan();

  const size_t sequence_length = static_cast<size_t>(CurrentSequenceLength());
  needs_replay_after_rewind_ = false;
  size_t new_token_count{};
  int32_t token{};
  if (sequence_length > tokens_host_.size()) {
    new_token_count = sequence_length - tokens_host_.size();
    if (new_token_count > next_tokens.size())
      throw std::runtime_error("The search produced fewer tokens than it appended to the sequence.");
    auto new_tokens = next_tokens.last(new_token_count);

    tokens_host_.insert(tokens_host_.end(), new_tokens.begin(), new_tokens.end());
    token = new_tokens.back();
    if (guidance_logits_processor_) {
      guidance_logits_processor_->CommitTokens(new_tokens);
    }
    turn_generated_tokens_ += new_token_count;
  }
  const bool turn_limit_reached =
      turn_policy_.max_generated_tokens &&
      turn_generated_tokens_ >= *turn_policy_.max_generated_tokens;
  const bool context_limit_reached =
      static_cast<size_t>(CurrentSequenceLength()) >= max_session_tokens_;
  if (search_->IsDone() || turn_limit_reached || context_limit_reached) {
    status_ = RequestStatus::TurnComplete;
    if (search_->IsDone() && !next_tokens.empty() &&
        contains(params_->config.model.eos_token_id, next_tokens.back())) {
      token = next_tokens.back();
      finish_reason_ = GenerationFinishReason::EosToken;
    } else if (turn_limit_reached) {
      finish_reason_ = GenerationFinishReason::TurnLimit;
    } else {
      finish_reason_ = GenerationFinishReason::ContextLimit;
    }
    ReleaseTurnResources();
  }
  RequestStepResult result{
      token,
      new_token_count != 0,
      Generators::IsTurnComplete(status_),
      finish_reason_,
  };
  StageVisibleTokens(result, new_token_count, std::nullopt);
  return result;
}

int32_t Request::SampleExternalLogits(std::span<const float> logits) {
  if (turn_policy_.IsGreedy() || !IsExecuting(status_) ||
      logits.size() != static_cast<size_t>(params_->config.model.vocab_size)) {
    throw std::logic_error("External sampling requires an active sampled turn and one vocabulary-sized logits row.");
  }
  SampledCategorical distribution;
  ComputeSampledCategorical(logits, turn_policy_.top_k, turn_policy_.top_p,
                            turn_policy_.temperature, distribution);
  return SampleCategoricalToken(distribution.indices, distribution.probs, rng_);
}

void Request::SampleExternalDraftLattice(size_t top_k, std::span<const int32_t> candidate_ids,
                                         std::span<const float> scores, size_t steps,
                                         std::vector<int32_t>& out_tokens,
                                         std::vector<std::vector<int32_t>>& out_dist_indices,
                                         std::vector<std::vector<float>>& out_dist_probs) {
  if (turn_policy_.IsGreedy() || !IsExecuting(status_)) {
    throw std::logic_error("External draft lattice sampling requires an active sampled turn.");
  }
  BlockDrafterLattice lattice;
  lattice.top_k = top_k;
  lattice.candidate_ids.assign(candidate_ids.begin(), candidate_ids.end());
  lattice.scores.assign(scores.begin(), scores.end());
  std::vector<TargetTokenSelection> distributions;
  BlockDrafterSampleLatticePath(lattice, steps, turn_policy_.temperature, turn_policy_.top_k,
                                turn_policy_.top_p, draft_rng_, out_tokens, distributions);
  out_dist_indices.clear();
  out_dist_probs.clear();
  out_dist_indices.reserve(distributions.size());
  out_dist_probs.reserve(distributions.size());
  for (auto& dist : distributions) {
    out_dist_indices.push_back(std::move(dist.indices));
    out_dist_probs.push_back(std::move(dist.probs));
  }
}

int32_t Request::SampleExternalDraftDistribution(std::span<const int32_t> indices,
                                                 std::span<const float> probs) {
  if (turn_policy_.IsGreedy() || !IsExecuting(status_)) {
    throw std::logic_error("External draft distribution sampling requires an active sampled turn.");
  }
  return SampleSparseToken(indices, probs, draft_rng_);
}

Request::ExternalDraftVerification Request::VerifyExternalSampledDraftRow(
    std::span<const float> logits, int32_t draft_token,
    std::span<const int32_t> draft_indices, std::span<const float> draft_probs) {
  if (turn_policy_.IsGreedy() || !IsExecuting(status_) ||
      logits.size() != static_cast<size_t>(params_->config.model.vocab_size)) {
    throw std::logic_error("External sampled draft verification requires an active sampled turn and one vocabulary-sized logits row.");
  }
  SampledCategorical distribution;
  ComputeSampledCategorical(logits, turn_policy_.top_k, turn_policy_.top_p,
                            turn_policy_.temperature, distribution);
  ExternalDraftVerification out{};
  if (!draft_indices.empty() && draft_indices.size() == draft_probs.size()) {
    const float p_target = GetSparseTokenProbability(distribution.indices, distribution.probs, draft_token);
    const float p_draft = GetSparseTokenProbability(draft_indices, draft_probs, draft_token);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    out.accepted = uniform(rng_) < ComputeAcceptProb(p_target, p_draft);
    out.token = out.accepted
                    ? draft_token
                    : SampleCorrectionToken(distribution.indices, distribution.probs,
                                            draft_indices, draft_probs, rng_);
  } else {
    out.token = SampleCategoricalToken(distribution.indices, distribution.probs, rng_);
    out.accepted = (out.token == draft_token);
  }
  out.is_stop = IsStopToken(out.token);
  return out;
}

void Request::ExternalTargetDistribution(std::span<const float> logits, std::vector<int32_t>& indices,
                                         std::vector<float>& probs) {
  if (turn_policy_.IsGreedy() || !IsExecuting(status_) ||
      logits.size() != static_cast<size_t>(params_->config.model.vocab_size)) {
    throw std::logic_error(
        "An external target distribution requires an active sampled turn and one vocabulary-sized logits row.");
  }
  SampledCategorical distribution;
  ComputeSampledCategorical(logits, turn_policy_.top_k, turn_policy_.top_p, turn_policy_.temperature, distribution);
  indices.assign(distribution.indices.begin(), distribution.indices.end());
  probs.assign(distribution.probs.begin(), distribution.probs.end());
}

float Request::SampleExternalUniform() {
  if (turn_policy_.IsGreedy() || !IsExecuting(status_)) {
    throw std::logic_error("External uniform draws require an active sampled turn.");
  }
  std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
  return uniform(rng_);
}

std::mt19937& Request::ExternalDraftRng() {
  if (turn_policy_.IsGreedy() || !IsExecuting(status_)) {
    throw std::logic_error("The external draft generator requires an active sampled turn.");
  }
  return draft_rng_;
}

int32_t Request::SelectGuidedExternalToken(std::span<const float> logits) {
  if (!HasGuidance() || !turn_policy_.IsGreedy() ||
      logits.size() != static_cast<size_t>(params_->config.model.vocab_size)) {
    throw std::logic_error("Guided external selection requires an active greedy turn and a full logits row.");
  }
  const auto mask = GetReadyGuidanceMask();
  if (mask.size() != (logits.size() + 31) / 32) {
    throw std::logic_error("Guidance mask does not match the model vocabulary.");
  }
  const auto allows = [mask](size_t token) { return (mask[token / 32] & (uint32_t{1} << (token % 32))) != 0; };
  const auto& eos = params_->config.model.eos_token_id;
  // LLGuidance uses the primary EOS; the model's other EOS IDs are aliases, not grammar text.
  const bool accepts_eos = !eos.empty() && allows(static_cast<size_t>(eos.front()));
  int32_t best = -1;
  float score = -std::numeric_limits<float>::infinity();
  for (size_t id = 0; id < logits.size(); ++id) {
    const auto token = static_cast<int32_t>(id);
    if ((contains(eos, token) ? accepts_eos : allows(id)) &&
        std::isfinite(logits[id]) && logits[id] > score) {
      score = logits[id];
      best = token;
    }
  }
  return best;
}

bool Request::ExternalTokenEndsTurn(int32_t token) {
  if (!IsExecuting(status_)) {
    throw std::logic_error("Only an active turn can be asked whether a token ends it.");
  }
  // A stop token is not appended, so the stop strings never see it.
  if (IsStopToken(token)) return true;
  return stop_controller_ && stop_controller_->ObserveToken(token).has_value();
}

RequestStepResult Request::CommitExternalTokens(std::span<const int32_t> tokens) {
  if (tokens.empty() || tokens.size() > kMaxGeneratedTokensPerStep) {
    throw std::logic_error("An executor must commit between one and the per-step maximum of tokens.");
  }
  if (!IsExecuting(status_)) {
    throw std::logic_error("Tokens can only be committed to an active request.");
  }
  if (HasGuidance() && tokens.size() != 1) {
    throw std::logic_error("Guided external decoding must commit exactly one token per step.");
  }
  // Everything before this step has been processed by the model, exactly as for sampled steps.
  processed_sequence_length_ = CurrentSequenceLength();
  needs_replay_after_rewind_ = false;

  size_t appended_count = 0;
  size_t consumed_count = 0;
  int32_t last_token = 0;
  GenerationFinishReason finish_reason = GenerationFinishReason::None;
  int32_t matched_stop_string_index = -1;
  for (const int32_t token : tokens) {
    ++consumed_count;
    last_token = token;
    if (guidance_logits_processor_) {
      const auto& eos = params_->config.model.eos_token_id;
      int32_t grammar_token = contains(eos, token) ? eos.front() : token;
      guidance_logits_processor_->CommitTokens({&grammar_token, 1});
    }
    const int64_t sequence_length_before = CurrentSequenceLength();
    search_->CommitToken(token);
    const bool appended = CurrentSequenceLength() > sequence_length_before;
    if (appended) {
      tokens_host_.push_back(token);
      ++turn_generated_tokens_;
      ++appended_count;
      if (stop_controller_) {
        // ExternalTokenEndsTurn() can have observed this token already, with later ones of the step. It stops at a match,
        // which therefore belongs to the last token it observed.
        const auto& observed = stop_controller_->TurnTokens();
        if (observed.size() < turn_generated_tokens_) {
          stop_controller_->ObserveToken(token);
        } else if (observed[turn_generated_tokens_ - 1] != token) {
          throw std::logic_error("An executor committed another token than the one it asked about.");
        }
        if (const auto& match = stop_controller_->Match(); match && observed.size() == turn_generated_tokens_) {
          finish_reason = GenerationFinishReason::StopString;
          matched_stop_string_index = static_cast<int32_t>(match->index);
          break;
        }
      }
    }
    const bool search_done = search_->IsDone();
    const bool turn_limit_reached =
        turn_policy_.max_generated_tokens &&
        turn_generated_tokens_ >= *turn_policy_.max_generated_tokens;
    const bool context_limit_reached =
        static_cast<size_t>(CurrentSequenceLength()) >= max_session_tokens_;
    if (search_done && contains(params_->config.model.eos_token_id, token)) {
      finish_reason = GenerationFinishReason::EosToken;
    } else if (turn_limit_reached) {
      finish_reason = GenerationFinishReason::TurnLimit;
    } else if (context_limit_reached || search_done) {
      finish_reason = GenerationFinishReason::ContextLimit;
    }
    if (finish_reason != GenerationFinishReason::None) {
      break;
    }
  }

  const bool done = finish_reason != GenerationFinishReason::None;
  if (done) {
    status_ = RequestStatus::TurnComplete;
    finish_reason_ = finish_reason;
    matched_stop_string_index_ = matched_stop_string_index;
    ReleaseTurnResources();
  }
  RequestStepResult result{
      last_token,
      appended_count != 0,
      done,
      finish_reason,
      matched_stop_string_index,
  };
  StageVisibleTokens(result, appended_count, std::nullopt);
  result.candidates_consumed = consumed_count;
  result.tokens_appended = appended_count;
  return result;
}

RequestRewindState Request::PrepareRewindToStartOfTurn(
    uint64_t turn_id) const {
  const auto boundary = std::find_if(
      turn_boundaries_.begin(), turn_boundaries_.end(),
      [turn_id](const TurnBoundary& candidate) {
        return candidate.turn_id == turn_id;
      });
  if (boundary == turn_boundaries_.end()) {
    throw std::runtime_error(
        "Cannot rewind to unknown Turn ID " + std::to_string(turn_id) + ".");
  }

  RequestRewindState state;
  state.sequence_length = boundary->sequence_length;
  state.retained_turn_count =
      static_cast<size_t>(boundary - turn_boundaries_.begin());
  state.search = CreateRequestSearch(*params_);
  state.search->DeferCompletion(true);
  if (state.sequence_length != 0) {
    const std::span<const int32_t> retained_tokens{
        tokens_host_.data(), state.sequence_length};
    auto device_tokens =
        AllocateOnDevice(*params_, retained_tokens);
    state.search->AppendTokens(device_tokens);
  }
  return state;
}

void Request::CommitRewind(RequestRewindState&& state) noexcept {
  assert(Generators::IsTurnComplete(status_));
  assert(state.search);
  assert(state.sequence_length <= tokens_host_.size());
  search_ = std::move(state.search);
  tokens_host_.resize(state.sequence_length);
  media_.erase(std::remove_if(media_.begin(), media_.end(),
                              [&](const MediaSpan& span) { return span.start >= state.sequence_length; }),
               media_.end());
  turn_boundaries_.resize(state.retained_turn_count);
  processed_sequence_length_ = 0;
  prompt_sequence_length_ = 0;
  scheduled_token_count_ = 0;
  turn_prompt_tokens_ = 0;
  turn_generated_tokens_ = 0;
  ReleaseTurnResources();
  needs_replay_after_rewind_ = true;
  needs_replay_after_preemption_ = false;
  recompute_sequence_length_ = 0;
  recompute_processed_length_ = 0;
  decode_steps_since_admission_ = 0;
  generated_since_admission_ = false;
}

}  // namespace Generators
