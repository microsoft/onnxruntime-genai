// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "qwen4_graph_executor.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

#include "../models/qwen4_graph.h"
#include "scheduler.h"

namespace Generators {

namespace {

// Runs one draft-sampling call of a Request for the device. A proposal the Request cannot sample (std::invalid_argument for
// a malformed lattice, std::runtime_error for non-finite scores) becomes a recoverable Qwen4DraftProposalError, so the
// device drops that slot's drafts and continues target-only. A std::logic_error that is not std::invalid_argument (the
// Request no longer runs a sampled turn) is a state error and propagates unchanged.
template <typename Fn>
auto RecoverableDraftProposal(Fn&& fn) -> decltype(fn()) {
  try {
    return fn();
  } catch (const Qwen4DraftProposalError&) {
    throw;
  } catch (const std::invalid_argument& e) {
    throw Qwen4DraftProposalError{e.what()};
  } catch (const std::runtime_error& e) {
    throw Qwen4DraftProposalError{e.what()};
  }
}

}  // namespace

// ------------------------------------------------------------------------------------------------
// Session
// ------------------------------------------------------------------------------------------------
Qwen4GraphSession::Qwen4GraphSession(std::shared_ptr<Qwen4DecodeDevice> device, Options options)
    : device_{std::move(device)}, options_{std::move(options)}, completions_{device_ ? std::max<size_t>(1, device_->MaxBatchSize()) : 1} {
  if (!device_) {
    throw std::invalid_argument("Qwen4GraphSession requires a device.");
  }
  if (!device_->ContextIsHealthy()) {
    throw std::runtime_error("Cannot lease a poisoned token-producing execution context.");
  }
  // S=2 target steps consume token pairs: an odd chunk would shift the pairing of everything after it.
  options_.prefill_chunk_tokens = std::max<size_t>(2, options_.prefill_chunk_tokens & ~size_t{1});
  // A device with a fast prefill names its own chunk (any size is valid there); a longer chunk is one step without events,
  // so the preferred size also bounds how long cancellation and Run wait.
  if (const size_t preferred = device_->PrefillChunkTokens(); preferred > 0) {
    options_.prefill_chunk_tokens = preferred;
    similar_chunks_ = MaxBatchSize() == 1;  // several slots run their chunks together, if these are equally long
  }
  slot_states_.resize(MaxBatchSize());
}

Qwen4GraphSession::~Qwen4GraphSession() {
  ReleaseForTeardown();
}

size_t Qwen4GraphSession::MaxRequestLength() const {
  return device_->MaxSequenceLength();
}

size_t Qwen4GraphSession::MaxBatchSize() const {
  return std::max<size_t>(1, device_->MaxBatchSize());
}

void Qwen4GraphSession::Poison() noexcept {
  device_->MarkContextFailed();
}

void Qwen4GraphSession::Acknowledge(const TokenCommitAck& ack) {
  completions_.Acknowledge(ack);
  if (pending_cached_prefix_ != 0) {
    ++prefix_metrics_.hits;
    prefix_metrics_.matched_tokens += std::exchange(pending_cached_prefix_, 0);
  }
  if (MaxBatchSize() > 1) {
    auto& slot = slot_states_.at(ack.key.slot.index);
    slot.awaiting_guided_commit = false;
    if (ack.turn_finished) slot.want_more = false;
  }
  if (ack.disposition != ContinuationDisposition::Continue || ack.turn_finished) {
    // Stop useful work immediately. Already queued lookahead is retained until explicit retirement quiesces it.
    // A later turn replays Request's authoritative history; no physical-device-length equality is assumed here.
    if (MaxBatchSize() > 1) slot_states_.at(ack.key.slot.index).want_more = false;
  }
}

std::vector<BackendPlannedRow> Qwen4GraphSession::Plan(std::span<const Qwen4StepRequest> requests,
                                                       std::span<const size_t> request_rows) {
  if (requests.size() != request_rows.size()) throw std::logic_error("Backend plan row coverage differs from requests.");
  const bool can_resume = CanResumeDecoders(requests);
  if (can_resume && batch_inflight_) {
    bool has_live_cycle = false;
    for (size_t i = 0; i < inflight_slots_.size() && !has_live_cycle; ++i) {
      has_live_cycle = std::any_of(requests.begin(), requests.end(), [&](const auto& request) {
        return MatchesInflightRow(request, i);
      });
    }
    // Retired lookahead has no results to publish. Collect it before planning the surviving decoders.
    if (!has_live_cycle) StepBatch({}, {});
  }
  const bool resumes_paused_decoders = can_resume && !batch_inflight_;
  std::vector<BackendPlannedRow> plan;
  plan.reserve(requests.size());
  for (size_t i = 0; i < requests.size(); ++i) {
    const auto& request = requests[i];
    if (request.tokens.empty() || request.tokens.size() > MaxRequestLength() ||
        std::min(request.token_budget, request.session_budget) == 0) {
      throw std::logic_error("Fixed-slot request is outside the negotiated capacity or token budget.");
    }
    bool needs_prefill;
    size_t prefilled;
    size_t adopted = 0;
    if (MaxBatchSize() == 1) {
      const bool same_turn = request.owner == owner_ && request.turn_id == turn_id_;
      needs_prefill = !same_turn || !decoding_;
      prefilled = same_turn ? prefilled_ : 0;
      if (!same_turn && !request.sampler) {
        if (const auto* prefix = FindPrefix(request.tokens)) {
          adopted = prefilled = prefix->tokens.size();
        }
      }
    } else {
      const auto& state = slot_states_.at(request.slot);
      const bool same_turn = request.owner == state.owner && request.turn_id == state.turn_id;
      needs_prefill = !same_turn || !state.decoding;
      prefilled = same_turn ? state.prefilled : 0;
    }
    bool collected_cycle = MaxBatchSize() == 1 && !needs_prefill;
    for (size_t j = 0; batch_inflight_ && j < inflight_slots_.size(); ++j) {
      if (MatchesInflightRow(request, j)) collected_cycle = true;
    }
    // StepBatch() enqueues and collects a cycle for each paused decoder that wants more tokens.
    if (resumes_paused_decoders) {
      const auto& state = slot_states_.at(request.slot);
      if (state.want_more && !state.awaiting_guided_commit) collected_cycle = true;
    }
    // A resident decoder paused behind prompt ingestion did not submit work in this step.
    if (!needs_prefill && !collected_cycle) continue;
    const size_t remaining = needs_prefill ? request.tokens.size() - prefilled : 0;
    const size_t chunk = NextPromptChunk(remaining);
    plan.push_back(completions_.Plan(request_rows[i], request.slot, request.owner, request.turn_id,
                                     adopted + chunk, needs_prefill && chunk == remaining));
  }
  return plan;
}

bool Qwen4GraphSession::IsStopToken(int32_t token) const {
  return std::find(options_.stop_tokens.begin(), options_.stop_tokens.end(), token) != options_.stop_tokens.end();
}

const Qwen4GraphSession::PrefixEntry* Qwen4GraphSession::FindPrefix(std::span<const int32_t> tokens) const {
  return prefixes_.Find(tokens);
}

size_t Qwen4GraphSession::NextPromptChunk(size_t remaining) const {
  return similar_chunks_ ? NextQwen4PromptRun(remaining, options_.prefill_chunk_tokens)
                         : std::min(remaining, options_.prefill_chunk_tokens);
}

void Qwen4GraphSession::SavePrefix(std::span<const int32_t> tokens) {
  if (!device_->PrefixCachingEnabled()) return;
  prefixes_.TryPublish(prefix_metrics_, [&]() -> std::optional<PrefixEntry> {
    std::vector<int32_t> identity(tokens.begin(), tokens.end());
    auto state = device_->CapturePrefix();
    if (!state) {
      ++prefix_metrics_.publication_refusals;
      return std::nullopt;
    }
    return PrefixEntry{std::move(identity), std::move(state)};
  });
}

void Qwen4GraphSession::StartDecoding(const Qwen4StepRequest& request, bool run_cycle) {
  if (std::exchange(snapshot_pending_, false)) SavePrefix(request.tokens.first(prefilled_));
  device_->BeginDecode(run_cycle);
  if (run_cycle) {
    cycle_in_flight_ = true;
    status_checked_ = false;
  }
}

void Qwen4GraphSession::RethrowDeferredError() {
  if (deferred_error_) {
    std::rethrow_exception(std::exchange(deferred_error_, nullptr));
  }
}

// Only a step consumes the failure (the Engine then turns it into a fatal error). A retried rewind or retirement must keep
// failing: clearing it here would let a later retry succeed on a poisoned device.
void Qwen4GraphSession::ReportDeferredError() const {
  if (deferred_error_) {
    std::rethrow_exception(deferred_error_);
  }
}

// Reports the decode status of cycles that were still unchecked when their owner left; nothing may be in flight.
void Qwen4GraphSession::CheckStatusIfPending() {
  if (!status_checked_) {
    status_checked_ = true;
    try {
      device_->CheckDecodeStatus();
    } catch (...) {
      // The check also runs outside a step (a rewind, the retirement of a Request), where RunStatic's fatal handler does
      // not see the error. The next Reset() erases the error bits, so keep the failure for the next step, as
      // ReleaseForTeardown() does, and mark the context failed: the caller still gets the exception.
      Poison();
      if (!deferred_error_) deferred_error_ = std::current_exception();
      throw;
    }
  }
}

// Reset() and ResetSlot() clear the error bits that cycles left in the device. A cycle nobody consumed (the look-ahead of a
// cancelled or stopped turn) reports them nowhere else, so whatever is about to clear the device first drains it and reads
// the status of every slot: Drain(), then CheckDecodeStatus(), as Begin() and Release() do. A no-op when the status was
// checked already.
void Qwen4GraphSession::DrainAndCheckStatus() {
  if (status_checked_) {
    return;
  }
  device_->Drain();
  CheckStatusIfPending();
}

void Qwen4GraphSession::ClearSlot(SlotState& slot) noexcept {
  ++slot.epoch;
  slot.owner = nullptr;
  slot.turn_id = 0;
  slot.prefilled = 0;
  slot.decoding = false;
  slot.want_more = false;
  slot.dirty = true;
  slot.pending = {};
}

void Qwen4GraphSession::Begin(const Qwen4StepRequest& request) {
  if (request.tokens.empty()) {
    throw std::logic_error("A Request must have at least one token before it can be decoded.");
  }
  if (options_.vocab_size > 0) {
    ValidateQwen4PromptTokens(request.tokens, options_.vocab_size);
  }
  // A cycle may still be in flight from a turn that stopped early (stop string, cancellation); drain and check its
  // decode status before Reset clears the device error bits.
  owner_ = nullptr;
  pending_step_ = {};
  start_pending_ = snapshot_pending_ = false;
  const bool had_cycle_in_flight = std::exchange(cycle_in_flight_, false);
  if (deferred_error_) {
    std::rethrow_exception(std::exchange(deferred_error_, nullptr));
  }
  DrainAndCheckStatus();
  if (had_cycle_in_flight) {
    ++work_metrics_.work_records;
    ++work_metrics_.target_forward_passes;
    ++work_metrics_.discarded_completions;
  }
  if (device_dirty_) {
    device_->Reset();
    device_dirty_ = false;
  }
  owner_ = request.owner;
  turn_id_ = request.turn_id;
  prefilled_ = 0;
  decoding_ = false;
  adopted_prefix_ = 0;
  pending_cached_prefix_ = 0;
  device_->SetTokenSampler(0, request.sampler);
  device_->SetSampledDraftCallbacks(0, request.sampled_draft_callbacks);
  if (!request.sampler && device_->PrefixCachingEnabled()) {
    ++prefix_metrics_.lookups;
    prefix_metrics_.queried_tokens += request.tokens.size();
    if (const auto* prefix = FindPrefix(request.tokens)) {
      device_dirty_ = true;
      device_->RestorePrefix(*prefix->state, prefix->tokens);
      prefilled_ = adopted_prefix_ = prefix->tokens.size();
      ++prefix_metrics_.matches;
    }
  }
  device_->ExpectPrefillTokens(request.tokens.size());
}

void Qwen4GraphSession::BeginSlot(size_t slot, const Qwen4StepRequest& request) {
  if (request.tokens.empty()) {
    throw std::logic_error("A Request must have at least one token before it can be decoded.");
  }
  if (slot >= slot_states_.size()) {
    throw std::out_of_range("Qwen4GraphSession: slot index out of range.");
  }
  SlotState& st = slot_states_[slot];
  if (device_dirty_ || st.dirty) {
    // The turn that held the slot may have left error bits nobody reported yet: the reset below would clear them.
    DrainAndCheckStatus();
  }
  st.owner = nullptr;
  st.pending = {};
  if (device_dirty_) {
    device_->Reset();
    device_dirty_ = false;
    for (auto& s : slot_states_) {
      s.dirty = false;
    }
  } else if (st.dirty) {
    device_->ResetSlot(slot);
    st.dirty = false;
  }
  ++st.epoch;
  st.owner = request.owner;
  st.turn_id = request.turn_id;
  st.prefilled = 0;
  st.decoding = false;
  device_->SetTokenSampler(slot, request.sampler);
  device_->SetSampledDraftCallbacks(slot, request.sampled_draft_callbacks);
  st.want_more = false;
  st.awaiting_guided_commit = false;
}

void Qwen4GraphSession::Release() {
  device_->Drain();
  owner_ = nullptr;
  prefilled_ = 0;
  decoding_ = false;
  pending_step_ = {};
  start_pending_ = snapshot_pending_ = false;
  const bool had_cycle_in_flight = std::exchange(cycle_in_flight_, false) || batch_inflight_;
  size_t target_forwards = batch_inflight_ ? 0 : 1;
  if (batch_inflight_) {
    for (const size_t slot : inflight_slots_) {
      if (slot == 0 || std::find(inflight_slots_.begin(), inflight_slots_.end(), slot - 1) == inflight_slots_.end()) {
        ++target_forwards;
      }
    }
  }
  batch_inflight_ = false;
  inflight_slots_.clear();
  inflight_owners_.clear();
  inflight_turns_.clear();
  inflight_epochs_.clear();
  // The samplers reference the released Requests; a drained in-flight step must not draw from them.
  device_->SetTokenSampler(0, {});
  device_->SetSampledDraftCallbacks(0, {});
  for (size_t s = 0; s < slot_states_.size(); ++s) {
    if (s > 0) {
      device_->SetTokenSampler(s, {});
      device_->SetSampledDraftCallbacks(s, {});
    }
    ClearSlot(slot_states_[s]);
    completions_.Retire(s);
  }
  ReportDeferredError();
  CheckStatusIfPending();
  if (had_cycle_in_flight) {
    ++work_metrics_.work_records;
    work_metrics_.target_forward_passes += target_forwards;
    ++work_metrics_.discarded_completions;
  }
}

void Qwen4GraphSession::ReleaseForTeardown() noexcept {
  try {
    Release();
  } catch (...) {
    Poison();
    if (!deferred_error_) {
      deferred_error_ = std::current_exception();
    }
  }
}

void Qwen4GraphSession::RetireSlot(size_t slot) {
  if (slot >= slot_states_.size()) throw std::out_of_range("Fixed-slot retirement index out of range.");
  device_->SetTokenSampler(slot, {});
  device_->SetSampledDraftCallbacks(slot, {});
  ClearSlot(slot_states_[slot]);
  completions_.Retire(slot);
}

// An explicit retirement (the rewind of a Request) quiesces the device and reads its status before it returns the slot. A
// look-ahead cycle of the retired turn (stop string) may still be running with an error nobody has reported, and the rewind
// must fail before the Request is mutated, not at the next BeginSlot(). Like Release(), the failure is kept for the retries
// and the next step.
void Qwen4GraphSession::ReleaseSlot(size_t slot) {
  if (slot >= slot_states_.size()) throw std::out_of_range("Fixed-slot retirement index out of range.");
  if (MaxBatchSize() == 1) {
    Release();
    return;
  }
  if (!status_checked_) {
    device_->Drain();
  }
  RetireSlot(slot);
  ReportDeferredError();
  CheckStatusIfPending();
}

// The replacement of a slot (a cancellation, a new Request taking over a finished turn's slot) does not wait for the device:
// BeginSlot() drains it and reads the status before it resets the slot.
void Qwen4GraphSession::ReleaseSlotForTeardown(size_t slot) noexcept {
  try {
    if (MaxBatchSize() == 1) {
      Release();
    } else {
      RetireSlot(slot);
    }
  } catch (...) {
    Poison();
    if (!deferred_error_) deferred_error_ = std::current_exception();
  }
}

Qwen4GraphSession::PendingStep Qwen4GraphSession::ProcessCycleRecord(const Qwen4CycleRecord& record, size_t limit,
                                                                     bool guided, Qwen4StepResult& result,
                                                                     bool& ended) {
  const std::array<int32_t, 8> predictions{
      static_cast<int32_t>(record.pred0),
      static_cast<int32_t>(record.pred1),
      static_cast<int32_t>(record.pred2),
      static_cast<int32_t>(record.pred3),
      static_cast<int32_t>(record.pred4),
      static_cast<int32_t>(record.pred5),
      static_cast<int32_t>(record.pred6),
      static_cast<int32_t>(record.pred7),
  };
  const size_t produced = record.TokenCount();
  if (produced == 0 || produced > predictions.size() || record.accepted_count < 0 ||
      record.proposed_count < 0 || record.proposed_count > 7 || record.draft_forward_count < 0 ||
      record.target_forward_group >= MaxBatchSize() ||
      (record.accepted_count > 0 && record.accepted_count > record.proposed_count)) {
    throw std::logic_error("Qwen backend returned a malformed cycle record.");
  }
  if (guided && (produced != 1 || record.proposed_count != 0 || record.draft_forward_count != 0)) {
    throw std::logic_error("Guided Qwen decoding must be target-only.");
  }
  if (guided && record.pred0 == kQwen4GuidanceDeadEnd) {
    result.guidance_dead_end = true;
    ended = true;
    return PendingStep{.active = true, .is_decode_cycle = true};
  }
  const std::array<int64_t, 8> raw{record.pred0, record.pred1, record.pred2, record.pred3,
                                   record.pred4, record.pred5, record.pred6, record.pred7};
  for (size_t i = 0; i < produced; ++i) {
    if (raw[i] < 0 || raw[i] > std::numeric_limits<int32_t>::max()) {
      throw std::logic_error("Qwen backend returned an invalid token representation.");
    }
  }
  size_t count = produced;
  bool stop_in_cycle = false;
  for (size_t i = 0; i < count; ++i) {
    if (IsStopToken(predictions[i])) {
      count = i + 1;
      stop_in_cycle = true;
      break;
    }
  }
  const size_t committed = std::min(count, limit);
  // A stop token beyond the limit is never committed, so it does not end the loop by itself.
  ended = (stop_in_cycle && committed == count) || committed == limit || (record.tree && record.tree->ends_turn);
  // Deliver every target-validated candidate. Request decides the exact consumed/appended prefix;
  // the limit and EOS scan above only decide whether useful device lookahead may continue.
  for (size_t i = 0; i < produced; ++i) result.tokens[i] = predictions[i];
  result.count = produced;
  const size_t n_prop = static_cast<size_t>(record.proposed_count);
  const size_t n_acc =
      record.accepted_count > 0 ? static_cast<size_t>(record.accepted_count) : (record.accepted ? 1 : 0);
  result.speculation = SpeculativeRowMetrics{n_prop, n_acc};
  // A drafter that ran counts even if it proposed nothing. Without one the record holds the default count.
  const size_t draft_forwards = device_->MtpEnabled() ? static_cast<size_t>(record.draft_forward_count) : 0;
  return PendingStep{/*active=*/true, /*is_decode_cycle=*/true, /*mtp=*/record.proposed_count > 0 && device_->MtpEnabled(),
                     /*proposed=*/n_prop, /*draft_forwards=*/draft_forwards, /*accepted=*/n_acc,
                     /*produced=*/produced, /*count_forward_pass=*/true, /*tree=*/record.tree};
}

Qwen4StepResult Qwen4GraphSession::Step(const Qwen4StepRequest& request) {
  if (MaxBatchSize() > 1 || request.slot != 0) {
    Qwen4StepResult result;
    StepBatch(std::span<const Qwen4StepRequest>{&request, 1}, std::span<Qwen4StepResult>{&result, 1});
    return result;
  }
  RethrowDeferredError();
  if (request.owner != owner_ || request.turn_id != turn_id_) {
    Begin(request);
  }
  const size_t limit = std::min(request.token_budget, request.session_budget);
  if (limit == 0) {
    throw std::logic_error("A request with no remaining budget was scheduled for decoding.");
  }

  Qwen4StepResult result;
  pending_step_ = {};
  if (!decoding_) {
    const size_t remaining = request.tokens.size() - prefilled_;
    const size_t chunk = NextPromptChunk(remaining);
    device_dirty_ = true;
    if (chunk != 0) {
      if (prefilled_ + chunk < request.tokens.size() && prefilled_ + chunk >= 2) {
        const size_t next_lo = prefilled_ + chunk;
        const size_t next_chunk = NextPromptChunk(request.tokens.size() - next_lo);
        device_->HintNextPrefillPle(request.tokens.subspan(next_lo, next_chunk),
                                    request.tokens[next_lo - 2], request.tokens[next_lo - 1]);
      }
      device_->PrefillChunk(request.tokens.subspan(prefilled_, chunk));
      prefilled_ += chunk;
      ++work_metrics_.work_records;
      work_metrics_.prefill_tokens += chunk;
      if (!request.sampler && device_->ShouldCapturePrefix(request.tokens.size() - prefilled_)) {
        snapshot_pending_ = prefilled_ == request.tokens.size();
        if (!snapshot_pending_) SavePrefix(request.tokens.first(prefilled_));
      }
    }
    result.cached_prefix_tokens = std::exchange(adopted_prefix_, 0);
    pending_cached_prefix_ = result.cached_prefix_tokens;
    result.prompt_tokens_processed = result.cached_prefix_tokens + chunk;
    result.prompt_complete = prefilled_ == request.tokens.size();
    if (prefilled_ < request.tokens.size()) {
      return result;
    }
    // The first token is the target's prediction after the prompt. If more follow, it is returned at once: the device has
    // no work until the host has captured the snapshot and enqueued the first cycle, and the next step can do that as well.
    const int32_t first = device_->SelectPendingToken(0);
    if (request.guided && first == kQwen4GuidanceDeadEnd) {
      if (std::exchange(snapshot_pending_, false)) SavePrefix(request.tokens);
      result.guidance_dead_end = true;
      return result;
    }
    const auto& ends_turn = request.sampled_draft_callbacks.ends_turn;
    const bool first_ends_turn = ends_turn ? ends_turn(first) : IsStopToken(first);
    start_pending_ = !request.guided && !first_ends_turn && limit > 1;
    if (!start_pending_) StartDecoding(request, false);
    decoding_ = true;
    result.tokens[0] = first;
    result.count = 1;
    pending_step_ = PendingStep{/*active=*/true, /*is_decode_cycle=*/false, /*mtp=*/false,
                                /*proposed=*/0, /*draft_forwards=*/0, /*accepted=*/0, /*produced=*/1};
    return result;
  }

  if (std::exchange(start_pending_, false)) StartDecoding(request, true);
  if (request.guided && !cycle_in_flight_) {
    const size_t slot = 0;
    device_->EnqueueBatchDecode({&slot, 1});
  }
  cycle_in_flight_ = false;
  device_->SetTokenBudget(0, limit);
  const Qwen4CycleRecord record = device_->WaitCycle();
  ++work_metrics_.work_records;
  ++work_metrics_.target_forward_passes;
  bool ended = false;
  const PendingStep pending = ProcessCycleRecord(record, limit, request.guided, result, ended);
  // Enqueue the next cycle before returning: the GPU runs it while the Engine delivers these tokens. Unless the walk of a
  // sampled tree has found it, a stop string is only known after delivery, so one cycle may be wasted; Reset/Release wait
  // for it.
  device_->Advance(record, /*want_more=*/!ended && !request.guided);
  if (ended || request.guided) {
    status_checked_ = true;
    device_->CheckDecodeStatus();  // nothing is in flight now: a device that accumulated an error reports it here
  } else {
    cycle_in_flight_ = true;
    status_checked_ = false;
  }
  pending_step_ = pending;
  return result;
}

void Qwen4GraphSession::OnStepCommitted(size_t slot, const void* owner, const RequestStepResult& result) {
  PendingStep* pending = nullptr;
  if (MaxBatchSize() == 1) {
    if (slot == 0 && owner == owner_) {
      pending = &pending_step_;
    }
  } else if (slot < slot_states_.size() && slot_states_[slot].owner == owner) {
    pending = &slot_states_[slot].pending;
  }
  if (pending == nullptr || !pending->active) {
    return;
  }
  const PendingStep step = std::exchange(*pending, PendingStep{});
  ApplyCommitted(step, result);
  if (result.done) {
    device_->SetTokenSampler(slot, {});
    device_->SetSampledDraftCallbacks(slot, {});
  }
}

void Qwen4GraphSession::ApplyCommitted(const PendingStep& step, const RequestStepResult& result) {
  const size_t emitted = result.visible_token_count;
  stats_.tokens_emitted += emitted;
  if (!step.is_decode_cycle) {
    return;
  }

  ++stats_.rounds;
  ++stats_.completed_rounds;
  if (step.count_forward_pass) {
    ++stats_.target_forward_passes;
  }
  stats_.draft_forward_passes += step.draft_forwards;
  if (step.mtp) {
    const size_t n_prop = step.proposed > 0 ? step.proposed : 1;
    // Every produced token but the correction or bonus is a confirmed draft. A tree walk can also end on one.
    const size_t confirmed = step.accepted + (step.tree && step.tree->ends_on_draft ? 1 : 0);
    const size_t effective_accepted = std::min(confirmed, emitted);
    // Count examined draft positions, including a terminal EOS which Request consumes without appending. A chain examines
    // one draft per position; a tree walk may compare several siblings.
    const size_t consumed = result.candidates_consumed;
    size_t n_eval =
        std::min(consumed, step.accepted) + ((consumed > step.accepted && step.accepted < n_prop) ? 1 : 0);
    if (step.tree) {
      n_eval = consumed == 0 ? 0 : static_cast<size_t>(step.tree->examined.at(std::min(consumed, step.produced) - 1));
    }
    if (step.count_forward_pass) {
      ++stats_.target_verify_forward_passes;
    }
    stats_.draft_tokens_proposed += n_prop;
    stats_.draft_tokens_evaluated += n_eval;
    if (effective_accepted < stats_.acceptance_length_histogram.size()) {
      ++stats_.acceptance_length_histogram[effective_accepted];
    }
    stats_.draft_tokens_accepted += effective_accepted;
    // The same classification as Engine::RecordSpeculativeCommit, by the drafts that were delivered; whether a correction
    // or bonus token followed is counted on its own.
    if (effective_accepted == 0) {
      ++stats_.zero_accept_rounds;
    } else if (effective_accepted == n_prop) {
      ++stats_.full_accept_rounds;
    } else {
      ++stats_.partial_accept_rounds;
    }
    // The token after the last confirmed draft is a bonus when nothing was proposed for its position.
    const bool past_last_draft = step.tree ? step.tree->ends_past_leaf : effective_accepted == n_prop;
    if (emitted > effective_accepted) {
      ++(past_last_draft ? stats_.bonus_tokens : stats_.correction_tokens);
    }
  }
  if (step.produced >= emitted) {
    stats_.tokens_discarded += step.produced - emitted;
  }
}

bool Qwen4GraphSession::MatchesInflightRow(const Qwen4StepRequest& request, size_t index) const {
  return request.slot == inflight_slots_[index] && request.owner == inflight_owners_[index] &&
         request.turn_id == inflight_turns_[index] && slot_states_.at(request.slot).epoch == inflight_epochs_[index];
}

bool Qwen4GraphSession::CanResumeDecoders(std::span<const Qwen4StepRequest> requests) const {
  if (MaxBatchSize() == 1) return false;
  bool wants_more = false;
  for (const auto& request : requests) {
    const SlotState& state = slot_states_.at(request.slot);
    if (request.owner != state.owner || request.turn_id != state.turn_id || !state.decoding) return false;
    wants_more = wants_more || (state.want_more && !state.awaiting_guided_commit);
  }
  return wants_more;
}

void Qwen4GraphSession::EnqueueDecodeCycle(std::span<const Qwen4StepRequest> requests) {
  std::vector<size_t> active_slots;
  std::vector<const void*> active_owners;
  std::vector<uint64_t> active_turns;
  std::vector<uint64_t> active_epochs;
  for (const auto& req : requests) {
    const SlotState& st = slot_states_.at(req.slot);
    if (st.decoding && st.want_more && !st.awaiting_guided_commit) {
      active_slots.push_back(req.slot);
      active_owners.push_back(st.owner);
      active_turns.push_back(st.turn_id);
      active_epochs.push_back(st.epoch);
    }
  }
  if (active_slots.empty()) return;
  device_->EnqueueBatchDecode(active_slots);
  status_checked_ = false;
  batch_inflight_ = true;
  inflight_slots_ = std::move(active_slots);
  inflight_owners_ = std::move(active_owners);
  inflight_turns_ = std::move(active_turns);
  inflight_epochs_ = std::move(active_epochs);
}

void Qwen4GraphSession::StepBatch(std::span<const Qwen4StepRequest> requests, std::span<Qwen4StepResult> results) {
  if (results.size() < requests.size()) {
    throw std::invalid_argument("Qwen4GraphSession::StepBatch requires a result slot per request.");
  }
  for (size_t i = 0; i < requests.size(); ++i) {
    results[i] = Qwen4StepResult{};
  }
  if (requests.empty() && !batch_inflight_) {
    return;
  }
  if (MaxBatchSize() == 1 && requests.size() == 1 && requests[0].slot == 0) {
    results[0] = Step(requests[0]);
    return;
  }
  RethrowDeferredError();

  for (const auto& req : requests) {
    const size_t limit = std::min(req.token_budget, req.session_budget);
    if (limit == 0) {
      throw std::logic_error("A request with no remaining budget was scheduled for decoding.");
    }
    slot_states_.at(req.slot).pending = {};
  }

  // If ready decoders have no lookahead, enqueue the cycle Plan() announced and collect it in phase 1 below.
  if (!batch_inflight_ && CanResumeDecoders(requests)) {
    EnqueueDecodeCycle(requests);
  }

  // Phase 1: if a batched decode cycle is in flight on the GPU, wait for it and commit its tokens.
  if (batch_inflight_) {
    for (size_t i = 0; i < inflight_slots_.size(); ++i) {
      const size_t slot = inflight_slots_[i];
      const bool live = std::any_of(requests.begin(), requests.end(), [&](const Qwen4StepRequest& request) {
        return MatchesInflightRow(request, i);
      });
      if (!live) device_->SetTokenSampler(slot, {});
    }
    std::vector<Qwen4CycleRecord> records(inflight_slots_.size());
    device_->WaitBatchDecode(inflight_slots_, records);
    ++work_metrics_.work_records;
    std::vector<bool> work_groups(MaxBatchSize(), false);
    for (const auto& record : records) {
      if (record.target_forward_group >= work_groups.size()) {
        throw std::logic_error("Qwen backend returned an invalid target forward group.");
      }
      if (!work_groups[record.target_forward_group]) {
        ++work_metrics_.target_forward_passes;
        work_groups[record.target_forward_group] = true;
      }
    }
    batch_inflight_ = false;

    using Continuation = Qwen4DecodeContinuation;
    std::vector<Continuation> continuation(inflight_slots_.size(), Continuation::Stop);
    std::vector<bool> counted_pass(MaxBatchSize(), false);
    bool counted_shared_draft = false;
    for (size_t i = 0; i < inflight_slots_.size(); ++i) {
      const size_t s = inflight_slots_[i];
      size_t match_idx = requests.size();
      for (size_t r = 0; r < requests.size(); ++r) {
        if (MatchesInflightRow(requests[r], i)) {
          match_idx = r;
          break;
        }
      }
      if (match_idx < requests.size()) {
        const auto& req = requests[match_idx];
        const size_t limit = std::min(req.token_budget, req.session_budget);
        bool ended = false;
        PendingStep pending = ProcessCycleRecord(records[i], limit, req.guided, results[match_idx], ended);
        pending.count_forward_pass = !counted_pass[records[i].target_forward_group];
        counted_pass[records[i].target_forward_group] = true;
        if (records[i].draft_forward_shared) {
          if (counted_shared_draft) pending.draft_forwards = 0;
          counted_shared_draft = true;
        }
        slot_states_[s].pending = pending;
        slot_states_[s].want_more = !ended;
        slot_states_[s].awaiting_guided_commit = req.guided && !ended;
        continuation[i] = ended        ? Continuation::Stop
                          : req.guided ? Continuation::AwaitCommit
                                       : Continuation::LookAhead;
      } else if (s < slot_states_.size()) {
        ++work_metrics_.discarded_completions;
        slot_states_[s].want_more = false;
      }
    }

    bool any_needs_prefill = false;
    for (const auto& req : requests) {
      const SlotState& st = slot_states_.at(req.slot);
      if (req.owner != st.owner || req.turn_id != st.turn_id || !st.decoding) {
        any_needs_prefill = true;
        break;
      }
    }

    const bool join_ready_guided = std::any_of(requests.begin(), requests.end(), [&](const auto& req) {
      const auto& st = slot_states_.at(req.slot);
      return req.guided && st.decoding && st.want_more && !st.awaiting_guided_commit &&
             st.owner == req.owner && st.turn_id == req.turn_id;
    });
    const bool defer_next_cycle = any_needs_prefill || join_ready_guided;
    device_->AdvanceBatchDecode(inflight_slots_, records, continuation, defer_next_cycle);

    if (!defer_next_cycle) {
      std::vector<size_t> next_slots;
      std::vector<const void*> next_owners;
      std::vector<uint64_t> next_turns;
      std::vector<uint64_t> next_epochs;
      for (size_t i = 0; i < inflight_slots_.size(); ++i) {
        if (continuation[i] == Continuation::LookAhead) {
          next_slots.push_back(inflight_slots_[i]);
          next_owners.push_back(inflight_owners_[i]);
          next_turns.push_back(inflight_turns_[i]);
          next_epochs.push_back(inflight_epochs_[i]);
        }
      }
      inflight_slots_ = std::move(next_slots);
      inflight_owners_ = std::move(next_owners);
      inflight_turns_ = std::move(next_turns);
      inflight_epochs_ = std::move(next_epochs);
      if (!inflight_slots_.empty()) {
        batch_inflight_ = true;
        status_checked_ = false;
      } else {
        status_checked_ = true;
        device_->CheckDecodeStatus();  // nothing is in flight now: a device that accumulated an error reports it here
      }
      return;
    }

    inflight_slots_.clear();
    inflight_owners_.clear();
    inflight_turns_.clear();
    inflight_epochs_.clear();
  }

  // Phase 2: prefill any slot that has not entered decoding yet.
  const size_t num_slots = MaxBatchSize();
  std::vector<std::span<const int32_t>> slot_chunks(num_slots);
  std::vector<uint8_t> slot_has_prefill(num_slots, 0);
  for (size_t r = 0; r < requests.size(); ++r) {
    const auto& req = requests[r];
    const size_t s = req.slot;
    SlotState& st = slot_states_.at(s);
    if (req.owner != st.owner || req.turn_id != st.turn_id) {
      BeginSlot(s, req);
    }
    if (!st.decoding) {
      const size_t remaining = req.tokens.size() - st.prefilled;
      const size_t chunk = NextPromptChunk(remaining);
      if (st.prefilled == 0) {
        // The length is the slot's own state in the device: slots that start their prompts one after the other never
        // overwrite what the others were told, and the executor never touches the process environment.
        device_->ExpectPrefillTokensSlot(s, req.tokens.size());
      }
      st.dirty = true;
      if (requests.size() == 1 && st.prefilled + chunk < req.tokens.size() && st.prefilled + chunk >= 2) {
        const size_t next_lo = st.prefilled + chunk;
        const size_t next_chunk = NextPromptChunk(req.tokens.size() - next_lo);
        device_->HintNextPrefillPle(req.tokens.subspan(next_lo, next_chunk),
                                    req.tokens[next_lo - 2], req.tokens[next_lo - 1]);
      }
      slot_chunks[s] = req.tokens.subspan(st.prefilled, chunk);
      slot_has_prefill[s] = 1;
    }
  }
  for (size_t first = 0; first < num_slots;) {
    if (!slot_has_prefill[first]) {
      ++first;
      continue;
    }
    size_t end = first + 1;
    while (end < num_slots && slot_has_prefill[end] &&
           slot_chunks[end].size() == slot_chunks[first].size()) {
      ++end;
    }
    if (end - first == 1) {
      device_->PrefillChunkSlot(first, slot_chunks[first]);
    } else {
      device_->PrefillChunksContiguous(
          first, std::span<const std::span<const int32_t>>{slot_chunks.data() + first, end - first});
    }
    first = end;
  }
  for (size_t r = 0; r < requests.size(); ++r) {
    const auto& req = requests[r];
    const size_t s = req.slot;
    if (!slot_has_prefill[s]) continue;
    SlotState& st = slot_states_.at(s);
    const size_t chunk = slot_chunks[s].size();
    st.prefilled += chunk;
    ++work_metrics_.work_records;
    work_metrics_.prefill_tokens += chunk;
    results[r].prompt_tokens_processed = chunk;
    results[r].prompt_complete = st.prefilled == req.tokens.size();
    if (st.prefilled < req.tokens.size()) {
      continue;
    }
    const size_t limit = std::min(req.token_budget, req.session_budget);
    const int32_t first = device_->SelectPendingToken(s);
    if (req.guided && first == kQwen4GuidanceDeadEnd) {
      results[r].guidance_dead_end = true;
      continue;
    }
    const bool want_more = !IsStopToken(first) && limit > 1;
    device_->BeginDecodeSlot(s, want_more);
    if (want_more) {
      status_checked_ = false;
    }
    st.decoding = true;
    st.want_more = want_more;
    st.awaiting_guided_commit = req.guided && want_more;
    results[r].tokens[0] = first;
    results[r].count = 1;
    st.pending = PendingStep{/*active=*/true, /*is_decode_cycle=*/false, /*mtp=*/false,
                             /*proposed=*/0, /*draft_forwards=*/0, /*accepted=*/0, /*produced=*/1,
                             /*count_forward_pass=*/false};
  }

  EnqueueDecodeCycle(requests);
}

void Qwen4GraphSession::AddStats(SpeculativeStats& stats) const {
  const auto add = [](size_t& total, size_t value) { total += value; };
  add(stats.rounds, stats_.rounds);
  add(stats.completed_rounds, stats_.completed_rounds);
  add(stats.draft_tokens_proposed, stats_.draft_tokens_proposed);
  add(stats.draft_tokens_evaluated, stats_.draft_tokens_evaluated);
  add(stats.draft_tokens_accepted, stats_.draft_tokens_accepted);
  add(stats.correction_tokens, stats_.correction_tokens);
  add(stats.bonus_tokens, stats_.bonus_tokens);
  add(stats.tokens_emitted, stats_.tokens_emitted);
  add(stats.tokens_discarded, stats_.tokens_discarded);
  add(stats.draft_forward_passes, stats_.draft_forward_passes);
  add(stats.target_forward_passes, stats_.target_forward_passes);
  add(stats.target_verify_forward_passes, stats_.target_verify_forward_passes);
  add(stats.full_accept_rounds, stats_.full_accept_rounds);
  add(stats.partial_accept_rounds, stats_.partial_accept_rounds);
  add(stats.zero_accept_rounds, stats_.zero_accept_rounds);
  for (size_t i = 0; i < stats.acceptance_length_histogram.size(); ++i) {
    add(stats.acceptance_length_histogram[i], stats_.acceptance_length_histogram[i]);
  }
}

// ------------------------------------------------------------------------------------------------
// Executor
// ------------------------------------------------------------------------------------------------
void Qwen4GraphExecutor::ValidateTurn(const EffectiveTurnPolicy& policy, const TurnOptions& options) const {
  constexpr const char* prefix = "The qwen4_graph backend ";
  // Sampled turns (temperature / top-k / top-p with the Request's random streams) are admitted whenever the device can
  // sample; the per-turn options below stay unsupported for greedy and sampled turns alike.
  if (!policy.IsGreedy() && !session_->SupportsSampling()) {
    throw std::runtime_error(std::string{prefix} +
                             "cannot sample on this device (it verifies drafts by argmax only); set do_sample to false for the turn.");
  }
  if (policy.repetition_penalty != 1.0f) {
    throw std::runtime_error(std::string{prefix} + "does not support repetition_penalty.");
  }
  if (policy.no_repeat_ngram_size != 0) {
    throw std::runtime_error(std::string{prefix} + "does not support no_repeat_ngram_size.");
  }
  if (policy.min_generated_tokens != 0) {
    throw std::runtime_error(std::string{prefix} +
                             "does not support min_generated_tokens (the device loop cannot mask the end-of-sequence token).");
  }
  if (options.seed) {
    throw std::runtime_error(std::string{prefix} + "does not support a per-turn seed (sampled turns use search.random_seed).");
  }
  if ((!options.guidance_type.empty() || !options.guidance_data.empty() ||
       options.delimited_guidance || options.guidance_fast_forward) &&
      (!SupportsGreedyWholeTurnGuidance() || !policy.IsGreedy() || options.delimited_guidance ||
       options.guidance_fast_forward || !options.stop_strings.empty())) {
    throw std::runtime_error(std::string{prefix} + "only supports greedy whole-turn guidance without stop strings.");
  }
}

void Qwen4GraphExecutor::Decode(ScheduledRequests& scheduled_requests, ExecutionContext&) {
  std::vector<Qwen4StepRequest> steps;
  std::vector<size_t> active_rows;
  steps.reserve(scheduled_requests.size());
  active_rows.reserve(scheduled_requests.size());
  for (size_t row = 0; row < scheduled_requests.size(); ++row) {
    const auto& request = scheduled_requests[row];
    if (!IsExecuting(request->status_)) continue;
    const auto used = static_cast<size_t>(request->CurrentSequenceLength());
    const size_t session_limit = request->MaxSessionTokens();
    Qwen4StepRequest step;
    step.slot = SlotOf(request, row);
    step.owner = request.get();
    step.turn_id = request->CurrentTurnId();
    step.tokens = request->TokensCpu();
    step.token_budget = request->RemainingTurnTokenBudget();
    step.session_budget = used < session_limit ? session_limit - used : 0;
    if (request->HasGuidance()) {
      step.guided = true;
      step.sampler = [owner = request.get()](std::span<const float> logits) {
        return owner->SelectGuidedExternalToken(logits);
      };
    } else if (!request->TurnPolicy().IsGreedy()) {
      Request* owner = request.get();
      step.sampler = [owner](std::span<const float> logits) {
        return owner->SampleExternalLogits(logits);
      };
      step.sampled_draft_callbacks.sample_lattice =
          [owner](size_t top_k, std::span<const int32_t> candidate_ids, std::span<const float> scores,
                  size_t steps_count, std::vector<int32_t>& out_tokens,
                  std::vector<std::vector<int32_t>>& out_dist_indices,
                  std::vector<std::vector<float>>& out_dist_probs) {
            RecoverableDraftProposal([&] {
              owner->SampleExternalDraftLattice(top_k, candidate_ids, scores, steps_count,
                                                out_tokens, out_dist_indices, out_dist_probs);
            });
          };
      step.sampled_draft_callbacks.sample_distribution =
          [owner](std::span<const int32_t> indices, std::span<const float> probs) {
            return RecoverableDraftProposal([&] { return owner->SampleExternalDraftDistribution(indices, probs); });
          };
      step.sampled_draft_callbacks.verify_draft =
          [owner](std::span<const float> logits, int32_t draft_token,
                  std::span<const int32_t> draft_indices, std::span<const float> draft_probs) {
            const auto v = owner->VerifyExternalSampledDraftRow(logits, draft_token, draft_indices, draft_probs);
            return Qwen4DecodeDevice::SampledDraftVerification{v.token, v.accepted, v.is_stop};
          };
      step.sampled_draft_callbacks.target_distribution =
          [owner](std::span<const float> logits, std::vector<int32_t>& indices, std::vector<float>& probs) {
            owner->ExternalTargetDistribution(logits, indices, probs);
          };
      step.sampled_draft_callbacks.uniform = [owner]() { return owner->SampleExternalUniform(); };
      step.sampled_draft_callbacks.draft_rng = [owner]() -> std::mt19937& { return owner->ExternalDraftRng(); };
      step.sampled_draft_callbacks.ends_turn = [owner](int32_t token) { return owner->ExternalTokenEndsTurn(token); };
      const auto& policy = request->TurnPolicy();
      step.sampled_draft_callbacks.temperature = policy.temperature;
      step.sampled_draft_callbacks.top_k = policy.top_k;
      step.sampled_draft_callbacks.top_p = policy.top_p;
    }
    steps.push_back(step);
    active_rows.push_back(row);
  }

  auto plan = session_->Plan(steps, active_rows);
  scheduled_requests.BeginBackendStep(plan);
  if (steps.empty()) return;
  std::vector<Qwen4StepResult> results(steps.size());
  session_->StepBatch(steps, results);
  for (const auto& operation : plan) {
    const auto it = std::find(active_rows.begin(), active_rows.end(), operation.request_row);
    const auto& result = results.at(static_cast<size_t>(it - active_rows.begin()));
    BackendRowResult row;
    row.key = operation.key;
    row.guidance_dead_end = result.guidance_dead_end;
    if (result.prompt_tokens_processed > 0 || result.prompt_complete) {
      row.prefill = PrefillProgress{result.prompt_tokens_processed, result.prompt_complete, result.cached_prefix_tokens};
    }
    if (result.count > 0) {
      SelectedTokenBlock tokens;
      if (result.count > tokens.candidates.size()) throw std::logic_error("Backend candidate block exceeds its negotiated width.");
      tokens.candidate_count = result.count;
      tokens.speculation = result.speculation;
      std::copy_n(result.tokens.begin(), result.count, tokens.candidates.begin());
      row.selected_tokens = std::move(tokens);
    }
    session_->Collected(row);
    scheduled_requests.StageBackendRow(operation.request_row, std::move(row));
  }
}

void Qwen4GraphExecutor::OnStepCommitted(const ScheduledRequests& scheduled_requests,
                                         std::span<const RequestStepResult> results) {
  // A progress-only completion is settled just like token work; public token policy remains Request's.
  for (const auto& ack : scheduled_requests.CommitAcks()) session_->Acknowledge(ack);
  for (size_t row = 0; row < scheduled_requests.size() && row < results.size(); ++row) {
    const auto& request = scheduled_requests[row];
    session_->OnStepCommitted(SlotOf(request, row), request.get(), results[row]);
  }
}

size_t Qwen4GraphExecutor::SlotOf(const std::shared_ptr<Request>& request, size_t row) const {
  return cache_manager_ ? cache_manager_->SlotOf(request) : row;
}

// ------------------------------------------------------------------------------------------------
// Assembly
// ------------------------------------------------------------------------------------------------
EngineDependencies CreateQwen4GraphDependencies(std::shared_ptr<Model> model,
                                                std::shared_ptr<Qwen4DecodeDevice> device) {
  const auto& config = *model->config_;
  const bool multi_slot = device && device->MaxBatchSize() > 1;
  if (config.engine.dynamic_batching && !multi_slot) {
    throw std::runtime_error(
        "The qwen4_graph model type runs on the Engine's static single-slot path; engine.dynamic_batching is not supported.");
  }
  const auto& qwen4 = config.model.qwen4_graph;
  // Not ValidateQwen4PrefillChunk: the model has checked the chunk against the configured kv_capacity, and kv_capacity is now
  // that of the loaded graph, which a context tier can leave below the chunk. The device clamps the chunk to it.
  ValidateQwen4PrefillChunkShape(qwen4);
  Qwen4GraphSession::Options options;
  options.prefill_chunk_tokens = EffectiveQwen4PrefillChunkTokens(qwen4);
  options.stop_tokens.assign(config.model.eos_token_id.begin(), config.model.eos_token_id.end());
  options.vocab_size = config.model.vocab_size;
  auto session = std::make_shared<Qwen4GraphSession>(std::move(device), std::move(options));
  auto cache_manager = std::make_shared<Qwen4GraphCacheManager>(model, session);
  auto scheduler = std::make_unique<FixedSlotScheduler>(model, cache_manager);
  auto executor = std::make_unique<Qwen4GraphExecutor>(std::move(session), cache_manager);
  return EngineDependencies{std::move(cache_manager), std::move(scheduler), std::move(executor)};
}

EngineDependencies CreateQwen4GraphDependencies(std::shared_ptr<Qwen4GraphModel> model) {
  auto device = model->AcquireDevice();
  return CreateQwen4GraphDependencies(std::shared_ptr<Model>{std::move(model)}, std::move(device));
}

}  // namespace Generators
