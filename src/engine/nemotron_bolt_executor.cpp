// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#include "nemotron_bolt_executor.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

#include "../models/nemotron_bolt.h"
#include "fixed_slot_scheduler.h"
#include "token_producing_session.h"

namespace Generators {
namespace {

void AddStats(SpeculativeStats& total, const SpeculativeStats& value) {
  constexpr size_t SpeculativeStats::* fields[]{
      &SpeculativeStats::rounds, &SpeculativeStats::completed_rounds,
      &SpeculativeStats::draft_tokens_proposed, &SpeculativeStats::draft_tokens_evaluated,
      &SpeculativeStats::draft_tokens_accepted, &SpeculativeStats::correction_tokens,
      &SpeculativeStats::bonus_tokens, &SpeculativeStats::tokens_queued,
      &SpeculativeStats::tokens_discarded,
      &SpeculativeStats::tokens_buffered, &SpeculativeStats::draft_forward_passes,
      &SpeculativeStats::target_forward_passes, &SpeculativeStats::target_verify_forward_passes,
      &SpeculativeStats::full_accept_rounds, &SpeculativeStats::partial_accept_rounds,
      &SpeculativeStats::zero_accept_rounds};
  for (auto field : fields) total.*field += value.*field;
  for (size_t i = 0; i < total.acceptance_length_histogram.size(); ++i)
    total.acceptance_length_histogram[i] += value.acceptance_length_histogram[i];
}

struct NativeBoltExecutionState final : NemotronBoltExecutionState {
  explicit NativeBoltExecutionState(std::shared_ptr<NemotronBoltModel> model)
      : model{std::move(model)}, params{std::make_shared<GeneratorParams>(*this->model)} {
    params->search.max_length = this->model->config_->model.context_length;
    params->search.do_sample = false;
    params->search.min_length = 0;
    params->search.repetition_penalty = 1.0f;
    params->search.no_repeat_ngram_size = 0;
    ValidateNemotronBoltSearch(*params);
  }
  bool PrefixCachingEnabled() const override { return model->prefix_cache_ != nullptr; }
  size_t Prefill(std::span<const int32_t> tokens, int max_length, PrefixCacheMetrics& events) override {
    params->search.max_length = max_length;
    if (!state)
      state = model->CreateNativeState(*params);
    else
      state->RewindTo(0);
    state->Prefill(tokens, &events);
    return state->CachedPromptTokens();
  }
  int32_t NextToken(size_t public_length) override { return state->NextToken(public_length); }
  void Reset() override {
    if (state) state->RewindTo(0);
  }
  SpeculativeStats Stats() const override { return state ? state->Stats() : SpeculativeStats{}; }
  std::shared_ptr<NemotronBoltModel> model;
  std::shared_ptr<GeneratorParams> params;
  std::unique_ptr<NemotronBoltState> state;
};

struct BoltSession final : FixedSlotSession {
  BoltSession(std::shared_ptr<Model> model, std::unique_ptr<NemotronBoltExecutionState> state)
      : model{std::move(model)}, state{std::move(state)} {}
  size_t MaxRequestLength() const override { return model->config_->model.context_length; }
  size_t MaxBatchSize() const override { return 1; }
  const PrefixCacheMetrics* PrefixMetrics() const override {
    return state->PrefixCachingEnabled() ? &prefix_metrics : nullptr;
  }
  void ReleaseSlot(size_t) override {
    if (cleanup_error) std::rethrow_exception(cleanup_error);
    const bool had_owner = owner != nullptr;
    if (had_owner && state && !failed) {
      auto stats = state->Stats();
      stats.tokens_discarded += stats.tokens_buffered;
      stats.tokens_buffered = 0;
      try {
        state->Reset();
      } catch (...) {
        cleanup_error = std::current_exception();
        failed = true;
        throw;
      }
      AddStats(completed, stats);
    }
    completions.Retire(0);
    pending_cached_prefix = 0;
    owner = nullptr;
  }
  void ReleaseSlotForTeardown(size_t slot) noexcept override {
    try {
      ReleaseSlot(slot);
    } catch (...) {
      failed = true;
    }
  }
  std::shared_ptr<Model> model;
  std::unique_ptr<NemotronBoltExecutionState> state;
  const void* owner{};
  uint64_t turn{};
  bool failed{};
  std::exception_ptr cleanup_error;
  size_t pending_cached_prefix{};
  TokenProducingSession completions{1};
  SpeculativeStats completed;
  PrefixCacheMetrics prefix_metrics;
  size_t delivered{};
  size_t discarded{};
};

struct BoltExecutor final : ModelExecutor {
  explicit BoltExecutor(std::shared_ptr<BoltSession> session) : session{std::move(session)} {}
  bool SelectsOwnTokens() const override { return true; }
  void OnExecutionFailure() noexcept override {
    session->pending_cached_prefix = 0;
    session->failed = true;
  }
  void ValidateTurn(const EffectiveTurnPolicy& policy, const TurnOptions& options) const override {
    if (!policy.IsGreedy() || policy.repetition_penalty != 1.0f || policy.no_repeat_ngram_size != 0 ||
        policy.min_generated_tokens != 0 || options.seed || !options.guidance_type.empty() ||
        !options.guidance_data.empty() || options.delimited_guidance)
      throw std::runtime_error(
          "The nemotron_bolt backend requires greedy decoding without penalties, min_generated_tokens, seed, or guidance.");
  }
  void Decode(ScheduledRequests& requests, ExecutionContext&) override {
    if (session->failed) throw std::runtime_error("The nemotron_bolt execution context has failed.");
    std::vector<BackendPlannedRow> plan;
    for (size_t row = 0; row < requests.size(); ++row) {
      const auto& request = requests[row];
      if (!IsExecuting(request->status_)) continue;
      const bool begin = session->owner != request.get() || session->turn != request->CurrentTurnId();
      plan.push_back(session->completions.Plan(row, 0, request.get(), request->CurrentTurnId(),
                                               begin ? request->TokensCpu().size() : 0, begin));
    }
    requests.BeginBackendStep(plan);
    for (const auto& operation : plan) {
      const auto& request = requests[operation.request_row];
      BackendRowResult result;
      result.key = operation.key;
      if (session->owner != request.get() || session->turn != request->CurrentTurnId()) {
        if (session->owner) {
          auto stats = session->state->Stats();
          stats.tokens_discarded += stats.tokens_buffered;
          stats.tokens_buffered = 0;
          AddStats(session->completed, stats);
        }
        const auto max_length = static_cast<int>(
            request->TokensCpu().size() + std::min(request->RemainingTurnTokenBudget(),
                                                   request->MaxSessionTokens() - request->TokensCpu().size()));
        const size_t cached = session->state->Prefill(request->TokensCpu(), max_length, session->prefix_metrics);
        session->pending_cached_prefix = cached;
        session->owner = request.get();
        session->turn = request->CurrentTurnId();
        result.prefill = PrefillProgress{request->TokensCpu().size(), true, cached};
      }
      SelectedTokenBlock block;
      block.candidate_count = 1;
      block.candidates[0] = session->state->NextToken(request->CurrentSequenceLength());
      result.selected_tokens = block;
      session->completions.Collected(result);
      requests.StageBackendRow(operation.request_row, std::move(result));
    }
  }
  void OnStepCommitted(const ScheduledRequests& requests, std::span<const RequestStepResult>) override {
    for (const auto& ack : requests.CommitAcks()) {
      session->completions.Acknowledge(ack);
      if (session->pending_cached_prefix != 0) {
        ++session->prefix_metrics.hits;
        session->prefix_metrics.matched_tokens += std::exchange(session->pending_cached_prefix, 0);
      }
      session->delivered += ack.tokens_appended;
      session->discarded += ack.candidates_consumed - ack.tokens_appended;
    }
  }
  void AddSpeculativeStats(SpeculativeStats& stats) const override {
    AddStats(stats, session->completed);
    stats.effective_k = 0;
    if (session->owner && session->state) {
      const auto live = session->state->Stats();
      AddStats(stats, live);
      stats.effective_k = live.effective_k;
    }
    stats.tokens_emitted += session->delivered;
    stats.tokens_discarded += session->discarded;
    if (stats.rounds != 0)
      stats.mean_emitted_tokens_per_round = static_cast<float>(stats.tokens_emitted) / stats.rounds;
  }
  std::shared_ptr<BoltSession> session;
};

// Multi-slot continuous batching over a PagedAttention target with banked recurrent state.
struct BoltBatchSession final : FixedSlotSession {
  explicit BoltBatchSession(std::shared_ptr<NemotronBoltModel> model_in)
      : model{std::move(model_in)},
        params{std::make_shared<GeneratorParams>(*model)},
        max_slots{std::max<size_t>(1, model->engine_max_batch_size_)},
        slots(max_slots),
        completions{max_slots} {
    if (!model->paged_attention_ || !model->batched_recurrent_ || !model->dynamic_prefill_ ||
        !model->has_logit_rows_ || !model->has_aux_rows_) {
      throw std::runtime_error(
          "nemotron_bolt Engine requires a PagedAttention dynamic-prefill target with banked recurrent state; "
          "use Generator for dense or single-bank packages.");
    }
    params->search.max_length = model->config_->model.context_length;
    if (!params->search.chunk_size && model->engine_max_scheduled_tokens_) {
      params->search.chunk_size = model->engine_max_scheduled_tokens_;
    }
    // Model sampling/penalty defaults stay on the model config; ValidateTurn checks each turn's policy.
    params->search.do_sample = false;
    params->search.min_length = 0;
    params->search.repetition_penalty = 1.0f;
    params->search.no_repeat_ngram_size = 0;
    if (params->speculative.max_draft_tokens != 0 && model->config_->model.dflash2.sliding_window <= 0) {
      // Per-slot auxiliary prefill buffers only hold the drafter window.
      throw std::runtime_error(
          "nemotron_bolt multi-slot Engine speculative decoding requires a windowed DFlash2 drafter "
          "(model.dflash2.sliding_window > 0).");
    }
    ValidateNemotronBoltSearch(*params);
  }

  size_t MaxRequestLength() const override {
    return static_cast<size_t>(model->config_->model.context_length);
  }

  size_t MaxBatchSize() const override { return max_slots; }

  bool SupportsChunkedPrefill() const override { return true; }

  size_t ChunkSize() const {
    return NemotronBoltPrefillChunkRows(params->search.chunk_size, model->capacity_);
  }

  size_t StepTokenBudget() const {
    return model->engine_max_scheduled_tokens_.value_or(std::numeric_limits<size_t>::max());
  }

  void ReleaseSlot(size_t slot) override {
    auto& st = slots.at(slot);
    st = SlotRuntime{};
    completions.Retire(slot);
    if (batch_state && !failed) {
      batch_state->ResetSlot(slot);
    }
  }

  void ReleaseSlotForTeardown(size_t slot) noexcept override {
    try {
      ReleaseSlot(slot);
    } catch (...) {
      failed = true;
    }
  }

  struct PendingStep {
    bool active{};
    bool is_decode_step{};
    NemotronBoltEngineStep step{};
  };

  struct SlotRuntime {
    const void* owner{};
    uint64_t turn{};
    size_t prefilled{};
    size_t reserved_blocks{};
    uint64_t arrival{};
    bool decoding{};
    PendingStep pending_step{};
  };

  std::shared_ptr<NemotronBoltModel> model;
  std::shared_ptr<GeneratorParams> params;
  size_t max_slots{1};
  std::unique_ptr<NemotronBoltBatchState> batch_state;
  std::vector<SlotRuntime> slots;
  bool failed{};
  TokenProducingSession completions;
  SpeculativeStats committed_rounds{};
  size_t prefill_delivered{};
  size_t decode_delivered{};
  size_t discarded{};
  uint64_t next_arrival{};
};

struct BoltBatchExecutor final : ModelExecutor {
  BoltBatchExecutor(std::shared_ptr<BoltBatchSession> session_in,
                    std::shared_ptr<FixedSlotCacheManager> cache_in)
      : session{std::move(session_in)}, cache{std::move(cache_in)} {}

  bool SelectsOwnTokens() const override { return true; }

  void OnExecutionFailure() noexcept override { session->failed = true; }

  void ValidateTurn(const EffectiveTurnPolicy& policy, const TurnOptions& options) const override {
    if (!policy.IsGreedy() || policy.repetition_penalty != 1.0f || policy.no_repeat_ngram_size != 0 ||
        policy.min_generated_tokens != 0 || options.seed || !options.guidance_type.empty() ||
        !options.guidance_data.empty() || options.delimited_guidance) {
      throw std::runtime_error(
          "The nemotron_bolt backend requires greedy decoding without penalties, min_generated_tokens, seed, or guidance.");
    }
  }

  void Decode(ScheduledRequests& requests, ExecutionContext&) override {
    if (session->failed) throw std::runtime_error("The nemotron_bolt execution context has failed.");
    if (!session->batch_state) {
      session->batch_state = std::make_unique<NemotronBoltBatchState>(
          *session->model, *session->params, session->max_slots);
    }
    auto& batch = *session->batch_state;

    struct CandidateRow {
      size_t request_row{};
      size_t slot{};
      size_t remaining_budget{};
      size_t rem_prompt{};
      bool is_decode{};
    };
    struct Entry {
      uint64_t arrival{};
      CandidateRow row;
      NemotronBoltAdmissionCandidate candidate;
    };
    std::vector<Entry> entries;
    entries.reserve(requests.size());

    // First reclaim any slot whose turn finished or whose resident Request changed. A new turn
    // re-prefills the full history from position 0 (see docs/NemotronBolt.md).
    for (size_t row = 0; row < requests.size(); ++row) {
      const auto& request = requests[row];
      const size_t slot = cache->SlotOf(request);
      auto& st = session->slots.at(slot);
      if (!IsExecuting(request->status_)) {
        if (st.owner != nullptr && (IsTurnComplete(request->status_) || IsClosed(request->status_))) {
          batch.ResetSlot(slot);
          st = BoltBatchSession::SlotRuntime{};
        }
        continue;
      }
      if (st.owner != request.get() || st.turn != request->CurrentTurnId()) {
        batch.ResetSlot(slot);
        st = BoltBatchSession::SlotRuntime{};
        st.owner = request.get();
        st.turn = request->CurrentTurnId();
        st.arrival = ++session->next_arrival;
      }
      const auto used = static_cast<size_t>(request->CurrentSequenceLength());
      const size_t session_limit = request->MaxSessionTokens();
      const size_t session_budget = used < session_limit ? session_limit - used : 0;
      const size_t remaining_budget = std::min(request->RemainingTurnTokenBudget(), session_budget);
      const size_t rem_prompt = st.decoding ? 0 : request->TokensCpu().size() - st.prefilled;
      entries.push_back(Entry{st.arrival, CandidateRow{row, slot, remaining_budget, rem_prompt, st.decoding},
                              NemotronBoltAdmissionCandidate{
                                  .sequence_length = used,
                                  .remaining_budget = remaining_budget,
                                  .native_length = batch.SlotLength(slot),
                                  .remaining_prompt = rem_prompt,
                                  .owned_blocks = batch.OwnedBlockCount(slot),
                                  .reserved_blocks = st.reserved_blocks,
                                  .is_decode = st.decoding,
                              }});
    }
    // Slots enumerate physically, so admit in turn-arrival order to keep a reused slot from
    // overtaking an older waiting turn.
    std::stable_sort(entries.begin(), entries.end(),
                     [](const Entry& a, const Entry& b) { return a.arrival < b.arrival; });
    std::vector<CandidateRow> rows;
    std::vector<NemotronBoltAdmissionCandidate> candidates;
    rows.reserve(entries.size());
    candidates.reserve(entries.size());
    for (const auto& entry : entries) {
      rows.push_back(entry.row);
      candidates.push_back(entry.candidate);
    }

    size_t reserved_blocks = 0;
    for (const auto& st : session->slots) reserved_blocks += st.reserved_blocks;
    const auto admissions = PlanNemotronBoltAdmission(
        candidates, batch.TotalBlockCount(), batch.FreeBlockCount(), reserved_blocks,
        session->StepTokenBudget(), session->ChunkSize());
    if (admissions.empty() && !candidates.empty()) {
      throw std::runtime_error("nemotron_bolt: PagedAttention KV block pool exhausted across active requests.");
    }

    struct AdmittedRow {
      CandidateRow row;
      size_t planned_prompt{};
    };
    std::vector<AdmittedRow> admitted;
    admitted.reserve(admissions.size());
    for (const auto& admission : admissions) {
      const auto& row = rows[admission.candidate];
      session->slots[row.slot].reserved_blocks = admission.reserved_blocks;
      admitted.push_back(AdmittedRow{row, admission.prefill_tokens});
    }
    std::sort(admitted.begin(), admitted.end(), [](const AdmittedRow& a, const AdmittedRow& b) {
      return a.row.request_row < b.row.request_row;
    });

    std::vector<BackendPlannedRow> plan;
    std::vector<NemotronBoltSlotTask> tasks;
    plan.reserve(admitted.size());
    tasks.reserve(admitted.size());

    for (const auto& entry : admitted) {
      const auto& cand = entry.row;
      const auto& request = requests[cand.request_row];
      const auto& st = session->slots[cand.slot];
      plan.push_back(session->completions.Plan(
          cand.request_row, cand.slot, request.get(), request->CurrentTurnId(), entry.planned_prompt,
          !cand.is_decode && entry.planned_prompt == cand.rem_prompt));
      tasks.push_back(NemotronBoltSlotTask{
          .slot = cand.slot,
          .full_prompt = request->TokensCpu(),
          .prefill_offset = st.prefilled,
          .prefill_tokens = entry.planned_prompt,
          .remaining_budget = cand.remaining_budget,
          .is_decode = cand.is_decode,
      });
    }

    requests.BeginBackendStep(plan);
    std::vector<NemotronBoltEngineStep> step_outputs(tasks.size());
    if (!tasks.empty()) {
      batch.StepBatch(tasks, step_outputs);
    }

    for (size_t i = 0; i < plan.size(); ++i) {
      const auto& cand = admitted[i].row;
      auto& st = session->slots[cand.slot];
      const auto& step = step_outputs[i];
      BackendRowResult result;
      result.key = plan[i].key;
      if (!cand.is_decode) {
        st.prefilled += step.prompt_tokens_processed;
        st.decoding = step.prompt_complete;
        result.prefill = PrefillProgress{step.prompt_tokens_processed, step.prompt_complete};
      }
      if (step.count > 0) {
        SelectedTokenBlock block;
        block.candidate_count = step.count;
        block.speculation = step.speculation;
        std::copy_n(step.tokens.begin(), step.count, block.candidates.begin());
        result.selected_tokens = std::move(block);
      }
      st.pending_step = BoltBatchSession::PendingStep{true, cand.is_decode, step};
      session->completions.Collected(result);
      requests.StageBackendRow(cand.request_row, std::move(result));
    }
  }

  void OnStepCommitted(const ScheduledRequests& requests,
                       std::span<const RequestStepResult>) override {
    for (const auto& ack : requests.CommitAcks()) {
      session->completions.Acknowledge(ack);
      auto& slot_rt = session->slots.at(ack.key.slot.index);
      const auto pending = std::exchange(slot_rt.pending_step, BoltBatchSession::PendingStep{});
      if (pending.active) {
        const size_t produced = pending.step.count;
        const size_t consumed = std::min(ack.candidates_consumed, produced);
        const size_t appended = ack.tokens_appended;
        if (pending.is_decode_step) {
          session->decode_delivered += appended;
        } else {
          session->prefill_delivered += appended;
        }
        if (produced >= appended) {
          session->discarded += produced - appended;
        }
        if (pending.is_decode_step && pending.step.speculative_round && consumed > 0) {
          const auto rs = GetNemotronBoltRoundStats(
              pending.step.drafts, std::span<const int32_t>{pending.step.tokens.data(), consumed});
          const size_t effective_accepted = std::min(rs.accepted, appended);
          auto& st = session->committed_rounds;
          ++st.rounds;
          ++st.completed_rounds;
          st.target_verify_forward_passes += pending.step.verify_forward_passes;
          st.draft_tokens_proposed += 7;
          st.draft_tokens_evaluated += rs.evaluated;
          st.draft_tokens_accepted += effective_accepted;
          ++st.acceptance_length_histogram[effective_accepted];
          if (effective_accepted == 7 && appended > 7) {
            ++st.bonus_tokens;
          } else if (appended > effective_accepted) {
            ++st.correction_tokens;
          }
          if (effective_accepted == 0) {
            ++st.zero_accept_rounds;
          } else if (effective_accepted == 7) {
            ++st.full_accept_rounds;
          } else {
            ++st.partial_accept_rounds;
          }
        }
      }
      if (ack.disposition != ContinuationDisposition::Continue || ack.turn_finished) {
        slot_rt.decoding = false;
      }
    }
  }

  void AddSpeculativeStats(SpeculativeStats& stats) const override {
    AddStats(stats, session->committed_rounds);
    stats.effective_k = 0;
    if (session->batch_state) {
      const auto live = session->batch_state->Stats();
      stats.target_forward_passes += live.target_forward_passes;
      stats.draft_forward_passes += live.draft_forward_passes;
      stats.effective_k = live.effective_k;
    }
    const size_t total_emitted = session->prefill_delivered + session->decode_delivered;
    stats.tokens_emitted += total_emitted;
    stats.tokens_queued += total_emitted + session->discarded;
    stats.tokens_discarded += session->discarded;
    if (stats.rounds != 0)
      stats.mean_emitted_tokens_per_round =
          static_cast<float>(session->decode_delivered) / static_cast<float>(stats.rounds);
  }

  std::shared_ptr<BoltBatchSession> session;
  std::shared_ptr<FixedSlotCacheManager> cache;
};

}  // namespace

std::vector<NemotronBoltAdmission> PlanNemotronBoltAdmission(
    std::span<const NemotronBoltAdmissionCandidate> candidates, size_t total_blocks, size_t free_blocks,
    size_t reserved_blocks, size_t token_budget, size_t prefill_chunk_rows) {
  std::vector<NemotronBoltAdmission> admitted;
  admitted.reserve(candidates.size());
  const auto growth = [](const NemotronBoltAdmissionCandidate& c, size_t positions) {
    const size_t needed = NemotronBoltPagedBlocks(positions);
    return needed > c.owned_blocks ? needed - c.owned_blocks : 0;
  };
  // Decode-first: admitted turns already hold reservations covering their verification rows.
  bool decode_deferred = false;
  for (size_t i = 0; i < candidates.size(); ++i) {
    const auto& c = candidates[i];
    if (!c.is_decode) continue;
    if (!admitted.empty() && token_budget < kBoltVerifyRows) {
      decode_deferred = true;
      break;
    }
    const size_t grow = growth(c, c.native_length + kBoltVerifyRows);
    if (grow > free_blocks) continue;
    free_blocks -= grow;
    token_budget -= std::min(token_budget, kBoltVerifyRows);
    admitted.push_back(NemotronBoltAdmission{i, 0, c.reserved_blocks});
  }
  if (decode_deferred) return admitted;
  size_t prefill_budget = prefill_chunk_rows;
  bool reservation_blocked = false;
  for (size_t i = 0; i < candidates.size(); ++i) {
    const auto& c = candidates[i];
    if (c.is_decode) continue;
    size_t cap = std::min(prefill_budget, token_budget);
    if (cap == 0) {
      if (!admitted.empty()) break;
      cap = std::max<size_t>(prefill_chunk_rows, 1);
    }
    size_t reservation = c.reserved_blocks;
    if (reservation == 0) {
      // Keep arrival order: once one new turn cannot reserve its worst case, later turns wait too.
      if (reservation_blocked) continue;
      reservation = std::min(total_blocks, NemotronBoltPagedBlocks(c.sequence_length + c.remaining_budget +
                                                                   kBoltVerifyRows));
      if (reserved_blocks + reservation > total_blocks) {
        reservation_blocked = true;
        continue;
      }
    }
    const size_t tokens = std::min(c.remaining_prompt, cap);
    if (tokens == 0) continue;
    const size_t grow = growth(c, c.native_length + tokens);
    if (grow > free_blocks) continue;
    free_blocks -= grow;
    if (c.reserved_blocks == 0) reserved_blocks += reservation;
    prefill_budget -= std::min(prefill_budget, tokens);
    token_budget -= std::min(token_budget, tokens);
    admitted.push_back(NemotronBoltAdmission{i, tokens, reservation});
  }
  return admitted;
}

EngineDependencies CreateNemotronBoltDependencies(std::shared_ptr<NemotronBoltModel> model) {
  if (model->paged_attention_ && model->batched_recurrent_) {
    auto session = std::make_shared<BoltBatchSession>(model);
    auto cache = std::make_shared<FixedSlotCacheManager>(model, session);
    auto scheduler = std::make_unique<FixedSlotScheduler>(model, cache);
    auto executor = std::make_unique<BoltBatchExecutor>(std::move(session), cache);
    return EngineDependencies{std::move(cache), std::move(scheduler), std::move(executor)};
  }
  return CreateNemotronBoltDependencies(model, std::make_unique<NativeBoltExecutionState>(model));
}

EngineDependencies CreateNemotronBoltDependencies(std::shared_ptr<Model> model,
                                                  std::unique_ptr<NemotronBoltExecutionState> state) {
  auto session = std::make_shared<BoltSession>(model, std::move(state));
  auto cache = std::make_shared<FixedSlotCacheManager>(model, session);
  auto scheduler = std::make_unique<FixedSlotScheduler>(model, cache);
  auto executor = std::make_unique<BoltExecutor>(std::move(session));
  return EngineDependencies{std::move(cache), std::move(scheduler), std::move(executor)};
}

}  // namespace Generators
