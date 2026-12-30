// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <tuple>

#include "engine.h"
#include "admission.h"
#include "decode_first_scheduler_policy.h"
#include "fixed_slot_scheduler.h"
#include "request_index.h"
#include "sequence_positions.h"

#include <numeric>

namespace Generators {

Scheduler::Scheduler(std::shared_ptr<Model> model)
    : model_{model} {
  size_t max_batch_size = kDefaultStaticBatchSize;
  const auto& engine_config = model->config_->engine;
  if (engine_config.dynamic_batching)
    max_batch_size = std::max(max_batch_size, engine_config.dynamic_batching->max_batch_size);
  if (engine_config.static_batching)
    max_batch_size = std::max(max_batch_size, engine_config.static_batching->max_batch_size);

  size_t max_verification_rows = max_batch_size;
  if (engine_config.dynamic_batching) {
    max_verification_rows = std::max(
        max_verification_rows,
        engine_config.dynamic_batching->max_scheduled_tokens);
  }
  batched_sampling_plan_.Reserve(max_batch_size, max_verification_rows);
  batched_sampler_ = model->p_device_scoring_->CreateBatchedSampler(
      max_batch_size, model->config_->model.vocab_size);
}

ScheduledRequests Scheduler::CreateScheduledRequests(const StepPlan& plan) {
  return ScheduledRequests{plan, model_, GetBatchedSampler(),
                           GetBatchedSamplingPlan()};
}

std::unique_ptr<BatchedSamplerState> Scheduler::CreateSamplingState(
    const Request& request) const {
  if (auto* sampler = GetBatchedSampler()) {
    return sampler->CreateState(request.SamplerSeedBasis());
  }
  return nullptr;
}

StaticBatchScheduler::StaticBatchScheduler(std::shared_ptr<Model> model, std::shared_ptr<CacheManager> cache_manager)
    : Scheduler{model}, model_{model}, cache_manager_{cache_manager} {}

void StaticBatchScheduler::AddRequest(std::shared_ptr<Request> request) {
  // Engine::CreateDependencies already rejects a chunking model for static batching, but an Engine
  // built with injected dependencies never runs that check. Keep this guard: the static batch
  // decoder rebuilds its contiguous cache from the whole sequence every step, so it cannot resume a
  // half-written prompt, and admitting one here would corrupt the batch instead of failing.
  if (request->PrefillChunkSize().value_or(0) != 0) {
    throw std::runtime_error(
        "search.chunk_size requires dynamic batching; the static batch scheduler cannot chunk a "
        "prefill.");
  }
  if (std::find(requests_pool_.begin(), requests_pool_.end(), request) != requests_pool_.end()) {
    return;
  }
  requests_pool_.reserve(requests_pool_.size() + 1);
  auto sampling_state = CreateSamplingState(*request);
  request->CommitSamplingState(std::move(sampling_state));
  requests_pool_.push_back(std::move(request));
}

void StaticBatchScheduler::RemoveRequest(std::shared_ptr<Request> request) {
  // For statically batched requests, memory is managed as a single block for the entire batch,
  // so individual requests cannot be deallocated until the whole batch is completed.
  // Therefore, deallocation is only performed for dynamically batched requests below.
  if (!cache_manager_->IsResident(request)) {
    requests_pool_.erase(
        std::remove(requests_pool_.begin(), requests_pool_.end(), request),
        requests_pool_.end());
  }
}

void StaticBatchScheduler::DetachRequestForTeardown(
    const std::shared_ptr<Request>& request) noexcept {
  cache_manager_->DetachRequestForTeardown(request);
  requests_pool_.erase(
      std::remove(requests_pool_.begin(), requests_pool_.end(), request),
      requests_pool_.end());
}

ScheduledRequests StaticBatchScheduler::Schedule() {
  const auto allocated_requests = cache_manager_->AllocatedRequests();

  for (const auto& request : allocated_requests) {
    if (IsQueued(request->status_)) {
      request->Schedule();
    }
  }

  std::vector<std::shared_ptr<Request>> requests_to_schedule;
  for (auto& request : requests_pool_) {
    if (IsQueued(request->status_) && !cache_manager_->IsResident(request)) {
      requests_to_schedule.push_back(request);
    }
  }

  const size_t static_batch_size = std::min<size_t>(4, cache_manager_->MaxBatchSize());
  for (size_t batch_size = std::min(static_batch_size, requests_to_schedule.size());
       batch_size != 0; batch_size /= 2) {
    std::vector<std::shared_ptr<Request>> batch_requests(requests_to_schedule.begin(),
                                                         requests_to_schedule.begin() + batch_size);
    if (cache_manager_->CanAllocate(batch_requests)) {
      // Before allocating, we need to ensure that the existing requests in the cache manager
      // are terminal and no longer need to remain in the scheduler pool.
      for (auto& request : allocated_requests) {
        if (StaysEnrolledWhenDisplaced(*request)) continue;
        requests_pool_.erase(std::remove(requests_pool_.begin(), requests_pool_.end(), request), requests_pool_.end());
      }

      cache_manager_->Allocate(batch_requests);
      for (auto& request : batch_requests) {
        request->Schedule();
      }
      requests_to_schedule.erase(requests_to_schedule.begin(), requests_to_schedule.begin() + batch_size);
      break;
    }
  }

  ScheduledRequests scheduled_requests(cache_manager_->AllocatedRequests(), model_, GetBatchedSampler(),
                                       GetBatchedSamplingPlan());

  if (!scheduled_requests) {
    throw std::runtime_error("Unable to schedule requests: no requests available or all requests are completed.");
  }

  return scheduled_requests;
}

bool StaticBatchScheduler::HasPendingRequests() const {
  for (auto& request : requests_pool_) {
    if (IsExecutable(request->status_)) {
      return true;
    }
  }
  return false;
}

DynamicBatchScheduler::DynamicBatchScheduler(std::shared_ptr<Model> model, std::shared_ptr<CacheManager> cache_manager)
    : DynamicBatchScheduler(model, cache_manager, ResolveEnginePreemptionOptions(*model->config_)) {}

DynamicBatchScheduler::DynamicBatchScheduler(std::shared_ptr<Model> model, std::shared_ptr<CacheManager> cache_manager,
                                             const EnginePreemptionOptions& preemption)
    : Scheduler{model},
      model_{model},
      cache_manager_{cache_manager},
      preemption_enabled_{preemption.Enabled()},
      recompute_limits_{preemption.recompute_limits},
      age_based_recovery_{preemption.age_based_recovery} {
  ValidateExperimentalEnginePolicy(preemption.policy);
  if (preemption_enabled_ && !cache_manager_->SupportsRecomputePreemption()) {
    throw std::runtime_error(
        "Recompute preemption requires full-attention paged KV without fixed or auxiliary state.");
  }
  if (preemption_enabled_ &&
      (recompute_limits_.max_victims_per_step == 0 || age_based_recovery_.min_decode_steps_before_preemption == 0)) {
    throw std::invalid_argument("Recompute preemption limits must be positive.");
  }
  std::tie(max_drafting_requests_, max_verify_rows_) =
      Dflash2ConcurrencyLimits(model_->config_->model.dflash2.max_drafting_requests,
                               model_->config_->model.dflash2.max_verify_rows);
}

void DynamicBatchScheduler::AddRequest(std::shared_ptr<Request> request) {
  // A rewound request, or one restarted after a cancellation, is still in the pool (it leaves only through RemoveRequest);
  // enrolling it again would plan it twice in one step.
  if (std::find(requests_pool_.begin(), requests_pool_.end(), request) != requests_pool_.end()) {
    return;
  }
  requests_pool_.reserve(requests_pool_.size() + 1);
  auto sampling_state = CreateSamplingState(*request);
  request->CommitSamplingState(std::move(sampling_state));
  request->last_serviced_step_ = committed_step_index_;
  requests_pool_.push_back(std::move(request));
}

void DynamicBatchScheduler::RemoveRequest(std::shared_ptr<Request> request) {
  std::vector<std::shared_ptr<Request>> requests_to_remove{request};
  cache_manager_->Deallocate(requests_to_remove);

  requests_pool_.erase(std::remove(requests_pool_.begin(), requests_pool_.end(), request), requests_pool_.end());
}

void DynamicBatchScheduler::DetachRequestForTeardown(
    const std::shared_ptr<Request>& request) noexcept {
  cache_manager_->DetachRequestForTeardown(request);
  requests_pool_.erase(
      std::remove(requests_pool_.begin(), requests_pool_.end(), request),
      requests_pool_.end());
}

ScheduledRequests DynamicBatchScheduler::Schedule() {
  throw std::logic_error(
      "Dynamic batching requires transactional step planning.");
}

void DynamicBatchScheduler::OnStepCommitted(const StepPlan& plan) noexcept {
  if (!preemption_enabled_) {
    return;
  }
  ++committed_step_index_;
  for (const auto& entry : plan.requests) {
    entry.request->last_serviced_step_ = committed_step_index_;
    if (entry.request == preemption_beneficiary_.lock()) {
      preemption_beneficiary_.reset();
    }
  }
}

PreemptionProbeBuilder::PreemptionProbeBuilder(
    std::span<const RequestStepPlan> candidates, size_t resident_capacity) {
  resident_candidates_.reserve(
      std::min(candidates.size(), resident_capacity));
  for (const auto& entry : candidates) {
    if (!entry.newly_admitted) {
      if (resident_candidates_.size() >= resident_capacity) {
        throw StepPlanningConsistencyError{
            "Preemption candidates exceed committed cache residency."};
      }
      resident_candidates_.push_back(entry);
    }
  }
}

StepPlan PreemptionProbeBuilder::Build(
    const StepPlan& source, const RequestStepPlan& beneficiary) const {
  StepPlan probe;
  probe.transaction_id = source.transaction_id;
  probe.scheduled_request_limit = source.scheduled_request_limit;
  probe.requests.reserve(1 + resident_candidates_.size());
  probe.requests.push_back(beneficiary);
  for (const auto& entry : resident_candidates_) {
    if (entry.request_id != beneficiary.request_id) {
      probe.requests.push_back(entry);
    }
  }
  return probe;
}

std::vector<std::shared_ptr<Request>> DynamicBatchScheduler::PlanPreemption(
    StepPlan& plan, std::span<const RequestStepPlan> candidates, StepPlanningResult& result) {
  if (!result.capacity_deferred || result.unserviceable_request_id) {
    return {};
  }
  const auto contains = [](const StepPlan& value, const void* request_id) {
    return std::any_of(value.requests.begin(), value.requests.end(),
                       [request_id](const RequestStepPlan& entry) {
                         return entry.request_id == request_id;
                       });
  };
  if (const auto pending = preemption_beneficiary_.lock();
      pending && contains(plan, pending.get())) {
    return {};
  }
  const auto residents = cache_manager_->AllocatedRequests();
  std::vector<size_t> victim_order(residents.size());
  std::iota(victim_order.begin(), victim_order.end(), 0);
  std::stable_sort(victim_order.begin(), victim_order.end(), [&](size_t left, size_t right) {
    const bool left_idle = IsTurnComplete(residents[left]->status_);
    const bool right_idle = IsTurnComplete(residents[right]->status_);
    if (left_idle != right_idle) {
      return left_idle;
    }
    if (residents[left]->last_serviced_step_ != residents[right]->last_serviced_step_) {
      return residents[left]->last_serviced_step_ > residents[right]->last_serviced_step_;
    }
    return left > right;
  });
  const PreemptionProbeBuilder probe_builder{candidates, residents.size()};

  for (const auto& beneficiary : candidates) {
    if (contains(plan, beneficiary.request_id)) {
      continue;
    }
    auto probe = probe_builder.Build(plan, beneficiary);
    auto probe_result = cache_manager_->PlanStepResources(probe);
    if (contains(probe, beneficiary.request_id) && !probe_result.unserviceable_request_id) {
      // The existing committed-epoch ordering handles token-row pressure. If prioritizing this
      // row alone suffices, evicting anyone would be unnecessary.
      continue;
    }

    std::vector<std::shared_ptr<Request>> eligible_victims;
    eligible_victims.reserve(residents.size());
    for (size_t index : victim_order) {
      const auto& victim = residents[index];
      if (victim.get() == beneficiary.request_id || !victim->CanSuspendForRecompute()) {
        continue;
      }
      if (!IsTurnComplete(victim->status_)) {
        if (victim->last_serviced_step_ < beneficiary.request->last_serviced_step_) {
          continue;
        }
        const bool earned_quantum =
            victim->decode_steps_since_admission_ >= age_based_recovery_.min_decode_steps_before_preemption;
        // A globally stalled batch may have exhausted blocks before paying the full quantum.
        // Require at least one committed output since admission even in that liveness escape.
        if (!earned_quantum && (result.executable || !victim->generated_since_admission_)) {
          continue;
        }
      }
      eligible_victims.push_back(victim);
    }
    const size_t victim_limit =
        std::min(recompute_limits_.max_victims_per_step, eligible_victims.size());
    std::vector<std::shared_ptr<Request>> victims;
    victims.reserve(victim_limit);
    // A useless early owner must not hide a useful later victim. Rotate the policy order rather
    // than enumerate subsets: at most eligible_victims.size() * victim_limit release probes.
    // Keep cumulative sets because shared owners may reclaim capacity only when released jointly.
    for (size_t first = 0; first < eligible_victims.size(); ++first) {
      victims.clear();
      for (size_t offset = 0; offset < victim_limit; ++offset) {
        victims.push_back(eligible_victims[(first + offset) % eligible_victims.size()]);
        probe = probe_builder.Build(plan, beneficiary);
        probe.requests.erase(
            std::remove_if(probe.requests.begin(), probe.requests.end(), [&](const RequestStepPlan& entry) {
              return std::any_of(victims.begin(), victims.end(), [&](const auto& request) {
                return request.get() == entry.request_id;
              });
            }),
            probe.requests.end());
        probe_result = cache_manager_->PlanStepAfterReleasing(probe, victims);
        if (contains(probe, beneficiary.request_id) && !probe_result.unserviceable_request_id) {
          plan = std::move(probe);
          result = probe_result;
          result.capacity_deferred = true;
          return victims;
        }
      }
    }
  }
  return {};
}

StepPlanningResult DynamicBatchScheduler::PlanStep(StepPlan& plan) {
  plan.requests.clear();
  plan.scheduled_request_limit = 0;
  plan.token_count = 0;
  plan.proposed_block_table_columns = 0;
  plan.fixed_state = {};
  plan.graph_capture_eligible = false;

  struct Candidate {
    RequestStepPlan entry;
    DecodeFirstBudgetCandidate budget;
    size_t processed_sequence_length{};
    size_t remaining_token_count{};
  };
  const auto allocated_requests = cache_manager_->AllocatedRequests();
  std::vector<Candidate> candidates;
  candidates.reserve(allocated_requests.size() + requests_pool_.size());
  const size_t cache_query_token_cap = cache_manager_->MaxQueryTokensPerRequest();
  const size_t max_draft_token_count = preemption_enabled_ ? 0 : cache_manager_->MaxDraftTokensPerStep();
  const size_t max_tree_draft_token_count = preemption_enabled_ ? 0 : cache_manager_->MaxDraftTreeTokensPerStep();
  std::shared_ptr<Request> preparation_request;
  std::shared_ptr<MediaItem> preparation_item;
  StepPlanningResult deferred_preparation;
  // First queued image whose admission probe failed for capacity. Preemption may reclaim for it
  // when nothing else can execute; otherwise idle residents could block it permanently.
  std::optional<RequestStepPlan> deferred_media_admission;
  std::shared_ptr<MediaItem> deferred_media_item;
  StepPlanningResult deferred_media_result;

  // Within a step, an admission stamps before a share of spare tokens, so a row admitted now waits
  // ahead of one served now and behind one served earlier.
  const uint64_t admitted_stamp = 2 * ++chunk_service_clock_;
  const uint64_t served_stamp = admitted_stamp + 1;
  const auto add_candidate = [&candidates, cache_query_token_cap, max_draft_token_count, max_tree_draft_token_count,
                              admitted_stamp,
                              &preparation_request, &preparation_item,
                              &deferred_preparation, &deferred_media_admission,
                              &deferred_media_item, &deferred_media_result, &plan, this](
                                 const std::shared_ptr<Request>& request,
                                 bool newly_admitted) {
    const auto snapshot = request->Snapshot();
    const bool valid_status =
        newly_admitted ? IsQueued(snapshot.status) : IsExecutable(snapshot.status);
    if (!valid_status) {
      throw StepPlanningConsistencyError(
          "Request status is invalid for dynamic step planning.");
    }
    auto prefix_match =
        newly_admitted ? cache_manager_->MatchPrefix(*request) : nullptr;
    const size_t effective_processed_sequence_length =
        prefix_match ? prefix_match->token_count
                     : static_cast<size_t>(snapshot.processed_sequence_length);
    const auto remaining_token_count =
        snapshot.current_sequence_length -
        static_cast<int64_t>(effective_processed_sequence_length);
    if (remaining_token_count <= 0) {
      throw StepPlanningConsistencyError(
          "Cannot plan a request with no unprocessed tokens.");
    }

    Candidate candidate;
    candidate.entry.request = request;
    candidate.entry.request_id = request.get();
    candidate.entry.sequence_length_before = snapshot.current_sequence_length;
    candidate.entry.prefix_match = std::move(prefix_match);
    // Drafts extend a step that ends at the sequence tail. A prefill chunk or a decode row with
    // unread committed tokens still has its own tokens to push through, so it never verifies drafts.
    candidate.entry.draft_token_count =
        snapshot.is_prefill || remaining_token_count > 1
            ? 0
            : std::min(request->PendingDraftTokenCount(),
                       request->HasDraftTree() ? max_tree_draft_token_count : max_draft_token_count);
    candidate.entry.unprocessed_token_count = 1 + candidate.entry.draft_token_count;
    candidate.entry.target_cache_slots = RequiredSlots(
        static_cast<size_t>(snapshot.processed_sequence_length),
        candidate.entry.unprocessed_token_count);
    candidate.entry.whole_sequence_cache_slots =
        SlotsForWholeSequence(snapshot.current_sequence_length);
    candidate.entry.is_prefill = snapshot.is_prefill;
    candidate.entry.newly_admitted = newly_admitted;
    // search.chunk_size tunes prompt throughput. A decode row's unread committed tokens are at most
    // one published batch, so only the cache's query cap bounds them.
    auto chunk_token_cap =
        snapshot.is_prefill ? request->PrefillChunkSize() : std::optional<size_t>{};
    if (chunk_token_cap == 0) chunk_token_cap.reset();
    if (cache_query_token_cap != 0 &&
        (chunk_token_cap.value_or(0) == 0 || *chunk_token_cap > cache_query_token_cap)) {
      chunk_token_cap = cache_query_token_cap;
    }
    for (const auto& span : request->Media()) {
      if (span.start + span.item->rows <= effective_processed_sequence_length ||
          span.start >= static_cast<size_t>(snapshot.current_sequence_length))
        continue;
      if (span.start <= effective_processed_sequence_length) {
        if (span.item->features) continue;
        if (!preparation_request) {
          if (newly_admitted) {
            // Preparing a queued image cannot release decoder capacity. Check admission first
            // so blocked requests do not repeatedly evict each other's features without running.
            StepPlan probe;
            probe.transaction_id = plan.transaction_id;
            probe.scheduled_request_limit = 1;
            probe.requests.push_back(candidate.entry);
            auto& entry = probe.requests.back();
            entry.draft_token_count = 0;
            entry.unprocessed_token_count = 1;
            entry.target_cache_slots = RequiredSlots(effective_processed_sequence_length, 1);
            const auto resources = cache_manager_->PlanStepResources(probe);
            if (!resources.executable) {
              if (!deferred_preparation.unserviceable_request_id)
                deferred_preparation = resources;
              if (preemption_enabled_ && resources.capacity_deferred &&
                  !resources.unserviceable_request_id && !deferred_media_admission) {
                deferred_media_admission = entry;
                deferred_media_item = span.item;
                deferred_media_result = resources;
              }
              return;
            }
          }
          preparation_request = request;
          preparation_item = span.item;
        }
        return;
      }
      // Keep recurrent-state chunking independent of feature-cache residency.
      const auto available = span.start - effective_processed_sequence_length;
      chunk_token_cap = std::min(chunk_token_cap.value_or(available), available);
      break;
    }
    candidate.budget = DecodeFirstBudgetCandidate{
        snapshot.is_prefill,
        static_cast<size_t>(remaining_token_count),
        chunk_token_cap,
        candidate.entry.draft_token_count,
        // A request starting a turn waits behind every row already in line for spare tokens.
        IsQueued(snapshot.status) ? admitted_stamp : request->ChunkServiceStamp(),
    };
    candidate.processed_sequence_length =
        effective_processed_sequence_length;
    candidate.remaining_token_count = static_cast<size_t>(remaining_token_count);
    candidates.push_back(std::move(candidate));
  };

  for (const auto& request : allocated_requests) {
    if (IsTurnComplete(request->status_)) {
      continue;
    }
    add_candidate(request, false);
  }

  for (const auto& request : requests_pool_) {
    if (IsQueued(request->status_) && !cache_manager_->IsResident(request)) {
      add_candidate(request, true);
    }
    if (deferred_preparation.unserviceable_request_id)
      return deferred_preparation;
  }
  const auto prepare_media = [&] {
    plan.requests.clear();
    plan.fixed_state = {};
    StepPlanningResult result;
    result.outcome = {StepOutcomeKind::PreparationProgress, plan.transaction_id, preparation_request.get()};
    result.preparation_request = std::move(preparation_request);
    result.preparation_item = std::move(preparation_item);
    return result;
  };
  // Encoding cannot release decoder capacity, so it waits for any ready preparation or
  // executable work. Only then may preemption reclaim capacity for a deferred image admission.
  // Like decoder-step preemption, validated suspensions are published during planning; the
  // image is then encoded and admitted by a later step as the pending beneficiary.
  const auto reclaim_for_media = [&]() -> std::optional<StepPlanningResult> {
    if (!deferred_media_admission || preparation_item) return std::nullopt;
    // An earlier reclamation's beneficiary must be served before more Requests are suspended.
    if (const auto pending = preemption_beneficiary_.lock();
        pending && IsExecutable(pending->status_) &&
        pending->CurrentTurnId() == preemption_beneficiary_turn_id_) {
      return std::nullopt;
    }
    StepPlan reclaim_plan;
    reclaim_plan.transaction_id = plan.transaction_id;
    reclaim_plan.scheduled_request_limit = 1;
    auto reclaim_result = deferred_media_result;
    const auto victims = PlanPreemption(
        reclaim_plan, std::span<const RequestStepPlan>{&*deferred_media_admission, 1},
        reclaim_result);
    if (victims.empty()) return std::nullopt;
    for (const auto& request : victims) {
      cache_manager_->ValidateRewind(request);
    }
    for (const auto& request : victims) {
      cache_manager_->CommitPreemption(request);
    }
    preemption_beneficiary_ = deferred_media_admission->request;
    preemption_beneficiary_turn_id_ = deferred_media_admission->request->CurrentTurnId();
    preparation_request = deferred_media_admission->request;
    preparation_item = deferred_media_item;
    auto result = prepare_media();
    result.capacity_deferred = true;
    return result;
  };
  if (candidates.empty() && preparation_item) return prepare_media();
  if (candidates.empty() && deferred_preparation.outcome.kind != StepOutcomeKind::NoWork) {
    if (auto reclaimed = reclaim_for_media()) return *std::move(reclaimed);
    return deferred_preparation;
  }

  std::vector<DecodeFirstBudgetCandidate> budget_candidates;
  budget_candidates.reserve(candidates.size());
  for (const auto& candidate : candidates)
    budget_candidates.push_back(candidate.budget);
  auto order = DecodeFirstCandidateOrder(budget_candidates);
  if (preemption_enabled_) {
    auto pending = preemption_beneficiary_.lock();
    if (pending &&
        (!IsExecutable(pending->status_) ||
         pending->CurrentTurnId() != preemption_beneficiary_turn_id_)) {
      preemption_beneficiary_.reset();
      pending.reset();
    }
    // Ties keep the existing decode-first order. New arrivals start at the current committed epoch,
    // so they cannot continually jump ahead of a suspended or otherwise waiting Request.
    std::stable_sort(order.begin(), order.end(), [&](size_t left, size_t right) {
      if (pending && candidates[left].entry.request != candidates[right].entry.request) {
        if (candidates[left].entry.request == pending) return true;
        if (candidates[right].entry.request == pending) return false;
      }
      return candidates[left].entry.request->last_serviced_step_ <
             candidates[right].entry.request->last_serviced_step_;
    });
  }
  plan.requests.reserve(candidates.size());
  for (size_t candidate_index : order) {
    auto entry = candidates[candidate_index].entry;
    entry.draft_token_count = 0;
    entry.unprocessed_token_count = 1;
    entry.target_cache_slots = RequiredSlots(
        candidates[candidate_index].processed_sequence_length, 1);
    plan.requests.push_back(std::move(entry));
  }

  const auto& dynamic_batching = *model_->config_->engine.dynamic_batching;
  plan.scheduled_request_limit = DecodeFirstProvisionalRequestLimit(
      dynamic_batching.max_scheduled_tokens,
      dynamic_batching.max_batch_size);

  const auto provisional_requests =
      preemption_enabled_ ? plan.requests : std::vector<RequestStepPlan>{};
  auto result = cache_manager_->PlanStepResources(plan);
  auto preempted_requests =
      preemption_enabled_ ? PlanPreemption(plan, provisional_requests, result)
                          : std::vector<std::shared_ptr<Request>>{};
  const auto intended_beneficiary =
      preempted_requests.empty() ? nullptr : plan.requests.front().request;
  result.capacity_deferred |= deferred_preparation.capacity_deferred;
  const auto record_deferred_prefix_matches = [&] {
    if (!result.capacity_deferred) {
      return;
    }
    size_t deferred_matches = 0;
    for (const auto& candidate : candidates) {
      if (!candidate.entry.prefix_match ||
          candidate.entry.request_id == result.unserviceable_request_id) {
        continue;
      }
      const bool selected = std::any_of(
          plan.requests.begin(), plan.requests.end(),
          [&](const RequestStepPlan& entry) {
            return entry.request_id == candidate.entry.request_id;
          });
      deferred_matches += selected ? 0 : 1;
    }
    cache_manager_->RecordDeferredPrefixMatches(deferred_matches);
  };
  if (!result.executable) {
    record_deferred_prefix_matches();
    if (preparation_item && !result.unserviceable_request_id &&
        (result.outcome.kind == StepOutcomeKind::CapacityDeferred || result.outcome.kind == StepOutcomeKind::NoWork))
      return prepare_media();
    if (!result.unserviceable_request_id &&
        result.outcome.kind == StepOutcomeKind::CapacityDeferred) {
      if (auto reclaimed = reclaim_for_media()) return *std::move(reclaimed);
    }
    return result;
  }

  RequestIndex candidate_index{candidates.size()};
  for (size_t index = 0; index < candidates.size(); ++index) {
    if (!candidate_index.Insert(
            candidates[index].entry.request_id, index)) {
      throw StepPlanningConsistencyError(
          "Scheduler candidates contain an invalid or duplicate request.");
    }
  }
  std::vector<DecodeFirstBudgetCandidate> selected_candidates;
  std::vector<size_t> selected_processed_lengths;
  selected_candidates.reserve(plan.requests.size());
  selected_processed_lengths.reserve(plan.requests.size());
  for (size_t index = 0; index < plan.requests.size(); ++index) {
    auto& entry = plan.requests[index];
    const auto candidate_index_value =
        candidate_index.Find(entry.request_id);
    if (!candidate_index_value)
      throw StepPlanningConsistencyError(
          "Cache planning selected an unknown request.");
    const auto& candidate = candidates[*candidate_index_value];
    entry.scheduling_order = index;
    selected_candidates.push_back(candidate.budget);
    selected_processed_lengths.push_back(
        candidate.processed_sequence_length);
  }
  // Decide before budgeting, so the tokens drafts would have taken go to chunk work instead of
  // being dropped later by cache planning.
  const bool batch_has_prefill = std::any_of(selected_candidates.begin(), selected_candidates.end(),
                                             [](const auto& candidate) { return candidate.is_prefill; });
  if (batch_has_prefill) {
    const bool defer_all_drafts = cache_manager_->PrefillDefersDrafts();
    for (size_t index = 0; index < plan.requests.size(); ++index) {
      const auto& entry = plan.requests[index];
      // Wide prefill kernels assume linear causal positions, so defer irregular tree verification.
      if (defer_all_drafts || (!entry.is_prefill && entry.request && entry.request->HasDraftTree())) {
        selected_candidates[index].decode_extra_token_count = 0;
      }
    }
  }
  // The requests that verify together need not be the ones that drafted together: one that was deferred while another
  // drafted alone still holds its own proposal. So the draft limits bound this batch too, and before budgeting: chunk
  // work gets the freed tokens, and the cache reserves only the rows that run. A decode row always keeps its anchor
  // token (a single row while any peer verifies drafts), so a batch of more than max_verify_rows decode rows runs all of
  // them without drafts.
  const size_t decoding_requests =
      static_cast<size_t>(std::count_if(selected_candidates.begin(), selected_candidates.end(),
                                        [](const auto& candidate) { return !candidate.is_prefill; }));
  const size_t draft_cap = Dflash2ConcurrencyDraftCap(decoding_requests, max_drafting_requests_, max_verify_rows_);
  for (auto& candidate : selected_candidates) {
    candidate.decode_extra_token_count = std::min(candidate.decode_extra_token_count, draft_cap);
  }
  std::vector<size_t> token_counts;
  std::vector<bool> chunk_service;
  // Also runs after capacity planning drops drafts, so both allocations keep the media boundary.
  const auto allocate_token_budget = [&] {
    try {
      token_counts = AllocateDecodeFirstTokenBudget(
          selected_candidates, dynamic_batching.max_scheduled_tokens, &chunk_service);
    } catch (const std::invalid_argument& error) {
      throw StepPlanningConsistencyError(error.what());
    }
    for (const auto& entry : plan.requests) {
      if (entry.is_prefill && !entry.request->Media().empty() &&
          cache_manager_->PrefixCachingEnabled()) {
        // Use the furthest complete block within the actual budget, retaining progress when no
        // boundary fits. Hybrid targets can then publish a checkpoint without block-sized forwards.
        const auto start = selected_processed_lengths[entry.scheduling_order];
        auto& token_count = token_counts[entry.scheduling_order];
        const auto end = start + token_count;
        const auto boundary = end - end % dynamic_batching.block_size;
        if (boundary > start)
          token_count = boundary - start;
      }
    }
  };
  allocate_token_budget();

  for (size_t index = 0; index < plan.requests.size(); ++index) {
    auto& entry = plan.requests[index];
    entry.unprocessed_token_count = token_counts[index];
    entry.draft_token_count =
        std::min(token_counts[index] - 1, selected_candidates[index].decode_extra_token_count);
    entry.target_cache_slots = RequiredSlots(
        selected_processed_lengths[index],
        entry.unprocessed_token_count);
  }

  // Only drafts push a request's reserved slots past the probe that was just validated: every
  // draft-free row, prefill chunk or decode, ends within the whole sequence the probe already
  // reserved. So a plan without drafts needs no second planning pass, and must not pay for one
  // every step.
  const bool plans_drafts = std::any_of(
      plan.requests.begin(), plan.requests.end(),
      [](const RequestStepPlan& entry) { return entry.draft_token_count != 0; });
  if (plans_drafts) {
    const size_t selected_request_count = plan.requests.size();
    auto budgeted_requests = plan.requests;
    bool released_draft_tokens = false;
    while (true) {
      const auto resource_result = cache_manager_->PlanStepResources(plan);
      if (resource_result.executable &&
          plan.requests.size() == selected_request_count) {
        for (const auto& entry : plan.requests) {
          token_counts[entry.scheduling_order] = entry.unprocessed_token_count;
        }
        break;
      }

      RequestIndex planned_requests{plan.requests.size()};
      for (size_t index = 0; index < plan.requests.size(); ++index) {
        if (!planned_requests.Insert(plan.requests[index].request_id, index)) {
          throw StepPlanningConsistencyError(
              "Final cache planning selected a duplicate request.");
        }
      }

      const auto reduce_draft_count = [&](RequestStepPlan& entry) {
        --entry.draft_token_count;
        --entry.unprocessed_token_count;
        token_counts[entry.scheduling_order] = entry.unprocessed_token_count;
        entry.target_cache_slots = RequiredSlots(
            selected_processed_lengths[entry.scheduling_order],
            entry.unprocessed_token_count);
        released_draft_tokens = true;
      };
      bool reduced_draft_count = false;
      for (auto& entry : budgeted_requests) {
        if (!planned_requests.Find(entry.request_id) &&
            entry.draft_token_count != 0) {
          reduce_draft_count(entry);
          reduced_draft_count = true;
        }
      }
      if (!reduced_draft_count) {
        const auto optional_work = std::find_if(
            budgeted_requests.rbegin(), budgeted_requests.rend(),
            [](const RequestStepPlan& entry) {
              return entry.draft_token_count != 0;
            });
        if (optional_work == budgeted_requests.rend()) {
          throw StepPlanningConsistencyError(
              "Final cache planning rejected required request work.");
        }
        reduce_draft_count(*optional_work);
      }
      plan.requests = budgeted_requests;
    }
    // Draft-free rows end within the sequence the probe reserved, so chunk work can take the tokens
    // the dropped drafts would have used without another cache pass.
    if (released_draft_tokens) {
      for (const auto& entry : plan.requests) {
        selected_candidates[entry.scheduling_order].decode_extra_token_count =
            entry.draft_token_count;
      }
      allocate_token_budget();
    }
  }
  for (auto& entry : plan.requests) {
    if (chunk_service[entry.scheduling_order]) {
      entry.chunk_service_stamp = served_stamp;
    } else if (IsQueued(entry.request->status_)) {
      entry.chunk_service_stamp = admitted_stamp;
    }
  }
  record_deferred_prefix_matches();
  cache_manager_->OrderStepForExecution(plan);

  // VarlenDecoderIO concatenates every request's pending tokens into one flat input. These offsets
  // describe that packed layout and identify the last logits row for each request, which is the row
  // used to sample its next token.
  size_t packed_token_offset = 0;
  plan.graph_capture_eligible = !plan.requests.empty();
  size_t uniform_token_count = 0;
  for (size_t i = 0; i < plan.requests.size(); ++i) {
    auto& entry = plan.requests[i];
    const size_t scheduling_index = entry.scheduling_order;
    entry.unprocessed_token_count = token_counts[scheduling_index];
    entry.target_cache_slots = RequiredSlots(
        selected_processed_lengths[scheduling_index],
        entry.unprocessed_token_count);
    entry.packed_token_offset = packed_token_offset;
    entry.logits_row_index =
        packed_token_offset + entry.unprocessed_token_count - 1;
    packed_token_offset += entry.unprocessed_token_count;
    plan.token_count += entry.unprocessed_token_count;
    if (i == 0) {
      uniform_token_count = entry.unprocessed_token_count;
    }
    // One captured graph bakes in every tensor shape it was recorded with, so a step qualifies only
    // when each request contributes the same number of tokens. A row reading several committed
    // tokens selects one logits row, whereas a verify row of the same width selects one per token;
    // only single-token and verify rows qualify.
    plan.graph_capture_eligible &=
        !entry.is_prefill && entry.unprocessed_token_count == uniform_token_count &&
        !entry.ReadsSeveralCommittedTokens();
  }
  try {
    for (const auto& request : preempted_requests) {
      cache_manager_->ValidateRewind(request);
    }
    for (const auto& entry : plan.requests) {
      if (entry.prefix_match) {
        entry.request->StagePrefixAdoption(entry.prefix_match->token_count);
      }
    }
    for (const auto& request : preempted_requests) {
      cache_manager_->CommitPreemption(request);
    }
    if (!preempted_requests.empty()) {
      preemption_beneficiary_ = intended_beneficiary;
      preemption_beneficiary_turn_id_ = intended_beneficiary->CurrentTurnId();
    }
  } catch (...) {
    for (const auto& entry : plan.requests) {
      entry.request->RollbackPrefixAdoption();
    }
    throw;
  }
  return result;
}

bool DynamicBatchScheduler::HasPendingRequests() const {
  for (auto& request : requests_pool_) {
    if (IsExecutable(request->status_)) {
      return true;
    }
  }
  return false;
}

std::unique_ptr<Scheduler> Scheduler::Create(std::shared_ptr<Model> model, std::shared_ptr<CacheManager> cache_manager) {
  return Create(model, cache_manager, ResolveEnginePreemptionOptions(*model->config_));
}

std::unique_ptr<Scheduler> Scheduler::Create(std::shared_ptr<Model> model, std::shared_ptr<CacheManager> cache_manager,
                                             const EnginePreemptionOptions& preemption) {
  if (cache_manager->SupportsDynamicBatching()) {
    return std::make_unique<DynamicBatchScheduler>(model, cache_manager, preemption);
  }
  if (preemption.Enabled()) {
    throw std::runtime_error("Recompute preemption requires a dynamic paged scheduler.");
  }
  if (cache_manager->SupportsContinuousMultiSlotDecoding()) {
    return std::make_unique<FixedSlotScheduler>(model, cache_manager);
  }

  return std::make_unique<StaticBatchScheduler>(model, cache_manager);
}

}  // namespace Generators
