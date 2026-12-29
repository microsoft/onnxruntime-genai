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
    : Scheduler{model}, model_{model}, cache_manager_{cache_manager} {
  const auto& dflash2 = model_->config_->model.dflash2;
  std::tie(max_drafting_requests_, max_verify_rows_) =
      Dflash2ConcurrencyLimits(dflash2.max_drafting_requests, dflash2.max_verify_rows);
  if (dflash2.shared_tree_budget) {
    shared_tree_rows_.push_back(static_cast<size_t>(max_verify_rows_));
    for (const int rows : dflash2.verify_row_choices) {
      if (rows < max_verify_rows_) shared_tree_rows_.push_back(static_cast<size_t>(rows));
    }
  }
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

StepPlanningResult DynamicBatchScheduler::PlanStep(StepPlan& plan) {
  plan.requests.clear();
  plan.scheduled_request_limit = 0;
  plan.token_count = 0;
  plan.proposed_block_table_columns = 0;
  plan.fixed_state = {};
  plan.graph_capture_eligible = false;
  plan.shared_rows = 0;
  plan.max_shared_rows_per_request = 0;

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
  const size_t max_draft_token_count = cache_manager_->MaxDraftTokensPerStep();
  const size_t max_tree_draft_token_count = cache_manager_->MaxDraftTreeTokensPerStep();
  std::shared_ptr<Request> preparation_request;
  std::shared_ptr<MediaItem> preparation_item;
  StepPlanningResult deferred_preparation;

  // Within a step, an admission stamps before a share of spare tokens, so a row admitted now waits
  // ahead of one served now and behind one served earlier.
  const uint64_t admitted_stamp = 2 * ++chunk_service_clock_;
  const uint64_t served_stamp = admitted_stamp + 1;
  const auto add_candidate = [&candidates, cache_query_token_cap, max_draft_token_count, max_tree_draft_token_count,
                              admitted_stamp, &preparation_request, &preparation_item,
                              &deferred_preparation, &plan, this](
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
  if (candidates.empty() && preparation_item) return prepare_media();
  if (candidates.empty() && deferred_preparation.outcome.kind != StepOutcomeKind::NoWork)
    return deferred_preparation;

  std::vector<DecodeFirstBudgetCandidate> budget_candidates;
  budget_candidates.reserve(candidates.size());
  for (const auto& candidate : candidates)
    budget_candidates.push_back(candidate.budget);
  const auto order = DecodeFirstCandidateOrder(budget_candidates);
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

  auto result = cache_manager_->PlanStepResources(plan);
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
  if (!shared_tree_rows_.empty() && decoding_requests > 1 && draft_cap != 0) {
    // Requests that share the rows hold trees of different sizes, so their sum is bounded. The largest ones give up nodes.
    size_t rows = decoding_requests;
    for (const auto& candidate : selected_candidates) rows += candidate.decode_extra_token_count;
    for (; rows > static_cast<size_t>(max_verify_rows_); --rows) {
      --std::max_element(selected_candidates.begin(), selected_candidates.end(), [](const auto& a, const auto& b) {
          return a.decode_extra_token_count < b.decode_extra_token_count;
        })->decode_extra_token_count;
    }
  } else {
    for (auto& candidate : selected_candidates) {
      candidate.decode_extra_token_count = std::min(candidate.decode_extra_token_count, draft_cap);
    }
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
  // Requests that share one tree budget contribute differing numbers of tokens, always with the same total. The operators read
  // each request's share from the sequence length inputs, so one graph serves every distribution of these rows.
  if (std::find(shared_tree_rows_.begin(), shared_tree_rows_.end(), plan.token_count) != shared_tree_rows_.end() &&
      plan.requests.size() > 1 &&
      plan.token_count > plan.requests.size() &&
      std::none_of(plan.requests.begin(), plan.requests.end(), [](const RequestStepPlan& entry) {
        return entry.is_prefill || entry.ReadsSeveralCommittedTokens();
      })) {
    plan.shared_rows = plan.token_count;
    plan.max_shared_rows_per_request =
        std::min(plan.token_count - plan.requests.size() + 1, cache_manager_->MaxDraftTreeTokensPerStep() + 1);
    plan.graph_capture_eligible = true;
  }
  try {
    for (const auto& entry : plan.requests) {
      if (entry.prefix_match) {
        entry.request->StagePrefixAdoption(entry.prefix_match->token_count);
      }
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
  if (cache_manager->SupportsDynamicBatching()) {
    return std::make_unique<DynamicBatchScheduler>(model, cache_manager);
  }
  if (cache_manager->SupportsContinuousMultiSlotDecoding()) {
    return std::make_unique<FixedSlotScheduler>(model, cache_manager);
  }

  return std::make_unique<StaticBatchScheduler>(model, cache_manager);
}

}  // namespace Generators
