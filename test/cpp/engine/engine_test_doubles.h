// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <algorithm>
#include <array>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "generator/generators.h"
#include "search.h"
#include "engine/cache_manager.h"
#include "engine/model_executor.h"
#include "engine/scheduler.h"
#include "engine/engine.h"
#include "engine/decoders/decoder.h"
#include "models/utils.h"

namespace Generators {
namespace test {

// A single ordered log the recording doubles append to, so a test can assert the sequence of
// collaborator calls the engine and scheduler make within a run (for example that a batch is
// allocated before it is decoded). Shared by the cache manager and executor doubles.
struct CallTrace {
  std::vector<std::string> entries;

  void Record(std::string entry) { entries.push_back(std::move(entry)); }
};

// An in-memory CacheManager double. It keeps deterministic allocation accounting (so a real
// scheduler drives it correctly) while recording every call the scheduler makes. Capacity and the
// CanAllocate verdict are scriptable so admission and backpressure can be exercised without a real
// paged cache or GPU.
struct RecordingCacheManager : CacheManager {
  RecordingCacheManager(std::shared_ptr<Model> model, size_t capacity,
                        std::shared_ptr<CallTrace> trace = nullptr,
                        bool supports_dynamic_batching = true)
      : CacheManager(std::move(model)),
        capacity_{capacity},
        trace_{std::move(trace)},
        supports_dynamic_batching_{supports_dynamic_batching} {}

  bool CanAllocate(const std::vector<std::shared_ptr<Request>>& requests) const override {
    can_allocate_calls++;
    if (trace_) trace_->Record("CanAllocate");
    if (!can_allocate_verdict_) return false;
    return allocated_.size() + requests.size() <= capacity_;
  }

  void Allocate(const std::vector<std::shared_ptr<Request>>& requests) override {
    allocate_calls++;
    if (trace_) trace_->Record("Allocate");
    for (const auto& request : requests) {
      if (std::find(allocated_.begin(), allocated_.end(), request) == allocated_.end())
        allocated_.push_back(request);
    }
  }

  void Step() override {
    step_calls++;
    if (trace_) trace_->Record("Step");
  }

  void Deallocate(std::vector<std::shared_ptr<Request>>& requests) override {
    deallocate_calls++;
    if (trace_) trace_->Record("Deallocate");
    if (std::exchange(throw_deallocate_failure_, false)) {
      throw std::bad_alloc{};
    }
    if (std::exchange(throw_deallocate_invariant_failure_, false)) {
      throw std::logic_error("Injected cache ownership invariant failure.");
    }
    for (const auto& request : requests) {
      allocated_.erase(std::remove(allocated_.begin(), allocated_.end(), request), allocated_.end());
    }
  }

  void ValidateRewind(
      const std::shared_ptr<Request>& request) const override {
    if (!supports_dynamic_batching_ && IsResident(request) &&
        allocated_.size() != 1) {
      throw std::runtime_error(
          "Static Engine Request rewind requires exactly one resident Request.");
    }
  }

  void ReleaseForRewind(
      const std::shared_ptr<Request>& request) override {
    ValidateRewind(request);
    if (!IsResident(request)) {
      return;
    }
    std::vector<std::shared_ptr<Request>> requests{request};
    Deallocate(requests);
  }

  void DetachRequestForTeardown(
      const std::shared_ptr<Request>& request) noexcept override {
    deallocate_calls++;
    if (trace_) trace_->Record("DetachRequestForTeardown");
    if (!supports_dynamic_batching_ && IsResident(request)) {
      allocated_.clear();
      return;
    }
    allocated_.erase(
        std::remove(allocated_.begin(), allocated_.end(), request),
        allocated_.end());
  }

  bool SupportsDynamicBatching() const override {
    return supports_dynamic_batching_;
  }

  size_t MaxBatchSize() const override { return capacity_; }

  size_t MaxQueryTokensPerRequest() const override { return max_query_tokens_per_request_; }

  size_t MaxDraftTokensPerStep() const override { return max_draft_tokens_per_step_; }
  size_t MaxDraftTreeTokensPerStep() const override {
    return max_tree_draft_tokens_per_step_.value_or(max_draft_tokens_per_step_);
  }

  bool PrefixCachingEnabled() const override {
    return model_->config_->engine.dynamic_batching &&
           model_->config_->engine.dynamic_batching->prefix_caching.value_or(true);
  }

  std::vector<std::shared_ptr<Request>> AllocatedRequests() const override { return allocated_; }

  bool IsResident(const std::shared_ptr<Request>& request) const override {
    return std::find(allocated_.begin(), allocated_.end(), request) != allocated_.end();
  }

  size_t ResidentRequestCount() const override { return allocated_.size(); }

  StepPlanningResult PlanStepResources(StepPlan& plan) const override {
    plan_step_resources_calls++;
    if (always_throw_planning_bad_alloc_ ||
        std::exchange(throw_planning_bad_alloc_, false)) {
      throw std::bad_alloc{};
    }
    if (std::exchange(throw_planning_consistency_, false)) {
      throw StepPlanningConsistencyError{
          "Injected planning consistency failure."};
    }
    const size_t request_limit =
        std::exchange(overselect_planning_once_, false)
            ? capacity_
        : plan.scheduled_request_limit == 0
            ? capacity_
            : plan.scheduled_request_limit;
    size_t selected_requests = 0;
    size_t selected_new_requests = 0;
    bool capacity_deferred = false;
    const bool defer_drafted =
        std::any_of(plan.requests.begin(), plan.requests.end(),
                    [](const RequestStepPlan& entry) { return entry.draft_token_count != 0; }) &&
        std::exchange(defer_drafted_requests_once_, false);
    const void* unserviceable_request_id = nullptr;
    std::vector<const void*> request_ids;
    request_ids.reserve(plan.requests.size());
    for (size_t i = 0; i < plan.requests.size(); ++i) {
      const auto& entry = plan.requests[i];
      if (std::find(request_ids.begin(), request_ids.end(), entry.request_id) != request_ids.end()) {
        throw std::runtime_error("Recording cache received a duplicate request.");
      }
      request_ids.push_back(entry.request_id);

      const bool resident =
          std::find(allocated_.begin(), allocated_.end(), entry.request) != allocated_.end();
      if (entry.newly_admitted == resident) {
        throw std::runtime_error("Recording cache received invalid request membership.");
      }
      if (entry.request_id == unserviceable_request_id_) {
        unserviceable_request_id = unserviceable_request_id_;
        continue;
      }
      if (entry.request_id == capacity_deferred_request_id_ ||
          (defer_drafted && entry.draft_token_count != 0) ||
          selected_requests >= request_limit ||
          (entry.newly_admitted &&
           (!can_allocate_verdict_ ||
            allocated_.size() + selected_new_requests >= capacity_))) {
        capacity_deferred = true;
        continue;
      }
      const bool newly_admitted = entry.newly_admitted;
      if (selected_requests != i) {
        plan.requests[selected_requests] = std::move(plan.requests[i]);
      }
      ++selected_requests;
      if (newly_admitted) {
        ++selected_new_requests;
      }
    }
    plan.requests.resize(selected_requests);

    if (!plan.requests.empty()) {
      if (scripted_fixed_plan_) {
        plan.fixed_state = *scripted_fixed_plan_;
      }
      return StepPlanningResult{
          true,
          capacity_deferred,
          unserviceable_request_id,
          {StepOutcomeKind::Committed, plan.transaction_id, nullptr},
      };
    }
    if (unserviceable_request_id) {
      return StepPlanningResult{
          false,
          capacity_deferred,
          unserviceable_request_id,
          {StepOutcomeKind::UnserviceableRequest,
           plan.transaction_id,
           unserviceable_request_id},
      };
    }
    return StepPlanningResult{
        false,
        capacity_deferred,
        nullptr,
        {capacity_deferred ? StepOutcomeKind::CapacityDeferred : StepOutcomeKind::NoWork,
         plan.transaction_id,
         nullptr},
    };
  }

  std::unique_ptr<CacheStepReservation> ReserveStep(const StepPlan& plan) override {
    reserve_calls++;
    struct Reservation final : CacheStepReservation {
      Reservation(RecordingCacheManager& cache, const StepPlan& plan)
          : cache_{cache} {
        for (const auto& entry : plan.requests) {
          if (entry.newly_admitted) {
            newly_admitted_.push_back(entry.request);
          }
        }
        // Replay any scripted fixed-state slots so a test can force the Engine's plan/reservation
        // consistency guard to fire without a real fixed-state pool.
        fixed_state_slots_ = cache.scripted_fixed_slots_;
        fixed_state_bindings_ = cache.scripted_fixed_bindings_;
        fixed_state_staging_bytes_ = cache.scripted_fixed_staging_bytes_;
        fixed_state_new_slot_count_ =
            cache.scripted_fixed_new_slot_count_;
        throw_prepare_ =
            std::exchange(cache.throw_prepare_failure_, false);
        throw_release_ =
            std::exchange(cache.throw_release_failure_, false);
      }

      std::span<const FixedStateSlotHandle> FixedStateSlots() const override {
        return fixed_state_slots_;
      }

      std::span<const FixedStateBinding> FixedStateBindings() const override {
        return fixed_state_bindings_;
      }

      size_t FixedStateStagingBytes() const override {
        return fixed_state_staging_bytes_;
      }

      size_t FixedStateNewSlotCount() const override {
        return fixed_state_new_slot_count_;
      }

      void PrepareCommit() override {
        if (throw_prepare_) {
          throw std::runtime_error(
              "Injected cache transaction preparation failure.");
        }
      }

      void CommitPrefix(size_t row, const void* request_id,
                        size_t step_tokens, size_t kept_tokens) override {
        if (committed_) {
          throw std::logic_error("Recording cache reservation is already committed.");
        }
        cache_.prefix_commits.push_back({row, request_id, step_tokens, kept_tokens});
      }

      void CommitTreePath(size_t row, const void* request_id,
                          size_t past_slots, size_t step_tokens,
                          std::span<const int32_t> accepted_nodes,
                          Tensor* /*aux_hidden_states*/,
                          size_t /*aux_packed_offset*/) override {
        if (committed_) {
          throw std::logic_error("Recording cache reservation is already committed.");
        }
        cache_.tree_commits.push_back(
            {row, request_id, past_slots, step_tokens,
             std::vector<int32_t>(accepted_nodes.begin(), accepted_nodes.end())});
      }

      void Commit() override {
        if (committed_) {
          throw std::logic_error("Recording cache reservation can only commit once.");
        }
        cache_.Allocate(newly_admitted_);
        cache_.reservation_commit_calls++;
        committed_ = true;
      }

      void Release() override {
        if (committed_) {
          throw std::logic_error("Cannot release a committed recording cache reservation.");
        }
        if (throw_release_) {
          throw std::runtime_error(
              "Injected cache transaction release failure.");
        }
        cache_.reservation_release_calls++;
        released_ = true;
      }

      RecordingCacheManager& cache_;
      std::vector<std::shared_ptr<Request>> newly_admitted_;
      std::vector<FixedStateSlotHandle> fixed_state_slots_;
      std::vector<FixedStateBinding> fixed_state_bindings_;
      size_t fixed_state_staging_bytes_{};
      size_t fixed_state_new_slot_count_{};
      bool throw_prepare_{};
      bool throw_release_{};
      bool committed_{};
      bool released_{};
    };

    size_t newly_admitted = 0;
    for (const auto& entry : plan.requests) {
      newly_admitted += entry.newly_admitted ? 1 : 0;
    }
    reserved_new_request_counts.push_back(newly_admitted);
    return std::make_unique<Reservation>(*this, plan);
  }

  void SealCommittedBlocks(const StepPlan&) override {
    if (std::exchange(throw_seal_bad_alloc_, false)) {
      throw std::bad_alloc{};
    }
    if (std::exchange(throw_seal_invariant_failure_, false)) {
      throw std::logic_error("Injected prefix publication invariant failure.");
    }
  }

  void RecordPrefixPublicationRefusal() noexcept override {
    ++prefix_metrics_.publication_refusals;
  }

  const PrefixCacheMetrics* PrefixMetrics() const override {
    return &prefix_metrics_;
  }

  // Scriptable knobs.
  void SetCanAllocate(bool verdict) { can_allocate_verdict_ = verdict; }
  void SetUnserviceableRequest(const std::shared_ptr<Request>& request) {
    unserviceable_request_id_ = request.get();
  }
  void SetCapacityDeferredRequest(const std::shared_ptr<Request>& request) {
    capacity_deferred_request_id_ = request.get();
  }
  void SetMaxQueryTokensPerRequest(size_t token_count) {
    max_query_tokens_per_request_ = token_count;
  }
  void SetMaxDraftTokensPerStep(size_t token_count) {
    max_draft_tokens_per_step_ = token_count;
  }
  void SetMaxDraftTreeTokensPerStep(size_t token_count) {
    max_tree_draft_tokens_per_step_ = token_count;
  }
  void SetFixedStateBindings(std::vector<FixedStateBinding> bindings) {
    scripted_fixed_bindings_ = std::move(bindings);
  }
  void ThrowPlanningBadAllocOnce() { throw_planning_bad_alloc_ = true; }
  void ThrowPlanningBadAllocAlways() { always_throw_planning_bad_alloc_ = true; }
  void ThrowPlanningConsistencyOnce() {
    throw_planning_consistency_ = true;
  }
  void OverselectPlanningOnce() {
    overselect_planning_once_ = true;
  }
  // The next planning pass that carries drafts defers every row that has them, as a paged cache
  // short of blocks for the drafts would.
  void DeferDraftedRequestsOnce() { defer_drafted_requests_once_ = true; }
  void ThrowPrepareFailureOnce() { throw_prepare_failure_ = true; }
  void ThrowDeallocateFailureOnce() { throw_deallocate_failure_ = true; }
  void ThrowDeallocateInvariantFailureOnce() {
    throw_deallocate_invariant_failure_ = true;
  }
  void ThrowReleaseFailureOnce() { throw_release_failure_ = true; }
  void ThrowSealBadAllocOnce() { throw_seal_bad_alloc_ = true; }
  void ThrowSealInvariantFailureOnce() {
    throw_seal_invariant_failure_ = true;
  }
  // Forces the composite plan/reservation consistency guard in Engine::StepDynamic. PlanStepResources
  // publishes `plan`, and every reservation reports slots, new-slot count, and staging bytes, so a
  // test can make the planned resources disagree with the reservation the Engine actually receives.
  void ScriptFixedStateMismatch(FixedStateResourcePlan plan,
                                std::vector<FixedStateSlotHandle> slots,
                                size_t staging_bytes,
                                std::optional<size_t> reservation_new_slot_count =
                                    std::nullopt) {
    scripted_fixed_new_slot_count_ =
        reservation_new_slot_count.value_or(plan.new_slot_count);
    scripted_fixed_plan_ = plan;
    scripted_fixed_slots_ = std::move(slots);
    scripted_fixed_staging_bytes_ = staging_bytes;
  }
  size_t AllocatedCount() const { return allocated_.size(); }

  struct PrefixCommit {
    size_t row{};
    const void* request_id{};
    size_t step_tokens{};
    size_t kept_tokens{};
  };
  std::vector<PrefixCommit> prefix_commits;

  struct TreeCommit {
    size_t row{};
    const void* request_id{};
    size_t past_slots{};
    size_t step_tokens{};
    std::vector<int32_t> accepted_nodes;
  };
  std::vector<TreeCommit> tree_commits;

  // Recorded call counts.
  mutable int can_allocate_calls{0};
  mutable int plan_step_resources_calls{0};
  int allocate_calls{0};
  int deallocate_calls{0};
  int step_calls{0};
  int reserve_calls{0};
  int reservation_commit_calls{0};
  int reservation_release_calls{0};
  std::vector<size_t> reserved_new_request_counts;

 private:
  size_t capacity_;
  size_t max_query_tokens_per_request_{};
  size_t max_draft_tokens_per_step_{};
  std::optional<size_t> max_tree_draft_tokens_per_step_;
  mutable bool throw_planning_bad_alloc_{};
  mutable bool always_throw_planning_bad_alloc_{};
  mutable bool throw_planning_consistency_{};
  mutable bool overselect_planning_once_{};
  mutable bool defer_drafted_requests_once_{};
  bool throw_prepare_failure_{};
  bool throw_deallocate_failure_{};
  bool throw_deallocate_invariant_failure_{};
  bool throw_release_failure_{};
  bool throw_seal_bad_alloc_{};
  bool throw_seal_invariant_failure_{};
  PrefixCacheMetrics prefix_metrics_;
  std::shared_ptr<CallTrace> trace_;
  bool can_allocate_verdict_{true};
  const void* unserviceable_request_id_{};
  const void* capacity_deferred_request_id_{};
  bool supports_dynamic_batching_{true};
  std::vector<std::shared_ptr<Request>> allocated_;
  std::optional<FixedStateResourcePlan> scripted_fixed_plan_;
  std::vector<FixedStateSlotHandle> scripted_fixed_slots_;
  std::vector<FixedStateBinding> scripted_fixed_bindings_;
  size_t scripted_fixed_staging_bytes_{};
  size_t scripted_fixed_new_slot_count_{};
};

// A DecoderIO that fabricates logits instead of running the model: for each scheduled request it
// returns a vocab-sized logits row whose maximum is at `forced_token`, so the request's real greedy
// search deterministically selects that token. Using the model's end-of-stream token drives requests
// to completion in one run. A speculative run needs one row per draft in addition to the
// request's ordinary row; `row_tokens` scripts the argmax of every row in packed order.
struct ScriptedDecoderIO : DecoderIO {
  ScriptedDecoderIO(std::shared_ptr<Model> model, ScheduledRequests& scheduled_requests,
                    std::shared_ptr<CacheManager> cache_manager, int32_t forced_token,
                    bool fail_process_logits = false,
                    const StepPlan* plan = nullptr,
                    std::span<const int32_t> row_tokens = {},
                    std::span<const int32_t> sampling_candidate_tokens = {},
                    std::span<const std::vector<float>> verify_row_logits = {},
                    int64_t hidden_size = 0,
                    ONNXTensorElementDataType hidden_type = Ort::TypeToTensorType<float>,
                    bool expose_cpu_fp16_logits = false,
                    int* process_logits_counter = nullptr)
      : DecoderIO(model, scheduled_requests, cache_manager),
        vocab_size_{static_cast<int64_t>(model->config_->model.vocab_size)},
        fail_process_logits_{fail_process_logits},
        expose_cpu_fp16_logits_{expose_cpu_fp16_logits},
        process_logits_counter_{process_logits_counter} {
    if (forced_token < 0 || forced_token >= vocab_size_) {
      throw std::runtime_error("ScriptedDecoderIO: forced_token out of vocabulary range");
    }
    size_t rows = scheduled_requests.size();
    if (plan) {
      for (const auto& entry : plan->requests) {
        rows += entry.draft_token_count;
      }
    }
    if (!row_tokens.empty() && row_tokens.size() != rows) {
      throw std::runtime_error("ScriptedDecoderIO: row token script does not cover every row.");
    }
    const int scripted_modes = static_cast<int>(!row_tokens.empty()) +
                               static_cast<int>(!sampling_candidate_tokens.empty()) +
                               static_cast<int>(!verify_row_logits.empty());
    if (scripted_modes > 1) {
      throw std::runtime_error("ScriptedDecoderIO: logits scripts are mutually exclusive.");
    }
    if (!verify_row_logits.empty() && verify_row_logits.size() != rows) {
      throw std::runtime_error("ScriptedDecoderIO: logits script does not cover every row.");
    }
    row_count_ = rows;
    logits_ = std::make_unique<Tensor>(model->p_device_inputs_, Ort::TypeToTensorType<float>);
    const std::array<int64_t, 2> shape{static_cast<int64_t>(rows), vocab_size_};
    logits_->CreateTensor(shape);
    auto device_span = logits_->GetDeviceSpan<float>();
    auto cpu_span = device_span.CpuSpan();
    std::fill(cpu_span.begin(), cpu_span.end(), 0.0f);
    for (size_t row = 0; row < rows; ++row) {
      if (!verify_row_logits.empty()) {
        const auto& scripted_logits = verify_row_logits[row];
        if (scripted_logits.size() != static_cast<size_t>(vocab_size_)) {
          throw std::runtime_error("ScriptedDecoderIO: logits row has the wrong vocabulary size.");
        }
        const size_t offset = row * static_cast<size_t>(vocab_size_);
        std::copy(scripted_logits.begin(), scripted_logits.end(), cpu_span.begin() + offset);
        continue;
      }
      if (!sampling_candidate_tokens.empty()) {
        for (const int32_t token : sampling_candidate_tokens) {
          if (token < 0 || token >= vocab_size_) {
            throw std::runtime_error("ScriptedDecoderIO: sampling candidate out of vocabulary range");
          }
          cpu_span[static_cast<int64_t>(row) * vocab_size_ + token] = 100.0f;
        }
        continue;
      }
      const int32_t token = row_tokens.empty() ? forced_token : row_tokens[row];
      if (token < 0 || token >= vocab_size_) {
        throw std::runtime_error("ScriptedDecoderIO: scripted row token out of vocabulary range");
      }
      cpu_span[static_cast<int64_t>(row) * vocab_size_ + token] = 100.0f;
    }
    device_span.CopyCpuToDevice();
    if (expose_cpu_fp16_logits_) {
      fp16_logits_.resize(rows * static_cast<size_t>(vocab_size_));
      ConvertFloat32ToFloat16(cpu_span.data(), fp16_logits_.data(), fp16_logits_.size());
    }

    if (hidden_size > 0) {
      hidden_states_ = std::make_unique<Tensor>(model->p_device_inputs_, hidden_type);
      const size_t hidden_rows = plan ? plan->token_count : scheduled_requests.size();
      const std::array<int64_t, 2> hidden_shape{
          static_cast<int64_t>(hidden_rows), hidden_size};
      hidden_states_->CreateTensor(hidden_shape);
      hidden_states_->GetByteSpan().Zero();
    }
  }

  std::vector<DeviceSpan<float>> ProcessLogits() override {
    if (process_logits_counter_ != nullptr) {
      ++(*process_logits_counter_);
    }
    if (fail_process_logits_) {
      throw std::runtime_error("Injected post-processing failure.");
    }
    std::vector<DeviceSpan<float>> rows;
    auto all = logits_->GetDeviceSpan<float>();
    for (size_t i = 0; i < row_count_; ++i) {
      rows.push_back(all.subspan(i * vocab_size_, vocab_size_));
    }
    return rows;
  }

  bool TryGetCpuFp16LogitsRows(std::vector<std::span<const uint16_t>>& rows) const override {
    if (!expose_cpu_fp16_logits_ || fail_process_logits_) {
      return false;
    }
    rows.clear();
    rows.reserve(row_count_);
    const auto width = static_cast<size_t>(vocab_size_);
    for (size_t i = 0; i < row_count_; ++i) {
      rows.emplace_back(fp16_logits_.data() + i * width, width);
    }
    return true;
  }

  Tensor* HiddenStates() const override { return hidden_states_.get(); }

 private:
  int64_t vocab_size_;
  size_t row_count_{};
  bool fail_process_logits_{};
  bool expose_cpu_fp16_logits_{};
  int* process_logits_counter_{};
  std::vector<uint16_t> fp16_logits_;
  std::unique_ptr<Tensor> hidden_states_;
};

enum class ScriptedExecutionFailure {
  None,
  RetryableBeforeExecution,
  RetryableDuringExecution,
  CapacityExceeded,
  Fatal,
  PostProcessing,
};

// A ModelExecutor double that records how many batches it is asked to decode (and how large each
// was) without running the model, then attaches scripted logits so the batch can sample its next
// tokens. This isolates the engine's schedule/decode call sequence from real inference.
struct RecordingModelExecutor : ModelExecutor {
  RecordingModelExecutor(std::shared_ptr<Model> model, std::shared_ptr<CacheManager> cache_manager,
                         int32_t forced_token, std::shared_ptr<CallTrace> trace = nullptr)
      : model_{std::move(model)},
        cache_manager_{std::move(cache_manager)},
        forced_token_{forced_token},
        trace_{std::move(trace)} {}

  void Decode(ScheduledRequests& scheduled_requests,
              ExecutionContext& context) override {
    decode_calls++;
    decoded_batch_sizes.push_back(scheduled_requests.size());
    if (context.plan) {
      decoded_token_counts.push_back(context.plan->token_count);
      std::vector<const void*> request_ids;
      request_ids.reserve(context.plan->requests.size());
      for (const auto& entry : context.plan->requests)
        request_ids.push_back(entry.request_id);
      decoded_request_ids.push_back(std::move(request_ids));
      std::vector<int64_t> sequence_lengths;
      sequence_lengths.reserve(context.plan->requests.size());
      for (const auto& entry : context.plan->requests)
        sequence_lengths.push_back(entry.sequence_length_before);
      decoded_sequence_lengths_before.push_back(std::move(sequence_lengths));
    }
    used_device_input_ids.push_back(!context.input_ids.empty());
    if (trace_) trace_->Record("Decode");
    const auto failure = std::exchange(next_failure_, ScriptedExecutionFailure::None);
    if (failure == ScriptedExecutionFailure::RetryableBeforeExecution) {
      throw ModelExecutionError{ExecutionFailureKind::RetryableAbort,
                                "Injected retryable execution failure."};
    }
    // Executes after the pre-execution failure hook but before any in-execution or post-processing
    // failure, so a test can inspect the reserved fixed-state bindings/slots and write staged
    // outputs for the row order the Engine actually scheduled.
    if (on_execute_) {
      on_execute_(context);
    }
    if (failure == ScriptedExecutionFailure::RetryableDuringExecution) {
      throw ModelExecutionError{ExecutionFailureKind::RetryableAbort,
                                "Injected retryable in-execution failure."};
    }
    if (failure == ScriptedExecutionFailure::CapacityExceeded) {
      throw ModelExecutionError{ExecutionFailureKind::CapacityExceeded,
                                "Injected execution capacity failure."};
    }
    if (failure == ScriptedExecutionFailure::Fatal) {
      throw std::runtime_error("Injected fatal execution failure.");
    }
    scheduled_requests.AddDecoderState(
        std::make_unique<ScriptedDecoderIO>(
            model_, scheduled_requests, cache_manager_, forced_token_,
            failure == ScriptedExecutionFailure::PostProcessing,
            context.plan, verify_row_tokens_, sampling_candidate_tokens_,
            verify_row_logits_, hidden_size_, hidden_type_,
            expose_cpu_fp16_logits_, &process_logits_calls));
    static_cast<void>(context);
  }

  void SetNextFailure(ScriptedExecutionFailure failure) { next_failure_ = failure; }
  void SetForcedToken(int32_t token) { forced_token_ = token; }
  void SetExecutionCallback(std::function<void(ExecutionContext&)> callback) {
    on_execute_ = std::move(callback);
  }
  void SetVerifyRowTokens(std::vector<int32_t> tokens) {
    verify_row_tokens_ = std::move(tokens);
  }
  void SetSamplingCandidateTokens(std::vector<int32_t> tokens) {
    sampling_candidate_tokens_ = std::move(tokens);
  }
  void SetVerifyRowLogits(std::vector<std::vector<float>> logits) {
    verify_row_logits_ = std::move(logits);
  }
  void EnableCpuFp16Logits(bool enable) { expose_cpu_fp16_logits_ = enable; }
  bool SupportsDraftVerification() const override {
    return supports_draft_verification_;
  }
  // The recording executor fabricates verify rows, so it accepts trees whenever it verifies drafts.
  bool SupportsDraftTreeVerification() const override {
    return supports_draft_verification_;
  }
  void SetSupportsDraftVerification(bool supported) {
    supports_draft_verification_ = supported;
  }
  void EnableHiddenStatesOutput(
      int64_t hidden_size,
      ONNXTensorElementDataType hidden_type = Ort::TypeToTensorType<float>) {
    hidden_size_ = hidden_size;
    hidden_type_ = hidden_type;
  }

  int decode_calls{0};
  int process_logits_calls{0};
  std::vector<size_t> decoded_batch_sizes;
  std::vector<size_t> decoded_token_counts;
  std::vector<std::vector<const void*>> decoded_request_ids;
  std::vector<std::vector<int64_t>> decoded_sequence_lengths_before;
  std::vector<bool> used_device_input_ids;

 private:
  std::shared_ptr<Model> model_;
  std::shared_ptr<CacheManager> cache_manager_;
  int32_t forced_token_;
  std::shared_ptr<CallTrace> trace_;
  ScriptedExecutionFailure next_failure_{ScriptedExecutionFailure::None};
  std::function<void(ExecutionContext&)> on_execute_;
  std::vector<int32_t> verify_row_tokens_;
  std::vector<int32_t> sampling_candidate_tokens_;
  std::vector<std::vector<float>> verify_row_logits_;
  bool supports_draft_verification_{true};
  bool expose_cpu_fp16_logits_{false};
  int64_t hidden_size_{};
  ONNXTensorElementDataType hidden_type_{Ort::TypeToTensorType<float>};
};

// Exercises CUDA's shared next-token-slot lifetime with real CPU EOS/search semantics: like
// GreedySearch_Cuda, every token this search selects or commits is written into its bound slot.
class SharedSlotSearch final : public GreedySearch_Cpu {
 public:
  SharedSlotSearch(const GeneratorParams& params, bool reports_batched_sampling)
      : GreedySearch_Cpu{params}, reports_batched_sampling_{reports_batched_sampling} {}
  bool BindNextTokensSlot(DeviceSpan<int32_t> slot) override {
    if (params_->BatchBeamSize() != 1 || slot.size() != 1)
      return false;
    next_tokens_ptr_ = slot;
    next_tokens_ = cpu_span<int32_t>(slot.Span());
    return true;
  }
  bool SupportsBatchedSampling() const override { return reports_batched_sampling_; }

 private:
  bool reports_batched_sampling_;
};

class SharedSlotDevice final : public DeviceInterface {
 public:
  explicit SharedSlotDevice(DeviceInterface& inner, bool reports_batched_sampling = false)
      : inner_{inner}, reports_batched_sampling_{reports_batched_sampling} {}
  DeviceType GetType() const override { return inner_.GetType(); }
  void InitOrt(const OrtApi& api, Ort::Allocator& allocator) override {
    inner_.InitOrt(api, allocator);
  }
  Ort::Allocator& GetAllocator() override { return inner_.GetAllocator(); }
  std::unique_ptr<OrtMemoryInfo> GetMemoryInfo() const override {
    return inner_.GetMemoryInfo();
  }
  std::string GetExecutionProviderName() const override {
    return inner_.GetExecutionProviderName();
  }
  std::shared_ptr<DeviceBuffer> AllocateBase(size_t size) override {
    return inner_.AllocateBase(size);
  }
  std::shared_ptr<DeviceBuffer> WrapMemoryBase(void* memory, size_t size) override {
    return inner_.WrapMemoryBase(memory, size);
  }
  std::unique_ptr<Search> CreateGreedy(const GeneratorParams& params) override {
    return std::make_unique<SharedSlotSearch>(params, reports_batched_sampling_);
  }
  std::unique_ptr<Search> CreateBeam(const GeneratorParams& params) override {
    return inner_.CreateBeam(params);
  }
  std::unique_ptr<KeyValueCache> CreateKeyValueCache(State&) override { return {}; }
  void Synchronize() override { inner_.Synchronize(); }

 private:
  DeviceInterface& inner_;
  bool reports_batched_sampling_;
};

struct CountingCudaDeviceState {
  size_t device_to_host_copies{};
  size_t host_to_device_copies{};
  bool separate_host_mirror{};
  bool recycles_host_mirrors{};
  size_t synchronize_calls{};
  bool fail_synchronize{};
  size_t memory_queries{};
  size_t integrated_queries{};
  size_t device_id_queries{};
  size_t total_memory_bytes{};
  std::optional<size_t> free_memory_bytes;
  std::optional<DedicatedDeviceMemory> dedicated_memory;
  std::optional<bool> is_integrated{false};
  int device_id{};
  bool fail_memory_query{};
  size_t host_argmax_calls{};
  std::vector<int> argmax_rows;
};

struct CountingCudaMemory final : DeviceBuffer {
  CountingCudaMemory(size_t size, std::shared_ptr<CountingCudaDeviceState> state)
      : storage_{std::make_unique<uint8_t[]>(size)}, state_{std::move(state)} {
    size_in_bytes_ = size;
    p_cpu_ = p_device_ = storage_.get();
  }

  CountingCudaMemory(void* memory, size_t size,
                     std::shared_ptr<CountingCudaDeviceState> state)
      : state_{std::move(state)} {
    size_in_bytes_ = size;
    p_cpu_ = p_device_ = static_cast<uint8_t*>(memory);
  }

  const char* GetType() const override { return "test_cuda"; }
  void AllocateCpu() override {
    if (state_->separate_host_mirror && !host_storage_) {
      host_storage_ = std::make_unique<uint8_t[]>(size_in_bytes_);
      p_cpu_ = host_storage_.get();
    }
  }
  void CopyDeviceToCpu() override {
    ++state_->device_to_host_copies;
    AllocateCpu();
    if (host_storage_) std::memcpy(p_cpu_, p_device_, size_in_bytes_);
  }
  void CopyCpuToDevice() override {
    ++state_->host_to_device_copies;
    if (host_storage_) std::memcpy(p_device_, p_cpu_, size_in_bytes_);
  }
  void CopyFrom(size_t begin_dest, DeviceBuffer& source,
                size_t begin_source, size_t size_in_bytes) override {
    std::memmove(p_device_ + begin_dest, source.p_device_ + begin_source, size_in_bytes);
  }
  void Zero() override { std::memset(p_device_, 0, size_in_bytes_); }

 private:
  std::unique_ptr<uint8_t[]> storage_;
  std::unique_ptr<uint8_t[]> host_storage_;
  std::shared_ptr<CountingCudaDeviceState> state_;
};

struct CountingCudaDevice final : DeviceInterface {
  explicit CountingCudaDevice(DeviceType device_type = DeviceType::CUDA)
      : device_type_{device_type}, state{std::make_shared<CountingCudaDeviceState>()} {}

  DeviceType GetType() const override { return device_type_; }
  int GetDeviceId(const ProviderOptions*) override {
    ++state->device_id_queries;
    return state->device_id;
  }
  void InitOrt(const OrtApi&, Ort::Allocator&) override {}
  Ort::Allocator& GetAllocator() override {
    return GetDeviceInterface(DeviceType::CPU)->GetAllocator();
  }
  std::unique_ptr<OrtMemoryInfo> GetMemoryInfo() const override { return {}; }
  std::string GetExecutionProviderName() const override { return "test_cuda"; }
  std::shared_ptr<DeviceBuffer> AllocateBase(size_t size) override {
    return std::make_shared<CountingCudaMemory>(size, state);
  }
  std::shared_ptr<DeviceBuffer> WrapMemoryBase(void* memory, size_t size) override {
    return std::make_shared<CountingCudaMemory>(memory, size, state);
  }
  std::unique_ptr<Search> CreateGreedy(const GeneratorParams& params) override {
    return std::make_unique<GreedySearch_Cpu>(params);
  }
  std::unique_ptr<Search> CreateBeam(const GeneratorParams& params) override {
    return std::make_unique<BeamSearch_Cpu>(params);
  }
  std::unique_ptr<KeyValueCache> CreateKeyValueCache(State&) override { return {}; }
  void Synchronize() override {
    ++state->synchronize_calls;
    if (state->fail_synchronize) {
      throw std::runtime_error("test device synchronization failed");
    }
  }
  bool RecyclesHostMirrorsAfterUpload(size_t) const override { return state->recycles_host_mirrors; }
  void GetAvailableMemory(size_t& free_bytes, size_t& total_bytes) override {
    ++state->memory_queries;
    if (state->fail_memory_query) {
      throw std::runtime_error("test device memory query failed");
    }
    free_bytes = state->free_memory_bytes.value_or(state->total_memory_bytes);
    total_bytes = state->total_memory_bytes;
  }
  std::optional<DedicatedDeviceMemory> GetDedicatedMemoryInfo() noexcept override { return state->dedicated_memory; }
  std::optional<bool> GetIsIntegrated(std::string& error) override {
    ++state->integrated_queries;
    if (!state->is_integrated) {
      error = "test integrated-device query failed";
    }
    return state->is_integrated;
  }

  bool ArgMax(const void*, ONNXTensorElementDataType, int, int, int32_t*) override {
    ++state->host_argmax_calls;
    return false;
  }

  bool ArgMaxDevice(const void* logits, ONNXTensorElementDataType logits_type,
                    int num_rows, int vocab_size,
                    DeviceSpan<int32_t> out_tokens) override {
    if (logits_type != Ort::TypeToTensorType<float> ||
        out_tokens.size() < static_cast<size_t>(num_rows)) {
      return false;
    }
    state->argmax_rows.push_back(num_rows);
    const auto* values = static_cast<const float*>(logits);
    auto output = out_tokens.Span();
    for (int row = 0; row < num_rows; ++row) {
      const auto* begin = values + static_cast<size_t>(row) * vocab_size;
      output[row] = static_cast<int32_t>(
          std::max_element(begin, begin + vocab_size) - begin);
    }
    return true;
  }

  DeviceType device_type_;
  std::shared_ptr<CountingCudaDeviceState> state;
};

// An Engine wired with the recording doubles above, together with non-owning observers of those
// doubles and the shared call trace so a test can drive Engine::Run and then inspect how the engine
// scheduled and decoded. The engine owns the doubles; the raw pointers stay valid for its lifetime.
struct DoublesEngine {
  std::shared_ptr<Engine> engine;
  RecordingCacheManager* cache;
  RecordingModelExecutor* executor;
  std::shared_ptr<CallTrace> trace;
};

// A composite Engine wired over the *real* PagedCacheManager (so a real PagedKeyValueCache and, when
// the model declares fixed groups, a real FixedStatePool are exercised) but driven by the recording
// model-executor double. The executor fabricates logits and never runs the ONNX graph, so the tests
// exercise the composite reserve/validate/prepare/publish transaction against real state pools while
// controlling execution and injecting failures. The engine owns the doubles; the raw pointers stay
// valid for its lifetime.
struct CompositeDoublesEngine {
  std::shared_ptr<Engine> engine;
  PagedCacheManager* cache;
  RecordingModelExecutor* executor;
};

struct MtpDoublesEngine {
  std::unique_ptr<CountingCudaDevice> device;
  std::shared_ptr<Engine> engine;
  RecordingCacheManager* cache;
  RecordingModelExecutor* executor;
  RecordingCacheManager* mtp_cache;
  RecordingModelExecutor* mtp_executor;
  std::shared_ptr<CountingCudaDeviceState> device_state;
};

inline DoublesEngine MakeDoublesEngine(std::shared_ptr<Model> model, size_t capacity, int32_t forced_token) {
  if (!model->config_->engine.dynamic_batching)
    model->config_->engine.dynamic_batching = Config::Engine::DynamicBatching{};
  auto trace = std::make_shared<CallTrace>();
  auto cache = std::make_shared<RecordingCacheManager>(model, capacity, trace);
  auto scheduler = Scheduler::Create(model, cache);
  auto executor = std::make_unique<RecordingModelExecutor>(model, cache, forced_token, trace);

  RecordingCacheManager* cache_observer = cache.get();
  RecordingModelExecutor* executor_observer = executor.get();

  EngineDependencies dependencies{std::move(cache), std::move(scheduler), std::move(executor)};
  auto engine = std::make_shared<Engine>(std::move(model), std::move(dependencies));

  return DoublesEngine{std::move(engine), cache_observer, executor_observer, std::move(trace)};
}

inline DoublesEngine MakeStaticDoublesEngine(std::shared_ptr<Model> model, size_t capacity,
                                             int32_t forced_token) {
  auto trace = std::make_shared<CallTrace>();
  auto cache = std::make_shared<RecordingCacheManager>(model, capacity, trace,
                                                       /*supports_dynamic_batching=*/false);
  auto scheduler = Scheduler::Create(model, cache);
  auto executor = std::make_unique<RecordingModelExecutor>(model, cache, forced_token, trace);

  RecordingCacheManager* cache_observer = cache.get();
  RecordingModelExecutor* executor_observer = executor.get();

  EngineDependencies dependencies{std::move(cache), std::move(scheduler), std::move(executor)};
  auto engine = std::make_shared<Engine>(std::move(model), std::move(dependencies));

  return DoublesEngine{std::move(engine), cache_observer, executor_observer, std::move(trace)};
}

inline CompositeDoublesEngine MakeCompositeDoublesEngine(
    std::shared_ptr<Model> model, int32_t forced_token,
    const ExperimentalEngineOptions& options = ExperimentalEngineOptions{}) {
  // Use a recording executor so these tests can inspect composite transaction behavior without
  // depending on the synthetic ONNX graph's logits.
  const auto preemption = ResolveEnginePreemptionOptions(*model->config_, options);
  auto cache = std::make_shared<PagedCacheManager>(model, 0, 0, 0, 0, preemption.Enabled());
  auto* cache_observer = cache.get();
  auto scheduler = Scheduler::Create(model, cache, preemption);
  auto executor = std::make_unique<RecordingModelExecutor>(model, cache, forced_token);
  auto* executor_observer = executor.get();

  EngineDependencies dependencies{std::move(cache), std::move(scheduler), std::move(executor)};
  dependencies.preemption_options = preemption;
  auto engine = std::make_shared<Engine>(std::move(model), std::move(dependencies));
  return CompositeDoublesEngine{std::move(engine), cache_observer, executor_observer};
}

inline MtpDoublesEngine MakeMtpDoublesEngine(std::shared_ptr<Model> model,
                                             int32_t forced_token,
                                             int64_t hidden_states_width = 0,
                                             int indexshare_draft_capacity = 0) {
  if (hidden_states_width == 0) {
    hidden_states_width = model->config_->model.decoder.hidden_size;
  }
  auto cache = std::make_shared<RecordingCacheManager>(model, /*capacity=*/8);
  cache->SetMaxDraftTokensPerStep(3);
  auto* cache_observer = cache.get();
  auto scheduler = Scheduler::Create(model, cache);
  auto executor = std::make_unique<RecordingModelExecutor>(
      model, cache, forced_token);
  executor->EnableHiddenStatesOutput(hidden_states_width);
  auto* executor_observer = executor.get();

  auto mtp_model = std::make_shared<DecoderOnly_Model>(
      CreateMtpDecoderConfig(*model->config_), GetOrtEnv());
  if (indexshare_draft_capacity > 0) {
    // The recording executor supplies selection outputs without needing a second ONNX fixture.
    auto& indexshare = mtp_model->index_share_config_;
    indexshare.enabled = true;
    indexshare.base_capacity = 4;
    indexshare.max_draft_tokens = indexshare_draft_capacity;
    indexshare.indices_output = "indices";
    indexshare.counts_output = "counts";
  }
  auto mtp_cache = std::make_shared<RecordingCacheManager>(
      mtp_model, /*capacity=*/8);
  auto* mtp_cache_observer = mtp_cache.get();
  auto mtp_executor = std::make_unique<RecordingModelExecutor>(
      mtp_model, mtp_cache, forced_token);
  mtp_executor->EnableHiddenStatesOutput(hidden_states_width);
  auto* mtp_executor_observer = mtp_executor.get();

  EngineDependencies dependencies{
      std::move(cache), std::move(scheduler), std::move(executor),
      std::move(mtp_model), std::move(mtp_cache), std::move(mtp_executor)};
  auto engine = std::make_shared<Engine>(std::move(model), std::move(dependencies));
  return MtpDoublesEngine{
      nullptr, std::move(engine), cache_observer, executor_observer,
      mtp_cache_observer, mtp_executor_observer, nullptr};
}

// Simulates the exported selection outputs, including a per-query status. The Engine still executes
// its real packing, persistent stage bindings, selection seeding, and transaction rollback paths.
inline void WriteIndexShareOutputs(ExecutionContext& context, int32_t status = 0) {
  if (context.extra_outputs.empty()) return;
  auto* indices = context.extra_outputs[0];
  auto* counts = context.extra_outputs[1];
  auto* statuses = context.extra_outputs[2];
  const auto shape = indices->GetTensorTypeAndShapeInfo()->GetShape();
  const size_t rows = static_cast<size_t>(shape[0]);
  const size_t capacity = static_cast<size_t>(shape[1]);
  auto* index_data = indices->GetTensorMutableData<int32_t>();
  auto* count_data = counts->GetTensorMutableData<int32_t>();
  auto* status_data = statuses->GetTensorMutableData<int32_t>();
  for (size_t row = 0; row < rows; ++row) {
    count_data[row] = static_cast<int32_t>(std::min(size_t{4}, capacity));
    status_data[row] = status;
    for (size_t column = 0; column < capacity; ++column)
      index_data[row * capacity + column] = static_cast<int32_t>(100 * row + column);
  }
}

}  // namespace test
}  // namespace Generators
