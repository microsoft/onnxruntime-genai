// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "request.h"
#include "scheduled_requests.h"
#include "cache_manager.h"
#include "step_plan.h"
#include "engine_options.h"

/**
 * @file scheduler.h
 * @brief Defines the Scheduler class, which is responsible for managing
 *        the scheduling of requests for model execution.
 */

namespace Generators {

inline constexpr size_t kDefaultStaticBatchSize = 4;

// Engine::BeginTurn restarts a turn that was canceled before the request made any progress, even after another request
// took the request's device state, and it enrolls only the first turn of a request. A scheduler that displaces such a
// request from its slot must therefore keep it in its pool.
inline bool StaysEnrolledWhenDisplaced(const Request& request) {
  return request.IsTurnComplete() &&
         (request.IsRestartableCanceledTurn() || request.NeedsReplayAfterRewind());
}

struct NontransactionalSchedulingResult {
  StepOutcome outcome;
  std::optional<ScheduledRequests> scheduled;
};

struct Scheduler {
  /**
   * @brief Constructs a Scheduler instance with the specified model and cache manager.
   * @param model A shared pointer to the Model object to be used by the Scheduler.
   * @param cache_manager A shared pointer to the CacheManager for managing cache states.
   */
  explicit Scheduler(std::shared_ptr<Model> model);

  static std::unique_ptr<Scheduler> Create(std::shared_ptr<Model> model, std::shared_ptr<CacheManager> cache_manager);
  static std::unique_ptr<Scheduler> Create(std::shared_ptr<Model> model, std::shared_ptr<CacheManager> cache_manager,
                                           const EnginePreemptionOptions& preemption);

  /**
   * @brief Adds a request to the Scheduler for processing.
   * @param request A shared pointer to the Request object to be added.
   *
   * This function adds the request to the internal pool of requests and marks it
   * as pending for scheduling.
   */
  virtual void AddRequest(std::shared_ptr<Request> request) = 0;

  /**
   * @brief Removes a request from the Scheduler.
   * @param request A shared pointer to the Request object to be removed.
   *
   * This function marks the request for removal and cleans up any associated resources.
   */
  virtual void RemoveRequest(std::shared_ptr<Request> request) = 0;

  /**
   * @brief Removes scheduler and cache ownership during Engine destruction.
   *
   * Unlike normal removal, this path cannot consult the Request's weak Engine reference and must
   * not throw from the Engine destructor.
   */
  virtual void DetachRequestForTeardown(
      const std::shared_ptr<Request>& request) noexcept {
    try {
      RemoveRequest(request);
    } catch (...) {
    }
  }

  /**
   * @brief Steps through the Scheduler to process requests.
   * @return An instance of ScheduledRequests struct.
   *
   * This function processes the requests in the pool, scheduling them for execution
   * and returning any requests that have been scheduled.
   */
  virtual ScheduledRequests Schedule() = 0;

  // Expected capacity and phase deferral use a value, never the fatal exception path.
  // Existing schedulers retain their Schedule implementation through this adapter.
  virtual NontransactionalSchedulingResult ScheduleStep() {
    auto scheduled = Schedule();
    if (!scheduled)
      return {{StepOutcomeKind::NoWork, 0, nullptr}, std::nullopt};
    return {{StepOutcomeKind::Committed, 0, nullptr}, std::move(scheduled)};
  }

  // Plans the next model transaction. Recompute preemption may first commit validated cache
  // releases and mark victims for replay. Those suspensions are a separate commit boundary:
  // a later reservation or execution rollback must not restore the victims' released KV.
  virtual StepPlanningResult PlanStep(StepPlan&) {
    throw std::logic_error("Scheduler does not support transactional step planning.");
  }
  virtual void OnStepCommitted(const StepPlan&) noexcept {}

  ScheduledRequests CreateScheduledRequests(const StepPlan& plan);

  bool SupportsTransactionalSamplerState() const {
    return !batched_sampler_ || batched_sampler_->SupportsTransactions();
  }

  virtual bool SupportsIndependentSlotAdmission() const { return false; }
  virtual bool SupportsRecomputePreemption() const { return false; }

  /**
   * @brief Checks if the Scheduler has any pending requests.
   * @return True if there are pending requests, false otherwise.
   *
   * This function checks the internal pool of requests to determine if there are
   * any requests that have not yet been processed.
   */
  virtual bool HasPendingRequests() const = 0;

  virtual ~Scheduler() = default;

 protected:
  std::unique_ptr<BatchedSamplerState> CreateSamplingState(
      const Request& request) const;
  BatchedSampler* GetBatchedSampler() const { return batched_sampler_.get(); }
  BatchedSamplingPlan* GetBatchedSamplingPlan() { return &batched_sampling_plan_; }

 private:
  std::shared_ptr<Model> model_;
  std::unique_ptr<BatchedSampler> batched_sampler_;
  BatchedSamplingPlan batched_sampling_plan_;
};

struct StaticBatchScheduler : Scheduler {
  StaticBatchScheduler(std::shared_ptr<Model> model, std::shared_ptr<CacheManager> cache_manager);

  void AddRequest(std::shared_ptr<Request> request) override;

  void RemoveRequest(std::shared_ptr<Request> request) override;

  void DetachRequestForTeardown(
      const std::shared_ptr<Request>& request) noexcept override;

  ScheduledRequests Schedule() override;

  bool HasPendingRequests() const override;

 private:
  std::shared_ptr<Model> model_;
  std::shared_ptr<CacheManager> cache_manager_;
  std::vector<std::shared_ptr<Request>> requests_pool_;
};

// Builds repeated beneficiary-first preemption probes from one stable, bounded snapshot of the
// resident candidates. Waiting admissions are filtered once rather than rescanned for every
// omitted beneficiary.
struct PreemptionProbeBuilder {
  PreemptionProbeBuilder(std::span<const RequestStepPlan> candidates,
                         size_t resident_capacity);

  StepPlan Build(const StepPlan& source,
                 const RequestStepPlan& beneficiary) const;

 private:
  std::vector<RequestStepPlan> resident_candidates_;
};

struct DynamicBatchScheduler : Scheduler {
  DynamicBatchScheduler(std::shared_ptr<Model> model, std::shared_ptr<CacheManager> cache_manager);
  DynamicBatchScheduler(std::shared_ptr<Model> model, std::shared_ptr<CacheManager> cache_manager,
                        const EnginePreemptionOptions& preemption);

  void AddRequest(std::shared_ptr<Request> request) override;

  void RemoveRequest(std::shared_ptr<Request> request) override;

  void DetachRequestForTeardown(
      const std::shared_ptr<Request>& request) noexcept override;

  ScheduledRequests Schedule() override;

  StepPlanningResult PlanStep(StepPlan& plan) override;
  void OnStepCommitted(const StepPlan& plan) noexcept override;

  bool HasPendingRequests() const override;

  bool SupportsIndependentSlotAdmission() const override { return true; }
  bool SupportsRecomputePreemption() const override { return true; }

 private:
  std::vector<std::shared_ptr<Request>> PlanPreemption(
      StepPlan& plan, std::span<const RequestStepPlan> candidates,
      StepPlanningResult& result);

  std::shared_ptr<Model> model_;
  std::shared_ptr<CacheManager> cache_manager_;
  std::vector<std::shared_ptr<Request>> requests_pool_;
  // Counts planned steps. A request is stamped with it when admitted or when it reads spare chunk
  // tokens, and the stamp takes effect only if that step commits.
  uint64_t chunk_service_clock_{};
  // Dflash2ConcurrencyLimits: bounds the drafts of the batch a step selects.
  int max_drafting_requests_{};
  int max_verify_rows_{};
  bool preemption_enabled_{};
  RecomputeLimits recompute_limits_;
  AgeBasedRecoveryOptions age_based_recovery_;
  uint64_t committed_step_index_{};
  std::weak_ptr<Request> preemption_beneficiary_;
  uint64_t preemption_beneficiary_turn_id_{};
};

std::unique_ptr<Scheduler> CreateScheduler(std::shared_ptr<Model> model, std::shared_ptr<CacheManager> cache_manager);

}  // namespace Generators
