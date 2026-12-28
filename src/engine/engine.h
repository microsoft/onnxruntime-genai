// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "request.h"
#include "model_executor.h"
#include "scheduler.h"
#include "backend_capabilities.h"
#include "../decoding/speculative_stats.h"
#include "../block_drafter.h"
#include "../dflash2_drafter.h"

#include <algorithm>
#include <array>
#include <functional>
#include <map>
#include <random>
#include <thread>
#include <utility>

/**
 * @file engine.h
 * @brief Defines the Engine class, which serves as the core component for managing
 *        model executions and request handling. It provides a way to continuously
 *        add, remove, and process requests by dynamically scheduling them.
 */

namespace Generators {
namespace test {
struct EngineRunTestAccess;
}

enum class EngineHealth {
  Healthy,
  Unhealthy,
};

struct EngineCapabilities {
  size_t configured_max_batch_size{};
  size_t max_scheduled_tokens{};
  uint64_t max_request_length{};
};

enum class EngineErrorCode : uint32_t {
  None = 0,
  CapacityDeferred = 1,
  ExecutionCapacityExceeded = 2,
  RetryableExecution = 3,
  RequestUnserviceable = 4,
  EngineContractFailure = 5,
  EngineExecutionFailure = 6,
  GuidanceDeadEnd = 7,
};

enum EngineEventFlag : uint32_t {
  EngineEventFlagNone = 0,
  EngineEventFlagToken = 1u << 0,
  EngineEventFlagTurnFinished = 1u << 1,
  EngineEventFlagCapacityBlocked = 1u << 2,
  EngineEventFlagFailed = 1u << 3,
  EngineEventFlagRetryable = 1u << 4,
};

struct TurnUsage {
  uint64_t prompt_tokens{};
  uint64_t generated_tokens{};
  uint64_t cached_prompt_tokens{};
};

struct EngineEvent {
  std::shared_ptr<Request> request;
  uint64_t turn_id{};
  uint32_t flags{};
  int32_t token{};
  int32_t terminal_token_id{-1};
  GenerationFinishReason finish_reason{GenerationFinishReason::None};
  EngineErrorCode error_code{EngineErrorCode::None};
  // Caller-facing index into the turn's stop-string list, valid only when finish_reason ==
  // StopString. -1 for every other event, including a cancellation or fatal failure that replaces
  // an undelivered result.
  int32_t matched_stop_string_index{-1};
  TurnUsage usage{};
};

using EngineStepErrorFactory =
    std::exception_ptr (*)(StepOutcome outcome, std::string message);

/**
 * @struct EngineDependencies
 * @brief Bundle of the collaborators the Engine drives.
 *
 * The Engine constructor assembles these from the model via CreateEngineBackend and forwards them
 * to the dependency-injecting constructor, so there is a single construction flow. The injecting
 * constructor accepts a pre-assembled bundle, which also lets a caller supply alternative
 * collaborators. The cache manager, scheduler, and model executor are all abstract interfaces, so
 * an alternative implementation of any of them can be supplied in place of the production one.
 * This is a composition seam, not a setter: the dependencies are supplied once at construction and
 * never replaced mid-run.
 */
struct EngineDependencies {
  std::shared_ptr<CacheManager> cache_manager;
  std::unique_ptr<Scheduler> scheduler;
  std::unique_ptr<ModelExecutor> model_executor;
  std::shared_ptr<DecoderOnly_Model> mtp_model;
  std::shared_ptr<CacheManager> mtp_cache_manager;
  std::unique_ptr<ModelExecutor> mtp_model_executor;
  std::unique_ptr<Dflash2Drafter> dflash2_drafter;
  bool dflash2_prefix_checkpoints_enabled{};
  // Test-only fault injection for allocation-sensitive durable error construction.
  EngineStepErrorFactory make_step_error{};
  std::shared_ptr<PrefixSnapshotCache> snapshot_cache;
  std::optional<BackendCapabilities> backend_capabilities;
};

void ValidateMtpModelCompatibility(const Config& config,
                                   const ModelStateMetadata& target_metadata,
                                   const ModelStateMetadata& head_metadata);

struct EngineTransactionMetrics {
  uint64_t committed_steps{};
  uint64_t capacity_deferrals{};
  uint64_t reservation_failures{};
  uint64_t rollbacks{};
  uint64_t retryable_aborts{};
  uint64_t post_processing_aborts{};
  uint64_t fatal_execution_failures{};
};

/**
 * @class Engine
 * @brief The Engine class is responsible for managing requests, executing models,
 *        and coordinating scheduling and caching mechanisms.
 *
 * The Engine class is designed to handle multiple requests concurrently, allowing
 * for efficient execution of models by dynamically batching requests.
 * It is the entry point for adding and processing requests.
 */
struct Engine : std::enable_shared_from_this<Engine>,
                LeakChecked<Engine>,
                ExternalRefCounted<Engine> {
  /**
   * @brief Constructs an Engine instance with the specified model.
   * @param model A shared pointer to the Model object to be used by the Engine
   *              and its components.
   *
   * Assembles the Engine's scheduler, cache manager, and model executor for the model via
   * CreateEngineBackend and delegates to the dependency-injecting constructor. Behavior is identical
   * to constructing those collaborators inline.
   */
  Engine(std::shared_ptr<Model> model);
  ~Engine();

  /**
   * @brief Dependency-injecting constructor.
   * @param model A shared pointer to the Model object to be used by the Engine.
   * @param dependencies A pre-assembled bundle of the Engine's collaborators.
   *
   * Takes ownership of the supplied collaborators as-is. The model-only constructor delegates here
   * with the default bundle; callers may also supply an alternative bundle.
   */
  Engine(std::shared_ptr<Model> model, EngineDependencies dependencies);

  /**
   * @brief Assembles the Engine's collaborators (cache manager, scheduler, model executor) for a
   *        model, in the order they depend on one another.
   */
  static EngineDependencies CreateDependencies(std::shared_ptr<Model> model);

  std::shared_ptr<Request> CreateRequest(const RequestOptions& options);
  std::shared_ptr<Request> CreateRequest() {
    return CreateRequest(RequestOptions{});
  }

  /**
   * @brief Drains retained events or advances one model transaction.
   *
   * A non-empty output span first reclaims abandoned Requests. If events are retained, it copies
   * only those events. Otherwise it executes at most one static step or dynamic transaction, copies
   * the available event prefix, and retains overflow. An empty span validates the owner thread and
   * Engine health and performs no other work.
   *
   * @param events Caller-owned storage for internal Engine events.
   * @param published_count If set, receives the populated count on every successful return, before
   *     deferred warnings are logged, so a log callback can observe the events through the caller's buffer.
   * @return The number of populated records in the output prefix.
   */
  size_t Run(std::span<EngineEvent> events, size_t* published_count = nullptr);

  /** @brief Throws unless called from the Engine owner thread. */
  void ValidateOwnerThread() const;

  /** @brief Throws unless Run may start: on the owner thread and not from a log callback that Run invoked. */
  void ValidateRunAllowed() const;

  /**
   * @brief Checks if there are any pending requests in the Engine.
   *
   * Reclaims Requests whose final public handle was released before checking retained events and
   * schedulable work.
   * @return True if there are pending requests; otherwise, false.
   */
  bool HasPendingRequests();

  /**
   * @brief Speculative draft tokens a request may attach to one decode step.
   * @return Zero when this Engine cannot verify and roll back draft tokens.
   */
  size_t MaxDraftTokensPerStep() const;
  size_t MaxDraftTreeTokensPerStep() const;

  /**
   * @brief Returns cumulative speculative-decoding work and acceptance statistics.
   *
   * Must be called from the Engine owner thread: the counters are updated by Run() without
   * synchronization.
   */
  SpeculativeStats GetSpeculativeStats() const;

  EngineCapabilities GetCapabilities() const;

  /**
   * @brief Returns a snapshot of cumulative prefix-cache activity, when available.
   *
   * Must be called from the Engine owner thread: the counters are updated by Run() without
   * synchronization.
   */
  std::optional<PrefixCacheMetrics> PrefixCacheStats() const;

  uint64_t BeginTurn(const std::shared_ptr<Request>& request,
                     std::span<const int32_t> tokens,
                     const TurnOptions& options);
  uint64_t BeginTurn(const std::shared_ptr<Request>& request,
                     const std::string& prompt, const TurnOptions& options, const Images* images);
  void RewindRequestToStartOfTurn(
      const std::shared_ptr<Request>& request, uint64_t turn_id);
  void CloseRequest(const std::shared_ptr<Request>& request);
  bool CancelRequest(const std::shared_ptr<Request>& request, uint64_t turn_id);

 private:
  friend struct test::EngineRunTestAccess;
  uint64_t AdmitTurn(const std::shared_ptr<Request>& request, std::span<const int32_t> tokens,
                     const TurnOptions& options);
  void DetachRequestForTeardown(
      const std::shared_ptr<Request>& request) noexcept;
  // Logs one warning when the hosted speculative path cannot deliver the configured
  // speculative.max_draft_tokens. Only known once the cache manager and drafter exist, so it
  // complements the config-time drafter geometry check in WarnOnClampedDraftWidth().
  void WarnOnClampedDraftWidth() const;
  void ReclaimAbandonedRequests();
  void CompleteNonresidentClosedRequests();
  size_t DrainPendingEvents(std::span<EngineEvent> events);
  // Logs warnings deferred out of the step's error handlers after its events reach the caller.
  void DeliverDeferredWarnings();
  void RetainEvent(EngineEvent event);
  void RunDynamic();
  void RunStatic();
  void AppendEventsFromStep(const std::shared_ptr<Request>& request,
                            const RequestStepResult& result);
  EngineEvent EventFromStepError(
      const EngineStepError& error,
      std::exception_ptr caught_error) noexcept;
  std::shared_ptr<Request> FindTrackedRequest(const void* request_id) const;
  // Builds the guidance processor a turn asked for, or null when it asked for none. Fallible by
  // design and called before any Request mutation: grammar validation, cache acquisition, and
  // processor construction all happen here.
  std::unique_ptr<ConstrainedLogitsProcessor> CreateTurnGuidance(
      const TurnOptions& options) const;
  EngineEvent FailUnserviceableRequest(const void* request_id);
  void ValidateRequestCanContinue(
      const std::shared_ptr<Request>& request,
      bool allow_nonresident = false) const;
  const std::shared_ptr<Tokenizer>& GetOrCreateStopTokenizer();

  struct MtpStep {
    StepPlan plan;
    std::vector<std::shared_ptr<Request>> target_requests;
    std::vector<bool> newly_created;
    std::vector<std::vector<int32_t>> drafts;
    std::unique_ptr<CacheStepReservation> reservation;
  };

  std::unique_ptr<MtpStep> PrepareMtpStep(
      const StepPlan& target_plan,
      const std::vector<RequestStepResult>& target_results,
      ScheduledRequests& target_requests);
  void RollbackMtpStep(MtpStep& step);
  void CommitMtpStep(MtpStep& step);
  void PublishMtpDrafts(MtpStep& step);
  // Runs the DFlash 2 drafter on a committed step and attaches its block to each request. The
  // feeds are captured before Request::CommitStep clears the accepted-draft counts they depend on.
  void PrepareDflash2Feeds(const StepPlan& plan, const std::vector<RequestStepResult>& results);
  void RunDflash2Proposal(ScheduledRequests& scheduled_requests);
  void PublishDflash2PrefixCheckpoints();
  void ReleaseConsumedDflash2Checkpoints() noexcept;
  // Where the drafts of the last proposal go: to the request as they are, or grown to the size of the placeholder tree
  // that a plan may already count on, before or after the step staged it.
  enum class DraftTarget { kRequest,
                           kPlaceholder,
                           kStagedPlaceholder };
  void PublishDflash2DraftResults(DraftTarget target = DraftTarget::kRequest);
  // A single request's tree is not awaited when it is proposed. The request gets a placeholder of the same size, the caller
  // gets the step's events, and the next step is planned and launched while the drafter runs (DeferredDraftTree).
  bool CanDeferDraftTree() const;
  void DeferDraftTree();
  CopyDrafter::Proposal ProposeCopy(Request& request, size_t budget) const;
  // Waits for the drafter and builds the tree. Does nothing if the request no longer has the placeholder.
  void ResolveDraftTree(bool staged) noexcept;
  // Accounts for a recoverable DFlash 2 failure and decides whether the drafter stays enabled.
  void RecordDflash2Failure(std::exception_ptr error, bool contract_error);
  void RecordSpeculativeCommit(const StepPlan& plan) noexcept;
  void CloseMtpRequest(const std::shared_ptr<Request>& request);
  [[noreturn]] void HandleContinuationRestoreFailure(
      const std::shared_ptr<Request>& request,
      std::exception_ptr append_error,
      std::exception_ptr restore_error);
  [[noreturn]] void MarkUnhealthyAndThrow(StepOutcomeKind outcome,
                                          StepTransactionId transaction_id,
                                          const void* request_id,
                                          std::string_view message,
                                          std::exception_ptr error);

  std::shared_ptr<Model> model_;  // The model used by the Engine.
  std::unique_ptr<MediaStore> media_store_;
  std::shared_ptr<CacheManager> cache_manager_;  // The cache manager for handling cached data.
  std::shared_ptr<PrefixSnapshotCache> snapshot_cache_;
  std::unique_ptr<Scheduler> scheduler_;           // The scheduler responsible for managing execution order.
  std::unique_ptr<ModelExecutor> model_executor_;  // The executor responsible for running the model.
  BackendCapabilities backend_capabilities_;
  // Lazily created on the first stop-enabled BeginTurn (the no-stop fast path never touches this).
  // Shared by every Request's StopStringController so the tokenizer's underlying vocabulary/config
  // is loaded once per Engine rather than once per Request.
  std::shared_ptr<Tokenizer> stop_tokenizer_;
  // Present only when model.mtp names an auxiliary paged draft head. These are constructed with
  // the Engine so both cache pools share one memory budget; draft orchestration is added separately.
  std::shared_ptr<DecoderOnly_Model> mtp_model_;
  std::shared_ptr<CacheManager> mtp_cache_manager_;
  struct MtpChainState {
    using Banks = std::array<std::unique_ptr<OrtValue>, 2>;
    std::vector<Banks> buffers;
    std::map<size_t, std::vector<Banks>> views;
  } mtp_chain_state_;
  struct IndexShareBuffers {
    size_t max_batch{};
    DeviceSpan<int32_t> extend_indices;
    DeviceSpan<int32_t> extend_counts;
    DeviceSpan<int32_t> indices;
    DeviceSpan<int32_t> counts;
    DeviceSpan<int32_t> capture_ends;
    DeviceSpan<int32_t> extend_row_indices;
    std::vector<DeviceSpan<int32_t>> row_indices;
    DeviceSpan<int32_t> status;
    std::array<int32_t, 2> modes{0, 1};
    DeviceSpan<int64_t> projection_rows;
    std::vector<DeviceSpan<int64_t>> stage_projection_rows;
    std::vector<DeviceSpan<int32_t>> range_starts;
    std::vector<DeviceSpan<int32_t>> range_ends;
    DeviceSpan<int32_t> stage_indices;
    DeviceSpan<int32_t> stage_counts;
    std::vector<std::vector<DeviceSpan<uint8_t>>> stage_state_inputs;
    std::vector<std::vector<DeviceSpan<uint8_t>>> stage_state_outputs;
    std::vector<std::vector<DeviceSpan<uint8_t>>> stage_state_updates;
    std::vector<DeviceSpan<int32_t>> stage_capture_counts;
    struct ViewKey {
      void* data{};
      ONNXTensorElementDataType type{};
      std::vector<int64_t> shape;
    };
    struct ViewLookup {
      void* data{};
      ONNXTensorElementDataType type{};
      std::span<const int64_t> shape;
    };
    struct ViewLess {
      using is_transparent = void;
      template <typename Left, typename Right>
      bool operator()(const Left& left, const Right& right) const {
        if (left.data != right.data) return std::less<void*>{}(left.data, right.data);
        if (left.type != right.type) return left.type < right.type;
        return std::lexicographical_compare(left.shape.begin(), left.shape.end(),
                                            right.shape.begin(), right.shape.end());
      }
    };
    std::map<ViewKey, std::unique_ptr<OrtValue>, ViewLess> views;
    std::vector<std::vector<FixedStateSlotHandle>> stage_slots;
    std::vector<std::vector<FixedStateBinding>> stage_bindings;
    struct ExtraBindingLayout {
      std::vector<const void*> tensor_addresses;
    };
    // The tuple names views of this owner's fixed buffers. A layout object is never replaced,
    // so its address is an exact, owner-lifetime graph identity rather than a pointer hash.
    std::map<std::array<size_t, 6>, std::unique_ptr<ExtraBindingLayout>> extra_layouts;
  } mtp_indexshare_buffers_;
  std::unique_ptr<ModelExecutor> mtp_model_executor_;
  std::unordered_map<const Request*, std::shared_ptr<Request>> mtp_requests_;
  size_t mtp_consecutive_failures_{};
  bool mtp_disabled_{};
  // Present only when model.dflash2 names a block drafter. Owns its own session and paged cache.
  std::unique_ptr<Dflash2Drafter> dflash2_drafter_;
  bool dflash2_prefix_checkpoints_enabled_{};
  std::vector<Dflash2Drafter::Feed> dflash2_feeds_;
  std::vector<std::vector<int32_t>> dflash2_drafts_;
  std::vector<std::vector<TargetTokenSelection>> dflash2_draft_distributions_;
  std::vector<Dflash2Lattice> dflash2_lattices_;
  std::vector<size_t> dflash2_draft_widths_;
  std::vector<float> dflash2_step_confidence_;
  // Multi-request speculation limits (config.h Dflash2::max_drafting_requests / max_verify_rows; 0: none).
  int dflash2_max_drafting_requests_{};
  int dflash2_max_verify_rows_{};
  // Adaptive UBTree size (Config::Model::Dflash2::adaptive_tree_budget): ORTGENAI_UBTREE_ADAPTIVE=0 disables it, and
  // ORTGENAI_UBTREE_ADAPTIVE_MARGIN overrides the margin by which the full tree must out-earn its cost.
  bool dflash2_adaptive_tree_enabled_{true};
  float dflash2_adaptive_tree_margin_{1.25f};
  std::vector<float> dflash2_tree_log_probs_;
  std::vector<float> dflash2_tree_scores_;
  struct Dflash2TrimmedTree {
    std::vector<int32_t> tokens, parent_ids, depths;
  } dflash2_tree_trimmed_;
  std::vector<std::pair<Request*, std::mt19937>> dflash2_rng_checkpoints_;
  std::unique_ptr<HostExchange> host_exchange_;
  uint32_t exchange_ticket_{};
  // The request with a placeholder tree, null for none.
  std::shared_ptr<Request> deferred_tree_request_;
  size_t deferred_tree_size_{};
  // Its copy of earlier text, looked up while the drafter runs.
  std::optional<CopyDrafter::Proposal> deferred_copy_;
  size_t dflash2_consecutive_failures_{};
  bool dflash2_disabled_{};
  DeviceSpan<int32_t> mtp_device_drafts_;
  DeviceSpan<int32_t> mtp_device_chain_inputs_;
  EngineStepErrorFactory make_step_error_;
  const std::thread::id owner_thread_{std::this_thread::get_id()};
  bool dflash2_gamma_warning_pending_{};
  bool delivering_deferred_warnings_{};
  EngineHealth health_{EngineHealth::Healthy};
  std::exception_ptr fatal_error_;
  std::exception_ptr fatal_contract_fallback_error_;
  std::exception_ptr fatal_execution_fallback_error_;
  StepTransactionId next_transaction_id_{1};
  EngineTransactionMetrics transaction_metrics_;
  SpeculativeStats speculative_stats_;
  StepPlan step_plan_;
  std::vector<RequestStepResult> step_results_;
  std::vector<size_t> staged_event_order_;
  std::vector<std::shared_ptr<Request>> tracked_requests_;
  std::vector<EngineEvent> pending_events_;
  std::vector<EngineEvent> staged_events_;
  std::vector<EngineEvent> fatal_events_;
  size_t max_step_event_count_{};
  size_t pending_event_index_{};
  const std::shared_ptr<std::atomic<bool>> abandonment_pending_{
      std::make_shared<std::atomic<bool>>(false)};
};

}  // namespace Generators
