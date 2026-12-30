// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <exception>
#include <optional>

#include "request.h"
#include "../models/io/kv_cache.h"
#include "fixed_state_pool.h"
#include "paged_key_value_cache.h"
#include "execution_context.h"
#include "step_plan.h"

namespace Generators {

struct CacheStepReservation {
  virtual PagedCacheReservation* PagedReservation() { return nullptr; }
  // Fixed decoder-state resources this reservation owns, in scheduled request row order. Empty for
  // a paged-only reservation.
  virtual FixedStateReservation* FixedReservation() { return nullptr; }
  virtual std::span<const FixedStateSlotHandle> FixedStateSlots() const { return {}; }
  virtual std::span<const FixedStateBinding> FixedStateBindings() const { return {}; }
  virtual size_t FixedStateStagingBytes() const { return 0; }
  virtual size_t FixedStateNewSlotCount() const { return 0; }
  // Validate every ownership and capacity precondition of the whole reservation without publishing
  // or performing device work. PrepareCommit additionally performs all fallible device work (fixed
  // staging into inactive banks) so the subsequent Commit() crosses the boundary without retry.
  // Narrows one scheduled row's step to the accepted prefix of a speculative verify, moving the
  // paged KV boundary and the fixed decoder state to the same token together. Must be called
  // before PrepareCommit.
  virtual void CommitPrefix(size_t /*row*/, const void* /*request_id*/,
                            size_t /*step_tokens*/, size_t /*kept_tokens*/) {
    throw std::logic_error("Cache step reservation cannot commit a partial step.");
  }
  virtual void CommitTreePath(size_t /*row*/, const void* /*request_id*/,
                              size_t /*past_slots*/, size_t /*step_tokens*/,
                              std::span<const int32_t> /*accepted_nodes*/,
                              Tensor* /*aux_hidden_states*/ = nullptr,
                              size_t /*aux_packed_offset*/ = 0) {
    throw std::logic_error("Cache step reservation cannot commit a tree path.");
  }
  virtual void ValidateCommit() const {}
  virtual void PrepareCommit() { ValidateCommit(); }
  virtual void Commit() = 0;
  virtual void Release() = 0;
  virtual ~CacheStepReservation() = default;
};

struct KeyValueCacheState : State {
  KeyValueCacheState(const GeneratorParams& params, const Model& model)
      : State(params, model) {}

  DeviceSpan<float> Run(int total_length, DeviceSpan<int32_t>& next_tokens,
                        DeviceSpan<int32_t> next_indices) override {
    return {};
  }
};

struct CacheManager {
  CacheManager(std::shared_ptr<Model> model) : model_{model} {}

  // Auxiliary bytes identify model state that participates in cache capability checks.
  // Non-auxiliary reserved bytes affect automatic sizing only (for example graph buffers).
  static std::unique_ptr<CacheManager> Create(
      std::shared_ptr<Model> model,
      size_t auxiliary_bytes_per_block = 0,
      size_t auxiliary_reserved_memory_bytes = 0,
      size_t optional_draft_checkpoint_bytes = 0,
      bool* draft_checkpoint_enabled = nullptr,
      size_t non_auxiliary_reserved_memory_bytes = 0,
      std::optional<bool> recompute_preemption_enabled = std::nullopt);

  virtual bool CanAllocate(const std::vector<std::shared_ptr<Request>>& requests) const = 0;

  virtual void Allocate(const std::vector<std::shared_ptr<Request>>& requests) = 0;

  virtual void Step() = 0;

  virtual void PrepareStep(const std::vector<std::shared_ptr<Request>>&,
                           ExecutionContext&) {
    Step();
  }

  virtual void OnDecodeComplete() {}

  KeyValueCacheState* Cache() { return key_value_cache_state_.get(); };

  virtual void Deallocate(std::vector<std::shared_ptr<Request>>& requests) = 0;

  // Validates and then releases committed model state so the retained token sequence can be
  // replayed. Validation must not mutate ownership. Release keeps scheduler membership intact.
  virtual void ValidateRewind(
      const std::shared_ptr<Request>& request) const = 0;
  virtual void ReleaseForRewind(
      const std::shared_ptr<Request>& request) = 0;

  // Engine teardown cannot use the normal Request close path because the Request's weak Engine
  // reference has already expired. This no-throw path must release any cache ownership for the
  // Request before the Engine drops its final strong Request reference.
  virtual void DetachRequestForTeardown(
      const std::shared_ptr<Request>& request) noexcept = 0;

  virtual bool SupportsDynamicBatching() const = 0;

  virtual bool SupportsContinuousMultiSlotDecoding() const { return SupportsDynamicBatching(); }

  virtual size_t MaxBatchSize() const { return 4; }

  // Rows a static (non-paged) cache supports at most, or 0 when the configured static batch size applies.
  virtual size_t MaxStaticBatchSize() const { return 0; }

  // Longest session (prompt plus generated tokens) a static (non-paged) cache can hold, or 0 when only the
  // model-configured search.max_length limits it. Feeds EngineCapabilities::max_request_length.
  virtual size_t MaxStaticRequestLength() const { return 0; }

  virtual std::vector<std::shared_ptr<Request>> AllocatedRequests() const = 0;

  virtual bool IsResident(const std::shared_ptr<Request>& request) const = 0;

  virtual size_t ResidentRequestCount() const = 0;

  // Columns in the block table the model will see this step, or 0 when the cache does not use one.
  // The decode path multiplies it by the block size to get the KV length bound it reports through
  // `attention_metadata`.
  virtual size_t BlockTableColumns() const { return 0; }

  // Immutable target-cache geometry after profile selection, automatic sizing, and auxiliary
  // cache deductions. Non-paged caches return zero.
  virtual size_t TargetBlockCount() const { return 0; }
  virtual const void* TargetCachePoolKey() const { return nullptr; }
  virtual size_t TargetBlockSize() const { return 0; }
  virtual std::span<const std::shared_ptr<Block>> RequestBlocks(const void*) const { return {}; }
  virtual void InitializeSnapshotCache(std::shared_ptr<PrefixSnapshotCache>) {}
  virtual bool WindowPrefixSnapshotEnabled() const { return false; }
  virtual std::shared_ptr<const PagedWindowPrefixCheckpoint> CaptureWindowPrefix(
      const void*, size_t, bool = false) { return nullptr; }

  // Maximum query tokens one request can contribute to a step, or 0 when the cache imposes no
  // per-request limit. Sliding-window rings use this to prevent a step from overwriting live KV.
  virtual size_t MaxQueryTokensPerRequest() const { return 0; }

  // Speculative draft tokens one request may attach to a decode step, or 0 when this cache cannot
  // roll a rejected draft back. A verify step runs 1 + drafts tokens, so a model with recurrent
  // state is capped by its checkpoint window.
  virtual size_t MaxDraftTokensPerStep() const { return 0; }
  virtual size_t MaxDraftTreeTokensPerStep() const { return MaxDraftTokensPerStep(); }
  virtual bool PrefixCachingEnabled() const { return false; }
  // True when a step with a prefill chunk cannot also verify drafts, because fixed recurrent state
  // cannot checkpoint draft positions beside it. The scheduler then plans that step without drafts.
  virtual bool PrefillDefersDrafts() const { return false; }
  virtual std::shared_ptr<const PrefixCacheMatch> MatchPrefix(const Request&) {
    return nullptr;
  }
  virtual void RecordDeferredPrefixMatches(size_t) noexcept {}
  virtual void SealCommittedBlocks(const StepPlan&) {}
  virtual std::optional<DraftPrefixBoundary> DraftBoundary(const void*, size_t) const {
    return std::nullopt;
  }
  virtual bool AttachDraftCheckpoint(
      const DraftPrefixBoundary&, std::shared_ptr<const Dflash2PrefixCheckpoint>) {
    return false;
  }
  virtual void DropUnleasedDraftCheckpoints() {}
  // Effective Engine-local reservation; the configured model limit remains unchanged.
  virtual size_t DraftCheckpointVramBytes() const noexcept { return 0; }
  virtual size_t DraftCheckpointCapacity() const noexcept { return 0; }
  virtual void RecordPrefixPublicationRefusal() noexcept {}
  virtual const PrefixCacheMetrics* PrefixMetrics() const { return nullptr; }

  // Immutable snapshot of the cache's block accounting for invariant validation and state
  // inspection. Caches that do not use paged blocks return an empty snapshot.
  virtual PagedCacheSnapshot Snapshot() const { return {}; }
  // Snapshot that also reflects an in-flight reservation's proposed deltas, for validating the
  // combined committed-plus-reserved state mid-transaction. Defaults to the committed snapshot.
  virtual PagedCacheSnapshot Snapshot(const PagedCacheReservation*) const { return Snapshot(); }
  // Immutable snapshot of the fixed decoder-state pool, or nullopt when the model has no fixed
  // groups (so the composite manager owns no pool).
  virtual std::optional<FixedStatePoolSnapshot> FixedStateSnapshot() const { return std::nullopt; }

  virtual StepPlanningResult PlanStepResources(StepPlan&) const {
    throw std::logic_error("Cache manager does not support transactional step planning.");
  }

  virtual bool SupportsRecomputePreemption() const { return false; }
  // Read-only feasibility probe; shared references must be counted after all proposed releases.
  virtual StepPlanningResult PlanStepAfterReleasing(
      StepPlan&, std::span<const std::shared_ptr<Request>>) const {
    throw std::logic_error("Cache manager does not support recompute preemption planning.");
  }
  // Validated, allocation-free publication of cache release and the Request replay boundary.
  virtual void CommitPreemption(const std::shared_ptr<Request>&) noexcept {
    std::terminate();
  }

  // Reorders already-selected and budgeted rows for execution without changing request
  // admission or per-request token budgets.
  virtual void OrderStepForExecution(StepPlan&) const {}

  virtual std::unique_ptr<CacheStepReservation> ReserveStep(const StepPlan&) {
    throw std::logic_error("Cache manager does not support transactional reservation.");
  }

  virtual ~CacheManager() = default;

 protected:
  std::shared_ptr<Model> model_;
  std::unique_ptr<KeyValueCacheState> key_value_cache_state_;
};

struct StaticCacheManager : CacheManager {
  StaticCacheManager(std::shared_ptr<Model> model);

  bool CanAllocate(const std::vector<std::shared_ptr<Request>>& requests) const override;

  void Allocate(const std::vector<std::shared_ptr<Request>>& requests) override;

  void Step() override;

  void PrepareStep(const std::vector<std::shared_ptr<Request>>& requests,
                   ExecutionContext& context) override;

  void OnDecodeComplete() override;

  void Deallocate(std::vector<std::shared_ptr<Request>>& requests) override;

  void ValidateRewind(
      const std::shared_ptr<Request>& request) const override;
  void ReleaseForRewind(
      const std::shared_ptr<Request>& request) override;

  void DetachRequestForTeardown(
      const std::shared_ptr<Request>& request) noexcept override;

  bool SupportsDynamicBatching() const override;

  size_t MaxBatchSize() const override { return uses_windowed_kv_cache_ ? 1 : 4; }

  size_t MaxStaticBatchSize() const override { return uses_windowed_kv_cache_ ? 1 : 0; }

  size_t MaxStaticRequestLength() const override {
    return uses_windowed_kv_cache_ ? static_cast<size_t>(model_->config_->model.context_length) : 0;
  }

  std::vector<std::shared_ptr<Request>> AllocatedRequests() const override;

  bool IsResident(const std::shared_ptr<Request>& request) const override;

  size_t ResidentRequestCount() const override { return cache_allocated_requests_.size(); }

 private:
  void PrepareStepForRequests(const std::vector<std::shared_ptr<Request>>& requests);

  bool uses_windowed_kv_cache_{false};
  std::shared_ptr<GeneratorParams> params_;
  std::unique_ptr<KeyValueCache> key_value_cache_;
  std::vector<std::shared_ptr<Request>> cache_allocated_requests_;
};

struct PagedCacheManager : CacheManager {
  PagedCacheManager(std::shared_ptr<Model> model,
                    size_t auxiliary_bytes_per_block = 0,
                    size_t auxiliary_reserved_memory_bytes = 0,
                    size_t optional_draft_checkpoint_bytes = 0,
                    size_t non_auxiliary_reserved_memory_bytes = 0,
                    std::optional<bool> recompute_preemption_enabled = std::nullopt);
  bool DraftCheckpointEnabled() const noexcept { return draft_checkpoint_capacity_ != 0; }
  size_t DraftCheckpointVramBytes() const noexcept override { return draft_checkpoint_vram_bytes_; }
  size_t DraftCheckpointCapacity() const noexcept override { return draft_checkpoint_capacity_; }

  bool CanAllocate(const std::vector<std::shared_ptr<Request>>& requests) const override;

  void Allocate(const std::vector<std::shared_ptr<Request>>& requests) override;

  void Step() override;

  void PrepareStep(const std::vector<std::shared_ptr<Request>>& requests,
                   ExecutionContext& context) override;

  void Deallocate(std::vector<std::shared_ptr<Request>>& requests) override;

  void ValidateRewind(
      const std::shared_ptr<Request>& request) const override;
  void ReleaseForRewind(
      const std::shared_ptr<Request>& request) override;

  void DetachRequestForTeardown(
      const std::shared_ptr<Request>& request) noexcept override;

  bool SupportsDynamicBatching() const override;

  size_t MaxBatchSize() const override {
    return model_->config_->engine.dynamic_batching->max_batch_size;
  }

  std::vector<std::shared_ptr<Request>> AllocatedRequests() const override;

  bool IsResident(const std::shared_ptr<Request>& request) const override;

  size_t ResidentRequestCount() const override { return cache_allocated_requests_.size(); }

  size_t BlockTableColumns() const override { return key_value_cache_->BlockTableColumns(); }
  bool SupportsRecomputePreemption() const override {
    return !fixed_state_pool_ && key_value_cache_->MaxQueryTokensPerRequest() == 0 &&
           !has_auxiliary_state_;
  }
  StepPlanningResult PlanStepAfterReleasing(
      StepPlan& plan, std::span<const std::shared_ptr<Request>> requests) const override;
  void CommitPreemption(const std::shared_ptr<Request>& request) noexcept override;
  size_t TargetBlockCount() const override { return key_value_cache_->MaxRequestBlockCount(); }
  const void* TargetCachePoolKey() const override { return key_value_cache_.get(); }
  size_t TargetBlockSize() const override { return key_value_cache_->BlockSize(); }
  std::span<const std::shared_ptr<Block>> RequestBlocks(const void* request_id) const override {
    return key_value_cache_->RequestBlocks(request_id);
  }
  void InitializeSnapshotCache(std::shared_ptr<PrefixSnapshotCache> cache) override {
    key_value_cache_->InitializeSnapshotCache(std::move(cache));
  }
  bool WindowPrefixSnapshotEnabled() const override {
    return key_value_cache_->WindowPrefixSnapshotEnabled();
  }
  std::shared_ptr<const PagedWindowPrefixCheckpoint> CaptureWindowPrefix(
      const void* request_id, size_t token_count, bool preserve_existing = false) override {
    return key_value_cache_->CaptureWindowPrefix(request_id, token_count, preserve_existing);
  }

  size_t MaxQueryTokensPerRequest() const override;

  size_t MaxDraftTokensPerStep() const override;
  size_t MaxDraftTreeTokensPerStep() const override;
  bool PrefixCachingEnabled() const override { return key_value_cache_->PrefixCachingEnabled(); }
  bool PrefillDefersDrafts() const override { return fixed_state_pool_ != nullptr; }
  std::shared_ptr<const PrefixCacheMatch> MatchPrefix(
      const Request& request) override;
  void RecordDeferredPrefixMatches(size_t count) noexcept override {
    key_value_cache_->RecordDeferredPrefixMatches(count);
  }
  void SealCommittedBlocks(const StepPlan& plan) override;
  std::optional<DraftPrefixBoundary> DraftBoundary(const void* request_id,
                                                   size_t token_count) const override {
    return key_value_cache_->DraftBoundary(request_id, token_count);
  }
  bool AttachDraftCheckpoint(
      const DraftPrefixBoundary& boundary,
      std::shared_ptr<const Dflash2PrefixCheckpoint> checkpoint) override {
    return key_value_cache_->AttachDraftCheckpoint(boundary, std::move(checkpoint));
  }
  void DropUnleasedDraftCheckpoints() override {
    key_value_cache_->DropUnleasedDraftCheckpoints();
  }
  void RecordPrefixPublicationRefusal() noexcept override {
    key_value_cache_->RecordPrefixPublicationRefusal();
  }
  const PrefixCacheMetrics* PrefixMetrics() const override {
    return &key_value_cache_->PrefixMetrics();
  }

  PagedCacheSnapshot Snapshot() const override { return key_value_cache_->Snapshot(); }

  PagedCacheSnapshot Snapshot(const PagedCacheReservation* reservation) const override {
    return reservation ? key_value_cache_->Snapshot(*reservation)
                       : key_value_cache_->Snapshot();
  }

  std::optional<FixedStatePoolSnapshot> FixedStateSnapshot() const override {
    return fixed_state_pool_
               ? std::optional<FixedStatePoolSnapshot>{fixed_state_pool_->Snapshot()}
               : std::nullopt;
  }

  PagedKeyValueCache& KeyValueCacheForTesting() { return *key_value_cache_; }

  StepPlanningResult PlanStepResources(StepPlan& plan) const override;

  void OrderStepForExecution(StepPlan& plan) const override;

  std::unique_ptr<CacheStepReservation> ReserveStep(const StepPlan& plan) override;

 private:
  void ReleaseForRewindValidated(const std::shared_ptr<Request>& request) noexcept;
  std::shared_ptr<GeneratorParams> params_;
  std::unique_ptr<PagedKeyValueCache> key_value_cache_;
  std::unique_ptr<FixedStatePool> fixed_state_pool_;
  bool has_auxiliary_state_{};
  bool recompute_preemption_enabled_{};
  size_t draft_checkpoint_vram_bytes_{};
  size_t draft_checkpoint_capacity_{};
  std::vector<std::shared_ptr<Request>> cache_allocated_requests_;
};

}  // namespace Generators
