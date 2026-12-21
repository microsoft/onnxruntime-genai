// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "cache_manager.h"
#include "engine_options.h"

#include <algorithm>
#include <exception>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

#include "../models/io/windowed_kv_cache.h"
#include "../models/model_state_manifest.h"
#include "../logging.h"
#include "dflash2_drafter.h"

namespace Generators {

namespace {

// One transaction reservation over both the paged KV cache and, when the model declares fixed
// decoder-state groups, the fixed-state pool. It plans and reserves both up front, validates both
// before publishing either, stages all fallible fixed device work into inactive banks during
// PrepareCommit, and then publishes both at an infallible boundary.
//
// A composite reservation wraps exactly one PagedCacheReservation. The Engine holds at most one
// composite reservation at a time and the fixed pool permits a single live reservation, so no two
// paged reservations ever share the cache's committed_tables_ vector concurrently. The paged
// reservation's constructor therefore reserves its own committed_tables_ headroom, and its
// CommitValidated() is allocation-free even though it publishes every newly admitted table in one
// call. This is why no cross-reservation aggregate capacity preflight is needed here.
class CompositeCacheStepReservation final : public CacheStepReservation {
 public:
  CompositeCacheStepReservation(PagedKeyValueCache& cache,
                                FixedStatePool* fixed_state_pool,
                                std::vector<std::shared_ptr<Request>>& allocated_requests,
                                const StepPlan& plan)
      : cache_{cache}, allocated_requests_{allocated_requests} {
    std::vector<PagedCacheReservationRequest> paged_requests;
    paged_requests.reserve(plan.requests.size());
    std::vector<FixedStateReservationRequest> fixed_requests;
    if (fixed_state_pool) {
      fixed_requests.reserve(plan.requests.size());
    }
    newly_admitted_.reserve(plan.requests.size());
    for (const auto& entry : plan.requests) {
      paged_requests.push_back(PagedCacheReservationRequest{
          entry.request_id,
          entry.target_cache_slots,
          entry.newly_admitted,
          entry.whole_sequence_cache_slots,
          entry.prefix_match.get(),
      });
      if (fixed_state_pool) {
        const bool is_tree = entry.draft_token_count != 0 && entry.request && entry.request->HasDraftTree();
        const size_t capture_cnt = is_tree ? entry.unprocessed_token_count : entry.draft_token_count;
        // Fixed and paged track the same per-request cache-slot boundary: the fixed target_tokens
        // mirror the paged target so both commit at one token boundary. The pool infers resident
        // vs. new ownership itself, so no newly_admitted flag is passed.
        fixed_requests.push_back(FixedStateReservationRequest{
            entry.request_id,
            entry.target_cache_slots,
            capture_cnt,
            entry.prefix_match
                ? entry.prefix_match->fixed_state_checkpoint
                : nullptr,
            is_tree,
        });
      }
      if (entry.newly_admitted) {
        newly_admitted_.push_back(entry.request);
      }
    }

    allocated_requests_.reserve(allocated_requests_.size() + newly_admitted_.size());
    // Reserve paged blocks first, then fixed slots. If the fixed reservation throws, the already
    // constructed paged reservation member is destroyed as the constructor unwinds, which releases
    // its blocks, so no half-built reservation escapes.
    paged_reservation_.emplace(cache.Reserve(paged_requests));
    if (fixed_state_pool) {
      fixed_reservation_.emplace(fixed_state_pool->Reserve(fixed_requests));
    }
    for (const auto& entry : plan.requests) {
      if (entry.newly_admitted && entry.prefix_match) {
        cache.RestoreWindowPrefix(entry.request_id, *entry.prefix_match, *paged_reservation_);
      }
    }
  }

  PagedCacheReservation* PagedReservation() override {
    return &*paged_reservation_;
  }

  FixedStateReservation* FixedReservation() override {
    return fixed_reservation_ ? &*fixed_reservation_ : nullptr;
  }

  std::span<const FixedStateSlotHandle> FixedStateSlots() const override {
    return fixed_reservation_ ? fixed_reservation_->Handles()
                              : std::span<const FixedStateSlotHandle>{};
  }

  std::span<const FixedStateBinding> FixedStateBindings() const override {
    return fixed_reservation_ ? fixed_reservation_->Bindings()
                              : std::span<const FixedStateBinding>{};
  }

  size_t FixedStateStagingBytes() const override {
    return fixed_reservation_ ? fixed_reservation_->PlannedStagingBytes() : 0;
  }

  size_t FixedStateNewSlotCount() const override {
    return fixed_reservation_ ? fixed_reservation_->NewSlotCount() : 0;
  }

  void CommitPrefix(size_t row, const void* request_id,
                    size_t step_tokens, size_t kept_tokens) override {
    if (prepared_ || committed_) {
      throw std::logic_error(
          "Composite cache step reservation no longer accepts prefix commits.");
    }
    // Fixed first: it is the only one of the two that can reject the request (no checkpoints, or a
    // step longer than the checkpoint window), so the paged boundary is never lowered on its own.
    if (fixed_reservation_) {
      fixed_reservation_->CommitPrefix(row, step_tokens, kept_tokens);
    }
    paged_reservation_->CommitPrefix(request_id, step_tokens, kept_tokens);
  }

  void CommitTreePath(size_t row, const void* request_id,
                      size_t past_slots, size_t step_tokens,
                      std::span<const int32_t> accepted_nodes,
                      Tensor* aux_hidden_states,
                      size_t aux_packed_offset) override {
    if (prepared_ || committed_) {
      throw std::logic_error(
          "Composite cache step reservation no longer accepts tree commits.");
    }
    if (fixed_reservation_) {
      fixed_reservation_->CommitTreePath(row, step_tokens, accepted_nodes);
    }
    std::vector<TableRowCompactionDesc> compactions;
    compactions.reserve(40);
    cache_.AppendTreeCompactionDescs(request_id, past_slots, accepted_nodes, *paged_reservation_, compactions);
    if (aux_hidden_states && accepted_nodes.size() > 1) {
      const auto aux_shape = aux_hidden_states->GetShape();
      if (aux_shape.size() == 2 && aux_shape[1] > 0) {
        TableRowCompactionDesc aux_desc{};
        aux_desc.base = aux_hidden_states->GetMutableRawData();
        aux_desc.row_bytes = static_cast<uint64_t>(aux_shape[1]) * Ort::SizeOf(aux_hidden_states->type_);
        for (size_t j = 1; j < accepted_nodes.size() && aux_desc.pair_count < kMaxTableRowCompactionPairs; ++j) {
          const size_t src_node = static_cast<size_t>(accepted_nodes[j]);
          if (src_node == j) continue;
          aux_desc.dst_rows[aux_desc.pair_count] = static_cast<uint32_t>(aux_packed_offset + j);
          aux_desc.src_rows[aux_desc.pair_count] = static_cast<uint32_t>(aux_packed_offset + src_node);
          ++aux_desc.pair_count;
        }
        if (aux_desc.pair_count > 0) {
          compactions.push_back(aux_desc);
        }
      }
    }
    if (!compactions.empty()) {
      cache_.KvCacheDevice()->CompactTableRows(compactions.data(), compactions.size());
    }
    paged_reservation_->CommitPrefix(request_id, step_tokens, accepted_nodes.size());
  }

  void ValidateCommit() const override {
    if (committed_) {
      throw std::logic_error(
          "Composite cache step reservation can only be committed once.");
    }
    // Validate both sub-reservations up front so neither is published if either cannot commit.
    if (fixed_reservation_) {
      fixed_reservation_->ValidateCommit();
    }
    paged_reservation_->ValidateCommit();
  }

  void PrepareCommit() override {
    if (prepared_) {
      throw std::logic_error(
          "Composite cache step reservation can only be prepared once.");
    }
    ValidateCommit();
    // All fallible device work runs here, staging fixed outputs into the pool's inactive banks. The
    // visible fixed state and committed paged tables are untouched, so a failure leaves committed
    // state intact even though the Engine treats it as fatal (inactive banks may be partly written).
    if (fixed_reservation_) {
      fixed_reservation_->PrepareCommit();
    }
    prepared_ = true;
  }

  void Commit() override {
    if (committed_) {
      throw std::logic_error(
          "Composite cache step reservation can only be committed once.");
    }
    if (!prepared_) {
      PrepareCommit();
    }
    // Publication crosses the transaction boundary and is never retried. Publish paged occupancy
    // first: for this single validated reservation CommitValidated() performs no fallible allocation
    // or device work, but it is not noexcept, so the Engine treats any throw as fatal. The fixed
    // bank flip is noexcept and cannot leave the two states at different boundaries once reached.
    paged_reservation_->CommitValidated();
    if (fixed_reservation_) {
      fixed_reservation_->PublishCommit();
    }
    cache_.RecordPrefixAdoptions(*paged_reservation_);
    allocated_requests_.insert(allocated_requests_.end(),
                               newly_admitted_.begin(),
                               newly_admitted_.end());
    committed_ = true;
  }

  void Release() override {
    if (committed_) {
      throw std::logic_error("Cannot release a committed composite cache step reservation.");
    }
    // Discard the fixed provisional slots and release the paged blocks. Neither was published, so
    // both are safe to reclaim. Aggregate errors so one failure does not skip the other cleanup.
    std::exception_ptr release_error;
    if (fixed_reservation_) {
      try {
        fixed_reservation_->Discard();
      } catch (...) {
        release_error = std::current_exception();
      }
    }
    try {
      paged_reservation_->Release();
    } catch (...) {
      if (!release_error) {
        release_error = std::current_exception();
      }
    }
    if (release_error) {
      std::rethrow_exception(release_error);
    }
  }

 private:
  PagedKeyValueCache& cache_;
  std::vector<std::shared_ptr<Request>>& allocated_requests_;
  std::vector<std::shared_ptr<Request>> newly_admitted_;
  // Destroyed in reverse declaration order: the fixed reservation unwinds before the paged one,
  // matching the discard order in Release().
  std::optional<PagedCacheReservation> paged_reservation_;
  std::optional<FixedStateReservation> fixed_reservation_;
  bool prepared_{};
  bool committed_{};
};

}  // namespace

std::unique_ptr<CacheManager> CacheManager::Create(std::shared_ptr<Model> model,
                                                   size_t auxiliary_bytes_per_block,
                                                   size_t auxiliary_reserved_memory_bytes,
                                                   size_t optional_draft_checkpoint_bytes,
                                                   bool* draft_checkpoint_enabled,
                                                   size_t non_auxiliary_reserved_memory_bytes,
                                                   std::optional<bool> recompute_preemption_enabled) {
  const ModelStateManifest manifest{model->config_->model.decoder};
  if (model->config_->engine.dynamic_batching) {
    ModelStateManifest::ValidateDynamicEngineCompatibility(model->config_->model.decoder);
    auto manager = std::make_unique<PagedCacheManager>(
        model, auxiliary_bytes_per_block, auxiliary_reserved_memory_bytes,
        optional_draft_checkpoint_bytes, non_auxiliary_reserved_memory_bytes, recompute_preemption_enabled);
    if (draft_checkpoint_enabled) {
      *draft_checkpoint_enabled = manager->DraftCheckpointEnabled();
    }
    return manager;
  }
  if (manifest.HasFixedStateGroups()) {
    throw std::runtime_error(
        "Fixed decoder state groups require engine.dynamic_batching");
  }

  return std::make_unique<StaticCacheManager>(model);
}

StaticCacheManager::StaticCacheManager(std::shared_ptr<Model> model)
    : CacheManager(model) {
  const auto& decoder = model_->config_->model.decoder;
  if (decoder.sliding_window.has_value() && decoder.sliding_window->slide_inputs) {
    throw std::runtime_error(
        "Static Engine does not support sliding_window.slide_inputs; set slide_inputs to false "
        "or use Generator instead.");
  }
  if (SelectsWindowedKeyValueCache(*model_)) {
    WindowedKeyValueCache::ValidateModel(*model_);
    uses_windowed_kv_cache_ = true;
  }
}

bool StaticCacheManager::CanAllocate(const std::vector<std::shared_ptr<Request>>& requests) const {
  if (requests.empty() || requests.size() > MaxBatchSize()) {
    return false;
  }

  if (cache_allocated_requests_.empty()) {
    return true;
  }

  if (std::all_of(cache_allocated_requests_.begin(), cache_allocated_requests_.end(),
                  [](const std::shared_ptr<Request>& request) {
                    return IsTurnComplete(request->status_) ||
                           IsClosed(request->status_);
                  })) {
    return true;
  }

  return false;
}

void StaticCacheManager::Allocate(const std::vector<std::shared_ptr<Request>>& requests) {
  if (!CanAllocate(requests)) {
    throw std::runtime_error("StaticCacheManager cannot allocate the requested batch.");
  }

  if (!cache_allocated_requests_.empty()) {
    // CanAllocate already verified every resident request is TurnComplete or Closed; release the
    // previous batch's cache before allocating the replacement so two full caches need not coexist.
    Deallocate(cache_allocated_requests_);
  }

  if (!key_value_cache_) {
    auto request_with_max_max_sequence_length =
        std::max_element(
            requests.begin(), requests.end(),
            [](const std::shared_ptr<Request>& a, const std::shared_ptr<Request>& b) {
              return a->MaxSessionTokens() < b->MaxSessionTokens();
            });

    auto next_params = std::make_shared<GeneratorParams>(*model_);
    next_params->search.max_length = static_cast<int>(
        (*request_with_max_max_sequence_length)->MaxSessionTokens());
    next_params->search.batch_size = static_cast<int>(requests.size());

    auto next_state = std::make_unique<KeyValueCacheState>(*next_params, *model_);
    auto next_cache = model_->p_device_kvcache_->CreateKeyValueCache(*next_state);
    if (!next_cache)
      throw std::runtime_error("The selected execution provider did not create a KV cache for the static Engine.");
    if (next_cache->IsModelManaged()) {
      throw std::runtime_error(
          "Static Engine does not support model-managed KV caches. Use the Generator API for stateful "
          "execution-provider models, or use a model with exposed past/present KV cache tensors.");
    }
    next_cache->Add();

    params_ = std::move(next_params);
    key_value_cache_state_ = std::move(next_state);
    key_value_cache_ = std::move(next_cache);
  }

  for (const auto& request : requests) {
    cache_allocated_requests_.push_back(request);
  }
}

bool StaticCacheManager::SupportsDynamicBatching() const { return false; }

void StaticCacheManager::Step() {
  PrepareStepForRequests(cache_allocated_requests_);
}

void StaticCacheManager::PrepareStep(
    const std::vector<std::shared_ptr<Request>>& requests,
    ExecutionContext&) {
  PrepareStepForRequests(requests);
}

void StaticCacheManager::PrepareStepForRequests(
    const std::vector<std::shared_ptr<Request>>& requests) {
  const auto& source_requests = requests.empty() ? cache_allocated_requests_ : requests;
  auto request_with_max_sequence_length =
      std::max_element(
          cache_allocated_requests_.begin(), cache_allocated_requests_.end(),
          [](const std::shared_ptr<Request>& a, const std::shared_ptr<Request>& b) {
            return a->CurrentSequenceLength() < b->CurrentSequenceLength();
          });
  auto request_with_max_scheduled_tokens =
      std::max_element(
          source_requests.begin(), source_requests.end(),
          [](const std::shared_ptr<Request>& a, const std::shared_ptr<Request>& b) {
            return a->ScheduledTokenCount() < b->ScheduledTokenCount();
          });

  const int64_t max_sequence_length = (*request_with_max_sequence_length)->CurrentSequenceLength();
  const size_t max_scheduled_tokens = (*request_with_max_scheduled_tokens)->ScheduledTokenCount();
  if (max_scheduled_tokens == 0) {
    key_value_cache_->Update({}, static_cast<int>(max_sequence_length));
    return;
  }

  const bool is_prefill = std::any_of(
      source_requests.begin(), source_requests.end(),
      [](const std::shared_ptr<Request>& request) {
        return request->ScheduledTokenCount() > 0 && request->IsPrefill();
      });
  const size_t next_kv_width = ResolveKeyValueCacheSlotWidth(
      model_->config_->model.decoder, is_prefill, max_scheduled_tokens);
  key_value_cache_->Prepare({}, static_cast<int>(max_sequence_length), next_kv_width);
}

void StaticCacheManager::OnDecodeComplete() {
  if (key_value_cache_) {
    key_value_cache_->OnRunComplete();
  }
}

void StaticCacheManager::Deallocate(std::vector<std::shared_ptr<Request>>& requests) {
  if (std::set<std::shared_ptr<Request>>{requests.begin(), requests.end()} !=
      std::set<std::shared_ptr<Request>>{cache_allocated_requests_.begin(), cache_allocated_requests_.end()}) {
    throw std::runtime_error("Cannot dynamically deallocate statically batched requests.");
  }

  key_value_cache_.reset();
  key_value_cache_state_.reset();
  params_.reset();
  cache_allocated_requests_.clear();
}

void StaticCacheManager::ValidateRewind(
    const std::shared_ptr<Request>& request) const {
  if (!IsResident(request)) {
    return;
  }
  if (cache_allocated_requests_.size() != 1) {
    throw std::runtime_error(
        "Static Engine Request rewind requires exactly one resident "
        "Request because a row cannot be released independently from its "
        "shared contiguous cache allocation.");
  }
}

void StaticCacheManager::ReleaseForRewind(
    const std::shared_ptr<Request>& request) {
  ValidateRewind(request);
  if (!IsResident(request)) {
    return;
  }
  key_value_cache_.reset();
  key_value_cache_state_.reset();
  params_.reset();
  cache_allocated_requests_.clear();
}

void StaticCacheManager::DetachRequestForTeardown(
    const std::shared_ptr<Request>& request) noexcept {
  if (!IsResident(request)) {
    return;
  }

  // Static cache storage belongs to the whole batch. Engine teardown may therefore release the
  // complete batch when detaching any resident Request.
  key_value_cache_.reset();
  key_value_cache_state_.reset();
  params_.reset();
  cache_allocated_requests_.clear();
}

std::vector<std::shared_ptr<Request>> StaticCacheManager::AllocatedRequests() const {
  return cache_allocated_requests_;
}

bool StaticCacheManager::IsResident(const std::shared_ptr<Request>& request) const {
  return std::find(cache_allocated_requests_.begin(), cache_allocated_requests_.end(), request) !=
         cache_allocated_requests_.end();
}

PagedCacheManager::PagedCacheManager(std::shared_ptr<Model> model,
                                     size_t auxiliary_bytes_per_block,
                                     size_t auxiliary_reserved_memory_bytes,
                                     size_t optional_draft_checkpoint_bytes,
                                     size_t non_auxiliary_reserved_memory_bytes,
                                     std::optional<bool> recompute_preemption_enabled)
    : CacheManager(model),
      params_(std::make_shared<GeneratorParams>(*model_)),
      recompute_preemption_enabled_{recompute_preemption_enabled
                                        ? *recompute_preemption_enabled
                                        : ResolveEnginePreemptionOptions(*model_->config_).Enabled()} {
  if (model_->p_device_kvcache_->GetType() == DeviceType::AMDGPU &&
      model_->config_->engine.dynamic_batching->num_blocks.value_or(0) == 0) {
    throw std::invalid_argument("AMDGPU paged Engine requires an explicit positive num_blocks.");
  }
  has_auxiliary_state_ = auxiliary_bytes_per_block != 0 ||
                         auxiliary_reserved_memory_bytes != 0 ||
                         optional_draft_checkpoint_bytes != 0;
  if (non_auxiliary_reserved_memory_bytes >
      std::numeric_limits<size_t>::max() - auxiliary_reserved_memory_bytes) {
    throw std::overflow_error("Combined paged cache reserved memory overflows size_t.");
  }
  size_t reserved_memory_bytes =
      auxiliary_reserved_memory_bytes + non_auxiliary_reserved_memory_bytes;
  // The paged cache resolves its own paged_kv group. The fixed pool is created only when the
  // decoder manifest declares fixed state groups, so a dense paged model owns no pool and
  // the composite path degrades to paged-only. Its capacity matches the paged batch limit so paged
  // admission (bounded by max_batch_size) can never outrun fixed slots.
  ModelStateManifest manifest{model->config_->model.decoder};
  const bool target_mapped_prefix =
      auxiliary_bytes_per_block != 0 && ResolvePrefixCachingEnabled(model, auxiliary_bytes_per_block);
  if (target_mapped_prefix) {
    const auto& batching = *model_->config_->engine.dynamic_batching;
    const auto& limits = batching.snapshot_cache;
    draft_checkpoint_capacity_ = std::min(batching.dflash2_max_snapshots, batching.max_batch_size);
    if (batching.max_snapshots) {
      draft_checkpoint_capacity_ = std::min(draft_checkpoint_capacity_, *batching.max_snapshots);
    }
    const size_t window_bytes = PagedWindowPrefixCheckpointBytes(model_);
    if (window_bytes != 0 && limits.vram_bytes != 0 &&
        model_->p_device_kvcache_->GetType() != DeviceType::CUDA) {
      throw std::runtime_error("A VRAM prefix snapshot budget requires a CUDA device.");
    }
    if (window_bytes != 0) {
      draft_checkpoint_vram_bytes_ =
          std::min(draft_checkpoint_capacity_, limits.vram_bytes / window_bytes) * window_bytes;
    }
    if (draft_checkpoint_vram_bytes_ > std::numeric_limits<size_t>::max() - auxiliary_reserved_memory_bytes) {
      throw std::overflow_error("Prefix snapshot reservation overflows size_t.");
    }
    auxiliary_reserved_memory_bytes += draft_checkpoint_vram_bytes_;
  }
  const bool hybrid_prefix_caching =
      ResolvePrefixCachingEnabled(model, auxiliary_bytes_per_block) &&
      manifest.HasFixedStateGroups();
  size_t prefix_checkpoint_capacity = 0;
  if (manifest.HasFixedStateGroups()) {
    prefix_checkpoint_capacity =
        hybrid_prefix_caching
            ? model_->config_->engine.dynamic_batching->max_batch_size
            : 0;
    auto fixed_state_pool = std::make_unique<FixedStatePool>(
        model, model_->config_->engine.dynamic_batching->max_batch_size,
        prefix_checkpoint_capacity);
    fixed_state_pool_ = std::move(fixed_state_pool);
  }
  if (optional_draft_checkpoint_bytes != 0 && hybrid_prefix_caching &&
      auxiliary_bytes_per_block == 0) {
    const auto& batching = *model_->config_->engine.dynamic_batching;
    const auto& limits = batching.snapshot_cache;
    const bool device_resident = model_->p_device_kvcache_->GetType() == DeviceType::WEBGPU ||
                                 !limits.Configured();
    size_t count = std::min(batching.dflash2_max_snapshots, prefix_checkpoint_capacity);
    if (batching.max_snapshots) {
      count = std::min(count, *batching.max_snapshots);
    }
    if (!device_resident && limits.vram_bytes != 0 && model_->p_device_kvcache_->GetType() != DeviceType::CUDA) {
      throw std::runtime_error("A VRAM prefix snapshot budget requires a CUDA device.");
    }
    const size_t target_block_bytes = PagedKeyValueCacheBytesPerBlock(model_);
    size_t budget = 0;
    if (batching.num_blocks) {
      if (*batching.num_blocks <= std::numeric_limits<size_t>::max() / target_block_bytes) {
        budget = *batching.num_blocks * target_block_bytes;
      }
    } else {
      size_t free_bytes = 0, total_bytes = 0;
      model_->p_device_kvcache_->GetAvailableMemory(free_bytes, total_bytes);
      if (batching.device_memory_budget_bytes) {
        if (!model_->device_memory_budget_initial_free_bytes_) {
          throw std::runtime_error("device_memory_budget_bytes must be configured before loading the model.");
        }
        budget = DeviceMemoryBudgetAvailableBytes(
            *batching.device_memory_budget_bytes,
            *model_->device_memory_budget_initial_free_bytes_, free_bytes,
            batching.device_memory_headroom_bytes);
      } else {
        budget = PagedCacheMemoryBudget(free_bytes, *batching.gpu_utilization_factor);
      }
    }
    size_t available = budget;
    for (const size_t reserved : {reserved_memory_bytes,
                                  PagedCacheCaptureBlockTableBytes(model_), target_block_bytes}) {
      available -= std::min(available, reserved);
    }
    const size_t device_count = std::min(count, available / optional_draft_checkpoint_bytes);
    const size_t vram_count = device_resident ? device_count
                                              : std::min(device_count, limits.vram_bytes / optional_draft_checkpoint_bytes);
    draft_checkpoint_vram_bytes_ = vram_count * optional_draft_checkpoint_bytes;
    reserved_memory_bytes += draft_checkpoint_vram_bytes_;
    const size_t ram_count = limits.ram_bytes / optional_draft_checkpoint_bytes;
    const size_t disk_count = limits.disk_bytes / optional_draft_checkpoint_bytes;
    const size_t host_count =
        ram_count > std::numeric_limits<size_t>::max() - disk_count
            ? std::numeric_limits<size_t>::max()
            : ram_count + disk_count;
    const size_t tier_count =
        vram_count > std::numeric_limits<size_t>::max() - host_count
            ? std::numeric_limits<size_t>::max()
            : vram_count + host_count;
    draft_checkpoint_capacity_ = device_resident ? vram_count : std::min(count, tier_count);
  }
  // Size the primary and auxiliary paged caches from one memory budget. The fixed pool above is
  // already reflected in the free-memory query used by the paged cache.
  key_value_cache_ = std::make_unique<PagedKeyValueCache>(
      model, auxiliary_bytes_per_block, reserved_memory_bytes,
      hybrid_prefix_caching, prefix_checkpoint_capacity);
  if (optional_draft_checkpoint_bytes != 0 && g_log.enabled) {
    const auto& batching = *model_->config_->engine.dynamic_batching;
    const size_t target_blocks = key_value_cache_->Snapshot().total_blocks;
    Log("engine_cache",
        "DFlash 2 snapshots: requested=%zu, effective=%zu; target cache: blocks=%zu, "
        "block_size=%zu, bytes=%zu; draft snapshot reservation: bytes=%zu",
        batching.dflash2_max_snapshots,
        draft_checkpoint_capacity_, target_blocks,
        static_cast<size_t>(batching.block_size),
        target_blocks * PagedKeyValueCacheBytesPerBlock(model_),
        draft_checkpoint_vram_bytes_);
  }
  key_value_cache_state_ = std::make_unique<KeyValueCacheState>(*params_, *model_);
}

std::shared_ptr<const PrefixCacheMatch> PagedCacheManager::MatchPrefix(
    const Request& request) {
  if (!key_value_cache_->PrefixCachingEnabled()) {
    return nullptr;
  }
  const auto tokens = request.PrefixTokensCpu();
  if (tokens.size() <= 1) {
    return nullptr;
  }
  auto match = key_value_cache_->MatchPrefix(tokens, tokens.size() - 1);
  if (!match.Empty() && fixed_state_pool_ &&
      !match.fixed_state_checkpoint) {
    throw std::logic_error(
        "A hybrid prefix match has no fixed state checkpoint.");
  }
  return match.Empty()
             ? nullptr
             : std::make_shared<const PrefixCacheMatch>(std::move(match));
}

void PagedCacheManager::SealCommittedBlocks(const StepPlan& plan) {
  if (!key_value_cache_->PrefixCachingEnabled()) {
    return;
  }
  for (const auto& entry : plan.requests) {
    if ((fixed_state_pool_ && !entry.is_prefill) ||
        !key_value_cache_->CanSealCommittedBlocks(entry.request_id)) {
      continue;
    }
    const auto tokens = entry.request->PrefixTokensCpu();
    if (!fixed_state_pool_) {
      key_value_cache_->SealCommittedBlocks(
          entry.request_id, tokens);
      continue;
    }
    if (!key_value_cache_->CanSealPrefixCheckpoint(
            entry.request_id, entry.target_cache_slots, tokens)) {
      continue;
    }
    if (fixed_state_pool_->AvailablePrefixCheckpoints() == 0) {
      // Prefix matching always leaves the request's final prompt token to execute. A checkpoint at
      // the exact prompt boundary therefore cannot serve an identical replay. Keep the newest
      // earlier checkpoint instead of reclaiming it when the checkpoint pool is full.
      if (entry.target_cache_slots ==
          static_cast<size_t>(entry.sequence_length_before)) {
        continue;
      }
      if (!key_value_cache_->ReclaimablePrefixCheckpoint(entry.request_id)) {
        continue;
      }
    }
    key_value_cache_->SealCheckpointedPrefix(
        entry.request_id, tokens, entry.target_cache_slots,
        [this, request_id = entry.request_id] {
          const auto* replacement =
              fixed_state_pool_->AvailablePrefixCheckpoints() == 0
                  ? key_value_cache_->ReclaimablePrefixCheckpoint(request_id)
                  : nullptr;
          return fixed_state_pool_->CapturePrefixCheckpoint(
              request_id, replacement, [this, replacement] {
                if (!key_value_cache_->ReclaimPrefixCheckpoint(replacement)) {
                  throw std::logic_error("A selected prefix checkpoint could not be reclaimed.");
                }
              });
        });
  }
}

bool PagedCacheManager::CanAllocate(const std::vector<std::shared_ptr<Request>>& requests) const {
  if (cache_allocated_requests_.size() + requests.size() > model_->config_->engine.dynamic_batching->max_batch_size) {
    return false;
  }

  for (auto& request : requests) {
    if (!key_value_cache_->CanAdd(request)) {
      return false;
    }
  }

  return true;
}

void PagedCacheManager::Allocate(const std::vector<std::shared_ptr<Request>>& requests) {
  if (fixed_state_pool_) {
    throw std::logic_error(
        "Composite models require transactional cache allocation.");
  }
  for (auto& request : requests) {
    cache_allocated_requests_.push_back(request);
    key_value_cache_->Add(request);
  }
}

void PagedCacheManager::Step() {
  if (fixed_state_pool_) {
    throw std::logic_error(
        "Composite models require transactional cache steps.");
  }
  for (auto& request : cache_allocated_requests_) {
    if (IsTurnComplete(request->status_)) {
      continue;
    }

    if (!key_value_cache_->CanAppendTokens(request)) {
      throw std::runtime_error("Cannot append tokens to request that is not ready.");
    }

    key_value_cache_->AppendTokens(request);
  }

  key_value_cache_->UpdateState(*key_value_cache_state_, cache_allocated_requests_);
}

void PagedCacheManager::PrepareStep(
    const std::vector<std::shared_ptr<Request>>& requests,
    ExecutionContext& context) {
  if (!context.cache_reservation) {
    Step();
    return;
  }
  if (!context.plan) {
    throw std::logic_error("Transactional cache preparation requires a step plan.");
  }

  key_value_cache_->UpdateState(*key_value_cache_state_,
                                requests,
                                *context.cache_reservation,
                                context.plan->proposed_block_table_columns);
}

void PagedCacheManager::Deallocate(std::vector<std::shared_ptr<Request>>& requests) {
  // Removal and reaping release paged and fixed ownership together, mirroring how the transaction
  // committed them together. Only requests that actually own committed state are touched; a request
  // that was queued but never committed owns neither and is skipped so HandleFor cannot throw.
  std::vector<std::shared_ptr<Request>> allocated_to_remove;
  allocated_to_remove.reserve(requests.size());
  std::vector<FixedStateSlotHandle> fixed_handles;
  if (fixed_state_pool_) {
    fixed_handles.reserve(requests.size());
  }
  for (const auto& request : requests) {
    if (std::find(cache_allocated_requests_.begin(),
                  cache_allocated_requests_.end(),
                  request) == cache_allocated_requests_.end()) {
      continue;
    }
    if (std::find(allocated_to_remove.begin(),
                  allocated_to_remove.end(),
                  request) != allocated_to_remove.end()) {
      continue;
    }
    allocated_to_remove.push_back(request);
    if (fixed_state_pool_) {
      // A committed allocation always owns a committed fixed slot (they are published together), so
      // this handle resolves; collect them all before releasing so a stale handle cannot leave the
      // two states partially released.
      fixed_handles.push_back(fixed_state_pool_->HandleFor(request.get()));
    }
  }

  // Validate every ownership system before releasing the first resource. Publication below is
  // allocation-free and noexcept. Any disagreement during publication is an impossible invariant
  // violation and terminates rather than silently orphaning one ownership system.
  for (const auto& handle : fixed_handles) {
    fixed_state_pool_->ValidateRelease(handle);
  }
  for (const auto& request : allocated_to_remove) {
    key_value_cache_->ValidateRemove(request.get());
  }

  for (const auto& handle : fixed_handles) {
    fixed_state_pool_->ReleaseValidated(handle);
  }
  for (const auto& request : allocated_to_remove) {
    key_value_cache_->RemoveValidated(request.get());
  }

  cache_allocated_requests_.erase(
      std::remove_if(cache_allocated_requests_.begin(), cache_allocated_requests_.end(),
                     [&allocated_to_remove](const std::shared_ptr<Request>& request) {
                       return std::find(allocated_to_remove.begin(),
                                        allocated_to_remove.end(),
                                        request) != allocated_to_remove.end();
                     }),
      cache_allocated_requests_.end());
}

void PagedCacheManager::ValidateRewind(
    const std::shared_ptr<Request>& request) const {
  if (!IsResident(request)) {
    return;
  }
  key_value_cache_->ValidateRemove(request.get());
  if (fixed_state_pool_) {
    fixed_state_pool_->ValidateRelease(
        fixed_state_pool_->HandleFor(request.get()));
  }
}

void PagedCacheManager::ReleaseForRewind(
    const std::shared_ptr<Request>& request) {
  ValidateRewind(request);
  ReleaseForRewindValidated(request);
}

void PagedCacheManager::ReleaseForRewindValidated(
    const std::shared_ptr<Request>& request) noexcept {
  if (!IsResident(request)) {
    return;
  }
  // Deallocate builds temporary vectors; rewind publishes only after auxiliary state is released.
  // The single-request path uses the already validated no-throw release primitives instead.
  if (fixed_state_pool_) {
    fixed_state_pool_->ReleaseValidated(fixed_state_pool_->HandleFor(request.get()));
  }
  key_value_cache_->RemoveValidated(request.get());
  cache_allocated_requests_.erase(
      std::remove(cache_allocated_requests_.begin(), cache_allocated_requests_.end(), request),
      cache_allocated_requests_.end());
}

void PagedCacheManager::CommitPreemption(
    const std::shared_ptr<Request>& request) noexcept {
  assert(SupportsRecomputePreemption());
  assert(IsResident(request));
  assert(request->CanSuspendForRecompute());
  ReleaseForRewindValidated(request);
  request->SuspendForRecompute();
}

void PagedCacheManager::DetachRequestForTeardown(
    const std::shared_ptr<Request>& request) noexcept {
  if (std::find(cache_allocated_requests_.begin(),
                cache_allocated_requests_.end(),
                request) == cache_allocated_requests_.end()) {
    return;
  }

  // Engine teardown invalidates every resident Request, so release the complete paged and fixed
  // cache state at once rather than walking ownership systems that cannot be used again.
  fixed_state_pool_.reset();
  key_value_cache_.reset();
  key_value_cache_state_.reset();
  params_.reset();
  cache_allocated_requests_.clear();
}

bool PagedCacheManager::SupportsDynamicBatching() const { return true; }

size_t PagedCacheManager::MaxQueryTokensPerRequest() const {
  // Fixed state stores one row per request and commits the state after the complete query, so it
  // does not constrain prefill length. Prefix checkpoints are attached only when that committed
  // endpoint is block-aligned; they must not reduce the model's configured prefill chunk.
  return key_value_cache_->MaxQueryTokensPerRequest();
}

size_t PagedCacheManager::MaxDraftTokensPerStep() const {
  if (recompute_preemption_enabled_) {
    return 0;
  }
  // Recurrent state can only be replayed through the compact transitions the operators captured.
  // Without fixed state the paged KV boundary alone decides, and any tail slot can be left
  // uncommitted.
  const bool tree_mode = model_->config_->model.dflash2.tree_budget > 0;
  size_t limit = MaxDraftTokensPerStepCeiling(tree_mode);
  if (fixed_state_pool_) {
    const size_t cap = fixed_state_pool_->StateUpdateCapacity();
    limit = std::min(limit, tree_mode ? (cap > 0 ? cap - 1 : 0) : cap);
  }
  if (const size_t query_cap = MaxQueryTokensPerRequest(); query_cap != 0) {
    limit = std::min(limit, query_cap - 1);
  }
  return limit;
}

size_t PagedCacheManager::MaxDraftTreeTokensPerStep() const {
  if (recompute_preemption_enabled_) {
    return 0;
  }
  const auto device_type = model_->p_device_kvcache_->GetType();
  // Both accepted-node KV compaction and fixed-state replay are implemented on CPU and CUDA.
  if (device_type != DeviceType::CPU && device_type != DeviceType::CUDA) {
    return 0;
  }
  size_t limit = kMaxDraftTokensPerStep;
  if (fixed_state_pool_) {
    // Tree replay must consume the accepted node indices for every fixed-state group.
    if (!fixed_state_pool_->SupportsTreeReplay()) {
      return 0;
    }
    const size_t cap = fixed_state_pool_->StateUpdateCapacity();
    limit = std::min(limit, cap > 0 ? cap - 1 : 0);
  }
  if (const size_t query_cap = MaxQueryTokensPerRequest(); query_cap != 0) {
    limit = std::min(limit, query_cap - 1);
  }
  return limit;
}

std::vector<std::shared_ptr<Request>> PagedCacheManager::AllocatedRequests() const {
  return cache_allocated_requests_;
}

bool PagedCacheManager::IsResident(const std::shared_ptr<Request>& request) const {
  return key_value_cache_->OwnsRequest(request.get());
}

StepPlanningResult PagedCacheManager::PlanStepResources(StepPlan& plan) const {
  plan.fixed_state = {};
  if (fixed_state_pool_) {
    const bool has_chunk = std::any_of(
        plan.requests.begin(), plan.requests.end(),
        [](const RequestStepPlan& entry) {
          return entry.is_prefill || entry.ReadsSeveralCommittedTokens();
        });
    const bool has_drafts = std::any_of(
        plan.requests.begin(), plan.requests.end(),
        [](const RequestStepPlan& entry) { return entry.draft_token_count != 0; });
    if (has_chunk && has_drafts) {
      // Packed recurrent operators cannot capture intermediate draft checkpoints while a prefill
      // chunk or a decode row reading several committed tokens shares the step. The dynamic
      // scheduler already plans such steps without drafts; removing them here keeps any other plan
      // from displacing a request that the actual mixed step has room to execute.
      for (auto& entry : plan.requests) {
        entry.unprocessed_token_count -= entry.draft_token_count;
        entry.target_cache_slots -= entry.draft_token_count;
        entry.draft_token_count = 0;
      }
    }
  }
  auto result = key_value_cache_->PlanStepResources(plan);
  if (!fixed_state_pool_) {
    return result;
  }

  // Paged and fixed ownership advance together at commit, so their committed counts must agree
  // between steps. A divergence means a prior commit or removal left them out of step.
  // Uses cheap pool accessors (no per-step snapshot allocation) since planning runs every step.
  if (fixed_state_pool_->CommittedSlotCount() != cache_allocated_requests_.size()) {
    throw StepPlanningConsistencyError(
        "Paged and fixed state committed ownership counts differ.");
  }
  for (const auto& request : cache_allocated_requests_) {
    const auto fixed_state =
        fixed_state_pool_->CommittedState(request.get());
    if (!fixed_state) {
      throw StepPlanningConsistencyError(
          "A paged cache resident has no committed fixed state slot.");
    }
    const auto processed_tokens = request->ProcessedSequenceLength();
    if (processed_tokens < 0 ||
        key_value_cache_->CommittedSlots(request.get()) !=
            static_cast<size_t>(processed_tokens) ||
        fixed_state->committed_tokens !=
            static_cast<uint64_t>(processed_tokens)) {
      throw StepPlanningConsistencyError(
          "A resident request and its decoder state have different committed token boundaries.");
    }
  }
  if (!result.executable) {
    return result;
  }

  size_t new_slot_count = 0;
  for (const auto& entry : plan.requests) {
    // Cross-check per-request ownership against the fixed pool: a resident must own a committed
    // fixed slot and a new admission must not. This catches drift between the paged planner's
    // membership decision and fixed ownership before the reservation is built.
    const bool owns_fixed_slot =
        fixed_state_pool_->OwnsCommittedSlot(entry.request_id);
    if (entry.newly_admitted == owns_fixed_slot) {
      throw StepPlanningConsistencyError(
          "Fixed state ownership does not match the paged step plan membership.");
    }
    if (entry.newly_admitted) {
      ++new_slot_count;
    }
  }
  // Paged admission is bounded by max_batch_size, which equals fixed capacity, so this always holds;
  // a violation would mean paged and fixed capacity accounting diverged and is a logic error.
  if (new_slot_count > fixed_state_pool_->AvailableSlots()) {
    throw StepPlanningConsistencyError(
        "Paged planning selected more admissions than fixed state can reserve.");
  }
  const bool capture_state_updates = std::any_of(
      plan.requests.begin(), plan.requests.end(),
      [](const RequestStepPlan& entry) { return entry.draft_token_count != 0; });
  if (capture_state_updates && !fixed_state_pool_->SupportsStateUpdates()) {
    throw std::logic_error(
        "Planned draft verification on a model whose fixed state declares no compact updates.");
  }
  plan.fixed_state = FixedStateResourcePlan{
      true,
      plan.requests.size(),
      new_slot_count,
      fixed_state_pool_->PlannedStagingBytes(
          plan.requests.size(), capture_state_updates),
  };
  return result;
}

StepPlanningResult PagedCacheManager::PlanStepAfterReleasing(
    StepPlan& plan, std::span<const std::shared_ptr<Request>> requests) const {
  if (!SupportsRecomputePreemption()) {
    throw StepPlanningConsistencyError(
        "Recompute preemption requires full-attention paged KV without fixed or auxiliary state.");
  }
  std::vector<const void*> request_ids;
  request_ids.reserve(requests.size());
  for (const auto& request : requests) {
    if (!request || !IsResident(request) ||
        key_value_cache_->CommittedSlots(request.get()) !=
            static_cast<size_t>(request->ProcessedSequenceLength())) {
      throw StepPlanningConsistencyError(
          "Preemption request and committed cache ownership disagree.");
    }
    ValidateRewind(request);
    request_ids.push_back(request.get());
  }
  plan.fixed_state = {};
  return key_value_cache_->PlanStepResources(plan, request_ids);
}

void PagedCacheManager::OrderStepForExecution(StepPlan& plan) const {
  if (!fixed_state_pool_ ||
      std::any_of(plan.requests.begin(), plan.requests.end(),
                  [](const RequestStepPlan& entry) { return entry.newly_admitted; })) {
    return;
  }

  std::sort(plan.requests.begin(), plan.requests.end(),
            [this](const RequestStepPlan& left, const RequestStepPlan& right) {
              const auto left_state = fixed_state_pool_->CommittedState(left.request_id);
              const auto right_state = fixed_state_pool_->CommittedState(right.request_id);
              if (!left_state || !right_state) {
                throw StepPlanningConsistencyError(
                    "Cannot order a resident batch with missing fixed state.");
              }
              return left_state->handle.slot < right_state->handle.slot;
            });
}

std::unique_ptr<CacheStepReservation> PagedCacheManager::ReserveStep(const StepPlan& plan) {
  return std::make_unique<CompositeCacheStepReservation>(
      *key_value_cache_, fixed_state_pool_.get(), cache_allocated_requests_, plan);
}

}  // namespace Generators
