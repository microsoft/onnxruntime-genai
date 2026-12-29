// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once
#include "paged-prefix-checkpoint.h"

#include <algorithm>
#include <stdint.h>
#include <memory>
#include <stdexcept>
#include <vector>
#include <list>

#include "../cuda_vmm_paged_tensor.h"
#include "../models/model_state_manifest.h"
#include "../models/paged_cache_graph.h"
#include "block.h"
#include "engine_invariants.h"
#include "paged_cache_reservation.h"
#include "prefix_cache.h"
#include "request.h"
#include "step_plan.h"

namespace Generators {

inline constexpr size_t kMinGraphBlockTableColumns = 8;

// The per-layer key or value side buffer the paged cache binds next to the payload: the "<cache>_side" plane a graph
// declares for a runtime KV format, or else the configured past/present scale cache. Throws when
// only one half of a side-plane pair is declared, or when a configured scale cache input or output is missing.
struct PagedSideBinding {
  std::string input_name;
  std::string output_name;
  bool present = false;
  bool is_auto_side = false;
};
PagedSideBinding ResolvePagedKeyValueSideBinding(const Config::Model::Decoder& decoder,
                                                 const ModelStateMetadata& metadata, int layer_id, bool is_key);

// Values one (token, kv_head) row of a side buffer holds: 1 for rank 3 [num_blocks, block_size, kv_heads], the last
// dimension for rank 4. Throws for another rank or a last dimension that is not static and positive.
int64_t PagedSideExtent(const std::vector<int64_t>& shape, const std::string& name);

// Owns the transient tensor handles; the cache owns the storage they alias.
class PagedHostPayloadViews {
 public:
  void Bind(std::span<std::pair<OrtValue*, OrtValue*>> cache,
            const OrtValue& block_table, size_t capacity,
            PagedHostViewMode mode = PagedHostViewMode::PowerOfTwo);

 private:
  size_t blocks_{};
  std::vector<std::unique_ptr<OrtValue>> views_;
};

inline size_t GetGraphBlockTableColumns(size_t max_blocks, size_t max_columns) {
  if (max_columns == 0) {
    throw std::runtime_error("Graph block-table capacity must be non-zero.");
  }

  size_t columns = std::min(kMinGraphBlockTableColumns, max_columns);
  while (columns < max_blocks) {
    if (columns > max_columns / 2) {
      return max_columns;
    }
    columns *= 2;
  }
  return columns;
}

// Shared automatic-sizing budget, including the fragmentation allowance.
size_t PagedCacheMemoryBudget(size_t available_memory_bytes, float gpu_utilization_factor);

// Remaining startup allowance, clamped to free device memory, minus explicit profiled headroom.
size_t DeviceMemoryBudgetAvailableBytes(uint64_t budget_bytes,
                                        size_t initial_free_bytes,
                                        size_t available_memory_bytes,
                                        std::optional<uint64_t> headroom_bytes);

// Block capacity from an already resolved cache budget, without another fragmentation allowance.
size_t ComputePagedBlockCapacityFromBudget(size_t budget_bytes,
                                           size_t reserved_memory_bytes,
                                           size_t primary_bytes_per_block,
                                           size_t auxiliary_bytes_per_block = 0);

// Blocks the target pool can hold in `available_memory_bytes`, after a fragmentation allowance and
// the caller's utilization factor. `primary_bytes_per_block` is the target's own cost for one block
// across all full-attention layers -- use PagedKeyValueCacheBytesPerBlock() to obtain it, so that
// physical head widths and per-token scale caches are both accounted for. `auxiliary_bytes_per_block`
// is what a second pool sized per target block (an MTP head, a full-attention block drafter) adds,
// and `reserved_memory_bytes` is fixed state that is taken off the top before the division.
size_t ComputePagedBlockCapacityFromBytes(size_t available_memory_bytes,
                                          float gpu_utilization_factor,
                                          size_t reserved_memory_bytes,
                                          size_t primary_bytes_per_block,
                                          size_t auxiliary_bytes_per_block = 0);

// Resolves an explicitly configured engine.dynamic_batching.num_blocks into the target pool's
// block count. num_blocks is the whole paged budget: an Engine-hosted MTP head is given the same
// block count as the target, so the target pool shrinks until both pools together cost what the
// configured count would have cost on its own. A fixed auxiliary reserve is also deducted before
// the remaining budget is divided among the per-block allocations.
size_t ResolveConfiguredPagedBlockCount(size_t configured_num_blocks,
                                        size_t primary_bytes_per_block,
                                        size_t auxiliary_bytes_per_block,
                                        size_t auxiliary_reserved_memory_bytes = 0);

// Bytes one block costs across every full-attention layer of the target's paged group: the key and
// value caches at the physical trailing width the graph declares (which is head_size/2 for a
// 4-bit packed cache, not head_size), plus the per-token scale caches when the model binds them.
// Ring-backed windowed layers are excluded because their storage is sized separately. Explicit
// prefix caching retains windowed layers in full paged storage and includes them in this cost.
size_t PagedKeyValueCacheBytesPerBlock(const std::shared_ptr<Model>& model);

size_t PagedWindowPrefixCheckpointBytes(const std::shared_ptr<Model>& model);

size_t PagedCacheCaptureBlockTableBytes(const std::shared_ptr<Model>& model);

// Resolves the configured prefix-cache flag, retention capacity, and target/auxiliary layout into
// one policy shared by paged block retention and hybrid fixed-state checkpoint allocation.
bool ResolvePrefixCachingEnabled(const std::shared_ptr<Model>& model,
                                 size_t auxiliary_bytes_per_block);

/*
 * PagedKeyValueCache manages a paged key-value cache for models that use the PagedAttention operator.
 * The cache is divided into blocks, each containing a fixed number of slots. Each slot holds
 * the key and value vectors for a single token across all attention heads.
 * The cache is allocated on a device (e.g., GPU) and is shared across multiple requests.
 * Requests can be added to the cache, and blocks are allocated as needed. The cache
 * supports appending tokens to existing requests and removing requests from the cache.
 * The cache also provides methods to retrieve the current key-value cache and block tables
 * for all requests.
 */
struct PagedKeyValueCache {
 public:
  explicit PagedKeyValueCache(std::shared_ptr<Model> model,
                              size_t auxiliary_bytes_per_block = 0,
                              size_t auxiliary_reserved_memory_bytes = 0,
                              bool requires_prefix_checkpoint = false,
                              size_t max_prefix_checkpoints = 0);
  ~PagedKeyValueCache();

  bool CanAdd(std::shared_ptr<Request> request) const;

  void Add(std::shared_ptr<Request> request);

  bool CanAppendTokens(std::shared_ptr<Request> request) const;

  void AppendTokens(std::shared_ptr<Request> request);

  void Remove(std::shared_ptr<Request> request);
  void ValidateRemove(const void* request_id) const;
  void RemoveValidated(const void* request_id) noexcept;
  bool OwnsRequest(const void* request_id) const noexcept;
  size_t CommittedSlots(const void* request_id) const;

  PagedCacheReservation Reserve(std::span<const PagedCacheReservationRequest> requests);

  PrefixCacheMatch MatchPrefix(std::span<const int32_t> tokens,
                               size_t max_adoptable_tokens);
  void RecordPrefixAdoptions(
      const PagedCacheReservation& reservation) noexcept;
  void RecordDeferredPrefixMatches(size_t count) noexcept;
  void RecordPrefixPublicationRefusal() noexcept;
  bool CanSealCommittedBlocks(const void* request_id) const;
  void SealCommittedBlocks(const void* request_id,
                           std::span<const int32_t> tokens,
                           std::shared_ptr<const FixedStatePrefixCheckpoint> checkpoint = nullptr);
  void SealCheckpointedPrefix(
      const void* request_id, std::span<const int32_t> tokens, size_t token_count,
      const std::function<std::shared_ptr<const FixedStatePrefixCheckpoint>()>& capture_checkpoint);
  bool CanSealPrefixCheckpoint(const void* request_id,
                               size_t token_count,
                               std::span<const int32_t> tokens);
  bool CanAttachPrefixCheckpoint(const void* request_id,
                                 size_t token_count) const;
  bool AttachPrefixCheckpoint(
      const void* request_id,
      std::shared_ptr<const FixedStatePrefixCheckpoint> checkpoint);
  std::optional<DraftPrefixBoundary> DraftBoundary(const void* request_id,
                                                   size_t token_count) const;
  bool AttachDraftCheckpoint(const DraftPrefixBoundary& boundary,
                             std::shared_ptr<const Dflash2PrefixCheckpoint> checkpoint);
  void DropUnleasedDraftCheckpoints();
  size_t ReclaimPrefixCheckpoints(size_t checkpoints_needed);
  bool ReclaimPrefixCheckpoint(const FixedStatePrefixCheckpoint* checkpoint);
  size_t ReclaimablePrefixCheckpoints() const;
  const FixedStatePrefixCheckpoint* ReclaimablePrefixCheckpoint(
      const void* request_id = nullptr) const;
  bool PrefixCachingEnabled() const;
  bool WindowPrefixSnapshotEnabled() const { return PrefixCachingEnabled() && Windowed(); }
  void InitializeSnapshotCache(std::shared_ptr<PrefixSnapshotCache> cache) {
    prefix_snapshot_cache_ = std::move(cache);
  }
  std::span<const std::shared_ptr<Block>> RequestBlocks(const void* request_id) const;
  // See CacheManager.
  std::pair<OrtValue*, OrtValue*> LayerKeyValueTensors(int layer) const;
  std::vector<int32_t> ReserveScratchBlocks(size_t count);
  std::shared_ptr<const PagedWindowPrefixCheckpoint> CaptureWindowPrefix(
      const void* request_id, size_t token_count, bool preserve_existing = false);
  void RestoreWindowPrefix(const void* request_id, const PrefixCacheMatch& match,
                           const PagedCacheReservation& reservation);
  bool RequiresPrefixCheckpoint() const;
  size_t BlockSize() const { return block_pool_->BlockSize(); }
  size_t MaxRequestBlockCount() const {
    return max_block_table_columns_ == 0
               ? block_pool_->Capacity()
               : std::min(block_pool_->Capacity(), max_block_table_columns_);
  }
  const PrefixCacheMetrics& PrefixMetrics() const;

  // Selects the active and pending requests whose immediate cache growth fits this step.
  StepPlanningResult PlanStepResources(StepPlan& plan) const;

  // Returns the K, V cache.
  std::vector<std::pair<OrtValue*, OrtValue*>> Cache();

  std::vector<std::pair<const char*, const char*>> Names();

  std::vector<std::pair<const char*, const char*>> OutputNames();

  // Shape: [batch_size, max_num_blocks_per_sequence]
  // Assume that the block tables are requested for 3 sequences
  // Assume the block tables for given sequence / requests are:
  // {
  //   [0, 1, 2],
  //   [3, 7, 9],
  //   [4, 5, 6, 8]
  // }
  // Invoking this function will return the block tables as:
  // [ [0, 1, 2, -1],
  //   [3, 7, 9, -1],
  //   [4, 5, 6, 8] ]
  //
  // This implies that the sequence in the first request has its kv cache stored in blocks with ids [0, 1, 2],
  // the sequence in the second request has its kv cache stored in blocks with ids [3, 7, 9], and
  // the sequence in the third request has its kv cache stored in blocks with ids [4, 5, 6, 8].
  // -1 is used to pad the block tables to the max blocks per sequence from the given sequences.
  // The order of the block tables is based on the order the provided requests.
  std::pair<OrtValue*, const char*> BlockTables(const std::vector<std::shared_ptr<Request>>& requests);
  std::pair<OrtValue*, const char*> BlockTables(
      const std::vector<std::shared_ptr<Request>>& requests,
      const PagedCacheReservation& reservation,
      size_t columns);

  // Block table for the sliding-window layers, same shape as BlockTables() but filled by repeating
  // each request's ring of blocks: column j holds ring[j % ring_blocks]. The operator indexes it
  // with the token's true position, so position p resolves to slot p % (ring_blocks * block_size)
  // and positions that have fallen out of the window are overwritten in place.
  //
  //   ring = [5, 9], block_size = 4, so the table is
  //   [5, 9, 5, 9, 5, 9, ...]
  //
  // With explicit prefix caching, returns the primary table under the windowed input name instead:
  // both layer types retain the same immutable prefix blocks.
  std::pair<OrtValue*, const char*> WindowBlockTables(const std::vector<std::shared_ptr<Request>>& requests);
  std::pair<OrtValue*, const char*> WindowBlockTables(
      const std::vector<std::shared_ptr<Request>>& requests,
      const PagedCacheReservation& reservation,
      size_t columns);

  // Number of columns in the block table handed to the model on the most recent BlockTables() call.
  // With graph capture this is a bucketed capacity rather than the exact longest table, so the shape
  // is stable across steps; it also bounds the KV length any sequence in the batch can reach, which
  // is what `attention_metadata` has to report for a captured step.
  size_t BlockTableColumns() const { return block_table_columns_; }
  size_t MaxBlockTableColumns() const { return max_block_table_columns_; }
  size_t MaxBlockTableRows() const { return max_block_table_rows_; }
  bool GraphCaptureEnabled() const { return graph_capture_; }
  size_t MaxQueryTokensPerRequest() const {
    return Windowed() ? window_live_span_ - window_size_ + 1 : 0;
  }

  void UpdateState(State& state, const std::vector<std::shared_ptr<Request>>& requests);
  void UpdateState(State& state,
                   const std::vector<std::shared_ptr<Request>>& requests,
                   const PagedCacheReservation& reservation,
                   size_t columns);

  // Captures an immutable snapshot of the cache's block accounting (free/allocated blocks, and per
  // request block ids and used/empty slots) for invariant validation and state inspection. The
  // snapshot copies out the state and holds no reference into the cache.
  PagedCacheSnapshot Snapshot() const;
  PagedCacheSnapshot Snapshot(const PagedCacheReservation& reservation) const;
  DeviceInterface* KvCacheDevice() const { return model_->p_device_kvcache_; }
  void AppendTreeCompactionDescs(const void* request_id,
                                 size_t past_slots,
                                 std::span<const int32_t> accepted_nodes,
                                 const PagedCacheReservation& reservation,
                                 std::vector<TableRowCompactionDesc>& out) const;

  // Demand-paged VMM state: blocks [0, MappedVmmBlocks()) are physically backed.
  size_t MappedVmmBlocks() const noexcept { return mapped_vmm_blocks_; }
  bool VmmHealthy() const noexcept { return !vmm_unhealthy_; }

 private:
  struct LayerCache {
    // Reserved payload storage outlives its non-owning tensor views.
    std::unique_ptr<void, Ort::AllocatorDeleter> key_storage;
    std::unique_ptr<void, Ort::AllocatorDeleter> value_storage;
    // Shape: [num_blocks, block_size, num_kv_heads, head_width], where head_width is the trailing
    // dimension the graph declares for this layer's cache input, not config head_size. They differ
    // whenever the cache is packed: a 4-bit cache stores two elements per uint8, so head_width is
    // (head_size + 1) / 2. Sizing and allocation both read the graph, never head_size.
    std::unique_ptr<OrtValue> key_cache;
    std::unique_ptr<OrtValue> value_cache;
    std::string key_cache_name;
    std::string value_cache_name;
    std::string key_cache_output_name;
    std::string value_cache_output_name;
  };

  // Per-token quantization scales for one side (key or value) of one layer, present only when the
  // model declares scale name templates. Shape: [num_blocks, block_size, num_kv_heads] -- the same
  // block and slot addressing as LayerCache with the head-width dimension dropped, so the block
  // table the model already receives indexes both tensors identically. The past and present name
  // templates are required as a pair, and this one buffer is bound on both sides so the model
  // updates it in place. `storage` owns the device memory and must outlive `value`, which only
  // wraps it.
  struct ScaleCache {
    std::unique_ptr<void, Ort::AllocatorDeleter> storage;
    std::unique_ptr<OrtValue> value;
    std::string input_name;
    std::string output_name;
  };

  void BindCache(State& state, const OrtValue& block_table);

  //   The key and the value cache is represented as an array of blocks. Each block contains
  //   a number of slots equal to the block size. Each slot contains num_kv_heads * head_width
  //   elements, where head_width is the graph's physical trailing dimension. Here the slot
  //   represents data generated by the model for a single token.
  //   This key-value cache is allocated for each layer in the model. A quantized model adds a
  //   companion scale cache per layer and side, holding one scale per (block, slot, kv head).
  //   Although the cache is preallocated, the actual memory is alloted to a request only as needed.
  //   View of the cache for each layer (LayerCache):
  //         -->|size of each block = block_size(M) * size of each slot|<--
  //            |______________________________________________________|
  //            |       -->|          |<-- size of each slot = num_kv_heads * head_width
  //            |          |          |                                |
  //            |__________|__________|________________________________|
  //   block 0  |  slot 0  |  slot 1  |  slot 2  |     .    |  slot M  |
  //   block 1  |          |          |          |          |          |
  //   block 2  |          |          |          |          |          |
  //   block 3  |          |          |          |          |          |
  //      .     |          |          |          |          |          |
  //      .     |          |          |          |          |          |
  //      .     |          |          |          |          |          |
  //            |          |          |          |          |          |
  //   block N  |__________|__________|__________|__________|__________|
  //   N = num_blocks per layer
  //   M = block_size per block

  // Fills `data` with `columns` block ids per request, in the order the requests were given.
  void FillBlockTables(const std::vector<std::shared_ptr<Request>>& requests, bool windowed,
                       int32_t* data, size_t columns);
  void RebuildBlockTableIndex() noexcept;
  void EnsureVmmBlocksMapped(size_t end_block);
  bool TryMapVmmBlocks(size_t target_blocks);
  void RollbackVmmMapping(size_t keep_blocks);
  void OnHighWaterBlocksChanged(size_t high_water_blocks) noexcept;
  std::vector<std::unique_ptr<Tensor>> WindowCacheViews() const;
  std::shared_ptr<Model> model_;
  bool vmm_enabled_{false};
  // Set once a VMM rollback or trim could not restore consistent page accounting; the cache then
  // refuses further growth and surfaces a fatal error instead of reusing unaccounted pages.
  bool vmm_unhealthy_{false};
  size_t initial_vmm_blocks_{0};
  // Blocks [0, mapped_vmm_blocks_) are physically mapped. This is the mapped high-water mark; the
  // block pool separately tracks the highest live block, and trims release only the tail between.
  size_t mapped_vmm_blocks_{0};
  // Set when pages grow past the initial mapping; the next empty pool notifies paired drafters.
  bool vmm_grown_since_empty_{false};
  std::shared_ptr<ElasticKvMoeCoordinator> elastic_coordinator_;
  std::vector<VmmPagedTensor> vmm_tensors_;
  std::vector<LayerCache> cache_;  // Pair of key and value caches for all layers
  bool use_host_payload_views_{};
  PagedHostViewMode host_view_mode_{PagedHostViewMode::PowerOfTwo};
  PagedHostPayloadViews host_payload_views_;
  // Scale caches in binding order: for each layer of cache_, the key scale then the value scale,
  // skipping a side whose input template is empty. BindCache() lays them out immediately after the
  // key/value inputs, so the block table inputs start at cache_.size() * 2 + scale_cache_.size().
  std::vector<ScaleCache> scale_cache_;
  std::vector<size_t> window_cache_indices_;
  std::vector<size_t> window_scale_indices_;
  std::shared_ptr<PrefixSnapshotCache> prefix_snapshot_cache_;
  std::unique_ptr<BlockPool> block_pool_;           // Allocator for blocks
  std::vector<PagedCacheBlockTable> block_tables_;  // Block table for all requests in the cache
  std::unique_ptr<RequestIndex> block_table_index_;
  std::unique_ptr<OrtValue> block_tables_value_;  // Block tables for all requests in the cache

  // Sliding-window layers hold their KV in a ring of `window_ring_blocks_` blocks rather than one
  // block per position, so they get their own much smaller pool and their own block table. The
  // ring has to span the whole live set of a step: the queries reach back `window_size` positions
  // and a chunked prefill advances by up to `chunk_size` at once, so it must cover
  // `chunk_size + window_size - 1` positions. Zero when the model has no windowed layers.
  size_t window_size_{};
  bool window_block_table_required_{};
  size_t window_ring_blocks_{};
  size_t window_live_span_{};  // chunk_size + window_size - 1, checked against each step
  std::unique_ptr<BlockPool> window_block_pool_;
  std::unique_ptr<OrtValue> window_block_tables_value_;
  std::unique_ptr<Tensor> window_block_tables_tensor_;

  bool Windowed() const { return window_ring_blocks_ > 0; }

  class RetainedBlockReclaimer final : public BlockReclaimer {
   public:
    explicit RetainedBlockReclaimer(PrefixCache& prefix_cache)
        : prefix_cache_{prefix_cache} {}
    size_t Reclaim(size_t blocks_needed) override {
      return prefix_cache_.Reclaim(blocks_needed);
    }

   private:
    PrefixCache& prefix_cache_;
  };

  // Graph capture needs the block table at a device address that never moves and at a shape that
  // repeats across steps, so it gets a dedicated persistent tensor instead of the per-step CPU one.
  bool graph_capture_{};
  size_t max_batch_size_{};
  size_t block_table_columns_{};
  size_t max_block_table_columns_{};
  size_t max_block_table_rows_{};
  std::unique_ptr<Tensor> block_tables_tensor_;
  std::unique_ptr<PrefixCache> prefix_cache_;
};

}  // namespace Generators