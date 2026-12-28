// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// DSpark and full-attention block-drafter components:
//   - DsparkVmmCachePool: demand-paged CUDA VMM KV cache management, target-mapped prefix
//     retention/shrink coordination, and per-session elastic MoE warmup tracking.
//   - DsparkPackedDecodeViews: single-upload packed metadata/output views and cached-mask
//     CPU query-block embedding preparation for low-overhead single-request decode steps.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cuda_vmm_paged_tensor.h"
#include "models/cpu_embedding.h"
#include "models/model.h"
#include "span.h"

namespace Generators {

class DsparkVmmCachePool {
 public:
  DsparkVmmCachePool() = default;
  ~DsparkVmmCachePool();

  DsparkVmmCachePool(const DsparkVmmCachePool&) = delete;
  DsparkVmmCachePool& operator=(const DsparkVmmCachePool&) = delete;

  // Allocates per-layer K/V tensors into `out_caches` (2 * layers, key then value), using
  // demand-paged VMM tensors when eligible and falling back to eager device tensors otherwise.
  void Allocate(DeviceInterface* kv_device,
                const Config& drafter_config,
                const Config::Model::Dflash2& spec_cfg,
                size_t num_blocks,
                size_t paged_block_size,
                size_t ring_blocks,
                ONNXTensorElementDataType cache_type,
                std::vector<std::string>& out_input_names,
                std::vector<std::string>& out_output_names,
                std::vector<std::unique_ptr<Tensor>>& out_caches);

  // Associates this drafter (whether VMM-backed full-attention or ring-backed) with the target
  // session's ElasticKvMoeCoordinator readiness state.
  void BindSession(DeviceInterface* kv_device, const void* session_key);
  void ClearTargetEmptyCallback() noexcept;

  // Grows VMM physical mappings in 32-block increments up to `end_block` (clamped to `cap_blocks`),
  // synchronizing the device stream before rolling back on allocation failure.
  void EnsureBlocksMapped(size_t end_block, size_t cap_blocks, size_t pinned_tail_begin_block);

  // Pins the private query-spill tail span `[target_pool_blocks, num_blocks)` for target-mapped
  // prefix reuse and registers an idle-shrink callback when `target_key` empties.
  void PinTailSpan(size_t target_pool_blocks, size_t num_blocks, const void* target_key,
                   std::function<void()> on_target_empty);

  // Shrinks expanded VMM pages when the last active request closes, unless `keep_target_prefix`
  // preserves target-mapped prefix blocks.
  void ShrinkOnLastRequestClosed(bool keep_target_prefix) noexcept;

  // Shrinks target-mapped prefix pages when both the target pool and this drafter are idle.
  // Returns true if mappings were shrunk so the caller can rotate its target generation token.
  bool ShrinkTargetMappedPrefixIfIdle(bool has_active_requests, size_t target_pool_blocks) noexcept;
  // Records a target-empty event before attempting the shrink, allowing an idle retry after release.
  bool NotifyTargetPoolEmpty(bool has_active_requests, size_t target_pool_blocks) noexcept;

  // Resets VMM mappings back to `initial_blocks` and zeroes mapped/eager cache tensors. Throws without
  // unmapping or zeroing anything when the device cannot be synchronized, and throws when a page
  // cannot be unmapped or zeroed; the caller must not reuse the cache after a throw.
  void ResetAndZero(bool uses_target_block_tables, size_t target_pool_blocks,
                    std::vector<std::unique_ptr<Tensor>>& fallback_caches);

  // Tracks drafter decode arena / CUDA graph capture completion for per-session VMM floor warmup.
  void NoteStepCompleted(bool drafts_wanted, bool graph_capture_enabled, bool capture, int annotation_id) noexcept;
  void NoteGraphsReleased() noexcept;
  void NoteDisabled() noexcept;

  bool Enabled() const noexcept { return vmm_enabled_; }
  size_t InitialBlocks() const noexcept { return initial_vmm_blocks_; }
  size_t MappedBlocks() const noexcept { return mapped_vmm_blocks_; }
  // False once page accounting cannot be restored; the pool then refuses to map more pages.
  bool Healthy() const noexcept { return !unhealthy_; }

 private:
  void CheckPagesHealthy(const char* operation);
  void RollbackMapping(size_t pinned_tail_begin_block);

  DeviceInterface* kv_device_{nullptr};
  bool vmm_enabled_{false};
  bool unhealthy_{false};
  bool registered_with_coordinator_{false};
  bool target_pool_empty_pending_{false};
  size_t initial_vmm_blocks_{0};
  size_t mapped_vmm_blocks_{0};
  const void* elastic_session_key_{nullptr};
  bool drafter_warmup_reported_{false};
  std::unordered_map<int, uint32_t> captured_graph_runs_;
  std::shared_ptr<ElasticKvMoeCoordinator> elastic_coordinator_;
  std::vector<VmmPagedTensor> vmm_caches_;
};

struct DsparkPackedDecodeViews {
  DeviceSpan<int32_t> fixed_inputs_span;
  std::unique_ptr<Tensor> fixed_input_ids;
  std::unique_ptr<Tensor> fixed_block_row_index;
  std::unique_ptr<Tensor> fixed_anchor_row_index;
  std::unique_ptr<Tensor> fixed_cumulative_sequence_lengths;
  std::unique_ptr<Tensor> fixed_past_sequence_lengths;
  std::unique_ptr<Tensor> fixed_q_row_map;
  std::unique_ptr<Tensor> fixed_qkv_row_map;
  std::vector<std::unique_ptr<Tensor>> fixed_q_row_maps_by_tokens;
  std::vector<std::unique_ptr<Tensor>> fixed_qkv_row_maps_by_tokens;

  DeviceSpan<uint32_t> fixed_outputs_span;
  std::unique_ptr<Tensor> fixed_candidate_ids;
  std::unique_ptr<Tensor> fixed_scores;

  // Allocates packed single-request input/output views for fixed-R8 windowed drafters, binding
  // `out_candidate_ids` and `out_scores` directly onto `fixed_outputs_span`.
  void InitializeFixedSingleRequest(DeviceInterface* device, size_t block_size, size_t num_spec, size_t top_k,
                                    std::unique_ptr<Tensor>& out_candidate_ids,
                                    std::unique_ptr<Tensor>& out_scores);

  // Allocates packed single-request input/output views for dynamic-width CUDA graph drafters
  // (such as DSpark), with per-token-count `q_row_map` / `qkv_row_map` tensor views.
  void InitializeDynamicSingleDecode(DeviceInterface* device, size_t block_size, size_t num_spec, size_t top_k);

  bool CanPackSingleDecode(size_t served_count, size_t block_feed_count, size_t num_block_rows,
                           size_t block_size, size_t num_tokens, bool fixed_graph_step,
                           bool fresh_mirror_per_upload) const noexcept;

  // Writes the per-step metadata in the layout of `fixed_inputs_span`.
  static void FillInputs(std::span<int32_t> words, int64_t anchor_id, int64_t mask_token_id, size_t block_size,
                         int32_t anchor_row, std::span<const int32_t> block_row_index,
                         std::span<const int32_t> cumulative_sequence_lengths,
                         std::span<const int32_t> past_sequence_lengths, std::span<const int32_t> q_row_map_vals,
                         std::span<const int32_t> qkv_row_map_vals);

  // Returns the bound views of the 7 per-step metadata tensors after uploading them in one contiguous transfer, unless
  // `upload` is false: then the caller fills `fixed_inputs_span` on the device.
  void PopulateInputs(int64_t anchor_id, int64_t mask_token_id, size_t block_size,
                      bool fixed_graph_step, bool has_q_row_map, bool has_anchor_row_index,
                      int32_t anchor_row,
                      std::span<const int32_t> block_row_index,
                      std::span<const int32_t> cumulative_sequence_lengths,
                      std::span<const int32_t> past_sequence_lengths,
                      std::span<const int32_t> q_row_map_vals,
                      std::span<const int32_t> qkv_row_map_vals,
                      Tensor*& out_input_ids,
                      Tensor*& out_q_row_map,
                      Tensor*& out_qkv_row_map,
                      Tensor*& out_block_row_index,
                      Tensor*& out_anchor_row_index,
                      Tensor*& out_cumulative,
                      Tensor*& out_past_lengths,
                      bool upload = true);

  // Copies packed `[candidate_ids, scores]` from device to host in a single synchronizing transfer.
  std::pair<std::span<const int32_t>, std::span<const float>> CopyOutputsToCpu(size_t num_spec, size_t top_k);
  static std::pair<std::span<const int32_t>, std::span<const float>> SplitOutputs(std::span<const uint32_t> combined,
                                                                                  size_t num_spec, size_t top_k);
};

}  // namespace Generators
