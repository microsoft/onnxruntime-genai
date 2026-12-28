// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "generator/generators.h"
#include "dspark_drafter.h"
#include "models/io/kv_cache.h"

#include <algorithm>
#include <array>
#include <cstring>

namespace Generators {

DsparkVmmCachePool::~DsparkVmmCachePool() {
  ClearTargetEmptyCallback();
  // Free physical VMM pages before unregistering from ElasticKvMoeCoordinator so reclaimed MoE slabs
  // immediately observe the released VRAM. Pages the driver refuses to unmap stay counted.
  uint64_t abandoned_bytes = 0;
  for (auto& vc : vmm_caches_) {
    abandoned_bytes += vc.ReleaseOrAbandon();
  }
  vmm_caches_.clear();
  if (elastic_coordinator_ && registered_with_coordinator_) {
    elastic_coordinator_->UnregisterPool(this, abandoned_bytes);
  }
}

void DsparkVmmCachePool::ClearTargetEmptyCallback() noexcept {
  if (elastic_coordinator_) {
    elastic_coordinator_->ClearTargetEmptyCallback(this);
  }
}

void DsparkVmmCachePool::Allocate(DeviceInterface* kv_device,
                                  const Config& drafter_config,
                                  const Config::Model::Dflash2& spec_cfg,
                                  size_t num_blocks,
                                  size_t paged_block_size,
                                  size_t ring_blocks,
                                  ONNXTensorElementDataType cache_type,
                                  std::vector<std::string>& out_input_names,
                                  std::vector<std::string>& out_output_names,
                                  std::vector<std::unique_ptr<Tensor>>& out_caches) {
  kv_device_ = kv_device;
  const size_t layers = static_cast<size_t>(spec_cfg.num_hidden_layers);
  const std::vector<int64_t> shape{static_cast<int64_t>(num_blocks),
                                   static_cast<int64_t>(paged_block_size),
                                   spec_cfg.num_key_value_heads,
                                   spec_cfg.head_size};
  const auto elastic_policy =
      ElasticKvMoeCoordinator::ResolveConfigPolicy(drafter_config.model.decoder.session_options.config_entries);
  const bool budget_mode =
      drafter_config.engine.dynamic_batching.has_value() &&
      drafter_config.engine.dynamic_batching->device_memory_budget_bytes.has_value();
  const size_t vmm_gran = kv_device_ ? kv_device_->GetVmmGranularity() : 0;
  initial_vmm_blocks_ = ElasticKvMoeCoordinator::InitialBlocksFromEnv(num_blocks);
  vmm_enabled_ =
      kv_device_ != nullptr &&
      elastic_policy.vmm_enabled &&
      !budget_mode &&
      ring_blocks == 0 &&
      kv_device_->GetType() == DeviceType::CUDA &&
      vmm_gran > 0 &&
      num_blocks > initial_vmm_blocks_;
  if (vmm_enabled_) {
    mapped_vmm_blocks_ = initial_vmm_blocks_;
    elastic_coordinator_ = ElasticKvMoeCoordinator::ForDevice(kv_device_);
    elastic_coordinator_->RegisterPool(this, elastic_policy.reclaim_required);
    registered_with_coordinator_ = true;
    vmm_caches_.reserve(layers * 2);
  }

  const size_t elem_bytes = Ort::SizeOf(cache_type);
  const size_t per_block_bytes =
      paged_block_size * static_cast<size_t>(spec_cfg.num_key_value_heads) *
      static_cast<size_t>(spec_cfg.head_size) * elem_bytes;
  const size_t total_bytes = num_blocks * per_block_bytes;
  auto& mem_info = kv_device_->GetAllocator().GetInfo();
  for (size_t layer = 0; layer < layers; ++layer) {
    for (const auto* pattern : {&spec_cfg.inputs.past_key_names, &spec_cfg.inputs.past_value_names}) {
      out_input_names.push_back(ComposeKeyValueName(*pattern, static_cast<int>(layer)));
      if (vmm_enabled_) {
        vmm_caches_.emplace_back(kv_device_, num_blocks, per_block_bytes, initial_vmm_blocks_);
        auto val = OrtValue::CreateTensor(mem_info, vmm_caches_.back().Ptr(), total_bytes, shape, cache_type);
        auto cache = std::make_unique<Tensor>(std::move(val));
        cache->p_device_ = kv_device_;
        out_caches.push_back(std::move(cache));
      } else {
        auto cache = std::make_unique<Tensor>(kv_device_, cache_type);
        cache->CreateTensor(shape);
        cache->GetByteSpan().Zero();
        out_caches.push_back(std::move(cache));
      }
    }
    out_output_names.push_back(ComposeKeyValueName(spec_cfg.outputs.present_key_names, static_cast<int>(layer)));
    out_output_names.push_back(ComposeKeyValueName(spec_cfg.outputs.present_value_names, static_cast<int>(layer)));
  }
}

void DsparkVmmCachePool::BindSession(DeviceInterface* kv_device, const void* session_key) {
  if (!session_key) return;
  if (!kv_device_ && kv_device) {
    kv_device_ = kv_device;
  }
  elastic_session_key_ = session_key;
  if (!elastic_coordinator_ && kv_device_ && kv_device_->GetType() == DeviceType::CUDA) {
    elastic_coordinator_ = ElasticKvMoeCoordinator::ForDevice(kv_device_);
  }
  if (elastic_coordinator_) {
    if (registered_with_coordinator_) {
      elastic_coordinator_->BindPoolToSession(this, session_key, /*session_needs_drafter=*/true);
    } else {
      elastic_coordinator_->RegisterPool(this, /*reclaim_required=*/false, session_key,
                                         /*session_needs_drafter=*/true);
      registered_with_coordinator_ = true;
    }
  }
}

void DsparkVmmCachePool::CheckPagesHealthy(const char* operation) {
  for (const auto& vc : vmm_caches_) {
    if (!vc.Healthy()) {
      unhealthy_ = true;
      throw std::runtime_error(std::string{"DSpark drafter VMM cache could not unmap pages while "} + operation + ".");
    }
  }
}

void DsparkVmmCachePool::RollbackMapping(size_t pinned_tail_begin_block) {
  bool synced = false;
  try {
    kv_device_->Synchronize();
    synced = true;
  } catch (...) {
  }
  if (synced) {
    for (auto& vc : vmm_caches_) {
      vc.ShrinkAboveBlocks(mapped_vmm_blocks_, pinned_tail_begin_block);
    }
  }
  const bool consistent =
      synced && std::all_of(vmm_caches_.begin(), vmm_caches_.end(),
                            [](const VmmPagedTensor& vc) { return vc.Healthy(); });
  if (!consistent) {
    // Keep reclaim in effect: the driver may still have pages mapped above the previous prefix.
    unhealthy_ = true;
  }
  if (elastic_coordinator_) {
    elastic_coordinator_->UpdatePoolExpanded(this, !consistent || mapped_vmm_blocks_ > initial_vmm_blocks_);
  }
  if (!consistent) {
    throw std::runtime_error(synced
                                 ? "DSpark drafter VMM cache could not unmap pages while rolling back a failed mapping."
                                 : "Device synchronization failed while rolling back a failed DSpark drafter VMM mapping.");
  }
}

void DsparkVmmCachePool::EnsureBlocksMapped(size_t end_block, size_t cap_blocks,
                                            size_t pinned_tail_begin_block) {
  if (!vmm_enabled_ || vmm_caches_.empty()) return;
  if (unhealthy_) {
    throw std::runtime_error("DSpark drafter VMM cache is unhealthy after a failed page cleanup.");
  }
  if (end_block <= mapped_vmm_blocks_) return;
  constexpr size_t kStep = ElasticKvMoeCoordinator::kGrowStepBlocks;
  const size_t target_blocks = std::min(
      cap_blocks, std::max(initial_vmm_blocks_, ((end_block + kStep - 1) / kStep) * kStep));
  if (target_blocks <= mapped_vmm_blocks_) return;
  std::unique_lock<std::recursive_mutex> lease;
  if (elastic_coordinator_) {
    lease = elastic_coordinator_->AcquireReclaimLease();
  }
  size_t delta_bytes = 0;
  for (const auto& vc : vmm_caches_) {
    delta_bytes += vc.BytesNeededToMapBlocks(target_blocks);
  }
  if (elastic_coordinator_ && delta_bytes > 0) {
    elastic_coordinator_->BeforeMapBytes(delta_bytes, target_blocks, /*pinned=*/false, this);
  }
  try {
    for (auto& vc : vmm_caches_) {
      vc.EnsureBlocksMapped(target_blocks);
    }
  } catch (...) {
    RollbackMapping(pinned_tail_begin_block);
    throw;
  }
  mapped_vmm_blocks_ = target_blocks;
  if (elastic_coordinator_) {
    elastic_coordinator_->UpdatePoolExpanded(this, mapped_vmm_blocks_ > initial_vmm_blocks_);
  }
}

void DsparkVmmCachePool::PinTailSpan(size_t target_pool_blocks, size_t num_blocks,
                                     const void* target_key,
                                     std::function<void()> on_target_empty) {
  if (!vmm_enabled_) return;
  if (unhealthy_) {
    throw std::runtime_error("DSpark drafter VMM cache is unhealthy after a failed page cleanup.");
  }
  target_pool_empty_pending_ = false;
  std::unique_lock<std::recursive_mutex> lease;
  if (elastic_coordinator_) {
    lease = elastic_coordinator_->AcquireReclaimLease();
  }
  size_t tail_bytes = 0;
  for (const auto& vc : vmm_caches_) {
    tail_bytes += vc.BytesNeededToMapSpan(target_pool_blocks, num_blocks);
  }
  if (elastic_coordinator_ && tail_bytes > 0) {
    elastic_coordinator_->BeforeMapBytes(tail_bytes, 0, /*pinned=*/true, this);
  }
  try {
    for (auto& vc : vmm_caches_) {
      vc.EnsureBlockSpanMapped(target_pool_blocks, num_blocks);
    }
  } catch (...) {
    RollbackMapping(static_cast<size_t>(-1));
    throw;
  }
  if (elastic_coordinator_ && target_key && on_target_empty) {
    elastic_coordinator_->SetTargetEmptyCallback(this, target_key, std::move(on_target_empty));
  }
}

void DsparkVmmCachePool::ShrinkOnLastRequestClosed(bool keep_target_prefix) noexcept {
  if (!vmm_enabled_ || unhealthy_ || keep_target_prefix || mapped_vmm_blocks_ <= initial_vmm_blocks_) {
    return;
  }
  bool synced = false;
  try {
    if (kv_device_) kv_device_->Synchronize();
    synced = true;
  } catch (...) {
  }
  if (!synced) return;
  for (auto& vc : vmm_caches_) {
    vc.ShrinkAboveBlocks(initial_vmm_blocks_);
    unhealthy_ = unhealthy_ || !vc.Healthy();
  }
  if (unhealthy_) return;
  mapped_vmm_blocks_ = initial_vmm_blocks_;
  if (elastic_coordinator_) {
    elastic_coordinator_->UpdatePoolExpanded(this, false);
  }
}

bool DsparkVmmCachePool::ShrinkTargetMappedPrefixIfIdle(bool has_active_requests,
                                                        size_t target_pool_blocks) noexcept {
  if (!target_pool_empty_pending_ || has_active_requests) {
    return false;
  }
  if (!vmm_enabled_ || unhealthy_ || target_pool_blocks == 0 || mapped_vmm_blocks_ <= initial_vmm_blocks_) {
    target_pool_empty_pending_ = false;
    return false;
  }
  bool synced = false;
  try {
    if (kv_device_) kv_device_->Synchronize();
    synced = true;
  } catch (...) {
  }
  if (!synced) return false;
  for (auto& vc : vmm_caches_) {
    vc.ShrinkAboveBlocks(initial_vmm_blocks_, target_pool_blocks);
    unhealthy_ = unhealthy_ || !vc.Healthy();
  }
  target_pool_empty_pending_ = false;
  if (unhealthy_) {
    // Retained prefix rows above the initial mapping may now be partially unmapped; the caller
    // rotates its target generation so nothing adopts them.
    return true;
  }
  mapped_vmm_blocks_ = initial_vmm_blocks_;
  if (elastic_coordinator_) {
    elastic_coordinator_->UpdatePoolExpanded(this, false);
  }
  return true;
}

bool DsparkVmmCachePool::NotifyTargetPoolEmpty(bool has_active_requests,
                                               size_t target_pool_blocks) noexcept {
  target_pool_empty_pending_ = true;
  return ShrinkTargetMappedPrefixIfIdle(has_active_requests, target_pool_blocks);
}

void DsparkVmmCachePool::ResetAndZero(bool uses_target_block_tables, size_t target_pool_blocks,
                                      std::vector<std::unique_ptr<Tensor>>& fallback_caches) {
  if (!vmm_enabled_) {
    target_pool_empty_pending_ = false;
    for (auto& cache : fallback_caches) {
      if (cache) cache->GetByteSpan().Zero();
    }
    return;
  }
  if (unhealthy_) {
    throw std::runtime_error("DSpark drafter VMM cache is unhealthy after a failed page cleanup.");
  }
  // In-flight drafter work may still target mapped pages; never unmap or zero them unless the
  // stream has provably drained. A failure here propagates so the caller stops using the cache.
  if (kv_device_) kv_device_->Synchronize();
  const size_t tail_pin = uses_target_block_tables ? target_pool_blocks : static_cast<size_t>(-1);
  for (auto& vc : vmm_caches_) {
    vc.ShrinkAboveBlocks(initial_vmm_blocks_, tail_pin);
  }
  target_pool_empty_pending_ = false;
  CheckPagesHealthy("resetting the cache");
  mapped_vmm_blocks_ = initial_vmm_blocks_;
  if (elastic_coordinator_) {
    elastic_coordinator_->UpdatePoolExpanded(this, false);
  }
  for (auto& vc : vmm_caches_) {
    vc.ZeroMappedPages();
  }
}

void DsparkVmmCachePool::NoteStepCompleted(bool drafts_wanted, bool graph_capture_enabled,
                                           bool capture, int annotation_id) noexcept {
  if (drafter_warmup_reported_ || !drafts_wanted || !elastic_coordinator_ || !elastic_session_key_) {
    return;
  }
  if (!graph_capture_enabled) {
    drafter_warmup_reported_ = true;
    elastic_coordinator_->NoteDrafterDecodeReady(elastic_session_key_, true);
  } else if (capture && annotation_id > 0) {
    if (++captured_graph_runs_[annotation_id] >= 2u) {
      drafter_warmup_reported_ = true;
      elastic_coordinator_->NoteDrafterDecodeReady(elastic_session_key_, true);
    }
  }
}

void DsparkVmmCachePool::NoteGraphsReleased() noexcept {
  captured_graph_runs_.clear();
  if (drafter_warmup_reported_) {
    drafter_warmup_reported_ = false;
    if (elastic_coordinator_ && elastic_session_key_) {
      elastic_coordinator_->NoteDrafterDecodeReady(elastic_session_key_, false);
    }
  }
}

void DsparkVmmCachePool::NoteDisabled() noexcept {
  if (elastic_coordinator_ && elastic_session_key_) {
    drafter_warmup_reported_ = true;
    elastic_coordinator_->NoteDrafterDecodeReady(elastic_session_key_, true);
  }
}

void DsparkPackedDecodeViews::InitializeFixedSingleRequest(DeviceInterface* device,
                                                           size_t block_size,
                                                           size_t num_spec,
                                                           size_t top_k,
                                                           std::unique_ptr<Tensor>& out_candidate_ids,
                                                           std::unique_ptr<Tensor>& out_scores) {
  constexpr auto int32_type = Ort::TypeToTensorType<int32_t>;
  const size_t fixed_tokens = 2 * block_size;
  const size_t total_int32 = 2 * block_size + block_size + 4 + 4 + 4 + 2 * fixed_tokens;
  fixed_inputs_span = device->Allocate<int32_t>(total_int32);
  fixed_inputs_span.CpuSpan();
  int32_t* base = fixed_inputs_span.Span().data();
  const auto& mem_info = device->GetAllocator().GetInfo();
  auto make_view = [&](void* ptr, size_t bytes, std::span<const int64_t> shape, ONNXTensorElementDataType dtype) {
    auto t = std::make_unique<Tensor>(OrtValue::CreateTensor(mem_info, ptr, bytes, shape, dtype));
    t->p_device_ = device;
    return t;
  };
  const std::array<int64_t, 1> block_shape{static_cast<int64_t>(block_size)};
  const std::array<int64_t, 1> one_shape{1};
  const std::array<int64_t, 1> two_shape{2};
  const std::array<int64_t, 1> tok_shape{static_cast<int64_t>(fixed_tokens)};
  fixed_input_ids = make_view(base, block_size * sizeof(int64_t), block_shape, Ort::TypeToTensorType<int64_t>);
  fixed_block_row_index = make_view(base + 2 * block_size, block_size * sizeof(int32_t), block_shape, int32_type);
  fixed_anchor_row_index = make_view(base + 3 * block_size, sizeof(int32_t), one_shape, int32_type);
  fixed_cumulative_sequence_lengths = make_view(base + 3 * block_size + 4, 2 * sizeof(int32_t), two_shape, int32_type);
  fixed_past_sequence_lengths = make_view(base + 3 * block_size + 8, sizeof(int32_t), one_shape, int32_type);
  fixed_q_row_map = make_view(base + 3 * block_size + 12, fixed_tokens * sizeof(int32_t), tok_shape, int32_type);
  fixed_qkv_row_map =
      make_view(base + 3 * block_size + 12 + fixed_tokens, fixed_tokens * sizeof(int32_t), tok_shape, int32_type);

  const size_t cand_words = num_spec * top_k;
  const size_t cand_stride = (cand_words + 3) & ~size_t{3};
  const size_t score_words = num_spec * top_k * top_k;
  fixed_outputs_span = device->Allocate<uint32_t>(cand_stride + score_words);
  fixed_outputs_span.CpuSpan();
  uint32_t* out_base = fixed_outputs_span.Span().data();
  const std::array<int64_t, 3> cand_shape{1, static_cast<int64_t>(num_spec), static_cast<int64_t>(top_k)};
  const std::array<int64_t, 4> score_shape{
      1, static_cast<int64_t>(num_spec), static_cast<int64_t>(top_k), static_cast<int64_t>(top_k)};
  out_candidate_ids = make_view(out_base, cand_words * sizeof(int32_t), cand_shape, int32_type);
  out_scores = make_view(out_base + cand_stride, score_words * sizeof(float), score_shape,
                         Ort::TypeToTensorType<float>);
}

void DsparkPackedDecodeViews::InitializeDynamicSingleDecode(DeviceInterface* device,
                                                            size_t block_size,
                                                            size_t num_spec,
                                                            size_t top_k) {
  if (!device || !device->SupportsOffsetTensorViews()) return;
  constexpr auto int32_type = Ort::TypeToTensorType<int32_t>;
  const size_t fixed_tokens = 2 * block_size;
  const size_t total_int32 = 2 * block_size + block_size + 4 + 4 + 4 + 2 * fixed_tokens;
  fixed_inputs_span = device->Allocate<int32_t>(total_int32);
  fixed_inputs_span.CpuSpan();
  int32_t* base = fixed_inputs_span.Span().data();
  const auto& mem_info = device->GetAllocator().GetInfo();
  auto make_view = [&](void* ptr, size_t bytes, std::span<const int64_t> shape, ONNXTensorElementDataType dtype) {
    auto t = std::make_unique<Tensor>(OrtValue::CreateTensor(mem_info, ptr, bytes, shape, dtype));
    t->p_device_ = device;
    return t;
  };
  const std::array<int64_t, 1> block_shape{static_cast<int64_t>(block_size)};
  const std::array<int64_t, 1> one_shape{1};
  const std::array<int64_t, 1> two_shape{2};
  fixed_input_ids = make_view(base, block_size * sizeof(int64_t), block_shape, Ort::TypeToTensorType<int64_t>);
  fixed_block_row_index = make_view(base + 2 * block_size, block_size * sizeof(int32_t), block_shape, int32_type);
  fixed_anchor_row_index = make_view(base + 3 * block_size, sizeof(int32_t), one_shape, int32_type);
  fixed_cumulative_sequence_lengths = make_view(base + 3 * block_size + 4, 2 * sizeof(int32_t), two_shape, int32_type);
  fixed_past_sequence_lengths = make_view(base + 3 * block_size + 8, sizeof(int32_t), one_shape, int32_type);
  fixed_q_row_maps_by_tokens.resize(fixed_tokens + 1);
  fixed_qkv_row_maps_by_tokens.resize(fixed_tokens + 1);
  for (size_t tok_cnt = 1; tok_cnt <= fixed_tokens; ++tok_cnt) {
    const std::array<int64_t, 1> tok_shape{static_cast<int64_t>(tok_cnt)};
    fixed_q_row_maps_by_tokens[tok_cnt] =
        make_view(base + 3 * block_size + 12, tok_cnt * sizeof(int32_t), tok_shape, int32_type);
    fixed_qkv_row_maps_by_tokens[tok_cnt] =
        make_view(base + 3 * block_size + 12 + fixed_tokens, tok_cnt * sizeof(int32_t), tok_shape, int32_type);
  }

  const size_t cand_words = num_spec * top_k;
  const size_t cand_stride = (cand_words + 3) & ~size_t{3};
  const size_t score_words = num_spec * top_k * top_k;
  fixed_outputs_span = device->Allocate<uint32_t>(cand_stride + score_words);
  fixed_outputs_span.CpuSpan();
  uint32_t* out_base = fixed_outputs_span.Span().data();
  const std::array<int64_t, 3> cand_shape{1, static_cast<int64_t>(num_spec), static_cast<int64_t>(top_k)};
  const std::array<int64_t, 4> score_shape{
      1, static_cast<int64_t>(num_spec), static_cast<int64_t>(top_k), static_cast<int64_t>(top_k)};
  fixed_candidate_ids = make_view(out_base, cand_words * sizeof(int32_t), cand_shape, int32_type);
  fixed_scores = make_view(out_base + cand_stride, score_words * sizeof(float), score_shape,
                           Ort::TypeToTensorType<float>);
}

bool DsparkPackedDecodeViews::CanPackSingleDecode(size_t served_count, size_t block_feed_count,
                                                  size_t num_block_rows, size_t block_size,
                                                  size_t num_tokens, bool fixed_graph_step,
                                                  bool fresh_mirror_per_upload) const noexcept {
  return fixed_input_ids != nullptr &&
         served_count == 1 && block_feed_count == 1 &&
         num_block_rows == block_size && num_tokens > 0 && num_tokens <= 2 * block_size &&
         (fixed_graph_step || num_tokens < fixed_qkv_row_maps_by_tokens.size()) &&
         (!fresh_mirror_per_upload || fixed_inputs_span.Span().size_bytes() <= size_t{4032});
}

void DsparkPackedDecodeViews::FillInputs(std::span<int32_t> cpu, int64_t anchor_id, int64_t mask_token_id,
                                         size_t block_size, int32_t anchor_row,
                                         std::span<const int32_t> block_row_index,
                                         std::span<const int32_t> cumulative_sequence_lengths,
                                         std::span<const int32_t> past_sequence_lengths,
                                         std::span<const int32_t> q_row_map_vals,
                                         std::span<const int32_t> qkv_row_map_vals) {
  // The words need not be aligned like the 64-bit token IDs at their start.
  for (size_t row = 0; row < block_size; ++row) {
    const int64_t id = row == 0 ? anchor_id : mask_token_id;
    std::memcpy(cpu.data() + 2 * row, &id, sizeof(id));
  }
  std::copy(block_row_index.begin(), block_row_index.end(), cpu.begin() + 2 * block_size);
  cpu[3 * block_size] = anchor_row;
  cpu[3 * block_size + 4] = cumulative_sequence_lengths[0];
  cpu[3 * block_size + 5] = cumulative_sequence_lengths[1];
  cpu[3 * block_size + 8] = past_sequence_lengths[0];
  std::copy(q_row_map_vals.begin(), q_row_map_vals.end(), cpu.begin() + 3 * block_size + 12);
  std::copy(qkv_row_map_vals.begin(), qkv_row_map_vals.end(),
            cpu.begin() + 3 * block_size + 12 + 2 * block_size);
}

void DsparkPackedDecodeViews::PopulateInputs(int64_t anchor_id, int64_t mask_token_id, size_t block_size,
                                             bool fixed_graph_step, bool has_q_row_map,
                                             bool has_anchor_row_index, int32_t anchor_row,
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
                                             Tensor*& out_past_lengths, bool upload) {
  if (upload) {
    FillInputs(fixed_inputs_span.CpuSpan(), anchor_id, mask_token_id, block_size, anchor_row, block_row_index,
               cumulative_sequence_lengths, past_sequence_lengths, q_row_map_vals, qkv_row_map_vals);
    fixed_inputs_span.CopyCpuToDevice();
  }

  const size_t num_tokens = q_row_map_vals.size();
  out_input_ids = fixed_input_ids.get();
  if (fixed_graph_step && fixed_qkv_row_map != nullptr) {
    if (has_q_row_map) out_q_row_map = fixed_q_row_map.get();
    out_qkv_row_map = fixed_qkv_row_map.get();
  } else {
    if (has_q_row_map) out_q_row_map = fixed_q_row_maps_by_tokens[num_tokens].get();
    out_qkv_row_map = fixed_qkv_row_maps_by_tokens[num_tokens].get();
  }
  out_block_row_index = fixed_block_row_index.get();
  if (has_anchor_row_index) out_anchor_row_index = fixed_anchor_row_index.get();
  out_cumulative = fixed_cumulative_sequence_lengths.get();
  out_past_lengths = fixed_past_sequence_lengths.get();
}

std::pair<std::span<const int32_t>, std::span<const float>>
DsparkPackedDecodeViews::CopyOutputsToCpu(size_t num_spec, size_t top_k) {
  return SplitOutputs(fixed_outputs_span.CopyDeviceToCpu(), num_spec, top_k);
}

std::pair<std::span<const int32_t>, std::span<const float>>
DsparkPackedDecodeViews::SplitOutputs(std::span<const uint32_t> combined_cpu, size_t num_spec, size_t top_k) {
  const size_t cand_words = num_spec * top_k;
  const size_t cand_stride = (cand_words + 3) & ~size_t{3};
  const size_t score_words = num_spec * top_k * top_k;
  return {
      std::span<const int32_t>{reinterpret_cast<const int32_t*>(combined_cpu.data()), cand_words},
      std::span<const float>{reinterpret_cast<const float*>(combined_cpu.data() + cand_stride), score_words},
  };
}

}  // namespace Generators
