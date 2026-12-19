// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "../../config.h"
#include "../../smartptrs.h"
#include "kv_cache.h"

namespace Generators {

// ---------------------------------------------------------------------------
// GQA-based windowed KV cache helpers (used by DefaultKeyValueCache).
//
// These EPs hold a KV cache smaller than max_length for sliding-window layers;
// the GQA kernel itself evicts old entries by compaction (sliding_window_cache=1).
// ---------------------------------------------------------------------------

// Throws if rewinding to `index` is not safe because the windowed KV cache has
// already evicted the positions needed at that point.
void CheckWindowedKvCacheRewind(int windowed_cache_size, int current_length, size_t index);

struct WindowedKeyValueCache : KeyValueCache {
  WindowedKeyValueCache(State& state);

  static void ValidateModel(const Model& model);

  void Add() override;

  void Update(DeviceSpan<int32_t> beam_indices, int current_length) override;

  bool IsPartialUpdateSupported() const override { return true; }

  void Prepare(DeviceSpan<int32_t> beam_indices, int total_length, size_t next_kv_width) override;

  void OnRunComplete() override;

  void CommitLayers(std::span<const size_t> layer_indices, size_t next_kv_width) override;

  void PartialUpdate(DeviceSpan<int32_t> beam_indices, int total_length,
                     std::span<const size_t> layer_indices_to_update) override;

  void RewindTo(size_t index) override {
    throw std::runtime_error("WindowedKeyValueCache does not support RewindTo.");
  }

 private:
  using CacheTensorShape = std::array<int64_t, 4>;

  struct LayerState {
    size_t window_size{};
    bool has_uncommitted_output{false};

    CacheTensorShape key_cache_shape_in{}, key_cache_shape_out{};
    CacheTensorShape value_cache_shape_in{}, value_cache_shape_out{};
  };

  static std::vector<LayerState> MakeInitialPerLayerStates(size_t layer_count,
                                                           size_t initial_window_size,
                                                           const CacheTensorShape& initial_key_cache_shape_in,
                                                           const CacheTensorShape& initial_key_cache_shape_out,
                                                           const CacheTensorShape& initial_value_cache_shape_in,
                                                           const CacheTensorShape& initial_value_cache_shape_out);

  void PrepareLayer(size_t layer_idx, size_t next_kv_width);

  DeviceInterface& Device() { return *model_.p_device_kvcache_; }
  Ort::Allocator& Allocator() { return model_.p_device_kvcache_->GetAllocator(); }

  // Note: The KV cache may be partially updated by multiple threads. However, the updates should happen at a per-layer
  // granularity. Within a single layer's state, there should not be any shared state that needs to be synchronized
  // between multiple threads.

  State& state_;
  const Model& model_{state_.model_};
  const size_t layer_count_;
  size_t configured_window_size_{};

  std::vector<LayerState> per_layer_states_;

  size_t input_index_{~0U}, output_index_{~0U};
  int last_legacy_update_length_{0};

  ONNXTensorElementDataType type_;

  std::vector<std::unique_ptr<OrtValue>> key_caches_in_, value_caches_in_;
  std::vector<std::unique_ptr<OrtValue>> key_caches_out_, value_caches_out_;
  std::vector<std::string> input_name_strings_, output_name_strings_;

  const std::vector<size_t> all_layer_indices_;
};

}  // namespace Generators
