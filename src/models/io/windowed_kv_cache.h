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

  void Add() override;

  void Update(DeviceSpan<int32_t> beam_indices, int current_length) override;

  bool IsPartialUpdateSupported() const override { return true; }

  void PartialUpdate(DeviceSpan<int32_t> beam_indices, int total_length,
                     std::span<const size_t> layer_indices_to_update) override;

  void RewindTo(size_t index) override {
    throw std::runtime_error("WindowedKeyValueCache does not support RewindTo.");
  }

 private:
  using CacheTensorShape = std::array<int64_t, 4>;

  struct LayerState {
    size_t window_index{0};
    size_t window_size{};
    size_t num_windows{};
    int processed_length{0};
    bool is_first_update{true};
    bool output_committed{false};

    CacheTensorShape key_cache_shape_in{}, key_cache_shape_out{};
    CacheTensorShape value_cache_shape_in{}, value_cache_shape_out{};
  };

  static std::vector<LayerState> MakeInitialPerLayerStates(size_t layer_count,
                                                           size_t initial_window_size,
                                                           const CacheTensorShape& initial_key_cache_shape_in,
                                                           const CacheTensorShape& initial_key_cache_shape_out,
                                                           const CacheTensorShape& initial_value_cache_shape_in,
                                                           const CacheTensorShape& initial_value_cache_shape_out);

  void SlideLayer(size_t layer_idx);
  void TransitionLayerToTokenGeneration(size_t layer_idx);
  void TransitionLayerToPrefill(size_t layer_idx);
  void UpdateLayer(DeviceSpan<int32_t> beam_indices, int total_length, size_t layer_idx);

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

  ONNXTensorElementDataType type_;

  std::vector<std::unique_ptr<OrtValue>> key_caches_in_, value_caches_in_;
  std::vector<std::unique_ptr<OrtValue>> key_caches_out_, value_caches_out_;
  std::vector<std::string> input_name_strings_, output_name_strings_;

  const std::vector<size_t> all_layer_indices_;
};

}  // namespace Generators
