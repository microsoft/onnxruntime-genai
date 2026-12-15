// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "dynamic_kv_cache.h"

#include <algorithm>
#include <cassert>

namespace Generators {

void DynamicKeyValueCache::Update(DeviceSpan<int32_t> beam_indices, int total_length) {
  current_length_ = total_length;

  if (!is_first_update_) {
    for (int i = 0; i < layer_count_ * 2; i++) {
      if (beam_indices.empty()) {
        pasts_[i] = std::move(presents_[i]);
      } else {
        PickPastState(beam_indices, i);
      }
      state_.inputs_[input_index_ + i] = pasts_[i].get();
    }
  }

  if (!layer_shapes_.empty()) {
    for (int layer_idx = 0; layer_idx < layer_count_; ++layer_idx) {
      std::array<int64_t, 4> current_shape = layer_shapes_[layer_idx];
      const int max_cache_length = static_cast<int>(layer_shapes_[layer_idx][2]);
      current_shape[2] = (max_cache_length > 0) ? std::min(total_length, max_cache_length) : total_length;

      presents_[layer_idx * 2] = OrtValue::CreateTensor(Allocator(), current_shape, type_);
      state_.outputs_[output_index_ + layer_idx * 2] = presents_[layer_idx * 2].get();

      presents_[layer_idx * 2 + 1] = OrtValue::CreateTensor(Allocator(), current_shape, type_);
      state_.outputs_[output_index_ + layer_idx * 2 + 1] = presents_[layer_idx * 2 + 1].get();
    }
  } else {
    shape_[2] = total_length;
    for (int i = 0; i < layer_count_ * 2; i++) {
      presents_[i] = OrtValue::CreateTensor(Allocator(), shape_, type_);
      state_.outputs_[output_index_ + i] = presents_[i].get();
    }
  }

  is_first_update_ = false;
}

void DynamicKeyValueCache::ValidateRewindTo(size_t index) const {
  if (index != 0 && (current_length_ <= 0 || index >= static_cast<size_t>(current_length_))) {
    throw std::runtime_error("Requested rewind length must be less than the current length.");
  }
}

void DynamicKeyValueCache::RewindTo(size_t index) {
  ValidateRewindTo(index);

  if (index == 0) {
    for (int i = 0; i < layer_count_ * 2; i++) {
      pasts_[i] = nullptr;
      presents_[i] = nullptr;
      if (!empty_pasts_.empty()) {
        state_.inputs_[input_index_ + i] = empty_pasts_[i / 2].get();
      } else {
        state_.inputs_[input_index_ + i] = empty_past_.get();
      }
      state_.outputs_[output_index_ + i] = nullptr;
    }
  } else {
    assert(!past_present_share_buffer_);
    const auto element_bytes = Ort::SizeOf(type_);
    const auto rewind_length = static_cast<int64_t>(index);
    for (int i = 0; i < layer_count_ * 2; i++) {
      OrtValue& present = *presents_[i];
      const auto present_shape = present.GetTensorTypeAndShapeInfo()->GetShape();
      const auto capacity = layer_shapes_.empty() ? 0 : layer_shapes_[i / 2][2];
      auto new_shape = present_shape;
      new_shape[2] = capacity > 0 ? std::min(rewind_length, capacity) : rewind_length;
      const auto rows = static_cast<size_t>(new_shape[0]) * static_cast<size_t>(new_shape[1]);
      const auto bytes_per_token = static_cast<size_t>(new_shape[3]) * element_bytes;

      auto past = OrtValue::CreateTensor(Allocator(), new_shape, type_);
      auto past_span = ByteWrapTensor(Device(), *past);
      auto present_span = ByteWrapTensor(Device(), present);
      KeyValueCacheDetail::CopyRows(past_span, present_span,
                                    rows, static_cast<size_t>(present_shape[2]) * bytes_per_token,
                                    static_cast<size_t>(new_shape[2]) * bytes_per_token);
      pasts_[i] = std::move(past);
      state_.inputs_[input_index_ + i] = pasts_[i].get();
    }
  }
  if (layer_shapes_.empty())
    shape_[2] = static_cast<int64_t>(index);
  current_length_ = static_cast<int>(index);
  is_first_update_ = true;
}

}  // namespace Generators
