// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "shared_kv_cache.h"

#include "models/kv_mirror.h"

#include <algorithm>
#include "windowed_kv_cache.h"

namespace Generators {

void SharedKeyValueCache::Update(DeviceSpan<int32_t> /*beam_indices*/, int total_length) {
  window_start_ = std::min(current_length_, total_length);
  current_length_ = total_length;
}

void SharedKeyValueCache::RewindTo(size_t index) {
  CheckWindowedKvCacheRewind(windowed_cache_size_, current_length_, index);
  current_length_ = static_cast<int>(index);
}

void SharedKeyValueCache::CollectKvMirrorSources(std::vector<KvMirrorSource>& sources) {
  if (windowed_cache_size_ > 0)
    throw std::runtime_error("KV handoff buffers do not support sliding-window KV caches.");
  for (size_t i = 0; i < presents_.size(); ++i) {
    auto shape = presents_[i]->GetTensorTypeAndShapeInfo()->GetShape();
    if (shape.size() != 4 || shape[0] != 1)
      throw std::runtime_error("KV handoff buffers need batch size 1 and rank-4 KV tensors.");
    sources.push_back({input_name_strings_[i], presents_[i].get(),
                       i % 2 ? KvBufferRegion::Kind::Value : KvBufferRegion::Kind::Key,
                       static_cast<size_t>(shape[1]), static_cast<size_t>(shape[2]),
                       static_cast<size_t>(shape[3]) * Ort::SizeOf(type_)});
  }
}

std::pair<size_t, size_t> SharedKeyValueCache::KvMirrorWindow() const {
  return {static_cast<size_t>(window_start_), static_cast<size_t>(current_length_)};
}

}  // namespace Generators
