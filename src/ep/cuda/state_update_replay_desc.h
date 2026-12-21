// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstdint>

namespace Generators::cuda {

struct StateUpdateReplayDescGpu {
  const void* source_state;
  void* destination_state;
  const void* value;
  const float* decay;
  const float* key;
  const float* delta;
  const void* source_aux_state;
  void* destination_aux_state;
  const int32_t* source_lengths;
  int32_t* destination_lengths;
  uint64_t channel_count;
  uint64_t state_width;
  uint64_t key_width;
  uint64_t key_head_count;
  uint64_t state_capacity;
  uint64_t aux_capacity;
  uint32_t capacity;
  uint32_t kept_count;
  uint32_t element_size;
  uint32_t compress_ratio;
  uint32_t kind;
  uint32_t use_accepted_indices;
  uint8_t accepted_indices[32];
};

}  // namespace Generators::cuda
