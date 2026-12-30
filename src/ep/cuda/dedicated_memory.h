// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace Generators {

// CUDA's LUID node mask can select a nonzero DXGI node, or multiple nodes of a linked adapter.
template <typename Query>
std::optional<size_t> QueryCudaNodeMemory(uint32_t node_mask, Query query) {
  std::optional<size_t> available;
  for (uint32_t node = 0; node < 32; ++node) {
    if (!(node_mask & (uint32_t{1} << node))) continue;
    const auto node_available = query(node);
    if (!node_available) return std::nullopt;
    available = available ? std::min(*available, *node_available) : node_available;
  }
  return available;
}

}  // namespace Generators
