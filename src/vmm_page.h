// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include <cstdint>

namespace Generators {

struct VmmPage {
  uint64_t handle{};
  bool mapped{};
};

// Preserve each completed cleanup phase so retries never unmap an already-unmapped address.
template <typename Unmap, typename Release>
bool ReleaseVmmPage(VmmPage& page, Unmap unmap, Release release) noexcept {
  if (page.mapped) {
    if (!unmap()) return false;
    page.mapped = false;
  }
  if (page.handle != 0) {
    if (!release(page.handle)) return false;
    page.handle = 0;
  }
  return true;
}

}  // namespace Generators
