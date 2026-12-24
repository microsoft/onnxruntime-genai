// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "span.h"

#include <filesystem>
#include <string>
#include <string_view>
#include <utility>

namespace Generators {

enum class PagedHostViewMode {
  PowerOfTwo,
  Tight32,
  Exact,
};

struct PagedHostViewConfig {
  bool enabled{false};
  PagedHostViewMode mode{PagedHostViewMode::PowerOfTwo};
};

// Reads and eagerly validates ORTGENAI_MLX_PAGED_HOST_VIEWS,
// ORTGENAI_MLX_PAGED_HOST_TIGHT_VIEWS, and ORTGENAI_MLX_PAGED_HOST_EXACT_VIEWS.
// Throws std::invalid_argument on malformed values or mutually exclusive tight/exact flags.
PagedHostViewConfig ReadPagedHostViewConfigFromEnv();

std::string ReadPagedCacheGraphFile(const std::filesystem::path& path, std::string* reason = nullptr);

bool HasIsolatedPagedCacheBindings(
    const std::string& model_bytes, std::string_view block_table,
    std::span<const std::pair<std::string, std::string>> keys,
    std::span<const std::pair<std::string, std::string>> values,
    std::string* reason = nullptr);

}  // namespace Generators
