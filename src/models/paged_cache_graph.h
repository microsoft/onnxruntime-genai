// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "span.h"

#include <filesystem>
#include <string>
#include <string_view>
#include <utility>

namespace Generators {

std::string ReadPagedCacheGraphFile(const std::filesystem::path& path);

bool HasIsolatedPagedCacheBindings(
    const std::string& model_bytes, std::string_view block_table,
    std::span<const std::pair<std::string, std::string>> keys,
    std::span<const std::pair<std::string, std::string>> values);

}  // namespace Generators
