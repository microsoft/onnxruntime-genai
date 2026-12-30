// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstddef>

namespace Generators {
namespace cuda {

// Kernel parameters are limited to 4 KiB below Volta, and the payload shares that space with other arguments.
constexpr std::size_t kMaxStoreBytes = 4032;

}  // namespace cuda
}  // namespace Generators
