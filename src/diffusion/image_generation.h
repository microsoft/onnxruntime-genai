// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "span.h"

namespace Generators::Diffusion {

struct ImageInput {
  std::span<const uint8_t> pixels;
  int width;
  int height;
  size_t row_stride;
};

struct ImageRequest {
  std::string prompt;
  std::string negative_prompt;
  int width;
  int height;
  int steps;
  std::optional<float> guidance;
  uint64_t seed;
  std::optional<ImageInput> reference_image{};
};

struct ImageResult {
  int width;
  int height;
  uint64_t seed;
  std::vector<uint8_t> rgb;
};

struct ImageCallbacks {
  int preview_interval{};
  std::function<bool()> is_cancelled;
  std::function<bool(int completed, int total, ImageResult* preview)> progress;
};

struct Cancelled : std::runtime_error {
  Cancelled() : std::runtime_error("Image generation cancelled.") {}
};

struct Busy : std::runtime_error {
  Busy() : std::runtime_error("Diffuser is busy.") {}
};

}  // namespace Generators::Diffusion
