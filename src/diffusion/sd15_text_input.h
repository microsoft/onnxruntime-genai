// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <array>
#include <cstdint>
#include <string_view>

#include "filesystem.h"
#include "models/preprocessing/genai_tokenizer.h"

namespace Generators::Diffusion {

struct Sd15TextInput {
  static constexpr int64_t kSequenceLength = 77;

  explicit Sd15TextInput(const fs::path& directory);
  Sd15TextInput(const Sd15TextInput&) = delete;
  Sd15TextInput& operator=(const Sd15TextInput&) = delete;
  std::array<int64_t, 2 * kSequenceLength> Encode(std::string_view negative_prompt, std::string_view prompt) const;

 private:
  Tokenizer tokenizer_;
};

}  // namespace Generators::Diffusion
