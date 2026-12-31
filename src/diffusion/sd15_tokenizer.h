// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>

#include "filesystem.h"
#include "models/preprocessing/genai_tokenizer.h"

namespace Generators::Diffusion {

struct Sd15Tokenizer {
  static constexpr int64_t kSequenceLength = 77;

  explicit Sd15Tokenizer(const fs::path& directory);
  Sd15Tokenizer(const Sd15Tokenizer&) = delete;
  Sd15Tokenizer& operator=(const Sd15Tokenizer&) = delete;
  std::array<int64_t, 2 * kSequenceLength> Encode(std::string_view negative_prompt, std::string_view prompt) const;

 private:
  std::unordered_map<std::string, std::string> html_entities_;
  Tokenizer tokenizer_;
};

}  // namespace Generators::Diffusion
