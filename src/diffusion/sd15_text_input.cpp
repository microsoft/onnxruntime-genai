// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "sd15_text_input.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace Generators::Diffusion {

Sd15TextInput::Sd15TextInput(const fs::path& directory)
    : tokenizer_{directory, /*add_special_tokens=*/true, /*clip_text_normalization=*/true} {}

std::array<int64_t, 2 * Sd15TextInput::kSequenceLength> Sd15TextInput::Encode(
    std::string_view negative_prompt, std::string_view prompt) const {
  if (negative_prompt.find('\0') != std::string_view::npos || prompt.find('\0') != std::string_view::npos)
    throw std::invalid_argument("Image prompts must not contain embedded nulls.");

  const std::string negative{negative_prompt};
  const std::string positive{prompt};
  std::array<const char*, 2> prompts{negative.c_str(), positive.c_str()};
  const auto tokens = tokenizer_.EncodeBatchRows(prompts);
  constexpr int64_t bos = 49406;
  constexpr int64_t eos = 49407;
  std::array<int64_t, 2 * kSequenceLength> ids;
  ids.fill(eos);
  for (size_t i = 0; i < tokens.size(); ++i) {
    const auto& row = tokens[i];
    if (row.size() < 2 || row.front() != bos || row.back() != eos)
      throw std::runtime_error("Stable Diffusion 1.5 requires CLIP beginning- and end-of-text tokens.");
    std::copy_n(row.begin(), std::min(row.size() - 1, static_cast<size_t>(kSequenceLength - 1)),
                ids.data() + i * kSequenceLength);
  }
  return ids;
}

}  // namespace Generators::Diffusion
