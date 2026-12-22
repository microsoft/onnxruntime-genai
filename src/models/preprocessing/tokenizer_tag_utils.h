// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include <optional>
#include <string>
#include <unordered_map>

namespace Generators {

struct Tokenizer;

// Resolves a fallback token ID for models whose genai_config.json doesn't yet include
// bot/eot/bor/eor token IDs in the model section. This exists specifically for
// Foundry Local backward compatibility with older model packages that predate
// these config fields.
//
// Returns the hardcoded token ID when the model type and tag are in the fallback map.
// "decoder-pipeline" packages (for example NPU models converted by Olive) no longer carry
// their original model type, so for them the tool-call markers (bot/eot) are looked up in
// the tokenizer vocabulary instead. Returns std::nullopt otherwise.
std::optional<int32_t> ResolveFallbackTokenId(const std::string& model_type,
                                              const std::string& tag_name,
                                              const Tokenizer& tokenizer);

}  // namespace Generators
