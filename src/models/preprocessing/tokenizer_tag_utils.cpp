// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "models/preprocessing/tokenizer_tag_utils.h"
#include "models/preprocessing/genai_tokenizer.h"
#include "models/model.h"
#include "config.h"

#include <vector>

namespace Generators {

// Tool-call marker strings used by the model families in the fallback map below.
static std::optional<int32_t> LookupToolMarkerInVocabulary(const std::string& tag_name, const Tokenizer& tokenizer) {
  using D = Config::Defaults;
  static const std::unordered_map<std::string_view, std::vector<const char*>> markers = {
      {D::BotTokenIdName, {"<tool_call>", "<|tool_call|>"}},
      {D::EotTokenIdName, {"</tool_call>", "<|/tool_call|>"}},
  };

  auto it = markers.find(tag_name);
  if (it == markers.end()) return std::nullopt;
  for (const char* marker : it->second) {
    // TokenToTokenId can return a prefix match or the unknown-token id, so only accept a
    // marker that also encodes to exactly that one token.
    const int32_t id = tokenizer.TokenToTokenId(marker);
    if (id < 0) continue;
    const auto ids = tokenizer.Encode(marker);
    if (ids.size() == 1 && ids[0] == id) return id;
  }
  return std::nullopt;
}

std::optional<int32_t> ResolveFallbackTokenId(const std::string& model_type,
                                              const std::string& tag_name,
                                              const Tokenizer& tokenizer) {
  // Hardcoded fallback token IDs for models whose genai_config.json doesn't yet include
  // bot/eot/bor/eor fields. Provides backward compatibility for Foundry Local when
  // consuming older model packages that predate these config fields.
  //
  // Model type  | Tag            | Token string    | Token ID
  // ------------|----------------|-----------------|--------
  // qwen2/qwen3| bot_token_id   | <tool_call>     | 151657
  // qwen2/qwen3| eot_token_id   | </tool_call>    | 151658
  // qwen3      | bor_token_id   | <think>         | 151667
  // qwen3      | eor_token_id   | </think>        | 151668
  // phi3        | bot_token_id   | <|tool_call|>   | 200025
  // phi3        | eot_token_id   | <|/tool_call|>  | 200026

  using D = Config::Defaults;
  // clang-format off
  static const std::unordered_map<std::string, std::unordered_map<std::string_view, int32_t>> fallback_map = {
      {"qwen2", {{D::BotTokenIdName, 151657}, {D::EotTokenIdName, 151658}}},
      {"qwen3", {{D::BotTokenIdName, 151657}, {D::EotTokenIdName, 151658}, {D::BorTokenIdName, 151667}, {D::EorTokenIdName, 151668}}},
      {"phi3",  {{D::BotTokenIdName, 200025}, {D::EotTokenIdName, 200026}}},
  };
  // clang-format on

  auto type_it = fallback_map.find(model_type);
  if (type_it == fallback_map.end()) {
    // NPU packages converted by Olive rename the qwen2/qwen3/phi3 type to "decoder-pipeline",
    // so the map above can't match them. Look the tool-call markers up in the vocabulary.
    if (model_type == "decoder-pipeline") return LookupToolMarkerInVocabulary(tag_name, tokenizer);
    return std::nullopt;
  }
  auto tag_it = type_it->second.find(tag_name);
  if (tag_it == type_it->second.end()) return std::nullopt;

  return tag_it->second;
}

}  // namespace Generators
