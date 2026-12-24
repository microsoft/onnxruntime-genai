// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "config_utils.h"

#include <algorithm>
#include <charconv>
#include <limits>
#include <stdexcept>
#include <string>

namespace Generators {

namespace {
constexpr std::string_view kKvCacheQuantizationBitsDisabled = "0";
constexpr std::string_view kKvCacheQuantizationBits4 = "4";
constexpr std::string_view kKvCacheQuantizationBits8 = "8";
constexpr std::string_view kKvCacheQuantizationBitsOptionName = "kvCacheQuantizationBits";
constexpr std::string_view kKvCacheBlockSizeOptionName = "kv_cache_block_size";
}  // namespace

int GetKvCacheQuantizationBits(const Config::SessionOptions& session_options,
                               std::string_view provider_name) {
  const auto normalized_provider = NormalizeProviderName(provider_name);
  for (auto provider_options_it = session_options.provider_options.rbegin();
       provider_options_it != session_options.provider_options.rend();
       ++provider_options_it) {
    if (NormalizeProviderName(provider_options_it->name) != normalized_provider) {
      continue;
    }

    const auto option_it = std::find_if(provider_options_it->options.begin(),
                                        provider_options_it->options.end(),
                                        [](const Config::NamedString& option) {
                                          return option.first == kKvCacheQuantizationBitsOptionName;
                                        });
    if (option_it == provider_options_it->options.end() || option_it->second == kKvCacheQuantizationBitsDisabled) {
      return 0;
    }

    const auto& quantization_bits = option_it->second;

    if (quantization_bits == kKvCacheQuantizationBits4) {
      return 4;
    }

    if (quantization_bits == kKvCacheQuantizationBits8) {
      return 8;
    }

    throw std::runtime_error("Unsupported kvCacheQuantizationBits value: " + quantization_bits +
                             ". Only " + std::string(kKvCacheQuantizationBitsDisabled) +
                             " (disabled), " + std::string(kKvCacheQuantizationBits4) +
                             ", and " + std::string(kKvCacheQuantizationBits8) +
                             " are supported.");
  }

  return 0;
}

size_t GetKvCacheBlockSize(const Config::SessionOptions& session_options,
                           std::string_view provider_name) {
  const auto normalized_provider = NormalizeProviderName(provider_name);
  // Session setup appends the first entry for a provider, so read the same one.
  const auto provider_options_it = std::find_if(session_options.provider_options.begin(),
                                                session_options.provider_options.end(),
                                                [&](const Config::ProviderOptions& provider_options) {
                                                  return NormalizeProviderName(provider_options.name) == normalized_provider;
                                                });
  if (provider_options_it == session_options.provider_options.end()) {
    return 0;
  }

  const auto option_it = std::find_if(provider_options_it->options.begin(),
                                      provider_options_it->options.end(),
                                      [](const Config::NamedString& option) {
                                        return option.first == kKvCacheBlockSizeOptionName;
                                      });
  if (option_it == provider_options_it->options.end()) {
    return 0;
  }

  const auto& value_str = option_it->second;
  int64_t parsed = 0;
  const auto [ptr, ec] = std::from_chars(value_str.data(), value_str.data() + value_str.size(), parsed);
  if (ec != std::errc{} || ptr != value_str.data() + value_str.size() || parsed < 0 ||
      parsed > std::numeric_limits<int>::max() || (parsed & (parsed - 1)) != 0) {
    throw std::runtime_error("Unsupported kv_cache_block_size value: " + value_str +
                             ". Expected 0 (disabled) or a power of two that fits in a 32-bit integer.");
  }
  return static_cast<size_t>(parsed);
}

}  // namespace Generators
