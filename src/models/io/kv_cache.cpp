// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
// Modifications Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.

#include "generator/generators.h"
#include "ep/openvino/interface.h"
#include "ep/qnn/interface.h"
#include "../model.h"
#include "conv_kv_cache.h"
#include "ep_managed_sliding_kv_cache.h"
#include "kv_cache.h"
#include "model_managed_kv_cache.h"
#include "quantized_regular_kv_cache.h"
#include "regular_kv_cache.h"
#include "shared_kv_cache.h"
#include "static_kv_cache.h"
#include "windowed_kv_cache.h"
#include <algorithm>
#include <limits>

namespace Generators {

namespace {

struct IndexedNameTemplate {
  std::string prefix;
  std::string suffix;
  bool has_index{};
  bool zero_pad{};
  size_t width{};
};

[[noreturn]] void ThrowMalformedTemplate(std::string_view template_string, std::string_view name_kind,
                                         std::string_view reason) {
  throw std::runtime_error("Unable to compose " + std::string{name_kind} + " from malformed template " +
                           std::string{template_string} + "; " + std::string{reason} + ".");
}

bool IsDecimalDigit(char c) { return c >= '0' && c <= '9'; }

IndexedNameTemplate ParseIndexedNameTemplate(std::string_view template_string, std::string_view name_kind) {
  // Metadata lookup uses the whole string but session binding uses a C string, so a NUL would split them.
  if (template_string.find('\0') != std::string_view::npos) {
    throw std::runtime_error("Unable to compose " + std::string{name_kind} +
                             " from a template containing an embedded NUL character.");
  }

  constexpr size_t max_width = 255;
  IndexedNameTemplate parsed;
  std::string* literal = &parsed.prefix;
  for (size_t i = 0; i < template_string.size(); ++i) {
    if (template_string[i] != '%') {
      literal->push_back(template_string[i]);
      continue;
    }
    if (++i == template_string.size())
      ThrowMalformedTemplate(template_string, name_kind, "it ends with an incomplete '%' sequence");
    if (template_string[i] == '%') {
      literal->push_back('%');
      continue;
    }
    if (parsed.has_index)
      ThrowMalformedTemplate(template_string, name_kind, "expected at most one integer placeholder");
    for (; i < template_string.size() && template_string[i] == '0'; ++i)
      parsed.zero_pad = true;
    for (; i < template_string.size() && IsDecimalDigit(template_string[i]); ++i) {
      parsed.width = parsed.width * 10 + static_cast<size_t>(template_string[i] - '0');
      if (parsed.width > max_width)
        ThrowMalformedTemplate(template_string, name_kind, "the placeholder width is too large");
    }
    if (i == template_string.size() || (template_string[i] != 'd' && template_string[i] != 'i'))
      ThrowMalformedTemplate(template_string, name_kind, "only %d, %i, and %% are supported");
    parsed.has_index = true;
    literal = &parsed.suffix;
  }
  return parsed;
}

std::string FormatIndex(const IndexedNameTemplate& parsed, int index) {
  std::string digits = std::to_string(index);
  if (digits.size() >= parsed.width)
    return digits;
  const size_t padding = parsed.width - digits.size();
  if (!parsed.zero_pad)
    return std::string(padding, ' ') + digits;
  digits.insert(index < 0 ? 1 : 0, padding, '0');
  return digits;
}

}  // namespace

void ValidateIndexedNameTemplate(std::string_view template_string, std::string_view name_kind) {
  if (!template_string.empty())
    ParseIndexedNameTemplate(template_string, name_kind);
}

std::vector<int> DiscoverIndexedNameLayers(std::string_view template_string,
                                           const std::vector<std::string>& names,
                                           std::string_view name_kind) {
  std::vector<int> layers;
  if (template_string.empty())
    return layers;
  const auto parsed = ParseIndexedNameTemplate(template_string, name_kind);
  if (!parsed.has_index)
    return layers;

  const auto& prefix = parsed.prefix;
  const auto& suffix = parsed.suffix;
  for (const auto& name : names) {
    if (name.size() <= prefix.size() + suffix.size() ||
        name.compare(0, prefix.size(), prefix) != 0 ||
        name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0)
      continue;
    const std::string_view field{name.data() + prefix.size(), name.size() - prefix.size() - suffix.size()};
    const auto first_digit = field.find_first_not_of(' ');
    if (first_digit == std::string_view::npos)
      continue;
    int index = 0;
    bool is_decimal = true;
    for (size_t i = first_digit; i < field.size(); ++i) {
      if (!IsDecimalDigit(field[i])) {
        is_decimal = false;
        break;
      }
      const int digit = field[i] - '0';
      if (index > (std::numeric_limits<int>::max() - digit) / 10) {
        is_decimal = false;
        break;
      }
      index = index * 10 + digit;
    }
    // Require an exact round trip so the discovered name is the one later composed and bound.
    if (is_decimal && FormatIndex(parsed, index) == field)
      layers.push_back(index);
  }
  std::sort(layers.begin(), layers.end());
  return layers;
}

std::string ComposeKeyValueName(const std::string& template_string, int index,
                                size_t max_length, std::string_view name_kind) {
  const auto parsed = ParseIndexedNameTemplate(template_string, name_kind);
  std::string result = parsed.prefix;
  if (parsed.has_index)
    result += FormatIndex(parsed, index);
  result += parsed.suffix;
  if (result.size() >= max_length) {
    throw std::runtime_error("Unable to compose " + std::string{name_kind} +
                             " from template " + template_string +
                             "; the expanded name is too long.");
  }
  return result;
}

namespace {

bool IsAttentionCacheNeeded(const Model& model) {
  const auto& key_template = model.config_->model.decoder.inputs.past_key_names;
  const auto placeholder = key_template.find('%');
  if (placeholder == std::string::npos) {
    return false;
  }

  auto prefix = key_template.substr(0, placeholder);
  auto suffix = key_template.substr(placeholder + 2);
  for (const auto& name : model.session_info_.GetInputNames()) {
    if (name.size() > prefix.size() + suffix.size() &&
        name.compare(0, prefix.size(), prefix) == 0 &&
        name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0)
      return true;
  }
  return false;
}

}  // namespace

bool CanUseTopLevelDeviceKeyValueCachePolicy(const Model& model) {
  return model.config_->model.decoder.pipeline.empty();
}

bool UsesNonRewindableWindowedKeyValueCache(
    const Model& model, const Config::Model::Decoder& decoder) {
  return CanUseTopLevelDeviceKeyValueCachePolicy(model) &&
         !IsOpenVINOStatefulModel(model) &&
         !IsQNNStatefulModel(model) &&
         model.p_device_kvcache_->UsesNonRewindableWindowedKeyValueCache(decoder);
}

bool SelectsWindowedKeyValueCache(const Model& model) {
  return !HasConvKeyValueCache(model) &&
         IsAttentionCacheNeeded(model) &&
         UsesNonRewindableWindowedKeyValueCache(model, model.config_->model.decoder);
}

size_t ResolveKeyValueCacheSlotWidth(const Config::Model::Decoder& decoder,
                                     bool is_prefill,
                                     size_t next_input_width) {
  if (is_prefill && decoder.sliding_window.has_value() &&
      decoder.sliding_window->slide_key_value_cache &&
      decoder.sliding_window->window_size > 0) {
    return static_cast<size_t>(decoder.sliding_window->window_size);
  }
  return next_input_width;
}

std::unique_ptr<KeyValueCache> CreateStandardKeyValueCache(State& state) {
  // LFM2 models interleave attention and conv layers, requiring a cache that handles
  // both KV cache for attention layers and fixed-size conv state for conv layers.
  if (HasConvKeyValueCache(state.model_)) {
    return std::make_unique<ConvKeyValueCache>(state);
  }

  if (!IsAttentionCacheNeeded(state.model_)) {
    return nullptr;
  }

  if (UsesNonRewindableWindowedKeyValueCache(
          state.model_, state.model_.config_->model.decoder)) {
    return std::make_unique<WindowedKeyValueCache>(state);
  }

  const int kv_cache_quantization_bits =
      state.model_.p_device_kvcache_->GetKeyValueCacheQuantizationBits(state.model_.config_->model.decoder.session_options);

  if (ShouldUseSharedPastPresentKeyValueCache(state)) {
    const int windowed_cache_size = GetWindowedKeyValueCacheSize(
        state.model_, state.params_->search, state.params_->search.max_length);
    if (windowed_cache_size > 0) {
      return std::make_unique<EpManagedSlidingKeyValueCache>(state);
    }
    if (kv_cache_quantization_bits == 4 || kv_cache_quantization_bits == 8) {
      return std::make_unique<QuantizedSharedKeyValueCache>(state);
    }
    return std::make_unique<SharedKeyValueCache>(state);
  }

  if (kv_cache_quantization_bits == 4 || kv_cache_quantization_bits == 8) {
    return std::make_unique<QuantizedRegularKeyValueCache>(state);
  }
  return std::make_unique<RegularKeyValueCache>(state);
}

std::unique_ptr<KeyValueCache> CreateModelManagedKeyValueCache(State& state) {
  if (g_log.enabled)
    Log("info", "CreateKeyValueCache: Creating ModelManagedKeyValueCache");
  return std::make_unique<ModelManagedKeyValueCache>(state);
}

}  // namespace Generators
