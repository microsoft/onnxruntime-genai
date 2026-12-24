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
namespace Generators {

std::string ComposeKeyValueName(const std::string& template_string, int index) {
  constexpr int32_t KeyValueNameLength = 64;
  char key_value_name[KeyValueNameLength];
  if (auto length = snprintf(key_value_name, std::size(key_value_name), template_string.c_str(), index);
      length < 0 || length >= KeyValueNameLength) {
    throw std::runtime_error("Unable to compose key value name from the provided template " + template_string +
                             ". This could be either due to an encoding error or the name being too long.");
  }
  return std::string(key_value_name);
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

namespace {

bool HasFixedSeqDim(const std::vector<int64_t>& shape) {
  return shape.size() >= 2 && shape[shape.size() - 2] > 0;
}

}  // namespace

int64_t AlignKeyValueCacheCapacity(const Model& model, int64_t seq_len,
                                   const std::vector<std::string>& input_names,
                                   const std::vector<std::string>& output_names) {
  if (!CanUseTopLevelDeviceKeyValueCachePolicy(model))
    return seq_len;
  const size_t block_size =
      model.p_device_kvcache_->GetKeyValueCacheBlockSize(model.config_->model.decoder.session_options);
  if (block_size == 0)
    return seq_len;

  const auto& session_info = model.session_info_;
  for (const auto& name : input_names) {
    if (HasFixedSeqDim(session_info.GetInputShape(name)))
      return seq_len;
  }
  for (const auto& name : output_names) {
    if (HasFixedSeqDim(session_info.GetOutputShape(name)))
      return seq_len;
  }
  return RoundUpToKvCacheBlock(seq_len, static_cast<int64_t>(block_size));
}

}  // namespace Generators
