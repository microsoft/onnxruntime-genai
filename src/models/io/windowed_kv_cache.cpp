// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "windowed_kv_cache.h"

#include "generator/generators.h"
#include "../../logging.h"
#include "../../make_string.h"
#include "../../narrow.h"
#include "../model.h"
#include "../threadpool.h"
#include "../utils.h"

namespace Generators {

void CheckWindowedKvCacheRewind(int windowed_cache_size, int current_length, size_t index) {
  // Sliding-window layers hold only the most recent windowed_cache_size positions, anchored
  // at cache index 0.  Once anything has been evicted, position i no longer lives at cache
  // offset i, so a rewind would silently read misaligned keys.  Refuse instead of returning
  // wrong logits.
  //
  // Note: this rejects rewinds to an index that is still resident as well.  With a shared
  // past/present buffer the rewind is purely logical; the kernel re-derives the resident range
  // from seqlens_k as [T - min(T, C), T).  Rewinding to i would make it read
  // [i - min(i, C), i) while the buffer still physically holds [T - min(T, C), T).  Those
  // ranges only coincide when nothing has been evicted; supporting the resident case would
  // require left-shifting every sliding layer's cache, which is not implemented.
  if (windowed_cache_size > 0 && current_length > windowed_cache_size &&
      index < static_cast<size_t>(current_length)) {
    throw std::runtime_error(
        "Cannot rewind to " + std::to_string(index) +
        ": the sliding-window KV cache holds only the last " +
        std::to_string(windowed_cache_size) + " of " + std::to_string(current_length) +
        " positions, so the tokens needed at that point have already been evicted. Increase "
        "model.decoder.sliding_window.cache_slack in genai_config.json to keep more positions "
        "resident, or rewind before the cache fills.");
  }
}

namespace {

std::vector<size_t> MakeAllLayerIndices(size_t layer_count) {
  std::vector<size_t> v(layer_count);
  std::iota(v.begin(), v.end(), size_t{0});
  return v;
}

}  // namespace

std::vector<WindowedKeyValueCache::LayerState> WindowedKeyValueCache::MakeInitialPerLayerStates(
    size_t layer_count,
    size_t initial_window_size,
    const CacheTensorShape& initial_key_cache_shape_in,
    const CacheTensorShape& initial_key_cache_shape_out,
    const CacheTensorShape& initial_value_cache_shape_in,
    const CacheTensorShape& initial_value_cache_shape_out) {
  std::vector<LayerState> per_layer_states{};
  per_layer_states.reserve(layer_count);

  for (size_t i = 0; i < layer_count; ++i) {
    LayerState layer_state{};
    layer_state.window_size = initial_window_size;
    layer_state.key_cache_shape_in = initial_key_cache_shape_in;
    layer_state.value_cache_shape_in = initial_value_cache_shape_in;
    layer_state.key_cache_shape_out = initial_key_cache_shape_out;
    layer_state.value_cache_shape_out = initial_value_cache_shape_out;
    per_layer_states.push_back(std::move(layer_state));
  }

  return per_layer_states;
}

void WindowedKeyValueCache::ValidateModel(const Model& model) {
  const auto& decoder = model.config_->model.decoder;
  if (decoder.num_hidden_layers <= 0) {
    throw std::runtime_error(
        "Expected there to be at least 1 layer in the model. Actual: " +
        std::to_string(decoder.num_hidden_layers) +
        ". Please check the num_hidden_layers attribute in the model configuration.");
  }
  if (!decoder.sliding_window.has_value()) {
    throw std::runtime_error("WindowedKeyValueCache requires model.decoder.sliding_window.");
  }

  const int initial_window_size = decoder.sliding_window->window_size;
  if (initial_window_size <= 1) {
    throw std::runtime_error(
        "Initial window size must be greater than 1. Actual: " +
        std::to_string(initial_window_size) +
        ". Please check the sliding_window.window_size attribute in the model configuration.");
  }

  const int64_t context_length = model.config_->model.context_length;
  const int64_t minimum_context_length = 2 * static_cast<int64_t>(initial_window_size);
  if (context_length <= 0 || context_length < minimum_context_length) {
    throw std::runtime_error(
        "Invalid sliding window configuration: context_length (" +
        std::to_string(context_length) +
        ") must be greater than or equal to 2 * sliding_window.window_size (2 * " +
        std::to_string(initial_window_size) + " = " +
        std::to_string(minimum_context_length) +
        "). Please check the model.context_length and sliding_window.window_size attributes "
        "in the model configuration.");
  }

  const auto first_key_name = ComposeKeyValueName(decoder.inputs.past_key_names, 0);
  const auto type = model.session_info_.GetInputDataType(first_key_name);
  if (type != Ort::TypeToTensorType<uint8_t>) {
    throw std::runtime_error(
        "Expected input data type to be uint8_t for WindowedKeyValueCache. Actual: " +
        std::to_string(type));
  }
}

WindowedKeyValueCache::WindowedKeyValueCache(State& state)
    : state_{state},
      layer_count_{narrow<size_t>(std::max(0, model_.config_->model.decoder.num_hidden_layers))},
      all_layer_indices_(MakeAllLayerIndices(layer_count_)) {
  ValidateModel(model_);

  if (state_.params_->BatchBeamSize() != 1) {
    throw std::runtime_error("Batch beam size must be 1 for WindowedKeyValueCache.");
  }

  const auto initial_window_size = model_.config_->model.decoder.sliding_window->window_size;
  configured_window_size_ = static_cast<size_t>(initial_window_size);

  const int64_t num_key_value_heads = model_.config_->model.decoder.num_key_value_heads;
  const int64_t head_size = model_.config_->model.decoder.head_size;
  const int64_t context_length = model_.config_->model.context_length;
  const int64_t initial_window_len = initial_window_size;

  const auto initial_key_cache_shape_in =
      CacheTensorShape{num_key_value_heads, 1, head_size, context_length - initial_window_len};

  const auto initial_key_cache_shape_out =
      CacheTensorShape{num_key_value_heads, 1, head_size, initial_window_len};

  const auto initial_value_cache_shape_in =
      CacheTensorShape{num_key_value_heads, 1, context_length - initial_window_len, head_size};

  const auto initial_value_cache_shape_out =
      CacheTensorShape{num_key_value_heads, 1, initial_window_len, head_size};

  per_layer_states_ = MakeInitialPerLayerStates(layer_count_, static_cast<size_t>(initial_window_size),
                                                initial_key_cache_shape_in, initial_key_cache_shape_out,
                                                initial_value_cache_shape_in, initial_value_cache_shape_out);

  for (int i = 0; i < static_cast<int>(layer_count_); ++i) {
    input_name_strings_.emplace_back(ComposeKeyValueName(model_.config_->model.decoder.inputs.past_key_names, i));
    input_name_strings_.emplace_back(ComposeKeyValueName(model_.config_->model.decoder.inputs.past_value_names, i));

    output_name_strings_.emplace_back(ComposeKeyValueName(model_.config_->model.decoder.outputs.present_key_names, i));
    output_name_strings_.emplace_back(ComposeKeyValueName(model_.config_->model.decoder.outputs.present_value_names, i));
  }

  type_ = Ort::TypeToTensorType<uint8_t>;

  for (size_t i = 0; i < layer_count_; ++i) {
    key_caches_in_.push_back(
        OrtValue::CreateTensor(Allocator(), initial_key_cache_shape_in, type_));
    std::fill_n(key_caches_in_[i]->GetTensorMutableData<uint8_t>(),
                ElementCountFromShape(initial_key_cache_shape_in),
                static_cast<uint8_t>(model_.config_->model.decoder.sliding_window->pad_value));

    value_caches_in_.push_back(
        OrtValue::CreateTensor(Allocator(), initial_value_cache_shape_in, type_));
    std::fill_n(value_caches_in_[i]->GetTensorMutableData<uint8_t>(),
                ElementCountFromShape(initial_value_cache_shape_in),
                static_cast<uint8_t>(model_.config_->model.decoder.sliding_window->pad_value));

    key_caches_out_.push_back(
        OrtValue::CreateTensor(Allocator(), initial_key_cache_shape_out, type_));
    std::fill_n(key_caches_out_[i]->GetTensorMutableData<uint8_t>(),
                ElementCountFromShape(initial_key_cache_shape_out),
                static_cast<uint8_t>(model_.config_->model.decoder.sliding_window->pad_value));
    value_caches_out_.push_back(
        OrtValue::CreateTensor(Allocator(), initial_value_cache_shape_out, type_));
    std::fill_n(value_caches_out_[i]->GetTensorMutableData<uint8_t>(),
                ElementCountFromShape(initial_value_cache_shape_out),
                static_cast<uint8_t>(model_.config_->model.decoder.sliding_window->pad_value));
  }
}

void WindowedKeyValueCache::Add() {
  input_index_ = state_.inputs_.size();
  output_index_ = state_.outputs_.size();

  for (size_t layer_idx = 0; layer_idx < layer_count_; ++layer_idx) {
    state_.inputs_.push_back(key_caches_in_[layer_idx].get());
    state_.input_names_.push_back(input_name_strings_[2 * layer_idx].c_str());

    state_.inputs_.push_back(value_caches_in_[layer_idx].get());
    state_.input_names_.push_back(input_name_strings_[2 * layer_idx + 1].c_str());

    state_.outputs_.push_back(key_caches_out_[layer_idx].get());
    state_.output_names_.push_back(output_name_strings_[2 * layer_idx].c_str());

    state_.outputs_.push_back(value_caches_out_[layer_idx].get());
    state_.output_names_.push_back(output_name_strings_[2 * layer_idx + 1].c_str());
  }
}

void WindowedKeyValueCache::PrepareLayer(size_t layer_idx, size_t next_kv_width) {
  assert(layer_idx < layer_count_);
  if (next_kv_width != 1 && next_kv_width != configured_window_size_) {
    throw std::runtime_error(
        "WindowedKeyValueCache only supports window_size or single-token KV slot widths");
  }

  auto& layer_state = per_layer_states_[layer_idx];
  if (!layer_state.has_uncommitted_output && layer_state.window_size == next_kv_width) {
    return;
  }

  const int64_t num_key_value_heads = model_.config_->model.decoder.num_key_value_heads;
  const int64_t head_size = model_.config_->model.decoder.head_size;
  const int64_t context_length = model_.config_->model.context_length;
  const auto pad_value = static_cast<uint8_t>(model_.config_->model.decoder.sliding_window->pad_value);

  const int64_t in_len = layer_state.key_cache_shape_in[3];
  const int64_t out_capacity = layer_state.key_cache_shape_out[3];
  const int64_t out_len = layer_state.has_uncommitted_output ? out_capacity : int64_t{0};
  const int64_t target_out_len = static_cast<int64_t>(next_kv_width);
  const int64_t target_in_len = context_length - target_out_len;

  // Keep the newest entries from (key_caches_in_ ++ uncommitted key_caches_out_) that fit in target_in_len.
  const int64_t available = in_len + out_len;
  int64_t leading_pad = 0;
  int64_t kept_from_out = 0;
  int64_t kept_from_in = 0;
  int64_t drop_from_in = 0;
  if (available >= target_in_len) {
    kept_from_out = std::min(out_len, target_in_len);
    kept_from_in = target_in_len - kept_from_out;
    drop_from_in = in_len - kept_from_in;
  } else {
    leading_pad = target_in_len - available;
    kept_from_out = out_len;
    kept_from_in = in_len;
  }

  const bool same_shape = (layer_state.window_size == next_kv_width);
  const CacheTensorShape updated_key_shape_in{num_key_value_heads, 1, head_size, target_in_len};
  const CacheTensorShape updated_key_shape_out{num_key_value_heads, 1, head_size, target_out_len};
  const CacheTensorShape updated_val_shape_in{num_key_value_heads, 1, target_in_len, head_size};
  const CacheTensorShape updated_val_shape_out{num_key_value_heads, 1, target_out_len, head_size};

  std::unique_ptr<OrtValue> new_key_in;
  std::unique_ptr<OrtValue> new_val_in;
  uint8_t* key_in_src = key_caches_in_[layer_idx]->GetTensorMutableData<uint8_t>();
  uint8_t* key_out_src = key_caches_out_[layer_idx]->GetTensorMutableData<uint8_t>();
  uint8_t* val_in_src = value_caches_in_[layer_idx]->GetTensorMutableData<uint8_t>();
  uint8_t* val_out_src = value_caches_out_[layer_idx]->GetTensorMutableData<uint8_t>();
  uint8_t* key_dst = key_in_src;
  uint8_t* val_dst = val_in_src;

  if (!same_shape) {
    new_key_in = OrtValue::CreateTensor(Allocator(), updated_key_shape_in, type_);
    new_val_in = OrtValue::CreateTensor(Allocator(), updated_val_shape_in, type_);
    key_dst = new_key_in->GetTensorMutableData<uint8_t>();
    val_dst = new_val_in->GetTensorMutableData<uint8_t>();
  }

  const int64_t num_key_chunks = static_cast<int64_t>(num_key_value_heads) * head_size;
  const int64_t out_skip = out_len - kept_from_out;
  for (int64_t j = 0; j < num_key_chunks; ++j) {
    uint8_t* dst_row = key_dst + j * target_in_len;
    if (leading_pad > 0) {
      std::fill_n(dst_row, leading_pad, pad_value);
    }
    if (kept_from_in > 0) {
      const uint8_t* src_in = key_in_src + j * in_len + drop_from_in;
      std::copy_n(src_in, kept_from_in, dst_row + leading_pad);
    }
    if (kept_from_out > 0) {
      const uint8_t* src_out = key_out_src + j * out_capacity + out_skip;
      std::copy_n(src_out, kept_from_out, dst_row + leading_pad + kept_from_in);
    }
  }

  for (int64_t j = 0; j < num_key_value_heads; ++j) {
    uint8_t* dst_head = val_dst + j * target_in_len * head_size;
    if (leading_pad > 0) {
      std::fill_n(dst_head, leading_pad * head_size, pad_value);
    }
    if (kept_from_in > 0) {
      const uint8_t* src_in = val_in_src + (j * in_len + drop_from_in) * head_size;
      std::copy_n(src_in, kept_from_in * head_size, dst_head + leading_pad * head_size);
    }
    if (kept_from_out > 0) {
      const uint8_t* src_out = val_out_src + (j * out_capacity + out_skip) * head_size;
      std::copy_n(src_out, kept_from_out * head_size, dst_head + (leading_pad + kept_from_in) * head_size);
    }
  }

  if (!same_shape) {
    key_caches_in_[layer_idx] = std::move(new_key_in);
    key_caches_out_[layer_idx] = OrtValue::CreateTensor(Allocator(), updated_key_shape_out, type_);
    std::fill_n(key_caches_out_[layer_idx]->GetTensorMutableData<uint8_t>(),
                ElementCountFromShape(updated_key_shape_out), pad_value);

    value_caches_in_[layer_idx] = std::move(new_val_in);
    value_caches_out_[layer_idx] = OrtValue::CreateTensor(Allocator(), updated_val_shape_out, type_);
    std::fill_n(value_caches_out_[layer_idx]->GetTensorMutableData<uint8_t>(),
                ElementCountFromShape(updated_val_shape_out), pad_value);

    layer_state.window_size = next_kv_width;
    layer_state.key_cache_shape_in = updated_key_shape_in;
    layer_state.key_cache_shape_out = updated_key_shape_out;
    layer_state.value_cache_shape_in = updated_val_shape_in;
    layer_state.value_cache_shape_out = updated_val_shape_out;

    state_.inputs_[input_index_ + 2 * layer_idx] = key_caches_in_[layer_idx].get();
    state_.inputs_[input_index_ + 2 * layer_idx + 1] = value_caches_in_[layer_idx].get();
    state_.outputs_[output_index_ + 2 * layer_idx] = key_caches_out_[layer_idx].get();
    state_.outputs_[output_index_ + 2 * layer_idx + 1] = value_caches_out_[layer_idx].get();
  }

  layer_state.has_uncommitted_output = false;
}

void WindowedKeyValueCache::Prepare(DeviceSpan<int32_t> /*beam_indices*/, int /*total_length*/, size_t next_kv_width) {
  last_legacy_update_length_ = 0;
  const bool needs_work = std::any_of(per_layer_states_.begin(), per_layer_states_.end(),
                                      [next_kv_width](const LayerState& layer_state) {
                                        return layer_state.has_uncommitted_output ||
                                               layer_state.window_size != next_kv_width;
                                      });
  if (!needs_work) {
    return;
  }

  ThreadPool thread_pool{layer_count_};
  thread_pool.Compute([&](size_t layer_idx) {
    PrepareLayer(layer_idx, next_kv_width);
  });
}

void WindowedKeyValueCache::OnRunComplete() {
  for (auto& layer_state : per_layer_states_) {
    layer_state.has_uncommitted_output = true;
  }
}

void WindowedKeyValueCache::CommitLayers(std::span<const size_t> layer_indices, size_t next_kv_width) {
  if (layer_indices.empty()) {
    return;
  }
  ThreadPool thread_pool{layer_indices.size()};
  thread_pool.Compute([&](size_t i) {
    const size_t layer_idx = layer_indices[i];
    per_layer_states_[layer_idx].has_uncommitted_output = true;
    PrepareLayer(layer_idx, next_kv_width);
  });
}

void WindowedKeyValueCache::Update(DeviceSpan<int32_t> beam_indices, int current_length) {
  if (current_length <= 0) {
    throw std::runtime_error("WindowedKeyValueCache requires a positive total_length");
  }
  int incoming = current_length;
  if (last_legacy_update_length_ > 0) {
    if (current_length < last_legacy_update_length_) {
      throw std::runtime_error("WindowedKeyValueCache received unsupported sequence length step");
    }
    OnRunComplete();
    incoming = current_length - last_legacy_update_length_;
  }
  const size_t width = (incoming == 1) ? size_t{1} : configured_window_size_;
  Prepare(beam_indices, current_length, width);
  last_legacy_update_length_ = current_length;
}

void WindowedKeyValueCache::PartialUpdate(DeviceSpan<int32_t> /*beam_indices*/, int /*total_length*/,
                                          std::span<const size_t> layer_indices) {
  CommitLayers(layer_indices, size_t{1});
}

}  // namespace Generators
