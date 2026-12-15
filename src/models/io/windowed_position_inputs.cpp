#include "windowed_position_inputs.h"

#include "generator/generators.h"
#include "models/model.h"
#include "models/model_type.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <type_traits>
#include <vector>

namespace Generators {

// TODO: SlidingWindow does not support graph capture
WindowedPositionInputs::WindowedPositionInputs(State& state)
    : state_{state} {
  has_posid_input_ = model_.session_info_.HasInput(model_.config_->model.decoder.inputs.position_ids);
  has_mask_input_ = model_.session_info_.HasInput(model_.config_->model.decoder.inputs.attention_mask);

  if (has_posid_input_ || has_mask_input_) {
    if (!model_.config_->model.decoder.sliding_window.has_value()) {
      throw std::runtime_error("Sliding a window over position_ids and attention_mask requires sliding_window to be set in the genai_config.json.");
    }
    if (state_.params_->BatchBeamSize() != 1) {
      throw std::runtime_error("Batch beam size must be 1 for sliding a window over position_ids and attention_mask.");
    }
    const int configured_window_size = model_.config_->model.decoder.sliding_window->window_size;
    const int context_length = model_.config_->model.context_length;
    if (configured_window_size <= 0 || configured_window_size > context_length) {
      throw std::runtime_error(
          "Invalid sliding window configuration: window_size (" +
          std::to_string(configured_window_size) + ") must be in [1, context_length (" +
          std::to_string(context_length) + ")].");
    }
    window_size_ = static_cast<size_t>(configured_window_size);
  }

  if (has_posid_input_) {
    position_ids_type_ = model_.session_info_.GetInputDataType(model_.config_->model.decoder.inputs.position_ids);
    if (position_ids_type_ != Ort::TypeToTensorType<int32_t> && position_ids_type_ != Ort::TypeToTensorType<int64_t>)
      throw std::runtime_error("WindowedPositionInputs only supports int32_t or int64_t position_ids");

    position_ids_shape_ = {1, model_.config_->model.decoder.sliding_window->window_size};
  }

  if (has_mask_input_) {
    attention_mask_type_ = model_.session_info_.GetInputDataType(model_.config_->model.decoder.inputs.attention_mask);
    if (attention_mask_type_ != Ort::TypeToTensorType<int32_t> && attention_mask_type_ != Ort::TypeToTensorType<int64_t>)
      throw std::runtime_error("WindowedPositionInputs only supports int32_t or int64_t attention_mask");

    attention_mask_shape_ = {1, model_.config_->model.context_length};
  }
}

void WindowedPositionInputs::Add() {
  if (has_posid_input_) {
    position_ids_index_ = state_.inputs_.size();
    state_.input_names_.push_back(model_.config_->model.decoder.inputs.position_ids.c_str());
    state_.inputs_.push_back(position_ids_.get());
  }

  if (has_mask_input_) {
    attention_mask_index_ = state_.inputs_.size();
    state_.input_names_.push_back(model_.config_->model.decoder.inputs.attention_mask.c_str());
    state_.inputs_.push_back(attention_mask_.get());
  }
}

void WindowedPositionInputs::PreparePrefill(size_t num_tokens, ValidTokenRange valid_range) {
  if (!has_posid_input_ && !has_mask_input_) {
    return;
  }
  if (num_tokens < window_size_ || num_tokens % window_size_ != 0) {
    throw std::runtime_error(
        "WindowedPositionInputs::Update requires next_tokens size to be a positive multiple of window_size");
  }
  num_windows_ = num_tokens / window_size_;
  window_index_ = 0;
  valid_range_ = valid_range;
  prefill_prepared_ = true;

  if (is_first_update_) {
    next_position_id_ = 0;
  }
  if (has_posid_input_) {
    const auto window_width = static_cast<int64_t>(window_size_);
    if (!position_ids_ || position_ids_shape_[1] != window_width) {
      position_ids_shape_ = {1, window_width};
      position_ids_ = OrtValue::CreateTensor(model_.allocator_cpu_, position_ids_shape_, position_ids_type_);
    }
  }
  if (has_mask_input_ && !attention_mask_) {
    attention_mask_ = OrtValue::CreateTensor(model_.allocator_cpu_, attention_mask_shape_, attention_mask_type_);
  }
}

void WindowedPositionInputs::ApplyPrefillWindow(ValidTokenRange window_valid, bool clear_mask_prefix) {
  if (has_mask_input_ && !clear_mask_prefix &&
      !model_.config_->model.decoder.sliding_window->slide_key_value_cache) {
    auto check_capacity = [&](const auto* attention_mask_data) {
      using T = std::remove_const_t<std::remove_pointer_t<decltype(attention_mask_data)>>;
      if (std::any_of(attention_mask_data, attention_mask_data + window_size_,
                      [](T value) { return value != T{0}; })) {
        throw std::runtime_error("Windowed attention mask update exceeds its capacity");
      }
    };
    if (attention_mask_type_ == Ort::TypeToTensorType<int64_t>)
      check_capacity(attention_mask_->GetTensorData<int64_t>());
    else
      check_capacity(attention_mask_->GetTensorData<int32_t>());
  }

  auto is_valid_token = [&](size_t index) {
    return index >= window_valid.begin && index < window_valid.end;
  };

  auto fill_window_positions = [&](auto* position_ids_data) {
    using T = std::remove_pointer_t<decltype(position_ids_data)>;
    for (size_t i = 0; i < window_size_; ++i) {
      position_ids_data[i] = is_valid_token(i) ? static_cast<T>(next_position_id_++) : T{0};
    }
  };

  auto fill_window_mask = [&](auto* attention_mask_data) {
    using T = std::remove_pointer_t<decltype(attention_mask_data)>;
    const size_t mask_length = static_cast<size_t>(attention_mask_shape_[1]);
    if (clear_mask_prefix) {
      std::fill_n(attention_mask_data, mask_length - window_size_, T{0});
    } else {
      std::move(attention_mask_data + window_size_, attention_mask_data + mask_length, attention_mask_data);
    }
    for (size_t i = 0; i < window_size_; ++i) {
      attention_mask_data[mask_length - window_size_ + i] = is_valid_token(i) ? T{1} : T{0};
    }
  };

  if (has_posid_input_) {
    if (position_ids_type_ == Ort::TypeToTensorType<int64_t>)
      fill_window_positions(position_ids_->GetTensorMutableData<int64_t>());
    else
      fill_window_positions(position_ids_->GetTensorMutableData<int32_t>());
    state_.inputs_[position_ids_index_] = position_ids_.get();
  }

  if (has_mask_input_) {
    if (attention_mask_type_ == Ort::TypeToTensorType<int64_t>)
      fill_window_mask(attention_mask_->GetTensorMutableData<int64_t>());
    else
      fill_window_mask(attention_mask_->GetTensorMutableData<int32_t>());
    state_.inputs_[attention_mask_index_] = attention_mask_.get();
  }

  if (++window_index_ == num_windows_) {
    window_index_ = 0;
    num_windows_ = 0;
    prefill_prepared_ = false;
  }
}

void WindowedPositionInputs::UpdatePrefillWindow(DeviceSpan<int32_t> window_tokens,
                                                 ValidTokenRange window_valid,
                                                 int /*total_length*/,
                                                 int /*new_length*/) {
  if (!has_posid_input_ && !has_mask_input_) {
    return;
  }
  if (!prefill_prepared_ || window_index_ >= num_windows_ || window_tokens.size() != window_size_) {
    throw std::runtime_error("WindowedPositionInputs::UpdatePrefillWindow requires an active prepared prefill window");
  }
  const bool clear_mask_prefix = std::exchange(is_first_update_, false);
  ApplyPrefillWindow(window_valid, clear_mask_prefix);
}

void WindowedPositionInputs::Update(DeviceSpan<int32_t> next_tokens, int /*total_length*/, int /*new_length*/) {
  if (!has_posid_input_ && !has_mask_input_) {
    return;
  }

  if (!prefill_prepared_ && window_index_ == 0 && (is_first_update_ || next_tokens.size() > 1)) {
    PreparePrefill(next_tokens.size(), InferPrefillValidTokenRangeFromPadId(model_, next_tokens));
  }

  if (window_index_ < num_windows_) {
    const size_t window_offset = window_index_ * window_size_;
    if (next_tokens.size() < window_offset + window_size_) {
      throw std::runtime_error("WindowedPositionInputs::Update requires next_tokens to cover the current window");
    }
    const bool clear_mask_prefix = std::exchange(is_first_update_, false);
    ApplyPrefillWindow(valid_range_.Slice(window_offset, window_size_), clear_mask_prefix);
    return;
  }

  if (next_tokens.size() != 1) {
    throw std::runtime_error("WindowedPositionInputs::Update expects a single token during decode");
  }
  if (has_mask_input_ && attention_mask_ &&
      !model_.config_->model.decoder.sliding_window->slide_key_value_cache) {
    const bool mask_full = attention_mask_type_ == Ort::TypeToTensorType<int64_t>
                               ? attention_mask_->GetTensorData<int64_t>()[0] != 0
                               : attention_mask_->GetTensorData<int32_t>()[0] != 0;
    if (mask_full) {
      throw std::runtime_error("Windowed attention mask update exceeds its capacity");
    }
  }
  // All prompt token chunks have been processed. Now we process the tokens generated by the model.
  if (has_posid_input_) {
    auto fill_generated = [&](auto* data) {
      using T = std::remove_pointer_t<decltype(data)>;
      if (position_ids_shape_[1] != 1) {
        position_ids_shape_[1] = 1;
        position_ids_ = OrtValue::CreateTensor(model_.allocator_cpu_, position_ids_shape_, position_ids_type_);
        data = position_ids_->GetTensorMutableData<T>();
      }
      data[0] = static_cast<T>(next_position_id_++);
    };
    if (position_ids_type_ == Ort::TypeToTensorType<int64_t>)
      fill_generated(position_ids_->GetTensorMutableData<int64_t>());
    else
      fill_generated(position_ids_->GetTensorMutableData<int32_t>());
    state_.inputs_[position_ids_index_] = position_ids_.get();
  }

  if (has_mask_input_) {
    auto fill_generated_mask = [&](auto* data) {
      using T = std::remove_pointer_t<decltype(data)>;
      const size_t mask_length = static_cast<size_t>(attention_mask_shape_[1]);
      if (mask_length > 1) {
        std::move(data + 1, data + mask_length, data);
      }
      data[mask_length - 1] = T{1};
    };
    if (attention_mask_type_ == Ort::TypeToTensorType<int64_t>)
      fill_generated_mask(attention_mask_->GetTensorMutableData<int64_t>());
    else
      fill_generated_mask(attention_mask_->GetTensorMutableData<int32_t>());
    state_.inputs_[attention_mask_index_] = attention_mask_.get();
  }
}

}  // namespace Generators
