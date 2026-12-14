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
    window_size_ = model_.config_->model.decoder.sliding_window->window_size;

    if (window_size_ == 0) {
      throw std::runtime_error("Window size must be greater than 0");
    }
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

void WindowedPositionInputs::Update(DeviceSpan<int32_t> next_tokens, int total_length, int new_length) {
  (void)total_length;
  (void)new_length;
  if (!has_posid_input_ && !has_mask_input_) {
    return;
  }

  const bool left_aligned = model_.config_->model.decoder.sliding_window->alignment == "left";
  const bool slides_kv_cache = model_.config_->model.decoder.sliding_window->slide_key_value_cache;
  const auto tokens_cpu = next_tokens.CpuSpan();

  if (window_index_ == 0 && (next_tokens.size() > 1 || is_prompt_turn_)) {
    rewound_before_pad_slot_ = false;
    num_windows_ = (next_tokens.size() + window_size_ - 1) / window_size_;
    const int32_t base_kv_len = committed_kv_len_;
    prompt_padded_len_ = next_tokens.size();
    prompt_unpadded_len_ =
        CountWindowUnpaddedTokens(tokens_cpu, model_.config_->model.pad_token_id, left_aligned);
    AppendWindowSequenceToKvMapping(seq_to_kv_len_, base_kv_len, prompt_padded_len_, prompt_unpadded_len_,
                                    left_aligned);
    committed_kv_len_ = base_kv_len + prompt_unpadded_len_;
    next_position_id_ = base_kv_len;

    position_ids_shape_ = {1, static_cast<int64_t>(window_size_)};
    if (has_posid_input_) {
      position_ids_ = OrtValue::CreateTensor(model_.allocator_cpu_, position_ids_shape_, position_ids_type_);

      auto fill_first_window = [&](auto* position_ids_data) {
        using T = std::remove_pointer_t<decltype(position_ids_data)>;
        for (size_t i = 0; i < window_size_; i++) {
          if (IsWindowPadSlot(i, prompt_padded_len_, prompt_unpadded_len_, left_aligned)) {
            position_ids_data[i] = T{0};
          } else {
            position_ids_data[i] = static_cast<T>(next_position_id_++);
          }
        }
      };
      if (position_ids_type_ == Ort::TypeToTensorType<int64_t>)
        fill_first_window(position_ids_->GetTensorMutableData<int64_t>());
      else
        fill_first_window(position_ids_->GetTensorMutableData<int32_t>());
    }

    if (has_mask_input_) {
      if (!attention_mask_) {
        attention_mask_ = OrtValue::CreateTensor(model_.allocator_cpu_, attention_mask_shape_, attention_mask_type_);
      }

      auto fill_first_mask = [&](auto* attention_mask_data) {
        using T = std::remove_pointer_t<decltype(attention_mask_data)>;
        const size_t mask_len = static_cast<size_t>(attention_mask_shape_[1]);
        size_t first_chunk_valid = 0;
        for (size_t i = 0; i < window_size_; ++i) {
          if (!IsWindowPadSlot(i, prompt_padded_len_, prompt_unpadded_len_, left_aligned)) {
            ++first_chunk_valid;
          }
        }
        const size_t active_tokens = static_cast<size_t>(base_kv_len) + first_chunk_valid;
        if (slides_kv_cache || (base_kv_len == 0 && !left_aligned)) {
          std::fill_n(attention_mask_data, mask_len - window_size_, T{0});
          for (size_t i = 0; i < window_size_; i++) {
            attention_mask_data[mask_len - window_size_ + i] =
                IsWindowPadSlot(i, prompt_padded_len_, prompt_unpadded_len_, left_aligned) ? T{0} : T{1};
          }
          attention_mask_backward_offset_ = mask_len > 0 ? mask_len - 1 : 0;
          for (size_t i = 0; i < window_size_; i++) {
            if (attention_mask_data[mask_len - window_size_ + i] == T{1}) {
              attention_mask_backward_offset_ =
                  mask_len - window_size_ + i > 0 ? mask_len - window_size_ + i - 1 : 0;
              break;
            }
          }
        } else {
          const size_t clamped_active = std::min(active_tokens, mask_len);
          std::fill_n(attention_mask_data, mask_len - clamped_active, T{0});
          std::fill_n(attention_mask_data + (mask_len - clamped_active), clamped_active, T{1});
          attention_mask_backward_offset_ = clamped_active < mask_len ? (mask_len - clamped_active - 1) : 0;
        }
      };
      if (attention_mask_type_ == Ort::TypeToTensorType<int64_t>)
        fill_first_mask(attention_mask_->GetTensorMutableData<int64_t>());
      else
        fill_first_mask(attention_mask_->GetTensorMutableData<int32_t>());
    }
    window_index_++;
  } else if (window_index_ < num_windows_) {
    const size_t chunk_base = window_index_ * window_size_;
    if (has_posid_input_) {
      auto fill_next_window = [&](auto* position_ids_data) {
        using T = std::remove_pointer_t<decltype(position_ids_data)>;
        for (size_t i = 0; i < window_size_; ++i) {
          if (IsWindowPadSlot(chunk_base + i, prompt_padded_len_, prompt_unpadded_len_, left_aligned)) {
            position_ids_data[i] = T{0};
          } else {
            position_ids_data[i] = static_cast<T>(next_position_id_++);
          }
        }
      };
      if (position_ids_type_ == Ort::TypeToTensorType<int64_t>)
        fill_next_window(position_ids_->GetTensorMutableData<int64_t>());
      else
        fill_next_window(position_ids_->GetTensorMutableData<int32_t>());
    }

    if (has_mask_input_) {
      auto fill_next_mask = [&](auto* attention_mask_data) {
        using T = std::remove_pointer_t<decltype(attention_mask_data)>;
        const size_t mask_len = static_cast<size_t>(attention_mask_shape_[1]);
        if (slides_kv_cache) {
          std::move(attention_mask_data + window_size_, attention_mask_data + mask_len, attention_mask_data);
          for (size_t i = 0; i < window_size_; i++) {
            attention_mask_data[mask_len - window_size_ + i] =
                IsWindowPadSlot(chunk_base + i, prompt_padded_len_, prompt_unpadded_len_, left_aligned) ? T{0} : T{1};
          }
          return;
        }
        size_t valid_in_chunk = 0;
        for (size_t i = 0; i < window_size_; ++i) {
          if (!IsWindowPadSlot(chunk_base + i, prompt_padded_len_, prompt_unpadded_len_, left_aligned)) {
            ++valid_in_chunk;
          }
        }
        const size_t step = left_aligned ? valid_in_chunk : window_size_;
        if (step > 0 && attention_mask_backward_offset_ != ~size_t{0}) {
          const size_t write_count = std::min(step, attention_mask_backward_offset_ + 1);
          std::fill_n(attention_mask_data + attention_mask_backward_offset_ + 1 - write_count, write_count, T{1});
          attention_mask_backward_offset_ =
              attention_mask_backward_offset_ >= write_count ? attention_mask_backward_offset_ - write_count : 0;
        }
      };
      if (attention_mask_type_ == Ort::TypeToTensorType<int64_t>)
        fill_next_mask(attention_mask_->GetTensorMutableData<int64_t>());
      else
        fill_next_mask(attention_mask_->GetTensorMutableData<int32_t>());
    }
    window_index_++;
  } else {
    // All prompt token chunks have been processed. Now we process the tokens generated by the model.
    ValidateRewindReplay();
    const int32_t current_pos = committed_kv_len_;
    committed_kv_len_ += 1;
    next_position_id_ = committed_kv_len_;
    seq_to_kv_len_.push_back(committed_kv_len_);

    if (has_posid_input_) {
      if (!position_ids_ || position_ids_shape_[1] != 1) {
        position_ids_shape_ = {1, 1};
        position_ids_ = OrtValue::CreateTensor(model_.allocator_cpu_, position_ids_shape_, position_ids_type_);
      }
      if (position_ids_type_ == Ort::TypeToTensorType<int64_t>)
        position_ids_->GetTensorMutableData<int64_t>()[0] = static_cast<int64_t>(current_pos);
      else
        position_ids_->GetTensorMutableData<int32_t>()[0] = current_pos;
    }

    if (has_mask_input_) {
      if (!attention_mask_) {
        attention_mask_ = OrtValue::CreateTensor(model_.allocator_cpu_, attention_mask_shape_, attention_mask_type_);
      }
      auto fill_generated_mask = [&](auto* data) {
        using T = std::remove_pointer_t<decltype(data)>;
        const size_t mask_len = static_cast<size_t>(attention_mask_shape_[1]);
        if (slides_kv_cache) {
          std::move(data + 1, data + mask_len, data);
          data[mask_len - 1] = T{1};
          return;
        }
        if (attention_mask_backward_offset_ < mask_len) {
          data[attention_mask_backward_offset_] = T{1};
          if (attention_mask_backward_offset_ > 0) {
            attention_mask_backward_offset_ -= 1;
          }
        }
      };
      if (attention_mask_type_ == Ort::TypeToTensorType<int64_t>)
        fill_generated_mask(attention_mask_->GetTensorMutableData<int64_t>());
      else
        fill_generated_mask(attention_mask_->GetTensorMutableData<int32_t>());
    }
  }

  if (window_index_ == num_windows_) {
    window_index_ = 0;
    num_windows_ = 0;
    prompt_padded_len_ = 0;
    prompt_unpadded_len_ = 0;
    is_prompt_turn_ = false;
  }

  if (has_posid_input_) {
    state_.inputs_[position_ids_index_] = position_ids_.get();
  }

  if (has_mask_input_) {
    state_.inputs_[attention_mask_index_] = attention_mask_.get();
  }
}

void WindowedPositionInputs::ValidateRewindTo(size_t index) const {
  if (!has_posid_input_ && !has_mask_input_) {
    return;
  }
  if (!model_.config_->model.decoder.sliding_window.has_value() ||
      model_.config_->model.decoder.sliding_window->slide_key_value_cache) {
    throw std::runtime_error("WindowedPositionInputs does not support RewindTo when slide_key_value_cache is true.");
  }
  if (index == 0) {
    return;
  }
  if (model_.config_->model.decoder.sliding_window->alignment != "left") {
    throw std::runtime_error(
        "WindowedPositionInputs only supports partial RewindTo when sliding_window.alignment is 'left'.");
  }
  if (index >= seq_to_kv_len_.size() ||
      seq_to_kv_len_[index] == seq_to_kv_len_[index - 1]) {
    throw std::runtime_error("WindowedPositionInputs cannot rewind into padded sliding_window positions.");
  }
}

void WindowedPositionInputs::ValidateRewindReplay() const {
  if ((has_posid_input_ || has_mask_input_) && rewound_before_pad_slot_) {
    throw std::runtime_error(
        "WindowedPositionInputs cannot resume token generation directly at a padded prompt boundary; "
        "call AppendTokens first.");
  }
}

void WindowedPositionInputs::RewindTo(size_t index) {
  if (!has_posid_input_ && !has_mask_input_) {
    return;
  }
  ValidateRewindTo(index);

  window_index_ = 0;
  num_windows_ = 0;
  prompt_padded_len_ = 0;
  prompt_unpadded_len_ = 0;
  is_prompt_turn_ = (index == 0);
  rewound_before_pad_slot_ =
      index > 0 && index + 1 < seq_to_kv_len_.size() && seq_to_kv_len_[index + 1] == seq_to_kv_len_[index];

  if (index == 0) {
    committed_kv_len_ = 0;
    next_position_id_ = 0;
    seq_to_kv_len_ = {0};
    position_ids_shape_ = {1, static_cast<int64_t>(window_size_)};
    attention_mask_backward_offset_ = ~size_t{0};
    position_ids_.reset();
    attention_mask_.reset();
    if (has_posid_input_) {
      state_.inputs_[position_ids_index_] = nullptr;
    }
    if (has_mask_input_) {
      state_.inputs_[attention_mask_index_] = nullptr;
    }
    return;
  }

  const int32_t target_kv_len = seq_to_kv_len_[index];
  seq_to_kv_len_.resize(index + 1);
  committed_kv_len_ = target_kv_len;
  next_position_id_ = target_kv_len;

  if (has_posid_input_) {
    position_ids_shape_ = {1, 1};
    position_ids_ = OrtValue::CreateTensor(model_.allocator_cpu_, position_ids_shape_, position_ids_type_);
    if (position_ids_type_ == Ort::TypeToTensorType<int64_t>) {
      position_ids_->GetTensorMutableData<int64_t>()[0] = static_cast<int64_t>(target_kv_len - 1);
    } else {
      position_ids_->GetTensorMutableData<int32_t>()[0] = target_kv_len - 1;
    }
    state_.inputs_[position_ids_index_] = position_ids_.get();
  }

  if (has_mask_input_) {
    if (!attention_mask_) {
      attention_mask_ = OrtValue::CreateTensor(model_.allocator_cpu_, attention_mask_shape_, attention_mask_type_);
    }
    auto restore_mask = [&](auto* data) {
      using T = std::remove_pointer_t<decltype(data)>;
      const size_t mask_len = static_cast<size_t>(attention_mask_shape_[1]);
      const size_t clamped = std::min(static_cast<size_t>(target_kv_len), mask_len);
      std::fill_n(data, mask_len - clamped, T{0});
      std::fill_n(data + (mask_len - clamped), clamped, T{1});
      attention_mask_backward_offset_ = clamped < mask_len ? (mask_len - clamped - 1) : 0;
    };
    if (attention_mask_type_ == Ort::TypeToTensorType<int64_t>) {
      restore_mask(attention_mask_->GetTensorMutableData<int64_t>());
    } else {
      restore_mask(attention_mask_->GetTensorMutableData<int32_t>());
    }
    state_.inputs_[attention_mask_index_] = attention_mask_.get();
  }
}

}  // namespace Generators
