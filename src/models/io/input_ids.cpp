#include <algorithm>

#include "generator/generators.h"
#include "models/model.h"
#include "models/io/input_ids.h"
#include "models/io/windowed_position_inputs.h"

namespace Generators {

DefaultInputIDs::DefaultInputIDs(State& state, const char* name)
    : state_{state} {
  name_ = (name && name[0] != '\0') ? name : model_.config_->model.decoder.inputs.input_ids.c_str();
  shape_ = {state_.params_->BatchBeamSize(), 0};
  type_ = model_.session_info_.GetInputDataType(name_);

  if (model_.session_info_.HasInput(model_.config_->model.decoder.inputs.current_sequence_length) &&
      model_.session_info_.HasInput(model_.config_->model.decoder.inputs.past_sequence_length)) {
    if (state_.params_->BatchBeamSize() != 1) {
      throw std::runtime_error("Batch size must be 1 for current_sequence_length and past_sequence_length inputs");
    }
    const std::array<int64_t, 1> current_sequence_length_shape{1};
    const std::array<int64_t, 2> past_sequence_length_shape{1, 1};

    if (model_.session_info_.GetInputDataType(model_.config_->model.decoder.inputs.current_sequence_length) != Ort::TypeToTensorType<int32_t> ||
        model_.session_info_.GetInputDataType(model_.config_->model.decoder.inputs.past_sequence_length) != Ort::TypeToTensorType<int32_t>)
      throw std::runtime_error("current_sequence_length and past_sequence_length must be int32");

    current_sequence_length_ = OrtValue::CreateTensor(model_.allocator_cpu_, current_sequence_length_shape, model_.session_info_.GetInputDataType(model_.config_->model.decoder.inputs.current_sequence_length));
    *current_sequence_length_->GetTensorMutableData<int32_t>() = 0;

    past_sequence_length_ = OrtValue::CreateTensor(model_.allocator_cpu_, past_sequence_length_shape, model_.session_info_.GetInputDataType(model_.config_->model.decoder.inputs.past_sequence_length));
    *past_sequence_length_->GetTensorMutableData<int32_t>() = -1;
  }

  value_ = std::make_unique<Tensor>(state_.p_session_device_inputs_, Ort::TypeToTensorType<int32_t>);
  cast_value_ = std::make_unique<Tensor>(state_.p_session_device_inputs_, Ort::TypeToTensorType<int64_t>);
}

void DefaultInputIDs::Add() {
  input_index_ = state_.inputs_.size();

  state_.inputs_.push_back(value_->GetOrtTensor());
  state_.input_names_.push_back(name_);

  if (current_sequence_length_ && past_sequence_length_) {
    state_.input_names_.push_back(model_.config_->model.decoder.inputs.current_sequence_length.c_str());
    state_.inputs_.push_back(current_sequence_length_.get());
    state_.input_names_.push_back(model_.config_->model.decoder.inputs.past_sequence_length.c_str());
    state_.inputs_.push_back(past_sequence_length_.get());
  }
}

void DefaultInputIDs::Update(DeviceSpan<int32_t> new_tokens,
                             std::optional<ValidTokenRange> valid_token_range) {
  const auto get_unpadded_sequence_length = [](std::span<const int32_t> input_ids, int32_t pad_token_id) {
    for (int32_t i = 0; i < input_ids.size(); i++) {
      if (input_ids[i] == pad_token_id)
        return i;
    }
    return static_cast<int32_t>(input_ids.size());
  };

  if (current_sequence_length_ && past_sequence_length_) {
    if (state_.params_->BatchBeamSize() != 1) {
      throw std::runtime_error("Batch size must be 1 for current_sequence_length and past_sequence_length inputs");
    }
    int32_t new_sequence_length = 0;
    if (valid_token_range.has_value()) {
      new_sequence_length = static_cast<int32_t>(valid_token_range->size());
    } else {
      auto new_tokens_cpu = new_tokens.GetBuffer().p_cpu_ ? new_tokens.CpuSpan() : new_tokens.CopyDeviceToCpu();
      new_sequence_length = get_unpadded_sequence_length(new_tokens_cpu, model_.config_->model.pad_token_id);
    }
    *current_sequence_length_->GetTensorMutableData<int32_t>() += new_sequence_length;
    *past_sequence_length_->GetTensorMutableData<int32_t>() += new_sequence_length;
  }

  // For beam search, resize input_ids shape based on new_tokens
  size_t sequence_length = static_cast<size_t>(new_tokens.size()) / state_.params_->BatchBeamSize();
  if (is_prompt_ && state_.params_->search.num_beams > 1)
    sequence_length = static_cast<size_t>(new_tokens.size()) / state_.params_->search.batch_size;

  if (static_cast<size_t>(shape_[1]) != sequence_length) {
    shape_[1] = sequence_length;
    const int max_cap = state_.params_->max_graph_capture_length;
    const bool use_static = state_.params_->use_graph_capture && shape_[1] >= 1 && shape_[1] <= max_cap;
    const size_t static_cap_bytes = use_static ? static_cast<size_t>(shape_[0]) * max_cap * Ort::SizeOf(type_) : 0;
    value_->CreateTensor(shape_, use_static, static_cap_bytes);
    state_.inputs_[input_index_] = value_->GetOrtTensor();
  }

  // Update input_ids with next tokens
  auto data_span = value_->GetDeviceSpan<int32_t>();

  // For beam search
  if (is_prompt_ && state_.params_->search.num_beams > 1) {
    int row_size = static_cast<int>(shape_[1]);
    for (int b = 0; b < shape_[0]; b++) {
      int in_offset = (b / state_.params_->search.num_beams) * row_size;
      int out_offset = b * row_size;
      data_span.subspan(out_offset, row_size).CopyFrom(new_tokens.subspan(in_offset, row_size));
    }
  } else {
    data_span.CopyFrom(new_tokens);
  }

  if (type_ == Ort::TypeToTensorType<int64_t>) {
    if (!cast_value_->ort_tensor_ || static_cast<size_t>(cast_value_->GetShape()[1]) != sequence_length) {
      const int max_cap = state_.params_->max_graph_capture_length;
      const bool use_static = state_.params_->use_graph_capture && shape_[1] >= 1 && shape_[1] <= max_cap;
      const size_t static_cap_bytes = use_static ? static_cast<size_t>(shape_[0]) * max_cap * sizeof(int64_t) : 0;
      cast_value_->CreateTensor(shape_, use_static, static_cap_bytes);
    }
    Cast(*value_->GetOrtTensor(), cast_value_->ort_tensor_, *state_.p_session_device_inputs_, type_);
    state_.inputs_[input_index_] = cast_value_->GetOrtTensor();
  }

  is_prompt_ = false;
}

WindowedInputIDs::WindowedInputIDs(State& state) : state_{state} {
  if (model_.p_device_inputs_->GetType() != DeviceType::QnnHtp &&
      model_.p_device_inputs_->GetType() != DeviceType::QnnGpu &&
      model_.p_device_inputs_->GetType() != DeviceType::CPU) {
    throw std::runtime_error("Sliding a window over input_ids only works with either the QNN or the CPU provider.");
  }

  name_ = model_.config_->model.decoder.inputs.input_ids.c_str();

  if (!model_.config_->model.decoder.sliding_window.has_value()) {
    throw std::runtime_error("Sliding a window over input_ids requires sliding_window to be set in the genai_config.json.");
  }

  if (state_.params_->BatchBeamSize() != 1) {
    throw std::runtime_error("Batch beam size must be 1 for sliding a window over input_ids.");
  }

  if (model_.config_->model.decoder.sliding_window->window_size <= 0) {
    throw std::runtime_error("Window size must be greater than 0");
  }

  window_size_ = model_.config_->model.decoder.sliding_window->window_size;
  shape_ = {1, model_.config_->model.decoder.sliding_window->window_size};
  type_ = model_.session_info_.GetInputDataType(name_);

  if (type_ != Ort::TypeToTensorType<int32_t> && type_ != Ort::TypeToTensorType<int64_t>) {
    throw std::runtime_error("WindowedInputIDs only supports int32_t and int64_t input_ids.");
  }

  if (model_.session_info_.HasInput(model_.config_->model.decoder.inputs.total_sequence_length) &&
      model_.session_info_.HasInput(model_.config_->model.decoder.inputs.past_sequence_length)) {
    const std::array<int64_t, 1> total_sequence_length_shape{1};
    const std::array<int64_t, 2> past_sequence_length_shape{1, 1};

    if (model_.session_info_.GetInputDataType(model_.config_->model.decoder.inputs.total_sequence_length) != Ort::TypeToTensorType<int32_t> ||
        model_.session_info_.GetInputDataType(model_.config_->model.decoder.inputs.past_sequence_length) != Ort::TypeToTensorType<int32_t>)
      throw std::runtime_error("total_sequence_length and past_sequence_length must be int32");

    total_sequence_length_ = OrtValue::CreateTensor(model_.allocator_cpu_, total_sequence_length_shape,
                                                    model_.session_info_.GetInputDataType(model_.config_->model.decoder.inputs.total_sequence_length));
    *total_sequence_length_->GetTensorMutableData<int32_t>() = state_.params_->search.max_length;

    past_sequence_length_ = OrtValue::CreateTensor(model_.allocator_cpu_, past_sequence_length_shape,
                                                   model_.session_info_.GetInputDataType(model_.config_->model.decoder.inputs.past_sequence_length));
    *past_sequence_length_->GetTensorMutableData<int32_t>() = -1;
  }
}

void WindowedInputIDs::Add() {
  input_index_ = state_.inputs_.size();

  state_.inputs_.push_back(value_.get());
  state_.input_names_.push_back(name_);

  if (total_sequence_length_ && past_sequence_length_) {
    state_.input_names_.push_back(model_.config_->model.decoder.inputs.total_sequence_length.c_str());
    state_.inputs_.push_back(total_sequence_length_.get());
    state_.input_names_.push_back(model_.config_->model.decoder.inputs.past_sequence_length.c_str());
    state_.inputs_.push_back(past_sequence_length_.get());
  }
}

void WindowedInputIDs::PreparePrefill(size_t num_tokens,
                                      std::optional<ValidTokenRange> valid_token_range) {
  if (num_tokens < window_size_ || num_tokens % window_size_ != 0) {
    throw std::runtime_error(
        "WindowedInputIDs::PreparePrefill requires token count to be a positive multiple of window_size.");
  }
  num_windows_ = num_tokens / window_size_;
  window_index_ = 0;
  prefill_prepared_ = true;
  rewound_before_pad_slot_ = false;
  prepared_valid_range_ = valid_token_range;
}

void WindowedInputIDs::Update(DeviceSpan<int32_t> new_tokens,
                              std::optional<ValidTokenRange> valid_token_range) {
  if (!prefill_prepared_ && window_index_ == 0 && !valid_token_range.has_value() &&
      (((!value_ || shape_[1] == 0) && new_tokens.size() >= window_size_) || new_tokens.size() > 1)) {
    PreparePrefill(new_tokens.size(), InferPrefillValidTokenRangeFromPadId(model_, new_tokens));
  }

  if (window_index_ < num_windows_) {
    const size_t window_offset = window_index_ * window_size_;
    if (!valid_token_range.has_value() && !prepared_valid_range_.has_value()) {
      prepared_valid_range_ = InferPrefillValidTokenRangeFromPadId(model_, new_tokens);
    }
    const ValidTokenRange window_valid =
        valid_token_range.has_value()
            ? *valid_token_range
            : prepared_valid_range_->Slice(window_offset, window_size_);

    if (!value_ || shape_[1] != static_cast<int64_t>(window_size_)) {
      shape_ = {1, static_cast<int64_t>(window_size_)};
      value_ = OrtValue::CreateTensor<int32_t>(model_.p_device_inputs_->GetAllocator(), shape_);
      if (type_ == Ort::TypeToTensorType<int64_t>) {
        cast_value_ = OrtValue::CreateTensor<int64_t>(model_.p_device_inputs_->GetAllocator(), shape_);
      }
    }

    const size_t src_offset = valid_token_range.has_value() ? size_t{0} : window_offset;
    if (new_tokens.size() < src_offset + window_size_) {
      throw std::runtime_error("WindowedInputIDs::Update requires next_tokens to cover the current window.");
    }
    std::copy_n(new_tokens.Span().begin() + src_offset, window_size_, value_->GetTensorMutableData<int32_t>());

    if (past_sequence_length_) {
      if (window_index_ == 0) {
        *past_sequence_length_->GetTensorMutableData<int32_t>() =
            historical_num_tokens_ - 1 + static_cast<int32_t>(window_size_);
      } else {
        *past_sequence_length_->GetTensorMutableData<int32_t>() += static_cast<int32_t>(window_size_);
      }
    }
    const int32_t base_kv_len = historical_num_tokens_;
    if (uses_compacted_shared_kv_ &&
        model_.config_->model.decoder.sliding_window->alignment == "left") {
      if (window_index_ == 0) {
        rewound_before_pad_slot_ = false;
      }
      AppendWindowChunkToKvMapping(seq_to_kv_len_, base_kv_len, window_size_, window_valid);
    }
    historical_num_tokens_ = base_kv_len + static_cast<int32_t>(window_valid.size());

    if (++window_index_ == num_windows_) {
      window_index_ = 0;
      num_windows_ = 0;
      prefill_prepared_ = false;
      prepared_valid_range_.reset();
    }
  } else {
    // All prompt token chunks have been processed. Now we process the tokens generated by the model.
    ValidateRewindReplay();
    if (new_tokens.size() != 1) {
      throw std::runtime_error("WindowedInputIDs::Update expects a single token during decode.");
    }
    if (!value_ || shape_[1] != 1) {
      shape_[1] = 1;
      value_ = OrtValue::CreateTensor<int32_t>(model_.p_device_inputs_->GetAllocator(), shape_);

      if (type_ == Ort::TypeToTensorType<int64_t>) {
        cast_value_ = OrtValue::CreateTensor<int64_t>(model_.p_device_inputs_->GetAllocator(), shape_);
      }
    }

    if (past_sequence_length_)
      *past_sequence_length_->GetTensorMutableData<int32_t>() = historical_num_tokens_;
    ++historical_num_tokens_;
    if (uses_compacted_shared_kv_ &&
        model_.config_->model.decoder.sliding_window->alignment == "left") {
      if (seq_to_kv_len_.size() == seq_to_kv_len_.capacity()) {
        seq_to_kv_len_.reserve(std::max<size_t>(seq_to_kv_len_.size() + 1, seq_to_kv_len_.capacity() * 2));
      }
      seq_to_kv_len_.push_back(historical_num_tokens_);
    }

    value_->GetTensorMutableData<int32_t>()[0] = new_tokens.Span()[0];
  }

  state_.inputs_[input_index_] = value_.get();

  if (type_ == Ort::TypeToTensorType<int64_t>) {
    Cast(*value_, cast_value_, *model_.p_device_inputs_, type_);
    state_.inputs_[input_index_] = cast_value_.get();
  }
}

void WindowedInputIDs::ValidateRewindTo(size_t index) const {
  if (!uses_compacted_shared_kv_) {
    throw std::runtime_error(
        "WindowedInputIDs only supports RewindTo for rewind-eligible shared-KV decoder-pipeline models.");
  }
  if (index == 0) {
    return;
  }
  if (!model_.config_->model.decoder.sliding_window.has_value() ||
      model_.config_->model.decoder.sliding_window->alignment != "left") {
    throw std::runtime_error(
        "WindowedInputIDs only supports partial RewindTo when sliding_window.alignment is 'left'.");
  }
  if (index >= seq_to_kv_len_.size() || seq_to_kv_len_[index] == seq_to_kv_len_[index - 1]) {
    throw std::runtime_error("WindowedInputIDs cannot rewind into padded sliding_window positions.");
  }
}

void WindowedInputIDs::ValidateRewindReplay() const {
  if (rewound_before_pad_slot_) {
    throw std::runtime_error(
        "WindowedInputIDs cannot resume token generation directly at a padded prompt boundary; "
        "call AppendTokens first.");
  }
}

void WindowedInputIDs::RewindTo(size_t index) {
  ValidateRewindTo(index);
  window_index_ = 0;
  num_windows_ = 0;
  prefill_prepared_ = false;
  prepared_valid_range_.reset();
  shape_ = {1, 0};
  rewound_before_pad_slot_ =
      index > 0 && index + 1 < seq_to_kv_len_.size() && seq_to_kv_len_[index + 1] == seq_to_kv_len_[index];

  const int32_t target_kv_len = index == 0 ? 0 : seq_to_kv_len_[index];
  seq_to_kv_len_.resize(index + 1);
  historical_num_tokens_ = target_kv_len;
  if (past_sequence_length_) {
    *past_sequence_length_->GetTensorMutableData<int32_t>() = target_kv_len - 1;
  }
}

std::unique_ptr<InputIDs> CreateInputIDs(State& state) {
  if (state.model_.config_->model.decoder.sliding_window.has_value() && state.model_.config_->model.decoder.sliding_window->slide_inputs) {
    return std::make_unique<WindowedInputIDs>(state);
  } else {
    return std::make_unique<DefaultInputIDs>(state);
  }
}

}  // namespace Generators
