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

void DefaultInputIDs::PrepareSequenceLengthUpdate(std::span<const int32_t> full_tokens,
                                                  bool replay_from_prev_mapping) {
  if (!HasSequenceLengthInputs()) {
    return;
  }
  const bool left_aligned =
      !model_.config_->model.decoder.sliding_window.has_value() ||
      model_.config_->model.decoder.sliding_window->alignment == "left";
  if (replay_from_prev_mapping) {
    staged_seq_to_kv_len_.assign(1, 0);
    const size_t prev_tokens = prev_seq_to_kv_len_.empty() ? 0 : prev_seq_to_kv_len_.size() - 1;
    const size_t prefix_count = std::min(prev_tokens, full_tokens.size());
    if (prefix_count > 0) {
      staged_seq_to_kv_len_.insert(staged_seq_to_kv_len_.end(), prev_seq_to_kv_len_.begin() + 1,
                                   prev_seq_to_kv_len_.begin() + 1 + prefix_count);
    }
    if (prefix_count < full_tokens.size()) {
      const auto suffix = full_tokens.subspan(prefix_count, full_tokens.size() - prefix_count);
      const bool suffix_has_padding =
          prev_was_prompt_turn_ ||
          (model_.config_->model.decoder.sliding_window.has_value() &&
           model_.config_->model.decoder.sliding_window->slide_inputs && suffix.size() > 1);
      const int32_t suffix_unpadded =
          suffix_has_padding ? CountWindowUnpaddedTokens(suffix, model_.config_->model.pad_token_id, left_aligned)
                             : static_cast<int32_t>(suffix.size());
      AppendWindowSequenceToKvMapping(staged_seq_to_kv_len_, staged_seq_to_kv_len_.back(), suffix.size(),
                                      suffix_unpadded, left_aligned);
    }
  } else {
    staged_seq_to_kv_len_ = seq_to_kv_len_;
    const int32_t base_kv_len = *current_sequence_length_->GetTensorMutableData<int32_t>();
    const int32_t unpadded =
        (is_prompt_turn_ || full_tokens.size() > 1)
            ? CountWindowUnpaddedTokens(full_tokens, model_.config_->model.pad_token_id, left_aligned)
            : static_cast<int32_t>(full_tokens.size());
    AppendWindowSequenceToKvMapping(staged_seq_to_kv_len_, base_kv_len, full_tokens.size(), unpadded, left_aligned);
  }
}

void DefaultInputIDs::Update(DeviceSpan<int32_t> new_tokens) {
  if (current_sequence_length_ && past_sequence_length_) {
    ValidateRewindReplay();
    if (state_.params_->BatchBeamSize() != 1) {
      throw std::runtime_error("Batch size must be 1 for current_sequence_length and past_sequence_length inputs");
    }
    if (!staged_seq_to_kv_len_.empty() &&
        seq_to_kv_len_.size() + new_tokens.size() <= staged_seq_to_kv_len_.size()) {
      const size_t start = seq_to_kv_len_.size();
      seq_to_kv_len_.insert(seq_to_kv_len_.end(), staged_seq_to_kv_len_.begin() + start,
                            staged_seq_to_kv_len_.begin() + start + new_tokens.size());
      const int32_t target_kv_len = seq_to_kv_len_.back();
      *current_sequence_length_->GetTensorMutableData<int32_t>() = target_kv_len;
      *past_sequence_length_->GetTensorMutableData<int32_t>() = target_kv_len - 1;
      if (seq_to_kv_len_.size() == staged_seq_to_kv_len_.size()) {
        staged_seq_to_kv_len_.clear();
      }
    } else {
      staged_seq_to_kv_len_.clear();
      auto new_tokens_cpu = new_tokens.CopyDeviceToCpu();
      const bool left_aligned =
          !model_.config_->model.decoder.sliding_window.has_value() ||
          model_.config_->model.decoder.sliding_window->alignment == "left";
      const int32_t base_kv_len = *current_sequence_length_->GetTensorMutableData<int32_t>();
      const int32_t new_sequence_length =
          (is_prompt_turn_ || new_tokens_cpu.size() > 1)
              ? CountWindowUnpaddedTokens(new_tokens_cpu, model_.config_->model.pad_token_id, left_aligned)
              : static_cast<int32_t>(new_tokens_cpu.size());
      AppendWindowSequenceToKvMapping(seq_to_kv_len_, base_kv_len, new_tokens_cpu.size(), new_sequence_length,
                                      left_aligned);
      *current_sequence_length_->GetTensorMutableData<int32_t>() += new_sequence_length;
      *past_sequence_length_->GetTensorMutableData<int32_t>() += new_sequence_length;
    }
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
  is_prompt_turn_ = false;
}

void DefaultInputIDs::ValidateRewindTo(size_t index) const {
  if (current_sequence_length_ && past_sequence_length_ && index > 0) {
    if (model_.config_->model.decoder.sliding_window.has_value() &&
        model_.config_->model.decoder.sliding_window->alignment != "left") {
      throw std::runtime_error("DefaultInputIDs only supports partial RewindTo when sliding_window.alignment is 'left'.");
    }
    if (index >= seq_to_kv_len_.size() || seq_to_kv_len_[index] == seq_to_kv_len_[index - 1]) {
      throw std::runtime_error("DefaultInputIDs cannot rewind into padded positions.");
    }
  }
}

void DefaultInputIDs::ValidateRewindReplay() const {
  if (current_sequence_length_ && past_sequence_length_ && rewound_before_pad_slot_) {
    throw std::runtime_error(
        "DefaultInputIDs cannot resume token generation directly at a padded prompt boundary; "
        "call AppendTokens first.");
  }
}

void DefaultInputIDs::RewindTo(size_t index) {
  ValidateRewindTo(index);
  const bool was_prompt_turn = is_prompt_turn_;
  is_prompt_ = (index == 0);
  is_prompt_turn_ = false;
  if (current_sequence_length_ && past_sequence_length_) {
    staged_seq_to_kv_len_.clear();
    if (index == 0) {
      prev_seq_to_kv_len_ = seq_to_kv_len_;
      prev_was_prompt_turn_ = was_prompt_turn;
    } else {
      prev_seq_to_kv_len_.clear();
      prev_was_prompt_turn_ = false;
    }
    rewound_before_pad_slot_ =
        index > 0 && index + 1 < seq_to_kv_len_.size() && seq_to_kv_len_[index + 1] == seq_to_kv_len_[index];
    const int32_t target_kv_len = index == 0 ? 0 : seq_to_kv_len_[index];
    seq_to_kv_len_.resize(index + 1);
    *current_sequence_length_->GetTensorMutableData<int32_t>() = target_kv_len;
    *past_sequence_length_->GetTensorMutableData<int32_t>() = target_kv_len - 1;
  }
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

void WindowedInputIDs::Update(DeviceSpan<int32_t> new_tokens) {
  const bool prompt_turn = is_prompt_turn_;
  is_prompt_turn_ = false;
  const bool is_prompt_start =
      window_index_ == 0 && (new_tokens.size() > 1 || (prompt_turn && window_size_ == 1 && !new_tokens.empty()));
  if (is_prompt_start) {
    if (new_tokens.size() < window_size_) {
      throw std::runtime_error("Windowed input_ids require a full first token window");
    }
    rewound_before_pad_slot_ = false;
    num_windows_ = (new_tokens.size() + window_size_ - 1) / window_size_;
    shape_ = {1, static_cast<int64_t>(window_size_)};

    const bool left_aligned = model_.config_->model.decoder.sliding_window->alignment == "left";
    const int32_t base_kv_len = historical_num_tokens_;
    const int32_t unpadded_len =
        CountWindowUnpaddedTokens(new_tokens.CpuSpan(), model_.config_->model.pad_token_id, left_aligned);
    AppendWindowSequenceToKvMapping(seq_to_kv_len_, base_kv_len, new_tokens.size(), unpadded_len, left_aligned);
    historical_num_tokens_ = base_kv_len + unpadded_len;

    value_ = OrtValue::CreateTensor<int32_t>(model_.p_device_inputs_->GetAllocator(), shape_);
    if (type_ == Ort::TypeToTensorType<int64_t>) {
      cast_value_ = OrtValue::CreateTensor<int64_t>(model_.p_device_inputs_->GetAllocator(), shape_);
    }

    // new_tokens will always be padded so that its size is a multiple of window_size_
    std::copy_n(new_tokens.Span().begin(), window_size_, value_->GetTensorMutableData<int32_t>());

    if (past_sequence_length_)
      *past_sequence_length_->GetTensorMutableData<int32_t>() =
          base_kv_len - 1 + static_cast<int32_t>(window_size_);

    window_index_++;
  } else if (window_index_ < num_windows_) {
    if ((window_index_ + 1) * window_size_ > new_tokens.size()) {
      throw std::runtime_error("Windowed input_ids chunk exceeds token span");
    }
    std::copy_n(new_tokens.Span().begin() + window_index_ * window_size_, window_size_, value_->GetTensorMutableData<int32_t>());

    if (past_sequence_length_)
      *past_sequence_length_->GetTensorMutableData<int32_t>() += static_cast<int32_t>(window_size_);

    window_index_++;
  } else {
    // All prompt token chunks have been processed. Now we process the tokens generated by the model.
    ValidateRewindReplay();
    if (new_tokens.size() != 1) {
      throw std::runtime_error("Windowed input_ids decode step requires a single token");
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
    historical_num_tokens_ += 1;
    seq_to_kv_len_.push_back(historical_num_tokens_);

    value_->GetTensorMutableData<int32_t>()[0] = new_tokens.Span()[0];
  }

  if (window_index_ == num_windows_) {
    window_index_ = 0;  // Reset for continuous decoding
    num_windows_ = 0;
    is_prompt_turn_ = false;
  }

  state_.inputs_[input_index_] = value_.get();

  if (type_ == Ort::TypeToTensorType<int64_t>) {
    Cast(*value_, cast_value_, *model_.p_device_inputs_, type_);
    state_.inputs_[input_index_] = cast_value_.get();
  }
}

void WindowedInputIDs::ValidateRewindTo(size_t index) const {
  if (index == 0) {
    return;
  }
  if (!model_.config_->model.decoder.sliding_window.has_value() ||
      model_.config_->model.decoder.sliding_window->alignment != "left") {
    throw std::runtime_error("WindowedInputIDs only supports partial RewindTo when sliding_window.alignment is 'left'.");
  }
  if (index >= seq_to_kv_len_.size() ||
      seq_to_kv_len_[index] == seq_to_kv_len_[index - 1]) {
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
  shape_ = {1, 0};
  is_prompt_turn_ = false;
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
