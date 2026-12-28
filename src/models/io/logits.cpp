// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Modifications Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#include <algorithm>

#include "generator/generators.h"
#include "models/model.h"
#include "models/io/logits.h"
#include "ep/openvino/interface.h"
#include <cmath>
#include <cstring>
#include "ep/amdgpu/interface.h"
#include "ep/amdgpu/logit_reductions.h"

namespace Generators {

void ValidateLogitsType(ONNXTensorElementDataType type) {
  if (type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
      type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 &&
      type != ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16) {
    throw std::runtime_error("Logits output must use float32, float16, or bfloat16");
  }
}

Logits::Logits(State& state)
    : state_{state},
      shape_{static_cast<int64_t>(state_.params_->BatchBeamSize()), 0, model_.config_->model.vocab_size},
      type_{model_.session_info_.GetOutputDataType(model_.config_->model.decoder.outputs.logits)} {
  ValidateLogitsType(type_);
  output_raw_ = std::make_unique<Tensor>(model_.p_device_logits_, type_);

  input_sequence_lengths.resize(state_.params_->search.batch_size);

  if (IsOpenVINOStatefulModel(state.model_) || state.model_.IsPruned()) {
    // In the case of OpenVINO stateful models, or any model whose ONNX graph
    // has been patched to only output last-token logits (logits dim[1]==1), they only return the
    // sliced logits needed for sampling. For example, given 43 prompt tokens, instead of returning
    // logits of the shape:  [1,43,<vocab_size>]
    // they will have shape: [1, 1,<vocab_size>].
    if (g_log.enabled)
      Log("info", "Logits: Using Trimmed Prefill Logits");

    trimmed_prefill_logits_ = true;
  }
}

bool Logits::BeginDeviceSelection(int candidate_count) {
  retained_length_ = -1;
  native_retained_length_ = -1;
  if (shape_[0] != 1 || !state_.IsRunSynchronous() ||
      (type_ != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 && type_ != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT))
    return false;

  EnsureDeviceSelectionRow();
  if (!PrepareAMDGPUFullRowReduction(*model_.p_device_, DeviceSelectionRow(), static_cast<int>(shape_[2]), candidate_count))
    return false;
  state_.device_logits_selection_ = true;
  return true;
}

bool Logits::SupportsNativeSampling() const {
  return shape_[0] == 1 && type_ == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 &&
         model_.p_device_->GetType() == DeviceType::AMDGPU &&
         model_.p_device_->GetHostAccessibleAllocator() &&
         AMDGPU::GetNativeSamplingExchange();
}

bool Logits::BeginNativeSampling(int length, DeviceSpan<int32_t> next_tokens, HipEpNativeSamplingV1& request) {
  if (!state_.IsRunSynchronous() || !SupportsNativeSampling())
    return false;

  constexpr int64_t scratch_bytes = 192 * 1024;
  EnsureDeviceSelectionRow();
  if (!native_sampling_scratch_) {
    auto& allocator = model_.p_device_->GetAllocator();
    auto* pinned = model_.p_device_->GetHostAccessibleAllocator();
    for (auto& slot : native_sampling_tokens_)
      slot = OrtValue::CreateTensor<int64_t>(allocator, std::array<int64_t, 2>{1, 1});
    native_sampling_host_token_ = OrtValue::CreateTensor<int32_t>(*pinned, std::array<int64_t, 1>{1});
    native_sampling_scratch_ = OrtValue::CreateTensor<uint8_t>(allocator, std::array<int64_t, 1>{scratch_bytes});
  }
  device_input_token_ = nullptr;
  if (native_retained_length_ == length && next_tokens.size() == 1 && next_tokens.CpuSpan()[0] == native_retained_token_)
    device_input_token_ = native_sampling_tokens_[native_sampling_slot_].get();
  native_retained_length_ = -1;
  native_sampling_slot_ ^= 1;
  request.logits = DeviceSelectionRow().GetTensorRawData();
  request.logits_name = model_.config_->model.decoder.outputs.logits.c_str();
  request.device_token = native_sampling_tokens_[native_sampling_slot_]->GetTensorMutableData<int64_t>();
  request.host_token = native_sampling_host_token_->GetTensorMutableData<int32_t>();
  request.scratch = native_sampling_scratch_->GetTensorMutableRawData();
  request.scratch_bytes = scratch_bytes;
  *request.host_token = -1;
  state_.device_logits_selection_ = true;
  return true;
}

bool Logits::BeginInGraphArgMax(bool mask_eos, int length, DeviceSpan<int32_t> next_tokens) {
  if (!argmax_mask_input_ || shape_[0] != 1 || !state_.IsRunSynchronous())
    return false;
  mask_eos_ = mask_eos;
  device_input_token_ = nullptr;
  if (device_token_slots_[0]) {
    if (retained_length_ == length && next_tokens.size() == 1 && next_tokens.CpuSpan()[0] == retained_token_)
      device_input_token_ = device_token_slots_[device_token_slot_].get();
    // Never bind the same allocation as both this step's input and output.
    device_token_slot_ ^= 1;
    state_.outputs_[device_token_output_index_] = device_token_slots_[device_token_slot_].get();
  }
  retained_length_ = -1;
  EnsureDeviceSelectionRow();
  state_.device_logits_selection_ = true;
  return true;
}

void Logits::RetainInGraphToken(int length, int32_t token) {
  retained_length_ = length;
  retained_token_ = token;
}

std::optional<int32_t> Logits::InGraphArgMaxToken() const {
  if (std::isfinite(argmax_score_) && argmax_token_ >= 0 && argmax_token_ < shape_[2])
    return static_cast<int32_t>(argmax_token_);
  return std::nullopt;
}

void Logits::EnsureDeviceSelectionRow() {
  if (!device_selection_row_) {
    auto row = std::make_unique<Tensor>(model_.p_device_, type_);
    row->CreateTensor(std::array<int64_t, 3>{1, 1, shape_[2]});
    device_selection_bytes_ = row->GetByteSpan();
    device_selection_row_ = std::move(row);
  }
}

void Logits::EndDeviceSelection() {
  state_.device_logits_selection_ = false;
  mask_eos_ = false;
  device_input_token_ = nullptr;
}

DeviceSpan<float> Logits::CopyDeviceSelectionRowToCpu() {
  const size_t vocab_size = static_cast<size_t>(shape_[2]);
  if (device_selection_cpu_fallback_.empty())
    device_selection_cpu_fallback_ = GetDeviceInterface(DeviceType::CPU)->Allocate<float>(vocab_size);
  const auto raw = device_selection_bytes_.CopyDeviceToCpu();
  if (type_ == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
    ConvertFloat16ToFloat32(reinterpret_cast<const uint16_t*>(raw.data()), device_selection_cpu_fallback_.Span().data(), vocab_size);
  } else {
    std::memcpy(device_selection_cpu_fallback_.Span().data(), raw.data(), raw.size_bytes());
  }
  return device_selection_cpu_fallback_;
}

DeviceSpan<float> Logits::Get(bool all_tokens_valid) {
  if (state_.device_logits_selection_ && state_.outputs_[output_index_] == device_selection_row_->GetOrtTensor())
    return {};  // The Generator reduces this device row or materializes it for fallback.
  size_t element_count = shape_[0] * shape_[1] * shape_[2];

  // The model's output logits are {batch_size*num_beams, input_seq_len, vocab_size}
  OrtValue* logits_of_last_token = output_raw_->GetOrtTensor();
  std::array<int64_t, 3> shape_last{shape_[0], 1, shape_[2]};
  if (shape_[1] > 1) {
    const size_t seq_length = shape_[1];
    const size_t vocab_size = shape_[2];
    const size_t num_beams = state_.params_->search.num_beams;

    // create new OrtValue for logits_of_last_token and use output_last_tokens_ to hold it
    output_last_tokens_ = OrtValue::CreateTensor(model_.p_device_logits_->GetAllocator(), shape_last, type_);

    if (type_ == Ort::TypeToTensorType<Ort::Float16_t> || type_ == Ort::TypeToTensorType<Ort::BFloat16_t>)
      logits_of_last_token_fp32_ = OrtValue::CreateTensor<float>(model_.p_device_logits_->GetAllocator(), shape_last);

    logits_of_last_token = output_last_tokens_.get();

    size_t element_size = Ort::SizeOf(type_);
    size_t vocab_index = 0;  // Simpler math to have this index go up by vocab_size for every logit chunk we process

    auto logits_raw = output_raw_->GetByteSpan();
    auto logits_last_tokens = ByteWrapTensor(*model_.p_device_logits_, *logits_of_last_token);

    for (int batch_index = 0; batch_index < state_.params_->search.batch_size; batch_index++) {
      // Replayed committed tokens are valid even when their ID equals PAD.
      size_t token_index = seq_length - 1;
      if (!all_tokens_valid) {
        const int batch_seq_len = input_sequence_lengths[batch_index];
        token_index = batch_seq_len <= 0
                          ? 0
                          : std::min(static_cast<size_t>(batch_seq_len - 1), seq_length - 1);
      }
      for (int beam_index = 0; beam_index < num_beams; beam_index++) {
        auto target = logits_last_tokens.subspan(vocab_index * element_size, vocab_size * element_size);
        auto source = logits_raw.subspan((vocab_index * seq_length + token_index * vocab_size) * element_size, vocab_size * element_size);
        target.CopyFrom(source);
        vocab_index += vocab_size;
      }
    }

    element_count = shape_[0] * shape_[2];  // shape_[1] is now 1, so the element count must be updated
  }

  // Convert from float16/bfloat16 to float32 if necessary
  if (type_ == Ort::TypeToTensorType<Ort::Float16_t> || type_ == Ort::TypeToTensorType<Ort::BFloat16_t>) {
    Cast(*logits_of_last_token, logits_of_last_token_fp32_, *model_.p_device_logits_, Ort::TypeToTensorType<float>);
    logits_of_last_token = logits_of_last_token_fp32_.get();
  }

  if (logits_.empty() || logits_of_last_token->GetTensorMutableRawData() != logits_.Span().data())
    logits_ = WrapTensor<float>(*model_.p_device_logits_, *logits_of_last_token);

  return logits_;
}

void Logits::Update(const DeviceSpan<int32_t>& next_tokens, size_t new_kv_length,
                    std::optional<ValidTokenRange> valid_token_range,
                    std::span<const size_t> row_valid_lengths) {
  if (trimmed_prefill_logits_) {
    new_kv_length = 1;
  }

  if (!state_.device_logits_selection_) {
    retained_length_ = -1;
    native_retained_length_ = -1;
  }
  if (state_.device_logits_selection_ && new_kv_length == 1) {
    state_.outputs_[output_index_] = device_selection_row_->GetOrtTensor();
    return;
  }
  if (device_selection_row_)
    state_.outputs_[output_index_] = output_raw_->GetOrtTensor();

  if (output_raw_->ort_tensor_ && static_cast<size_t>(output_raw_->GetShape()[1]) == new_kv_length && new_kv_length == 1) {
    return;
  }

  // Store length of input sequence for each batch for the get step
  const auto& sliding_window = model_.config_->model.decoder.sliding_window;
  const bool slide_inputs = sliding_window.has_value() && sliding_window->slide_inputs;
  const bool left_padded_sliding = slide_inputs && sliding_window->alignment != "left";
  const bool right_padded = state_.params_->search.batch_size > 1 ||
                            (slide_inputs && sliding_window->alignment == "left");
  if (valid_token_range.has_value() && state_.params_->search.batch_size == 1) {
    if (!valid_token_range->empty()) {
      input_sequence_lengths[0] = static_cast<int>(std::min(valid_token_range->end, new_kv_length));
    } else {
      input_sequence_lengths[0] = right_padded ? std::min<int>(1, static_cast<int>(new_kv_length))
                                               : static_cast<int>(new_kv_length);
    }
  } else if (!row_valid_lengths.empty()) {
    if (row_valid_lengths.size() != static_cast<size_t>(state_.params_->search.batch_size)) {
      throw std::runtime_error("Logits::Update - row_valid_lengths count mismatch");
    }
    for (size_t b = 0; b < row_valid_lengths.size(); ++b) {
      const size_t valid_len = std::min(row_valid_lengths[b], new_kv_length);
      if (valid_len > 0) {
        input_sequence_lengths[b] = static_cast<int>(valid_len);
      } else {
        input_sequence_lengths[b] = right_padded ? std::min<int>(1, static_cast<int>(new_kv_length))
                                                 : static_cast<int>(new_kv_length);
      }
    }
  } else {
    // Legacy fallback: infer valid sequence length by scanning for pad_token_id.
    for (int b = 0; b < state_.params_->search.batch_size; b++) {
      if (left_padded_sliding) {
        input_sequence_lengths[b] = static_cast<int>(new_kv_length);
        continue;
      }
      // Find the first non pad token from the end
      size_t token_index = new_kv_length;
      bool found_non_pad = false;
      while (token_index-- > 0) {
        auto next_token = const_cast<DeviceSpan<int32_t>&>(next_tokens).CpuSpan()[b * new_kv_length + token_index];
        if (next_token != model_.config_->model.pad_token_id) {
          found_non_pad = true;
          break;
        }
      }
      if (found_non_pad) {
        input_sequence_lengths[b] = static_cast<int>(token_index + 1);
      } else if (right_padded) {
        input_sequence_lengths[b] = std::min<int>(1, static_cast<int>(new_kv_length));
      } else {
        input_sequence_lengths[b] = static_cast<int>(new_kv_length);
      }
    }
  }

  if (output_raw_->ort_tensor_ && static_cast<size_t>(output_raw_->GetShape()[1]) == new_kv_length) {
    return;
  }

  shape_[1] = new_kv_length;
  const int max_cap = state_.params_->max_graph_capture_length;
  const bool use_static = state_.params_->use_graph_capture && shape_[1] >= 1 && shape_[1] <= max_cap;
  const size_t static_cap_bytes = use_static ? static_cast<size_t>(shape_[0]) * max_cap * shape_[2] * Ort::SizeOf(type_) : 0;
  output_raw_->CreateTensor(shape_, use_static, static_cap_bytes);
  state_.outputs_[output_index_] = output_raw_->GetOrtTensor();
}

void Logits::Add() {
  output_index_ = state_.outputs_.size();

  state_.output_names_.push_back(model_.config_->model.decoder.outputs.logits.c_str());
  state_.outputs_.push_back(output_raw_->GetOrtTensor());
  if (model_.HasInGraphArgMax()) {
    const auto cpu = OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    const auto batch = shape_[0];
    const std::array<int64_t, 3> result_shape{batch, 1, 1};
    argmax_mask_input_ = OrtValue::CreateTensor<bool>(*cpu, {&mask_eos_, 1}, std::array<int64_t, 1>{1});
    state_.input_names_.push_back(AMDGPU::kArgMaxMaskInput);
    state_.inputs_.push_back(argmax_mask_input_.get());
    // Other batch sizes keep CPU search and let ORT allocate the unused outputs.
    if (batch == 1) {
      argmax_token_output_ = OrtValue::CreateTensor<int64_t>(*cpu, {&argmax_token_, 1}, result_shape);
      argmax_score_output_ = OrtValue::CreateTensor<float>(*cpu, {&argmax_score_, 1}, result_shape);
      state_.output_names_.push_back(AMDGPU::kArgMaxTokenOutput);
      state_.outputs_.push_back(argmax_token_output_.get());
      state_.output_names_.push_back(AMDGPU::kArgMaxScoreOutput);
      state_.outputs_.push_back(argmax_score_output_.get());
      if (model_.session_info_.HasOutput(AMDGPU::kArgMaxDeviceTokenOutput)) {
        for (auto& slot : device_token_slots_)
          slot = OrtValue::CreateTensor<int64_t>(model_.p_device_->GetAllocator(), std::array<int64_t, 2>{1, 1});
        device_token_output_index_ = state_.outputs_.size();
        state_.output_names_.push_back(AMDGPU::kArgMaxDeviceTokenOutput);
        state_.outputs_.push_back(device_token_slots_[0].get());
      }
    }
  }
}

}  // namespace Generators
