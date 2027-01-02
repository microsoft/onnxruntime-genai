// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include "ep/amdgpu/native_sampling_abi.h"

namespace Generators {

void ValidateLogitsType(ONNXTensorElementDataType type);

struct Logits {
  Logits(State& state);

  // Register input_ids as ORT session input.
  void Add();
  // For first iteration, find last token of each beam and store it in output_last_tokens_.
  DeviceSpan<float> Get(bool all_tokens_valid = false);

  bool BeginDeviceSelection(int candidate_count);
  bool SupportsNativeSampling() const;
  bool BeginNativeSampling(int length, DeviceSpan<int32_t> next_tokens, HipEpNativeSamplingV1& request);
  void RetainNativeToken(int length, int32_t token) {
    native_retained_length_ = length;
    native_retained_token_ = token;
  }
  bool BeginInGraphArgMax(bool mask_eos, int length, DeviceSpan<int32_t> next_tokens);
  std::optional<int32_t> InGraphArgMaxToken() const;
  void RetainInGraphToken(int length, int32_t token);
  OrtValue* DeviceInputToken() const { return device_input_token_; }
  void RecordTokenHandoff(TokenConsumer consumer, bool used) {
    token_handoffs_[static_cast<size_t>(consumer)] += used;
  }
  const std::array<size_t, 3>& TokenHandoffs() const { return token_handoffs_; }
  void EndDeviceSelection();
  const OrtValue& DeviceSelectionRow() const { return *device_selection_row_->GetOrtTensor(); }
  DeviceSpan<float> CopyDeviceSelectionRowToCpu();

  // Resize logits to [bz, token_count, vocab_size] if necessary.
  void Update(const DeviceSpan<int32_t>& next_tokens, size_t new_kv_length,
              std::optional<ValidTokenRange> valid_token_range = std::nullopt,
              std::span<const size_t> row_valid_lengths = {});

 private:
  void EnsureDeviceSelectionRow();
  State& state_;
  const Model& model_{state_.model_};
  size_t output_index_{~0U};

  std::array<int64_t, 3> shape_{};
  ONNXTensorElementDataType type_;

  // Tensor to keep the logits of the last tokens. It is used in the 2 cases below. Otherwhise, it is not used.
  // 1. prompt: store the last tokens logits from output_raw_
  // 2. token gen: store the converted fp32 logits if output_raw_ is fp16.
  std::unique_ptr<OrtValue> output_last_tokens_;
  std::unique_ptr<OrtValue> logits_of_last_token_fp32_;

  std::unique_ptr<Tensor> output_raw_;  // Raw logits output from model
  std::unique_ptr<Tensor> device_selection_row_;  // Stable single-row binding for decode.
  DeviceSpan<uint8_t> device_selection_bytes_;   // Keeps the CPU staging buffer alive across fallbacks.
  DeviceSpan<float> device_selection_cpu_fallback_;
  bool mask_eos_{};
  int64_t argmax_token_{};
  float argmax_score_{};
  std::unique_ptr<OrtValue> argmax_mask_input_;
  std::unique_ptr<OrtValue> argmax_token_output_;
  std::unique_ptr<OrtValue> argmax_score_output_;
  std::array<std::unique_ptr<OrtValue>, 2> device_token_slots_;
  std::unique_ptr<OrtValue> native_sampling_scratch_;
  std::unique_ptr<OrtValue> native_sampling_host_token_;
  std::array<std::unique_ptr<OrtValue>, 2> native_sampling_tokens_;
  size_t native_sampling_slot_{};
  int native_retained_length_{-1};
  int32_t native_retained_token_{};
  size_t device_token_output_index_{};
  size_t device_token_slot_{};
  OrtValue* device_input_token_{};
  int retained_length_{-1};
  int32_t retained_token_{};
  std::array<size_t, 3> token_handoffs_{};

  std::vector<int> input_sequence_lengths;
  // OrtValue wrapped in a DeviceMemory object to make it universal
  DeviceSpan<float> logits_;

  // Set to true when prefill will generate the already 'trimmed' logits required for sampling.
  bool trimmed_prefill_logits_ = false;
};

}  // namespace Generators
