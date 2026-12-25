// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#include "model.h"
#include "models/io/input_ids.h"
#include "models/io/default_position_inputs.h"
#include "models/marian_shortlist.h"

namespace Generators {

struct MarianInputIDs {
  MarianInputIDs(State& state);
  MarianInputIDs(const MarianInputIDs&) = delete;
  MarianInputIDs& operator=(const MarianInputIDs&) = delete;

  void Add();

  void Update(DeviceSpan<int32_t> next_tokens);

  std::array<int64_t, 1> GetMarianInputsShape() const { return shape_; }
  const char* name_;

 private:
  State& state_;
  const Model& model_{state_.model_};
  size_t input_index_{~0U};

  std::array<int64_t, 1> shape_{};
  ONNXTensorElementDataType type_;
  std::unique_ptr<Tensor> value_;
  std::unique_ptr<Tensor> cast_value_;
};

struct MarianLogits {
  MarianLogits(State& state);
  virtual ~MarianLogits() = default;

  void Add();

  DeviceSpan<float> Get();
  void Update(const DeviceSpan<int32_t>& next_tokens, size_t new_kv_length);

 protected:
  State& state_;
  const Model& model_{state_.model_};
  size_t output_index_{~0U};

  std::array<int64_t, 2> shape_{};

  ONNXTensorElementDataType type_;
  std::unique_ptr<Tensor> output_raw_;
  std::unique_ptr<OrtValue> logits_of_last_token_fp32_;

  DeviceSpan<float> logits_;
};

struct MarianModel : Model {
  MarianModel(std::unique_ptr<Config> config, OrtEnv& ort_env);

  std::unique_ptr<State> CreateState(DeviceSpan<int32_t> sequence_lengths, const GeneratorParams& params) const override;
  OrtSession& GetFullDecoderSession() const;
  bool ShouldUseShortlistInt8Activations() const;

  std::unique_ptr<OrtSessionOptions> encoder_session_options_;
  std::unique_ptr<OrtSession> session_encoder_;  // encoder_decoder_init.onnx
  DeviceInterface* p_encoder_device_{nullptr};
  mutable std::mutex full_decoder_mutex_;
  mutable std::unique_ptr<OrtSession> session_decoder_;  // decoder.onnx (deferred when shortlist is pre-warmed)
  mutable std::once_flag shortlist_int8_probe_once_;
  mutable bool shortlist_use_int8_activations_{false};
  std::optional<MarianVocabShortlist> vocab_shortlist_;
  std::optional<MarianExtractedLmHead> extracted_lm_head_;
  OrtEnv& ort_env_;
  struct CachedSourceProjection {
    std::string name;
    std::array<int64_t, 3> shape;
    ONNXTensorElementDataType type;
  };
  std::vector<CachedSourceProjection> cached_source_projections_;
};

struct MarianState : State {
  MarianState(const MarianModel& model, DeviceSpan<int32_t> sequence_lengths, const GeneratorParams& params);
  MarianState(const MarianState&) = delete;
  MarianState& operator=(const MarianState&) = delete;
  DeviceSpan<float> Run(int current_length, DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> next_indices) override;
  OrtValue* GetOutput(const char* name) override;
  bool SupportsRewind() const override { return false; }

 private:
  const MarianModel& model_;
  void UpdateRnnStates(DeviceSpan<int32_t> next_indices);
  void UpdateInputsOutputs(DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> next_indices, int current_length, bool search_buffers);
  DeviceSpan<float> ComputeShortlistedLogits();

  // Encoder IOs
  DefaultInputIDs encoder_input_ids_{*this};
  DefaultPositionInputs encoder_attention_mask_;
  std::unique_ptr<OrtValue> encoder_outputs_;
  std::vector<std::unique_ptr<OrtValue>> cached_source_projections_;

  // Decoder IOs
  MarianInputIDs decoder_input_ids_{*this};

  DefaultPositionInputs attention_mask_;
  std::unique_ptr<Tensor> rnn_states_prev_;
  std::unique_ptr<OrtValue> past_key_values_length_;
  std::unique_ptr<Tensor> rnn_states_;
  size_t rnn_states_prev_input_index_{0};
  size_t rnn_states_output_index_{0};
  std::vector<std::unique_ptr<OrtValue>> values_;
  MarianLogits logits_{*this};

  // Optional per-request shortlisted lm_head state (CPU greedy num_beams == 1)
  const MarianShortlistEntry* active_shortlist_{nullptr};
  OrtSession* active_shortlist_session_{nullptr};
  std::vector<int32_t> extra_source_token_ids_;
  std::vector<size_t> extra_source_row_offsets_;
  MarianShortlistEvalScratch shortlist_eval_scratch_;
  std::unique_ptr<Tensor> decoder_hidden_out_;
  std::unique_ptr<Tensor> shortlist_logits_raw_;
  std::unique_ptr<Tensor> full_logits_buffer_;
  DeviceSpan<float> full_logits_span_;
};
}  // namespace Generators