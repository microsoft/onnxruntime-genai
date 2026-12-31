// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "model.h"
#include "models/io/input_ids.h"
#include "models/io/multi_modal_features.h"
#include "models/io/embeddings.h"
#include "models/io/extra_inputs.h"
#include "models/io/hidden_states.h"
#include "models/io/logits.h"
#include "models/io/indexer_cache.h"
#include "models/io/ple_state.h"
#include "io/kv_cache.h"
#include "models/io/position_inputs.h"
#include "model_type.h"
#include "models/io/recurrent_state.h"
#include "models/lfm2_audio_output.h"
#include "engram.h"

namespace Generators {

struct MultiModalLanguageModel : Model {
  static std::shared_ptr<Model> Create(std::unique_ptr<Config> config, OrtEnv& ort_env, bool vision, bool speech);

  MultiModalLanguageModel(std::unique_ptr<Config> config, OrtEnv& ort_env, bool vision, bool speech);
  MultiModalLanguageModel(const MultiModalLanguageModel&) = delete;
  MultiModalLanguageModel& operator=(const MultiModalLanguageModel&) = delete;

  std::unique_ptr<State> CreateState(DeviceSpan<int32_t> sequence_lengths, const GeneratorParams& params) const override;
  OrtSession* GetVisionSession() const override { return vision_session_.get(); }

  std::unique_ptr<OrtSession> vision_session_;     // pixel_values, [image_attention_mask], image_sizes -> image_features
  std::unique_ptr<OrtSession> speech_session_;     // audio_embeds, audio_sizes, audio_projection_mode -> audio_features
  std::unique_ptr<OrtSession> embedding_session_;  // input_ids, image_features, audio_features -> inputs_embeds
  std::unique_ptr<OrtSession> engram_session_;     // input_ids, token history -> engram_embeddings
  std::unique_ptr<OrtSession> decoder_session_;    // inputs_embeds, attention_mask, kv_cache -> logits

  std::unique_ptr<OrtSessionOptions> vision_session_options_;
  std::unique_ptr<OrtSessionOptions> speech_session_options_;
  std::unique_ptr<OrtSessionOptions> embedding_session_options_;
  std::unique_ptr<OrtSessionOptions> engram_session_options_;

  // LFM2-Audio speech output, present when model.audio_output names the two graphs.
  std::unique_ptr<OrtSession> depthformer_session_;      // hidden_states -> one audio code per run, a frame in num_codebooks runs
  std::unique_ptr<OrtSession> audio_embedding_session_;  // audio_codes -> audio_embeds, summed into the decoder's next input
  std::unique_ptr<OrtSessionOptions> depthformer_session_options_;
  std::unique_ptr<OrtSessionOptions> audio_embedding_session_options_;

  // The device each sub-model session actually runs on. A sub-model whose config block carries
  // its own `session_options` does not inherit the decoder's providers, so it can land on the CPU
  // EP while the decoder is on a GPU one. The states below allocate against these, not p_device_.
  DeviceInterface* vision_device_{};
  DeviceInterface* speech_device_{};
  DeviceInterface* embedding_device_{};

  // nemotron_h_omni: the tokens the embedding model replaces with image and audio feature rows,
  // when the config or the tokenizer names them. A prompt is checked against its counts with them.
  std::optional<int32_t> image_placeholder_id_;
  std::optional<int32_t> audio_placeholder_id_;
};

// Switches CUDA graph capture off in `session_options`, where they set it: the provider option
// enable_cuda_graph and the session entry ep.cuda.enable_cuda_graph.
void DisableCudaGraphCapture(Config::SessionOptions& session_options);

// Base VisionState: runs vision.onnx with a single State::Run() call.
// Works for models whose vision encoder accepts batched input (Phi, Gemma).
struct VisionState : State {
  VisionState(const MultiModalLanguageModel& model, const GeneratorParams& params);
  VisionState(const VisionState&) = delete;
  VisionState& operator=(const VisionState&) = delete;

  virtual void SetExtraInputs(const std::vector<ExtraInput>& extra_inputs, const int64_t num_images, const int64_t num_image_tokens);
  DeviceSpan<float> Run(int current_length, DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> next_indices = {}) override;

 protected:
  friend struct MultiModalPipelineState;

  const MultiModalLanguageModel& model_;
  int64_t num_image_tokens_;
  int64_t num_images_{};
  ExtraInputs extra_inputs_{*this};  // Model inputs
  std::unique_ptr<MultiModalFeatures> image_features_;
};

// NemotronOmniVisionState: the encoder of model.vision, for images or for the frames of a video.
//
// The RADIO ViT image export is traced for batch 1 and a single patch grid, so the processor
// stacks the images into one [N, 3, H, W] tensor and this state runs the encoder N times on
// [1, 3, H, W] slices, writing each result one after another into the contiguous
// [total_tokens, hidden] feature buffer the embedding model reads. An encoder with a symbolic
// batch dimension takes the N slices in one run instead: the video encoder that a config overlay
// swaps in for model.vision, which takes the RGB frames of a clip as [2 * tubelets, 3, H, W] and
// pairs consecutive frames itself. An encoder returns its rows as [rows, hidden], or as
// [slices, rows, hidden] with one slice of rows for each slice of pixels; one that merges slices,
// as the video encoder merges frames into tubelets, has to return [rows, hidden].
struct NemotronOmniVisionState : VisionState {
  using VisionState::VisionState;  // inherit constructor

  void SetExtraInputs(const std::vector<ExtraInput>& extra_inputs, const int64_t num_images, const int64_t num_image_tokens) override;
  DeviceSpan<float> Run(int current_length, DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> next_indices = {}) override;

 protected:
  // Whether a slice can be bound in place, at a byte offset into its batch. Virtual so that a test
  // can take the copying path on a device that binds views.
  virtual bool CanBindOffsetViews(const DeviceInterface& device) const { return device.SupportsOffsetTensorViews(); }

 private:
  // Decided by SetExtraInputs from the request's pixels and what the encoder declares.
  int64_t num_runs_{1};                    // 1, or one run per slice for an encoder traced for batch 1
  std::vector<int64_t> run_output_shape_;  // what each run returns; empty when the request has no image tokens
};

// Factory: pick the right VisionState subclass based on model type.
std::unique_ptr<VisionState> CreateVisionState(const MultiModalLanguageModel& model, const GeneratorParams& params);

struct SpeechState : State {
  SpeechState(const MultiModalLanguageModel& model, const GeneratorParams& params);
  SpeechState(const SpeechState&) = delete;
  SpeechState& operator=(const SpeechState&) = delete;

  virtual void SetExtraInputs(const std::vector<ExtraInput>& extra_inputs, const int64_t num_audio_tokens);
  DeviceSpan<float> Run(int current_length, DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> next_indices = {}) override;

 protected:
  friend struct MultiModalPipelineState;

  const MultiModalLanguageModel& model_;
  int64_t num_audio_tokens_;
  ExtraInputs extra_inputs_{*this};  // Model inputs
  std::unique_ptr<MultiModalFeatures> audio_features_;
};

// Lfm2AudioSpeechState: per-clip encoder loop for LFM2-Audio and Qwen3-ASR.
//
// The processor stacks the clips of one prompt into a zero-padded [N, T_max, num_mels] mel tensor
// with their real frame counts alongside. The published encoder export is traced for a single clip
// (its subsampling mask cannot broadcast over a batch), so with several clips this subclass slices
// each clip's own frames out of that tensor, runs the encoder on [1, T_i, num_mels], and writes the
// results one after another into the contiguous [1, total_tokens, hidden] feature buffer the
// embedding model expects, in clip order.
//
// frame_multiple: the encoder takes a whole number of frame_multiple-frame chunks per clip (Qwen3-ASR:
// 100). A clip's slice is then its real frame count rounded up to that multiple, and the encoder is
// given the real count as the clip's length.
struct Lfm2AudioSpeechState : SpeechState {
  Lfm2AudioSpeechState(const MultiModalLanguageModel& model, const GeneratorParams& params, int64_t frame_multiple = 1)
      : SpeechState{model, params}, frame_multiple_{frame_multiple} {}

  void SetExtraInputs(const std::vector<ExtraInput>& extra_inputs, const int64_t num_audio_tokens) override;
  DeviceSpan<float> Run(int current_length, DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> next_indices = {}) override;

 private:
  // Where the processor's staged mel tensor and the encoder's feature buffer are bound.
  struct SpeechBindings {
    size_t mel_index{};       // the [num_clips, longest, num_mels] staging tensor
    size_t lengths_index{};   // its per-clip frame counts
    size_t features_index{};  // the [1, total_tokens, hidden] buffer the embedding model reads
    int64_t num_clips{};
    int64_t longest_clip{};
    int64_t num_mels{};
    int64_t hidden_size{};
    ONNXTensorElementDataType mel_type{};
    ONNXTensorElementDataType features_type{};
  };

  // Reads the bound shapes and checks them against the per-clip token counts.
  SpeechBindings ResolveBindings() const;

  // Runs the encoder on the first num_frames frames of clip `index` with valid_frames as its length
  // and returns its features.
  std::unique_ptr<OrtValue> RunClip(const SpeechBindings& bindings, int64_t index, int64_t num_frames,
                                    int64_t valid_frames);

  size_t FindInput(const std::string& name) const;
  size_t FindOutput(const std::string& name) const;

  std::vector<int64_t> tokens_per_clip_;
  int64_t frame_multiple_{1};
};

// The speech encoder of nemotron_h_omni. Like NemotronOmniVisionState, it keeps its runs out of
// graph capture, whatever the configured run options say: the buffers it is bound to belong to
// one request.
struct NemotronOmniSpeechState : SpeechState {
  using SpeechState::SpeechState;  // inherit constructor

  DeviceSpan<float> Run(int current_length, DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> next_indices = {}) override;
};

// Factory: pick the right SpeechState subclass based on model type.
std::unique_ptr<SpeechState> CreateSpeechState(const MultiModalLanguageModel& model, const GeneratorParams& params);

struct EmbeddingState : State {
  EmbeddingState(const MultiModalLanguageModel& model, const GeneratorParams& params);
  EmbeddingState(const EmbeddingState&) = delete;
  EmbeddingState& operator=(const EmbeddingState&) = delete;

  void SetExtraInputs(const int64_t num_images_, const int64_t num_image_tokens_, const int64_t num_audio_tokens_);
  DeviceSpan<float> Run(int current_length, DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> next_indices = {});

 private:
  friend struct MultiModalPipelineState;

  void UpdateInputsOutputs(DeviceSpan<int32_t>& next_tokens, bool is_prompt);

  const MultiModalLanguageModel& model_;
  int64_t num_image_tokens_;
  int64_t num_audio_tokens_;

  DefaultInputIDs input_ids_{*this, model_.config_->model.embedding.inputs.input_ids.c_str()};  // Model input
  std::unique_ptr<MultiModalFeatures> image_features_;                                          // Optional model input
  std::unique_ptr<MultiModalFeatures> audio_features_;                                          // Optional model input
  Embeddings inputs_embeds_{*this, Embeddings::Mode::Output,                                    // Model output
                            model_.config_->model.embedding.outputs.embeddings};
  std::unique_ptr<Embeddings> per_layer_inputs_;  // Optional model output (Gemma4)
};

struct DecoderState : State {
  DecoderState(const MultiModalLanguageModel& model, DeviceSpan<int32_t> sequence_lengths,
               const GeneratorParams& params);
  DecoderState(const DecoderState&) = delete;
  DecoderState& operator=(const DecoderState&) = delete;

  DeviceSpan<float> Run(int current_length, DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> next_indices) override;
  void RewindTo(size_t index) override;
  void ValidateRewindTo(size_t index) const override;
  void SnapshotState(size_t position) override;
  OrtValue* GetRotaryPositionIds() override { return position_inputs_->GetRotaryPositionIds(); }
  void SetRotaryPositionIds(OrtValue* positions) override { position_inputs_->SetRotaryPositionIds(positions); }
  bool HasCroppableRecurrentState() const override;
  bool CropRequiresSnapshot() const override {
    return (recurrent_state_ && recurrent_state_->CropRequiresSnapshot()) ||
           (indexer_cache_ && indexer_cache_->HasStateUpdates());
  }
  int64_t RecurrentStateWindow() const override;
  void CropToAccepted(size_t new_length, size_t recurrent_position) override;
  void ValidateCropToAccepted(size_t new_length, size_t recurrent_position) const override;
  void UpdateInputsOutputs(DeviceSpan<int32_t>& next_tokens, int current_length,
                           DeviceSpan<int32_t> beam_indices, bool is_prefill = false);

  // Prefill chunking (see search.chunk_size). The embedding model still runs once over the whole
  // prompt (it is a lookup/projection), while the decoder prefill is split into several runs so the
  // peak attention workspace scales with the chunk size instead of the full prompt length.
  bool SupportsPrefillChunking(bool has_multimodal_content) const;
  void PrepareEmbeddingsForPrefill(size_t new_length);
  DeviceSpan<float> RunPrefillWithChunking(int current_length, DeviceSpan<int32_t>& next_tokens,
                                           DeviceSpan<int32_t> next_indices, size_t chunk_size,
                                           EngramState* engram_state);

 private:
  friend struct MultiModalPipelineState;

  void UpdateInputsOutputs(DeviceSpan<int32_t>& next_tokens, int current_length,
                           DeviceSpan<int32_t> beam_indices, size_t new_length,
                           bool is_prefill = false);

  const MultiModalLanguageModel& model_;
  Embeddings inputs_embeds_{*this, Embeddings::Mode::Input,  // Model input
                            model_.config_->model.decoder.inputs.embeddings};
  std::unique_ptr<Embeddings> per_layer_inputs_;        // Optional model input (Gemma4: per-layer conditioning)
  std::unique_ptr<Embeddings> engram_embeddings_;       // Optional CPU Engram output staged on CUDA
  std::unique_ptr<DefaultInputIDs> decoder_input_ids_;  // Optional model input (e.g., Gemma4 decoder needs input_ids)
  std::unique_ptr<PositionInputs> position_inputs_;     // Model input
  std::unique_ptr<KeyValueCache> kv_cache_;             // Model input
  std::unique_ptr<RecurrentState> recurrent_state_;     // Model input (for hybrid models)
  std::unique_ptr<PleState> ple_state_;                 // Model input (Qwen4-Exp PLE)
  std::unique_ptr<IndexerCache> indexer_cache_;         // Model input (Qwen4-Exp QSA)
  std::unique_ptr<HiddenStatesOutputs> hidden_states_output_;
  Logits logits_{*this};  // Model output
};

struct MultiModalPipelineState : State {
  MultiModalPipelineState(const MultiModalLanguageModel& model, DeviceSpan<int32_t> sequence_lengths,
                          const GeneratorParams& params);
  MultiModalPipelineState(const MultiModalPipelineState&) = delete;
  MultiModalPipelineState& operator=(const MultiModalPipelineState&) = delete;

  void SetExtraInputs(const std::vector<ExtraInput>& extra_inputs) override;
  bool BindNamedInputs(const Tensor* input_ids, const std::vector<ExtraInput>& extra_inputs) override;
  void DiscardNextLogits() override { discard_next_logits_ = true; }
  void StartTurn() override { new_turn_ = true; }
  // LoRA weights are decoder inputs, so the adapter is activated on the decoder's runs.
  void SetActiveAdapter(Adapters* adapters, const std::string& adapter_name) override;

  DeviceSpan<float> Run(int current_length, DeviceSpan<int32_t>& next_tokens,
                        DeviceSpan<int32_t> next_indices) override;
  void RewindTo(size_t index) override;
  void ValidateRewindTo(size_t index) const override;
  void SnapshotState(size_t position) override;
  OrtValue* GetRotaryPositionIds() override { return decoder_state_->GetRotaryPositionIds(); }
  void SetRotaryPositionIds(OrtValue* positions) override { decoder_state_->SetRotaryPositionIds(positions); }
  bool HasCroppableRecurrentState() const override;
  bool CropRequiresSnapshot() const override {
    return decoder_state_->CropRequiresSnapshot() || engram_state_ != nullptr;
  }
  int64_t RecurrentStateWindow() const override;
  void CropToAccepted(size_t new_length, size_t recurrent_position) override;
  void ValidateCropToAccepted(size_t new_length, size_t recurrent_position) const override;

  OrtValue* GetInput(const char* name) override;

  OrtValue* GetOutput(const char* name) override;

 private:
  void UpdateInputsOutputs(const DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> next_indices,
                           int current_length);
  // The decoder's logits while the answer is text, or the next audio frame's placeholder while it is speech.
  DeviceSpan<float> SampleAudioOrText(DeviceSpan<float> logits);

  const MultiModalLanguageModel& model_;
  int64_t num_image_tokens_{};
  int64_t num_audio_tokens_{};
  int64_t num_images_{};
  std::unique_ptr<VisionState> vision_state_;
  std::unique_ptr<SpeechState> speech_state_;
  std::unique_ptr<EmbeddingState> embedding_state_;
  std::unique_ptr<EngramState> engram_state_;
  std::unique_ptr<DecoderState> decoder_state_;
  std::unique_ptr<Lfm2AudioOutput> audio_output_;  // LFM2-Audio speech output, when the model has it
  std::shared_ptr<Adapters> adapters_;
  bool is_prompt_{true};
  bool discard_next_logits_{};
  bool new_turn_{};
  bool extra_inputs_set_{};
  bool prompt_checked_{};  // nemotron_h_omni: BindNamedInputs checked a prompt against the request's media

  const std::string vision_adapter_name_{"vision"};
  const std::string speech_adapter_name_{"speech"};
};

}  // namespace Generators
