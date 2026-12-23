// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "generator/generators.h"
#include "gemma4_vision_state.h"
#include "lfm3_audio_speech_state.h"
#include "lfm3_vl_vision_state.h"
#include "multi_modal.h"
#include "nemotron_parse.h"
#include "models/io/default_position_inputs.h"
#include "models/io/qwen_vl_position_inputs.h"
#include "pixtral_vision_state.h"
#include "qwen_vl_state.h"
#include <algorithm>
#include <future>
#include <numeric>
#include <utility>

namespace Generators {

namespace {

// Holds the vector and an index, not an element reference: the first State::Run can grow outputs_ for extra outputs.
struct OrtValuePointerRestore {
  std::vector<OrtValue*>& slots;
  size_t index;
  OrtValue* value;

  ~OrtValuePointerRestore() { slots[index] = value; }
};

int64_t GetNumImageTokens(const std::vector<ExtraInput>& extra_inputs) {
  for (size_t i = 0; i < extra_inputs.size(); ++i) {
    if (extra_inputs[i].name == Config::Defaults::NumImageTokens) {
      assert(extra_inputs[i].tensor->ort_tensor_);
      const int64_t* num_image_tokens_data = extra_inputs[i].tensor->ort_tensor_->GetTensorData<int64_t>();
      return std::accumulate(num_image_tokens_data,
                             num_image_tokens_data + extra_inputs[i].tensor->ort_tensor_->GetTensorTypeAndShapeInfo()->GetElementCount(),
                             0LL);
    }
  }

  return 0;
}

int64_t GetNumAudioTokens(const std::vector<ExtraInput>& extra_inputs,
                          const std::string& audio_sizes_name) {
  for (size_t i = 0; i < extra_inputs.size(); ++i) {
    if (extra_inputs[i].name == audio_sizes_name) {
      assert(extra_inputs[i].tensor->ort_tensor_);
      auto type_and_shape_info = extra_inputs[i].tensor->ort_tensor_->GetTensorTypeAndShapeInfo();
      const auto element_count = type_and_shape_info->GetElementCount();
      if (type_and_shape_info->GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
        const int64_t* audio_sizes_data = extra_inputs[i].tensor->ort_tensor_->GetTensorData<int64_t>();
        return std::accumulate(audio_sizes_data, audio_sizes_data + element_count, 0LL);
      } else {
        throw std::runtime_error("Unsupported data type " + std::to_string(static_cast<int64_t>(type_and_shape_info->GetElementType())) + " for audio_sizes tensor. Only int64 is supported.");
      }
    }
  }

  return 0;
}

// The processors map the default pixel_values name to model.vision.inputs.pixel_values, so the pixels
// arrive under the configured name when the vision model's input is renamed.
int64_t GetImageFeatureBatchSize(const std::vector<ExtraInput>& extra_inputs, const std::string& pixel_values_name) {
  for (const auto& input : extra_inputs) {
    if (input.name == Config::Defaults::PixelValuesName || input.name == pixel_values_name) {
      assert(input.tensor->ort_tensor_);
      const auto shape = input.tensor->ort_tensor_->GetTensorTypeAndShapeInfo()->GetShape();
      if (shape.size() >= 3) {
        return shape.front();
      }
      break;
    }
  }

  return GetQwenImageCount(extra_inputs);
}

// True when `session` declares a leading dimension of exactly one for `input_name`: such an
// encoder takes one image per run, while a symbolic leading dimension takes a whole batch.
bool DeclaresUnitBatch(const OrtSession& session, const std::string& input_name) {
  const auto names = session.GetInputNames();
  for (size_t i = 0; i < names.size(); ++i) {
    if (names[i] == input_name) {
      const auto shape = session.GetInputTypeInfo(i)->GetTensorTypeAndShapeInfo().GetShape();
      return !shape.empty() && shape.front() == 1;
    }
  }
  return false;
}

}  // namespace

std::shared_ptr<Model> MultiModalLanguageModel::Create(std::unique_ptr<Config> config, OrtEnv& ort_env, bool vision, bool speech) {
  if (config->model.type == "nemotron_parse")
    return std::make_shared<NemotronParseModel>(std::move(config), ort_env);
  return std::make_shared<MultiModalLanguageModel>(std::move(config), ort_env, vision, speech);
}

MultiModalLanguageModel::MultiModalLanguageModel(std::unique_ptr<Config> config, OrtEnv& ort_env, bool vision, bool speech)
    : Model(std::move(config)), ort_env_{&ort_env} {
  // The non-decoder models don't support graph capture because of control flow nodes, so disable graph capture for them
  if (vision) {
    vision_session_options_ = OrtSessionOptions::Create();
    vision_device_ = CreateSessionOptionsFromConfig(config_->model.vision.session_options.has_value() ? config_->model.vision.session_options.value() : config_->model.decoder.session_options, *vision_session_options_, true, /*disable_graph_capture=*/true);
    vision_session_ = CreateSession(ort_env, config_->model.vision.filename, vision_session_options_.get());
    // Graph bytes handed over with OgaConfigAddModelData need only outlive model creation, so a
    // video encoder supplied that way cannot wait for the first video request.
    if (const auto& video_filename = config_->model.vision.video_filename;
        !video_filename.empty() && !config_->memory_assets_only_ &&
        config_->model_data_spans_.count(video_filename) != 0) {
      GetVideoVisionSession();
    }
  }

  if (speech) {
    speech_session_options_ = OrtSessionOptions::Create();
    speech_device_ = CreateSessionOptionsFromConfig(config_->model.speech.session_options.has_value() ? config_->model.speech.session_options.value() : config_->model.decoder.session_options, *speech_session_options_, true, /*disable_graph_capture=*/true);
    speech_session_ = CreateSession(ort_env, config_->model.speech.filename, speech_session_options_.get());
  }

  embedding_session_options_ = OrtSessionOptions::Create();
  embedding_device_ = CreateSessionOptionsFromConfig(config_->model.embedding.session_options.has_value() ? config_->model.embedding.session_options.value() : config_->model.decoder.session_options, *embedding_session_options_, true, /*disable_graph_capture=*/true);
  // E.g. an embedding table tied to the decoder's LM head: one device copy for both sessions.
  AddSharedInitializers(config_->model.embedding.shared_initializers, *embedding_session_options_,
                        embedding_device_ ? *embedding_device_ : *p_device_);

  embedding_session_ = CreateSession(ort_env, config_->model.embedding.filename, embedding_session_options_.get());
  if (!config_->model.engram.filename.empty()) {
    engram_session_options_ = OrtSessionOptions::Create();
    CreateSessionOptionsFromConfig(
        config_->model.engram.session_options.has_value()
            ? config_->model.engram.session_options.value()
            : config_->model.decoder.session_options,
        *engram_session_options_, true, /*disable_graph_capture=*/true);
    engram_session_ = CreateSession(
        ort_env, config_->model.engram.filename, engram_session_options_.get());
  }
  decoder_session_ = CreateSession(ort_env, config_->model.decoder.filename, session_options_.get());

  const auto& audio_output = config_->model.audio_output;
  if (!audio_output.depthformer.filename.empty() || !audio_output.embedding.filename.empty()) {
    if (audio_output.depthformer.filename.empty() || audio_output.embedding.filename.empty()) {
      throw std::runtime_error("model.audio_output needs both depthformer.filename and embedding.filename.");
    }
    // With speech output these tokens hand the turn to the depthformer; as stop tokens they would end
    // it there instead, which is what a text-only export needs and this one must not have.
    for (const int token : {audio_output.audio_start_token_id, audio_output.text_end_token_id}) {
      if (std::find(config_->model.eos_token_id.begin(), config_->model.eos_token_id.end(), token) !=
          config_->model.eos_token_id.end()) {
        throw std::runtime_error("model.eos_token_id holds " + std::to_string(token) +
                                 ", which model.audio_output uses to start speech. Remove it from eos_token_id.");
      }
    }
    depthformer_session_options_ = OrtSessionOptions::Create();
    CreateSessionOptionsFromConfig(audio_output.depthformer.session_options.has_value() ? audio_output.depthformer.session_options.value() : config_->model.decoder.session_options, *depthformer_session_options_, true, /*disable_graph_capture=*/true);
    depthformer_session_ = CreateSession(ort_env, audio_output.depthformer.filename, depthformer_session_options_.get());
    audio_embedding_session_options_ = OrtSessionOptions::Create();
    CreateSessionOptionsFromConfig(audio_output.embedding.session_options.has_value() ? audio_output.embedding.session_options.value() : config_->model.decoder.session_options, *audio_embedding_session_options_, true, /*disable_graph_capture=*/true);
    audio_embedding_session_ = CreateSession(ort_env, audio_output.embedding.filename, audio_embedding_session_options_.get());
  }

  session_info_.Add(*decoder_session_);
  session_info_.Add(*embedding_session_);
  if (engram_session_) {
    session_info_.Add(*engram_session_);
  }
  if (speech) {
    session_info_.Add(*speech_session_);
  }
  if (vision) {
    session_info_.Add(*vision_session_);
  }
}

std::unique_ptr<State> MultiModalLanguageModel::CreateState(DeviceSpan<int32_t> sequence_lengths, const GeneratorParams& params) const {
  return std::make_unique<MultiModalPipelineState>(*this, sequence_lengths, params);
}

OrtSession& MultiModalLanguageModel::GetVideoVisionSession() const {
  std::call_once(video_vision_once_, [this] {
    if (!vision_session_options_ || config_->model.vision.video_filename.empty()) {
      throw std::runtime_error("model.vision.video_filename is not configured, so video input is unavailable.");
    }
    // CreateSession only appends to the model's shared-initializer bookkeeping; the session itself is
    // immutable once created, so a const model can build it lazily.
    auto* self = const_cast<MultiModalLanguageModel*>(this);
    self->video_vision_session_ = self->CreateSession(*ort_env_, config_->model.vision.video_filename, vision_session_options_.get());
  });
  return *video_vision_session_;
}

VisionState::VisionState(const MultiModalLanguageModel& model, const GeneratorParams& params)
    : State{params, model, model.vision_device_},
      model_{model} {}

void VisionState::SetExtraInputs(const std::vector<ExtraInput>& extra_inputs, const int64_t num_images, const int64_t num_image_tokens) {
  num_image_tokens_ = num_image_tokens;
  num_images_ = num_images;

  image_features_ = std::make_unique<MultiModalFeatures>(*this, MultiModalFeatures::Mode::Output,  // Optional model input
                                                         model_.config_->model.vision.outputs.image_features,
                                                         num_images_, num_image_tokens_);
  image_features_->Add();
  extra_inputs_.Add(extra_inputs, model_.vision_session_->GetInputNames());
}

DeviceSpan<float> VisionState::Run(int current_length, DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> next_indices) {
  if (model_.config_->model.vision.run_options.has_value()) {
    State::SetRunOptions(model_.config_->model.vision.run_options.value());
  }

  State::Run(*model_.vision_session_);
  return {};
}

DeviceSpan<float> NemotronOmniVisionState::Run(int current_length, DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> next_indices) {
  if (model_.config_->model.vision.run_options.has_value()) {
    State::SetRunOptions(model_.config_->model.vision.run_options.value());
  }

  const auto& vision_config = model_.config_->model.vision;
  auto find = [](const std::vector<const char*>& names, const std::string& wanted, const char* kind) {
    for (size_t i = 0; i < names.size(); ++i) {
      if (wanted == names[i]) return i;
    }
    throw std::runtime_error(std::string("NemotronOmniVisionState: vision ") + kind + " \"" + wanted + "\" is not bound.");
  };
  const size_t pixel_index = find(input_names_, vision_config.inputs.pixel_values, "input");
  const size_t features_index = find(output_names_, vision_config.outputs.image_features, "output");

  const auto pixel_info = inputs_[pixel_index]->GetTensorTypeAndShapeInfo();
  const auto pixel_shape = pixel_info->GetShape();  // [num_slices, channels, height, width]
  // A config overlay can point model.vision at a graph whose input is not pixels, such as a row
  // selection over features that were computed before this request. There is nothing to slice.
  if (pixel_shape.size() != 4) {
    State::Run(*model_.vision_session_);
    return {};
  }
  const int64_t num_slices = pixel_shape[0];
  const int64_t channels = pixel_shape[1];
  if (num_slices <= 0 || pixel_shape[2] <= 0 || pixel_shape[3] <= 0) {
    throw std::runtime_error("NemotronOmniVisionState: pixel_values has shape [" + std::to_string(num_slices) + ", " +
                             std::to_string(channels) + ", " + std::to_string(pixel_shape[2]) + ", " +
                             std::to_string(pixel_shape[3]) + "]; the slice count, height and width must be positive.");
  }

  // 3 channels are one RGB image; 6 are the two RGB frames of a video tubelet.
  OrtSession* session = model_.vision_session_.get();
  if (channels == 6) {
    if (vision_config.video_filename.empty()) {
      throw std::runtime_error("NemotronOmniVisionState: got video pixel_values but model.vision.video_filename is not set.");
    }
    session = &model_.GetVideoVisionSession();
  } else if (channels != 3) {
    throw std::runtime_error("NemotronOmniVisionState: pixel_values has " + std::to_string(channels) +
                             " channels; expected 3 (image) or 6 (video tubelet).");
  }

  // One slice fills the whole buffer, and an encoder with a symbolic batch dimension takes every
  // slice in one run (a video encoder that pairs consecutive frames itself): run it as it stands.
  if (num_slices == 1 || !DeclaresUnitBatch(*session, vision_config.inputs.pixel_values)) {
    State::Run(*session);
    return {};
  }

  const auto features_info = outputs_[features_index]->GetTensorTypeAndShapeInfo();
  const auto features_shape = features_info->GetShape();  // [total_tokens, hidden]
  if (features_shape.empty() || features_shape.back() <= 0) {
    throw std::runtime_error("NemotronOmniVisionState: the image_features buffer has no positive hidden size (rank " +
                             std::to_string(features_shape.size()) + ").");
  }
  const int64_t hidden_size = features_shape.back();
  const int64_t total_tokens = static_cast<int64_t>(features_info->GetElementCount()) / hidden_size;
  if (total_tokens <= 0) {
    throw std::runtime_error("NemotronOmniVisionState: the image_features buffer holds no image token, but pixel_values has " +
                             std::to_string(num_slices) + " slices.");
  }
  if (total_tokens % num_slices != 0) {
    throw std::runtime_error("NemotronOmniVisionState: " + std::to_string(total_tokens) + " image tokens cannot be split over " +
                             std::to_string(num_slices) + " equally sized slices.");
  }
  const int64_t tokens_per_slice = total_tokens / num_slices;

  OrtValue* pixel_batch = inputs_[pixel_index];
  OrtValue* feature_batch = outputs_[features_index];

  const auto pixel_type = pixel_info->GetElementType();
  const size_t pixel_slice_bytes = static_cast<size_t>(pixel_shape[1] * pixel_shape[2] * pixel_shape[3]) * Ort::SizeOf(pixel_type);
  const size_t feature_slice_bytes = static_cast<size_t>(tokens_per_slice * hidden_size) * Ort::SizeOf(features_info->GetElementType());
  auto features_bytes = ByteWrapTensor(*p_session_device_, *feature_batch);

  // pixel_values is the caller's tensor and may sit in device memory, which the host cannot read.
  // Where a tensor can be bound at a byte offset from the batch's address (host memory, and the
  // devices that say so), each slice is a view into the batch that keeps its memory info, so the
  // session is handed the slice the same way it is handed the whole batch above and nothing is
  // copied. Elsewhere that address is a buffer handle, and an offset from it names no memory: the
  // device copies each slice into a tensor of its own instead.
  DeviceInterface& pixel_device = DeviceForTensor(*pixel_batch, *p_session_device_);
  const bool view_slices = pixel_device.SupportsOffsetTensorViews();
  DeviceSpan<uint8_t> pixel_bytes;
  if (!view_slices) {
    pixel_bytes = ByteWrapTensor(pixel_device, *pixel_batch);
  }
  const std::vector<int64_t> slice_shape{1, pixel_shape[1], pixel_shape[2], pixel_shape[3]};

  // Each run binds one slice's tensors, which die with their loop iteration.
  const OrtValuePointerRestore restore_pixels{inputs_, pixel_index, pixel_batch};
  const OrtValuePointerRestore restore_features{outputs_, features_index, feature_batch};

  for (int64_t slice = 0; slice < num_slices; ++slice) {
    const size_t pixel_offset = static_cast<size_t>(slice) * pixel_slice_bytes;
    std::unique_ptr<OrtValue> slice_pixels;
    if (view_slices) {
      auto* pixel_data = static_cast<uint8_t*>(pixel_batch->GetTensorMutableRawData());
      slice_pixels = OrtValue::CreateTensor(pixel_batch->GetTensorMemoryInfo(), pixel_data + pixel_offset,
                                            pixel_slice_bytes, slice_shape, pixel_type);
    } else {
      slice_pixels = OrtValue::CreateTensor(pixel_device.GetAllocator(), slice_shape, pixel_type);
      ByteWrapTensor(pixel_device, *slice_pixels).CopyFrom(pixel_bytes.subspan(pixel_offset, pixel_slice_bytes));
    }
    auto slice_features = OrtValue::CreateTensor(p_session_device_->GetAllocator(),
                                                 std::vector<int64_t>{tokens_per_slice, hidden_size}, features_info->GetElementType());

    inputs_[pixel_index] = slice_pixels.get();
    outputs_[features_index] = slice_features.get();
    State::Run(*session);
    features_bytes.subspan(static_cast<size_t>(slice) * feature_slice_bytes, feature_slice_bytes)
        .CopyFrom(ByteWrapTensor(*p_session_device_, *slice_features));
  }
  return {};
}

std::unique_ptr<VisionState> CreateVisionState(const MultiModalLanguageModel& model, const GeneratorParams& params) {
  if (model.config_->model.type == "nemotron_h_omni") {
    return std::make_unique<NemotronOmniVisionState>(model, params);
  }
  if (ModelType::IsQwenVLFamily(model.config_->model.type)) {
    return std::make_unique<QwenVisionState>(model, params);
  }
  if (model.config_->model.type == "gemma4") {
    return std::make_unique<Gemma4VisionState>(model, params);
  }
  if (ModelType::IsPixtralFamily(model.config_->model.type)) {
    return std::make_unique<PixtralVisionState>(model, params);
  }
  if (model.config_->model.type == "lfm3_vl") {
    return std::make_unique<Lfm3VlVisionState>(model, params);
  }
  return std::make_unique<VisionState>(model, params);
}

SpeechState::SpeechState(const MultiModalLanguageModel& model, const GeneratorParams& params)
    : State{params, model, model.speech_device_},
      model_{model} {}

void SpeechState::SetExtraInputs(const std::vector<ExtraInput>& extra_inputs, const int64_t num_audio_tokens) {
  num_audio_tokens_ = num_audio_tokens;

  // Allocate 3D [batch, num_audio_tokens, hidden_size] matching the speech ONNX model's
  // output rank. Will be reshaped to 2D before passing to the embedding model.
  audio_features_ = std::make_unique<MultiModalFeatures>(*this, MultiModalFeatures::Mode::Output,
                                                         model_.config_->model.speech.outputs.audio_features,
                                                         params_->BatchBeamSize(), num_audio_tokens_);
  audio_features_->Add();
  extra_inputs_.Add(extra_inputs, model_.speech_session_->GetInputNames());
}

DeviceSpan<float> SpeechState::Run(int current_length, DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> next_indices) {
  if (model_.config_->model.speech.run_options.has_value()) {
    State::SetRunOptions(model_.config_->model.speech.run_options.value());
  }
  State::Run(*model_.speech_session_);
  return {};
}

void Lfm2AudioSpeechState::SetExtraInputs(const std::vector<ExtraInput>& extra_inputs, const int64_t num_audio_tokens) {
  // The feature buffer is one sequence wide, so beams would fail as a shape mismatch inside the
  // encoder. The reference decodes greedily.
  if (params_->search.num_beams > 1) {
    throw std::runtime_error("Lfm2AudioSpeechState: beam search is not supported for lfm2_audio; got num_beams " +
                             std::to_string(params_->search.num_beams) + ". Set num_beams to 1.");
  }

  SpeechState::SetExtraInputs(extra_inputs, num_audio_tokens);

  // audio_sizes holds the decoder tokens each clip contributes; its sum is num_audio_tokens.
  tokens_per_clip_.clear();
  for (const auto& input : extra_inputs) {
    if (input.name == model_.config_->model.speech.inputs.audio_sizes) {
      const auto info = input.tensor->ort_tensor_->GetTensorTypeAndShapeInfo();
      const int64_t* sizes = input.tensor->ort_tensor_->GetTensorData<int64_t>();
      tokens_per_clip_.assign(sizes, sizes + info->GetElementCount());
      break;
    }
  }
}

Lfm2AudioSpeechState::SpeechBindings Lfm2AudioSpeechState::ResolveBindings() const {
  SpeechBindings bindings;
  bindings.mel_index = FindInput(model_.config_->model.speech.inputs.audio_embeds);
  bindings.lengths_index = FindInput(model_.config_->model.speech.inputs.audio_lengths);
  bindings.features_index = FindOutput(model_.config_->model.speech.outputs.audio_features);

  const auto mel_info = inputs_[bindings.mel_index]->GetTensorTypeAndShapeInfo();
  const auto mel_shape = mel_info->GetShape();  // [num_clips, longest_clip, num_mels]
  if (mel_shape.size() != 3) {
    throw std::runtime_error("Lfm2AudioSpeechState: expected a 3D [num_clips, num_frames, num_mels] mel tensor, got rank " +
                             std::to_string(mel_shape.size()) + ".");
  }
  bindings.num_clips = mel_shape[0];
  bindings.longest_clip = mel_shape[1];
  bindings.num_mels = mel_shape[2];
  bindings.mel_type = mel_info->GetElementType();

  if (bindings.num_clips != static_cast<int64_t>(tokens_per_clip_.size())) {
    throw std::runtime_error("Lfm2AudioSpeechState: the mel tensor holds " + std::to_string(bindings.num_clips) +
                             " clips but audio_sizes has " + std::to_string(tokens_per_clip_.size()) + " entries.");
  }
  const auto lengths_info = inputs_[bindings.lengths_index]->GetTensorTypeAndShapeInfo();
  if (static_cast<int64_t>(lengths_info->GetElementCount()) != bindings.num_clips) {
    throw std::runtime_error("Lfm2AudioSpeechState: the mel tensor holds " + std::to_string(bindings.num_clips) +
                             " clips but " + model_.config_->model.speech.inputs.audio_lengths + " has " +
                             std::to_string(lengths_info->GetElementCount()) + " entries.");
  }

  const auto features_info = outputs_[bindings.features_index]->GetTensorTypeAndShapeInfo();
  const auto features_shape = features_info->GetShape();  // [1, num_audio_tokens, hidden_size]
  bindings.features_type = features_info->GetElementType();
  bindings.hidden_size = features_shape.back();
  return bindings;
}

std::unique_ptr<OrtValue> Lfm2AudioSpeechState::RunClip(const SpeechBindings& bindings, int64_t index,
                                                        int64_t num_frames) {
  const size_t mel_element_size = Ort::SizeOf(bindings.mel_type);
  const size_t clip_stride = static_cast<size_t>(bindings.longest_clip * bindings.num_mels) * mel_element_size;
  const auto* mel_data = static_cast<const uint8_t*>(inputs_[bindings.mel_index]->GetTensorRawData());

  auto clip_mel = OrtValue::CreateTensor(Ort::Allocator::GetWithDefaultOptions(),
                                         std::vector<int64_t>{1, num_frames, bindings.num_mels}, bindings.mel_type);
  std::memcpy(clip_mel->GetTensorMutableRawData(), mel_data + static_cast<size_t>(index) * clip_stride,
              static_cast<size_t>(num_frames * bindings.num_mels) * mel_element_size);

  auto clip_length = OrtValue::CreateTensor<int64_t>(Ort::Allocator::GetWithDefaultOptions(), std::vector<int64_t>{1});
  clip_length->GetTensorMutableData<int64_t>()[0] = num_frames;

  auto clip_features = OrtValue::CreateTensor(
      p_session_device_->GetAllocator(),
      std::vector<int64_t>{1, tokens_per_clip_[static_cast<size_t>(index)], bindings.hidden_size},
      bindings.features_type);

  OrtValue* mel_batch = inputs_[bindings.mel_index];
  OrtValue* lengths = inputs_[bindings.lengths_index];
  OrtValue* features = outputs_[bindings.features_index];
  inputs_[bindings.mel_index] = clip_mel.get();
  inputs_[bindings.lengths_index] = clip_length.get();
  outputs_[bindings.features_index] = clip_features.get();
  State::Run(*model_.speech_session_);
  inputs_[bindings.mel_index] = mel_batch;
  inputs_[bindings.lengths_index] = lengths;
  outputs_[bindings.features_index] = features;

  return clip_features;
}

DeviceSpan<float> Lfm2AudioSpeechState::Run(int current_length, DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> next_indices) {
  if (model_.config_->model.speech.run_options.has_value()) {
    State::SetRunOptions(model_.config_->model.speech.run_options.value());
  }
  // A single clip fills the whole mel tensor and the whole feature buffer; run it as it stands.
  if (tokens_per_clip_.size() <= 1) {
    State::Run(*model_.speech_session_);
    return {};
  }

  const SpeechBindings bindings = ResolveBindings();
  const int64_t* frames_per_clip = inputs_[bindings.lengths_index]->GetTensorData<int64_t>();
  auto features_bytes = ByteWrapTensor(*p_session_device_, *outputs_[bindings.features_index]);
  const size_t feature_row_bytes = static_cast<size_t>(bindings.hidden_size) * Ort::SizeOf(bindings.features_type);
  size_t destination = 0;

  // The published encoder export is traced for one clip (its subsampling mask cannot broadcast over
  // a batch), so run it once per clip on that clip's own frames — which also keeps the padding out
  // of the encoder entirely — and concatenate the results in clip order.
  for (int64_t clip = 0; clip < bindings.num_clips; ++clip) {
    const int64_t num_frames = frames_per_clip[clip];
    if (num_frames <= 0 || num_frames > bindings.longest_clip) {
      throw std::runtime_error("Lfm2AudioSpeechState: clip " + std::to_string(clip) + " reports " +
                               std::to_string(num_frames) + " mel frames, outside the 1.." +
                               std::to_string(bindings.longest_clip) + " the mel tensor holds.");
    }

    auto clip_features = RunClip(bindings, clip, num_frames);
    const size_t clip_bytes = static_cast<size_t>(tokens_per_clip_[static_cast<size_t>(clip)]) * feature_row_bytes;
    features_bytes.subspan(destination, clip_bytes).CopyFrom(ByteWrapTensor(*p_session_device_, *clip_features));
    destination += clip_bytes;
  }
  return {};
}

size_t Lfm2AudioSpeechState::FindInput(const std::string& name) const {
  for (size_t i = 0; i < input_names_.size(); ++i) {
    if (name == input_names_[i]) return i;
  }
  throw std::runtime_error("Lfm2AudioSpeechState: speech input \"" + name + "\" is not bound.");
}

size_t Lfm2AudioSpeechState::FindOutput(const std::string& name) const {
  for (size_t i = 0; i < output_names_.size(); ++i) {
    if (name == output_names_[i]) return i;
  }
  throw std::runtime_error("Lfm2AudioSpeechState: speech output \"" + name + "\" is not bound.");
}

std::unique_ptr<SpeechState> CreateSpeechState(const MultiModalLanguageModel& model, const GeneratorParams& params) {
  if (model.config_->model.type == "lfm2_audio") {
    return std::make_unique<Lfm2AudioSpeechState>(model, params);
  }
  if (model.config_->model.type == "lfm3_audio") {
    return std::make_unique<Lfm3AudioSpeechState>(model, params);
  }
  return std::make_unique<SpeechState>(model, params);
}

EmbeddingState::EmbeddingState(const MultiModalLanguageModel& model, const GeneratorParams& params)
    : State{params, model, model.embedding_device_},
      model_{model} {
  input_ids_.Add();
  inputs_embeds_.Add();

  // Gemma4: embedding model produces per_layer_inputs alongside inputs_embeds
  if (!model_.config_->model.embedding.outputs.per_layer_inputs.empty()) {
    auto shape = model_.session_info_.GetOutputShape(model_.config_->model.embedding.outputs.per_layer_inputs);
    int64_t per_layer_dim = shape.size() >= 3 ? shape.back() : 0;
    int64_t per_layer_count = shape.size() >= 4 ? shape[shape.size() - 2] : 0;
    per_layer_inputs_ = std::make_unique<Embeddings>(*this, Embeddings::Mode::Output,
                                                     model_.config_->model.embedding.outputs.per_layer_inputs,
                                                     per_layer_dim, per_layer_count);
    per_layer_inputs_->Add();
  }
}

void EmbeddingState::SetExtraInputs(const int64_t num_images, const int64_t num_image_tokens, const int64_t num_audio_tokens) {
  num_image_tokens_ = num_image_tokens;
  num_audio_tokens_ = num_audio_tokens;

  if (model_.vision_session_) {
    image_features_ = std::make_unique<MultiModalFeatures>(*this, MultiModalFeatures::Mode::Input,  // Optional model input
                                                           model_.config_->model.embedding.inputs.image_features,
                                                           num_images, num_image_tokens_);
    image_features_->Add();
  } else if (model_.session_info_.HasInput(model_.config_->model.embedding.inputs.image_features)) {
    image_features_ = std::make_unique<MultiModalFeatures>(*this, MultiModalFeatures::Mode::Input,
                                                           model_.config_->model.embedding.inputs.image_features,
                                                           num_images > 0 ? num_images : -1, 0);
    image_features_->Add();
    image_features_->AllocateEmptyFeatures();
  }
  if (model_.speech_session_) {
    audio_features_ = std::make_unique<MultiModalFeatures>(*this, MultiModalFeatures::Mode::Input,  // Optional model input
                                                           model_.config_->model.embedding.inputs.audio_features,
                                                           -1, num_audio_tokens_);
    audio_features_->Add();
  } else if (model_.session_info_.HasInput(model_.config_->model.embedding.inputs.audio_features)) {
    // No speech session, but embedding model requires audio_features — provide empty tensor with shape (0, hidden_size)
    audio_features_ = std::make_unique<MultiModalFeatures>(*this, MultiModalFeatures::Mode::Input,
                                                           model_.config_->model.embedding.inputs.audio_features,
                                                           -1, 0);
    audio_features_->Add();
    // Pre-allocate an empty tensor since there's no speech session to provide one via ReuseFeaturesBuffer
    audio_features_->AllocateEmptyFeatures();
  }
}

void EmbeddingState::UpdateInputsOutputs(DeviceSpan<int32_t>& next_tokens, bool is_prompt) {
  input_ids_.Update(next_tokens);
  if (image_features_) image_features_->Update(is_prompt);
  if (audio_features_) audio_features_->Update(is_prompt);
}

DeviceSpan<float> EmbeddingState::Run(int current_length, DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> next_indices) {
  if (model_.config_->model.embedding.run_options.has_value()) {
    State::SetRunOptions(model_.config_->model.embedding.run_options.value());
  }
  // The run rewrites the host mirrors, which the last uploads may still be reading.
  inputs_embeds_.WaitForUpload();
  if (per_layer_inputs_) per_layer_inputs_->WaitForUpload();
  State::Run(*model_.embedding_session_);

  // No-ops unless the decoder's buffers are on a device this session cannot write; then the
  // outputs went to those buffers' host mirrors, which must be uploaded.
  inputs_embeds_.CopyToConsumer();
  if (per_layer_inputs_) per_layer_inputs_->CopyToConsumer();

  return {};
}

DecoderState::DecoderState(const MultiModalLanguageModel& model, DeviceSpan<int32_t> sequence_lengths, const GeneratorParams& params)
    : State{params, model},
      model_{model},
      position_inputs_{model_.p_device_inputs_->CreatePositionInputs(*this, sequence_lengths, model_.config_->model.decoder.inputs.attention_mask)},
      kv_cache_{model_.p_device_kvcache_->CreateKeyValueCache(*this)},
      recurrent_state_{CreateRecurrentState(*this, /*graph_capture_variants_supported=*/true)},
      ple_state_{CreatePleState(*this)},
      indexer_cache_{CreateIndexerCache(*this)} {
  inputs_embeds_.Add();
  if (!model_.config_->model.engram.filename.empty()) {
    const auto engram_input_shape = model_.session_info_.GetInputShape(
        model_.config_->model.decoder.inputs.engram_embeddings);
    if (engram_input_shape.empty() || engram_input_shape.back() <= 0) {
      throw std::runtime_error("Decoder Engram input must have a static width");
    }
    engram_embeddings_ = std::make_unique<Embeddings>(
        *this, Embeddings::Mode::Input,
        model_.config_->model.decoder.inputs.engram_embeddings,
        engram_input_shape.back());
    engram_embeddings_->Add();
  }

  // Gemma4: decoder accepts per_layer_inputs from the embedding model
  if (!model_.config_->model.decoder.inputs.per_layer_inputs.empty()) {
    auto shape = model_.session_info_.GetInputShape(model_.config_->model.decoder.inputs.per_layer_inputs);
    int64_t per_layer_dim = shape.size() >= 3 ? shape.back() : 0;
    int64_t per_layer_count = shape.size() >= 4 ? shape[shape.size() - 2] : 0;
    per_layer_inputs_ = std::make_unique<Embeddings>(*this, Embeddings::Mode::Input,
                                                     model_.config_->model.decoder.inputs.per_layer_inputs,
                                                     per_layer_dim, per_layer_count);
    per_layer_inputs_->Add();
  }

  // Some multimodal decoders (e.g., Gemma4) require input_ids alongside inputs_embeds.
  // Use a decoder-only SessionInfo to avoid false positives: the combined session_info_
  // includes embedding session inputs (which always has input_ids), causing this check
  // to incorrectly fire for models like mistral3 whose decoder has no input_ids input.
  {
    SessionInfo decoder_only_info;
    decoder_only_info.Add(*model_.decoder_session_);
    if (decoder_only_info.HasInput(model_.config_->model.decoder.inputs.input_ids)) {
      decoder_input_ids_ = std::make_unique<DefaultInputIDs>(*this);
      decoder_input_ids_->Add();
    }
  }

  position_inputs_->Add();
  logits_.Add();
  if (kv_cache_)
    kv_cache_->Add();
  if (recurrent_state_)
    recurrent_state_->Add();
  if (ple_state_)
    ple_state_->Add();
  if (indexer_cache_)
    indexer_cache_->Add();
  if (!model_.config_->model.decoder.outputs.hidden_states.empty()) {
    hidden_states_output_ = std::make_unique<HiddenStatesOutputs>(*this);
    hidden_states_output_->Add();
  }
}

DeviceSpan<float> DecoderState::Run(int current_length, DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> next_indices) {
  if (model_.config_->model.decoder.run_options.has_value()) {
    State::SetRunOptions(model_.config_->model.decoder.run_options.value());
  }

  const int seq_len = static_cast<int>(inputs_embeds_.GetShape()[1]);
  if (hidden_states_output_)
    hidden_states_output_->Update(seq_len);
  const bool graph_capture_this_run = params_->use_graph_capture && seq_len == 1 &&
                                      (!indexer_cache_ || !indexer_cache_->UsesHostSequenceLength());
  int graph_capture_variant = recurrent_state_ ? recurrent_state_->GraphCaptureVariant() : 0;
  if (ple_state_) {
    const int ple_graph_capture_variant = ple_state_->GraphCaptureVariant();
    if (recurrent_state_ && recurrent_state_->UsesGraphCaptureDoubleBuffer() &&
        graph_capture_variant != ple_graph_capture_variant)
      throw std::runtime_error("PLE and recurrent state graph-capture buffer variants are out of sync");
    graph_capture_variant = ple_graph_capture_variant;
  }

  if (recurrent_state_ && recurrent_state_->StateUpdateCaptureEnabled())
    graph_capture_variant += 2;
  const int graph_id = graph_capture_this_run && recurrent_state_ ? GraphIdForLength(seq_len, graph_capture_variant) : -1;
  if (graph_id > 0 && recurrent_state_ && recurrent_state_->ShouldFixUpGraphCapture(graph_id)) {
    recurrent_state_->SaveForGraphCapture();
    State::Run(*model_.decoder_session_, true, seq_len, graph_capture_variant);
    recurrent_state_->RestoreAfterGraphCapture(graph_id);
  }
  State::Run(*model_.decoder_session_, graph_capture_this_run, seq_len, graph_capture_variant);
  if (kv_cache_) kv_cache_->OnRunComplete();
  if (recurrent_state_) recurrent_state_->SetForwardLength(seq_len);
  if (ple_state_) ple_state_->SetForwardLength(seq_len);
  return logits_.Get();
}

bool DecoderState::SupportsPrefillChunking(bool has_multimodal_content) const {
  // Chunking slices the pre-computed embeddings along the sequence dimension, which is only
  // contiguous for a single sequence. Continuous decoding of position ids/attention mask in
  // DefaultPositionInputs is likewise restricted to a batch-beam size of one.
  if (params_->BatchBeamSize() != 1)
    return false;

  // DefaultPositionInputs produces position ids sequentially, so chunking is always safe.
  if (dynamic_cast<const DefaultPositionInputs*>(position_inputs_.get()) != nullptr)
    return true;

  // Qwen-VL's 3D mRoPE position ids diverge from sequential positions only when vision/audio
  // content shifts the rope deltas. A text-only prompt reduces to sequential positions, so
  // chunking is safe; with multimodal content the ids must be produced in a single full pass.
  if (dynamic_cast<const Qwen2VLPositionInputs*>(position_inputs_.get()) != nullptr)
    return !has_multimodal_content;

  // Any other position-input type (e.g. WindowedPositionInputs) keeps the conservative
  // single-pass prefill behavior.
  return false;
}

void DecoderState::PrepareEmbeddingsForPrefill(size_t new_length) {
  // Allocate the embeddings buffers for the whole prompt. The embedding model writes into these
  // buffers in one run; the decoder then consumes them chunk by chunk.
  inputs_embeds_.UpdateSequenceLength(new_length);
  if (per_layer_inputs_) per_layer_inputs_->UpdateSequenceLength(new_length);
}

DeviceSpan<float> DecoderState::RunPrefillWithChunking(int current_length, DeviceSpan<int32_t>& next_tokens,
                                                       DeviceSpan<int32_t> next_indices, size_t chunk_size,
                                                       EngramState* engram_state) {
  if (model_.config_->model.decoder.run_options.has_value()) {
    State::SetRunOptions(model_.config_->model.decoder.run_options.value());
  }

  const size_t num_tokens = next_tokens.size();
  size_t processed_tokens = 0;
  int length = current_length - static_cast<int>(num_tokens);
  std::future<void> next_engram;

  while (processed_tokens < num_tokens) {
    const size_t current_chunk_size = std::min(chunk_size, num_tokens - processed_tokens);
    auto chunk_tokens = next_tokens.subspan(processed_tokens, current_chunk_size);
    length += static_cast<int>(current_chunk_size);

    if (next_engram.valid()) {
      next_engram.get();
    } else if (engram_state) {
      engram_state->UpdateInputsOutputs(chunk_tokens);
      engram_state->Run(length, chunk_tokens, next_indices);
    }

    if (decoder_input_ids_) decoder_input_ids_->Update(chunk_tokens);
    position_inputs_->Update(chunk_tokens, length, static_cast<int>(current_chunk_size));
    const size_t next_kv_width = ResolveKeyValueCacheSlotWidth(
        model_.config_->model.decoder, /*is_prefill=*/true, current_chunk_size);
    kv_cache_->Prepare(next_indices, length, next_kv_width);
    if (recurrent_state_)
      recurrent_state_->Update();
    if (ple_state_)
      ple_state_->Update();
    if (indexer_cache_)
      indexer_cache_->Update(next_indices, length, static_cast<int>(current_chunk_size));
    logits_.Update(chunk_tokens, current_chunk_size);
    if (hidden_states_output_)
      hidden_states_output_->Update(static_cast<int>(current_chunk_size));
    if (engram_state) {
      engram_embeddings_->UpdateSequenceLength(current_chunk_size);
      engram_state->CopyEmbeddingsTo(*engram_embeddings_);
    }

    // Feed only this chunk's slice of the pre-computed embeddings to the decoder.
    inputs_embeds_.UseChunkView(processed_tokens, current_chunk_size);
    if (per_layer_inputs_) per_layer_inputs_->UseChunkView(processed_tokens, current_chunk_size);

    const size_t next_offset = processed_tokens + current_chunk_size;
    if (engram_state && next_offset < num_tokens) {
      const size_t next_chunk_size = std::min(chunk_size, num_tokens - next_offset);
      auto next_chunk_tokens = next_tokens.subspan(next_offset, next_chunk_size);
      const int next_length = length + static_cast<int>(next_chunk_size);
      next_engram = std::async(
          std::launch::async,
          [engram_state, next_chunk_tokens, next_indices, next_length]() mutable {
            engram_state->UpdateInputsOutputs(next_chunk_tokens);
            engram_state->Run(next_length, next_chunk_tokens, next_indices);
          });
    }

    // Graph capture is disabled during prefill chunking.
    State::Run(*model_.decoder_session_, /*graph_capture_this_run=*/false);
    if (kv_cache_) kv_cache_->OnRunComplete();

    processed_tokens += current_chunk_size;
  }

  inputs_embeds_.RestoreFullView();
  if (per_layer_inputs_) per_layer_inputs_->RestoreFullView();

  // Logits of the last chunk contain the logits for the last prompt token.
  return logits_.Get();
}

void DecoderState::ValidateRewindTo(size_t index) const {
  if (indexer_cache_) indexer_cache_->ValidateRewindTo(index);
  if (recurrent_state_) recurrent_state_->ValidateRewindTo(index);
  if (ple_state_) ple_state_->ValidateRewindTo(index);
}

void DecoderState::RewindTo(size_t index) {
  ValidateRewindTo(index);
  position_inputs_->RewindTo(index);
  if (kv_cache_)
    kv_cache_->RewindTo(index);
  if (recurrent_state_)
    recurrent_state_->RewindTo(index);
  if (ple_state_)
    ple_state_->RewindTo(index);
  if (indexer_cache_)
    indexer_cache_->RewindTo(index);
}

void DecoderState::SnapshotState(size_t position) {
  if (recurrent_state_)
    recurrent_state_->Snapshot(position);
  if (ple_state_)
    ple_state_->Snapshot(position);
  if (indexer_cache_)
    indexer_cache_->Snapshot(position);
}

bool DecoderState::HasCroppableRecurrentState() const {
  return recurrent_state_ && recurrent_state_->IsWindowed() &&
         !ple_state_ &&
         (!indexer_cache_ || indexer_cache_->HasStateUpdates());
}

int64_t DecoderState::RecurrentStateWindow() const {
  return recurrent_state_ ? recurrent_state_->StateWindow() : 1;
}

void DecoderState::ValidateCropToAccepted(size_t new_length, size_t recurrent_position) const {
  (void)new_length;
  if (recurrent_state_) recurrent_state_->ValidateCropPosition(recurrent_position);
  if (ple_state_) ple_state_->ValidateCropPosition(recurrent_position);
  if (indexer_cache_) indexer_cache_->ValidateAcceptedPrefix(recurrent_position + 1);
}

void DecoderState::CropToAccepted(size_t new_length, size_t recurrent_position) {
  ValidateCropToAccepted(new_length, recurrent_position);
  position_inputs_->RewindTo(new_length);
  if (kv_cache_)
    kv_cache_->RewindTo(new_length);
  if (recurrent_state_)
    recurrent_state_->CropToPosition(recurrent_position);
  if (ple_state_)
    ple_state_->CropToPosition(recurrent_position);
  if (indexer_cache_)
    indexer_cache_->CommitAcceptedPrefix(recurrent_position + 1);
}

void DecoderState::UpdateInputsOutputs(DeviceSpan<int32_t>& next_tokens, int total_length,
                                       DeviceSpan<int32_t> beam_indices, bool is_prefill) {
  int batch_size = static_cast<int>(inputs_embeds_.GetShape()[0]);
  size_t new_length = next_tokens.size() / batch_size;
  if (decoder_input_ids_) decoder_input_ids_->Update(next_tokens);
  position_inputs_->Update(next_tokens, total_length, static_cast<int>(new_length));
  if (kv_cache_) {
    const size_t next_kv_width = ResolveKeyValueCacheSlotWidth(
        model_.config_->model.decoder, is_prefill, new_length);
    kv_cache_->Prepare(beam_indices, total_length, next_kv_width);
  }
  if (recurrent_state_)
    recurrent_state_->Update();
  if (ple_state_)
    ple_state_->Update();
  if (indexer_cache_)
    indexer_cache_->Update(beam_indices, total_length, static_cast<int>(new_length));
  logits_.Update(next_tokens, new_length);
  inputs_embeds_.UpdateSequenceLength(new_length);
  if (engram_embeddings_) engram_embeddings_->UpdateSequenceLength(new_length);
  if (per_layer_inputs_) per_layer_inputs_->UpdateSequenceLength(new_length);
}

// Overload for pipeline to call
void DecoderState::UpdateInputsOutputs(DeviceSpan<int32_t>& next_tokens, int total_length,
                                       DeviceSpan<int32_t> beam_indices, size_t new_length,
                                       bool is_prefill) {
  if (decoder_input_ids_) decoder_input_ids_->Update(next_tokens);
  if (kv_cache_) {
    const size_t next_kv_width = ResolveKeyValueCacheSlotWidth(
        model_.config_->model.decoder, is_prefill, new_length);
    kv_cache_->Prepare(beam_indices, total_length, next_kv_width);
  }
  if (recurrent_state_)
    recurrent_state_->Update();
  if (ple_state_)
    ple_state_->Update();
  if (indexer_cache_)
    indexer_cache_->Update(beam_indices, total_length, static_cast<int>(new_length));
  logits_.Update(next_tokens, new_length);
  inputs_embeds_.UpdateSequenceLength(new_length);
  if (engram_embeddings_) engram_embeddings_->UpdateSequenceLength(new_length);
  if (per_layer_inputs_) per_layer_inputs_->UpdateSequenceLength(new_length);
}

MultiModalPipelineState::MultiModalPipelineState(const MultiModalLanguageModel& model, DeviceSpan<int32_t> sequence_lengths, const GeneratorParams& params)
    : State{params, model},
      model_{model},
      adapters_{std::make_shared<Adapters>(&model_)} {
  if (model_.config_->model.type == "llava" && params.search.num_beams > 1) {
    throw std::runtime_error("llava does not support beam search (num_beams > 1); got num_beams " +
                             std::to_string(params.search.num_beams) + ".");
  }
  if (model_.vision_session_) {
    vision_state_ = CreateVisionState(model_, params);
  }
  if (model_.speech_session_) {
    speech_state_ = CreateSpeechState(model_, params);
  }
  embedding_state_ = std::make_unique<EmbeddingState>(model, params);
  if (model_.engram_session_) {
    engram_state_ = std::make_unique<EngramState>(model, *model.engram_session_, params);
  }
  decoder_state_ = std::make_unique<DecoderState>(model_, sequence_lengths, params);
  if (model_.depthformer_session_) {
    audio_output_ = std::make_unique<Lfm2AudioOutput>(model_, params);
  }

  if (vision_state_ != nullptr && model_.config_->model.vision.adapter_filename.has_value() && num_image_tokens_ > 0) {
    const auto lora_adapter = (model_.config_->config_path / fs::path(*model_.config_->model.vision.adapter_filename)).string();
    adapters_->LoadAdapter(lora_adapter.c_str(), vision_adapter_name_);
    decoder_state_->SetActiveAdapter(adapters_.get(), vision_adapter_name_);
  } else if (speech_state_ != nullptr && model_.config_->model.speech.adapter_filename.has_value() && num_audio_tokens_ > 0) {
    const auto lora_adapter = (model_.config_->config_path / fs::path(*model_.config_->model.speech.adapter_filename)).string();
    adapters_->LoadAdapter(lora_adapter.c_str(), speech_adapter_name_);
    decoder_state_->SetActiveAdapter(adapters_.get(), speech_adapter_name_);
  }
}

void MultiModalPipelineState::SetExtraInputs(const std::vector<ExtraInput>& extra_inputs) {
  num_image_tokens_ = GetNumImageTokens(extra_inputs);
  num_audio_tokens_ = GetNumAudioTokens(extra_inputs, model_.config_->model.speech.inputs.audio_sizes);
  num_images_ = GetImageFeatureBatchSize(extra_inputs, model_.config_->model.vision.inputs.pixel_values);

  if (model_.vision_session_) {
    vision_state_->SetExtraInputs(extra_inputs, num_images_, num_image_tokens_);
  }
  if (model_.speech_session_) {
    speech_state_->SetExtraInputs(extra_inputs, num_audio_tokens_);
  }
  embedding_state_->SetExtraInputs(num_images_, num_image_tokens_, num_audio_tokens_);
  // Set the grid tensors for Qwen2-VL if present
  if (auto* qwen_pos_inputs = dynamic_cast<Qwen2VLPositionInputs*>(decoder_state_->position_inputs_.get())) {
    std::shared_ptr<Tensor> img_grid, vid_grid, sec_grid;

    for (const auto& input : extra_inputs) {
      if (input.name == Config::Defaults::ImageGridThwName) {
        img_grid = input.tensor;
      } else if (input.name == "video_grid_thw") {
        vid_grid = input.tensor;
      } else if (input.name == "second_per_grid_ts") {
        sec_grid = input.tensor;
      }
    }

    if (img_grid || vid_grid) {
      qwen_pos_inputs->SetGridTensors(img_grid, vid_grid, sec_grid);
    }
  }
}

void MultiModalPipelineState::SetActiveAdapter(Adapters* adapters, const std::string& adapter_name) {
  decoder_state_->SetActiveAdapter(adapters, adapter_name);
}

DeviceSpan<float> MultiModalPipelineState::Run(int current_length, DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> next_indices) {
  // Pipeline state defines the pipeline of the execution of the models
  // Prompt stage:
  //   - pixel_values, [image_attention_mask], image_sizes -> |vision_model| -> image_features
  //   - audio_embeds, audio_sizes, audio_projection_mode -> |audio_model| -> audio_features
  //   - input_ids, image_features, audio_features -> |embeddings_model| -> inputs_embeds
  //   - inputs_embeds -> |decoder_model| -> logits
  // Generation stage:
  //   - input_ids, image_features, audio_features -> |embeddings_model| -> inputs_embeds
  //   - inputs_embeds -> |decoder_model| -> logits

  // A frame sampled for logits the generator discards would have no placeholder in the sequence.
  const bool sample_audio = !std::exchange(discard_next_logits_, false) && audio_output_;
  const bool new_turn = std::exchange(new_turn_, false);
  const bool is_prefill = std::exchange(prefill_pending_, false) || is_prompt_ || new_turn;
  if (audio_output_) {
    audio_output_->BeginStep(next_tokens, is_prompt_ || new_turn);
  }
  embedding_state_->UpdateInputsOutputs(next_tokens, is_prompt_);

  // Prefill chunking (search.chunk_size): during the prompt stage the decoder can process the
  // prompt embeddings in several smaller runs to bound peak memory usage.
  const size_t num_tokens = next_tokens.size();
  auto chunk_size = params_->search.chunk_size.value_or(0);
  const bool has_multimodal_content = num_image_tokens_ != 0 || num_audio_tokens_ != 0;
  const bool chunk_prefill =
      is_prompt_ && chunk_size > 0 && num_tokens > chunk_size &&
      decoder_state_->SupportsPrefillChunking(has_multimodal_content);

  if (chunk_prefill) {
    decoder_state_->PrepareEmbeddingsForPrefill(num_tokens);
  } else {
    decoder_state_->UpdateInputsOutputs(next_tokens, current_length, next_indices, is_prefill);
    if (engram_state_) {
      engram_state_->UpdateInputsOutputs(next_tokens);
    }
  }

  if (is_prompt_) {
    if (num_image_tokens_ > 0 && vision_state_) {
      vision_state_->Run(current_length, next_tokens, next_indices);
    }
    if (num_audio_tokens_ > 0 && speech_state_) {
      speech_state_->Run(current_length, next_tokens, next_indices);
    }
    if (vision_state_ && num_image_tokens_ > 0) {
      embedding_state_->image_features_->ReuseFeaturesBuffer(*vision_state_->image_features_);
    } else if (embedding_state_->image_features_) {
      embedding_state_->image_features_->AllocateEmptyFeatures();
    }
    if (speech_state_ && num_audio_tokens_ > 0) {
      // Reshape speech output from 3D [B, T, hidden] to 2D [B*T, hidden]
      // to match embedding model's expected 2D audio_features input rank.
      auto& speech_shape = speech_state_->audio_features_->GetShape();
      if (speech_shape.size() == 3) {
        speech_state_->audio_features_->ReshapeFeatures(
            {speech_shape[0] * speech_shape[1], speech_shape[2]});
      }
      embedding_state_->audio_features_->ReuseFeaturesBuffer(*speech_state_->audio_features_);
    } else if (embedding_state_->audio_features_) {
      // No audio: provide empty 2D tensor [0, hidden_size] for the embedding model
      embedding_state_->audio_features_->AllocateEmptyFeatures();
    }
    embedding_state_->inputs_embeds_.ReuseEmbeddingsBuffer(decoder_state_->inputs_embeds_);
    if (embedding_state_->per_layer_inputs_ && decoder_state_->per_layer_inputs_) {
      embedding_state_->per_layer_inputs_->ReuseEmbeddingsBuffer(*decoder_state_->per_layer_inputs_);
    }
    embedding_state_->Run(current_length, next_tokens, next_indices);
    if (engram_state_) {
      if (!chunk_prefill) {
        engram_state_->Run(current_length, next_tokens, next_indices);
        engram_state_->CopyEmbeddingsTo(*decoder_state_->engram_embeddings_);
      }
    }

    auto logits = chunk_prefill
                      ? decoder_state_->RunPrefillWithChunking(
                            current_length, next_tokens, next_indices, chunk_size,
                            engram_state_.get())
                      : decoder_state_->Run(current_length, next_tokens, next_indices);

    is_prompt_ = false;
    if (vision_state_) vision_state_.reset();  // The vision state is no longer needed in generation stage
    if (speech_state_) speech_state_.reset();  // The speech state is no longer needed in generation stage

    return sample_audio ? SampleAudioOrText(logits) : logits;
  }

  embedding_state_->inputs_embeds_.ReuseEmbeddingsBuffer(decoder_state_->inputs_embeds_);
  if (embedding_state_->per_layer_inputs_ && decoder_state_->per_layer_inputs_) {
    embedding_state_->per_layer_inputs_->ReuseEmbeddingsBuffer(*decoder_state_->per_layer_inputs_);
  }
  if (audio_output_ && audio_output_->HasPendingFrame()) {
    // The token is only the placeholder of the last audio frame: the decoder takes the frame itself,
    // and the embedding model would look for audio features to put in the placeholder's place.
    audio_output_->WritePendingFrame(*decoder_state_->inputs_embeds_.Get());
  } else {
    embedding_state_->Run(current_length, next_tokens, next_indices);
  }
  if (engram_state_) {
    engram_state_->Run(current_length, next_tokens, next_indices);
    engram_state_->CopyEmbeddingsTo(*decoder_state_->engram_embeddings_);
  }
  auto logits = decoder_state_->Run(current_length, next_tokens, next_indices);
  return sample_audio ? SampleAudioOrText(logits) : logits;
}

DeviceSpan<float> MultiModalPipelineState::SampleAudioOrText(DeviceSpan<float> logits) {
  if (!audio_output_->InAudio()) {
    return logits;
  }
  const std::string& configured = model_.config_->model.decoder.outputs.hidden_states;
  const std::string name = configured.empty() ? std::string(Config::Defaults::HiddenStatesName) : configured;
  OrtValue* hidden_states = decoder_state_->GetOutput(name.c_str());
  if (!hidden_states) {
    throw std::runtime_error("Speech output needs the decoder's \"" + name +
                             "\" output. Build the decoder with --extra_options include_hidden_states=true.");
  }
  return audio_output_->SampleFrame(*hidden_states);
}

void MultiModalPipelineState::ValidateRewindTo(size_t index) const {
  decoder_state_->ValidateRewindTo(index);
  if (engram_state_) engram_state_->ValidateRewindTo(index);
}

void MultiModalPipelineState::RewindTo(size_t index) {
  ValidateRewindTo(index);
  decoder_state_->RewindTo(index);
  if (engram_state_) engram_state_->RewindTo(index);
  if (index == 0) {
    is_prompt_ = true;
    num_images_ = 0;
    num_image_tokens_ = 0;
    num_audio_tokens_ = 0;
  }
}

void MultiModalPipelineState::SnapshotState(size_t position) {
  decoder_state_->SnapshotState(position);
  if (engram_state_) engram_state_->SnapshotState(position);
}

bool MultiModalPipelineState::HasCroppableRecurrentState() const {
  return decoder_state_->HasCroppableRecurrentState();
}

int64_t MultiModalPipelineState::RecurrentStateWindow() const {
  return decoder_state_->RecurrentStateWindow();
}

void MultiModalPipelineState::CropToAccepted(size_t new_length, size_t recurrent_position) {
  ValidateCropToAccepted(new_length, recurrent_position);
  decoder_state_->CropToAccepted(new_length, recurrent_position);
  if (engram_state_) {
    engram_state_->CommitAcceptedPrefix(recurrent_position + 1);
  }
}

void MultiModalPipelineState::ValidateCropToAccepted(size_t new_length, size_t recurrent_position) const {
  decoder_state_->ValidateCropToAccepted(new_length, recurrent_position);
  if (engram_state_) engram_state_->ValidateAcceptedPrefix(recurrent_position + 1);
}

OrtValue* MultiModalPipelineState::GetInput(const char* name) {
  if (vision_state_) {
    // Check if input name is in vision state's inputs
    for (size_t i = 0; i < vision_state_->input_names_.size(); i++) {
      if (std::strcmp(vision_state_->input_names_[i], name) == 0) {
        return vision_state_->inputs_[i];
      }
    }
  }

  if (speech_state_) {
    // Check if input name is in speech state's inputs
    for (size_t i = 0; i < speech_state_->input_names_.size(); i++) {
      if (std::strcmp(speech_state_->input_names_[i], name) == 0) {
        return speech_state_->inputs_[i];
      }
    }
  }

  // Check if input name is in embedding state's inputs
  for (size_t i = 0; i < embedding_state_->input_names_.size(); i++) {
    if (std::strcmp(embedding_state_->input_names_[i], name) == 0) {
      return embedding_state_->inputs_[i];
    }
  }

  // Check if input name is in decoder state's inputs
  for (size_t i = 0; i < decoder_state_->input_names_.size(); i++) {
    if (std::strcmp(decoder_state_->input_names_[i], name) == 0) {
      return decoder_state_->inputs_[i];
    }
  }

  return State::GetInput(name);
};

OrtValue* MultiModalPipelineState::GetOutput(const char* name) {
  if (audio_output_ && std::strcmp(name, "audio_codes") == 0) {
    return audio_output_->GetAudioCodes();
  }

  if (vision_state_) {
    // Check if output name is in vision state's outputs
    for (size_t i = 0; i < vision_state_->output_names_.size(); i++) {
      if (std::strcmp(vision_state_->output_names_[i], name) == 0) {
        return vision_state_->outputs_[i];
      }
    }
  }

  if (speech_state_) {
    // Check if output name is in speech state's outputs
    for (size_t i = 0; i < speech_state_->output_names_.size(); i++) {
      if (std::strcmp(speech_state_->output_names_[i], name) == 0) {
        return speech_state_->outputs_[i];
      }
    }
  }

  // Check if output name is in embedding state's outputs
  for (size_t i = 0; i < embedding_state_->output_names_.size(); i++) {
    if (std::strcmp(embedding_state_->output_names_[i], name) == 0) {
      return embedding_state_->outputs_[i];
    }
  }

  // Check if output name is in decoder state's outputs
  for (size_t i = 0; i < decoder_state_->output_names_.size(); i++) {
    if (std::strcmp(decoder_state_->output_names_[i], name) == 0) {
      return decoder_state_->outputs_[i];
    }
  }

  return State::GetOutput(name);
};

}  // namespace Generators
