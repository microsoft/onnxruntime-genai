// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "kokoro.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <gsl/util>
#include <locale>
#include <set>
#include <sstream>

namespace Generators {

void ConvertToPcm16(std::span<const float> waveform, std::span<int16_t> pcm) {
  if (waveform.size() != pcm.size())
    throw std::runtime_error("Kokoro: the PCM buffer does not match the waveform length.");
  for (size_t i = 0; i < waveform.size(); ++i) {
    if (std::isnan(waveform[i]))
      throw std::runtime_error("Kokoro: the synthesis model produced a NaN sample.");
    // The model's output can exceed [-1, 1], so clip after scaling. The cast truncates toward zero.
    pcm[i] = static_cast<int16_t>(std::clamp(waveform[i] * 32767.0f, -32768.0f, 32767.0f));
  }
}

float ParseKokoroSpeed(std::string_view value) {
  std::istringstream stream{std::string{value}};
  stream.imbue(std::locale::classic());
  double speed{};
  if (!(stream >> speed) || !(stream >> std::ws).eof() || !std::isfinite(speed) ||
      speed < kKokoroMinSpeed || speed > kKokoroMaxSpeed) {
    throw std::runtime_error("Kokoro: speed must be a number from 0.25 to 4.0, got '" + std::string{value} + "'.");
  }
  return static_cast<float>(speed);
}

std::vector<float> LoadKokoroVoice(const fs::path& path, int64_t style_size) {
  if (style_size <= 0)
    throw std::runtime_error("Kokoro: the style size must be positive.");
  auto file = path.open(std::ios::binary | std::ios::ate);
  if (!file.is_open())
    throw std::runtime_error("Kokoro: cannot open voice file " + path.string());
  const auto bytes = static_cast<std::streamoff>(file.tellg());
  const auto row_bytes = static_cast<std::streamoff>(style_size) * static_cast<std::streamoff>(sizeof(float));
  if (bytes <= 0 || bytes % row_bytes != 0)
    throw std::runtime_error("Kokoro: voice file " + path.string() + " must contain whole float32 style rows of " +
                             std::to_string(style_size) + " values.");
  std::vector<float> styles(static_cast<size_t>(bytes) / sizeof(float));
  file.seekg(0);
  if (!file.read(reinterpret_cast<char*>(styles.data()), bytes))
    throw std::runtime_error("Kokoro: cannot read voice file " + path.string());
  if constexpr (std::endian::native == std::endian::big) {
    for (auto& value : styles) {
      auto bits = std::bit_cast<uint32_t>(value);
      bits = (bits >> 24) | ((bits >> 8) & 0xFF00u) | ((bits << 8) & 0xFF0000u) | (bits << 24);
      value = std::bit_cast<float>(bits);
    }
  }
  if (!std::all_of(styles.begin(), styles.end(), [](float value) { return std::isfinite(value); }))
    throw std::runtime_error("Kokoro: voice file " + path.string() + " contains non-finite values.");
  return styles;
}

namespace {

void RequireInput(const SessionInfo& info, const std::string& name, ONNXTensorElementDataType type, size_t rank) {
  if (!info.HasInput(name) || info.GetInputDataType(name) != type || info.GetInputShape(name).size() != rank)
    throw std::runtime_error("Kokoro: the synthesis model needs a rank-" + std::to_string(rank) + " input '" + name +
                             "' of the expected type.");
}

}  // namespace

KokoroModel::KokoroModel(std::unique_ptr<Config> config, OrtEnv& ort_env) : Model{std::move(config)} {
  const auto& kokoro = config_->model.kokoro;
  if (config_->model.decoder.filename.empty())
    throw std::runtime_error("Kokoro: model.decoder.filename must name the synthesis model.");
  session_ = CreateSession(ort_env, config_->model.decoder.filename, session_options_.get());
  session_info_.Add(*session_);

  const auto inputs = session_->GetInputNames();
  if (std::set<std::string>(inputs.begin(), inputs.end()) !=
      std::set<std::string>{kokoro.inputs.tokens, kokoro.inputs.style, kokoro.inputs.speed})
    throw std::runtime_error("Kokoro: the synthesis model's inputs must be exactly '" + kokoro.inputs.tokens + "', '" +
                             kokoro.inputs.style + "' and '" + kokoro.inputs.speed + "'.");
  RequireInput(session_info_, kokoro.inputs.tokens, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, 2);
  RequireInput(session_info_, kokoro.inputs.style, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, 2);
  RequireInput(session_info_, kokoro.inputs.speed, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, 1);
  if (!session_info_.HasOutput(kokoro.outputs.waveform) ||
      session_info_.GetOutputDataType(kokoro.outputs.waveform) != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
    throw std::runtime_error("Kokoro: the synthesis model needs a float32 output '" + kokoro.outputs.waveform + "'.");
  style_size_ = session_info_.GetInputShape(kokoro.inputs.style)[1];
  if (style_size_ <= 0)
    throw std::runtime_error("Kokoro: the synthesis model's style input needs a fixed size.");

  if (kokoro.voices.empty())
    throw std::runtime_error("Kokoro: model.kokoro.voices must list at least one voice.");
  for (const auto& [voice, filename] : kokoro.voices) {
    if (voice.empty())
      throw std::runtime_error("Kokoro: voice IDs must not be empty.");
    if (!voices_.emplace(voice, LoadKokoroVoice(config_->ResolvePath(filename), style_size_)).second)
      throw std::runtime_error("Kokoro: duplicate voice '" + voice + "'.");
  }
  if (!voices_.contains(kokoro.default_voice))
    throw std::runtime_error("Kokoro: model.kokoro.default_voice must name a configured voice.");

  config_->AddMapping(kKokoroTokensName, kokoro.inputs.tokens);
}

std::unique_ptr<State> KokoroModel::CreateState(DeviceSpan<int32_t> /*sequence_lengths*/,
                                                const GeneratorParams& params) const {
  return std::make_unique<KokoroState>(*this, params);
}

const std::vector<float>& KokoroModel::GetVoice(std::string_view voice) const {
  const auto found = voices_.find(std::string{voice});
  if (found == voices_.end())
    throw std::runtime_error("Kokoro: unknown voice '" + std::string{voice} + "'.");
  return found->second;
}

KokoroState::KokoroState(const KokoroModel& model, const GeneratorParams& params)
    : SpeechSynthesisState{params, model},
      model_{model},
      voice_{&model.GetVoice(model.config_->model.kokoro.default_voice)} {
  if (model.config_->model.decoder.run_options)
    SetRunOptions(*model.config_->model.decoder.run_options);
}

void KokoroState::SetExtraInputs(const std::vector<ExtraInput>& extra_inputs) {
  ThrowErrorIfSessionTerminated(session_terminated_);
  if (tokens_)
    throw std::runtime_error("Kokoro: a generator synthesizes one input. Create a new generator for each request.");
  const auto& tokens_name = model_.config_->model.kokoro.inputs.tokens;
  std::shared_ptr<Tensor> tokens;
  for (const auto& input : extra_inputs) {
    if (input.name != tokens_name || tokens)
      throw std::runtime_error("Kokoro: unexpected input '" + input.name +
                               "'. Pass the multimodal processor's output to SetInputs.");
    tokens = input.tensor;
  }
  if (!tokens || !tokens->ort_tensor_)
    throw std::runtime_error("Kokoro: SetInputs needs the multimodal processor's tokens.");

  const auto shape = tokens->GetShape();
  if (tokens->GetType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 || shape.size() != 2 || shape[0] != 1 || shape[1] < 2 ||
      tokens->ort_tensor_->GetTensorMemoryInfo().GetDeviceType() != OrtMemoryInfoDeviceType_CPU)
    throw std::runtime_error("Kokoro: tokens must be a CPU int64[1, N] tensor including both boundary IDs.");
  const std::span<const int64_t> ids{tokens->GetData<int64_t>(), static_cast<size_t>(shape[1])};
  if (ids.front() != 0 || ids.back() != 0 || std::any_of(ids.begin(), ids.end(), [](int64_t id) { return id < 0; }))
    throw std::runtime_error("Kokoro: tokens must be non-negative IDs that start and end with the boundary ID 0.");

  tokens_ = OrtValue::CreateTensor<int64_t>(model_.allocator_cpu_, shape);
  std::copy(ids.begin(), ids.end(), tokens_->GetTensorMutableData<int64_t>());
  if (ids.size() == 2) {
    // Nothing to pronounce: like KPipeline, skip synthesis and return no audio.
    audio_ = OrtValue::CreateTensor<int16_t>(model_.allocator_cpu_, std::array<int64_t, 1>{0});
    done_ = true;
  }
}

void KokoroState::SetRunOption(const char* key, const char* value) {
  const bool voice = key && std::strcmp(key, kKokoroVoiceOption) == 0;
  if (!voice && !(key && std::strcmp(key, kKokoroSpeedOption) == 0)) {
    State::SetRunOption(key, value);
    return;
  }
  if (!value)
    throw std::runtime_error(std::string("Kokoro: the '") + key + "' option needs a value.");
  if (done_)
    throw std::runtime_error("Kokoro: set voice and speed before the input is synthesized.");
  if (voice)
    voice_ = &model_.GetVoice(value);
  else
    speed_ = ParseKokoroSpeed(value);
}

OrtValue* KokoroState::GetOutput(const char* name) {
  ThrowErrorIfSessionTerminated(session_terminated_);
  if (name && std::strcmp(name, kKokoroAudioOutputName) == 0) {
    if (!audio_)
      throw std::runtime_error("Kokoro: audio is available once the input has been synthesized.");
    return audio_.get();
  }
  return State::GetOutput(name);
}

DeviceSpan<float> KokoroState::Run(int /*total_length*/, DeviceSpan<int32_t>& /*next_tokens*/,
                                   DeviceSpan<int32_t> /*next_indices*/) {
  throw std::runtime_error("Kokoro: synthesis runs through Generator::GenerateNextToken.");
}

void KokoroState::Synthesize() {
  ThrowErrorIfSessionTerminated(session_terminated_);
  if (!tokens_)
    throw std::runtime_error("Kokoro: call SetInputs before GenerateNextToken.");
  if (done_)
    throw std::runtime_error("Kokoro: the input has already been synthesized.");

  const auto& kokoro = model_.config_->model.kokoro;
  const auto style_size = static_cast<size_t>(model_.style_size_);
  const auto phonemes = static_cast<size_t>(tokens_->GetTensorTypeAndShapeInfo()->GetShape()[1]) - 2;
  const auto rows = voice_->size() / style_size;
  if (phonemes > rows)
    throw std::runtime_error("Kokoro: the voice has " + std::to_string(rows) + " style rows, but the input has " +
                             std::to_string(phonemes) + " phonemes.");

  // KPipeline.infer uses pack[len(ps) - 1]: the style row is chosen by the phoneme count.
  style_ = OrtValue::CreateTensor<float>(model_.allocator_cpu_, std::array<int64_t, 2>{1, model_.style_size_});
  const auto row = voice_->begin() + static_cast<std::ptrdiff_t>((phonemes - 1) * style_size);
  std::copy(row, row + static_cast<std::ptrdiff_t>(style_size), style_->GetTensorMutableData<float>());
  speed_input_ = OrtValue::CreateTensor<float>(model_.allocator_cpu_, std::array<int64_t, 1>{1});
  *speed_input_->GetTensorMutableData<float>() = speed_;

  ClearIO();
  input_names_ = {kokoro.inputs.tokens.c_str(), kokoro.inputs.style.c_str(), kokoro.inputs.speed.c_str()};
  inputs_ = {tokens_.get(), style_.get(), speed_input_.get()};
  output_names_ = {kokoro.outputs.waveform.c_str()};
  outputs_ = {nullptr};
  std::unique_ptr<OrtValue> waveform;
  {
    // Own the fetched output even if common run bookkeeping throws after ORT returns it.
    auto retain_output = gsl::finally([&] {
      waveform.reset(outputs_[0]);
      outputs_[0] = nullptr;
    });
    State::Run(*model_.session_);
  }
  if (!waveform)
    throw std::runtime_error("Kokoro: synthesis did not return a waveform.");

  const auto info = waveform->GetTensorTypeAndShapeInfo();
  const auto shape = info->GetShape();
  if (info->GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || shape.empty() || shape.size() > 2 ||
      (shape.size() == 2 && shape[0] != 1))
    throw std::runtime_error("Kokoro: the waveform must be float32[num_samples] or float32[1, num_samples].");
  if (!DeviceForTensor(*waveform, *p_session_device_).IsHostAccessible())
    throw std::runtime_error("Kokoro: ONNX Runtime did not return a CPU-readable waveform.");

  const auto samples = info->GetElementCount();
  audio_ = OrtValue::CreateTensor<int16_t>(model_.allocator_cpu_,
                                           std::array<int64_t, 1>{static_cast<int64_t>(samples)});
  ConvertToPcm16(std::span<const float>{waveform->GetTensorData<float>(), samples},
                 std::span<int16_t>{audio_->GetTensorMutableData<int16_t>(), samples});
  waveform_ = std::move(waveform);
  outputs_[0] = waveform_.get();
  done_ = true;
}

bool KokoroState::IsDone() const {
  return tokens_ && done_;
}

size_t KokoroState::TokenCount() const {
  return tokens_ ? static_cast<size_t>(tokens_->GetTensorTypeAndShapeInfo()->GetElementCount()) : 0;
}

}  // namespace Generators
