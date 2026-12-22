// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Kokoro text-to-speech model.
//
// The multimodal processor converts text to Kokoro phoneme IDs, and the standard Generator
// synthesizes them in one pass:
//
//     model = og.Model(model_dir)
//     processor = model.create_multimodal_processor()
//     inputs = processor("Hello from ONNX Runtime GenAI.")
//     generator = og.Generator(model, og.GeneratorParams(model))
//     generator.set_runtime_option("voice", "af_heart")  # optional; defaults to model.kokoro.default_voice
//     generator.set_runtime_option("speed", "1.0")       # optional
//     generator.set_inputs(inputs)
//     while not generator.is_done():
//         generator.generate_next_token()
//     audio = generator.get_output("audio")  # int16 mono PCM at 24 kHz

#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "speech_synthesis_state.h"

namespace Generators {

// Nominal name of the processor's phoneme IDs, mapped to model.kokoro.inputs.tokens.
inline constexpr char kKokoroTokensName[] = "tokens";
// Generator output holding the synthesized signed 16-bit PCM.
inline constexpr char kKokoroAudioOutputName[] = "audio";
// Runtime options.
inline constexpr char kKokoroVoiceOption[] = "voice";
inline constexpr char kKokoroSpeedOption[] = "speed";
// Bounds of Kokoro-FastAPI's speech endpoint.
inline constexpr float kKokoroMinSpeed = 0.25f;
inline constexpr float kKokoroMaxSpeed = 4.0f;

// Scales by 32767, clips to the int16 range, and truncates toward zero, matching
// Kokoro-FastAPI's float-to-PCM conversion. Throws for NaN samples.
void ConvertToPcm16(std::span<const float> waveform, std::span<int16_t> pcm);

// Parses a finite speed in [kKokoroMinSpeed, kKokoroMaxSpeed] without depending on the global locale.
float ParseKokoroSpeed(std::string_view value);

// Reads a voice pack: raw little-endian float32 style vectors, one row of style_size values per
// phoneme count (Kokoro's [510, 1, 256] voices).
std::vector<float> LoadKokoroVoice(const fs::path& path, int64_t style_size);

struct KokoroModel final : Model {
  KokoroModel(std::unique_ptr<Config> config, OrtEnv& ort_env);

  std::unique_ptr<State> CreateState(DeviceSpan<int32_t> sequence_lengths,
                                     const GeneratorParams& params) const override;

  // Throws for an unknown voice ID.
  const std::vector<float>& GetVoice(std::string_view voice) const;

  std::unique_ptr<OrtSession> session_;
  int64_t style_size_{};

 private:
  std::unordered_map<std::string, std::vector<float>> voices_;
};

// Synthesizes one processed input in one pass. The waveform depends on the voice, the speed, and
// the number of phonemes, which selects the voice's style row.
struct KokoroState final : SpeechSynthesisState {
  KokoroState(const KokoroModel& model, const GeneratorParams& params);

  void SetExtraInputs(const std::vector<ExtraInput>& extra_inputs) override;
  void SetRunOption(const char* key, const char* value) override;
  OrtValue* GetOutput(const char* name) override;
  DeviceSpan<float> Run(int total_length, DeviceSpan<int32_t>& next_tokens,
                        DeviceSpan<int32_t> next_indices = {}) override;

  void Synthesize() override;
  bool IsDone() const override;
  size_t TokenCount() const override;

 private:
  const KokoroModel& model_;
  const std::vector<float>* voice_;
  float speed_{1.0f};
  bool done_{};
  std::unique_ptr<OrtValue> tokens_;  // int64[1, M + 2], including both boundary IDs
  std::unique_ptr<OrtValue> style_;   // float32[1, style_size]
  std::unique_ptr<OrtValue> speed_input_;
  std::unique_ptr<OrtValue> waveform_;  // The model's float32 output
  std::unique_ptr<OrtValue> audio_;     // int16[num_samples]
};

}  // namespace Generators
