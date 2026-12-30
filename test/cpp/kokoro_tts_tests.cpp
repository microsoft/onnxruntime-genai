// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <string>
#include <vector>

#include <gsl/util>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "generator/generators.h"
#include "models/kokoro.h"
#include "ort_genai.h"

namespace Generators::test {

extern std::filesystem::path g_custom_model_path;

namespace {

using Json = nlohmann::json;

Json ReadJson(const std::filesystem::path& path) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error("Missing test file: " + path.string());
  return Json::parse(input);
}

std::filesystem::path TemporaryDirectory(std::string_view prefix) {
  auto directory = std::filesystem::temp_directory_path() /
                   (std::string{prefix} + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  std::filesystem::create_directory(directory);
  return directory;
}

void WriteFloats(const std::filesystem::path& path, const std::vector<float>& values) {
  std::ofstream output(path, std::ios::binary);
  output.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(float)));
}

TEST(KokoroPcm, ScalesClipsAndTruncatesLikeKokoroFastApi) {
  const std::vector<float> waveform{0.0f, 0.5f, -0.5f, 1.0f, -1.0f, 1.5f, -1.5f, 1e-5f, -1e-5f,
                                    std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
  std::vector<int16_t> pcm(waveform.size());
  ConvertToPcm16(waveform, pcm);
  EXPECT_EQ(pcm, (std::vector<int16_t>{0, 16383, -16383, 32767, -32767, 32767, -32768, 0, 0, 32767, -32768}));

  const std::vector<float> nan{std::numeric_limits<float>::quiet_NaN()};
  std::vector<int16_t> one(1);
  EXPECT_THROW(ConvertToPcm16(nan, one), std::runtime_error);
  std::vector<int16_t> mismatched(2);
  EXPECT_THROW(ConvertToPcm16(nan, mismatched), std::runtime_error);
}

TEST(KokoroOptions, SpeedMustBeAFiniteNumberWithinBounds) {
  EXPECT_FLOAT_EQ(ParseKokoroSpeed("1"), 1.0f);
  EXPECT_FLOAT_EQ(ParseKokoroSpeed("0.25"), 0.25f);
  EXPECT_FLOAT_EQ(ParseKokoroSpeed("4"), 4.0f);
  EXPECT_FLOAT_EQ(ParseKokoroSpeed(" 1.5 "), 1.5f);
  EXPECT_FLOAT_EQ(ParseKokoroSpeed("2e0"), 2.0f);
  for (const auto* value : {"", "0.24", "4.01", "-1", "abc", "1.0x", "1,5", "nan", "inf"}) {
    SCOPED_TRACE(value);
    EXPECT_THROW(ParseKokoroSpeed(value), std::runtime_error);
  }
}

TEST(KokoroVoices, LoadsWholeStyleRowsAndRejectsMalformedFiles) {
  const auto directory = TemporaryDirectory("ortgenai_kokoro_voices_");
  auto cleanup = gsl::finally([&] { std::filesystem::remove_all(directory); });
  const std::vector<float> rows{0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f};
  WriteFloats(directory / "valid.bin", rows);
  EXPECT_EQ(LoadKokoroVoice(fs::path{(directory / "valid.bin").string()}, 4), rows);

  WriteFloats(directory / "partial.bin", {1.0f, 2.0f, 3.0f});
  WriteFloats(directory / "empty.bin", {});
  WriteFloats(directory / "nan.bin", {1.0f, std::numeric_limits<float>::quiet_NaN(), 3.0f, 4.0f});
  for (const auto* file : {"partial.bin", "empty.bin", "nan.bin", "missing.bin"}) {
    SCOPED_TRACE(file);
    EXPECT_THROW(LoadKokoroVoice(fs::path{(directory / file).string()}, 4), std::runtime_error);
  }
  EXPECT_THROW(LoadKokoroVoice(fs::path{(directory / "valid.bin").string()}, 0), std::runtime_error);
}

TEST(KokoroConfiguration, ParsesVoicesAndGraphNamesWithoutATokenContextLength) {
  const auto directory = TemporaryDirectory("ortgenai_kokoro_tts_config_");
  auto cleanup = gsl::finally([&] { std::filesystem::remove_all(directory); });
  Json value{{"model",
              {{"type", "kokoro"},
               {"decoder", {{"filename", "kokoro.onnx"}}},
               {"kokoro",
                {{"g2p_resources", "g2p"},
                 {"default_voice", "bf_emma"},
                 {"voices", {{"af_heart", "voices/af_heart.bin"}, {"bf_emma", "voices/bf_emma.bin"}}},
                 {"inputs", {{"tokens", "ids"}, {"style", "ref_s"}, {"speed", "rate"}}},
                 {"outputs", {{"waveform", "audio"}}}}}}}};
  auto write = [&] {
    std::ofstream output(directory / "genai_config.json");
    output << value.dump();
  };
  write();
  Config config{fs::path{directory.string()}, ""};
  const auto& kokoro = config.model.kokoro;
  EXPECT_EQ(config.model.context_length, 0);
  EXPECT_EQ(kokoro.default_voice, "bf_emma");
  EXPECT_EQ(kokoro.voices, (std::vector<Config::NamedString>{{"af_heart", "voices/af_heart.bin"},
                                                             {"bf_emma", "voices/bf_emma.bin"}}));
  EXPECT_EQ(kokoro.inputs.tokens, "ids");
  EXPECT_EQ(kokoro.inputs.style, "ref_s");
  EXPECT_EQ(kokoro.inputs.speed, "rate");
  EXPECT_EQ(kokoro.outputs.waveform, "audio");
  EXPECT_EQ(Config::Model::Kokoro{}.inputs.tokens, "input_ids");

  value["model"]["kokoro"]["voices"]["af_heart"] = "../outside.bin";
  write();
  EXPECT_THROW((Config{fs::path{directory.string()}, ""}), std::runtime_error);
}

// Model-dependent tests need --model_path pointing at a complete Kokoro model directory.
class KokoroSynthesis : public testing::Test {
 protected:
  void SetUp() override {
    if (g_custom_model_path.empty()) {
      GTEST_SKIP() << "Pass --model_path <Kokoro model directory> to run the synthesis tests.";
    }
    ASSERT_TRUE(std::filesystem::is_regular_file(g_custom_model_path / "genai_config.json"))
        << "Kokoro synthesis tests need a complete model directory with genai_config.json, the synthesis model, "
           "voices, and G2P resources: "
        << g_custom_model_path;
  }

  static std::string ModelPath() { return g_custom_model_path.string(); }

  static Json Config() { return ReadJson(g_custom_model_path / "genai_config.json"); }
};

struct Synthesis {
  std::vector<int64_t> tokens;
  std::vector<int16_t> audio;
  std::vector<float> waveform;
  size_t steps{};
};

Synthesis Synthesize(const OgaModel& model, const OgaMultiModalProcessor& processor, const char* text,
                     const std::vector<std::pair<const char*, const char*>>& options = {}) {
  auto inputs = processor.ProcessImages(text);
  auto params = OgaGeneratorParams::Create(model);
  auto generator = OgaGenerator::Create(model, *params);
  for (const auto& [key, value] : options) generator->SetRuntimeOption(key, value);
  generator->SetInputs(*inputs);
  Synthesis result;
  while (!generator->IsDone()) {
    generator->GenerateNextToken();
    ++result.steps;
  }
  auto tokens = inputs->Get("tokens");
  const auto* ids = static_cast<const int64_t*>(tokens->Data());
  result.tokens.assign(ids, ids + tokens->Shape()[1]);
  auto audio = generator->GetOutput("audio");
  EXPECT_EQ(audio->Type(), OgaElementType_int16);
  EXPECT_EQ(audio->Shape().size(), 1);
  const auto* samples = static_cast<const int16_t*>(audio->Data());
  result.audio.assign(samples, samples + audio->Shape()[0]);
  if (result.steps != 0) {
    auto waveform = generator->GetOutput("waveform");
    const auto* values = static_cast<const float*>(waveform->Data());
    size_t count = 1;
    for (auto dim : waveform->Shape()) count *= static_cast<size_t>(dim);
    result.waveform.assign(values, values + count);
  }
  return result;
}

TEST_F(KokoroSynthesis, SynthesizesPcmInOnePassThroughThePublicApi) {
  auto model = OgaModel::Create(ModelPath().c_str());
  EXPECT_STREQ(model->GetType(), "kokoro");
  auto processor = OgaMultiModalProcessor::Create(*model);
  const auto result = Synthesize(*model, *processor, "Hello from ONNX Runtime GenAI.");
  EXPECT_EQ(result.steps, 1u);
  ASSERT_GT(result.audio.size(), 0u);
  ASSERT_EQ(result.waveform.size(), result.audio.size());
  std::vector<int16_t> expected(result.waveform.size());
  ConvertToPcm16(result.waveform, expected);
  EXPECT_EQ(result.audio, expected);
  EXPECT_TRUE(std::any_of(result.audio.begin(), result.audio.end(), [](int16_t sample) { return sample != 0; }));
  EXPECT_EQ(result.tokens.front(), 0);
  EXPECT_EQ(result.tokens.back(), 0);
}

TEST_F(KokoroSynthesis, TokenApisAreRejectedAndTokenCountReportsTheInput) {
  auto model = OgaModel::Create(ModelPath().c_str());
  auto processor = OgaMultiModalProcessor::Create(*model);
  auto inputs = processor->ProcessImages("The apple.");
  auto params = OgaGeneratorParams::Create(*model);
  auto generator = OgaGenerator::Create(*model, *params);
  EXPECT_FALSE(generator->IsDone());
  EXPECT_THROW(generator->GenerateNextToken(), std::runtime_error);
  EXPECT_THROW(generator->GetOutput("audio"), std::runtime_error);
  const int32_t token = 1;
  EXPECT_THROW(generator->AppendTokens(&token, 1), std::runtime_error);
  EXPECT_THROW(generator->GetLogits(), std::runtime_error);
  EXPECT_THROW(generator->RewindTo(0), std::runtime_error);
  auto extra = OgaTensor::Create(const_cast<int32_t*>(&token), std::vector<int64_t>{1}, OgaElementType_int32);
  EXPECT_THROW(generator->SetModelInput("speed", *extra), std::runtime_error);
  EXPECT_EQ(generator->TokenCount(), 0u);

  generator->SetInputs(*inputs);
  EXPECT_EQ(generator->TokenCount(), static_cast<size_t>(inputs->Get("tokens")->Shape()[1]));
  generator->GenerateNextToken();
  EXPECT_TRUE(generator->IsDone());
  EXPECT_THROW(generator->GenerateNextToken(), std::runtime_error);
  EXPECT_THROW(generator->GetNextTokens(), std::runtime_error);
  EXPECT_EQ(generator->GetSequenceCount(0), 0u);
  EXPECT_EQ(generator->GetSequenceData(0), nullptr);
  EXPECT_THROW(generator->SetInputs(*inputs), std::runtime_error);
}

// KPipeline.infer conditions on pack[len(ps) - 1]; the ONNX README and kokoro.js use one row later.
TEST_F(KokoroSynthesis, StyleRowFollowsThePhonemeCountLikeKPipeline) {
  const auto config = Config();
  const auto& kokoro = config.at("model").at("kokoro");
  const auto voice = kokoro.at("default_voice").get<std::string>();
  const auto voice_path = g_custom_model_path / kokoro.at("voices").at(voice).get<std::string>();
  const auto graph_path = g_custom_model_path / config.at("model").at("decoder").at("filename").get<std::string>();

  auto model = OgaModel::Create(ModelPath().c_str());
  auto processor = OgaMultiModalProcessor::Create(*model);
  const auto result = Synthesize(*model, *processor, "The apple and the banana.", {{"speed", "1.25"}});
  ASSERT_GT(result.tokens.size(), 2u);

  const auto styles = LoadKokoroVoice(fs::path{voice_path.string()}, 256);
  // Mirror the package's decoder optimizations so both sessions run the same graph.
  const Generators::Config parsed{fs::path{ModelPath()}, ""};
  const auto& session_options = parsed.model.decoder.session_options;
  auto options = OrtSessionOptions::Create();
  if (session_options.graph_optimization_level) options->SetGraphOptimizationLevel(*session_options.graph_optimization_level);
  for (const auto& [key, value] : session_options.config_entries) options->AddConfigEntry(key.c_str(), value.c_str());
  auto session = OrtSession::Create(GetOrtEnv(), graph_path.c_str(), options.get());
  auto& allocator = GetDeviceInterface(DeviceType::CPU)->GetAllocator();
  const auto run = [&](size_t row) {
    auto ids = OrtValue::CreateTensor<int64_t>(allocator, std::vector<int64_t>{1, static_cast<int64_t>(result.tokens.size())});
    std::copy(result.tokens.begin(), result.tokens.end(), ids->GetTensorMutableData<int64_t>());
    auto style = OrtValue::CreateTensor<float>(allocator, std::vector<int64_t>{1, 256});
    std::copy_n(styles.begin() + static_cast<std::ptrdiff_t>(row * 256), 256, style->GetTensorMutableData<float>());
    auto speed = OrtValue::CreateTensor<float>(allocator, std::vector<int64_t>{1});
    *speed->GetTensorMutableData<float>() = 1.25f;
    const char* input_names[]{"input_ids", "style", "speed"};
    const OrtValue* inputs[]{ids.get(), style.get(), speed.get()};
    const char* output_names[]{"waveform"};
    auto outputs = session->Run(nullptr, input_names, inputs, 3, output_names, 1);
    const auto count = outputs[0]->GetTensorTypeAndShapeInfo()->GetElementCount();
    const auto* data = outputs[0]->GetTensorData<float>();
    return std::vector<float>(data, data + count);
  };

  const auto phonemes = result.tokens.size() - 2;
  const auto expected = run(phonemes - 1);
  ASSERT_EQ(result.waveform.size(), expected.size());
  for (size_t i = 0; i < expected.size(); ++i) ASSERT_NEAR(result.waveform[i], expected[i], 1e-4f) << i;
  const auto later_row = run(phonemes);
  const bool differs = later_row.size() != expected.size() ||
                       !std::equal(later_row.begin(), later_row.end(), expected.begin(),
                                   [](float a, float b) { return std::abs(a - b) <= 1e-4f; });
  EXPECT_TRUE(differs);
}

TEST_F(KokoroSynthesis, SpeedAndVoiceChangeTheAudio) {
  auto model = OgaModel::Create(ModelPath().c_str());
  auto processor = OgaMultiModalProcessor::Create(*model);
  const char* text = "The apple and the banana are on the table.";
  const auto normal = Synthesize(*model, *processor, text);
  const auto fast = Synthesize(*model, *processor, text, {{"speed", "2"}});
  const auto slow = Synthesize(*model, *processor, text, {{"speed", "0.5"}});
  const auto ratio = static_cast<double>(fast.audio.size()) / static_cast<double>(normal.audio.size());
  EXPECT_GT(ratio, 0.35);
  EXPECT_LT(ratio, 0.65);
  EXPECT_GT(slow.audio.size(), normal.audio.size());

  const auto voices = Config().at("model").at("kokoro").at("voices");
  if (voices.size() < 2) GTEST_SKIP() << "The model directory configures a single voice.";
  const auto default_voice = Config().at("model").at("kokoro").at("default_voice").get<std::string>();
  for (const auto& [voice, file] : voices.items()) {
    if (voice == default_voice) continue;
    SCOPED_TRACE(voice);
    EXPECT_NE(Synthesize(*model, *processor, text, {{"voice", voice.c_str()}}).audio, normal.audio);
  }
}

TEST_F(KokoroSynthesis, RejectsInvalidOptionsAndLateChanges) {
  auto model = OgaModel::Create(ModelPath().c_str());
  auto processor = OgaMultiModalProcessor::Create(*model);
  auto params = OgaGeneratorParams::Create(*model);
  auto generator = OgaGenerator::Create(*model, *params);
  EXPECT_THROW(generator->SetRuntimeOption("voice", "missing-voice"), std::runtime_error);
  EXPECT_THROW(generator->SetRuntimeOption("speed", "5"), std::runtime_error);
  EXPECT_THROW(generator->SetRuntimeOption("speed", "fast"), std::runtime_error);
  auto inputs = processor->ProcessImages("The apple.");
  generator->SetInputs(*inputs);
  generator->GenerateNextToken();
  const auto voice = Config().at("model").at("kokoro").at("default_voice").get<std::string>();
  EXPECT_THROW(generator->SetRuntimeOption("voice", voice.c_str()), std::runtime_error);
  EXPECT_THROW(generator->SetRuntimeOption("speed", "1"), std::runtime_error);
}

TEST_F(KokoroSynthesis, TextWithoutPhonemesProducesNoAudio) {
  auto model = OgaModel::Create(ModelPath().c_str());
  auto processor = OgaMultiModalProcessor::Create(*model);
  for (const auto& text : {std::string{}, std::string(63, 'q')}) {
    SCOPED_TRACE(text);
    const auto result = Synthesize(*model, *processor, text.c_str());
    EXPECT_EQ(result.tokens, (std::vector<int64_t>{0, 0}));
    EXPECT_EQ(result.steps, 0u);
    EXPECT_TRUE(result.audio.empty());
  }
}

TEST_F(KokoroSynthesis, TextBeyondOnePassIsRejected) {
  auto model = OgaModel::Create(ModelPath().c_str());
  auto processor = OgaMultiModalProcessor::Create(*model);
  std::string text;
  for (int i = 0; i < 40; ++i) text += "The apple and the banana are on the table. ";
  EXPECT_THROW(processor->ProcessImages(text.c_str()), std::runtime_error);
}

TEST_F(KokoroSynthesis, TerminationStopsTheRequest) {
  auto model = OgaModel::Create(ModelPath().c_str());
  auto processor = OgaMultiModalProcessor::Create(*model);
  auto inputs = processor->ProcessImages("The apple.");
  auto params = OgaGeneratorParams::Create(*model);
  auto generator = OgaGenerator::Create(*model, *params);
  generator->SetInputs(*inputs);
  generator->SetRuntimeOption("terminate_session", "1");
  EXPECT_TRUE(generator->IsSessionTerminated());
  EXPECT_THROW(generator->GenerateNextToken(), std::runtime_error);
}

TEST_F(KokoroSynthesis, ConcurrentGeneratorsShareTheModel) {
  auto model = OgaModel::Create(ModelPath().c_str());
  auto processor = OgaMultiModalProcessor::Create(*model);
  const auto expected = Synthesize(*model, *processor, "The apple.").audio;
  auto first = std::async(std::launch::async, [&] { return Synthesize(*model, *processor, "The apple.").audio; });
  auto second = std::async(std::launch::async, [&] { return Synthesize(*model, *processor, "The apple.").audio; });
  EXPECT_EQ(first.get(), expected);
  EXPECT_EQ(second.get(), expected);
}

}  // namespace
}  // namespace Generators::test
