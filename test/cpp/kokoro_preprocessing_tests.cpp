// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>

#include <gsl/util>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "c_api_utils.hpp"
#include "models/env_utils.h"
#include "models/preprocessing/genai_tokenizer.h"
#include "models/preprocessing/kokoro_tts_processor.h"
#include "models/preprocessing/multi_modal_processor.h"
#include "models/session_options.h"
#include "models/spacy_pos_tagger.h"
#include "op_def_struct.h"

namespace Generators::test {

extern std::filesystem::path g_custom_model_path;

namespace {

using Json = nlohmann::json;

const std::filesystem::path kCases{KOKORO_REFERENCE_PATH};

Json ReadJson(const std::filesystem::path& path) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error("Missing test fixture: " + path.string());
  return Json::parse(input);
}

// Extensions' reference cases: text, POS tags, 24 feature hashes per token, and US/UK Kokoro phonemes.
const Json& Sentences() {
  static const auto cases = ReadJson(kCases / "sentences.json");
  return cases;
}

const Json& Sentence(std::string_view text) {
  for (const auto& sentence : Sentences()) {
    if (sentence.at("text").get<std::string>() == text) return sentence;
  }
  throw std::runtime_error("Missing reference sentence");
}

Ort::Custom::Tensor<int64_t> Features(const Json& sentence) {
  Ort::Custom::Tensor<int64_t> features(&ort_extensions::CppAllocator::Instance());
  auto* data = features.Allocate({static_cast<int64_t>(sentence.at("features").size()), 6, 4});
  for (const auto& row : sentence.at("features"))
    for (const auto& value : row) *data++ = value.get<int64_t>();
  return features;
}

struct PosTestModel final : Model {
  explicit PosTestModel(std::unique_ptr<Config> config) : Model{std::move(config)} {}

  std::unique_ptr<State> CreateState(DeviceSpan<int32_t>, const GeneratorParams&) const override {
    throw std::runtime_error("The preprocessing fixture has no synthesis model.");
  }

};

std::shared_ptr<PosTestModel> MakeModel(std::string_view locale = "en-US") {
  auto config = std::make_unique<Config>();
  config->config_path = fs::path{g_custom_model_path.native()};
  config->model.type = "kokoro";
  config->model.pos_tagger.filename = (fs::path{"g2p"} / "tagger.onnx").string();
  config->model.pos_tagger.session_options = Config::SessionOptions{};
  config->model.pos_tagger.session_options->intra_op_num_threads = 1;
  config->model.kokoro.g2p_resources = "g2p";
  config->model.kokoro.lang_code = locale;
  // eSpeak tests opt in; the rest must not depend on the application's native library.
  config->model.kokoro.fallback = false;
  return std::make_shared<PosTestModel>(std::move(config));
}

std::vector<int64_t> TokenIds(const NamedTensors& tensors) {
  const auto& tokens = *tensors.at("tokens");
  EXPECT_EQ(tensors.size(), 1);
  EXPECT_EQ(tokens.GetType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
  EXPECT_EQ(tokens.GetShape().size(), 2);
  EXPECT_EQ(tokens.GetShape()[0], 1);
  const auto* data = tokens.GetData<int64_t>();
  return {data, data + tokens.GetElementCount()};
}

// Kokoro maps each phoneme code point through its vocabulary, skips unknown symbols, and adds 0 at both ends.
std::vector<int64_t> ReferenceIds(const std::string& phonemes, const Json& vocab) {
  std::vector<int64_t> result{0};
  for (size_t offset = 0; offset < phonemes.size();) {
    const auto lead = static_cast<unsigned char>(phonemes[offset]);
    const size_t length = lead < 0x80 ? 1 : lead < 0xE0 ? 2 : lead < 0xF0 ? 3 : 4;
    const auto symbol = phonemes.substr(offset, length);
    if (vocab.contains(symbol)) result.push_back(vocab.at(symbol).get<int64_t>());
    offset += length;
  }
  result.push_back(0);
  return result;
}

class KokoroPreprocessing : public testing::Test {
 protected:
  void SetUp() override {
    if (g_custom_model_path.empty()) {
      GTEST_SKIP() << "Pass --model_path <Kokoro model directory> to run the integration tests.";
    }
    for (const auto* file : {"g2p/tagger.onnx", "g2p/tokenizer.json", "config.json"}) {
      const auto path = g_custom_model_path / file;
      ASSERT_TRUE(std::filesystem::is_regular_file(path)) << "Missing Kokoro test resource: " << path;
    }
  }
};

TEST_F(KokoroPreprocessing, PosLabelsAndIndependentRequestStorageMatchTheReference) {
  auto model = MakeModel();
  SpacyPosTagger tagger{*model};
  const auto labels = ReadJson(g_custom_model_path / "g2p" / "tokenizer.json").at("labels");
  for (size_t index = 0; index < std::min<size_t>(Sentences().size(), 8); ++index) {
    const auto& sentence = Sentences().at(index);
    SCOPED_TRACE(sentence.at("text").get<std::string>());
    const auto count = static_cast<int64_t>(sentence.at("tags").size());
    const auto features = Features(sentence);
    auto request = tagger.Run(features);
    const auto& scores = request->GetPOSScores();
    EXPECT_EQ(scores.GetTensorTypeAndShapeInfo()->GetShape(), (std::vector<int64_t>{count, 50}));
    EXPECT_EQ(scores.GetTensorMemoryInfo().GetDeviceType(), OrtMemoryInfoDeviceType_CPU);
    const auto* values = scores.GetTensorData<float>();
    std::vector<float> original;
    if (count != 0) original.assign(values, values + count * 50);
    for (int64_t row = 0; row < count; ++row) {
      const auto* begin = values + row * 50;
      const auto label = static_cast<size_t>(std::max_element(begin, begin + 50) - begin);
      EXPECT_EQ(labels.at(label), sentence.at("tags").at(row));
    }
    auto other = tagger.Run(features);
    EXPECT_EQ(request->GetPOSScores().GetTensorData<float>(), values);
    if (count != 0) {
      EXPECT_EQ(std::vector<float>(values, values + count * 50), original);
      EXPECT_NE(other->GetPOSScores().GetTensorData<float>(), values);
    }
  }
}

TEST_F(KokoroPreprocessing, EmptyFeaturesSkipInferenceAndBadFeaturesAreRejected) {
  auto model = MakeModel();
  SpacyPosTagger tagger{*model};
  Ort::Custom::Tensor<int64_t> empty(&ort_extensions::CppAllocator::Instance());
  empty.Allocate({0, 6, 4});
  auto result = tagger.Run(empty);
  EXPECT_EQ(result->GetPOSScores().GetTensorTypeAndShapeInfo()->GetShape(),
            (std::vector<int64_t>{0, 50}));
  Ort::Custom::Tensor<int64_t> missing(&ort_extensions::CppAllocator::Instance());
  EXPECT_THROW(tagger.Run(missing), std::runtime_error);
  int64_t data[24]{};
  for (const auto& shape : {std::vector<int64_t>{1, 24}, std::vector<int64_t>{1, 4, 6}}) {
    Ort::Custom::Tensor<int64_t> malformed(shape, data);
    EXPECT_THROW(tagger.Run(malformed), std::runtime_error);
  }
}

TEST_F(KokoroPreprocessing, SessionOverridesAndRunErrorsAreNotIgnored) {
  auto model = MakeModel();
  SpacyPosTagger tagger{*model};
  model->config_->model.decoder.session_options.providers = {"MissingTestProvider"};
  model->config_->model.pos_tagger.session_options.reset();
  EXPECT_THROW(SpacyPosTagger{*model}, std::runtime_error);
  model->config_->model.pos_tagger.session_options = Config::SessionOptions{};
  EXPECT_NO_THROW(SpacyPosTagger{*model});
  model->config_->model.pos_tagger.run_options = Config::RunOptions{{"terminate_session", "1"}};
  int64_t data[24]{};
  Ort::Custom::Tensor<int64_t> features({1, 6, 4}, data);
  EXPECT_THROW(tagger.Run(features), std::runtime_error);
  model->config_->model.pos_tagger.run_options.reset();
  model->config_->model.pos_tagger.filename = "missing.onnx";
  EXPECT_THROW(SpacyPosTagger{*model}, Ort::Exception);
  EXPECT_THROW(model->CreateMultiModalProcessor(), Ort::Exception);
  model->config_->model.pos_tagger.filename = "config.json";
  EXPECT_THROW(SpacyPosTagger{*model}, Ort::Exception);
  const std::filesystem::path decoder{MODEL_PATH "engine/dummy-decoder"};
  model->config_->config_path = fs::path{decoder.string()};
  model->config_->model.pos_tagger.filename =
      ReadJson(decoder / "genai_config.json").at("model").at("decoder").at("filename").get<std::string>();
  EXPECT_THROW(SpacyPosTagger{*model}, std::runtime_error);
}

TEST_F(KokoroPreprocessing, ConfiguredProvidersReturnCpuReadableScores) {
  auto model = MakeModel();
  SpacyPosTagger cpu_tagger{*model};
  // Empty text skips inference, so use a sentence that actually runs the session.
  const auto& sentence = Sentence("The apple and the banana.");
  const auto count = static_cast<int64_t>(sentence.at("tags").size());
  ASSERT_GT(count, 0);
  const auto features = Features(sentence);
  const auto cpu = cpu_tagger.Run(features);
  std::vector<std::string> providers{"CPU"};
  if (!FindRegisteredEpDevices("CUDAExecutionProvider").empty()) {
    providers.emplace_back("cuda");
  }
  if (!FindRegisteredEpDevices("WebGpuExecutionProvider").empty()) {
    providers.emplace_back("WebGPU");
  }
  for (const auto& name : providers) {
    SCOPED_TRACE(name);
    auto& options = *model->config_->model.pos_tagger.session_options;
    options.providers = {name};
    options.provider_options = {Config::ProviderOptions{name, {}}};
    SpacyPosTagger tagger{*model};
    const auto actual = tagger.Run(features);
    EXPECT_EQ(actual->GetPOSScores().GetTensorMemoryInfo().GetDeviceType(), OrtMemoryInfoDeviceType_CPU);
    const auto* expected_data = cpu->GetPOSScores().GetTensorData<float>();
    const auto* actual_data = actual->GetPOSScores().GetTensorData<float>();
    for (int64_t index = 0; index < count * 50; ++index) {
      EXPECT_NEAR(actual_data[index], expected_data[index], 1e-3f);
    }
    RecordProperty(name, "executed");
  }
}

TEST_F(KokoroPreprocessing, BothAccentsMatchIndependentReferenceTokenIds) {
  const auto vocab = ReadJson(g_custom_model_path / "config.json").at("vocab");
  for (const bool british : {false, true}) {
    auto model = MakeModel(british ? "en-GB" : "en-US");
    auto processor = model->CreateMultiModalProcessor();
    ASSERT_NE(processor->tokenizer_, nullptr);
    EXPECT_FALSE(processor->tokenizer_->tokenizer_);
    for (const auto& sentence : Sentences()) {
      const auto text = sentence.at("text").get<std::string>();
      SCOPED_TRACE(std::string(british ? "GB: " : "US: ") + text);
      EXPECT_EQ(TokenIds(*processor->Process(text, nullptr, nullptr)),
                ReferenceIds(sentence.at(british ? "gb" : "us").get<std::string>(), vocab));
    }
  }
}

TEST_F(KokoroPreprocessing, TextOnlyDispatchHandlesEmptyListsErrorsAndConcurrentRequests) {
  auto model = MakeModel();
  model->config_->model.kokoro.inputs.tokens = "input_ids";
  auto processor = model->CreateMultiModalProcessor();
  const auto expected = TokenIds(*processor->Process("The apple.", nullptr, nullptr));
  EXPECT_EQ(model->config_->GetGraphName("tokens").first, "input_ids");
  EXPECT_EQ(TokenIds(*processor->Process("", nullptr, nullptr)), (std::vector<int64_t>{0, 0}));
  const char* one[]{"The apple."};
  EXPECT_EQ(TokenIds(*processor->Process(std::span<const char*>{one}, nullptr, nullptr)), expected);
  const char* two[]{"The apple.", "The banana."};
  EXPECT_THROW(processor->Process(std::span<const char*>{two}, nullptr, nullptr), std::runtime_error);
  EXPECT_EQ(TokenIds(*processor->Process(std::span<const char*>{}, nullptr, nullptr)),
            (std::vector<int64_t>{0, 0}));
  const char* missing[]{nullptr};
  EXPECT_THROW(processor->Process(std::span<const char*>{missing}, nullptr, nullptr), std::runtime_error);
  Audios audio{ort_extensions::OrtxObjectPtr<OrtxRawAudios>{}, 0};
  EXPECT_THROW(processor->Process("text", nullptr, &audio), std::runtime_error);
  EXPECT_THROW(processor->Process(std::string("\xc0\xaf", 2), nullptr, nullptr), std::runtime_error);
  auto first = std::async(std::launch::async, [&] {
    return TokenIds(*processor->Process("The apple.", nullptr, nullptr));
  });
  auto second = std::async(std::launch::async, [&] {
    return TokenIds(*processor->Process("The apple.", nullptr, nullptr));
  });
  EXPECT_EQ(first.get(), expected);
  EXPECT_EQ(second.get(), expected);
}

TEST_F(KokoroPreprocessing, ExecutionStateKeepsItsModelAliveWithoutCreatingAnOwnershipCycle) {
  auto model = MakeModel();
  std::weak_ptr<Model> weak = model;
  int64_t data[24]{};
  Ort::Custom::Tensor<int64_t> features({1, 6, 4}, data);
  std::unique_ptr<SpacyPosTaggerState> state;
  {
    SpacyPosTagger tagger{*model};
    state = tagger.Run(features);
  }
  model.reset();
  EXPECT_FALSE(weak.expired());
  DeviceSpan<int32_t> unused_tokens;
  EXPECT_NO_THROW(state->Run(0, unused_tokens));
  EXPECT_EQ(state->GetPOSScores().GetTensorTypeAndShapeInfo()->GetShape(),
            (std::vector<int64_t>{1, 50}));
  state.reset();
  EXPECT_TRUE(weak.expired());
}

TEST_F(KokoroPreprocessing, UnresolvedWordsProduceNoPhonemeIdsWithoutFallback) {
  auto model = MakeModel();
  auto processor = model->CreateMultiModalProcessor();
  EXPECT_GT(TokenIds(*processor->Process("The apple.", nullptr, nullptr)).size(), 2u);
  EXPECT_EQ(TokenIds(*processor->Process(std::string(63, 'q'), nullptr, nullptr)),
            (std::vector<int64_t>{0, 0}));
}

TEST_F(KokoroPreprocessing, EspeakFallbackMatchesTheReference) {
  if (GetEnv("ORTGENAI_ESPEAK_LIBRARY_PATH").empty()) {
    GTEST_SKIP() << "Set ORTGENAI_ESPEAK_LIBRARY_PATH to the trusted eSpeak NG library.";
  }
  const auto vocab = ReadJson(g_custom_model_path / "config.json").at("vocab");
  const auto references = ReadJson(kCases / "espeak_sentences.json");
  for (const bool british : {false, true}) {
    auto model = MakeModel(british ? "en-GB" : "en-US");
    model->config_->model.kokoro.fallback = true;
    auto processor = model->CreateMultiModalProcessor();
    for (const auto& sentence : references) {
      const auto text = sentence.at("text").get<std::string>();
      SCOPED_TRACE(std::string(british ? "GB: " : "US: ") + text);
      EXPECT_EQ(TokenIds(*processor->Process(text, nullptr, nullptr)),
                ReferenceIds(sentence.at(british ? "gb" : "us").get<std::string>(), vocab));
    }
  }
}

TEST_F(KokoroPreprocessing, FactoryProcessorOwnsItsPosSessionAndKeepsTheParentAlive) {
  auto model = MakeModel();
  std::weak_ptr<Model> weak = model;
  auto processor = model->CreateMultiModalProcessor();
  ASSERT_NE(dynamic_cast<KokoroTTSProcessor*>(processor->processor_.get()), nullptr);
  model.reset();
  EXPECT_FALSE(weak.expired());
  EXPECT_GT(TokenIds(*processor->Process("The apple.", nullptr, nullptr)).size(), 2u);
  processor.reset();
  EXPECT_TRUE(weak.expired());
}

TEST(KokoroProcessorConfiguration, ParsesTheNewSectionsAndRejectsUnsafeResourcePaths) {
  const auto directory = std::filesystem::temp_directory_path() /
                         ("ortgenai_kokoro_config_" +
                          std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  ASSERT_TRUE(std::filesystem::create_directory(directory));
  auto cleanup = gsl::finally([&] {
    std::filesystem::remove(directory / "genai_config.json");
    std::filesystem::remove(directory);
  });
  Json value{
      {"model",
       {{"type", "test"}, {"context_length", 512}, {"pos_tagger", {{"filename", "g2p/tagger.onnx"}, {"session_options", {{"intra_op_num_threads", 1}}}, {"run_options", {{"terminate_session", "0"}}}}}, {"kokoro", {{"g2p_resources", "g2p"}, {"vocab_config", "config.json"}, {"lang_code", "en-GB"}, {"fallback", false}, {"inputs", {{"tokens", "text"}}}}}}},
      {"search", Json::object()}};
  auto write = [&] {
    std::ofstream output(directory / "genai_config.json");
    output << value.dump();
  };
  write();
  Config config{fs::path{directory.string()}, ""};
  EXPECT_EQ(config.model.pos_tagger.filename, "g2p/tagger.onnx");
  EXPECT_EQ(config.model.pos_tagger.session_options->intra_op_num_threads, 1);
  EXPECT_EQ(config.model.kokoro.lang_code, "en-GB");
  EXPECT_FALSE(config.model.kokoro.fallback);
  EXPECT_EQ(config.model.kokoro.inputs.tokens, "text");
  for (const auto* key : {"g2p_resources", "vocab_config"}) {
    const auto previous = value["model"]["kokoro"][key];
    value["model"]["kokoro"][key] = "../outside";
    write();
    EXPECT_THROW((Config{fs::path{directory.string()}, ""}), std::runtime_error);
    value["model"]["kokoro"][key] = previous;
  }
  value["model"]["pos_tagger"]["filename"] = "../outside.onnx";
  write();
  EXPECT_THROW((Config{fs::path{directory.string()}, ""}), std::runtime_error);
}

TEST(KokoroProcessorConfiguration, KokoroTokenizerDoesNotLoadFilesAndRejectsUnsupportedOperations) {
  Config config;
  config.model.type = "kokoro";
  config.model.tokenizer_dir = "missing-tokenizer-directory";
  config.memory_assets_only_ = true;
  EXPECT_THROW(Tokenizer::Create(config), std::runtime_error);
  auto tokenizer = std::make_shared<Tokenizer>(config);
  EXPECT_FALSE(tokenizer->tokenizer_);
  EXPECT_THROW(tokenizer->Encode("text"), std::runtime_error);
  const int32_t token[]{1};
  EXPECT_THROW(tokenizer->Decode(token), std::runtime_error);
  EXPECT_THROW(tokenizer->CreateStream(), std::runtime_error);
  EXPECT_THROW(tokenizer->TokenToTokenId("word"), std::runtime_error);
}

}  // namespace
}  // namespace Generators::test
