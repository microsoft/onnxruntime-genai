// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// M_PI is not part of ISO C++; MSVC only exposes it via <cmath> when this
// macro is defined before the header is first included. Must precede <cmath>.
#define _USE_MATH_DEFINES
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>  // for memcmp
#include <filesystem>
#include <fstream>
#include <functional>
#include <numeric>
#include <iostream>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <regex>
#include <algorithm>
#include "span.h"
#include <list>

#define OGA_USE_SPAN 1
#include "models/onnxruntime_api.h"
#include "ort_genai.h"

#include <gtest/gtest.h>

#include "stop_string_matcher.h"
#include "test_utils.h"

namespace {

struct EngineEventSnapshot {
  OgaEngineEventFlags flags{};
  const OgaRequest* request{};
  uint64_t turn_id{};
  int32_t token{};
  OgaFinishReason finish_reason{};
  std::optional<int32_t> matched_stop_string_index{};
  OgaErrorCode error_code{};
  uint64_t prompt_tokens{};
  uint64_t generated_tokens{};
  uint64_t cached_prompt_tokens{};
};

EngineEventSnapshot Snapshot(const OgaEngineEvent* event) {
  if (!event) {
    return {};
  }
  const auto& usage = event->Usage();
  const auto request = event->Request();
  return {
      event->Flags(),
      request ? &request->get() : nullptr,
      event->TurnId(),
      event->Token(),
      event->FinishReason(),
      event->MatchedStopStringIndex(),
      event->ErrorCode(),
      usage.PromptTokens(),
      usage.GeneratedTokens(),
      usage.CachedPromptTokens()};
}

EngineEventSnapshot RunOne(OgaEngine& engine) {
  auto buffer = engine.CreateEventBuffer(1);
  engine.Run(*buffer);
  return Snapshot(buffer->Get(0));
}

}  // namespace

TEST(CAPITests, Config) {
#if TEST_PHI2
  // Test modifying config settings
  auto config = OgaConfig::Create(PHI2_PATH);
  config->AppendProvider("brainium");
  config->SetProviderOption("super_ai", "custom_field", "hello");
  config->AppendProvider("human");
  config->SetProviderOption("brainium", "custom_field1", "hello1");
  config->SetProviderOption("brainium", "custom_field2", "hello2");
  config->ClearProviders();
  config->AppendProvider("cuda");
  config->AppendProvider("dml");
  config->SetDecoderProviderOptionsHardwareDeviceType("OpenVINO", "npu");
  config->ClearDecoderProviderOptionsHardwareDeviceType("OpenVINO");
  config->SetDecoderProviderOptionsHardwareDeviceId("OpenVINO", 1);
  config->ClearDecoderProviderOptionsHardwareDeviceId("OpenVINO");
  config->SetDecoderProviderOptionsHardwareVendorId("OpenVINO", 2);
  config->ClearDecoderProviderOptionsHardwareVendorId("OpenVINO");
  config->SetDecoderProviderOptionsHardwareDeviceType("OpenVINO", "cpu");
  config->SetDecoderProviderOptionsHardwareDeviceType("DML", "gpu");
  config->SetDecoderProviderOptionsHardwareDeviceId("DML", 2);
  config->SetDecoderProviderOptionsHardwareVendorId("DML", 1);
#endif
}

TEST(CAPITests, LoadImagesFromPixels) {
  // One opaque 2x1 BGRA image with 3 bytes of row padding, like a Skia kBGRA_8888 bitmap.
  const std::array<uint8_t, 11> pixels{3, 2, 1, 255, 6, 5, 4, 255, 0, 0, 0};
  const void* data[] = {pixels.data()};
  size_t size = pixels.size();
  uint32_t width = 2;
  uint32_t height = 1;
  size_t stride = pixels.size();
  auto images = OgaImages::LoadFromPixels(data, &size, &width, &height, &stride, 1, "BGRA8");
  ASSERT_NE(images.get(), nullptr);

  OgaImages* output = reinterpret_cast<OgaImages*>(1);
  auto expect_error = [&](OgaResult* result) {
    ASSERT_NE(result, nullptr);
    OgaDestroyResult(result);
    EXPECT_EQ(output, nullptr);
    output = reinterpret_cast<OgaImages*>(1);
  };
  expect_error(OgaLoadImagesFromPixels(nullptr, &size, &width, &height, &stride, 1, "BGRA8", &output));
  expect_error(OgaLoadImagesFromPixels(data, &size, &width, nullptr, &stride, 1, "BGRA8", &output));
  expect_error(OgaLoadImagesFromPixels(data, &size, &width, &height, &stride, 0, "BGRA8", &output));
  expect_error(OgaLoadImagesFromPixels(data, &size, &width, &height, &stride, 1, nullptr, &output));
  expect_error(OgaLoadImagesFromPixels(data, &size, &width, &height, &stride, 1, "BGR8", &output));
  size = 7;  // short of the second pixel
  expect_error(OgaLoadImagesFromPixels(data, &size, &width, &height, &stride, 1, "BGRA8", &output));
  size = pixels.size();
  stride = 7;  // less than a row of pixels
  height = 2;
  expect_error(OgaLoadImagesFromPixels(data, &size, &width, &height, &stride, 1, "BGRA8", &output));
  OgaResult* result = OgaLoadImagesFromPixels(data, &size, &width, &height, &stride, 1, "BGRA8", nullptr);
  ASSERT_NE(result, nullptr);
  OgaDestroyResult(result);
}

// Regression test: appending CPU provider should not throw.
// See https://github.com/microsoft/onnxruntime-genai/pull/2179
TEST(CAPITests, AppendCpuProvider) {
#if TEST_PHI2
  auto config = OgaConfig::Create(PHI2_PATH);
  config->ClearProviders();
  config->AppendProvider("cpu");
  auto model = OgaModel::Create(*config);
  ASSERT_NE(model.get(), nullptr);

  // Also test other case variants
  auto config2 = OgaConfig::Create(PHI2_PATH);
  config2->ClearProviders();
  config2->AppendProvider("CPU");
  auto model2 = OgaModel::Create(*config2);
  ASSERT_NE(model2.get(), nullptr);

  auto config3 = OgaConfig::Create(PHI2_PATH);
  config3->ClearProviders();
  config3->AppendProvider("CPUExecutionProvider");
  auto model3 = OgaModel::Create(*config3);
  ASSERT_NE(model3.get(), nullptr);
#endif
}

TEST(CAPITests, TokenizerCAPI) {
#if TEST_PHI2
  auto config = OgaConfig::Create(PHI2_PATH);
  auto model = OgaModel::Create(*config);
  auto tokenizer = OgaTokenizer::Create(*model);

  auto eos_token_ids = tokenizer->GetEosTokenIds();
  ASSERT_EQ(tokenizer->GetBosTokenId(), 50256);
  ASSERT_EQ(tokenizer->GetPadTokenId(), 50256);
  ASSERT_EQ(eos_token_ids.size(), 1);
  ASSERT_EQ(eos_token_ids[0], 50256);

  // Encode single decode single
  {
    const char* input_string = "She sells sea shells by the sea shore.";
    auto input_sequences = OgaSequences::Create();
    tokenizer->Encode(input_string, *input_sequences);

    auto out_string = tokenizer->Decode(input_sequences->SequenceData(0), input_sequences->SequenceCount(0));
    ASSERT_STREQ(input_string, out_string);
  }

  const char* input_strings[] = {
      "This is a test.",
      "Rats are awesome pets!",
      "The quick brown fox jumps over the lazy dog.",
  };

  auto sequences = OgaSequences::Create();

  // Encode all strings
  {
    for (auto& string : input_strings)
      tokenizer->Encode(string, *sequences);
  }

  // Decode one at a time
  for (size_t i = 0; i < sequences->Count(); i++) {
    auto out_string = tokenizer->Decode(sequences->SequenceData(i), sequences->SequenceCount(i));
    std::cout << "Decoded string:" << out_string << std::endl;
    if (strcmp(input_strings[i], out_string) != 0)
      throw std::runtime_error("Token decoding mismatch");
  }

  // Stream Decode one at a time
  for (size_t i = 0; i < sequences->Count(); i++) {
    auto stream = OgaTokenizerStream::Create(*tokenizer);

    auto* sequence = sequences->SequenceData(i);
    std::string stream_result;
    for (size_t j = 0; j < sequences->SequenceCount(i); j++) {
      stream_result += stream->Decode(sequence[j]);
    }
    std::cout << "Stream decoded string:" << stream_result << std::endl;
    if (strcmp(input_strings[i], stream_result.c_str()) != 0)
      throw std::runtime_error("Stream token decoding mismatch");
  }
#endif
}

TEST(CAPITests, TokenizerCreateFromConfigAndPath) {
#if TEST_PHI2
  const char* input_string = "She sells sea shells by the sea shore.";
  auto config = OgaConfig::Create(PHI2_PATH);
  auto tokenizer_from_config = OgaTokenizer::Create(*config);
  auto tokenizer_from_path = OgaTokenizer::Create(PHI2_PATH);

  ASSERT_EQ(tokenizer_from_config->GetBosTokenId(), 50256);
  ASSERT_EQ(tokenizer_from_path->GetBosTokenId(), 50256);

  auto input_sequences = OgaSequences::Create();
  tokenizer_from_config->Encode(input_string, *input_sequences);

  auto out_string = tokenizer_from_path->Decode(input_sequences->SequenceData(0), input_sequences->SequenceCount(0));
  ASSERT_STREQ(input_string, out_string);
#endif
}

TEST(CAPITests, ASRPostProcessorOpaqueResults) {
  auto model = OgaModel::Create(MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", 10);
  auto generator = OgaGenerator::Create(*model, *params);
  auto tokenizer = OgaTokenizer::Create(*model);
  auto plain = OgaTokenizerStream::Create(*tokenizer);
  model.reset();
  auto processor = OgaASRPostProcessor::Create(*generator);
  EXPECT_TRUE(processor->GetNextResults().empty());
  const std::array<int32_t, 4> prompt{0, 0, 0, 52};
  generator->AppendTokens(prompt.data(), prompt.size());
  generator->GenerateNextToken();
  auto* base = OgaASRPostProcessorAsPostProcessor(processor.get());
  ASSERT_NE(base, nullptr);
  OgaCheckResult(OgaPostProcessorProcessNext(base));
  const auto results = processor->GetNextResults();
  ASSERT_EQ(results.size(), 1U);
  const OgaASRPostProcessorResult* result = results[0];
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(processor->GetNextResults()[0], result);
  const std::string expected = plain->Decode(generator->GetNextTokens()[0]);
  EXPECT_STREQ(result->GetText(), expected.c_str());
  EXPECT_EQ(result->GetTimestampResult(), nullptr);
  const auto* native_result = OgaASRPostProcessorGetResult(processor.get(), 0);
  EXPECT_EQ(result, native_result);
  EXPECT_EQ(result->GetText(), OgaASRPostProcessorResultGetText(native_result));
  EXPECT_EQ(OgaASRPostProcessorResultGetTimestampResult(native_result), nullptr);
  EXPECT_EQ(OgaASRPostProcessorResultGetTimestampResult(nullptr), nullptr);
  EXPECT_EQ(OgaASRPostProcessorTimestampResultGetWordCount(nullptr), 0U);
  EXPECT_EQ(OgaASRPostProcessorTimestampResultGetSegmentCount(nullptr), 0U);
  EXPECT_EQ(OgaASRPostProcessorTimestampResultGetTimestampRecord(nullptr, OgaTimestampRecordKind_Words, 0), nullptr);
  EXPECT_EQ(OgaASRPostProcessorTimestampResultGetTimestampRecord(nullptr, OgaTimestampRecordKind_Segments, 0), nullptr);
  EXPECT_EQ(OgaASRPostProcessorGetResult(processor.get(), 1), nullptr);
  generator->GenerateNextToken();
  EXPECT_STREQ(result->GetText(), expected.c_str());
  processor->ProcessNext();
  EXPECT_EQ(processor->GetNextResults()[0]->GetText(), std::string{plain->Decode(generator->GetNextTokens()[0])});
  processor->Finalize();
  processor->Finalize();
  ASSERT_EQ(processor->GetNextResults().size(), 1U);
  EXPECT_STREQ(processor->GetNextResults()[0]->GetText(), "");
  processor->Reset();
  EXPECT_TRUE(processor->GetNextResults().empty());
  processor.reset();
  generator.reset();
}

TEST(CAPITests, ASRPostProcessorBaseLifecycle) {
  auto model = OgaModel::Create(MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", 10);
  auto generator = OgaGenerator::Create(*model, *params);
  auto processor = OgaASRPostProcessor::Create(*generator);
  const auto* asr = processor.get();
  std::unique_ptr<OgaPostProcessor> base{OgaASRPostProcessorAsPostProcessor(processor.release())};
  const std::array<int32_t, 4> prompt{0, 0, 0, 52};
  generator->AppendTokens(prompt.data(), prompt.size());
  generator->GenerateNextToken();
  base->ProcessNext();
  ASSERT_EQ(asr->GetNextResults().size(), 1U);
  base->Finalize();
  ASSERT_EQ(asr->GetNextResults().size(), 1U);
  EXPECT_STREQ(asr->GetNextResults()[0]->GetText(), "");
  base->Reset();
  EXPECT_TRUE(asr->GetNextResults().empty());
  base.reset();
}

TEST(CAPITests, ASRPostProcessorRejectsInvalidCreation) {
  OgaASRPostProcessor* processor = nullptr;
  EXPECT_THROW(OgaCheckResult(OgaCreateASRPostProcessor(nullptr, &processor)), std::runtime_error);
  auto model = OgaModel::Create(MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  auto params = OgaGeneratorParams::Create(*model);
  auto generator = OgaGenerator::Create(*model, *params);
  EXPECT_THROW(OgaCheckResult(OgaCreateASRPostProcessor(generator.get(), nullptr)), std::runtime_error);
  EXPECT_EQ(OgaASRPostProcessorAsPostProcessor(nullptr), nullptr);
  EXPECT_THROW(OgaCheckResult(OgaPostProcessorProcessNext(nullptr)), std::runtime_error);
  EXPECT_THROW(OgaCheckResult(OgaPostProcessorFinalize(nullptr)), std::runtime_error);
  EXPECT_THROW(OgaCheckResult(OgaPostProcessorReset(nullptr)), std::runtime_error);
  EXPECT_NO_THROW(OgaDestroyPostProcessor(nullptr));
}

TEST(CAPITests, EncodeBatchEmptyInputThrows) {
#if TEST_PHI2
  auto model = OgaModel::Create(PHI2_PATH);
  auto tokenizer = OgaTokenizer::Create(*model);

  // EncodeBatch with zero strings should throw, not crash with SIGFPE
  ASSERT_THROW(tokenizer->EncodeBatch(nullptr, 0), std::runtime_error);

  // Invalid pointers with count > 0 should also be rejected deterministically.
  ASSERT_THROW(tokenizer->EncodeBatch(nullptr, 1), std::runtime_error);
  const char* bad_strings[] = {nullptr};
  ASSERT_THROW(tokenizer->EncodeBatch(bad_strings, 1), std::runtime_error);
#endif
}

TEST(CAPITests, TokenizerUpdateOptions) {
#if TEST_PHI2
  auto config = OgaConfig::Create(PHI2_PATH);
  auto model = OgaModel::Create(*config);
  auto tokenizer = OgaTokenizer::Create(*model);

  // Update tokenizer options
  // Note: This simply tests the UpdateOptions API; these options are already set as default.
  {
    const char* keys[] = {"add_special_tokens", "skip_special_tokens"};
    const char* values[] = {"false", "true"};
    tokenizer->UpdateOptions(keys, values, 2);
  }

  // Encode single decode single
  {
    const char* input_string = "She sells sea shells by the sea shore.";
    auto input_sequences = OgaSequences::Create();
    tokenizer->Encode(input_string, *input_sequences);

    auto out_string = tokenizer->Decode(input_sequences->SequenceData(0), input_sequences->SequenceCount(0));
    ASSERT_STREQ(input_string, out_string);
  }

  const char* input_strings[] = {
      "This is a test.",
      "Rats are awesome pets!",
      "The quick brown fox jumps over the lazy dog.",
  };

  auto sequences = OgaSequences::Create();

  // Encode all strings
  {
    for (auto& string : input_strings)
      tokenizer->Encode(string, *sequences);
  }

  // Decode one at a time
  for (size_t i = 0; i < sequences->Count(); i++) {
    auto out_string = tokenizer->Decode(sequences->SequenceData(i), sequences->SequenceCount(i));
    std::cout << "Decoded string:" << out_string << std::endl;
    if (strcmp(input_strings[i], out_string) != 0)
      throw std::runtime_error("Token decoding mismatch");
  }

  // Stream Decode one at a time
  for (size_t i = 0; i < sequences->Count(); i++) {
    auto stream = OgaTokenizerStream::Create(*tokenizer);

    auto* sequence = sequences->SequenceData(i);
    std::string stream_result;
    for (size_t j = 0; j < sequences->SequenceCount(i); j++) {
      stream_result += stream->Decode(sequence[j]);
    }
    std::cout << "Stream decoded string:" << stream_result << std::endl;
    if (strcmp(input_strings[i], stream_result.c_str()) != 0)
      throw std::runtime_error("Stream token decoding mismatch");
  }
#endif
}

namespace {

class LiteralTokenizerApiTest : public testing::Test {
 protected:
  void SetUp() override {
    if (const char* path = std::getenv("ORT_GENAI_LITERAL_TEST_MODEL_PATH"); path && *path) {
      model_path_ = path;
    } else {
#if TEST_PHI2
      model_path_ = PHI2_PATH;
#else
      GTEST_SKIP() << "Set ORT_GENAI_LITERAL_TEST_MODEL_PATH to a staged real model pack.";
#endif
    }
    ASSERT_TRUE(std::filesystem::exists(std::filesystem::path(model_path_) / "genai_config.json"));
    tokenizer_ = OgaTokenizer::Create(model_path_.c_str());
    const char* keys[] = {"skip_special_tokens"};
    const char* values[] = {"false"};
    tokenizer_->UpdateOptions(keys, values, 1);
    for (const char* marker : {"<|endoftext|>", "<|endofprompt|>", "<|assistant|>", "<|end|>", "<|user|>",
                               "<|system|>", "<|tool|>", "<|/tool|>", "<|tool_call|>", "<|/tool_call|>",
                               "<|tool_response|>", "<|tag|>"}) {
      auto sequences = OgaSequences::Create();
      tokenizer_->Encode(marker, *sequences);
      if (sequences->SequenceCount(0) != 1) continue;
      const int32_t id = sequences->SequenceData(0)[0];
      if (std::strcmp(tokenizer_->Decode(&id, 1), marker) == 0) {
        markers_.emplace_back(marker, id);
      }
    }
    ASSERT_FALSE(markers_.empty()) << "The real tokenizer must recognize at least one control marker.";
    legacy_tokenizer_ = OgaTokenizer::Create(model_path_.c_str());
    legacy_tokenizer_->UpdateOptions(keys, values, 1);
    SetLiteral(*tokenizer_, true);
  }

  static void SetLiteral(OgaTokenizer& tokenizer, bool enabled) {
    const char* keys[] = {"literal"};
    const char* values[] = {enabled ? "true" : "false"};
    tokenizer.UpdateOptions(keys, values, 1);
  }

  void ExpectNoControlTokens(const OgaSequences& sequences) const {
    ASSERT_EQ(sequences.Count(), 1);
    const size_t count = sequences.SequenceCount(0);
    ASSERT_GT(count, 0);
    const int32_t* tokens = sequences.SequenceData(0);
    for (const auto& [marker, id] : markers_) {
      EXPECT_EQ(std::find(tokens, tokens + count, id), tokens + count) << marker;
    }
  }

  std::string model_path_;
  std::unique_ptr<OgaTokenizer> tokenizer_;
  std::unique_ptr<OgaTokenizer> legacy_tokenizer_;
  std::vector<std::pair<std::string, int32_t>> markers_;
};

}  // namespace

TEST(CAPITests, TokenizerEncodeRejectsNullArguments) {
  std::unique_ptr<OgaResult> result(OgaTokenizerEncode(nullptr, "control", nullptr));
  ASSERT_NE(result, nullptr);
  EXPECT_NE(std::strlen(OgaResultGetError(result.get())), 0);
}

TEST_F(LiteralTokenizerApiTest, EncodesControlMarkersAsLiteralText) {
  for (const auto& [marker, id] : markers_) {
    SCOPED_TRACE(marker);
    const std::string text = "control " + marker + " control";
    auto sequences = OgaSequences::Create();
    tokenizer_->Encode(text.c_str(), *sequences);
    ASSERT_NO_FATAL_FAILURE(ExpectNoControlTokens(*sequences));
    EXPECT_STREQ(tokenizer_->Decode(sequences->SequenceData(0), sequences->SequenceCount(0)), text.c_str());
  }
}

TEST_F(LiteralTokenizerApiTest, PreservesLegacyEncodingAndOptions) {
  for (const auto& [marker, id] : markers_) {
    SCOPED_TRACE(marker);
    auto literal = OgaSequences::Create();
    tokenizer_->Encode(marker.c_str(), *literal);
    ASSERT_NO_FATAL_FAILURE(ExpectNoControlTokens(*literal));
    auto legacy = OgaSequences::Create();
    legacy_tokenizer_->Encode(marker.c_str(), *legacy);
    ASSERT_EQ(legacy->SequenceCount(0), 1);
    EXPECT_EQ(legacy->SequenceData(0)[0], id);
  }
}

TEST_F(LiteralTokenizerApiTest, EmptyLiteralDoesNotInsertAutomaticTokens) {
  const char* keys[] = {"add_special_tokens"};
  const char* values[] = {"true"};
  tokenizer_->UpdateOptions(keys, values, 1);
  auto sequences = OgaSequences::Create();
  tokenizer_->Encode("", *sequences);
  ASSERT_EQ(sequences->Count(), 1);
  EXPECT_EQ(sequences->SequenceCount(0), 0);
}

TEST_F(LiteralTokenizerApiTest, EmptyLegacyEncodingHasNoTokensWhenDisabled) {
  const char* keys[] = {"add_special_tokens"};
  const char* values[] = {"false"};
  legacy_tokenizer_->UpdateOptions(keys, values, 1);
  auto sequences = OgaSequences::Create();
  legacy_tokenizer_->Encode("", *sequences);
  ASSERT_EQ(sequences->Count(), 1);
  EXPECT_EQ(sequences->SequenceCount(0), 0);
}

TEST_F(LiteralTokenizerApiTest, RejectsInvalidInputWithoutAppendingSequence) {
  auto sequences = OgaSequences::Create();
  tokenizer_->Encode("control", *sequences);
  ASSERT_EQ(sequences->Count(), 1);
  const std::vector<int32_t> expected(sequences->SequenceData(0),
                                      sequences->SequenceData(0) + sequences->SequenceCount(0));
  EXPECT_THROW(tokenizer_->Encode(nullptr, *sequences), std::runtime_error);
  EXPECT_THROW(tokenizer_->Encode("\xff", *sequences), std::runtime_error);
  EXPECT_THROW(tokenizer_->Encode("control\xff", *sequences), std::runtime_error);
  ASSERT_EQ(sequences->Count(), 1);
  EXPECT_EQ(std::vector<int32_t>(sequences->SequenceData(0),
                                 sequences->SequenceData(0) + sequences->SequenceCount(0)),
            expected);
  std::unique_ptr<OgaResult> result(OgaTokenizerEncode(tokenizer_.get(), "control", nullptr));
  ASSERT_NE(result, nullptr);
}

TEST_F(LiteralTokenizerApiTest, ConcurrentLiteralCallsDoNotChangeLegacyRecognition) {
  const auto [marker, id] = markers_.front();
  auto literal_worker = [&] {
    for (int i = 0; i < 32; ++i) {
      auto sequences = OgaSequences::Create();
      ASSERT_NO_THROW(tokenizer_->Encode(marker.c_str(), *sequences));
      ASSERT_NO_FATAL_FAILURE(ExpectNoControlTokens(*sequences));
    }
  };
  auto legacy_worker = [&] {
    for (int i = 0; i < 32; ++i) {
      auto sequences = OgaSequences::Create();
      ASSERT_NO_THROW(legacy_tokenizer_->Encode(marker.c_str(), *sequences));
      ASSERT_EQ(sequences->SequenceCount(0), 1);
      EXPECT_EQ(sequences->SequenceData(0)[0], id);
    }
  };
  std::thread literal_thread(literal_worker);
  std::thread second_literal_thread(literal_worker);
  std::thread legacy_thread(legacy_worker);
  literal_thread.join();
  second_literal_thread.join();
  legacy_thread.join();
}

TEST_F(LiteralTokenizerApiTest, RealModelGeneratesFromLiteralTokens) {
  const char* override_path = std::getenv("ORT_GENAI_LITERAL_GENERATION_MODEL_PATH");
  const std::string generation_path = override_path && *override_path ? override_path : model_path_;
  auto config = OgaConfig::Create(generation_path.c_str());
  config->ClearProviders();
  config->Overlay(R"({"search":{"past_present_share_buffer":false}})");
  auto model = OgaModel::Create(*config);
  auto generation_tokenizer = OgaTokenizer::Create(*model);
  SetLiteral(*generation_tokenizer, true);
  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", 512.0);
  params->SetSearchOptionBool("do_sample", false);
  auto generator = OgaGenerator::Create(*model, *params);
  auto input = OgaSequences::Create();
  generation_tokenizer->Encode("!", *input);
  ASSERT_EQ(input->Count(), 1);
  ASSERT_GT(input->SequenceCount(0), 0);
  EXPECT_STREQ(generation_tokenizer->Decode(input->SequenceData(0), input->SequenceCount(0)), "!");
  generator->AppendTokenSequences(*input);
  const size_t before = OgaGenerator_GetSequenceCount(generator.get(), 0);
  int iterations = 0;
  while (!generator->IsDone() && iterations < 4) {
    generator->GenerateNextToken();
    ++iterations;
  }
  EXPECT_GT(iterations, 0);
  EXPECT_GT(OgaGenerator_GetSequenceCount(generator.get(), 0), before);
}

TEST_F(LiteralTokenizerApiTest, LiteralOptionAcceptsBooleanValuesAndCanBeDisabled) {
  const auto& [marker, id] = markers_.front();
  const char* keys[] = {"literal"};
  for (const char* value : {"false", "true", "0", "1"}) {
    SCOPED_TRACE(value);
    const char* values[] = {value};
    tokenizer_->UpdateOptions(keys, values, 1);
    auto sequences = OgaSequences::Create();
    tokenizer_->Encode(marker.c_str(), *sequences);
    if (std::strcmp(value, "true") == 0 || std::strcmp(value, "1") == 0) {
      ASSERT_NO_FATAL_FAILURE(ExpectNoControlTokens(*sequences));
    } else {
      ASSERT_EQ(sequences->SequenceCount(0), 1);
      EXPECT_EQ(sequences->SequenceData(0)[0], id);
    }
  }
}

TEST_F(LiteralTokenizerApiTest, RejectedOptionUpdatesLeaveModeAndOtherOptionsUnchanged) {
  const char* literal_keys[] = {"literal", "skip_special_tokens"};
  for (const char* value : {"", "yes", "TRUE"}) {
    SCOPED_TRACE(value);
    const char* values[] = {value, "true"};
    EXPECT_THROW(tokenizer_->UpdateOptions(literal_keys, values, 2), std::runtime_error);
  }
  const char* invalid_keys[] = {"literal", "not_a_tokenizer_option"};
  const char* invalid_values[] = {"false", "true"};
  EXPECT_THROW(tokenizer_->UpdateOptions(invalid_keys, invalid_values, 2), std::runtime_error);
  const char* null_keys[] = {"literal", nullptr};
  EXPECT_THROW(tokenizer_->UpdateOptions(null_keys, invalid_values, 2), std::runtime_error);

  const auto& [marker, id] = markers_.front();
  auto sequences = OgaSequences::Create();
  tokenizer_->Encode(marker.c_str(), *sequences);
  ASSERT_NO_FATAL_FAILURE(ExpectNoControlTokens(*sequences));
  EXPECT_STREQ(tokenizer_->Decode(&id, 1), marker.c_str());
}

TEST_F(LiteralTokenizerApiTest, MixedOptionsPreserveAutomaticInsertionWhenLiteralIsDisabled) {
  const char* keys[] = {"literal", "add_special_tokens"};
  const char* values[] = {"true", "true"};
  tokenizer_->UpdateOptions(keys, values, 2);
  const char* legacy_keys[] = {"add_special_tokens"};
  const char* legacy_values[] = {"true"};
  legacy_tokenizer_->UpdateOptions(legacy_keys, legacy_values, 1);

  auto empty = OgaSequences::Create();
  tokenizer_->Encode("", *empty);
  ASSERT_EQ(empty->Count(), 1);
  EXPECT_EQ(empty->SequenceCount(0), 0);
  SetLiteral(*tokenizer_, false);
  const auto& marker = markers_.front().first;
  auto actual = OgaSequences::Create();
  auto expected = OgaSequences::Create();
  tokenizer_->Encode(marker.c_str(), *actual);
  legacy_tokenizer_->Encode(marker.c_str(), *expected);
  ASSERT_GT(expected->SequenceCount(0), 0);
  EXPECT_EQ(std::vector<int32_t>(actual->SequenceData(0), actual->SequenceData(0) + actual->SequenceCount(0)),
            std::vector<int32_t>(expected->SequenceData(0), expected->SequenceData(0) + expected->SequenceCount(0)));
}

TEST_F(LiteralTokenizerApiTest, RejectsNullOptionArraysAndValues) {
  const char* keys[] = {"literal"};
  const char* values[] = {"false"};
  const char* null_values[] = {nullptr};
  EXPECT_THROW(tokenizer_->UpdateOptions(nullptr, values, 1), std::runtime_error);
  EXPECT_THROW(tokenizer_->UpdateOptions(keys, nullptr, 1), std::runtime_error);
  EXPECT_THROW(tokenizer_->UpdateOptions(keys, null_values, 1), std::runtime_error);
  EXPECT_THROW(tokenizer_->UpdateOptions(nullptr, nullptr, 0), std::runtime_error);
  std::unique_ptr<OgaResult> result(OgaUpdateTokenizerOptions(nullptr, keys, values, 1));
  ASSERT_NE(result, nullptr);
  EXPECT_NE(std::strlen(OgaResultGetError(result.get())), 0);
}

TEST_F(LiteralTokenizerApiTest, BatchEncodingUsesTheConfiguredModeAndRetainsPadding) {
  const std::string text = "control " + markers_.front().first + " control";
  const char* strings[] = {text.c_str(), "!"};
  for (OgaTokenizer* tokenizer : {tokenizer_.get(), legacy_tokenizer_.get()}) {
    auto single = OgaSequences::Create();
    tokenizer->Encode(strings[0], *single);
    tokenizer->Encode(strings[1], *single);
    auto batch = tokenizer->EncodeBatch(strings, 2);
    const size_t width = std::max(single->SequenceCount(0), single->SequenceCount(1));
    EXPECT_EQ(batch->Type(), OgaElementType_int32);
    EXPECT_EQ(batch->Shape(), (std::vector<int64_t>{2, static_cast<int64_t>(width)}));
    const auto* ids = static_cast<const int32_t*>(batch->Data());
    ASSERT_NE(ids, nullptr);
    for (size_t i = 0; i < 2; ++i) {
      const size_t count = single->SequenceCount(i);
      EXPECT_EQ(std::vector<int32_t>(ids + i * width, ids + i * width + count),
                std::vector<int32_t>(single->SequenceData(i), single->SequenceData(i) + count));
      for (size_t j = count; j < width; ++j) {
        EXPECT_EQ(ids[i * width + j], tokenizer->GetPadTokenId());
      }
    }
  }
  const char* invalid_strings[] = {text.c_str(), "\xff"};
  OgaTensor* output = nullptr;
  std::unique_ptr<OgaResult> result(OgaTokenizerEncodeBatch(tokenizer_.get(), invalid_strings, 2, &output));
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(output, nullptr);
  EXPECT_NE(std::strlen(OgaResultGetError(result.get())), 0);
}

TEST(CAPITests, ChatTemplate) {
#if TEST_PHI2
  // We load the phi-2 model just to get a tokenizer (phi-2 does not have a chat template)
  auto tokenizer = OgaTokenizer::Create(*OgaModel::Create(PHI2_PATH));

  // Testing phi-4-mini chat template
  const char* messages_json = R"(
    [
      {
        "role": "system",
        "content": "System message",
        "tools": "[{\"name\": \"calculate_sum\", \"description\": \"Calculate the sum of two numbers.\", \"parameters\": {\"a\": {\"type\": \"int\"}, \"b\": {\"type\": \"int\"}}}]"
      },
      {
        "role": "user",
        "content": "Hello, can you call some tools for me?"
      },
      {
        "role": "assistant",
        "content": "Sure, I can calculate the sum for you!"
      }
    ])";

  const char* chat_template = R"({% for message in messages %}{% if message['role'] == 'system' and 'tools' in message and message['tools'] is not none %}{{ '<|' + message['role'] + '|>' + message['content'] + '<|tool|>' + message['tools'] + '<|/tool|>' + '<|end|>' }}{% else %}{{ '<|' + message['role'] + '|>' + message['content'] + '<|end|>' }}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>' }}{% else %}{{ eos_token }}{% endif %})";

  // From HuggingFace Python output for 'microsoft/Phi-4-mini-instruct'
  const char* expected_output =
      "<|system|>System message<|tool|>[{\"name\": \"calculate_sum\", \"description\": \"Calculate the sum of two numbers.\", \"parameters\": {\"a\": {\"type\": \"int\"}, \"b\": {\"type\": \"int\"}}}]<|/tool|><|end|><|user|>"
      "Hello, can you call some tools for me?<|end|><|assistant|>Sure, I can calculate the sum for you!<|end|><|assistant|>";

  auto out_string = tokenizer->ApplyChatTemplate(chat_template, messages_json, nullptr, true);
  ASSERT_STREQ(expected_output, out_string);

  const char* kwargs_template =
      "{% if enable_thinking is defined and not enable_thinking %}NO_THINK{% else %}THINK{% endif %}"
      "|{{ reasoning_effort }}|{{ level }}";
  const char* template_kwargs =
      R"({"enable_thinking":false,"reasoning_effort":"low","level":2})";
  const char* option_keys[] = {"chat_template_kwargs"};
  const char* option_values[] = {template_kwargs};
  tokenizer->UpdateOptions(option_keys, option_values, 1);
  auto kwargs_output = tokenizer->ApplyChatTemplate(
      kwargs_template, messages_json, nullptr, true);
  ASSERT_STREQ("NO_THINK|low|2", kwargs_output);

  option_values[0] = "{}";
  tokenizer->UpdateOptions(option_keys, option_values, 1);
  auto cleared_output = tokenizer->ApplyChatTemplate(
      "{% if enable_thinking is defined %}SET{% else %}CLEARED{% endif %}",
      messages_json, nullptr, true);
  ASSERT_STREQ("CLEARED", cleared_output);

  option_values[0] = template_kwargs;
  tokenizer->UpdateOptions(option_keys, option_values, 1);
  auto reapplied_output = tokenizer->ApplyChatTemplate(
      kwargs_template, messages_json, nullptr, true);
  ASSERT_STREQ("NO_THINK|low|2", reapplied_output);

#endif
}

TEST(CAPITests, AppendTokensToSequence) {
#if TEST_PHI2
  auto model = OgaModel::Create(PHI2_PATH);
  auto tokenizer = OgaTokenizer::Create(*model);

  const char* input_strings[] = {
      "This is a test.",
      "Rats are awesome pets!",
      "The quick brown fox jumps over the lazy dog.",
  };

  auto sequences = OgaSequences::Create();
  auto appended_sequences = OgaSequences::Create();

  // Encode all strings
  {
    for (auto& string : input_strings)
      tokenizer->Encode(string, *sequences);
  }

  // Append token sequence to another sequence
  // Basically create a copy
  for (size_t i = 0; i < sequences->Count(); i++) {
    auto* sequence = sequences->SequenceData(i);
    appended_sequences->Append(sequence, sequences->SequenceCount(i));
  }
  // All sequences should be copied
  EXPECT_EQ(appended_sequences->Count(), sequences->Count());

  // Compare each token in each sequence
  for (int i = 0; i < sequences->Count(); i++) {
    auto* sequence = sequences->SequenceData(i);
    auto* appended_sequence = appended_sequences->SequenceData(i);
    EXPECT_EQ(sequences->SequenceCount(i), appended_sequences->SequenceCount(i));

    for (size_t j = 0; j < sequences->SequenceCount(i); j++) {
      EXPECT_EQ(sequence[j], appended_sequence[j]);
    }
  }
#endif
}

TEST(CAPITests, SequencesOutOfBoundsAccess) {
  auto sequences = OgaSequences::Create();

  std::vector<int32_t> tokens{100, 200, 300};
  sequences->Append(tokens.data(), tokens.size());

  ASSERT_EQ(sequences->Count(), 1u);
  EXPECT_EQ(sequences->SequenceCount(0), tokens.size());
  EXPECT_NE(sequences->SequenceData(0), nullptr);

  // Indices outside the stored range return empty results.
  EXPECT_EQ(sequences->SequenceCount(1), 0u);
  EXPECT_EQ(sequences->SequenceData(1), nullptr);
  EXPECT_EQ(sequences->SequenceCount(1000), 0u);
  EXPECT_EQ(sequences->SequenceData(1000), nullptr);
}

TEST(CAPITests, MaxLength) {
  // Batch size 1 case
  std::vector<int32_t> input_ids_0{1, 2, 3, 5, 8};
  std::vector<int32_t> input_ids_1{13, 21, 34, 55, 89};

  int max_length = 7;

  // To generate this file:
  // python convert_generation.py --model_type gpt2 -m hf-internal-testing/tiny-random-gpt2 --output tiny_gpt2_greedysearch_fp16.onnx --use_gpu --max_length 20
  // And copy the resulting gpt2_init_past_fp32.onnx file into these two files (as it's the same for gpt2)

  auto model = OgaModel::Create(MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");

  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", max_length);

  auto generator = OgaGenerator::Create(*model, *params);
  generator->AppendTokens(input_ids_0.data(), input_ids_0.size());
  EXPECT_THROW(generator->AppendTokens(input_ids_1.data(), input_ids_1.size()), std::runtime_error);

#if !USE_DML
  // Batch size 3 case
  std::vector<int32_t> input_ids_2{1, 2, 3, 5, 8, 13, 21, 34, 55, 89,
                                   0, 0, 0, 52, 104, 52, 53, 54, 55, 56,
                                   0, 0, 195, 731, 731, 195, 64, 45, 23, 12};
  params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", max_length);
  params->SetSearchOption("batch_size", 3);

  generator = OgaGenerator::Create(*model, *params);
  EXPECT_THROW(generator->AppendTokens(input_ids_2.data(), input_ids_2.size()), std::runtime_error);
#endif
}

// DML doesn't support batch_size > 1
// TODO: WebGPU should support batch_size > 1, investigate why it's failing
TEST(CAPITests, EndToEndPhiBatch) {
#if TEST_PHI2
  if (!test_utils::IsEngineTestsEnabled()) {
    GTEST_SKIP() << "Skipping batch test for DML/WebGPU";
  }
  auto model = OgaModel::Create(PHI2_PATH);
  auto tokenizer = OgaTokenizer::Create(*model);

  const char* input_strings[] = {
      "This is a test.",
      "Rats are awesome pets!",
      "The quick brown fox jumps over the lazy dog.",
  };

  auto input_sequences = OgaSequences::Create();
  for (auto& string : input_strings)
    tokenizer->Encode(string, *input_sequences);

  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", 40);
  params->SetSearchOption("batch_size", 3);

  auto generator = OgaGenerator::Create(*model, *params);
  generator->AppendTokenSequences(*input_sequences);

  while (!generator->IsDone()) {
    generator->GenerateNextToken();
  }

  // Decode The Batch
  for (size_t i = 0; i < 3; i++) {
    auto out_string = tokenizer->Decode(generator->GetSequenceData(i), generator->GetSequenceCount(i));
    std::cout << "Decoded string:" << out_string << std::endl;
  }

  // Verify outputs match expected outputs
  std::vector<int32_t> expected_output{
      1212, 318, 257, 1332, 13, 50256, 50256, 50256, 50256, 50256, 198, 50280, 2, 16926, 1330, 1635, 10412, 6617, 278, 6335, 32994, 21857, 13849, 38665, 82, 21815, 1108, 9557, 40755, 27446, 2417, 6381, 6, 7131, 6, 14870, 31314, 21411, 46009, 3974,
      49, 1381, 389, 7427, 17252, 0, 50256, 50256, 50256, 50256, 198, 50284, 37811, 628, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256,
      464, 2068, 7586, 21831, 18045, 625, 262, 16931, 3290, 13, 198, 50284, 37811, 628, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256};

  for (size_t i = 0; i < 3; i++) {
    const auto sequence_length = generator->GetSequenceCount(i);
    const auto* sequence_data = generator->GetSequenceData(i);

    ASSERT_LE(sequence_length, 40);

    const auto* expected_output_start = &expected_output[i * 40];
    EXPECT_TRUE(0 == std::memcmp(expected_output_start, sequence_data, sequence_length * sizeof(int32_t)));
  }
#endif
}

// Every ORT tensor is batch*beam wide: Run receives a [batch_size, sequence]
// prompt buffer and DefaultInputIDs expands it over beams. These graphs declare
// fixed dimensions so a mis-sized tensor fails to bind.
TEST(CAPITests, MarianBatchIOContract) {
  auto model = OgaModel::Create(MODEL_PATH "marian-batch");

  // One token per row; MarianState::Run appends eos, giving a width of 2.
  const std::array<int32_t, 1> first{5};
  const std::array<int32_t, 1> second{7};
  auto sequences = OgaSequences::Create();
  sequences->Append(first.data(), first.size());
  sequences->Append(second.data(), second.size());

  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("batch_size", 2);

  auto generator = OgaGenerator::Create(*model, *params);
  generator->AppendTokenSequences(*sequences);
  generator->GenerateNextToken();

  EXPECT_EQ(generator->GetSequenceCount(0), generator->GetSequenceCount(1));
}

// The decoder turns each row's attention-mask sum into its selected token.
// Unequal prompt lengths therefore validate both per-row EOS insertion and
// the actual mask values rather than only tensor dimensions.
TEST(CAPITests, MarianBatchAttentionMaskValues) {
  auto model = OgaModel::Create(MODEL_PATH "marian-batch-values");

  const std::array<int32_t, 1> first{5};
  const std::array<int32_t, 2> second{7, 8};
  auto sequences = OgaSequences::Create();
  sequences->Append(first.data(), first.size());
  sequences->Append(second.data(), second.size());

  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("batch_size", 2);

  auto generator = OgaGenerator::Create(*model, *params);
  generator->AppendTokenSequences(*sequences);
  const auto generated_start = generator->TokenCount();
  generator->GenerateNextToken();

  ASSERT_EQ(generated_start, 2U);
  ASSERT_GT(generator->GetSequenceCount(0), generated_start);
  ASSERT_GT(generator->GetSequenceCount(1), generated_start);
  EXPECT_EQ(generator->GetSequenceData(0)[generated_start], 2);
  EXPECT_EQ(generator->GetSequenceData(1)[generated_start], 3);
}

// Beam search makes every graph tensor batch*beam wide. The prompt length is
// load-bearing: at two tokens the correct sequence width is 3 and sizing the
// prompt buffer by batch*beam gives 4, so the fixture rejects the regression.
TEST(CAPITests, MarianBatchWithBeamsIOContract) {
  auto model = OgaModel::Create(MODEL_PATH "marian-batch-beams");

  const std::array<int32_t, 2> first{5, 6};
  const std::array<int32_t, 2> second{7, 8};
  auto sequences = OgaSequences::Create();
  sequences->Append(first.data(), first.size());
  sequences->Append(second.data(), second.size());

  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("batch_size", 2);

  auto generator = OgaGenerator::Create(*model, *params);
  generator->AppendTokenSequences(*sequences);
  generator->GenerateNextToken();
  ASSERT_FALSE(generator->IsDone());
  auto logits = generator->GetLogits();
  EXPECT_EQ(logits->Shape(), (std::vector<int64_t>{4, 1, 32001}));
  generator->GenerateNextToken();

  auto next_tokens = generator->GetNextTokens();
  constexpr std::array<int32_t, 4> expected_tokens{2, 2, 4, 4};
  ASSERT_EQ(next_tokens.size(), expected_tokens.size());
  for (size_t beam = 0; beam < expected_tokens.size(); ++beam)
    EXPECT_EQ(next_tokens[beam], expected_tokens[beam]) << "beam " << beam;
  EXPECT_THROW(OgaASRPostProcessor::Create(*generator), std::runtime_error);
}

TEST(CAPITests, EndToEndPhi) {
#if TEST_PHI2
  auto model = OgaModel::Create(PHI2_PATH);
  auto tokenizer = OgaTokenizer::Create(*model);

  const char* input_string = "This is a test.";
  auto input_sequence = OgaSequences::Create();
  tokenizer->Encode(input_string, *input_sequence);

  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", 40);

  auto generator = OgaGenerator::Create(*model, *params);
  generator->AppendTokenSequences(*input_sequence);

  while (!generator->IsDone()) {
    generator->GenerateNextToken();
  }

  // Decode The Batch
  auto out_string = tokenizer->Decode(generator->GetSequenceData(0), generator->GetSequenceCount(0));
  std::cout << "Decoded string:" << out_string << std::endl;

  // Verify outputs match expected outputs
  std::vector<int32_t> expected_output{
      1212, 318, 257, 1332, 13, 198, 50280, 2, 16926, 1330, 1635, 10412, 6617, 278,
      6335, 32994, 21857, 13849, 38665, 82, 21815, 1108, 9557, 40755, 27446, 2417,
      6381, 6, 7131, 6, 14870, 31314, 21411, 46009, 3974, 82, 1039, 889, 263, 3684};

  const auto sequence_length = generator->GetSequenceCount(0);
  const auto* sequence_data = generator->GetSequenceData(0);

  ASSERT_LE(sequence_length, 40);

  const auto* expected_output_start = &expected_output[0];
  EXPECT_TRUE(0 == std::memcmp(expected_output_start, sequence_data, sequence_length * sizeof(int32_t)));
#endif
}

TEST(CAPITests, EndToEndPhiEOSPAD) {
#if TEST_PHI2
  auto model = OgaModel::Create(PHI2_PATH);
  auto tokenizer = OgaTokenizer::Create(*model);

  const char* input_string = "This is a test.<|endoftext|>";
  auto input_sequence = OgaSequences::Create();
  tokenizer->Encode(input_string, *input_sequence);

  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", 40);

  auto generator = OgaGenerator::Create(*model, *params);
  generator->AppendTokenSequences(*input_sequence);

  ASSERT_EQ(static_cast<int>(params->GetSearchNumber("max_length")), 40);
  ASSERT_EQ(params->GetSearchBool("early_stopping"), true);
  ASSERT_EQ(static_cast<int>(generator->TokenCount()), static_cast<int>(generator->GetSequenceCount(0)));

  while (!generator->IsDone()) {
    generator->GenerateNextToken();
  }

  // Decode The Batch
  auto out_string = tokenizer->Decode(generator->GetSequenceData(0), generator->GetSequenceCount(0));
  std::cout << "Decoded string:" << out_string << std::endl;

  // Verify outputs match expected outputs
  std::vector<int32_t> expected_output{
      1212, 318, 257, 1332, 13, 50256, 198, 198, 198, 198, 4010, 4420, 43168, 15666,
      10503, 82, 26268, 11451, 12735, 82, 19445, 427, 278, 49292, 3087, 26762, 5101,
      14453, 5421, 278, 829, 319, 8378, 8378, 10257, 82, 1028, 1028, 16219, 263};

  const auto sequence_length = generator->GetSequenceCount(0);
  const auto* sequence_data = generator->GetSequenceData(0);

  ASSERT_LE(sequence_length, 40);
  ASSERT_EQ(static_cast<int>(generator->TokenCount()), static_cast<int>(generator->GetSequenceCount(0)));

  const auto* expected_output_start = &expected_output[0];
  EXPECT_TRUE(0 == std::memcmp(expected_output_start, sequence_data, sequence_length * sizeof(int32_t)));
#endif
}

TEST(CAPITests, LoadModelFromMemory) {
#if TEST_PHI2

  std::string model_path = std::string(PHI2_PATH) + "/model.onnx";
  std::ifstream model_file(model_path, std::ios::binary | std::ios::ate);
  ASSERT_TRUE(model_file.is_open()) << "Failed to open model file: " << model_path;
  std::streamsize size = model_file.tellg();
  model_file.seekg(0, std::ios::beg);
  std::vector<std::byte> model_data(size);
  model_file.read(reinterpret_cast<char*>(model_data.data()), size);

  auto config = OgaConfig::Create(PHI2_PATH);
  config->AddModelData("model.onnx", model_data);
  auto model = OgaModel::Create(*config);
  config->RemoveModelData("model.onnx");
  auto tokenizer = OgaTokenizer::Create(*model);

  const char* input_string = "This is a test.";
  auto input_sequence = OgaSequences::Create();
  tokenizer->Encode(input_string, *input_sequence);

  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", 40);

  auto generator = OgaGenerator::Create(*model, *params);
  generator->AppendTokenSequences(*input_sequence);

  while (!generator->IsDone()) {
    generator->GenerateNextToken();
  }

  // Decode The Batch
  auto out_string = tokenizer->Decode(generator->GetSequenceData(0), generator->GetSequenceCount(0));
  std::cout << "Decoded string:" << out_string << std::endl;

  // Verify outputs match expected outputs
  std::vector<int32_t> expected_output{
      1212, 318, 257, 1332, 13, 198, 50280, 2, 16926, 1330, 1635, 10412, 6617, 278,
      6335, 32994, 21857, 13849, 38665, 82, 21815, 1108, 9557, 40755, 27446, 2417,
      6381, 6, 7131, 6, 14870, 31314, 21411, 46009, 3974, 82, 1039, 889, 263, 3684};

  const auto sequence_length = generator->GetSequenceCount(0);
  const auto* sequence_data = generator->GetSequenceData(0);

  ASSERT_LE(sequence_length, 40);

  const auto* expected_output_start = &expected_output[0];
  EXPECT_TRUE(0 == std::memcmp(expected_output_start, sequence_data, sequence_length * sizeof(int32_t)));
#endif
}

TEST(CAPITests, Tensor_And_AddExtraInput) {
  // Create a [3 4] shaped tensor
  std::array<float, 12> data{0, 1, 2, 3,
                             10, 11, 12, 13,
                             20, 21, 22, 23};
  std::vector<int64_t> shape{3, 4};  // Use vector so we can easily compare for equality later

  auto tensor = OgaTensor::Create(data.data(), shape.data(), shape.size(), OgaElementType_float32);

  EXPECT_EQ(tensor->Data(), data.data());
  EXPECT_EQ(tensor->Shape(), shape);
  EXPECT_EQ(tensor->Type(), OgaElementType_float32);

  auto model = OgaModel::Create(MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");

  auto params = OgaGeneratorParams::Create(*model);

  auto generator = OgaGenerator::Create(*model, *params);

  generator->SetModelInput("test_input", *tensor);
}

TEST(CAPITests, SetInputsRejectsImagesAfterFirstPrompt) {
  auto model = OgaModel::Create(MODEL_PATH "lfm2-vl");
  auto processor = OgaMultiModalProcessor::Create(*model);
  const std::string image_path = std::string(MODEL_PATH) + "../images/cars.jpg";
  const std::array<const char*, 1> image_paths{image_path.c_str()};
  auto images = OgaImages::Load(image_paths);
  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", 2048);
  auto generator = OgaGenerator::Create(*model, *params);
  generator->SetInputs(*processor->ProcessImages("<image>Describe this image.", images.get()));
  generator->GenerateNextToken();
  const size_t length = generator->GetSequenceCount(0);

  auto later_image = processor->ProcessImages("<image>And this one?", images.get());
  try {
    generator->SetInputs(*later_image);
    FAIL() << "SetInputs accepted an image after the first prompt";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("Only a generator's first inputs can carry images or audio"),
              std::string::npos)
        << e.what();
  }
  EXPECT_EQ(generator->GetSequenceCount(0), length);

  auto later_text = processor->ProcessImages("And now?");
  generator->SetInputs(*later_text);
  EXPECT_EQ(generator->GetSequenceCount(0), length + static_cast<size_t>(later_text->Get("input_ids")->Shape()[1]));
}

TEST(CAPITests, Logging) {
  // Trivial test to ensure the API builds properly
  Oga::SetLogBool("enabled", true);
  Oga::SetLogString("filename", nullptr);  // If we had a filename set, this would stop logging to the file and go back to the console
  Oga::SetLogBool("enabled", false);
}

// DML doesn't support GPT attention
#if !USE_DML
TEST(CAPITests, GreedySearchGptFp32CAPI) {
  std::vector<int64_t> input_ids_shape{2, 4};
  std::vector<int32_t> input_ids{0, 0, 0, 52, 0, 0, 195, 731};

  std::vector<int32_t> expected_output{
      0, 0, 0, 52, 204, 204, 204, 204, 204, 204,
      0, 0, 195, 731, 731, 114, 114, 114, 114, 114};

  auto batch_size = static_cast<int>(input_ids_shape[0]);
  int max_length = 10;

  // To generate this file:
  // python convert_generation.py --model_type gpt2 -m hf-internal-testing/tiny-random-gpt2 --output tiny_gpt2_greedysearch_fp16.onnx --use_gpu --max_length 20
  // And copy the resulting gpt2_init_past_fp32.onnx file into these two files (as it's the same for gpt2)

  auto model = OgaModel::Create(MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", max_length);
  params->SetSearchOption("batch_size", batch_size);

  auto generator = OgaGenerator::Create(*model, *params);
  generator->AppendTokens(input_ids.data(), input_ids.size());
  while (!generator->IsDone()) {
    generator->GenerateNextToken();
  }

  // Verify outputs match expected outputs
  for (int i = 0; i < batch_size; i++) {
    const auto sequence_length = generator->GetSequenceCount(i);
    const auto* sequence_data = generator->GetSequenceData(i);

    ASSERT_LE(sequence_length, max_length);

    const auto* expected_output_start = &expected_output[i * max_length];
    EXPECT_TRUE(0 == std::memcmp(expected_output_start, sequence_data, sequence_length * sizeof(int32_t)));
  }
}
#endif

TEST(CAPITests, GetOutputCAPI) {
  std::vector<int64_t> input_ids_shape{2, 4};
  std::vector<int32_t> input_ids{0, 0, 0, 52, 0, 0, 195, 731};

  int batch_size = static_cast<int>(input_ids_shape[0]);
  int max_length = 10;

  // To generate this file:
  // python convert_generation.py --model_type gpt2 -m hf-internal-testing/tiny-random-gpt2 --output tiny_gpt2_greedysearch_fp16.onnx --use_gpu --max_length 20
  // And copy the resulting gpt2_init_past_fp32.onnx file into these two files (as it's the same for gpt2)

  auto model = OgaModel::Create(MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");

  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", max_length);
  params->SetSearchOption("batch_size", batch_size);

  auto generator = OgaGenerator::Create(*model, *params);
  generator->AppendTokens(input_ids.data(), input_ids.size());

  // check prompt
  // full logits has shape [2, 4, 1000]. Sample 1 for every 200 tokens and the expected sampled logits has shape [2, 4, 5]
  std::vector<float> expected_sampled_logits_prompt{0.29694548f, 0.00955007f, 0.0430819f, 0.10063869f, 0.0437237f,
                                                    0.27329233f, 0.00841076f, -0.1060291f, 0.11328877f, 0.13369876f,
                                                    0.30323744f, 0.0545997f, 0.03894716f, 0.11702324f, 0.0410665f,
                                                    -0.12675379f, -0.04443946f, 0.14492269f, 0.03021223f, -0.03212897f,
                                                    0.29694548f, 0.00955007f, 0.0430819f, 0.10063869f, 0.0437237f,
                                                    0.27329233f, 0.00841076f, -0.1060291f, 0.11328877f, 0.13369876f,
                                                    -0.04699047f, 0.17915794f, 0.20838135f, 0.10888482f, -0.00277808f,
                                                    0.2938929f, -0.10538938f, -0.00226692f, 0.12050669f, -0.10622668f};

  auto prompt_logits_ptr = generator->GetOutput("logits");
  auto prompt_logits = static_cast<float*>(prompt_logits_ptr->Data());
  int num_prompt_outputs_to_check = 40;
  int sample_size = 200;
  float tolerance = 0.001f;
  // Verify outputs match expected outputs
  for (int i = 0; i < num_prompt_outputs_to_check; i++) {
    EXPECT_NEAR(expected_sampled_logits_prompt[i], prompt_logits[i * sample_size], tolerance);
  }

  generator->GenerateNextToken();
  generator->GenerateNextToken();
  // check for the 1st token generation
  // full logits has shape [2, 1, 1000]. Sample 1 for every 200 tokens and the expected sampled logits has shape [2, 1, 5]
  std::vector<float> expected_sampled_logits_token_gen{0.03742531f, -0.05752287f, 0.14159015f, 0.04210977f, -0.1484456f,
                                                       0.3041716f, -0.08701379f, -0.03778192f, 0.07471392f, -0.02049096f};

  auto token_gen_logits_ptr = generator->GetOutput("logits");
  auto token_gen_logits = static_cast<float*>(token_gen_logits_ptr->Data());
  int num_token_gen_outputs_to_check = 10;

  for (int i = 0; i < num_token_gen_outputs_to_check; i++) {
    EXPECT_NEAR(expected_sampled_logits_token_gen[i], token_gen_logits[i * sample_size], tolerance);
  }
}

TEST(CAPITests, GetLogitsCAPI) {
  std::vector<int64_t> input_ids_shape{2, 4};
  std::vector<int32_t> input_ids{0, 0, 0, 52, 0, 0, 195, 731};

  int batch_size = static_cast<int>(input_ids_shape[0]);
  int max_length = 10;

  auto model = OgaModel::Create(MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");

  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", max_length);
  params->SetSearchOption("batch_size", batch_size);

  auto generator = OgaGenerator::Create(*model, *params);
  generator->AppendTokens(input_ids.data(), input_ids.size());

  // check prompt generation, GetLogits() returns last token logits
  // full logits has shape [2, 1, 1000]. Sample 1 for every 200 tokens and the expected sampled logits has shape [2, 1, 5]
  std::vector<float> expected_sampled_logits_prompt{-0.12675379f, -0.04443946f, 0.14492269f, 0.03021223f, -0.03212897f,
                                                    0.2938929f, -0.10538938f, -0.00226692f, 0.12050669f, -0.10622668f};

  auto prompt_logits_ptr = generator->GetLogits();
  auto prompt_logits = reinterpret_cast<float*>(prompt_logits_ptr->Data());
  int num_prompt_outputs_to_check = 10;
  int sample_size = 200;
  float tolerance = 0.001f;
  // Verify outputs match expected outputs
  for (int i = 0; i < num_prompt_outputs_to_check; i++) {
    EXPECT_NEAR(expected_sampled_logits_prompt[i], prompt_logits[i * sample_size], tolerance);
  }

  generator->GenerateNextToken();
  // check for the 1st token generation
  // full logits has shape [2, 1, 1000]. Sample 1 for every 200 tokens and the expected sampled logits has shape [2, 1, 5]
  std::vector<float> expected_sampled_logits_token_gen{0.03742531f, -0.05752287f, 0.14159015f, 0.04210977f, -0.1484456f,
                                                       0.3041716f, -0.08701379f, -0.03778192f, 0.07471392f, -0.02049096f};

  auto token_gen_logits_ptr = generator->GetLogits();
  auto token_gen_logits = reinterpret_cast<float*>(token_gen_logits_ptr->Data());
  int num_token_gen_outputs_to_check = 10;

  for (int i = 0; i < num_token_gen_outputs_to_check; i++) {
    EXPECT_NEAR(expected_sampled_logits_token_gen[i], token_gen_logits[i * sample_size], tolerance);
  }
}

TEST(CAPITests, SetLogitsCAPI) {
  std::vector<int64_t> input_ids_shape{2, 4};
  std::vector<int32_t> input_ids{0, 0, 0, 52, 0, 0, 195, 731};

  int batch_size = static_cast<int>(input_ids_shape[0]);
  int max_length = 10;

  auto model = OgaModel::Create(MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");

  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", max_length);
  params->SetSearchOption("batch_size", batch_size);

  auto generator = OgaGenerator::Create(*model, *params);
  generator->AppendTokens(input_ids.data(), input_ids.size());

  std::vector<float> expected_sampled_logits_prompt{0.29694548f, 0.00955007f, 0.0430819f, 0.10063869f, 0.0437237f};
  std::vector<float> dummy_logits(2 * 1000, 0.0f);
  for (int i = 0; i < dummy_logits.size(); i++) {
    dummy_logits[i] = expected_sampled_logits_prompt[i % expected_sampled_logits_prompt.size()];
  }
  std::vector<int64_t> dummy_logits_shape{2, 1, 1000};
  auto logits = OgaTensor::Create(dummy_logits.data(), dummy_logits_shape.data(), dummy_logits_shape.size(), OgaElementType_float32);
  auto raw_logits = generator->GetLogits();
  generator->SetLogits(*logits);
  auto retrieved_logits = generator->GetLogits();
  auto retrieved_data = reinterpret_cast<float*>(retrieved_logits->Data());
  for (int i = 0; i < dummy_logits.size(); i++) {
    EXPECT_EQ(dummy_logits[i], retrieved_data[i]);
  }
}

TEST(CAPITests, SetTerminate) {
#if TEST_PHI2

  auto GeneratorSetTerminateCall = [](OgaGenerator* generator) {
    // Set Terminate
    generator->SetRuntimeOption("terminate_session", "1");
  };

  auto GenerateOutput = [](OgaGenerator* generator, std::unique_ptr<OgaTokenizerStream> stream) {
    EXPECT_THROW({
      while (!generator->IsDone()) {
        generator->GenerateNextToken();
      } }, std::runtime_error);
  };

  auto model = OgaModel::Create(PHI2_PATH);
  auto tokenizer = OgaTokenizer::Create(*model);
  auto stream = OgaTokenizerStream::Create(*tokenizer);

  const char* input_string = "She sells sea shells by the sea shore.";
  auto input_sequences = OgaSequences::Create();
  tokenizer->Encode(input_string, *input_sequences);
  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", 40);

  auto generator = OgaGenerator::Create(*model, *params);
  generator->AppendTokenSequences(*input_sequences);
  EXPECT_EQ(generator->IsSessionTerminated(), false);
  std::vector<std::thread> threads;
  threads.push_back(std::thread(GenerateOutput, generator.get(), std::move(stream)));
  threads.push_back(std::thread(GeneratorSetTerminateCall, generator.get()));

  for (auto& th : threads) {
    th.join();  // Wait for each thread to finish
  }
  EXPECT_EQ(generator->IsSessionTerminated(), true);
  // Unset terminate
  generator->SetRuntimeOption("terminate_session", "0");
  EXPECT_EQ(generator->IsSessionTerminated(), false);
#endif
}

TEST(CAPITests, EngineTerminalTokenId) {
  auto config = OgaConfig::Create(MODEL_PATH "engine/synthetic-paged");
  config->Overlay(R"({"model":{"eos_token_id":[0,2]}})");
  auto model = OgaModel::Create(*config);
  auto engine = OgaEngine::Create(*model);
  auto buffer = engine->CreateEventBuffer(1);
  const auto check_terminal = [](const OgaEngineEvent& event,
                                 std::optional<int32_t> expected) {
    int32_t terminal_token_id = 42;
    OgaCheckResult(OgaEngineEventGetTerminalTokenId(&event, &terminal_token_id));
    EXPECT_EQ(terminal_token_id, expected.value_or(-1));
    EXPECT_EQ(event.TerminalTokenId(), expected);
  };

  for (const int32_t eos : {0, 2}) {
    SCOPED_TRACE(::testing::Message() << "EOS " << eos);
    auto request = engine->CreateRequest();
    // The fixture predicts (first token + last token + prompt length) % 64.
    const std::array<int32_t, 2> prompt =
        eos == 0 ? std::array<int32_t, 2>{31, 31}
                 : std::array<int32_t, 2>{0, 0};
    request->BeginTurn(prompt);
    ASSERT_EQ(engine->Run(*buffer), 1u);
    const auto* event = buffer->Get(0);
    ASSERT_NE(event, nullptr);
    EXPECT_EQ(event->Flags(), OgaEngineEventFlag_TurnFinished);
    EXPECT_EQ(event->FinishReason(), OgaFinishReason_Eos);
    check_terminal(*event, eos);
    EXPECT_EQ(event->Usage().PromptTokens(), prompt.size());
    EXPECT_EQ(event->Usage().GeneratedTokens(), 0u);
    request->Close();
  }

  auto request = engine->CreateRequest();
  auto options = request->CreateTurnOptions();
  options->SetMaxGeneratedTokens(2);
  const std::array<int32_t, 3> prompt{2, 3, 4};
  request->BeginTurn(prompt, options.get());
  ASSERT_EQ(engine->Run(*buffer), 1u);
  const auto* token_event = buffer->Get(0);
  ASSERT_NE(token_event, nullptr);
  EXPECT_EQ(token_event->Flags(), OgaEngineEventFlag_Token);
  EXPECT_EQ(token_event->Token(), 9);
  check_terminal(*token_event, std::nullopt);

  ASSERT_EQ(engine->Run(*buffer), 1u);
  const auto* limited = buffer->Get(0);
  ASSERT_NE(limited, nullptr);
  EXPECT_EQ(limited->Flags(),
            OgaEngineEventFlag_Token | OgaEngineEventFlag_TurnFinished);
  EXPECT_EQ(limited->Token(), 15);
  EXPECT_EQ(limited->FinishReason(), OgaFinishReason_MaxGeneratedTokens);
  check_terminal(*limited, std::nullopt);
  EXPECT_EQ(limited->Usage().PromptTokens(), prompt.size());
  EXPECT_EQ(limited->Usage().GeneratedTokens(), 2u);

  const std::array<int32_t, 1> continuation{5};
  const auto turn_id = request->BeginTurn(continuation);
  ASSERT_TRUE(request->CancelTurn(turn_id));
  ASSERT_EQ(engine->Run(*buffer), 1u);
  const auto* cancelled = buffer->Get(0);
  ASSERT_NE(cancelled, nullptr);
  EXPECT_EQ(cancelled->Flags(), OgaEngineEventFlag_TurnFinished);
  EXPECT_EQ(cancelled->FinishReason(), OgaFinishReason_Cancelled);
  check_terminal(*cancelled, std::nullopt);
  EXPECT_EQ(cancelled->Usage().PromptTokens(), continuation.size());
  EXPECT_EQ(cancelled->Usage().GeneratedTokens(), 0u);
}

TEST(CAPITests, EngineRequestTurnAndEventContracts) {
  auto model = OgaModel::Create(MODEL_PATH "engine/synthetic-paged");
  auto engine = OgaEngine::Create(*model);
  auto capabilities = engine->GetCapabilities();
  EXPECT_EQ(capabilities->ConfiguredMaxBatchSize(), 8u);
  EXPECT_EQ(capabilities->MaxScheduledTokens(), 2048u);
  EXPECT_EQ(capabilities->MaxRequestLength(), 128u);
  EXPECT_EQ(OgaEngineCapabilitiesGetMaxRequestLength(nullptr), 0u);
  std::exception_ptr off_thread_capabilities_error;
  std::thread off_owner_capabilities_thread([&] {
    try {
      static_cast<void>(engine->GetCapabilities());
    } catch (...) {
      off_thread_capabilities_error = std::current_exception();
    }
  });
  off_owner_capabilities_thread.join();
  ASSERT_NE(off_thread_capabilities_error, nullptr);
  EXPECT_THROW(std::rethrow_exception(off_thread_capabilities_error), std::runtime_error);
  auto session_options = OgaRequestOptions::Create();
  session_options->SetMaxSessionTokens(16);
  auto request = engine->CreateRequest(session_options.get());
  const std::array<int32_t, 3> input_tokens{2, 3, 4};

  auto turn_options = request->CreateTurnOptions();
  turn_options->SetMaxGeneratedTokens(1);
  EXPECT_EQ(request->BeginTurn(input_tokens, turn_options.get()), 1u);
  const auto event = RunOne(*engine);
  EXPECT_EQ(event.request, request.get());
  EXPECT_EQ(event.turn_id, 1u);
  EXPECT_EQ(event.flags,
            OgaEngineEventFlag_Token | OgaEngineEventFlag_TurnFinished);
  EXPECT_EQ(event.finish_reason, OgaFinishReason_MaxGeneratedTokens);
  EXPECT_EQ(event.prompt_tokens, input_tokens.size());
  EXPECT_EQ(event.generated_tokens, 1u);
  EXPECT_EQ(event.cached_prompt_tokens, 0u);

  const std::array<int32_t, 1> discarded_continuation{5};
  const auto discarded_turn =
      request->BeginTurn(discarded_continuation, turn_options.get());
  EXPECT_EQ(discarded_turn, 2u);
  EXPECT_EQ(RunOne(*engine).turn_id, discarded_turn);

  request->RewindToStartOfTurn(discarded_turn);
  EXPECT_FALSE(engine->HasPendingRequests());

  const std::array<int32_t, 1> continuation{6};
  const auto second_turn = request->BeginTurn(continuation);
  EXPECT_EQ(second_turn, 3u);
  EXPECT_TRUE(request->CancelTurn(second_turn));
  EXPECT_FALSE(request->CancelTurn(second_turn));
  const auto cancelled = RunOne(*engine);
  EXPECT_EQ(cancelled.request, request.get());
  EXPECT_EQ(cancelled.turn_id, second_turn);
  EXPECT_EQ(cancelled.flags, OgaEngineEventFlag_TurnFinished);
  EXPECT_EQ(cancelled.finish_reason, OgaFinishReason_Cancelled);

  std::unique_ptr<OgaResult> null_rewind_result{
      OgaRequestRewindToStartOfTurn(nullptr, 1)};
  ASSERT_NE(null_rewind_result, nullptr);
  EXPECT_NE(
      std::string(null_rewind_result->GetError()).find("request must not be null"),
      std::string::npos);

  auto request_options = OgaRequestOptions::Create();
  request_options->SetMaxSessionTokens(8);
  auto options_request = engine->CreateRequest(request_options.get());
  options_request->Close();

  // Omitting the option (or clearing it with zero) uses the configured default within the Engine ceiling.
  request_options->SetMaxSessionTokens(0);
  auto default_limit_request = engine->CreateRequest(request_options.get());
  default_limit_request->Close();

  auto excessive_request_options = OgaRequestOptions::Create();
  excessive_request_options->SetMaxSessionTokens(129);
  try {
    static_cast<void>(
        engine->CreateRequest(excessive_request_options.get()));
    FAIL() << "Expected max_session_tokens above the Engine ceiling to fail.";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(
        std::string(error.what()).find("max_session_tokens (129)"),
        std::string::npos);
    EXPECT_NE(
        std::string(error.what()).find("max_request_length (128)"),
        std::string::npos);
  }

  auto owner_thread_request = engine->CreateRequest();
  auto owner_thread_options = owner_thread_request->CreateTurnOptions();
  OgaResult* create_options_result{};
  OgaResult* set_options_result{};
  std::thread off_owner_thread([&] {
    OgaTurnOptions* unused_options{};
    create_options_result =
        OgaRequestCreateTurnOptions(owner_thread_request.get(), &unused_options);
    set_options_result =
        OgaTurnOptionsSetMaxGeneratedTokens(owner_thread_options.get(), 1);
  });
  off_owner_thread.join();
  std::unique_ptr<OgaResult> owned_create_options_result{create_options_result};
  std::unique_ptr<OgaResult> owned_set_options_result{set_options_result};
  ASSERT_NE(owned_create_options_result, nullptr);
  ASSERT_NE(owned_set_options_result, nullptr);
  EXPECT_NE(std::string(owned_create_options_result->GetError()).find("owner thread"),
            std::string::npos);
  EXPECT_NE(std::string(owned_set_options_result->GetError()).find("owner thread"),
            std::string::npos);
  owner_thread_request->Close();

  auto validation_request = engine->CreateRequest();
  auto validation_options = validation_request->CreateTurnOptions();

  std::unique_ptr<OgaResult> null_stop_strings_result{
      OgaTurnOptionsSetStopStrings(validation_options.get(), nullptr)};
  ASSERT_NE(null_stop_strings_result, nullptr);
  EXPECT_NE(
      std::string(null_stop_strings_result->GetError()).find("stop_strings must not be null"),
      std::string::npos);
  validation_request->Close();

  OgaRequest* abandoned_created{};
  OgaCheckResult(OgaEngineCreateRequest(
      engine.get(), nullptr, &abandoned_created));
  ASSERT_NE(abandoned_created, nullptr);
  OgaDestroyRequest(abandoned_created);
  EXPECT_FALSE(engine->HasPendingRequests());

  OgaRequest* abandoned_queued{};
  OgaCheckResult(OgaEngineCreateRequest(
      engine.get(), nullptr, &abandoned_queued));
  ASSERT_NE(abandoned_queued, nullptr);
  uint64_t abandoned_turn_id{};
  OgaCheckResult(OgaRequestBeginTurn(
      abandoned_queued, nullptr, input_tokens.data(),
      input_tokens.size(), &abandoned_turn_id));
  EXPECT_EQ(abandoned_turn_id, 1u);
  OgaDestroyRequest(abandoned_queued);
  EXPECT_FALSE(engine->HasPendingRequests());

  auto idle_buffer = engine->CreateEventBuffer(1);
  EXPECT_EQ(engine->Run(*idle_buffer), 0u);
  EXPECT_EQ(idle_buffer->Count(), 0u);
  EXPECT_EQ(idle_buffer->Get(0), nullptr);
}

TEST(CAPITests, EngineFormattedPromptAdmissionContracts) {
  auto model = OgaModel::Create(MODEL_PATH "engine/synthetic-paged");
  auto engine = OgaEngine::Create(*model);
  auto request = engine->CreateRequest();
  auto options = request->CreateTurnOptions();
  options->SetMaxGeneratedTokens(1);
  auto other = engine->CreateRequest();
  auto foreign_options = other->CreateTurnOptions();
  EXPECT_THROW(request->BeginTurn("ABC", foreign_options.get()), std::runtime_error);
  const char invalid_utf8[]{static_cast<char>(0xff), '\0'};
  EXPECT_THROW(request->BeginTurn(invalid_utf8, options.get()), std::runtime_error);
  EXPECT_THROW(request->BeginTurn(nullptr, options.get()), std::runtime_error);
  std::exception_ptr owner_error;
  std::thread thread([&] {
    try {
      request->BeginTurn("ABC", options.get());
    } catch (...) {
      owner_error = std::current_exception();
    }
  });
  thread.join();
  ASSERT_NE(owner_error, nullptr);
  EXPECT_THROW(std::rethrow_exception(owner_error), std::runtime_error);
  EXPECT_EQ(request->BeginTurn("ABC", options.get()), 1u);
  EXPECT_EQ(RunOne(*engine).turn_id, 1u);
  request->Close();
  other->Close();
}

TEST(CAPITests, EngineMaxRequestLengthUsesResolvedCacheCapacity) {
  auto config = OgaConfig::Create(MODEL_PATH "engine/synthetic-paged");
  config->Overlay(R"({
    "search":{"max_length":4},
    "engine":{"dynamic_batching":{"num_blocks":2}}
  })");
  auto model = OgaModel::Create(*config);
  auto engine = OgaEngine::Create(*model);

  auto capabilities = engine->GetCapabilities();
  EXPECT_EQ(capabilities->MaxRequestLength(), 9u);

  auto request_options = OgaRequestOptions::Create();
  request_options->SetMaxSessionTokens(8);
  EXPECT_NO_THROW(engine->CreateRequest(request_options.get()));

  request_options->SetMaxSessionTokens(9);
  auto boundary_request = engine->CreateRequest(request_options.get());
  const std::array<int32_t, 8> fitting_prompt{2, 3, 4, 5, 6, 7, 8, 9};
  const auto boundary_turn = boundary_request->BeginTurn(fitting_prompt);
  EXPECT_TRUE(boundary_request->CancelTurn(boundary_turn));
  const auto boundary_event = RunOne(*engine);
  EXPECT_EQ(boundary_event.flags, OgaEngineEventFlag_TurnFinished);
  EXPECT_EQ(boundary_event.finish_reason, OgaFinishReason_Cancelled);

  auto full_request = engine->CreateRequest(request_options.get());
  const std::array<int32_t, 9> full_prompt{2, 3, 4, 5, 6, 7, 8, 9, 10};
  EXPECT_THROW(full_request->BeginTurn(full_prompt), std::runtime_error);

  request_options->SetMaxSessionTokens(10);
  EXPECT_THROW(engine->CreateRequest(request_options.get()), std::runtime_error);
}

TEST(CAPITests, EngineTurnOptionsGenerationPolicy) {
  auto model = OgaModel::Create(MODEL_PATH "engine/synthetic-paged");
  auto engine = OgaEngine::Create(*model);
  const std::array<int32_t, 3> input_tokens{2, 3, 4};

  const auto run_turn = [&](OgaRequest& request, const OgaTurnOptions* options,
                            std::span<const int32_t> tokens) {
    request.BeginTurn(tokens, options);
    std::vector<int32_t> generated;
    auto buffer = engine->CreateEventBuffer(8);
    for (int step = 0; step < 64; ++step) {
      const size_t count = engine->Run(*buffer);
      bool finished = false;
      for (size_t i = 0; i < count; ++i) {
        const auto* event = buffer->Get(i);
        if (event->Flags() & OgaEngineEventFlag_Token) {
          generated.push_back(event->Token());
        }
        finished = finished || (event->Flags() & OgaEngineEventFlag_TurnFinished) != 0;
      }
      if (finished) {
        break;
      }
    }
    return generated;
  };

  // Every scalar is accepted, and the same seed on the same prompt reproduces exactly.
  struct SampledRequest {
    std::unique_ptr<OgaRequest> request;
    std::unique_ptr<OgaTurnOptions> options;
  };
  const auto sampled_request = [&](uint64_t seed) {
    SampledRequest sampled{engine->CreateRequest(), nullptr};
    sampled.options = sampled.request->CreateTurnOptions();
    sampled.options->SetDoSample(true);
    sampled.options->SetTemperature(0.8f);
    sampled.options->SetTopP(0.9f);
    sampled.options->SetTopK(4);
    sampled.options->SetRepetitionPenalty(1.1f);
    sampled.options->SetNoRepeatNgramSize(0);
    sampled.options->SetMinGeneratedTokens(2);
    sampled.options->SetMaxGeneratedTokens(4);
    sampled.options->SetSeed(seed);
    return sampled;
  };

  {
    // Zero is an ordinary deterministic seed.
    auto first = sampled_request(0);
    const auto reference =
        run_turn(*first.request, first.options.get(), input_tokens);
    EXPECT_GE(reference.size(), 2u);
    EXPECT_LE(reference.size(), 4u);

    auto second = sampled_request(0);
    EXPECT_EQ(run_turn(*second.request, second.options.get(), input_tokens),
              reference);

    // Reset removes every option, so the next turn is plain model-default generation.
    auto third = sampled_request(0);
    third.options->Reset();
    third.options->SetMaxGeneratedTokens(4);
    const auto defaults =
        run_turn(*third.request, third.options.get(), input_tokens);
    EXPECT_EQ(defaults.size(), 4u);

    // ClearSeed is always valid and simply removes the pending reseed.
    EXPECT_NO_THROW(first.options->ClearSeed());

    first.request->Close();
    second.request->Close();
    third.request->Close();
  }

  // An explicitly set scalar that contradicts the resolved greedy policy is rejected at admission,
  // before the Request is mutated, rather than silently taking the top logit.
  {
    auto request = engine->CreateRequest();
    auto turn_options = request->CreateTurnOptions();
    turn_options->SetDoSample(false);
    turn_options->SetTopK(40);
    try {
      request->BeginTurn(input_tokens, turn_options.get());
      FAIL() << "Expected a contradictory sampling scalar to be rejected.";
    } catch (const std::runtime_error& error) {
      EXPECT_NE(std::string(error.what()).find("contradict it: top_k"), std::string::npos);
    }

    // top_k == 1 alongside do_sample == false says the same thing twice, so it is accepted and the
    // turn selects the top logit.
    turn_options->SetTopK(1);
    turn_options->SetMaxGeneratedTokens(1);
    EXPECT_EQ(request->BeginTurn(input_tokens, turn_options.get()), 1u);
    request->Close();
  }

  // Guidance setters validate the request shape immediately and leave the prior configuration
  // untouched when they reject it.
  {
    auto request = engine->CreateRequest();
    auto turn_options = request->CreateTurnOptions();
    std::unique_ptr<OgaResult> incomplete{
        OgaTurnOptionsSetGuidance(turn_options.get(), "regex", "")};
    ASSERT_NE(incomplete, nullptr);
    std::unique_ptr<OgaResult> unsupported{
        OgaTurnOptionsSetGuidance(turn_options.get(), "xml_schema", "<x/>")};
    ASSERT_NE(unsupported, nullptr);
    EXPECT_NE(std::string(unsupported->GetError()).find("Unsupported guidance type"),
              std::string::npos);
    // Clearing guidance is always valid and makes the turn unguided.
    EXPECT_NO_THROW(turn_options->ClearGuidance());
    turn_options->SetMaxGeneratedTokens(1);
    EXPECT_EQ(request->BeginTurn(input_tokens, turn_options.get()), 1u);
    request->Close();
  }
}

TEST(CAPITests, EngineTurnOptionsDelimitedGuidanceSetters) {
  auto config = OgaConfig::Create(MODEL_PATH "engine/synthetic-paged");
  auto model = OgaModel::Create(*config);
  auto engine = OgaEngine::Create(*model);
  auto request = engine->CreateRequest();
  auto options = request->CreateTurnOptions();
  constexpr const char* grammar = "start: \"ok\"";

  auto expect_error = [](OgaResult* result) {
    std::unique_ptr<OgaResult> error{result};
    EXPECT_NE(error, nullptr);
  };

  expect_error(OgaTurnOptionsSetDelimitedGuidance(nullptr, 11, 12, grammar));
  expect_error(OgaTurnOptionsSetDelimitedGuidance(options.get(), 11, 12, nullptr));
  expect_error(OgaTurnOptionsSetDelimitedGuidance(options.get(), -1, 12, grammar));
  expect_error(OgaTurnOptionsSetDelimitedGuidance(options.get(), 11, 11, grammar));
  expect_error(OgaTurnOptionsSetDelimitedGuidance(options.get(), 11, 12, ""));

  // Both C and C++ entry points accept and copy a nonempty grammar. Invalid replacements leave
  // the delimited configuration in place, so switching to whole-turn guidance still fails.
  EXPECT_NO_THROW(options->SetDelimitedGuidance(11, 12, grammar));
  expect_error(OgaTurnOptionsSetDelimitedGuidance(options.get(), 11, 11, grammar));
  expect_error(OgaTurnOptionsSetGuidance(options.get(), "regex", "ok"));
  EXPECT_NO_THROW(options->SetDelimitedGuidance(13, 14, grammar));

  options->ClearGuidance();
  EXPECT_NO_THROW(options->SetGuidance("regex", "ok"));
  expect_error(OgaTurnOptionsSetDelimitedGuidance(options.get(), 11, 12, grammar));

  options->Reset();
  EXPECT_NO_THROW(options->SetDelimitedGuidance(11, 12, grammar));
  options->ClearGuidance();
  EXPECT_NO_THROW(options->SetGuidance("regex", "ok"));
  request->Close();
}

// A model whose own search defaults keep every turn greedy silently overrides an explicit
// do_sample. The caller cannot see those defaults through the options handle, so admission rejects
// the turn and names the model-supplied cause instead of quietly selecting the top logit. One
// representative model default is enough here; the full matrix of greedy-keeping defaults is
// covered by the core turn-policy tests and by the Python surface.
TEST(CAPITests, EngineTurnOptionsRejectDoSampleUnderModelGreedyDefaults) {
  const std::array<int32_t, 3> input_tokens{2, 3, 4};

  auto config = OgaConfig::Create(MODEL_PATH "engine/synthetic-paged");
  config->Overlay(R"({"search": {"top_k": 1}})");
  auto model = OgaModel::Create(*config);
  auto engine = OgaEngine::Create(*model);
  auto request = engine->CreateRequest();
  auto turn_options = request->CreateTurnOptions();
  turn_options->SetDoSample(true);
  turn_options->SetMaxGeneratedTokens(2);
  try {
    request->BeginTurn(input_tokens, turn_options.get());
    FAIL() << "Expected an explicit do_sample to be rejected.";
  } catch (const std::runtime_error& error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("do_sample=true"), std::string::npos) << message;
    EXPECT_NE(message.find("search.top_k = 1"), std::string::npos) << message;
  }

  // Nothing was mutated, so overriding the field the message names admits the same Request.
  turn_options->SetTopK(4);
  turn_options->SetTemperature(0.8f);
  EXPECT_EQ(request->BeginTurn(input_tokens, turn_options.get()), 1u);
  request->Close();
}

// A model configured for beam search is rejected when the Request is created, rather than silently
// decoding a single beam. The message names the overlay route, so this test takes it.
TEST(CAPITests, EngineCreateRequestRejectsModelBeamSearch) {
  auto config = OgaConfig::Create(MODEL_PATH "engine/synthetic-paged");
  config->Overlay(R"({"search": {"num_beams": 4}})");
  auto model = OgaModel::Create(*config);
  auto engine = OgaEngine::Create(*model);

  try {
    static_cast<void>(engine->CreateRequest());
    FAIL() << "Expected a model-configured num_beams != 1 to be rejected.";
  } catch (const std::runtime_error& error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("search.num_beams"), std::string::npos) << message;
    EXPECT_NE(message.find("overlay"), std::string::npos) << message;
  }

  auto cleared_config = OgaConfig::Create(MODEL_PATH "engine/synthetic-paged");
  cleared_config->Overlay(R"({"search": {"num_beams": 4}})");
  cleared_config->Overlay(R"({"search": {"num_beams": 1}})");
  auto cleared_model = OgaModel::Create(*cleared_config);
  auto cleared_engine = OgaEngine::Create(*cleared_model);
  auto request = cleared_engine->CreateRequest();
  auto turn_options = request->CreateTurnOptions();
  turn_options->SetMaxGeneratedTokens(1);
  EXPECT_EQ(request->BeginTurn(std::array<int32_t, 3>{2, 3, 4}, turn_options.get()), 1u);
  request->Close();
}

TEST(CAPITests, EngineTurnOptionsStopStrings) {
  auto model = OgaModel::Create(MODEL_PATH "engine/synthetic-paged");
  auto engine = OgaEngine::Create(*model);
  const std::array<int32_t, 3> input_tokens{2, 3, 4};

  // An empty array is a valid configuration: it clears/disables stop strings rather than throwing.
  {
    auto request = engine->CreateRequest();
    auto turn_options = request->CreateTurnOptions();
    auto empty = OgaStringArray::Create();
    EXPECT_NO_THROW(turn_options->SetStopStrings(*empty));
    request->Close();
  }

  // Bounds and UTF-8 validation happen immediately, at set time, using the same contract
  // StopStringMatcher enforces -- not deferred to the next BeginTurn.
  {
    auto request = engine->CreateRequest();
    auto turn_options = request->CreateTurnOptions();
    auto invalid_entry = OgaStringArray::Create();
    invalid_entry->Add("");
    EXPECT_THROW(turn_options->SetStopStrings(*invalid_entry), std::runtime_error);

    auto too_many = OgaStringArray::Create();
    for (int i = 0; i < 17; ++i) {
      too_many->Add(("s" + std::to_string(i)).c_str());
    }
    EXPECT_THROW(turn_options->SetStopStrings(*too_many), std::runtime_error);

    const std::string per_entry(Generators::kMaxStopStringTotalBytes /
                                    Generators::kMaxStopStringCount,
                                'x');
    auto maximum_bytes = OgaStringArray::Create();
    for (size_t i = 0; i < Generators::kMaxStopStringCount; ++i) {
      maximum_bytes->Add(per_entry.c_str());
    }
    EXPECT_NO_THROW(turn_options->SetStopStrings(*maximum_bytes));

    // Validation precedes assignment: after a valid matching configuration is installed, rejecting
    // an oversized replacement must leave that prior configuration active.
    auto matching = OgaStringArray::Create();
    matching->Add("CD");
    turn_options->SetStopStrings(*matching);
    auto excessive_bytes = OgaStringArray::Create();
    for (size_t i = 0; i + 1 < Generators::kMaxStopStringCount; ++i) {
      excessive_bytes->Add(per_entry.c_str());
    }
    const std::string final_oversized_entry(per_entry.size() + 1, 'x');
    excessive_bytes->Add(final_oversized_entry.c_str());
    EXPECT_THROW(turn_options->SetStopStrings(*excessive_bytes), std::runtime_error);

    turn_options->SetMaxGeneratedTokens(1);
    EXPECT_EQ(request->BeginTurn(input_tokens, turn_options.get()), 1u);
    const auto event = RunOne(*engine);
    EXPECT_EQ(event.token, 9);  // "CD"
    EXPECT_EQ(event.finish_reason, OgaFinishReason_StopString);
    EXPECT_EQ(event.matched_stop_string_index, 0);
    request->Close();
  }

  // Reusing and destroying the array after SetStopStrings returns cannot affect the options: the
  // strings are copied immediately.
  {
    auto request = engine->CreateRequest();
    auto turn_options = request->CreateTurnOptions();
    {
      auto transient = OgaStringArray::Create();
      transient->Add("UNREACHABLE_STOP");
      turn_options->SetStopStrings(*transient);
    }
    turn_options->SetMaxGeneratedTokens(1);
    EXPECT_EQ(request->BeginTurn(input_tokens, turn_options.get()), 1u);
    const auto event = RunOne(*engine);
    EXPECT_EQ(event.request, request.get());
    // The configured stop string never appears in this model's decoded output, so the turn ends on
    // the ordinary max-generated-tokens limit with no matched index, exactly like a request with no
    // stop strings at all.
    EXPECT_EQ(event.finish_reason, OgaFinishReason_MaxGeneratedTokens);
    EXPECT_FALSE(event.matched_stop_string_index.has_value());
    request->Close();
  }

  // A stop-enabled turn is not rejected just because this dynamic-batching Engine could support
  // speculative draft verification: only static batching and an active draft proposal reject it.
  {
    auto request = engine->CreateRequest();
    auto turn_options = request->CreateTurnOptions();
    auto stop_strings = OgaStringArray::Create();
    stop_strings->Add("STOP");
    turn_options->SetStopStrings(*stop_strings);
    EXPECT_NO_THROW(request->BeginTurn(input_tokens, turn_options.get()));
    request->Close();
  }
}

TEST(CAPITests, EngineBulkRunAndReusableStorage) {
  auto model = OgaModel::Create(MODEL_PATH "engine/synthetic-paged");
  auto engine = OgaEngine::Create(*model);
  const std::array<int32_t, 3> input_tokens{2, 3, 4};

  const auto create_one_token_request = [&] {
    auto request = engine->CreateRequest();
    auto turn_options = request->CreateTurnOptions();
    turn_options->SetMaxGeneratedTokens(1);
    request->BeginTurn(input_tokens, turn_options.get());
    return request;
  };

  auto first = create_one_token_request();
  auto second = create_one_token_request();

  std::unique_ptr<OgaResult> null_out_result{
      OgaCreateEngineEventBuffer(engine.get(), 1, nullptr)};
  ASSERT_NE(null_out_result, nullptr);
  EXPECT_NE(
      std::string(null_out_result->GetError()).find("out must not be null"),
      std::string::npos);

  OgaEngineEventBuffer* unused_buffer{};
  std::unique_ptr<OgaResult> null_engine_result{
      OgaCreateEngineEventBuffer(nullptr, 1, &unused_buffer)};
  ASSERT_NE(null_engine_result, nullptr);
  EXPECT_EQ(unused_buffer, nullptr);
  EXPECT_NE(
      std::string(null_engine_result->GetError()).find("engine must not be null"),
      std::string::npos);

  OgaEngineEventBuffer* off_thread_buffer{};
  OgaResult* off_thread_create_result{};
  std::thread create_off_owner([&] {
    off_thread_create_result =
        OgaCreateEngineEventBuffer(engine.get(), 1, &off_thread_buffer);
  });
  create_off_owner.join();
  std::unique_ptr<OgaResult> owned_off_thread_create_result{
      off_thread_create_result};
  ASSERT_NE(owned_off_thread_create_result, nullptr);
  EXPECT_EQ(off_thread_buffer, nullptr);
  EXPECT_NE(
      std::string(owned_off_thread_create_result->GetError()).find("owner thread"),
      std::string::npos);

  auto zero_capacity_buffer = engine->CreateEventBuffer(0);
  EXPECT_EQ(engine->Run(*zero_capacity_buffer), 0u);
  EXPECT_TRUE(engine->HasPendingRequests());

  std::unique_ptr<OgaResult> null_buffer_result{
      OgaEngineRun(engine.get(), nullptr)};
  ASSERT_NE(null_buffer_result, nullptr);
  EXPECT_NE(
      std::string(null_buffer_result->GetError()).find("buffer must not be null"),
      std::string::npos);

  auto buffer = engine->CreateEventBuffer(1);
  OgaResult* off_thread_run_result{};
  std::thread run_off_owner([&] {
    off_thread_run_result = OgaEngineRun(engine.get(), buffer.get());
  });
  run_off_owner.join();
  std::unique_ptr<OgaResult> owned_off_thread_run_result{
      off_thread_run_result};
  ASSERT_NE(owned_off_thread_run_result, nullptr);
  EXPECT_NE(
      std::string(owned_off_thread_run_result->GetError()).find("owner thread"),
      std::string::npos);
  EXPECT_EQ(buffer->Count(), 0u);
  EXPECT_TRUE(engine->HasPendingRequests());

  std::unique_ptr<OgaResult> null_run_engine_result{
      OgaEngineRun(nullptr, buffer.get())};
  ASSERT_NE(null_run_engine_result, nullptr);
  EXPECT_NE(
      std::string(null_run_engine_result->GetError()).find("engine must not be null"),
      std::string::npos);
  EXPECT_TRUE(engine->HasPendingRequests());
  EXPECT_EQ(buffer->Count(), 0u);

  auto other_engine = OgaEngine::Create(*model);
  std::unique_ptr<OgaResult> wrong_engine_result{
      OgaEngineRun(other_engine.get(), buffer.get())};
  ASSERT_NE(wrong_engine_result, nullptr);
  EXPECT_NE(
      std::string(wrong_engine_result->GetError()).find("Engine that created it"),
      std::string::npos);
  EXPECT_EQ(buffer->Count(), 0u);

  EXPECT_TRUE(first->CancelTurn(1));
  EXPECT_TRUE(second->CancelTurn(1));

  OgaCheckResult(OgaEngineRun(engine.get(), buffer.get()));
  ASSERT_EQ(OgaEngineEventBufferGetCount(buffer.get()), 1u);
  EXPECT_EQ(OgaEngineEventBufferGetCount(nullptr), 0u);
  EXPECT_EQ(OgaEngineEventBufferGet(nullptr, 0), nullptr);
  EXPECT_EQ(OgaEngineEventBufferGet(buffer.get(), 1), nullptr);

  const OgaEngineEvent* first_event =
      OgaEngineEventBufferGet(buffer.get(), 0);
  ASSERT_NE(first_event, nullptr);

  const OgaRequest* borrowed_request{};
  OgaEngineEventFlags flags{};
  uint64_t turn_id{};
  int32_t token{};
  OgaFinishReason finish_reason{};
  OgaErrorCode error_code{};
  const OgaTurnUsage* usage{};
  OgaCheckResult(OgaEngineEventGetRequest(first_event, &borrowed_request));
  OgaCheckResult(OgaEngineEventGetFlags(first_event, &flags));
  OgaCheckResult(OgaEngineEventGetTurnId(first_event, &turn_id));
  OgaCheckResult(OgaEngineEventGetToken(first_event, &token));
  OgaCheckResult(OgaEngineEventGetFinishReason(first_event, &finish_reason));
  OgaCheckResult(OgaEngineEventGetErrorCode(first_event, &error_code));
  OgaCheckResult(OgaEngineEventGetUsage(first_event, &usage));
  EXPECT_EQ(borrowed_request, first.get());
  EXPECT_EQ(flags, OgaEngineEventFlag_TurnFinished);
  EXPECT_EQ(turn_id, 1u);
  EXPECT_EQ(finish_reason, OgaFinishReason_Cancelled);
  EXPECT_EQ(error_code, OgaErrorCode_None);
  ASSERT_NE(usage, nullptr);

  uint64_t prompt_tokens{};
  uint64_t generated_tokens{};
  uint64_t cached_prompt_tokens{};
  OgaCheckResult(OgaTurnUsageGetPromptTokens(usage, &prompt_tokens));
  OgaCheckResult(OgaTurnUsageGetGeneratedTokens(usage, &generated_tokens));
  OgaCheckResult(
      OgaTurnUsageGetCachedPromptTokens(usage, &cached_prompt_tokens));
  EXPECT_EQ(prompt_tokens, input_tokens.size());
  EXPECT_EQ(generated_tokens, 0u);
  EXPECT_EQ(cached_prompt_tokens, 0u);

  std::unique_ptr<OgaResult> null_event_result{
      OgaEngineEventGetFlags(nullptr, &flags)};
  ASSERT_NE(null_event_result, nullptr);
  EXPECT_EQ(flags, OgaEngineEventFlag_None);
  std::unique_ptr<OgaResult> null_event_out_result{
      OgaEngineEventGetFlags(first_event, nullptr)};
  ASSERT_NE(null_event_out_result, nullptr);
  std::unique_ptr<OgaResult> null_usage_result{
      OgaTurnUsageGetPromptTokens(nullptr, &prompt_tokens)};
  ASSERT_NE(null_usage_result, nullptr);
  EXPECT_EQ(prompt_tokens, 0u);

  std::unique_ptr<OgaResult> populated_wrong_engine_result{
      OgaEngineRun(other_engine.get(), buffer.get())};
  ASSERT_NE(populated_wrong_engine_result, nullptr);
  EXPECT_EQ(buffer->Count(), 1u);
  EXPECT_EQ(buffer->Get(0), first_event);
  EXPECT_EQ(&buffer->Get(0)->Request()->get(), first.get());

  OgaCheckResult(OgaEngineRun(engine.get(), buffer.get()));
  ASSERT_EQ(OgaEngineEventBufferGetCount(buffer.get()), 1u);
  EXPECT_EQ(&buffer->Get(0)->Request()->get(), second.get());

  first->Close();
  second->Close();

  auto reusable_request = engine->CreateRequest();
  auto reusable_turn_options = reusable_request->CreateTurnOptions();
  reusable_turn_options->SetMaxGeneratedTokens(2);
  reusable_request->BeginTurn(input_tokens, reusable_turn_options.get());
  auto reusable_buffer = engine->CreateEventBuffer(1);

  ASSERT_EQ(engine->Run(*reusable_buffer), 1u);
  const OgaEngineEvent* reusable = reusable_buffer->Get(0);
  ASSERT_NE(reusable, nullptr);
  EXPECT_EQ(&reusable->Request()->get(), reusable_request.get());

  ASSERT_EQ(engine->Run(*reusable_buffer), 1u);
  EXPECT_EQ(&reusable_buffer->Get(0)->Request()->get(), reusable_request.get());
  EXPECT_NE(
      reusable_buffer->Get(0)->Flags() & OgaEngineEventFlag_TurnFinished,
      0u);
  reusable_request->Close();
}

TEST(CAPITests, EngineCppRunReturnsBorrowedBufferViews) {
  auto model = OgaModel::Create(MODEL_PATH "engine/synthetic-paged");
  auto engine = OgaEngine::Create(*model);
  const std::array<int32_t, 3> input_tokens{2, 3, 4};

  const auto create_request = [&] {
    auto request = engine->CreateRequest();
    auto turn_options = request->CreateTurnOptions();
    turn_options->SetMaxGeneratedTokens(1);
    request->BeginTurn(input_tokens, turn_options.get());
    return request;
  };
  auto first = create_request();
  auto second = create_request();

  auto buffer = engine->CreateEventBuffer(4);
  ASSERT_EQ(engine->Run(*buffer), 2u);
  ASSERT_EQ(buffer->Count(), 2u);
  ASSERT_NE(buffer->Get(0), nullptr);
  ASSERT_NE(buffer->Get(1), nullptr);
  EXPECT_EQ(&buffer->Get(0)->Request()->get(), first.get());
  EXPECT_EQ(&buffer->Get(1)->Request()->get(), second.get());
  EXPECT_EQ(buffer->Get(2), nullptr);

  first->Close();
  second->Close();
}

TEST(CAPITests, EngineRetainsModelAfterPublicHandleRelease) {
  OgaModel* model{};
  ASSERT_EQ(
      OgaCreateModel(MODEL_PATH "engine/synthetic-paged", &model),
      nullptr);
  ASSERT_NE(model, nullptr);

  OgaEngine* engine{};
  ASSERT_EQ(OgaCreateEngine(model, &engine), nullptr);
  ASSERT_NE(engine, nullptr);

  OgaDestroyModel(model);
  model = nullptr;

  bool has_pending_requests = true;
  EXPECT_EQ(
      OgaEngineHasPendingRequests(engine, &has_pending_requests),
      nullptr);
  EXPECT_FALSE(has_pending_requests);

  OgaEngineEventBuffer* buffer{};
  EXPECT_EQ(
      OgaCreateEngineEventBuffer(engine, 1, &buffer),
      nullptr);
  ASSERT_NE(buffer, nullptr);
  EXPECT_EQ(OgaEngineRun(engine, buffer), nullptr);
  EXPECT_EQ(OgaEngineEventBufferGetCount(buffer), 0u);

  OgaDestroyEngine(engine);
  EXPECT_EQ(OgaEngineEventBufferGetCount(buffer), 0u);
  OgaDestroyEngineEventBuffer(buffer);
}

// DML doesn't support batch_size > 1
#if TEST_PHI2 && !USE_DML

struct Phi2Test {
  Phi2Test() {
    model_ = OgaModel::Create(PHI2_PATH);
    tokenizer_ = OgaTokenizer::Create(*model_);

    input_sequences_ = OgaSequences::Create();

    const char* input_strings[] = {
        "This is a test.",
        "Rats are awesome pets!",
        "The quick brown fox jumps over the lazy dog.",
    };

    for (auto& string : input_strings)
      tokenizer_->Encode(string, *input_sequences_);

    params_ = OgaGeneratorParams::Create(*model_);
    params_->SetSearchOption("max_length", 40);
    params_->SetSearchOption("batch_size", static_cast<int>(batch_size_));
  }

  void Run() {
    // Low level loop
    {
      auto generator = OgaGenerator::Create(*model_, *params_);
      generator->AppendTokenSequences(*input_sequences_);

      while (!generator->IsDone()) {
        generator->GenerateNextToken();
      }

      // Decode One at a time
      for (size_t i = 0; i < batch_size_; i++) {
        auto out_string = tokenizer_->Decode(generator->GetSequenceData(i), generator->GetSequenceCount(i));
        std::cout << "Decoded string:" << out_string << std::endl;
      }
    }
  }

  void RunEngine(const std::function<void(OgaTurnOptions&)>& configure_turn) {
    auto engine = OgaEngine::Create(*model_);
    auto request_options = OgaRequestOptions::Create();
    request_options->SetMaxSessionTokens(40);

    struct OwnedRequest {
      std::unique_ptr<OgaRequest> request;
      std::vector<int32_t> generated_tokens;
    };
    std::vector<OwnedRequest> requests;
    requests.reserve(batch_size_);
    std::unordered_map<const OgaRequest*, OwnedRequest*> requests_by_handle;

    const char* input_strings[] = {
        "This is a test.",
        "Rats are awesome pets!",
        "The quick brown fox jumps over the lazy dog.",
    };

    for (size_t i = 0; i < batch_size_; i++) {
      auto input_sequence = OgaSequences::Create();
      tokenizer_->Encode(input_strings[i], *input_sequence);
      auto input_tokens = std::span<const int32_t>{
          input_sequence->SequenceData(0), input_sequence->SequenceCount(0)};
      requests.push_back({engine->CreateRequest(request_options.get()),
                          std::vector<int32_t>(input_tokens.begin(), input_tokens.end())});
      auto& owned_request = requests.back();
      requests_by_handle.emplace(owned_request.request.get(), &owned_request);
      auto turn_options = owned_request.request->CreateTurnOptions();
      configure_turn(*turn_options);
      owned_request.request->BeginTurn(input_tokens, turn_options.get());
    }

    EXPECT_TRUE(engine->HasPendingRequests());
    while (engine->HasPendingRequests()) {
      auto event = RunOne(*engine);
      auto* ready_request = event.request;
      ASSERT_NE(ready_request, nullptr);
      auto it = requests_by_handle.find(ready_request);
      ASSERT_NE(it, requests_by_handle.end());
      EXPECT_EQ(ready_request, it->second->request.get());
      if ((event.flags & OgaEngineEventFlag_Token) != 0) {
        it->second->generated_tokens.push_back(event.token);
      }
    }
    EXPECT_EQ(RunOne(*engine).flags, OgaEngineEventFlag_None);

    for (auto& owned_request : requests) {
      EXPECT_NO_THROW(owned_request.request->Close());
      EXPECT_NO_THROW(owned_request.request->Close());

      auto out_string = tokenizer_->Decode(owned_request.generated_tokens.data(),
                                           owned_request.generated_tokens.size());
      std::cout << "Decoded string:" << out_string << std::endl;
    }
  }

  std::unique_ptr<OgaModel> model_;
  std::unique_ptr<OgaTokenizer> tokenizer_;
  std::unique_ptr<OgaSequences> input_sequences_;
  std::unique_ptr<OgaGeneratorParams> params_;
  const size_t batch_size_ = 3;
};

TEST(CAPITests, EngineRequestCAbiAndRaiiContracts) {
  if (!test_utils::IsEngineTestsEnabled()) {
    GTEST_SKIP() << "Skipping Engine test for DML/WebGPU";
  }

  auto model = OgaModel::Create(PHI2_PATH);
  auto tokenizer = OgaTokenizer::Create(*model);
  auto engine = OgaEngine::Create(*model);
  auto input_sequences = OgaSequences::Create();
  tokenizer->Encode("This is a test.", *input_sequences);
  auto input_tokens = std::span<const int32_t>{
      input_sequences->SequenceData(0), input_sequences->SequenceCount(0)};
  auto session_options = OgaRequestOptions::Create();
  session_options->SetMaxSessionTokens(input_tokens.size() + 4);

  auto owned_request = engine->CreateRequest(session_options.get());
  auto one_token_turn = owned_request->CreateTurnOptions();
  one_token_turn->SetMaxGeneratedTokens(1);
  EXPECT_EQ(owned_request->BeginTurn(input_tokens, one_token_turn.get()), 1u);
  one_token_turn->SetMaxGeneratedTokens(3);
  ASSERT_TRUE(engine->HasPendingRequests());

  const auto event = RunOne(*engine);
  ASSERT_EQ(event.request, owned_request.get());
  EXPECT_EQ(event.turn_id, 1u);
  EXPECT_NE(event.flags & OgaEngineEventFlag_TurnFinished, 0u);
  EXPECT_EQ(event.finish_reason, OgaFinishReason_MaxGeneratedTokens);

  EXPECT_NO_THROW(owned_request->Close());
  EXPECT_NO_THROW(owned_request->Close());
  EXPECT_FALSE(engine->HasPendingRequests());
  EXPECT_EQ(RunOne(*engine).flags, OgaEngineEventFlag_None);
}

class ParametrizedTopKCAPITestsTests : public ::testing::TestWithParam<bool> {
};

TEST_P(ParametrizedTopKCAPITestsTests, TopKCAPI) {
  if (GetParam() && !test_utils::IsEngineTestsEnabled()) {
    GTEST_SKIP() << "Skipping Engine test for DML/WebGPU";
  }

  Phi2Test test;

  test.params_->SetSearchOptionBool("do_sample", true);
  test.params_->SetSearchOption("top_k", 50);
  test.params_->SetSearchOption("temperature", 0.6f);

  if (GetParam()) {
    test.RunEngine([](OgaTurnOptions& options) {
      options.SetDoSample(true);
      options.SetTopK(50);
      options.SetTemperature(0.6f);
    });
  } else {
    test.Run();
  }
}

INSTANTIATE_TEST_SUITE_P(TopKCAPI,
                         ParametrizedTopKCAPITestsTests,
                         ::testing::Values(false, true));

class ParametrizedTopPCAPITestsTests : public ::testing::TestWithParam<bool> {
};

TEST_P(ParametrizedTopPCAPITestsTests, TopPCAPI) {
  if (GetParam() && !test_utils::IsEngineTestsEnabled()) {
    GTEST_SKIP() << "Skipping Engine test for DML/WebGPU";
  }

  Phi2Test test;

  test.params_->SetSearchOptionBool("do_sample", true);
  test.params_->SetSearchOption("top_p", 0.6f);
  test.params_->SetSearchOption("temperature", 0.6f);

  if (GetParam()) {
    test.RunEngine([](OgaTurnOptions& options) {
      options.SetDoSample(true);
      options.SetTopP(0.6f);
      options.SetTemperature(0.6f);
    });
  } else {
    test.Run();
  }
}

INSTANTIATE_TEST_SUITE_P(TopPCAPI,
                         ParametrizedTopPCAPITestsTests,
                         ::testing::Values(false, true));

class ParametrizedTopKTopPCAPITestsTests : public ::testing::TestWithParam<bool> {
};

TEST_P(ParametrizedTopKTopPCAPITestsTests, TopKCAPITest) {
  if (GetParam() && !test_utils::IsEngineTestsEnabled()) {
    GTEST_SKIP() << "Skipping Engine test for DML/WebGPU";
  }

  Phi2Test test;

  test.params_->SetSearchOptionBool("do_sample", true);
  test.params_->SetSearchOption("top_k", 50);
  test.params_->SetSearchOption("top_p", 0.6f);
  test.params_->SetSearchOption("temperature", 0.6f);

  if (GetParam()) {
    test.RunEngine([](OgaTurnOptions& options) {
      options.SetDoSample(true);
      options.SetTopK(50);
      options.SetTopP(0.6f);
      options.SetTemperature(0.6f);
    });
  } else {
    test.Run();
  }
}

INSTANTIATE_TEST_SUITE_P(TopKCAPITest,
                         ParametrizedTopKTopPCAPITestsTests,
                         ::testing::Values(false, true));

// A top_k value larger than the model's vocab_size must be rejected during
// generator creation.
TEST(CAPITests, TopKExceedsVocabSizeThrows) {
  Phi2Test test;

  // Chosen to sit well above typical vocabulary sizes (and above Phi-2's known
  // vocab_size) so it reliably exceeds the model's vocab_size.
  constexpr int kTopKAboveVocabSize = 1'000'000;

  test.params_->SetSearchOptionBool("do_sample", true);
  test.params_->SetSearchOption("top_k", kTopKAboveVocabSize);
  test.params_->SetSearchOption("temperature", 0.6f);

  try {
    OgaGenerator::Create(*test.model_, *test.params_);
    FAIL() << "Expected std::runtime_error for top_k > vocab_size";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("vocab_size"), std::string::npos)
        << "Unexpected error message: " << e.what();
  }
}

// Regression test for the combined Top-K + Top-P sampling path.
TEST(CAPITests, TopKTopPExceedsVocabSizeThrows) {
  Phi2Test test;

  constexpr int kTopKAboveVocabSize = 1'000'000;

  test.params_->SetSearchOptionBool("do_sample", true);
  test.params_->SetSearchOption("top_k", kTopKAboveVocabSize);
  test.params_->SetSearchOption("top_p", 0.6f);
  test.params_->SetSearchOption("temperature", 0.6f);

  try {
    OgaGenerator::Create(*test.model_, *test.params_);
    FAIL() << "Expected std::runtime_error for top_k > vocab_size";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("vocab_size"), std::string::npos)
        << "Unexpected error message: " << e.what();
  }
}

// Regression test: a GeneratorParams created from a model must keep that model
// alive, so destroying the model handle before creating the generator does not
// cause a use-after-free (GeneratorParams aliases the model-owned Config, and
// Generator::Generator calls model.shared_from_this()).
TEST(CAPITests, CreateGeneratorAfterDestroyModel) {
  OgaModel* model = nullptr;
  ASSERT_EQ(OgaCreateModel(PHI2_PATH, &model), nullptr);
  ASSERT_NE(model, nullptr);

  OgaGeneratorParams* params = nullptr;
  ASSERT_EQ(OgaCreateGeneratorParams(model, &params), nullptr);
  ASSERT_NE(params, nullptr);

  // Drop the external reference to the model by destroying its handle. Because
  // params co-owns the underlying Model (and its Config) via shared ownership,
  // the object itself stays alive, so dereferencing the raw model pointer below
  // remains valid. This does NOT imply the handle is generally usable after
  // OgaDestroyModel; it is valid here only because another owner keeps it alive.
  OgaDestroyModel(model);

  OgaGenerator* generator = nullptr;
  ASSERT_EQ(OgaCreateGenerator(model, params, &generator), nullptr);
  ASSERT_NE(generator, nullptr);

  OgaDestroyGenerator(generator);
  OgaDestroyGeneratorParams(params);
}

TEST(CAPITests, AdaptersTest) {
#ifdef USE_CUDA
  using OutputType = Ort::Float16_t;
#else
  using OutputType = float;
#endif

  // The python unit tests create the adapter model.
  // In order to run this test, the python unit test must have been run first.
  auto model = OgaModel::Create(MODEL_PATH "adapters");
  auto adapters = OgaAdapters::Create(*model);
  adapters->LoadAdapter(MODEL_PATH "adapters/adapters.onnx_adapter", "adapters_a_and_b");

  auto tokenizer = OgaTokenizer::Create(*model);

  const char* input_strings[] = {
      "This is a test.",
      "Rats are awesome pets!",
      "The quick brown fox jumps over the lazy dog.",
  };

  auto input_sequences = OgaSequences::Create();
  for (auto& string : input_strings)
    tokenizer->Encode(string, *input_sequences);

  // Run base scenario
  size_t output_size = 0;
  std::vector<int64_t> output_shape;
  std::vector<OutputType> base_output;
  {
    auto params = OgaGeneratorParams::Create(*model);
    params->SetSearchOption("max_length", 20);
    params->SetSearchOption("batch_size", 3);

    auto generator = OgaGenerator::Create(*model, *params);
    generator->AppendTokenSequences(*input_sequences);

    while (!generator->IsDone()) {
      generator->GenerateNextToken();
    }

    auto logits = generator->GetOutput("logits");
    output_shape = logits->Shape();
    output_size = static_cast<size_t>(std::accumulate(output_shape.begin(), output_shape.end(), 1LL,
                                                      std::multiplies<int64_t>()));
    base_output.reserve(output_size);
    std::span<const OutputType> src(reinterpret_cast<const OutputType*>(logits->Data()), output_size);
    std::copy(src.begin(), src.end(), std::back_inserter(base_output));
  }
  // Run scenario with an adapter
  // We are expecting a difference in output
  {
    auto params = OgaGeneratorParams::Create(*model);
    params->SetSearchOption("max_length", 20);
    params->SetSearchOption("batch_size", 3);

    auto generator = OgaGenerator::Create(*model, *params);
    generator->SetActiveAdapter(*adapters, "adapters_a_and_b");
    generator->AppendTokenSequences(*input_sequences);

    while (!generator->IsDone()) {
      generator->GenerateNextToken();
    }

    auto logits = generator->GetOutput("logits");
    const auto shape = logits->Shape();
    // Expecting the same shape
    ASSERT_TRUE(std::equal(output_shape.begin(), output_shape.end(), shape.begin(), shape.end()));

    const auto size = static_cast<size_t>(std::accumulate(shape.begin(), shape.end(), 1LL,
                                                          std::multiplies<int64_t>()));
    ASSERT_EQ(output_size, size);
    std::span<const OutputType> src(reinterpret_cast<const OutputType*>(logits->Data()), size);
    ASSERT_FALSE(std::equal(base_output.begin(), base_output.end(), src.begin(), src.end()));
  }

  // Unload the adapter. Will error out if the adapter is still active.
  // So, the generator must go out of scope before the adapter can be unloaded.
  adapters->UnloadAdapter("adapters_a_and_b");
}

TEST(CAPITests, AdaptersTestMultipleAdapters) {
  // The python unit tests create the adapter model.
  // In order to run this test, the python unit test must have been run first.
  auto model = OgaModel::Create(MODEL_PATH "multiple_adapters");
  auto adapters = OgaAdapters::Create(*model);
  adapters->LoadAdapter(MODEL_PATH "multiple_adapters/adapter_0.onnx_adapter", "adapter_a");
  adapters->LoadAdapter(MODEL_PATH "multiple_adapters/adapter_1.onnx_adapter", "adapter_b");

  auto tokenizer = OgaTokenizer::Create(*model);

  const char* input_strings[] = {
      "This is a test.",
      "Rats are awesome pets!",
      "The quick brown fox jumps over the lazy dog.",
  };

  auto input_sequences = OgaSequences::Create();
  for (auto& string : input_strings)
    tokenizer->Encode(string, *input_sequences);

  {
    auto params = OgaGeneratorParams::Create(*model);
    params->SetSearchOption("max_length", 20);
    params->SetSearchOption("batch_size", 3);

    auto generator = OgaGenerator::Create(*model, *params);
    generator->SetActiveAdapter(*adapters, "adapter_a");
    generator->SetActiveAdapter(*adapters, "adapter_b");
    generator->AppendTokenSequences(*input_sequences);

    while (!generator->IsDone()) {
      generator->GenerateNextToken();
    }
  }

  // Unload the adapter. Will error out if the adapter is still active.
  // So, the generator must go out of scope before the adapter can be unloaded.
  adapters->UnloadAdapter("adapter_a");
  adapters->UnloadAdapter("adapter_b");
}

// Regression test for the concurrency use-after-free / data race in the
// adapter lifecycle. Prior to serializing Adapters ops with a mutex,
// concurrent LoadAdapter/UnloadAdapter/SetActiveAdapter calls could race on
// Adapter::ref_count_ and on the underlying unordered_map, producing lost
// updates and a TOCTOU window where UnloadAdapter would erase an adapter
// that another thread had just acquired.
//
// This test hammers the Adapters API from multiple threads. It is not
// deterministic about which operations succeed (a concurrent UnloadAdapter
// may legitimately throw "Adapter still in use" or "Adapter not found",
// and a concurrent LoadAdapter of the same name may throw "already loaded")
// but under TSAN/ASAN and in stress mode it reliably catches the pre-fix
// races. Here we simply assert that no thread crashes or leaves the
// Adapters map in an inconsistent state.
TEST(CAPITests, AdaptersConcurrentLoadUnload) {
  auto model = OgaModel::Create(MODEL_PATH "multiple_adapters");
  auto adapters = OgaAdapters::Create(*model);

  constexpr int kIterations = 50;
  constexpr int kThreadsPerRole = 4;

  const char* adapter_path_a = MODEL_PATH "multiple_adapters/adapter_0.onnx_adapter";
  const char* adapter_path_b = MODEL_PATH "multiple_adapters/adapter_1.onnx_adapter";

  auto swallow = [](auto&& fn) {
    try {
      fn();
    } catch (const std::exception&) {
      // Concurrent load/unload can legitimately throw (already loaded /
      // not found / still in use). We only care that state stays consistent.
    }
  };

  std::vector<std::thread> threads;
  threads.reserve(kThreadsPerRole * 2);

  for (int t = 0; t < kThreadsPerRole; ++t) {
    threads.emplace_back([&] {
      for (int i = 0; i < kIterations; ++i) {
        swallow([&] { adapters->LoadAdapter(adapter_path_a, "adapter_a"); });
        swallow([&] { adapters->LoadAdapter(adapter_path_b, "adapter_b"); });
      }
    });
    threads.emplace_back([&] {
      for (int i = 0; i < kIterations; ++i) {
        swallow([&] { adapters->UnloadAdapter("adapter_a"); });
        swallow([&] { adapters->UnloadAdapter("adapter_b"); });
      }
    });
  }

  for (auto& th : threads) th.join();

  // Drain any adapters left loaded so we end in a known state. These may
  // throw "not found" depending on which thread won the last unload; that's
  // fine, we just want to prove the API remains usable and consistent.
  swallow([&] { adapters->UnloadAdapter("adapter_a"); });
  swallow([&] { adapters->UnloadAdapter("adapter_b"); });

  // After draining, a fresh load/unload cycle must still succeed cleanly.
  adapters->LoadAdapter(adapter_path_a, "adapter_a");
  adapters->UnloadAdapter("adapter_a");
}
#endif  // TEST_PHI2 && !USE_DML

void CheckResult(OgaResult* result) {
  if (result) {
    std::string string = OgaResultGetError(result);
    OgaDestroyResult(result);
    throw std::runtime_error(string);
  }
}

#if !USE_DML
TEST(CAPITests, BatchedRewindGptFp32CAPI) {
  std::vector<int64_t> input_ids_shape{2, 4};
  std::vector<int32_t> input_ids{0, 0, 0, 52, 0, 0, 195, 731};

  std::vector<int32_t> expected_output{
      0, 0, 0, 52, 204, 204, 204, 204, 204, 204,
      0, 0, 195, 731, 731, 114, 114, 114, 114, 114};

  auto batch_size = static_cast<int>(input_ids_shape[0]);
  int max_length = 10;

  // To generate this file:
  // python convert_generation.py --model_type gpt2 -m hf-internal-testing/tiny-random-gpt2 --output tiny_gpt2_greedysearch_fp16.onnx --use_gpu --max_length 20
  // And copy the resulting gpt2_init_past_fp32.onnx file into these two files (as it's the same for gpt2)

  auto model = OgaModel::Create(MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", max_length);
  params->SetSearchOption("batch_size", batch_size);

  auto generator = OgaGenerator::Create(*model, *params);
  generator->AppendTokens(input_ids.data(), input_ids.size());
  while (!generator->IsDone()) {
    generator->GenerateNextToken();
  }

  // Verify outputs match expected outputs
  for (int i = 0; i < batch_size; i++) {
    const auto sequence_length = generator->GetSequenceCount(i);
    const auto* sequence_data = generator->GetSequenceData(i);

    ASSERT_LE(sequence_length, max_length);

    const auto* expected_output_start = &expected_output[i * max_length];
    EXPECT_TRUE(0 == std::memcmp(expected_output_start, sequence_data, sequence_length * sizeof(int32_t)));
  }

  // Rewind to length 0 and verify same output
  generator->RewindTo(0);

  generator->AppendTokens(input_ids.data(), input_ids.size());
  while (!generator->IsDone()) {
    generator->GenerateNextToken();
  }

  // Verify outputs match expected outputs
  for (int i = 0; i < batch_size; i++) {
    const auto sequence_length = generator->GetSequenceCount(i);
    const auto* sequence_data = generator->GetSequenceData(i);

    ASSERT_LE(sequence_length, max_length);

    const auto* expected_output_start = &expected_output[i * max_length];
    EXPECT_TRUE(0 == std::memcmp(expected_output_start, sequence_data, sequence_length * sizeof(int32_t)));
  }
}

TEST(CAPITests, RewindGptFp32CAPI) {
  std::vector<int64_t> input_ids_shape{1, 4};
  std::vector<int32_t> input_ids{0, 0, 195, 731};

  std::vector<int32_t> expected_output{
      0, 0, 195, 731, 731, 114, 114, 114, 114, 114};

  int max_length = 10;

  // To generate this file:
  // python convert_generation.py --model_type gpt2 -m hf-internal-testing/tiny-random-gpt2 --output tiny_gpt2_greedysearch_fp16.onnx --use_gpu --max_length 20
  // And copy the resulting gpt2_init_past_fp32.onnx file into these two files (as it's the same for gpt2)

  auto model = OgaModel::Create(MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", max_length);

  auto generator = OgaGenerator::Create(*model, *params);
  generator->AppendTokens(input_ids.data(), input_ids.size());
  while (!generator->IsDone()) {
    generator->GenerateNextToken();
  }

  // Verify outputs match expected outputs
  auto sequence_length = generator->GetSequenceCount(0);
  auto* sequence_data = generator->GetSequenceData(0);

  ASSERT_LE(sequence_length, max_length);
  auto* expected_output_start = &expected_output[0];
  EXPECT_TRUE(0 == std::memcmp(expected_output_start, sequence_data, sequence_length * sizeof(int32_t)));

  // Rewind to length 5 and verify same output
  generator->RewindTo(5);

  while (!generator->IsDone()) {
    generator->GenerateNextToken();
  }

  // Verify outputs match expected outputs
  sequence_length = generator->GetSequenceCount(0);
  sequence_data = generator->GetSequenceData(0);
  ASSERT_LE(sequence_length, max_length);
  expected_output_start = &expected_output[0];
  EXPECT_TRUE(0 == std::memcmp(expected_output_start, sequence_data, sequence_length * sizeof(int32_t)));

  // Rewind to length 3 and add tokens and verify same output
  generator->RewindTo(3);

  std::vector<int32_t> next_ids{731, 731};
  generator->AppendTokens(next_ids.data(), next_ids.size());
  while (!generator->IsDone()) {
    generator->GenerateNextToken();
  }

  // Verify outputs match expected outputs
  sequence_length = generator->GetSequenceCount(0);
  sequence_data = generator->GetSequenceData(0);
  ASSERT_LE(sequence_length, max_length);
  expected_output_start = &expected_output[0];
  EXPECT_TRUE(0 == std::memcmp(expected_output_start, sequence_data, sequence_length * sizeof(int32_t)));
}

TEST(CAPITests, GreedySearchLfm2Fp32CAPI) {
  std::vector<int64_t> input_ids_shape{1, 4};
  std::vector<int32_t> input_ids{0, 0, 195, 731};

  int max_length = 10;

  auto model = OgaModel::Create(MODEL_PATH "hf-internal-testing/tiny-random-lfm2-fp32");
  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", max_length);

  auto generator = OgaGenerator::Create(*model, *params);
  generator->AppendTokens(input_ids.data(), input_ids.size());
  while (!generator->IsDone()) {
    generator->GenerateNextToken();
  }

  // Verify generation completed and produced output
  const auto sequence_length = generator->GetSequenceCount(0);
  ASSERT_GT(sequence_length, static_cast<size_t>(input_ids_shape[1]));
  ASSERT_LE(sequence_length, max_length);
}

TEST(CAPITests, RewindLfm2Fp32ThrowsCAPI) {
  std::vector<int32_t> input_ids{0, 0, 195, 731};

  int max_length = 10;

  auto model = OgaModel::Create(MODEL_PATH "hf-internal-testing/tiny-random-lfm2-fp32");
  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", max_length);

  auto generator = OgaGenerator::Create(*model, *params);
  generator->AppendTokens(input_ids.data(), input_ids.size());

  // Generate a few tokens
  generator->GenerateNextToken();

  // RewindTo should throw for LFM2 because conv state cannot be rewound
  EXPECT_THROW(generator->RewindTo(0), std::runtime_error);
}
#endif

// Test RewindTo with static mask handling via NvTensorRtRtx past-present share buffer.
// Skipped when the phi3-fp16-nvtrt model is not available (CI-only model).
TEST(CAPITests, RewindGraphCaptureNvTensorRtRtxCAPI) {
  std::string nvtrt_path = MODEL_PATH "hf-internal-testing/phi3-fp16-nvtrt";
  if (!std::filesystem::exists(nvtrt_path)) {
    GTEST_SKIP() << "NvTensorRtRtx model not available at " << nvtrt_path;
  }

  auto config = OgaConfig::Create(nvtrt_path.c_str());
  config->ClearProviders();
  config->AppendProvider("NvTensorRtRtx");

  int max_length = 20;

  auto model = OgaModel::Create(*config);
  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", max_length);

  std::vector<int32_t> input_ids{1, 15043, 29892, 920};

  auto generator = OgaGenerator::Create(*model, *params);
  generator->AppendTokens(input_ids.data(), input_ids.size());
  while (!generator->IsDone()) {
    generator->GenerateNextToken();
  }

  auto seq_len = generator->GetSequenceCount(0);
  std::vector<int32_t> first_output(seq_len);
  std::memcpy(first_output.data(), generator->GetSequenceData(0), seq_len * sizeof(int32_t));

  generator->RewindTo(0);
  generator->AppendTokens(input_ids.data(), input_ids.size());
  while (!generator->IsDone()) {
    generator->GenerateNextToken();
  }

  auto seq_len2 = generator->GetSequenceCount(0);
  ASSERT_EQ(seq_len2, seq_len);
  EXPECT_TRUE(0 == std::memcmp(first_output.data(), generator->GetSequenceData(0), seq_len * sizeof(int32_t)));

  generator->RewindTo(6);
  while (!generator->IsDone()) {
    generator->GenerateNextToken();
  }

  seq_len2 = generator->GetSequenceCount(0);
  ASSERT_EQ(seq_len2, seq_len);
  EXPECT_TRUE(0 == std::memcmp(first_output.data(), generator->GetSequenceData(0), seq_len * sizeof(int32_t)));
}

// Test RewindTo with the qwen-2.5 model. Exercises the static mask rewind path if
// the EP supports it (DML by default, WebGPU/CUDA when graph capture is enabled
// in model generation via _test_utils.py), otherwise falls back to the dynamic mask path.
// Skipped when qwen-2.5 model is not available.
//
// CUDA is explicitly disabled: RewindTo(seq_len - 3) — a deep partial rewind near
// the end of a completed sequence — produces incorrect output on CUDA. This is a
// pre-existing runtime bug (not model-specific): it reproduces with both
// qwen-2.5-0.5b-graph and tiny-qwen35-cuda models, and with both static-mask
// (graph-capture) and dynamic-mask (baseline) code paths. Full rewind (RewindTo(0))
// and shallow partial rewind (e.g. RewindTo(input_ids.size()-1)) work correctly.
// TODO: Remove !USE_CUDA once the CUDA partial rewind bug is fixed.
//
// DML is explicitly disabled: The Qwen-2.5 graph capture model seems to have a node
// that is not placed on either the CPU EP or DML EP, which causes a runtime error when
// the model is loaded. This is a pre-existing runtime issue.
// TODO: Remove !USE_DML once the Qwen-2.5 graph capture model is fixed to place all nodes
// on a valid EP.
#if TEST_QWEN_2_5 && !USE_CUDA && !USE_DML
TEST(CAPITests, RewindQwen25CAPI) {
  // Prefer graph-capture variant (exercises static mask rewind on CUDA/WebGPU/DML),
  // fall back to baseline model when it is not available.
  std::string model_path = QWEN_2_5_GRAPH_PATH;
  if (!std::filesystem::exists(model_path)) {
    model_path = QWEN_2_5_PATH;
  }
  if (!std::filesystem::exists(model_path)) {
    GTEST_SKIP() << "qwen-2.5 model not available at " << model_path;
  }

  int max_length = 50;
  std::vector<int32_t> input_ids{1, 2, 3, 4, 5};

  auto model = OgaModel::Create(model_path.c_str());
  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", max_length);
  params->SetSearchOptionBool("do_sample", false);

  auto generator = OgaGenerator::Create(*model, *params);
  generator->AppendTokens(input_ids.data(), input_ids.size());
  while (!generator->IsDone()) {
    generator->GenerateNextToken();
  }

  // Save first-run output
  auto seq_len = generator->GetSequenceCount(0);
  std::vector<int32_t> first_output(seq_len);
  std::copy(generator->GetSequenceData(0), generator->GetSequenceData(0) + seq_len, first_output.begin());

  // RewindTo(0) - full rewind
  generator->RewindTo(0);
  generator->AppendTokens(input_ids.data(), input_ids.size());
  while (!generator->IsDone()) {
    generator->GenerateNextToken();
  }

  auto seq_len2 = generator->GetSequenceCount(0);
  ASSERT_EQ(seq_len2, seq_len);
  EXPECT_TRUE(0 == std::memcmp(first_output.data(), generator->GetSequenceData(0), seq_len * sizeof(int32_t)));

  // Partial rewind
  if (seq_len > 7) {
    generator->RewindTo(seq_len - 3);
    while (!generator->IsDone()) {
      generator->GenerateNextToken();
    }

    seq_len2 = generator->GetSequenceCount(0);
    ASSERT_EQ(seq_len2, seq_len);
    EXPECT_TRUE(0 == std::memcmp(first_output.data(), generator->GetSequenceData(0), seq_len * sizeof(int32_t)));
  }
}
#endif  // TEST_QWEN_2_5

// Streaming ASR models exercised by the StreamingASR* tests below, each paired
// with its chunk size (samples per Process() call).
struct StreamingASRModel {
  std::string subdir;
  size_t chunk_samples;
};

// Value-parameterized fixture so each StreamingASR test runs once per model.
// This must be a distinct fixture from the non-parameterized CAPITests tests:
// gtest requires all tests in a suite to share the same fixture class, so we
// use a separate suite name here. Instantiated test names look like
// "StreamingASR/StreamingASRParamTests.StreamingASRCreate/nemotron_speech_streaming".
class StreamingASRParamTests : public ::testing::TestWithParam<StreamingASRModel> {
 protected:
  std::string ModelPath() const { return std::string(MODEL_PATH) + GetParam().subdir; }
  size_t ChunkSamples() const { return GetParam().chunk_samples; }
};

// Helper: a streaming ASR model has VAD enabled by default only when its genai_config.json
// declares a "vad" section AND the referenced silero_vad.onnx file is present in the model dir.
static bool ModelHasVad(const std::string& model_path) {
  const auto vad_path = std::filesystem::path(model_path) / "silero_vad.onnx";
  if (!std::filesystem::exists(vad_path))
    return false;
  std::ifstream config_file(std::filesystem::path(model_path) / "genai_config.json");
  if (!config_file)
    return false;
  const std::string config_json((std::istreambuf_iterator<char>(config_file)),
                                std::istreambuf_iterator<char>());
  return std::regex_search(config_json, std::regex(R"("vad"\s*:\s*\{)"));
}

// Helper: if mel is not null, set inputs and run the decode loop
static void DecodeInputs(OgaGenerator& generator, OgaNamedTensors* mel) {
  if (mel) {
    generator.SetInputs(*mel);
    while (!generator.IsDone()) {
      generator.GenerateNextToken();
    }
  }
}

// Helper: generate a synthetic sine wave of num_samples at the given frequency and sample rate.
// Uses frequency and sample_rate to produce the minimum length of speech detectable by the model.
static std::vector<float> GenerateSineWave(size_t num_samples, float frequency, float sample_rate) {
  const float two_pi = 2.0f * static_cast<float>(M_PI);
  std::vector<float> samples(num_samples);
  for (size_t i = 0; i < num_samples; ++i)
    samples[i] = 0.5f * std::sin(two_pi * frequency * static_cast<float>(i) / sample_rate);
  return samples;
}

#ifndef STREAMING_ASR_PATH
#define STREAMING_ASR_PATH MODEL_PATH "nemotron-speech-streaming"
#endif

#ifndef STREAMING_ASR_CHUNK_SAMPLES
constexpr size_t STREAMING_ASR_CHUNK_SAMPLES = 8960;
#endif

// Test creating a Generator + StreamingProcessor from a streaming ASR model
TEST_P(StreamingASRParamTests, StreamingASRCreate) {
  const std::string model_path = ModelPath();
  if (!std::filesystem::exists(model_path))
    GTEST_SKIP() << "Streaming ASR model not found at " << model_path;
  auto model = OgaModel::Create(model_path.c_str());
  auto processor = OgaStreamingProcessor::Create(*model);
  ASSERT_NE(processor, nullptr);
  auto params = OgaGeneratorParams::Create(*model);
  auto generator = OgaGenerator::Create(*model, *params);
  ASSERT_NE(generator, nullptr);
}

// Test that the public StreamingProcessor API produces the expected named mel tensor.
TEST(CAPITests, StreamingASRProcessReturnsAudioFeaturesTensor) {
  if (!std::filesystem::exists(STREAMING_ASR_PATH))
    GTEST_SKIP() << "Streaming ASR model not found at " << STREAMING_ASR_PATH;
  auto model = OgaModel::Create(STREAMING_ASR_PATH);
  auto processor = OgaStreamingProcessor::Create(*model);

  std::vector<float> silence(STREAMING_ASR_CHUNK_SAMPLES, 0.0f);
  auto inputs = processor->Process(silence.data(), silence.size());
  ASSERT_NE(inputs, nullptr);

  auto audio_features = inputs->Get("audio_features");
  ASSERT_NE(audio_features, nullptr);

  const auto type = audio_features->Type();
  EXPECT_TRUE(type == OgaElementType_float32 || type == OgaElementType_float16);

  const auto shape = audio_features->Shape();
  ASSERT_EQ(shape.size(), 3U);
  EXPECT_EQ(shape[0], 1);
  EXPECT_GT(shape[1], 0);
  EXPECT_GT(shape[2], 0);
}

// Test transcribing silence (all zeros) via GenerateNextToken
TEST_P(StreamingASRParamTests, StreamingASRTranscribeSilence) {
  const std::string model_path = ModelPath();
  if (!std::filesystem::exists(model_path))
    GTEST_SKIP() << "Streaming ASR model not found at " << model_path;
  auto model = OgaModel::Create(model_path.c_str());
  auto processor = OgaStreamingProcessor::Create(*model);
  auto params = OgaGeneratorParams::Create(*model);
  auto generator = OgaGenerator::Create(*model, *params);

  const size_t chunk_samples = ChunkSamples();
  std::vector<float> silence(chunk_samples, 0.0f);

  auto mel = processor->Process(silence.data(), silence.size());
  DecodeInputs(*generator, mel.get());
  SUCCEED();
}

// Test feeding multiple chunks and decoding via GenerateNextToken
TEST_P(StreamingASRParamTests, StreamingASRMultipleChunks) {
  const std::string model_path = ModelPath();
  if (!std::filesystem::exists(model_path))
    GTEST_SKIP() << "Streaming ASR model not found at " << model_path;
  auto model = OgaModel::Create(model_path.c_str());
  auto processor = OgaStreamingProcessor::Create(*model);
  auto params = OgaGeneratorParams::Create(*model);
  auto generator = OgaGenerator::Create(*model, *params);

  const size_t chunk_samples = ChunkSamples();
  std::vector<float> silence(chunk_samples, 0.0f);

  for (int i = 0; i < 5; ++i) {
    auto mel = processor->Process(silence.data(), silence.size());
    DecodeInputs(*generator, mel.get());
  }
  SUCCEED();
}

// Test flush processes remaining buffered audio
TEST_P(StreamingASRParamTests, StreamingASRFlush) {
  const std::string model_path = ModelPath();
  if (!std::filesystem::exists(model_path))
    GTEST_SKIP() << "Streaming ASR model not found at " << model_path;
  auto model = OgaModel::Create(model_path.c_str());
  auto processor = OgaStreamingProcessor::Create(*model);
  auto params = OgaGeneratorParams::Create(*model);
  auto generator = OgaGenerator::Create(*model, *params);

  const size_t chunk_samples = ChunkSamples();
  std::vector<float> silence(chunk_samples, 0.0f);
  processor->Process(silence.data(), silence.size());

  auto mel = processor->Flush();
  DecodeInputs(*generator, mel.get());
  SUCCEED();
}

// Test transcribing a synthetic sine wave via GenerateNextToken
TEST_P(StreamingASRParamTests, StreamingASRSineWave) {
  const std::string model_path = ModelPath();
  if (!std::filesystem::exists(model_path))
    GTEST_SKIP() << "Streaming ASR model not found at " << model_path;
  auto model = OgaModel::Create(model_path.c_str());
  auto processor = OgaStreamingProcessor::Create(*model);
  auto params = OgaGeneratorParams::Create(*model);
  auto generator = OgaGenerator::Create(*model, *params);

  // Silero VAD does not recognize a synthetic tone as speech, so with VAD enabled the tone would
  // be dropped as silence. Disable VAD to exercise the audio->tensor->decode pipeline itself
  // (VAD behavior is covered by the dedicated StreamingASRVad* tests).
  processor->SetOption("use_vad", "false");

  const size_t chunk_samples = ChunkSamples();
  constexpr float sample_rate = 16000.0f;
  constexpr float frequency = 440.0f;

  std::vector<float> audio = GenerateSineWave(chunk_samples, frequency, sample_rate);

  for (int i = 0; i < 4; ++i) {
    auto mel = processor->Process(audio.data(), audio.size());
    ASSERT_NE(mel, nullptr);
    DecodeInputs(*generator, mel.get());
  }

  auto flush_mel = processor->Flush();
  DecodeInputs(*generator, flush_mel.get());
  SUCCEED();
}

// Test raw C API for StreamingProcessor + Generator
TEST_P(StreamingASRParamTests, StreamingASRRawCAPI) {
  const std::string model_path = ModelPath();
  if (!std::filesystem::exists(model_path))
    GTEST_SKIP() << "Streaming ASR model not found at " << model_path;
  OgaModel* model = nullptr;
  ASSERT_EQ(OgaCreateModel(model_path.c_str(), &model), nullptr);
  ASSERT_NE(model, nullptr);

  OgaStreamingProcessor* processor = nullptr;
  ASSERT_EQ(OgaCreateStreamingProcessor(model, &processor), nullptr);
  ASSERT_NE(processor, nullptr);

  // Disable VAD so the synthetic silence flows through the pipeline instead of being dropped
  // (Silero VAD treats it as non-speech). VAD behavior is covered by the StreamingASRVad* tests.
  ASSERT_EQ(OgaStreamingProcessorSetOption(processor, "use_vad", "false"), nullptr);

  OgaGeneratorParams* params = nullptr;
  ASSERT_EQ(OgaCreateGeneratorParams(model, &params), nullptr);
  OgaGenerator* generator = nullptr;
  ASSERT_EQ(OgaCreateGenerator(model, params, &generator), nullptr);
  ASSERT_NE(generator, nullptr);

  const size_t chunk_samples = ChunkSamples();
  std::vector<float> silence(chunk_samples, 0.0f);

  OgaNamedTensors* inputs = nullptr;
  ASSERT_EQ(OgaStreamingProcessorProcess(processor, silence.data(), silence.size(), &inputs), nullptr);
  ASSERT_NE(inputs, nullptr);
  ASSERT_EQ(OgaGenerator_SetInputs(generator, inputs), nullptr);
  while (!OgaGenerator_IsDone(generator)) {
    ASSERT_EQ(OgaGenerator_GenerateNextToken(generator), nullptr);
  }
  OgaDestroyNamedTensors(inputs);

  OgaDestroyGenerator(generator);
  OgaDestroyGeneratorParams(params);
  OgaDestroyStreamingProcessor(processor);
  OgaDestroyModel(model);
}

// Test VAD set_option/get_option on StreamingProcessor
TEST_P(StreamingASRParamTests, StreamingASRVadSetGetOption) {
  const std::string model_path = ModelPath();
  if (!std::filesystem::exists(model_path))
    GTEST_SKIP() << "Streaming ASR model not found at " << model_path;
  auto model = OgaModel::Create(model_path.c_str());
  auto processor = OgaStreamingProcessor::Create(*model);

  // Checking whether or not the model has the components necessary to run VAD. If not, skip the test.
  // VAD requires having a "vad" section in the genai_config.json and the silero_vad.onnx file in the model directory.
  // For VAD-capable models, InitVadFromConfig automatically enables VAD (via EnableVadFromModel())
  // when the config's vad.filename is non-empty, so use_vad starts out "true".
  const bool model_has_vad = ModelHasVad(model_path);

  if (!model_has_vad) {
    GTEST_SKIP() << "Streaming ASR model is not set up for VAD, skipping test";
  }

  // VAD is enabled by default when possible from InitializeVadFromConfig
  ASSERT_EQ(std::string(processor->GetOption("use_vad")), "true");

  // silence_duration_ms round-trips exactly only when it is an integer multiple of the model's
  // chunk duration (chunk_samples / sample_rate * 1000). Use two chunks' worth: 1000 ms for the
  // 8000-sample moonshine models (500 ms/chunk) and 1120 ms for the 8960-sample nemotron model
  // (560 ms/chunk).
  const char* silence_duration_ms = (GetParam().subdir == "nemotron-speech-streaming") ? "1120" : "1000";
  processor->SetOption("silence_duration_ms", silence_duration_ms);
  ASSERT_EQ(std::string(processor->GetOption("silence_duration_ms")), silence_duration_ms);

  // Enable VAD if the model declares a VAD config
  if (model_has_vad) {
    processor->SetOption("use_vad", "true");
    ASSERT_EQ(std::string(processor->GetOption("use_vad")), "true");

    processor->SetOption("vad_threshold", "0.8");
    ASSERT_EQ(std::string(processor->GetOption("use_vad")), "true");

    // Disable
    processor->SetOption("use_vad", "false");
    ASSERT_EQ(std::string(processor->GetOption("use_vad")), "false");
  }
  SUCCEED();
}

// Test consecutive silence logic for nemotron: VAD keeps silence chunks for context until the
// consecutive-silence threshold is reached, then drops. This is nemotron-specific; moonshine
// uses VAD for utterance segmentation instead (see MoonshineVadSegmentation).
TEST(StreamingASRTests, VadConsecutiveSilence) {
  const std::string model_path = std::string(MODEL_PATH) + "nemotron-speech-streaming";
  if (!std::filesystem::exists(model_path))
    GTEST_SKIP() << "Nemotron streaming model not found at " << model_path;

  // VAD requires a "vad" section in genai_config.json and the silero_vad.onnx file. Skip if absent.
  if (!ModelHasVad(model_path))
    GTEST_SKIP() << "Nemotron model is not set up for VAD, skipping test";

  auto model = OgaModel::Create(model_path.c_str());
  auto processor = OgaStreamingProcessor::Create(*model);
  processor->SetOption("use_vad", "true");
  // silence_duration_ms must be an integer multiple of the chunk duration; 1680 ms / 560 ms = 3
  // chunks, so the first 2 silence chunks are kept and the 3rd dropped.
  processor->SetOption("silence_duration_ms", "1680");

  const size_t chunk_samples = 8960;  // nemotron chunk size
  std::vector<float> silence(chunk_samples, 0.0f);

  // First 2 silence chunks are preserved (within the tolerance), the 3rd is dropped.
  auto mel1 = processor->Process(silence.data(), silence.size());
  ASSERT_NE(mel1, nullptr);  // Chunk 1: processed

  auto mel2 = processor->Process(silence.data(), silence.size());
  ASSERT_NE(mel2, nullptr);  // Chunk 2: processed

  auto mel3 = processor->Process(silence.data(), silence.size());
  ASSERT_EQ(mel3, nullptr);  // Chunk 3: dropped (>= threshold of 3)
  SUCCEED();
}

// Helper: read a numeric field ("key": <number>) from a model's genai_config.json. Returns the
// fallback if the file can't be read or the key is not found.
static double ReadConfigNumber(const std::string& model_path, const std::string& key, double fallback) {
  std::ifstream config_file(std::filesystem::path(model_path) / "genai_config.json");
  if (!config_file)
    return fallback;
  const std::string config_json((std::istreambuf_iterator<char>(config_file)),
                                std::istreambuf_iterator<char>());
  std::smatch match;
  if (std::regex_search(config_json, match, std::regex("\"" + key + R"("\s*:\s*([0-9.eE+-]+))")))
    return std::stod(match[1].str());
  return fallback;
}

// Test moonshine's VAD-driven utterance segmentation under our thin-processor architecture.
//
// The older "fat processor" accumulated encoder memory inside Process() and returned nullptr to
// drop pre-utterance silence, so segmentation was observable at the processor boundary. Our
// processor is thin: for every full chunk it ALWAYS emits a NamedTensors bundle
// (audio_chunk + is_silent + is_final) and never drops. The per-chunk VAD verdict rides in the
// is_silent flag, and ALL segmentation (accumulate / flush past min_segment / reset / drop
// pre-utterance silence) happens downstream in the State's RunPipeline. This test therefore:
//   * asserts the thin-processor contract  (a full chunk is never dropped -> Process() != nullptr),
//   * checks the is_silent verdict that drives segmentation (speech -> 0, silence -> 1), and
//   * drives the speech -> silence -> speech pattern through the Generator so the State's
//     segmentation routing actually runs end to end (flush + reset + restart).
// Silero VAD only fires on real human speech, so "speech" uses a synthetic tone with VAD disabled
// (forces is_silent=0, routing through the same accumulation path real speech would) while VAD is
// enabled for the silence that drives the segment boundary.
TEST(StreamingASRTests, MoonshineVadSegmentation) {
  const std::string model_path = std::string(MODEL_PATH) + "moonshine-streaming-small";
  if (!std::filesystem::exists(model_path))
    GTEST_SKIP() << "Moonshine streaming model not found at " << model_path;
  if (!ModelHasVad(model_path))
    GTEST_SKIP() << "Moonshine model is not set up for VAD, skipping test";

  auto model = OgaModel::Create(model_path.c_str());
  auto processor = OgaStreamingProcessor::Create(*model);
  auto params = OgaGeneratorParams::Create(*model);
  auto generator = OgaGenerator::Create(*model, *params);

  // Read a scalar int64 flag ("is_silent" / "is_final") emitted alongside the audio chunk.
  auto read_flag = [](OgaNamedTensors& tensors, const char* name) {
    return *static_cast<const int64_t*>(tensors.Get(name)->Data());
  };

  // Read the chunking / segmentation parameters straight from the model config.
  const size_t chunk_samples = static_cast<size_t>(ReadConfigNumber(model_path, "chunk_samples", 8000));
  const float sample_rate = static_cast<float>(ReadConfigNumber(model_path, "sample_rate", 16000));
  const double seconds_per_memory_frame = ReadConfigNumber(model_path, "seconds_per_memory_frame", 0.02);
  const int min_segment_memory_frames =
      static_cast<int>(ReadConfigNumber(model_path, "min_segment_memory_frames", 250));

  constexpr float frequency = 440.0f;
  std::vector<float> speech = GenerateSineWave(chunk_samples, frequency, sample_rate);
  std::vector<float> silence(chunk_samples, 0.0f);

  // 1) Initial speech (VAD disabled): the tone routes through the same accumulation path real
  //    speech would. Every full chunk is emitted (never dropped), tagged non-silent + non-final,
  //    and the State accumulates it into the in-progress segment.
  processor->SetOption("use_vad", "false");
  for (int i = 0; i < 4; ++i) {
    auto chunk = processor->Process(speech.data(), speech.size());
    ASSERT_NE(chunk, nullptr) << "Speech chunk " << i << " must always be emitted (thin processor)";
    EXPECT_EQ(read_flag(*chunk, "is_silent"), 0) << "VAD-off speech chunk should not be silent";
    EXPECT_EQ(read_flag(*chunk, "is_final"), 0) << "Streaming chunks are never is_final";
    DecodeInputs(*generator, chunk.get());
  }

  // 2) Silence (VAD enabled): the processor still emits EVERY chunk (never nullptr), now tagged
  //    silent. Downstream, the State encodes mid-segment silence until the accumulated frames pass
  //    min_segment_memory_frames, then flushes the utterance and resets; after the reset further
  //    silence is pre-utterance and produces no tokens. On the old fat processor these surfaced as
  //    Process()==nullptr; here they are is_silent=1 chunks whose segmentation lives in the State.
  processor->SetOption("use_vad", "true");

  // Each chunk contributes (chunk_samples / sample_rate) / seconds_per_memory_frame memory frames.
  // Feeding min_segment_memory_frames / frames_per_chunk + 2 chunks accumulates past the threshold
  // (flush + reset) and then drives at least one post-reset pre-utterance chunk.
  const int frames_per_chunk =
      static_cast<int>((static_cast<double>(chunk_samples) / sample_rate) / seconds_per_memory_frame);
  const int silence_chunks = min_segment_memory_frames / frames_per_chunk + 2;
  for (int i = 0; i < silence_chunks; ++i) {
    auto chunk = processor->Process(silence.data(), silence.size());
    ASSERT_NE(chunk, nullptr) << "Silence chunk " << i << " is still emitted (never dropped here)";
    EXPECT_EQ(read_flag(*chunk, "is_silent"), 1) << "VAD-on silence chunk should be tagged silent";
    DecodeInputs(*generator, chunk.get());
  }

  // 3) New speech after the reset (VAD disabled): the State rebuilds memory and the chunk is
  //    emitted + tagged non-silent again, confirming the pipeline recovered from the flush/reset.
  processor->SetOption("use_vad", "false");
  auto resumed = processor->Process(speech.data(), speech.size());
  ASSERT_NE(resumed, nullptr) << "New speech after the reset should be emitted";
  EXPECT_EQ(read_flag(*resumed, "is_silent"), 0) << "Resumed speech should not be silent";
  DecodeInputs(*generator, resumed.get());

  // Flush drains the tail with is_final=1 so the State releases held-back lookahead and commits
  // the final segment.
  auto tail = processor->Flush();
  ASSERT_NE(tail, nullptr);
  EXPECT_EQ(read_flag(*tail, "is_final"), 1) << "Flush tail must be is_final";
  DecodeInputs(*generator, tail.get());
  SUCCEED();
}

TEST(StreamingASRTests, MoonshineSegmentResetEmitsSecondSegment) {
  const std::string model_path = std::string(MODEL_PATH) + "moonshine-streaming-small";
  if (!std::filesystem::exists(model_path))
    GTEST_SKIP() << "Moonshine streaming model not found at " << model_path;

  auto model = OgaModel::Create(model_path.c_str());
  auto processor = OgaStreamingProcessor::Create(*model);
  auto params = OgaGeneratorParams::Create(*model);
  auto generator = OgaGenerator::Create(*model, *params);

  // Same synthetic tone in both phases; VAD off so it routes through the speech
  // accumulation path (Silero VAD would otherwise drop a sine wave as non-speech).
  // Any deterministic input works as long as Flush() commits at least one token.
  processor->SetOption("use_vad", "false");

  const size_t chunk_samples =
      static_cast<size_t>(ReadConfigNumber(model_path, "chunk_samples", 8000));
  const float sample_rate =
      static_cast<float>(ReadConfigNumber(model_path, "sample_rate", 16000));
  const std::vector<float> speech =
      GenerateSineWave(chunk_samples, /*frequency=*/440.0f, sample_rate);

  // Phase A: one chunk + Flush(). Segment closes with previous_memory_frames_
  // set to exactly one chunk's worth of memory frames — the pre-fix `<` heuristic
  // in DecodeAndQueue will fail to trigger on any equal-sized second segment.
  {
    auto chunk = processor->Process(speech.data(), speech.size());
    ASSERT_NE(chunk, nullptr);
    DecodeInputs(*generator, chunk.get());

    auto tail = processor->Flush();
    ASSERT_NE(tail, nullptr);
    DecodeInputs(*generator, tail.get());
  }

  const size_t count_after_A = generator->GetSequenceCount(0);
  if (count_after_A == 0) {
    GTEST_SKIP() << "Model emitted 0 tokens for the synthetic tone; cannot exercise the reset path.";
  }
  const std::vector<int32_t> segment_A(generator->GetSequenceData(0),
                                       generator->GetSequenceData(0) + count_after_A);

  // Phase B: identical audio, identical chunk size. Under the fix, ResetAccumulation()
  // has already cleared previous_pass_tokens_ and emitted_count_ atomically with the
  // rest of the segment state, so segment B decodes from BOS and — because the audio
  // is identical — produces the same tokens as segment A. Under the pre-fix code the
  // stale prefix teacher-forces segment A's tokens on segment B's cross-KV and either
  // suppresses emission entirely or corrupts the token sequence.
  {
    auto chunk = processor->Process(speech.data(), speech.size());
    ASSERT_NE(chunk, nullptr);
    DecodeInputs(*generator, chunk.get());

    auto tail = processor->Flush();
    ASSERT_NE(tail, nullptr);
    DecodeInputs(*generator, tail.get());
  }

  const size_t count_after_B = generator->GetSequenceCount(0);
  ASSERT_GT(count_after_B, count_after_A)
      << "Segment B produced no committed tokens — likely suppressed by stale "
         "emitted_count_/previous_pass_tokens_ from segment A.";

  const std::vector<int32_t> segment_B(generator->GetSequenceData(0) + count_after_A,
                                       generator->GetSequenceData(0) + count_after_B);

  // Same audio + same starting state (BOS) => same tokens. This is the strong
  // assertion that catches the "polluted prefix" failure mode where segment B's
  // decoder pass was teacher-forced by segment A's committed sequence.
  EXPECT_EQ(segment_A, segment_B)
      << "Segment B decoded differently from segment A on identical audio — "
         "the segment-reset bookkeeping was not fully reset.";
}

// Test that reaching the hard segment-memory cap keeps the boundary audio.
//
// On the normal (non-final) encode path the State holds back the last
// total_lookahead frames. When memory crosses max_segment_memory_frames the
// segment must close like Flush/VAD: drain those held-back frames with a final
// encode, refresh cross-KV, decode and commit, THEN reset. If it instead reset
// without draining, the last ~total_lookahead frames of audio would be lost.
//
// The check is model-agnostic: a hard-cap close over a given audio must commit
// the SAME tokens as a Flush over the same audio (both drain the lookahead).
// max_segment_memory_frames is overlaid onto the config so the cap trips on the
// second chunk; the buggy path would commit fewer tokens than the Flush baseline.
TEST(StreamingASRTests, MoonshineHardCapKeepsBoundaryAudio) {
  const std::string model_path = std::string(MODEL_PATH) + "moonshine-streaming-small";
  if (!std::filesystem::exists(model_path))
    GTEST_SKIP() << "Moonshine streaming model not found at " << model_path;

  const size_t chunk_samples =
      static_cast<size_t>(ReadConfigNumber(model_path, "chunk_samples", 8000));
  const float sample_rate =
      static_cast<float>(ReadConfigNumber(model_path, "sample_rate", 16000));
  const double seconds_per_memory_frame =
      ReadConfigNumber(model_path, "seconds_per_memory_frame", 0.02);
  const int lookahead =
      static_cast<int>(ReadConfigNumber(model_path, "total_lookahead", 16));

  // Committed memory grows ~frames_per_chunk per chunk behind a constant
  // total_lookahead holdback, so committed(1) ~= fpc - lookahead and
  // committed(2) ~= 2*fpc - lookahead. Put the cap at the midpoint so it trips
  // on the second chunk (never the first) with ~half a chunk of margin either way.
  const int frames_per_chunk = static_cast<int>(
      (static_cast<double>(chunk_samples) / sample_rate) / seconds_per_memory_frame);
  const int hard_cap = std::max(1, (3 * frames_per_chunk) / 2 - lookahead);

  // Synthetic tone routed through the speech path (Silero VAD would drop it).
  const std::vector<float> speech =
      GenerateSineWave(chunk_samples, /*frequency=*/440.0f, sample_rate);

  // Build a fresh generator from a config with max_segment_memory_frames overlaid,
  // feed two speech chunks, optionally Flush, and return the committed tokens.
  auto run = [&](int cap_frames, bool flush_after) {
    auto config = OgaConfig::Create(model_path.c_str());
    const std::string overlay =
        "{\"model\":{\"moonshine\":{\"max_segment_memory_frames\":" +
        std::to_string(cap_frames) + "}}}";
    config->Overlay(overlay.c_str());
    auto model = OgaModel::Create(*config);
    auto processor = OgaStreamingProcessor::Create(*model);
    auto params = OgaGeneratorParams::Create(*model);
    auto generator = OgaGenerator::Create(*model, *params);
    processor->SetOption("use_vad", "false");
    for (int i = 0; i < 2; ++i) {
      auto chunk = processor->Process(speech.data(), speech.size());
      DecodeInputs(*generator, chunk.get());
    }
    if (flush_after) {
      auto tail = processor->Flush();
      DecodeInputs(*generator, tail.get());
    }
    const size_t count = generator->GetSequenceCount(0);
    const int32_t* data = generator->GetSequenceData(0);
    return std::vector<int32_t>(data, data + count);
  };

  // Baseline: cap effectively disabled; Flush() drains the held-back lookahead
  // and commits every token for the two-chunk audio.
  const std::vector<int32_t> flush_tokens =
      run(/*cap_frames=*/frames_per_chunk * 100, /*flush_after=*/true);

  // Hard cap trips on the second chunk (no Flush). With the fix it drains the
  // same lookahead and commits the same tokens; the pre-fix code drops them.
  const std::vector<int32_t> cap_tokens =
      run(/*cap_frames=*/hard_cap, /*flush_after=*/false);

  if (flush_tokens.empty() && cap_tokens.empty())
    GTEST_SKIP() << "Model emitted 0 tokens for the synthetic tone; cannot check boundary retention.";

  EXPECT_EQ(cap_tokens, flush_tokens)
      << "Hard-cap segment close dropped boundary audio: committed " << cap_tokens.size()
      << " tokens vs. " << flush_tokens.size() << " for the same audio drained via Flush.";
}

// Run every StreamingASR* test above once per streaming ASR model. The
// instantiation prefix "StreamingASR" combined with the StreamingASRParamTests
// fixture yields test names like
// "StreamingASR/StreamingASRParamTests.StreamingASRCreate/nemotron_speech_streaming",
// with the model appended as the parameter suffix.
INSTANTIATE_TEST_SUITE_P(
    StreamingASR, StreamingASRParamTests,
    ::testing::Values(
        StreamingASRModel{"nemotron-speech-streaming", 8960},
        StreamingASRModel{"moonshine-streaming-small", 8000},
        StreamingASRModel{"moonshine-streaming-tiny", 8000}),
    [](const ::testing::TestParamInfo<StreamingASRModel>& info) {
      std::string name = info.param.subdir;
      std::replace(name.begin(), name.end(), '-', '_');
      return name;
    });

#ifndef PARAKEET_TDT_PATH
#define PARAKEET_TDT_PATH MODEL_PATH "parakeet-tdt"
#endif

#ifndef PARAKEET_TDT_AUDIO_JFK
#define PARAKEET_TDT_AUDIO_JFK MODEL_PATH "audios/jfk.flac"
#endif

#ifndef PARAKEET_TDT_AUDIO_TEDLIUM
#define PARAKEET_TDT_AUDIO_TEDLIUM MODEL_PATH "audios/tedlium_long_120s.flac"
#endif

// Test that the Parakeet TDT model + processor + generator construct correctly.
TEST(CAPITests, ParakeetTdtCreate) {
  if (!std::filesystem::exists(PARAKEET_TDT_PATH))
    GTEST_SKIP() << "Parakeet TDT model not found at " << PARAKEET_TDT_PATH;
  auto model = OgaModel::Create(PARAKEET_TDT_PATH);
  auto processor = OgaMultiModalProcessor::Create(*model);
  ASSERT_NE(processor, nullptr);

  auto params = OgaGeneratorParams::Create(*model);
  auto generator = OgaGenerator::Create(*model, *params);
  ASSERT_NE(generator, nullptr);
}

namespace {
std::string RunParakeetTdt(const std::string& audio_path) {
  auto model = OgaModel::Create(PARAKEET_TDT_PATH);
  auto processor = OgaMultiModalProcessor::Create(*model);
  auto tokenizer_stream = OgaTokenizerStream::Create(*processor);

  std::vector<const char*> paths{audio_path.c_str()};
  auto audios = OgaAudios::Load(paths);
  auto inputs = processor->ProcessAudios("", audios.get());

  auto params = OgaGeneratorParams::Create(*model);
  auto generator = OgaGenerator::Create(*model, *params);
  generator->SetInputs(*inputs);

  std::string transcription;
  while (!generator->IsDone()) {
    generator->GenerateNextToken();
    auto count = generator->GetSequenceCount(0);
    if (count == 0) continue;
    auto last = generator->GetSequenceData(0)[count - 1];
    if (auto piece = tokenizer_stream->Decode(last); piece && *piece) {
      transcription += piece;
    }
  }
  return transcription;
}
}  // namespace

// Transcribe the bundled JFK clip and check the output is non-empty.
TEST(CAPITests, ParakeetTdtTranscribeJfk) {
  if (!std::filesystem::exists(PARAKEET_TDT_PATH))
    GTEST_SKIP() << "Parakeet TDT model not found at " << PARAKEET_TDT_PATH;
  if (!std::filesystem::exists(PARAKEET_TDT_AUDIO_JFK))
    GTEST_SKIP() << "Audio not found: " << PARAKEET_TDT_AUDIO_JFK;

  auto transcription = RunParakeetTdt(PARAKEET_TDT_AUDIO_JFK);
  EXPECT_FALSE(transcription.empty());
}

// Transcribe a 120s TED clip and check the output is non-empty.
TEST(CAPITests, ParakeetTdtTranscribeLong) {
  if (!std::filesystem::exists(PARAKEET_TDT_PATH))
    GTEST_SKIP() << "Parakeet TDT model not found at " << PARAKEET_TDT_PATH;
  if (!std::filesystem::exists(PARAKEET_TDT_AUDIO_TEDLIUM))
    GTEST_SKIP() << "Audio not found: " << PARAKEET_TDT_AUDIO_TEDLIUM;

  auto transcription = RunParakeetTdt(PARAKEET_TDT_AUDIO_TEDLIUM);
  EXPECT_FALSE(transcription.empty());
}

// Test that bot/eot/bor/eor throw for models without these tokens configured
TEST(CAPITests, TokenId_Unsupported) {
  // tiny-random-gpt2 model has type "gpt2" which is NOT in the fallback map → throws
  auto model = OgaModel::Create(MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  auto tokenizer = OgaTokenizer::Create(*model);

  EXPECT_THROW(tokenizer->GetBotTokenId(), std::runtime_error);
  EXPECT_THROW(tokenizer->GetEotTokenId(), std::runtime_error);
  EXPECT_THROW(tokenizer->GetBorTokenId(), std::runtime_error);
  EXPECT_THROW(tokenizer->GetEorTokenId(), std::runtime_error);
}

TEST(CAPITests, TokenId_FromConfig) {
  // Create a temporary model directory with bot/eot/bor/eor token IDs in model section
  auto temp_dir = std::filesystem::temp_directory_path() / "oga_test_tool_tags";
  std::filesystem::remove_all(temp_dir);  // Clean up any leftover from a previous failed run
  std::filesystem::create_directories(temp_dir);

  // Copy minimal model files from tiny-random-gpt2
  std::string src_dir = MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32";
  for (const auto& entry : std::filesystem::directory_iterator(src_dir)) {
    if (entry.is_regular_file() && entry.path().filename() != "genai_config.json") {
      std::filesystem::copy_file(entry.path(), temp_dir / entry.path().filename(),
                                 std::filesystem::copy_options::overwrite_existing);
    }
  }

  // Write genai_config.json with token IDs in model section
  {
    std::ofstream f((temp_dir / "genai_config.json").string());
    f << R"({
  "model": {
    "type": "gpt2",
    "pad_token_id": 98,
    "bos_token_id": 98,
    "eos_token_id": 98,
    "vocab_size": 1000,
    "context_length": 512,
    "bot_token_id": 151657,
    "eot_token_id": 151658,
    "bor_token_id": 151659,
    "eor_token_id": 151660,
    "decoder": {
      "session_options": { "provider_options": [] },
      "filename": "past.onnx",
      "num_key_value_heads": 4,
      "head_size": 8,
      "num_hidden_layers": 5,
      "inputs": { "past_names": "past_%d" },
      "outputs": { "present_names": "present_%d" }
    }
  }
})";
  }

  auto model = OgaModel::Create(temp_dir.string().c_str());
  auto tokenizer = OgaTokenizer::Create(*model);

  // Tokenizer returns configured IDs from model section
  EXPECT_EQ(tokenizer->GetBotTokenId(), 151657);
  EXPECT_EQ(tokenizer->GetEotTokenId(), 151658);
  EXPECT_EQ(tokenizer->GetBorTokenId(), 151659);
  EXPECT_EQ(tokenizer->GetEorTokenId(), 151660);

  // Cleanup
  std::filesystem::remove_all(temp_dir);
}

// Regression test for MSRC: malformed audio buffers smaller than the minimum valid
// audio header size must be rejected with an error, not cause a crash.
TEST(CAPITests, LoadAudiosFromBuffersRejectsEmptyBuffer) {
  const void* data_ptr = nullptr;
  size_t data_size = 0;
  OgaAudios* audios = nullptr;
  OgaResult* result = OgaLoadAudiosFromBuffers(&data_ptr, &data_size, 1, &audios);

  // Should return an error for empty buffers.
  ASSERT_NE(result, nullptr);
  EXPECT_NE(std::string(OgaResultGetError(result)).find("empty"), std::string::npos);
  OgaDestroyResult(result);
  // audios should not have been created
  EXPECT_EQ(audios, nullptr);
}

TEST(CAPITests, RequestSetDraftTokensRejectsNullArguments) {
  OgaResult* result = OgaRequestSetDraftTokens(nullptr, nullptr);

  ASSERT_NE(result, nullptr);
  EXPECT_NE(std::string(OgaResultGetError(result)).find("must not be null"),
            std::string::npos);
  OgaDestroyResult(result);
}

TEST(CAPITests, RequestSetDraftTokensRunsProposal) {
  auto model = OgaModel::Create(
      MODEL_PATH "engine/synthetic-paged-per-token");
  auto engine = OgaEngine::Create(*model);

  size_t max_drafts{};
  OgaCheckResult(OgaEngineMaxDraftTokensPerProposal(
      engine.get(), &max_drafts));
  ASSERT_GE(max_drafts, 2u);

  OgaResult* off_thread_result{};
  std::thread off_owner_thread([&] {
    size_t unused{};
    off_thread_result = OgaEngineMaxDraftTokensPerProposal(
        engine.get(), &unused);
  });
  off_owner_thread.join();
  std::unique_ptr<OgaResult> owned_off_thread_result{off_thread_result};
  ASSERT_NE(owned_off_thread_result, nullptr);
  EXPECT_NE(
      std::string(owned_off_thread_result->GetError()).find("owner thread"),
      std::string::npos);

  auto request = engine->CreateRequest();
  auto turn_options = request->CreateTurnOptions();
  turn_options->SetMaxGeneratedTokens(4);
  const std::array<int32_t, 3> prompt{2, 3, 4};
  request->BeginTurn(prompt, turn_options.get());
  EXPECT_EQ(RunOne(*engine).token, 9);

  const std::array<int32_t, 2> proposed_tokens{15, 22};
  auto proposal = OgaSequences::Create();
  proposal->Append(proposed_tokens.data(), proposed_tokens.size());
  OgaCheckResult(OgaRequestSetDraftTokens(
      request.get(), proposal.get()));

  auto buffer = engine->CreateEventBuffer(3);
  ASSERT_EQ(engine->Run(*buffer), 3u);
  const std::array<int32_t, 3> expected_tokens{15, 22, 30};
  for (size_t index = 0; index < expected_tokens.size(); ++index) {
    const auto* event = buffer->Get(index);
    ASSERT_NE(event, nullptr);
    EXPECT_EQ(event->Token(), expected_tokens[index]);
    EXPECT_NE(event->Flags() & OgaEngineEventFlag_Token, 0u);
  }
  EXPECT_NE(
      buffer->Get(2)->Flags() & OgaEngineEventFlag_TurnFinished,
      0u);
  request->Close();
}

TEST(CAPITests, AllPadPrefillSingleAndBatched) {
  auto model = OgaModel::Create(MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  constexpr int32_t kPadTokenId = 98;
  auto read_int_tensor = [](OgaTensor& tensor) {
    const auto shape = tensor.Shape();
    size_t count = 1;
    for (int64_t dim : shape) count *= static_cast<size_t>(dim);
    std::vector<int64_t> out(count);
    if (tensor.Type() == OgaElementType_int64) {
      const auto* data = reinterpret_cast<const int64_t*>(tensor.Data());
      std::copy_n(data, count, out.begin());
    } else {
      const auto* data = reinterpret_cast<const int32_t*>(tensor.Data());
      for (size_t i = 0; i < count; ++i) out[i] = data[i];
    }
    return out;
  };

  {
    auto params = OgaGeneratorParams::Create(*model);
    params->SetSearchOption("min_length", 5);
    params->SetSearchOption("max_length", 8);
    auto generator = OgaGenerator::Create(*model, *params);
    const std::array<int32_t, 3> all_pad_prompt{kPadTokenId, kPadTokenId, kPadTokenId};
    generator->AppendTokens(all_pad_prompt.data(), all_pad_prompt.size());
    generator->GenerateNextToken();
    generator->GenerateNextToken();
    ASSERT_EQ(generator->GetSequenceCount(0), 5u);
    const auto* seq0_out = generator->GetSequenceData(0);
    ASSERT_NE(seq0_out, nullptr);
    EXPECT_EQ(seq0_out[0], kPadTokenId);
    EXPECT_EQ(seq0_out[1], kPadTokenId);
    EXPECT_EQ(seq0_out[2], kPadTokenId);
  }

  // Default AppendTokenSequences without explicit lengths preserves caller-supplied pad masking:
  // with rows [7, PAD] and [8, 9], row 0 masks PAD and uses token 7 for next-token scores,
  // while opt-in AppendTokenSequencesWithLengths({2, 2}) keeps PAD unmasked as a real token.
  {
    constexpr size_t kVocabSize = 1000;
    auto params = OgaGeneratorParams::Create(*model);
    params->SetSearchOption("max_length", 8);
    params->SetSearchOption("batch_size", 2);

    auto sequences = OgaSequences::Create();
    const std::array<int32_t, 2> row0{7, kPadTokenId};
    const std::array<int32_t, 2> row1{8, 9};
    sequences->Append(row0.data(), row0.size());
    sequences->Append(row1.data(), row1.size());

    auto default_gen = OgaGenerator::Create(*model, *params);
    default_gen->AppendTokenSequences(*sequences);
    EXPECT_EQ(read_int_tensor(*default_gen->GetInput("attention_mask")),
              (std::vector<int64_t>{1, 0, 1, 1}));
    EXPECT_EQ(read_int_tensor(*default_gen->GetInput("position_ids")),
              (std::vector<int64_t>{0, 0, 0, 1}));
    {
      auto raw_logits = default_gen->GetOutput("logits");
      const auto* raw_data = reinterpret_cast<const float*>(raw_logits->Data());
      auto sliced_logits = default_gen->GetLogits();
      const auto* sliced_data = reinterpret_cast<const float*>(sliced_logits->Data());
      EXPECT_FLOAT_EQ(sliced_data[0], raw_data[0]);
      EXPECT_FLOAT_EQ(sliced_data[kVocabSize], raw_data[3 * kVocabSize]);
    }

    auto opt_in_gen = OgaGenerator::Create(*model, *params);
    const std::array<size_t, 2> exact_lengths{2, 2};
    opt_in_gen->AppendTokenSequences(*sequences, exact_lengths.data(), exact_lengths.size());
    EXPECT_EQ(read_int_tensor(*opt_in_gen->GetInput("attention_mask")),
              (std::vector<int64_t>{1, 1, 1, 1}));
    EXPECT_EQ(read_int_tensor(*opt_in_gen->GetInput("position_ids")),
              (std::vector<int64_t>{0, 1, 0, 1}));
    {
      auto raw_logits = opt_in_gen->GetOutput("logits");
      const auto* raw_data = reinterpret_cast<const float*>(raw_logits->Data());
      auto sliced_logits = opt_in_gen->GetLogits();
      const auto* sliced_data = reinterpret_cast<const float*>(sliced_logits->Data());
      EXPECT_FLOAT_EQ(sliced_data[0], raw_data[1 * kVocabSize]);
      EXPECT_FLOAT_EQ(sliced_data[kVocabSize], raw_data[3 * kVocabSize]);
    }

    auto bad_count_gen = OgaGenerator::Create(*model, *params);
    const std::array<size_t, 1> short_lengths{2};
    EXPECT_THROW(bad_count_gen->AppendTokenSequences(
                     *sequences, short_lengths.data(), short_lengths.size()),
                 std::runtime_error);
    const std::array<size_t, 2> too_long_lengths{3, 2};
    EXPECT_THROW(bad_count_gen->AppendTokenSequences(
                     *sequences, too_long_lengths.data(), too_long_lengths.size()),
                 std::runtime_error);

    // All-zero valid_lengths replaces ignored suffix tokens with pad_token_id placeholders.
    auto all_zero_seqs = OgaSequences::Create();
    const std::array<int32_t, 2> ignored_oov{999999, 888888};
    all_zero_seqs->Append(ignored_oov.data(), ignored_oov.size());
    all_zero_seqs->Append(ignored_oov.data(), ignored_oov.size());
    const std::array<size_t, 2> zero_lengths{0, 0};
    auto all_zero_gen = OgaGenerator::Create(*model, *params);
    all_zero_gen->AppendTokenSequences(*all_zero_seqs, zero_lengths.data(), zero_lengths.size());
    EXPECT_EQ(read_int_tensor(*all_zero_gen->GetInput("attention_mask")),
              (std::vector<int64_t>{0, 0}));
    EXPECT_EQ(all_zero_gen->GetSequenceData(0)[0], kPadTokenId);
    EXPECT_EQ(all_zero_gen->GetSequenceData(1)[0], kPadTokenId);

    // Unsupported model states fail closed before mutating sequence state.
    for (const char* unsupported_path : {MODEL_PATH "lfm2-vl",
                                         MODEL_PATH "hf-internal-testing/tiny-random-lfm2-fp32"}) {
      auto unsupported_model = OgaModel::Create(unsupported_path);
      auto unsupported_params = OgaGeneratorParams::Create(*unsupported_model);
      auto unsupported_gen = OgaGenerator::Create(*unsupported_model, *unsupported_params);
      auto single_seq = OgaSequences::Create();
      const std::array<int32_t, 2> tok{2, 3};
      single_seq->Append(tok.data(), tok.size());
      const std::array<size_t, 1> single_len{2};
      EXPECT_THROW(unsupported_gen->AppendTokenSequences(
                       *single_seq, single_len.data(), single_len.size()),
                   std::runtime_error);
      EXPECT_EQ(unsupported_gen->TokenCount(), 0u);
    }
  }

  // Batched AppendTokenSequencesWithLengths with an explicit empty sequence (row 1 valid length == 0).
  {
    auto params = OgaGeneratorParams::Create(*model);
    params->SetSearchOption("min_length", 5);
    params->SetSearchOption("max_length", 8);
    params->SetSearchOption("batch_size", 2);
    auto generator = OgaGenerator::Create(*model, *params);
    auto sequences = OgaSequences::Create();
    const std::array<int32_t, 3> seq0{2, 3, 4};
    sequences->Append(seq0.data(), seq0.size());
    sequences->Append(nullptr, 0);
    const std::array<size_t, 2> valid_lengths{seq0.size(), 0};
    generator->AppendTokenSequences(*sequences, valid_lengths.data(), valid_lengths.size());
    EXPECT_EQ(read_int_tensor(*generator->GetInput("attention_mask")),
              (std::vector<int64_t>{1, 1, 1, 0, 0, 0}));
    EXPECT_EQ(read_int_tensor(*generator->GetInput("position_ids")),
              (std::vector<int64_t>{0, 1, 2, 0, 0, 0}));
    generator->GenerateNextToken();
    generator->GenerateNextToken();
    EXPECT_EQ(read_int_tensor(*generator->GetInput("position_ids")),
              (std::vector<int64_t>{3, 0}));
    ASSERT_EQ(generator->GetSequenceCount(0), 5u);
    ASSERT_EQ(generator->GetSequenceCount(1), 5u);
  }

  // Batched AppendTokenSequencesWithLengths preserves real BOS/EOS tokens equal to pad_token_id (98).
  {
    auto params = OgaGeneratorParams::Create(*model);
    params->SetSearchOption("min_length", 4);
    params->SetSearchOption("max_length", 8);
    params->SetSearchOption("batch_size", 2);
    auto generator = OgaGenerator::Create(*model, *params);
    auto sequences = OgaSequences::Create();
    const std::array<int32_t, 2> seq0{2, kPadTokenId};
    const std::array<int32_t, 1> seq1{kPadTokenId};
    sequences->Append(seq0.data(), seq0.size());
    sequences->Append(seq1.data(), seq1.size());
    const std::array<size_t, 2> valid_lengths{seq0.size(), seq1.size()};
    generator->AppendTokenSequences(*sequences, valid_lengths.data(), valid_lengths.size());
    EXPECT_EQ(read_int_tensor(*generator->GetInput("attention_mask")),
              (std::vector<int64_t>{1, 1, 1, 0}));
    EXPECT_EQ(read_int_tensor(*generator->GetInput("position_ids")),
              (std::vector<int64_t>{0, 1, 0, 0}));
    generator->GenerateNextToken();
    generator->GenerateNextToken();
    EXPECT_EQ(read_int_tensor(*generator->GetInput("position_ids")),
              (std::vector<int64_t>{2, 1}));
  }

  // Legacy flat AppendTokens without per-row lengths infers an all-pad row from pad_token_id.
  {
    auto params = OgaGeneratorParams::Create(*model);
    params->SetSearchOption("min_length", 5);
    params->SetSearchOption("max_length", 8);
    params->SetSearchOption("batch_size", 2);
    auto generator = OgaGenerator::Create(*model, *params);
    const std::array<int32_t, 6> flat_batch{2, 3, 4, kPadTokenId, kPadTokenId, kPadTokenId};
    generator->AppendTokens(flat_batch.data(), flat_batch.size());
    EXPECT_EQ(read_int_tensor(*generator->GetInput("attention_mask")),
              (std::vector<int64_t>{1, 1, 1, 0, 0, 0}));
    EXPECT_EQ(read_int_tensor(*generator->GetInput("position_ids")),
              (std::vector<int64_t>{0, 1, 2, 0, 0, 0}));
    generator->GenerateNextToken();
    generator->GenerateNextToken();
    ASSERT_EQ(generator->GetSequenceCount(0), 5u);
    ASSERT_EQ(generator->GetSequenceCount(1), 5u);
    const auto* seq0_out = generator->GetSequenceData(0);
    const auto* seq1_out = generator->GetSequenceData(1);
    ASSERT_NE(seq0_out, nullptr);
    ASSERT_NE(seq1_out, nullptr);
    EXPECT_EQ(seq0_out[0], 2);
    EXPECT_EQ(seq0_out[1], 3);
    EXPECT_EQ(seq0_out[2], 4);
    EXPECT_EQ(seq1_out[0], kPadTokenId);
  }

  // Single-sequence beam search: default AppendTokenSequences masks trailing pad_token_id, while
  // opt-in AppendTokenSequencesWithLengths preserves it.
  {
    constexpr size_t kVocabSize = 1000;
    auto params = OgaGeneratorParams::Create(*model);
    params->SetSearchOption("max_length", 8);
    params->SetSearchOption("num_beams", 2);
    auto sequences = OgaSequences::Create();
    const std::array<int32_t, 3> seq0{2, 3, kPadTokenId};
    sequences->Append(seq0.data(), seq0.size());

    auto default_beam_gen = OgaGenerator::Create(*model, *params);
    default_beam_gen->AppendTokenSequences(*sequences);
    {
      auto raw_logits = default_beam_gen->GetOutput("logits");
      const auto* raw_data = reinterpret_cast<const float*>(raw_logits->Data());
      auto sliced_logits = default_beam_gen->GetLogits();
      const auto* sliced_data = reinterpret_cast<const float*>(sliced_logits->Data());
      EXPECT_FLOAT_EQ(sliced_data[0], raw_data[1 * kVocabSize]);
    }

    auto opt_in_beam_gen = OgaGenerator::Create(*model, *params);
    const std::array<size_t, 1> valid_lengths{seq0.size()};
    opt_in_beam_gen->AppendTokenSequences(*sequences, valid_lengths.data(), valid_lengths.size());
    {
      auto raw_logits = opt_in_beam_gen->GetOutput("logits");
      const auto* raw_data = reinterpret_cast<const float*>(raw_logits->Data());
      auto sliced_logits = opt_in_beam_gen->GetLogits();
      const auto* sliced_data = reinterpret_cast<const float*>(sliced_logits->Data());
      EXPECT_FLOAT_EQ(sliced_data[0], raw_data[2 * kVocabSize]);
    }
  }
}

TEST(CAPITests, SlidingWindowKvCachePrefillDecodeAndContinuation) {
  static constexpr uint8_t kWindowedKvGraph[] = {
      0x08, 0x08, 0x3a, 0xee, 0x10, 0x0a, 0x25, 0x0a, 0x09, 0x69, 0x6e, 0x70, 0x75, 0x74, 0x5f, 0x69,
      0x64, 0x73, 0x12, 0x07, 0x74, 0x6f, 0x6b, 0x5f, 0x69, 0x36, 0x34, 0x22, 0x04, 0x43, 0x61, 0x73,
      0x74, 0x2a, 0x09, 0x0a, 0x02, 0x74, 0x6f, 0x18, 0x07, 0xa0, 0x01, 0x02, 0x0a, 0x25, 0x0a, 0x07,
      0x74, 0x6f, 0x6b, 0x5f, 0x69, 0x36, 0x34, 0x0a, 0x09, 0x6b, 0x65, 0x79, 0x5f, 0x73, 0x68, 0x61,
      0x70, 0x65, 0x12, 0x06, 0x74, 0x6f, 0x6b, 0x5f, 0x34, 0x64, 0x22, 0x07, 0x52, 0x65, 0x73, 0x68,
      0x61, 0x70, 0x65, 0x0a, 0x24, 0x0a, 0x06, 0x74, 0x6f, 0x6b, 0x5f, 0x34, 0x64, 0x0a, 0x0b, 0x6b,
      0x65, 0x79, 0x5f, 0x77, 0x65, 0x69, 0x67, 0x68, 0x74, 0x73, 0x12, 0x08, 0x70, 0x6b, 0x65, 0x79,
      0x5f, 0x69, 0x36, 0x34, 0x22, 0x03, 0x4d, 0x75, 0x6c, 0x0a, 0x2a, 0x0a, 0x08, 0x70, 0x6b, 0x65,
      0x79, 0x5f, 0x69, 0x36, 0x34, 0x12, 0x0d, 0x70, 0x72, 0x65, 0x73, 0x65, 0x6e, 0x74, 0x2e, 0x30,
      0x2e, 0x6b, 0x65, 0x79, 0x22, 0x04, 0x43, 0x61, 0x73, 0x74, 0x2a, 0x09, 0x0a, 0x02, 0x74, 0x6f,
      0x18, 0x02, 0xa0, 0x01, 0x02, 0x0a, 0x27, 0x0a, 0x0c, 0x70, 0x6f, 0x73, 0x69, 0x74, 0x69, 0x6f,
      0x6e, 0x5f, 0x69, 0x64, 0x73, 0x0a, 0x07, 0x6f, 0x6e, 0x65, 0x5f, 0x69, 0x36, 0x34, 0x12, 0x09,
      0x70, 0x6f, 0x73, 0x5f, 0x70, 0x6c, 0x75, 0x73, 0x31, 0x22, 0x03, 0x41, 0x64, 0x64, 0x0a, 0x27,
      0x0a, 0x09, 0x70, 0x6f, 0x73, 0x5f, 0x70, 0x6c, 0x75, 0x73, 0x31, 0x0a, 0x09, 0x76, 0x61, 0x6c,
      0x5f, 0x73, 0x68, 0x61, 0x70, 0x65, 0x12, 0x06, 0x70, 0x6f, 0x73, 0x5f, 0x34, 0x64, 0x22, 0x07,
      0x52, 0x65, 0x73, 0x68, 0x61, 0x70, 0x65, 0x0a, 0x24, 0x0a, 0x06, 0x70, 0x6f, 0x73, 0x5f, 0x34,
      0x64, 0x0a, 0x0b, 0x76, 0x61, 0x6c, 0x5f, 0x77, 0x65, 0x69, 0x67, 0x68, 0x74, 0x73, 0x12, 0x08,
      0x70, 0x76, 0x61, 0x6c, 0x5f, 0x69, 0x36, 0x34, 0x22, 0x03, 0x4d, 0x75, 0x6c, 0x0a, 0x2c, 0x0a,
      0x08, 0x70, 0x76, 0x61, 0x6c, 0x5f, 0x69, 0x36, 0x34, 0x12, 0x0f, 0x70, 0x72, 0x65, 0x73, 0x65,
      0x6e, 0x74, 0x2e, 0x30, 0x2e, 0x76, 0x61, 0x6c, 0x75, 0x65, 0x22, 0x04, 0x43, 0x61, 0x73, 0x74,
      0x2a, 0x09, 0x0a, 0x02, 0x74, 0x6f, 0x18, 0x02, 0xa0, 0x01, 0x02, 0x0a, 0x36, 0x0a, 0x15, 0x70,
      0x61, 0x73, 0x74, 0x5f, 0x6b, 0x65, 0x79, 0x5f, 0x76, 0x61, 0x6c, 0x75, 0x65, 0x73, 0x2e, 0x30,
      0x2e, 0x6b, 0x65, 0x79, 0x12, 0x0c, 0x70, 0x61, 0x73, 0x74, 0x5f, 0x6b, 0x65, 0x79, 0x5f, 0x69,
      0x36, 0x34, 0x22, 0x04, 0x43, 0x61, 0x73, 0x74, 0x2a, 0x09, 0x0a, 0x02, 0x74, 0x6f, 0x18, 0x07,
      0xa0, 0x01, 0x02, 0x0a, 0x37, 0x0a, 0x0c, 0x70, 0x61, 0x73, 0x74, 0x5f, 0x6b, 0x65, 0x79, 0x5f,
      0x69, 0x36, 0x34, 0x0a, 0x08, 0x70, 0x6b, 0x65, 0x79, 0x5f, 0x69, 0x36, 0x34, 0x12, 0x08, 0x66,
      0x75, 0x6c, 0x6c, 0x5f, 0x6b, 0x65, 0x79, 0x22, 0x06, 0x43, 0x6f, 0x6e, 0x63, 0x61, 0x74, 0x2a,
      0x0b, 0x0a, 0x04, 0x61, 0x78, 0x69, 0x73, 0x18, 0x03, 0xa0, 0x01, 0x02, 0x0a, 0x2e, 0x0a, 0x0e,
      0x61, 0x74, 0x74, 0x65, 0x6e, 0x74, 0x69, 0x6f, 0x6e, 0x5f, 0x6d, 0x61, 0x73, 0x6b, 0x0a, 0x09,
      0x6b, 0x65, 0x79, 0x5f, 0x73, 0x68, 0x61, 0x70, 0x65, 0x12, 0x08, 0x6d, 0x61, 0x73, 0x6b, 0x5f,
      0x6b, 0x65, 0x79, 0x22, 0x07, 0x52, 0x65, 0x73, 0x68, 0x61, 0x70, 0x65, 0x0a, 0x25, 0x0a, 0x08,
      0x66, 0x75, 0x6c, 0x6c, 0x5f, 0x6b, 0x65, 0x79, 0x0a, 0x08, 0x6d, 0x61, 0x73, 0x6b, 0x5f, 0x6b,
      0x65, 0x79, 0x12, 0x0a, 0x6d, 0x61, 0x73, 0x6b, 0x65, 0x64, 0x5f, 0x6b, 0x65, 0x79, 0x22, 0x03,
      0x4d, 0x75, 0x6c, 0x0a, 0x31, 0x0a, 0x0a, 0x6d, 0x61, 0x73, 0x6b, 0x65, 0x64, 0x5f, 0x6b, 0x65,
      0x79, 0x12, 0x07, 0x6b, 0x65, 0x79, 0x5f, 0x73, 0x75, 0x6d, 0x22, 0x09, 0x52, 0x65, 0x64, 0x75,
      0x63, 0x65, 0x53, 0x75, 0x6d, 0x2a, 0x0f, 0x0a, 0x08, 0x6b, 0x65, 0x65, 0x70, 0x64, 0x69, 0x6d,
      0x73, 0x18, 0x00, 0xa0, 0x01, 0x02, 0x0a, 0x38, 0x0a, 0x17, 0x70, 0x61, 0x73, 0x74, 0x5f, 0x6b,
      0x65, 0x79, 0x5f, 0x76, 0x61, 0x6c, 0x75, 0x65, 0x73, 0x2e, 0x30, 0x2e, 0x76, 0x61, 0x6c, 0x75,
      0x65, 0x12, 0x0c, 0x70, 0x61, 0x73, 0x74, 0x5f, 0x76, 0x61, 0x6c, 0x5f, 0x69, 0x36, 0x34, 0x22,
      0x04, 0x43, 0x61, 0x73, 0x74, 0x2a, 0x09, 0x0a, 0x02, 0x74, 0x6f, 0x18, 0x07, 0xa0, 0x01, 0x02,
      0x0a, 0x37, 0x0a, 0x0c, 0x70, 0x61, 0x73, 0x74, 0x5f, 0x76, 0x61, 0x6c, 0x5f, 0x69, 0x36, 0x34,
      0x0a, 0x08, 0x70, 0x76, 0x61, 0x6c, 0x5f, 0x69, 0x36, 0x34, 0x12, 0x08, 0x66, 0x75, 0x6c, 0x6c,
      0x5f, 0x76, 0x61, 0x6c, 0x22, 0x06, 0x43, 0x6f, 0x6e, 0x63, 0x61, 0x74, 0x2a, 0x0b, 0x0a, 0x04,
      0x61, 0x78, 0x69, 0x73, 0x18, 0x02, 0xa0, 0x01, 0x02, 0x0a, 0x2e, 0x0a, 0x0e, 0x61, 0x74, 0x74,
      0x65, 0x6e, 0x74, 0x69, 0x6f, 0x6e, 0x5f, 0x6d, 0x61, 0x73, 0x6b, 0x0a, 0x09, 0x76, 0x61, 0x6c,
      0x5f, 0x73, 0x68, 0x61, 0x70, 0x65, 0x12, 0x08, 0x6d, 0x61, 0x73, 0x6b, 0x5f, 0x76, 0x61, 0x6c,
      0x22, 0x07, 0x52, 0x65, 0x73, 0x68, 0x61, 0x70, 0x65, 0x0a, 0x25, 0x0a, 0x08, 0x66, 0x75, 0x6c,
      0x6c, 0x5f, 0x76, 0x61, 0x6c, 0x0a, 0x08, 0x6d, 0x61, 0x73, 0x6b, 0x5f, 0x76, 0x61, 0x6c, 0x12,
      0x0a, 0x6d, 0x61, 0x73, 0x6b, 0x65, 0x64, 0x5f, 0x76, 0x61, 0x6c, 0x22, 0x03, 0x4d, 0x75, 0x6c,
      0x0a, 0x31, 0x0a, 0x0a, 0x6d, 0x61, 0x73, 0x6b, 0x65, 0x64, 0x5f, 0x76, 0x61, 0x6c, 0x12, 0x07,
      0x76, 0x61, 0x6c, 0x5f, 0x73, 0x75, 0x6d, 0x22, 0x09, 0x52, 0x65, 0x64, 0x75, 0x63, 0x65, 0x53,
      0x75, 0x6d, 0x2a, 0x0f, 0x0a, 0x08, 0x6b, 0x65, 0x65, 0x70, 0x64, 0x69, 0x6d, 0x73, 0x18, 0x00,
      0xa0, 0x01, 0x02, 0x0a, 0x29, 0x0a, 0x07, 0x74, 0x6f, 0x6b, 0x5f, 0x69, 0x36, 0x34, 0x0a, 0x0a,
      0x75, 0x6e, 0x73, 0x71, 0x5f, 0x61, 0x78, 0x69, 0x73, 0x32, 0x12, 0x07, 0x63, 0x68, 0x30, 0x5f,
      0x69, 0x36, 0x34, 0x22, 0x09, 0x55, 0x6e, 0x73, 0x71, 0x75, 0x65, 0x65, 0x7a, 0x65, 0x0a, 0x1f,
      0x0a, 0x07, 0x63, 0x68, 0x30, 0x5f, 0x69, 0x36, 0x34, 0x12, 0x03, 0x63, 0x68, 0x30, 0x22, 0x04,
      0x43, 0x61, 0x73, 0x74, 0x2a, 0x09, 0x0a, 0x02, 0x74, 0x6f, 0x18, 0x01, 0xa0, 0x01, 0x02, 0x0a,
      0x2e, 0x0a, 0x0c, 0x70, 0x6f, 0x73, 0x69, 0x74, 0x69, 0x6f, 0x6e, 0x5f, 0x69, 0x64, 0x73, 0x0a,
      0x0a, 0x75, 0x6e, 0x73, 0x71, 0x5f, 0x61, 0x78, 0x69, 0x73, 0x32, 0x12, 0x07, 0x63, 0x68, 0x31,
      0x5f, 0x69, 0x36, 0x34, 0x22, 0x09, 0x55, 0x6e, 0x73, 0x71, 0x75, 0x65, 0x65, 0x7a, 0x65, 0x0a,
      0x1f, 0x0a, 0x07, 0x63, 0x68, 0x31, 0x5f, 0x69, 0x36, 0x34, 0x12, 0x03, 0x63, 0x68, 0x31, 0x22,
      0x04, 0x43, 0x61, 0x73, 0x74, 0x2a, 0x09, 0x0a, 0x02, 0x74, 0x6f, 0x18, 0x01, 0xa0, 0x01, 0x02,
      0x0a, 0x1d, 0x0a, 0x03, 0x63, 0x68, 0x30, 0x0a, 0x06, 0x7a, 0x65, 0x72, 0x6f, 0x5f, 0x66, 0x12,
      0x09, 0x7a, 0x65, 0x72, 0x6f, 0x73, 0x5f, 0x73, 0x65, 0x71, 0x22, 0x03, 0x4d, 0x75, 0x6c, 0x0a,
      0x25, 0x0a, 0x07, 0x6b, 0x65, 0x79, 0x5f, 0x73, 0x75, 0x6d, 0x12, 0x09, 0x6b, 0x65, 0x79, 0x5f,
      0x73, 0x75, 0x6d, 0x5f, 0x66, 0x22, 0x04, 0x43, 0x61, 0x73, 0x74, 0x2a, 0x09, 0x0a, 0x02, 0x74,
      0x6f, 0x18, 0x01, 0xa0, 0x01, 0x02, 0x0a, 0x2b, 0x0a, 0x09, 0x6b, 0x65, 0x79, 0x5f, 0x73, 0x75,
      0x6d, 0x5f, 0x66, 0x0a, 0x09, 0x73, 0x63, 0x61, 0x6c, 0x61, 0x72, 0x5f, 0x33, 0x64, 0x12, 0x0a,
      0x6b, 0x65, 0x79, 0x5f, 0x73, 0x75, 0x6d, 0x5f, 0x33, 0x64, 0x22, 0x07, 0x52, 0x65, 0x73, 0x68,
      0x61, 0x70, 0x65, 0x0a, 0x21, 0x0a, 0x09, 0x7a, 0x65, 0x72, 0x6f, 0x73, 0x5f, 0x73, 0x65, 0x71,
      0x0a, 0x0a, 0x6b, 0x65, 0x79, 0x5f, 0x73, 0x75, 0x6d, 0x5f, 0x33, 0x64, 0x12, 0x03, 0x63, 0x68,
      0x32, 0x22, 0x03, 0x41, 0x64, 0x64, 0x0a, 0x25, 0x0a, 0x07, 0x76, 0x61, 0x6c, 0x5f, 0x73, 0x75,
      0x6d, 0x12, 0x09, 0x76, 0x61, 0x6c, 0x5f, 0x73, 0x75, 0x6d, 0x5f, 0x66, 0x22, 0x04, 0x43, 0x61,
      0x73, 0x74, 0x2a, 0x09, 0x0a, 0x02, 0x74, 0x6f, 0x18, 0x01, 0xa0, 0x01, 0x02, 0x0a, 0x2b, 0x0a,
      0x09, 0x76, 0x61, 0x6c, 0x5f, 0x73, 0x75, 0x6d, 0x5f, 0x66, 0x0a, 0x09, 0x73, 0x63, 0x61, 0x6c, 0x61,
      0x72, 0x5f, 0x33, 0x64, 0x12, 0x0a, 0x76, 0x61, 0x6c, 0x5f, 0x73, 0x75, 0x6d, 0x5f, 0x33, 0x64,
      0x22, 0x07, 0x52, 0x65, 0x73, 0x68, 0x61, 0x70, 0x65, 0x0a, 0x21, 0x0a, 0x09, 0x7a, 0x65, 0x72,
      0x6f, 0x73, 0x5f, 0x73, 0x65, 0x71, 0x0a, 0x0a, 0x76, 0x61, 0x6c, 0x5f, 0x73, 0x75, 0x6d, 0x5f,
      0x33, 0x64, 0x12, 0x03, 0x63, 0x68, 0x33, 0x22, 0x03, 0x41, 0x64, 0x64, 0x0a, 0x27, 0x0a, 0x07,
      0x6b, 0x65, 0x79, 0x5f, 0x73, 0x75, 0x6d, 0x0a, 0x07, 0x74, 0x65, 0x6e, 0x5f, 0x69, 0x36, 0x34,
      0x12, 0x0e, 0x61, 0x63, 0x74, 0x69, 0x76, 0x65, 0x5f, 0x74, 0x6f, 0x6b, 0x5f, 0x73, 0x75, 0x6d,
      0x22, 0x03, 0x44, 0x69, 0x76, 0x0a, 0x2c, 0x0a, 0x0c, 0x70, 0x6f, 0x73, 0x69, 0x74, 0x69, 0x6f,
      0x6e, 0x5f, 0x69, 0x64, 0x73, 0x0a, 0x0e, 0x61, 0x63, 0x74, 0x69, 0x76, 0x65, 0x5f, 0x74, 0x6f,
      0x6b, 0x5f, 0x73, 0x75, 0x6d, 0x12, 0x07, 0x72, 0x61, 0x77, 0x5f, 0x69, 0x64, 0x78, 0x22, 0x03,
      0x41, 0x64, 0x64, 0x0a, 0x24, 0x0a, 0x07, 0x72, 0x61, 0x77, 0x5f, 0x69, 0x64, 0x78, 0x0a, 0x07,
      0x74, 0x65, 0x6e, 0x5f, 0x69, 0x36, 0x34, 0x12, 0x0b, 0x70, 0x65, 0x61, 0x6b, 0x5f, 0x6f, 0x66,
      0x66, 0x73, 0x65, 0x74, 0x22, 0x03, 0x4d, 0x6f, 0x64, 0x0a, 0x4f, 0x0a, 0x0b, 0x70, 0x65, 0x61,
      0x6b, 0x5f, 0x6f, 0x66, 0x66, 0x73, 0x65, 0x74, 0x0a, 0x0a, 0x70, 0x65, 0x61, 0x6b, 0x5f, 0x64,
      0x65, 0x70, 0x74, 0x68, 0x0a, 0x09, 0x70, 0x65, 0x61, 0x6b, 0x5f, 0x76, 0x61, 0x6c, 0x73, 0x12,
      0x0b, 0x74, 0x61, 0x69, 0x6c, 0x5f, 0x6c, 0x6f, 0x67, 0x69, 0x74, 0x73, 0x22, 0x06, 0x4f, 0x6e,
      0x65, 0x48, 0x6f, 0x74, 0x2a, 0x14, 0x0a, 0x04, 0x61, 0x78, 0x69, 0x73, 0x18, 0xff, 0xff, 0xff,
      0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01, 0xa0, 0x01, 0x02, 0x0a, 0x3e, 0x0a, 0x03, 0x63, 0x68,
      0x30, 0x0a, 0x03, 0x63, 0x68, 0x31, 0x0a, 0x03, 0x63, 0x68, 0x32, 0x0a, 0x03, 0x63, 0x68, 0x33,
      0x0a, 0x0b, 0x74, 0x61, 0x69, 0x6c, 0x5f, 0x6c, 0x6f, 0x67, 0x69, 0x74, 0x73, 0x12, 0x06, 0x6c,
      0x6f, 0x67, 0x69, 0x74, 0x73, 0x22, 0x06, 0x43, 0x6f, 0x6e, 0x63, 0x61, 0x74, 0x2a, 0x0b, 0x0a,
      0x04, 0x61, 0x78, 0x69, 0x73, 0x18, 0x02, 0xa0, 0x01, 0x02, 0x12, 0x10, 0x77, 0x69, 0x6e, 0x64,
      0x6f, 0x77, 0x65, 0x64, 0x5f, 0x6b, 0x76, 0x5f, 0x74, 0x65, 0x73, 0x74, 0x2a, 0x1e, 0x08, 0x04,
      0x10, 0x07, 0x3a, 0x0d, 0x01, 0x01, 0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
      0x01, 0x42, 0x09, 0x6b, 0x65, 0x79, 0x5f, 0x73, 0x68, 0x61, 0x70, 0x65, 0x2a, 0x1e, 0x08, 0x04,
      0x10, 0x07, 0x3a, 0x0d, 0x01, 0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01,
      0x01, 0x42, 0x09, 0x76, 0x61, 0x6c, 0x5f, 0x73, 0x68, 0x61, 0x70, 0x65, 0x2a, 0x1d, 0x08, 0x02,
      0x08, 0x01, 0x08, 0x02, 0x08, 0x01, 0x10, 0x07, 0x3a, 0x04, 0x01, 0x02, 0x03, 0x04, 0x42, 0x0b,
      0x6b, 0x65, 0x79, 0x5f, 0x77, 0x65, 0x69, 0x67, 0x68, 0x74, 0x73, 0x2a, 0x1d, 0x08, 0x02, 0x08,
      0x01, 0x08, 0x01, 0x08, 0x02, 0x10, 0x07, 0x3a, 0x04, 0x01, 0x02, 0x03, 0x04, 0x42, 0x0b, 0x76,
      0x61, 0x6c, 0x5f, 0x77, 0x65, 0x69, 0x67, 0x68, 0x74, 0x73, 0x2a, 0x10, 0x08, 0x01, 0x10, 0x07,
      0x3a, 0x01, 0x01, 0x42, 0x07, 0x6f, 0x6e, 0x65, 0x5f, 0x69, 0x36, 0x34, 0x2a, 0x10, 0x08, 0x01,
      0x10, 0x07, 0x3a, 0x01, 0x0a, 0x42, 0x07, 0x74, 0x65, 0x6e, 0x5f, 0x69, 0x36, 0x34, 0x2a, 0x13,
      0x08, 0x01, 0x10, 0x07, 0x3a, 0x01, 0x02, 0x42, 0x0a, 0x75, 0x6e, 0x73, 0x71, 0x5f, 0x61, 0x78,
      0x69, 0x73, 0x32, 0x2a, 0x14, 0x08, 0x03, 0x10, 0x07, 0x3a, 0x03, 0x01, 0x01, 0x01, 0x42, 0x09,
      0x73, 0x63, 0x61, 0x6c, 0x61, 0x72, 0x5f, 0x33, 0x64, 0x2a, 0x12, 0x08, 0x01, 0x10, 0x01, 0x22,
      0x04, 0x00, 0x00, 0x00, 0x00, 0x42, 0x06, 0x7a, 0x65, 0x72, 0x6f, 0x5f, 0x66, 0x2a, 0x11, 0x10,
      0x07, 0x3a, 0x01, 0x0c, 0x42, 0x0a, 0x70, 0x65, 0x61, 0x6b, 0x5f, 0x64, 0x65, 0x70, 0x74, 0x68,
      0x2a, 0x19, 0x08, 0x02, 0x10, 0x01, 0x22, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x1c, 0x46,
      0x42, 0x09, 0x70, 0x65, 0x61, 0x6b, 0x5f, 0x76, 0x61, 0x6c, 0x73, 0x5a, 0x1e, 0x0a, 0x09, 0x69,
      0x6e, 0x70, 0x75, 0x74, 0x5f, 0x69, 0x64, 0x73, 0x12, 0x11, 0x0a, 0x0f, 0x08, 0x06, 0x12, 0x0b,
      0x0a, 0x02, 0x08, 0x01, 0x0a, 0x05, 0x12, 0x03, 0x73, 0x65, 0x71, 0x5a, 0x21, 0x0a, 0x0c, 0x70,
      0x6f, 0x73, 0x69, 0x74, 0x69, 0x6f, 0x6e, 0x5f, 0x69, 0x64, 0x73, 0x12, 0x11, 0x0a, 0x0f, 0x08,
      0x07, 0x12, 0x0b, 0x0a, 0x02, 0x08, 0x01, 0x0a, 0x05, 0x12, 0x03, 0x73, 0x65, 0x71, 0x5a, 0x23,
      0x0a, 0x0e, 0x61, 0x74, 0x74, 0x65, 0x6e, 0x74, 0x69, 0x6f, 0x6e, 0x5f, 0x6d, 0x61, 0x73, 0x6b,
      0x12, 0x11, 0x0a, 0x0f, 0x08, 0x07, 0x12, 0x0b, 0x0a, 0x02, 0x08, 0x01, 0x0a, 0x05, 0x12, 0x03,
      0x63, 0x74, 0x78, 0x5a, 0x37, 0x0a, 0x15, 0x70, 0x61, 0x73, 0x74, 0x5f, 0x6b, 0x65, 0x79, 0x5f,
      0x76, 0x61, 0x6c, 0x75, 0x65, 0x73, 0x2e, 0x30, 0x2e, 0x6b, 0x65, 0x79, 0x12, 0x1e, 0x0a, 0x1c,
      0x08, 0x02, 0x12, 0x18, 0x0a, 0x02, 0x08, 0x02, 0x0a, 0x02, 0x08, 0x01, 0x0a, 0x02, 0x08, 0x02,
      0x0a, 0x0a, 0x12, 0x08, 0x70, 0x61, 0x73, 0x74, 0x5f, 0x73, 0x65, 0x71, 0x5a, 0x39, 0x0a, 0x17,
      0x70, 0x61, 0x73, 0x74, 0x5f, 0x6b, 0x65, 0x79, 0x5f, 0x76, 0x61, 0x6c, 0x75, 0x65, 0x73, 0x2e,
      0x30, 0x2e, 0x76, 0x61, 0x6c, 0x75, 0x65, 0x12, 0x1e, 0x0a, 0x1c, 0x08, 0x02, 0x12, 0x18, 0x0a,
      0x02, 0x08, 0x02, 0x0a, 0x02, 0x08, 0x01, 0x0a, 0x0a, 0x12, 0x08, 0x70, 0x61, 0x73, 0x74, 0x5f,
      0x73, 0x65, 0x71, 0x0a, 0x02, 0x08, 0x02, 0x62, 0x1f, 0x0a, 0x06, 0x6c, 0x6f, 0x67, 0x69, 0x74,
      0x73, 0x12, 0x15, 0x0a, 0x13, 0x08, 0x01, 0x12, 0x0f, 0x0a, 0x02, 0x08, 0x01, 0x0a, 0x05, 0x12,
      0x03, 0x73, 0x65, 0x71, 0x0a, 0x02, 0x08, 0x10, 0x62, 0x2a, 0x0a, 0x0d, 0x70, 0x72, 0x65, 0x73,
      0x65, 0x6e, 0x74, 0x2e, 0x30, 0x2e, 0x6b, 0x65, 0x79, 0x12, 0x19, 0x0a, 0x17, 0x08, 0x02, 0x12,
      0x13, 0x0a, 0x02, 0x08, 0x02, 0x0a, 0x02, 0x08, 0x01, 0x0a, 0x02, 0x08, 0x02, 0x0a, 0x05, 0x12,
      0x03, 0x73, 0x65, 0x71, 0x62, 0x2c, 0x0a, 0x0f, 0x70, 0x72, 0x65, 0x73, 0x65, 0x6e, 0x74, 0x2e,
      0x30, 0x2e, 0x76, 0x61, 0x6c, 0x75, 0x65, 0x12, 0x19, 0x0a, 0x17, 0x08, 0x02, 0x12, 0x13, 0x0a,
      0x02, 0x08, 0x02, 0x0a, 0x02, 0x08, 0x01, 0x0a, 0x05, 0x12, 0x03, 0x73, 0x65, 0x71, 0x0a, 0x02,
      0x08, 0x02, 0x42, 0x04, 0x0a, 0x00, 0x10, 0x0d};

  struct ScopedDir {
    std::filesystem::path path;
    ~ScopedDir() {
      std::error_code ec;
      std::filesystem::remove_all(path, ec);
    }
  };

  auto write_package = [&](const std::string& suffix, const std::string& alignment, int context_length) {
    const auto dir = std::filesystem::temp_directory_path() / ("ortgenai_windowed_kv_" + suffix);
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir);
    {
      std::ofstream model_out(dir / "model.onnx", std::ios::binary);
      model_out.write(reinterpret_cast<const char*>(kWindowedKvGraph), sizeof(kWindowedKvGraph));
    }
    {
      std::ofstream cfg_out(dir / "genai_config.json", std::ios::binary);
      cfg_out << R"({
  "model": {
    "type": "llama",
    "vocab_size": 16,
    "context_length": )"
              << context_length << R"(,
    "pad_token_id": 0,
    "bos_token_id": 0,
    "eos_token_id": 15,
    "decoder": {
      "filename": "model.onnx",
      "num_hidden_layers": 1,
      "num_key_value_heads": 2,
      "head_size": 2,
      "sliding_window": {
        "window_size": 3,
        "pad_value": 0,
        "alignment": ")"
              << alignment << R"(",
        "slide_key_value_cache": true,
        "slide_inputs": true
      },
      "inputs": {
        "input_ids": "input_ids",
        "position_ids": "position_ids",
        "attention_mask": "attention_mask",
        "past_key_names": "past_key_values.%d.key",
        "past_value_names": "past_key_values.%d.value"
      },
      "outputs": {
        "logits": "logits",
        "present_key_names": "present.%d.key",
        "present_value_names": "present.%d.value"
      }
    }
  },
  "search": {
    "do_sample": false,
    "max_length": )"
              << context_length << R"(
  }
})";
    }
    return dir;
  };

  // 1. Right-aligned (left-padded): multi-window prefill -> decode -> decode-to-prefill -> decode.
  {
    ScopedDir pkg{write_package("right", "right", 14)};
    auto model = OgaModel::Create(pkg.path.string().c_str());
    auto params = OgaGeneratorParams::Create(*model);
    auto generator = OgaGenerator::Create(*model, *params);

    const std::array<int32_t, 4> prompt1{2, 3, 4, 5};  // Left-padded to [0, 0, 2, 3, 4, 5] (2 windows)
    generator->AppendTokens(prompt1.data(), prompt1.size());
    {
      auto logits = generator->GetLogits();
      const auto* data = reinterpret_cast<const float*>(logits->Data());
      EXPECT_FLOAT_EQ(data[0], 5.0f);    // Selected token ID
      EXPECT_FLOAT_EQ(data[1], 3.0f);    // Selected position ID
      EXPECT_FLOAT_EQ(data[2], 140.0f);  // 10 * (2 + 3 + 4 + 5)
      EXPECT_FLOAT_EQ(data[3], 100.0f);  // 10 * ((0+1) + (1+1) + (2+1) + (3+1))
    }

    generator->GenerateNextToken();  // Samples 4 + ((14 + 3) % 10) = 11
    generator->GenerateNextToken();  // Runs 11 at pos=4; samples 4 + ((25 + 4) % 10) = 13
    ASSERT_EQ(generator->GetSequenceCount(0), 8u);
    EXPECT_EQ(generator->GetSequenceData(0)[6], 11);
    EXPECT_EQ(generator->GetSequenceData(0)[7], 13);

    // Decode-to-prefill transition: runs pending 13 at pos=5, then transitions KV cache 1->3 for [0, 6, 7].
    const std::array<int32_t, 2> prompt2{6, 7};
    generator->AppendTokens(prompt2.data(), prompt2.size());
    {
      auto logits = generator->GetLogits();
      const auto* data = reinterpret_cast<const float*>(logits->Data());
      EXPECT_FLOAT_EQ(data[0], 7.0f);    // Selected token ID
      EXPECT_FLOAT_EQ(data[1], 7.0f);    // Selected position ID
      EXPECT_FLOAT_EQ(data[2], 510.0f);  // 10 * (2 + 3 + 4 + 5 + 11 + 13 + 6 + 7), middle pad=0 masked out
      EXPECT_FLOAT_EQ(data[3], 360.0f);  // 10 * (1 + 2 + 3 + 4 + 5 + 6 + 7 + 8)
    }

    // Post-continuation prefill-to-decode transition.
    generator->GenerateNextToken();  // Samples 4 + ((51 + 7) % 10) = 12
    generator->GenerateNextToken();  // Runs 12 at pos=8; active sum=63 -> samples 4 + ((63 + 8) % 10) = 5
    ASSERT_EQ(generator->GetSequenceCount(0), 13u);
    EXPECT_EQ(generator->GetSequenceData(0)[11], 12);
    EXPECT_EQ(generator->GetSequenceData(0)[12], 5);
  }

  // 2. Left-aligned (right-padded) with leading BOS==pad, trailing pad, and multi-window decode-to-prefill.
  {
    ScopedDir pkg{write_package("left", "left", 14)};
    auto model = OgaModel::Create(pkg.path.string().c_str());
    auto params = OgaGeneratorParams::Create(*model);
    auto generator = OgaGenerator::Create(*model, *params);

    const std::array<int32_t, 4> prompt1{0, 3, 4, 5};  // Right-padded to [0, 3, 4, 5, 0, 0]
    generator->AppendTokens(prompt1.data(), prompt1.size());
    {
      auto logits = generator->GetLogits();
      const auto* data = reinterpret_cast<const float*>(logits->Data());
      EXPECT_FLOAT_EQ(data[0], 5.0f);    // Slot 0 of second window [5, 0, 0]
      EXPECT_FLOAT_EQ(data[1], 3.0f);    // BOS=0 took pos=0, so 5 is at pos=3
      EXPECT_FLOAT_EQ(data[2], 120.0f);  // 10 * (0 + 3 + 4 + 5)
      EXPECT_FLOAT_EQ(data[3], 100.0f);  // 10 * (1 + 2 + 3 + 4)
    }

    generator->GenerateNextToken();  // Samples 4 + ((12 + 3) % 10) = 9
    // Multi-window decode-to-prefill transition ([2, 3, 4, 6, 0, 0]).
    const std::array<int32_t, 4> prompt2{2, 3, 4, 6};
    generator->AppendTokens(prompt2.data(), prompt2.size());
    {
      auto logits = generator->GetLogits();
      const auto* data = reinterpret_cast<const float*>(logits->Data());
      EXPECT_FLOAT_EQ(data[0], 6.0f);    // Slot 0 of second window [6, 0, 0]
      EXPECT_FLOAT_EQ(data[1], 8.0f);    // Positions 0..3 (prompt1), 4 (token 9), 5..8 (prompt2)
      EXPECT_FLOAT_EQ(data[2], 360.0f);  // 10 * (0 + 3 + 4 + 5 + 9 + 2 + 3 + 4 + 6)
      EXPECT_FLOAT_EQ(data[3], 450.0f);  // 10 * (1 + 2 + 3 + 4 + 5 + 6 + 7 + 8 + 9)
    }
    generator->GenerateNextToken();  // Samples 4 + ((36 + 8) % 10) = 8
    EXPECT_EQ(generator->GetSequenceData(0)[generator->GetSequenceCount(0) - 1], 8);

    // Public flat AppendTokens preserves caller-supplied right-padding ([2, 0, 0]): masks out both pad
    // slots, assigns position 0 to pad slots, and selects token 2 for next-token logits.
    auto generator_prepadded = OgaGenerator::Create(*model, *params);
    const std::array<int32_t, 3> prepadded_window{2, 0, 0};
    generator_prepadded->AppendTokens(prepadded_window.data(), prepadded_window.size());
    {
      auto mask_tensor = generator_prepadded->GetInput("attention_mask");
      const auto* mask_data = reinterpret_cast<const int64_t*>(mask_tensor->Data());
      EXPECT_EQ(std::vector<int64_t>(mask_data + 11, mask_data + 14), (std::vector<int64_t>{1, 0, 0}));

      auto pos_tensor = generator_prepadded->GetInput("position_ids");
      const auto* pos_data = reinterpret_cast<const int64_t*>(pos_tensor->Data());
      EXPECT_EQ(std::vector<int64_t>(pos_data, pos_data + 3), (std::vector<int64_t>{0, 0, 0}));

      auto logits = generator_prepadded->GetLogits();
      const auto* data = reinterpret_cast<const float*>(logits->Data());
      EXPECT_FLOAT_EQ(data[0], 2.0f);   // Selects token 2 rather than trailing pad 0
      EXPECT_FLOAT_EQ(data[1], 0.0f);   // Position 0
      EXPECT_FLOAT_EQ(data[2], 20.0f);  // 10 * 2
      EXPECT_FLOAT_EQ(data[3], 10.0f);  // 10 * (0 + 1)
    }

    // Multi-window caller-padded prompt ([2, 3, 4, 0, 0, 0]) on flat AppendTokens preserves logits from Window 0.
    auto generator_pad_window = OgaGenerator::Create(*model, *params);
    const std::array<int32_t, 6> trailing_pad_window{2, 3, 4, 0, 0, 0};
    generator_pad_window->AppendTokens(trailing_pad_window.data(), trailing_pad_window.size());
    {
      auto logits = generator_pad_window->GetLogits();
      const auto* data = reinterpret_cast<const float*>(logits->Data());
      EXPECT_FLOAT_EQ(data[0], 4.0f);
      EXPECT_FLOAT_EQ(data[1], 2.0f);
      EXPECT_FLOAT_EQ(data[2], 90.0f);
      EXPECT_FLOAT_EQ(data[3], 60.0f);
    }

    // Exact-window left-aligned prompt ending in token 0 (sharing pad_token_id) on opt-in
    // AppendTokenSequencesWithLengths keeps all 3 tokens unmasked, while default AppendTokenSequences
    // masks trailing 0 and selects token 5.
    const std::array<int32_t, 3> exact_eos_window{2, 5, 0};
    auto eos_sequences = OgaSequences::Create();
    eos_sequences->Append(exact_eos_window.data(), exact_eos_window.size());

    auto generator_default_eos = OgaGenerator::Create(*model, *params);
    generator_default_eos->AppendTokenSequences(*eos_sequences);
    {
      auto logits = generator_default_eos->GetLogits();
      const auto* data = reinterpret_cast<const float*>(logits->Data());
      EXPECT_FLOAT_EQ(data[0], 5.0f);
      EXPECT_FLOAT_EQ(data[1], 1.0f);
    }

    auto generator_exact_eos = OgaGenerator::Create(*model, *params);
    const std::array<size_t, 1> exact_eos_len{exact_eos_window.size()};
    generator_exact_eos->AppendTokenSequences(*eos_sequences, exact_eos_len.data(), exact_eos_len.size());
    {
      auto mask_tensor = generator_exact_eos->GetInput("attention_mask");
      const auto* mask_data = reinterpret_cast<const int64_t*>(mask_tensor->Data());
      EXPECT_EQ(std::vector<int64_t>(mask_data + 11, mask_data + 14), (std::vector<int64_t>{1, 1, 1}));

      auto pos_tensor = generator_exact_eos->GetInput("position_ids");
      const auto* pos_data = reinterpret_cast<const int64_t*>(pos_tensor->Data());
      EXPECT_EQ(std::vector<int64_t>(pos_data, pos_data + 3), (std::vector<int64_t>{0, 1, 2}));

      auto logits = generator_exact_eos->GetLogits();
      const auto* data = reinterpret_cast<const float*>(logits->Data());
      EXPECT_FLOAT_EQ(data[0], 0.0f);   // Trailing token 0 at index 2
      EXPECT_FLOAT_EQ(data[1], 2.0f);   // Position 2
      EXPECT_FLOAT_EQ(data[2], 70.0f);  // 10 * (2 + 5 + 0)
      EXPECT_FLOAT_EQ(data[3], 60.0f);  // 10 * (1 + 2 + 3)
    }
  }

  // 3. Right-aligned exact-window prompt starting with BOS==0 on opt-in AppendTokenSequencesWithLengths keeps BOS
  //    unmasked at position 0, while default AppendTokenSequences and flat AppendTokens preserve caller-padded
  //    inference, and batched/beam configurations are rejected.
  {
    ScopedDir pkg{write_package("exact_bos", "right", 8)};
    auto model = OgaModel::Create(pkg.path.string().c_str());
    auto params = OgaGeneratorParams::Create(*model);
    auto generator = OgaGenerator::Create(*model, *params);

    const std::array<int32_t, 3> exact_bos{0, 5, 6};
    auto bos_sequences = OgaSequences::Create();
    bos_sequences->Append(exact_bos.data(), exact_bos.size());
    const std::array<size_t, 1> exact_bos_len{exact_bos.size()};
    generator->AppendTokenSequences(*bos_sequences, exact_bos_len.data(), exact_bos_len.size());
    {
      auto mask_tensor = generator->GetInput("attention_mask");
      const auto* mask_data = reinterpret_cast<const int64_t*>(mask_tensor->Data());
      EXPECT_EQ(std::vector<int64_t>(mask_data, mask_data + 8), (std::vector<int64_t>{0, 0, 0, 0, 0, 1, 1, 1}));

      auto pos_tensor = generator->GetInput("position_ids");
      const auto* pos_data = reinterpret_cast<const int64_t*>(pos_tensor->Data());
      EXPECT_EQ(std::vector<int64_t>(pos_data, pos_data + 3), (std::vector<int64_t>{0, 1, 2}));

      auto logits = generator->GetLogits();
      const auto* data = reinterpret_cast<const float*>(logits->Data());
      EXPECT_FLOAT_EQ(data[0], 6.0f);
      EXPECT_FLOAT_EQ(data[1], 2.0f);
      EXPECT_FLOAT_EQ(data[2], 110.0f);
      EXPECT_FLOAT_EQ(data[3], 60.0f);
    }

    // Multi-window all-pad prefill on flat AppendTokens keeps KV cache masked to zero and starts decode at pos 0.
    auto generator_all_pad = OgaGenerator::Create(*model, *params);
    const std::array<int32_t, 6> all_pad{0, 0, 0, 0, 0, 0};
    generator_all_pad->AppendTokens(all_pad.data(), all_pad.size());
    generator_all_pad->GenerateNextToken();  // Samples 4 + ((0 + 0) % 10) = 4
    generator_all_pad->GenerateNextToken();  // Runs 4 at pos=0 -> samples 8
    ASSERT_EQ(generator_all_pad->GetSequenceCount(0), 8u);
    EXPECT_EQ(generator_all_pad->GetSequenceData(0)[6], 4);
    EXPECT_EQ(generator_all_pad->GetSequenceData(0)[7], 8);

    // Batched or beam configurations are explicitly rejected for sliding_window inputs.
    auto batched_params = OgaGeneratorParams::Create(*model);
    batched_params->SetSearchOption("batch_size", 2);
    EXPECT_THROW(OgaGenerator::Create(*model, *batched_params), std::runtime_error);

    auto beam_params = OgaGeneratorParams::Create(*model);
    beam_params->SetSearchOption("num_beams", 2);
    EXPECT_THROW(OgaGenerator::Create(*model, *beam_params), std::runtime_error);
  }

  // 4. Consecutive AppendTokens calls without generation between them, plus 1-window prefill -> 2 decodes (3, 4, 5).
  {
    ScopedDir pkg{write_package("consecutive", "right", 14)};
    auto model = OgaModel::Create(pkg.path.string().c_str());
    auto params = OgaGeneratorParams::Create(*model);

    // 4a. Single-window prefill (length 3) followed by 2 decode steps (cumulative lengths 4 and 5).
    {
      auto gen1 = OgaGenerator::Create(*model, *params);
      const std::array<int32_t, 3> p1{2, 3, 4};
      gen1->AppendTokens(p1.data(), p1.size());
      gen1->GenerateNextToken();  // Samples 4 + ((9 + 2) % 10) = 5 (cumulative len 4)
      gen1->GenerateNextToken();  // Runs 5 at pos=3 (len 4); samples 4 + ((14 + 3) % 10) = 11 (len 5)
      gen1->GenerateNextToken();  // Runs 11 at pos=4 (len 5); samples 4 + ((25 + 4) % 10) = 13 (len 6)
      ASSERT_EQ(gen1->GetSequenceCount(0), 6u);
      EXPECT_EQ(gen1->GetSequenceData(0)[3], 5);
      EXPECT_EQ(gen1->GetSequenceData(0)[4], 11);
      EXPECT_EQ(gen1->GetSequenceData(0)[5], 13);
    }

    // 4b. Two consecutive AppendTokens calls (6 tokens then 3 tokens) before any GenerateNextToken.
    {
      auto gen2 = OgaGenerator::Create(*model, *params);
      const std::array<int32_t, 4> append1{2, 3, 4, 5};  // Left-padded to [0, 0, 2, 3, 4, 5] (len 6)
      const std::array<int32_t, 2> append2{6, 7};        // Left-padded to [0, 6, 7] (len 9)
      gen2->AppendTokens(append1.data(), append1.size());
      gen2->AppendTokens(append2.data(), append2.size());
      {
        auto logits = gen2->GetLogits();
        const auto* data = reinterpret_cast<const float*>(logits->Data());
        EXPECT_FLOAT_EQ(data[0], 7.0f);    // Selected token ID
        EXPECT_FLOAT_EQ(data[1], 5.0f);    // Positions 0..3 (append1) + 4..5 (append2)
        EXPECT_FLOAT_EQ(data[2], 270.0f);  // 10 * (2 + 3 + 4 + 5 + 6 + 7)
        EXPECT_FLOAT_EQ(data[3], 210.0f);  // 10 * (1 + 2 + 3 + 4 + 5 + 6)
      }
      gen2->GenerateNextToken();  // Samples 4 + ((27 + 5) % 10) = 6
      gen2->GenerateNextToken();  // Runs 6 at pos=6 -> active sum=33 -> samples 4 + ((33 + 6) % 10) = 13
      ASSERT_EQ(gen2->GetSequenceCount(0), 11u);
      EXPECT_EQ(gen2->GetSequenceData(0)[9], 6);
      EXPECT_EQ(gen2->GetSequenceData(0)[10], 13);
    }
  }
}

TEST(CAPITests, SlidingWindowPipelineSkipsNonTargetLmHeadAndPreservesZeroPadToken) {
  static constexpr uint8_t kPipelineBackboneGraph[] = {
      0x08, 0x08, 0x3a, 0xfd, 0x06, 0x0a, 0x25, 0x0a, 0x09, 0x69, 0x6e, 0x70, 0x75, 0x74, 0x5f, 0x69,
      0x64, 0x73, 0x12, 0x07, 0x74, 0x6f, 0x6b, 0x5f, 0x69, 0x36, 0x34, 0x22, 0x04, 0x43, 0x61, 0x73,
      0x74, 0x2a, 0x09, 0x0a, 0x02, 0x74, 0x6f, 0x18, 0x07, 0xa0, 0x01, 0x02, 0x0a, 0x29, 0x0a, 0x07,
      0x74, 0x6f, 0x6b, 0x5f, 0x69, 0x36, 0x34, 0x0a, 0x0a, 0x75, 0x6e, 0x73, 0x71, 0x5f, 0x61, 0x78,
      0x69, 0x73, 0x32, 0x12, 0x07, 0x63, 0x68, 0x30, 0x5f, 0x69, 0x36, 0x34, 0x22, 0x09, 0x55, 0x6e,
      0x73, 0x71, 0x75, 0x65, 0x65, 0x7a, 0x65, 0x0a, 0x1f, 0x0a, 0x07, 0x63, 0x68, 0x30, 0x5f, 0x69,
      0x36, 0x34, 0x12, 0x03, 0x63, 0x68, 0x30, 0x22, 0x04, 0x43, 0x61, 0x73, 0x74, 0x2a, 0x09, 0x0a,
      0x02, 0x74, 0x6f, 0x18, 0x01, 0xa0, 0x01, 0x02, 0x0a, 0x2e, 0x0a, 0x0c, 0x70, 0x6f, 0x73, 0x69,
      0x74, 0x69, 0x6f, 0x6e, 0x5f, 0x69, 0x64, 0x73, 0x0a, 0x0a, 0x75, 0x6e, 0x73, 0x71, 0x5f, 0x61,
      0x78, 0x69, 0x73, 0x32, 0x12, 0x07, 0x63, 0x68, 0x31, 0x5f, 0x69, 0x36, 0x34, 0x22, 0x09, 0x55,
      0x6e, 0x73, 0x71, 0x75, 0x65, 0x65, 0x7a, 0x65, 0x0a, 0x1f, 0x0a, 0x07, 0x63, 0x68, 0x31, 0x5f,
      0x69, 0x36, 0x34, 0x12, 0x03, 0x63, 0x68, 0x31, 0x22, 0x04, 0x43, 0x61, 0x73, 0x74, 0x2a, 0x09,
      0x0a, 0x02, 0x74, 0x6f, 0x18, 0x01, 0xa0, 0x01, 0x02, 0x0a, 0x1d, 0x0a, 0x03, 0x63, 0x68, 0x30,
      0x0a, 0x06, 0x7a, 0x65, 0x72, 0x6f, 0x5f, 0x66, 0x12, 0x09, 0x7a, 0x65, 0x72, 0x6f, 0x73, 0x5f,
      0x73, 0x65, 0x71, 0x22, 0x03, 0x4d, 0x75, 0x6c, 0x0a, 0x36, 0x0a, 0x0e, 0x61, 0x74, 0x74, 0x65,
      0x6e, 0x74, 0x69, 0x6f, 0x6e, 0x5f, 0x6d, 0x61, 0x73, 0x6b, 0x12, 0x08, 0x6d, 0x61, 0x73, 0x6b,
      0x5f, 0x73, 0x75, 0x6d, 0x22, 0x09, 0x52, 0x65, 0x64, 0x75, 0x63, 0x65, 0x53, 0x75, 0x6d, 0x2a,
      0x0f, 0x0a, 0x08, 0x6b, 0x65, 0x65, 0x70, 0x64, 0x69, 0x6d, 0x73, 0x18, 0x00, 0xa0, 0x01, 0x02,
      0x0a, 0x27, 0x0a, 0x08, 0x6d, 0x61, 0x73, 0x6b, 0x5f, 0x73, 0x75, 0x6d, 0x12, 0x0a, 0x6d, 0x61,
      0x73, 0x6b, 0x5f, 0x73, 0x75, 0x6d, 0x5f, 0x66, 0x22, 0x04, 0x43, 0x61, 0x73, 0x74, 0x2a, 0x09,
      0x0a, 0x02, 0x74, 0x6f, 0x18, 0x01, 0xa0, 0x01, 0x02, 0x0a, 0x2d, 0x0a, 0x0a, 0x6d, 0x61, 0x73,
      0x6b, 0x5f, 0x73, 0x75, 0x6d, 0x5f, 0x66, 0x0a, 0x09, 0x73, 0x63, 0x61, 0x6c, 0x61, 0x72, 0x5f,
      0x33, 0x64, 0x12, 0x0b, 0x6d, 0x61, 0x73, 0x6b, 0x5f, 0x73, 0x75, 0x6d, 0x5f, 0x33, 0x64, 0x22,
      0x07, 0x52, 0x65, 0x73, 0x68, 0x61, 0x70, 0x65, 0x0a, 0x22, 0x0a, 0x09, 0x7a, 0x65, 0x72, 0x6f,
      0x73, 0x5f, 0x73, 0x65, 0x71, 0x0a, 0x0b, 0x6d, 0x61, 0x73, 0x6b, 0x5f, 0x73, 0x75, 0x6d, 0x5f,
      0x33, 0x64, 0x12, 0x03, 0x63, 0x68, 0x32, 0x22, 0x03, 0x41, 0x64, 0x64, 0x0a, 0x25, 0x0a, 0x07,
      0x74, 0x6f, 0x6b, 0x5f, 0x69, 0x36, 0x34, 0x0a, 0x0c, 0x70, 0x6f, 0x73, 0x69, 0x74, 0x69, 0x6f,
      0x6e, 0x5f, 0x69, 0x64, 0x73, 0x12, 0x07, 0x72, 0x61, 0x77, 0x5f, 0x69, 0x64, 0x78, 0x22, 0x03,
      0x41, 0x64, 0x64, 0x0a, 0x24, 0x0a, 0x07, 0x72, 0x61, 0x77, 0x5f, 0x69, 0x64, 0x78, 0x0a, 0x07,
      0x74, 0x65, 0x6e, 0x5f, 0x69, 0x36, 0x34, 0x12, 0x0b, 0x70, 0x65, 0x61, 0x6b, 0x5f, 0x6f, 0x66,
      0x66, 0x73, 0x65, 0x74, 0x22, 0x03, 0x4d, 0x6f, 0x64, 0x0a, 0x48, 0x0a, 0x0b, 0x70, 0x65, 0x61,
      0x6b, 0x5f, 0x6f, 0x66, 0x66, 0x73, 0x65, 0x74, 0x0a, 0x0a, 0x70, 0x65, 0x61, 0x6b, 0x5f, 0x64,
      0x65, 0x70, 0x74, 0x68, 0x0a, 0x09, 0x70, 0x65, 0x61, 0x6b, 0x5f, 0x76, 0x61, 0x6c, 0x73, 0x12,
      0x04, 0x74, 0x61, 0x69, 0x6c, 0x22, 0x06, 0x4f, 0x6e, 0x65, 0x48, 0x6f, 0x74, 0x2a, 0x14, 0x0a,
      0x04, 0x61, 0x78, 0x69, 0x73, 0x18, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01,
      0xa0, 0x01, 0x02, 0x0a, 0x32, 0x0a, 0x03, 0x63, 0x68, 0x30, 0x0a, 0x03, 0x63, 0x68, 0x31, 0x0a,
      0x03, 0x63, 0x68, 0x32, 0x0a, 0x04, 0x74, 0x61, 0x69, 0x6c, 0x12, 0x06, 0x68, 0x69, 0x64, 0x64,
      0x65, 0x6e, 0x22, 0x06, 0x43, 0x6f, 0x6e, 0x63, 0x61, 0x74, 0x2a, 0x0b, 0x0a, 0x04, 0x61, 0x78,
      0x69, 0x73, 0x18, 0x02, 0xa0, 0x01, 0x02, 0x12, 0x11, 0x70, 0x69, 0x70, 0x65, 0x6c, 0x69, 0x6e,
      0x65, 0x5f, 0x62, 0x61, 0x63, 0x6b, 0x62, 0x6f, 0x6e, 0x65, 0x2a, 0x13, 0x08, 0x01, 0x10, 0x07,
      0x3a, 0x01, 0x02, 0x42, 0x0a, 0x75, 0x6e, 0x73, 0x71, 0x5f, 0x61, 0x78, 0x69, 0x73, 0x32, 0x2a,
      0x14, 0x08, 0x03, 0x10, 0x07, 0x3a, 0x03, 0x01, 0x01, 0x01, 0x42, 0x09, 0x73, 0x63, 0x61, 0x6c,
      0x61, 0x72, 0x5f, 0x33, 0x64, 0x2a, 0x12, 0x08, 0x01, 0x10, 0x01, 0x22, 0x04, 0x00, 0x00, 0x00,
      0x00, 0x42, 0x06, 0x7a, 0x65, 0x72, 0x6f, 0x5f, 0x66, 0x2a, 0x10, 0x08, 0x01, 0x10, 0x07, 0x3a,
      0x01, 0x0a, 0x42, 0x07, 0x74, 0x65, 0x6e, 0x5f, 0x69, 0x36, 0x34, 0x2a, 0x11, 0x10, 0x07, 0x3a,
      0x01, 0x0d, 0x42, 0x0a, 0x70, 0x65, 0x61, 0x6b, 0x5f, 0x64, 0x65, 0x70, 0x74, 0x68, 0x2a, 0x19,
      0x08, 0x02, 0x10, 0x01, 0x22, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x1c, 0x46, 0x42, 0x09,
      0x70, 0x65, 0x61, 0x6b, 0x5f, 0x76, 0x61, 0x6c, 0x73, 0x5a, 0x1e, 0x0a, 0x09, 0x69, 0x6e, 0x70,
      0x75, 0x74, 0x5f, 0x69, 0x64, 0x73, 0x12, 0x11, 0x0a, 0x0f, 0x08, 0x06, 0x12, 0x0b, 0x0a, 0x02,
      0x08, 0x01, 0x0a, 0x05, 0x12, 0x03, 0x73, 0x65, 0x71, 0x5a, 0x21, 0x0a, 0x0c, 0x70, 0x6f, 0x73,
      0x69, 0x74, 0x69, 0x6f, 0x6e, 0x5f, 0x69, 0x64, 0x73, 0x12, 0x11, 0x0a, 0x0f, 0x08, 0x07, 0x12,
      0x0b, 0x0a, 0x02, 0x08, 0x01, 0x0a, 0x05, 0x12, 0x03, 0x73, 0x65, 0x71, 0x5a, 0x23, 0x0a, 0x0e,
      0x61, 0x74, 0x74, 0x65, 0x6e, 0x74, 0x69, 0x6f, 0x6e, 0x5f, 0x6d, 0x61, 0x73, 0x6b, 0x12, 0x11,
      0x0a, 0x0f, 0x08, 0x07, 0x12, 0x0b, 0x0a, 0x02, 0x08, 0x01, 0x0a, 0x05, 0x12, 0x03, 0x63, 0x74,
      0x78, 0x62, 0x1f, 0x0a, 0x06, 0x68, 0x69, 0x64, 0x64, 0x65, 0x6e, 0x12, 0x15, 0x0a, 0x13, 0x08,
      0x01, 0x12, 0x0f, 0x0a, 0x02, 0x08, 0x01, 0x0a, 0x05, 0x12, 0x03, 0x73, 0x65, 0x71, 0x0a, 0x02,
      0x08, 0x10, 0x42, 0x04, 0x0a, 0x00, 0x10, 0x0d};

  static constexpr uint8_t kPipelineLmHeadGraph[] = {
      0x08, 0x08, 0x3a, 0x70, 0x0a, 0x1a, 0x0a, 0x06, 0x68, 0x69, 0x64, 0x64, 0x65, 0x6e, 0x12, 0x06,
      0x6c, 0x6f, 0x67, 0x69, 0x74, 0x73, 0x22, 0x08, 0x49, 0x64, 0x65, 0x6e, 0x74, 0x69, 0x74, 0x79,
      0x12, 0x10, 0x70, 0x69, 0x70, 0x65, 0x6c, 0x69, 0x6e, 0x65, 0x5f, 0x6c, 0x6d, 0x5f, 0x68, 0x65,
      0x61, 0x64, 0x5a, 0x1f, 0x0a, 0x06, 0x68, 0x69, 0x64, 0x64, 0x65, 0x6e, 0x12, 0x15, 0x0a, 0x13,
      0x08, 0x01, 0x12, 0x0f, 0x0a, 0x02, 0x08, 0x01, 0x0a, 0x05, 0x12, 0x03, 0x73, 0x65, 0x71, 0x0a,
      0x02, 0x08, 0x10, 0x62, 0x1f, 0x0a, 0x06, 0x6c, 0x6f, 0x67, 0x69, 0x74, 0x73, 0x12, 0x15, 0x0a,
      0x13, 0x08, 0x01, 0x12, 0x0f, 0x0a, 0x02, 0x08, 0x01, 0x0a, 0x05, 0x12, 0x03, 0x73, 0x65, 0x71,
      0x0a, 0x02, 0x08, 0x10, 0x42, 0x04, 0x0a, 0x00, 0x10, 0x0d};

  struct ScopedDir {
    std::filesystem::path path;
    ~ScopedDir() {
      std::error_code ec;
      std::filesystem::remove_all(path, ec);
    }
  };

  ScopedDir pkg{std::filesystem::temp_directory_path() / "ortgenai_windowed_pipeline_lmhead"};
  std::error_code ec;
  std::filesystem::remove_all(pkg.path, ec);
  std::filesystem::create_directories(pkg.path);
  {
    std::ofstream out(pkg.path / "backbone.onnx", std::ios::binary);
    out.write(reinterpret_cast<const char*>(kPipelineBackboneGraph), sizeof(kPipelineBackboneGraph));
  }
  {
    std::ofstream out(pkg.path / "lm_head.onnx", std::ios::binary);
    out.write(reinterpret_cast<const char*>(kPipelineLmHeadGraph), sizeof(kPipelineLmHeadGraph));
  }
  {
    std::ofstream cfg_out(pkg.path / "genai_config.json", std::ios::binary);
    cfg_out << R"({
  "model": {
    "type": "decoder-pipeline",
    "vocab_size": 16,
    "context_length": 16,
    "pad_token_id": 0,
    "bos_token_id": 0,
    "eos_token_id": 15,
    "decoder": {
      "sliding_window": {
        "window_size": 3,
        "pad_value": 0,
        "alignment": "left",
        "slide_key_value_cache": false,
        "slide_inputs": true
      },
      "inputs": {
        "input_ids": "input_ids",
        "position_ids": "position_ids",
        "attention_mask": "attention_mask"
      },
      "outputs": {
        "logits": "logits"
      },
      "pipeline": [
        {
          "backbone": {
            "filename": "backbone.onnx",
            "inputs": ["input_ids", "position_ids", "attention_mask"],
            "outputs": ["hidden"]
          },
          "lm_head": {
            "filename": "lm_head.onnx",
            "is_lm_head": true,
            "inputs": ["hidden"],
            "outputs": ["logits"]
          }
        }
      ]
    }
  },
  "search": {
    "do_sample": false,
    "max_length": 16
  }
})";
  }

  auto model = OgaModel::Create(pkg.path.string().c_str());
  auto params = OgaGeneratorParams::Create(*model);
  auto generator = OgaGenerator::Create(*model, *params);

  // Opt-in AppendTokenSequencesWithLengths prompt [2, 3, 4, 0] -> [2, 3, 4, 0, 0, 0]:
  // Window 0 skips lm_head; Window 1 runs lm_head and selects trailing real token 0 (not pad slot 2).
  const std::array<int32_t, 4> prompt1{2, 3, 4, 0};
  auto seq1 = OgaSequences::Create();
  seq1->Append(prompt1.data(), prompt1.size());
  const std::array<size_t, 1> len1{prompt1.size()};
  generator->AppendTokenSequences(*seq1, len1.data(), len1.size());
  {
    auto logits = generator->GetLogits();
    const auto* data = reinterpret_cast<const float*>(logits->Data());
    EXPECT_FLOAT_EQ(data[0], 0.0f);  // Trailing real token 0 at slot 0 of Window 1
    EXPECT_FLOAT_EQ(data[1], 3.0f);  // Position 3
    EXPECT_FLOAT_EQ(data[2], 4.0f);  // 4 active unmasked slots
  }

  // Decode: samples 3 + ((0 + 3) % 10) = 6, then runs 6 at pos=4 (mask_sum=5) -> samples 3 + ((6 + 4) % 10) = 3.
  generator->GenerateNextToken();
  generator->GenerateNextToken();
  ASSERT_EQ(generator->GetSequenceCount(0), 8u);
  EXPECT_EQ(generator->GetSequenceData(0)[6], 6);
  EXPECT_EQ(generator->GetSequenceData(0)[7], 3);

  // Exact-window continuation [5, 6, 0] on opt-in AppendTokenSequencesWithLengths keeps trailing token 0 unmasked.
  const std::array<int32_t, 3> prompt2{5, 6, 0};
  auto seq2 = OgaSequences::Create();
  seq2->Append(prompt2.data(), prompt2.size());
  const std::array<size_t, 1> len2{prompt2.size()};
  generator->AppendTokenSequences(*seq2, len2.data(), len2.size());
  {
    auto logits = generator->GetLogits();
    const auto* data = reinterpret_cast<const float*>(logits->Data());
    EXPECT_FLOAT_EQ(data[0], 0.0f);  // Trailing real token 0 at slot 2
    EXPECT_FLOAT_EQ(data[1], 8.0f);  // Positions: 0..3 (prompt1), 4 (6), 5 (3), 6..8 (prompt2)
    EXPECT_FLOAT_EQ(data[2], 9.0f);  // 4 + 2 + 3 = 9 active unmasked slots in context_length=16
  }
  generator->GenerateNextToken();  // Samples 3 + ((0 + 8) % 10) = 11
  ASSERT_EQ(generator->GetSequenceCount(0), 12u);
  EXPECT_EQ(generator->GetSequenceData(0)[11], 11);

  // Caller-padded flat AppendTokens([2, 3, 4, 0, 0, 0]) skips lm_head on the trailing all-pad window.
  auto flat_generator = OgaGenerator::Create(*model, *params);
  const std::array<int32_t, 6> flat_padded{2, 3, 4, 0, 0, 0};
  flat_generator->AppendTokens(flat_padded.data(), flat_padded.size());
  {
    auto logits = flat_generator->GetLogits();
    const auto* data = reinterpret_cast<const float*>(logits->Data());
    EXPECT_FLOAT_EQ(data[0], 4.0f);  // Last real token ID from Window 0
    EXPECT_FLOAT_EQ(data[1], 2.0f);  // Position 2
    EXPECT_FLOAT_EQ(data[2], 3.0f);  // 3 active unmasked slots
  }

  // Non-sliding pipeline preserves legacy stage routing: a 1-token initial prompt and a 1-token
  // continuation both run run_on_token_gen stages rather than skipping decode-only stages, while a
  // window_size=1 sliding pipeline runs run_on_prompt on its 1-token prefill.
  static constexpr uint8_t kDynPipeBackboneGraph[] = {
      0x08, 0x08, 0x3a, 0x9d, 0x03, 0x0a, 0x23, 0x0a, 0x09, 0x69, 0x6e, 0x70, 0x75, 0x74, 0x5f, 0x69,
      0x64, 0x73, 0x12, 0x05, 0x74, 0x6f, 0x6b, 0x5f, 0x66, 0x22, 0x04, 0x43, 0x61, 0x73, 0x74, 0x2a,
      0x09, 0x0a, 0x02, 0x74, 0x6f, 0x18, 0x01, 0xa0, 0x01, 0x02, 0x0a, 0x1e, 0x0a, 0x05, 0x74, 0x6f,
      0x6b, 0x5f, 0x66, 0x0a, 0x05, 0x61, 0x78, 0x69, 0x73, 0x32, 0x12, 0x03, 0x63, 0x68, 0x30, 0x22,
      0x09, 0x55, 0x6e, 0x73, 0x71, 0x75, 0x65, 0x65, 0x7a, 0x65, 0x0a, 0x1a, 0x0a, 0x03, 0x63, 0x68,
      0x30, 0x0a, 0x08, 0x7a, 0x65, 0x72, 0x6f, 0x73, 0x5f, 0x31, 0x35, 0x12, 0x04, 0x72, 0x65, 0x73,
      0x74, 0x22, 0x03, 0x4d, 0x75, 0x6c, 0x0a, 0x28, 0x0a, 0x03, 0x63, 0x68, 0x30, 0x0a, 0x04, 0x72,
      0x65, 0x73, 0x74, 0x12, 0x06, 0x68, 0x69, 0x64, 0x64, 0x65, 0x6e, 0x22, 0x06, 0x43, 0x6f, 0x6e,
      0x63, 0x61, 0x74, 0x2a, 0x0b, 0x0a, 0x04, 0x61, 0x78, 0x69, 0x73, 0x18, 0x02, 0xa0, 0x01, 0x02,
      0x12, 0x11, 0x64, 0x79, 0x6e, 0x5f, 0x70, 0x69, 0x70, 0x65, 0x5f, 0x62, 0x61, 0x63, 0x6b, 0x62,
      0x6f, 0x6e, 0x65, 0x2a, 0x0e, 0x08, 0x01, 0x10, 0x07, 0x3a, 0x01, 0x02, 0x42, 0x05, 0x61, 0x78,
      0x69, 0x73, 0x32, 0x2a, 0x50, 0x08, 0x01, 0x08, 0x01, 0x08, 0x0f, 0x10, 0x01, 0x22, 0x3c, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x42, 0x08, 0x7a, 0x65, 0x72,
      0x6f, 0x73, 0x5f, 0x31, 0x35, 0x5a, 0x23, 0x0a, 0x09, 0x69, 0x6e, 0x70, 0x75, 0x74, 0x5f, 0x69,
      0x64, 0x73, 0x12, 0x16, 0x0a, 0x14, 0x08, 0x07, 0x12, 0x10, 0x0a, 0x07, 0x12, 0x05, 0x62, 0x61,
      0x74, 0x63, 0x68, 0x0a, 0x05, 0x12, 0x03, 0x73, 0x65, 0x71, 0x5a, 0x26, 0x0a, 0x0c, 0x70, 0x6f,
      0x73, 0x69, 0x74, 0x69, 0x6f, 0x6e, 0x5f, 0x69, 0x64, 0x73, 0x12, 0x16, 0x0a, 0x14, 0x08, 0x07,
      0x12, 0x10, 0x0a, 0x07, 0x12, 0x05, 0x62, 0x61, 0x74, 0x63, 0x68, 0x0a, 0x05, 0x12, 0x03, 0x73,
      0x65, 0x71, 0x5a, 0x28, 0x0a, 0x0e, 0x61, 0x74, 0x74, 0x65, 0x6e, 0x74, 0x69, 0x6f, 0x6e, 0x5f,
      0x6d, 0x61, 0x73, 0x6b, 0x12, 0x16, 0x0a, 0x14, 0x08, 0x07, 0x12, 0x10, 0x0a, 0x07, 0x12, 0x05,
      0x62, 0x61, 0x74, 0x63, 0x68, 0x0a, 0x05, 0x12, 0x03, 0x63, 0x74, 0x78, 0x62, 0x24, 0x0a, 0x06,
      0x68, 0x69, 0x64, 0x64, 0x65, 0x6e, 0x12, 0x1a, 0x0a, 0x18, 0x08, 0x01, 0x12, 0x14, 0x0a, 0x07,
      0x12, 0x05, 0x62, 0x61, 0x74, 0x63, 0x68, 0x0a, 0x05, 0x12, 0x03, 0x73, 0x65, 0x71, 0x0a, 0x02,
      0x08, 0x10, 0x42, 0x04, 0x0a, 0x00, 0x10, 0x0d};
  static constexpr uint8_t kPromptMarkerHeadGraph[] = {
      0x08, 0x08, 0x3a, 0xc9, 0x01, 0x0a, 0x1b, 0x0a, 0x06, 0x68, 0x69, 0x64, 0x64, 0x65, 0x6e, 0x0a,
      0x04, 0x62, 0x69, 0x61, 0x73, 0x12, 0x06, 0x6c, 0x6f, 0x67, 0x69, 0x74, 0x73, 0x22, 0x03, 0x41,
      0x64, 0x64, 0x12, 0x0c, 0x64, 0x79, 0x6e, 0x5f, 0x68, 0x65, 0x61, 0x64, 0x5f, 0x31, 0x30, 0x30,
      0x2a, 0x50, 0x08, 0x01, 0x08, 0x01, 0x08, 0x10, 0x10, 0x01, 0x22, 0x40, 0x00, 0x00, 0xc8, 0x42,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x40, 0x9c, 0x46, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x42, 0x04, 0x62, 0x69,
      0x61, 0x73, 0x5a, 0x24, 0x0a, 0x06, 0x68, 0x69, 0x64, 0x64, 0x65, 0x6e, 0x12, 0x1a, 0x0a, 0x18,
      0x08, 0x01, 0x12, 0x14, 0x0a, 0x07, 0x12, 0x05, 0x62, 0x61, 0x74, 0x63, 0x68, 0x0a, 0x05, 0x12,
      0x03, 0x73, 0x65, 0x71, 0x0a, 0x02, 0x08, 0x10, 0x62, 0x24, 0x0a, 0x06, 0x6c, 0x6f, 0x67, 0x69,
      0x74, 0x73, 0x12, 0x1a, 0x0a, 0x18, 0x08, 0x01, 0x12, 0x14, 0x0a, 0x07, 0x12, 0x05, 0x62, 0x61,
      0x74, 0x63, 0x68, 0x0a, 0x05, 0x12, 0x03, 0x73, 0x65, 0x71, 0x0a, 0x02, 0x08, 0x10, 0x42, 0x04,
      0x0a, 0x00, 0x10, 0x0d};
  static constexpr uint8_t kDecodeMarkerHeadGraph[] = {
      0x08, 0x08, 0x3a, 0xc9, 0x01, 0x0a, 0x1b, 0x0a, 0x06, 0x68, 0x69, 0x64, 0x64, 0x65, 0x6e, 0x0a,
      0x04, 0x62, 0x69, 0x61, 0x73, 0x12, 0x06, 0x6c, 0x6f, 0x67, 0x69, 0x74, 0x73, 0x22, 0x03, 0x41,
      0x64, 0x64, 0x12, 0x0c, 0x64, 0x79, 0x6e, 0x5f, 0x68, 0x65, 0x61, 0x64, 0x5f, 0x32, 0x30, 0x30,
      0x2a, 0x50, 0x08, 0x01, 0x08, 0x01, 0x08, 0x10, 0x10, 0x01, 0x22, 0x40, 0x00, 0x00, 0x48, 0x43,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x9c, 0x46, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x42, 0x04, 0x62, 0x69,
      0x61, 0x73, 0x5a, 0x24, 0x0a, 0x06, 0x68, 0x69, 0x64, 0x64, 0x65, 0x6e, 0x12, 0x1a, 0x0a, 0x18,
      0x08, 0x01, 0x12, 0x14, 0x0a, 0x07, 0x12, 0x05, 0x62, 0x61, 0x74, 0x63, 0x68, 0x0a, 0x05, 0x12,
      0x03, 0x73, 0x65, 0x71, 0x0a, 0x02, 0x08, 0x10, 0x62, 0x24, 0x0a, 0x06, 0x6c, 0x6f, 0x67, 0x69,
      0x74, 0x73, 0x12, 0x1a, 0x0a, 0x18, 0x08, 0x01, 0x12, 0x14, 0x0a, 0x07, 0x12, 0x05, 0x62, 0x61,
      0x74, 0x63, 0x68, 0x0a, 0x05, 0x12, 0x03, 0x73, 0x65, 0x71, 0x0a, 0x02, 0x08, 0x10, 0x42, 0x04,
      0x0a, 0x00, 0x10, 0x0d};

  auto write_stage_routing_pkg = [&](const std::string& suffix, const std::string& sliding_json) {
    std::filesystem::path dir =
        std::filesystem::temp_directory_path() / ("ortgenai_pipe_routing_" + suffix);
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir);
    {
      std::ofstream out(dir / "backbone.onnx", std::ios::binary);
      out.write(reinterpret_cast<const char*>(kDynPipeBackboneGraph), sizeof(kDynPipeBackboneGraph));
    }
    {
      std::ofstream out(dir / "prompt_head.onnx", std::ios::binary);
      out.write(reinterpret_cast<const char*>(kPromptMarkerHeadGraph), sizeof(kPromptMarkerHeadGraph));
    }
    {
      std::ofstream out(dir / "decode_head.onnx", std::ios::binary);
      out.write(reinterpret_cast<const char*>(kDecodeMarkerHeadGraph), sizeof(kDecodeMarkerHeadGraph));
    }
    {
      std::ofstream cfg_out(dir / "genai_config.json", std::ios::binary);
      cfg_out << R"({
  "model": {
    "type": "decoder-pipeline",
    "vocab_size": 16,
    "context_length": 16,
    "pad_token_id": 0,
    "bos_token_id": 0,
    "eos_token_id": 15,
    "decoder": {)"
              << sliding_json << R"(
      "inputs": {
        "input_ids": "input_ids",
        "position_ids": "position_ids",
        "attention_mask": "attention_mask"
      },
      "outputs": {
        "logits": "logits"
      },
      "pipeline": [
        {
          "backbone": {
            "filename": "backbone.onnx",
            "inputs": ["input_ids", "position_ids", "attention_mask"],
            "outputs": ["hidden"]
          }
        },
        {
          "prompt_head": {
            "filename": "prompt_head.onnx",
            "run_on_prompt": true,
            "run_on_token_gen": false,
            "is_lm_head": true,
            "inputs": ["hidden"],
            "outputs": ["logits"]
          }
        },
        {
          "decode_head": {
            "filename": "decode_head.onnx",
            "run_on_prompt": false,
            "run_on_token_gen": true,
            "is_lm_head": true,
            "inputs": ["hidden"],
            "outputs": ["logits"]
          }
        }
      ]
    }
  },
  "search": {
    "do_sample": false,
    "max_length": 16
  }
})";
    }
    return dir;
  };

  for (const auto& [suffix, sliding_json] : std::array<std::pair<std::string, std::string>, 2>{
           std::pair<std::string, std::string>{"no_sw", ""},
           std::pair<std::string, std::string>{
               "disabled_sw",
               R"("sliding_window": {"window_size": 1, "pad_value": 0, "alignment": "right", "slide_key_value_cache": false, "slide_inputs": false},)"}}) {
    ScopedDir routing_pkg{write_stage_routing_pkg(suffix, sliding_json)};
    auto routing_model = OgaModel::Create(routing_pkg.path.string().c_str());
    auto routing_params = OgaGeneratorParams::Create(*routing_model);

    // 1-token initial prompt runs decode_head (+200 -> token 6), not prompt_head (+100 -> token 5).
    auto one_tok_gen = OgaGenerator::Create(*routing_model, *routing_params);
    const std::array<int32_t, 1> single_prompt{4};
    one_tok_gen->AppendTokens(single_prompt.data(), single_prompt.size());
    {
      auto logits = one_tok_gen->GetLogits();
      const auto* data = reinterpret_cast<const float*>(logits->Data());
      EXPECT_FLOAT_EQ(data[0], 204.0f) << suffix;
    }
    one_tok_gen->GenerateNextToken();
    EXPECT_EQ(one_tok_gen->GetSequenceData(0)[1], 6) << suffix;

    // 2-token initial prompt runs prompt_head (+100 -> token 5), while 1-token continuation runs decode_head (+200 -> token 6).
    auto multi_tok_gen = OgaGenerator::Create(*routing_model, *routing_params);
    const std::array<int32_t, 2> two_prompt{2, 3};
    multi_tok_gen->AppendTokens(two_prompt.data(), two_prompt.size());
    {
      auto logits = multi_tok_gen->GetLogits();
      const auto* data = reinterpret_cast<const float*>(logits->Data());
      EXPECT_FLOAT_EQ(data[0], 103.0f) << suffix;
    }
    multi_tok_gen->GenerateNextToken();
    EXPECT_EQ(multi_tok_gen->GetSequenceData(0)[2], 5) << suffix;

    const std::array<int32_t, 1> one_cont{7};
    multi_tok_gen->AppendTokens(one_cont.data(), one_cont.size());
    {
      auto logits = multi_tok_gen->GetLogits();
      const auto* data = reinterpret_cast<const float*>(logits->Data());
      EXPECT_FLOAT_EQ(data[0], 207.0f) << suffix;
    }
    multi_tok_gen->GenerateNextToken();
    EXPECT_EQ(multi_tok_gen->GetSequenceData(0)[4], 6) << suffix;

    // Batched decode (batch_size=2) uses per-row sequence width so decode steps run decode_head (+200 -> token 6),
    // not prompt_head (+100 -> token 5), even though next_tokens.size() == 2 > 1.
    auto batch_params = OgaGeneratorParams::Create(*routing_model);
    batch_params->SetSearchOption("batch_size", 2);
    auto batch_gen = OgaGenerator::Create(*routing_model, *batch_params);
    const std::array<int32_t, 4> batch_prompt{2, 3, 4, 7};
    batch_gen->AppendTokens(batch_prompt.data(), batch_prompt.size());
    batch_gen->GenerateNextToken();  // Samples prompt_head peak (5) for both rows
    batch_gen->GenerateNextToken();  // Runs 1-token-per-row decode -> must run decode_head (6)
    EXPECT_EQ(batch_gen->GetSequenceData(0)[2], 5) << suffix;
    EXPECT_EQ(batch_gen->GetSequenceData(0)[3], 6) << suffix;
    EXPECT_EQ(batch_gen->GetSequenceData(1)[2], 5) << suffix;
    EXPECT_EQ(batch_gen->GetSequenceData(1)[3], 6) << suffix;

    // Beam decode (num_beams=2) likewise uses per-beam sequence width so decode steps run decode_head (6).
    auto beam_params = OgaGeneratorParams::Create(*routing_model);
    beam_params->SetSearchOption("num_beams", 2);
    auto beam_gen = OgaGenerator::Create(*routing_model, *beam_params);
    beam_gen->AppendTokens(two_prompt.data(), two_prompt.size());
    beam_gen->GenerateNextToken();  // Samples prompt_head peak (5)
    beam_gen->GenerateNextToken();  // Runs 1-token-per-beam decode -> must run decode_head (6)
    EXPECT_EQ(beam_gen->GetSequenceData(0)[2], 5) << suffix;
    EXPECT_EQ(beam_gen->GetSequenceData(0)[3], 6) << suffix;
  }

  // Sliding window_size=1 pipeline runs prompt_head (+100 -> token 5) on 1-token prefill and decode_head (+200 -> token 6) on decode.
  {
    ScopedDir sw1_pkg{write_stage_routing_pkg(
        "sw1",
        R"("sliding_window": {"window_size": 1, "pad_value": 0, "alignment": "right", "slide_key_value_cache": false, "slide_inputs": true},)")};
    auto sw1_model = OgaModel::Create(sw1_pkg.path.string().c_str());
    auto sw1_params = OgaGeneratorParams::Create(*sw1_model);
    auto sw1_gen = OgaGenerator::Create(*sw1_model, *sw1_params);
    const std::array<int32_t, 1> single_prompt{4};
    sw1_gen->AppendTokens(single_prompt.data(), single_prompt.size());
    {
      auto logits = sw1_gen->GetLogits();
      const auto* data = reinterpret_cast<const float*>(logits->Data());
      EXPECT_FLOAT_EQ(data[0], 104.0f);
    }
    sw1_gen->GenerateNextToken();
    sw1_gen->GenerateNextToken();
    EXPECT_EQ(sw1_gen->GetSequenceData(0)[1], 5);
    EXPECT_EQ(sw1_gen->GetSequenceData(0)[2], 6);
  }
}
