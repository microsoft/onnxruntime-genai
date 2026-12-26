// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <gtest/gtest.h>
#include "generator/generators.h"
#include "models/device_budget.h"
#include "models/model.h"
#include "models/env_utils.h"

#include <algorithm>
#include <array>

namespace Generators {
namespace {

constexpr auto package = R"({
  "model": {
    "type": "qwen3_5", "context_length": 65536, "vocab_size": 100,
    "vision": {"filename": "vision.onnx"},
    "embedding": {"filename": "embedding.onnx"},
    "decoder": {"filename": "decoder.onnx", "session_options": {
      "provider_options": [{"AMDGPU": {"profile": "hip"}}]}}
  },
  "search": {"max_length": 33024, "chunk_size": 8192, "past_present_share_buffer": true}
})";
constexpr auto request = R"({"model":{"device_memory_budget_bytes":15032385536}})";
constexpr auto legacy = R"({"engine":{"dynamic_batching":{"device_memory_budget_bytes":15032385536}}})";

TEST(ModelBudget, IndependentOfRoutingAndScheduling) {
  for (auto overlay : {request, legacy}) {
    Config config{fs::path{}, overlay, package};
    config.model.decoder.session_options.providers = {"TestProvider"};
    OverlayConfig(config, R"({"search":{"max_length":2048,"chunk_size":512}})");
    auto copy = config;
    ResolveModelBudget(copy);
    ASSERT_TRUE(copy.generator_budget);
    EXPECT_EQ(15032385536ULL, copy.generator_budget->bytes);
    EXPECT_EQ(33024u, copy.generator_budget->context_limit);
    EXPECT_EQ(512u, copy.generator_budget->chunk_limit);
    EXPECT_FALSE(copy.engine.dynamic_batching);
    EXPECT_FALSE(config.generator_budget);
  }
}

TEST(ModelBudget, AliasConflictsAreTransactional) {
  for (auto first : {request, legacy}) {
    Config config{fs::path{}, first, package};
    OverlayConfig(config, first == request ? legacy : request);
    EXPECT_THROW(OverlayConfig(config, R"({"model":{"device_memory_budget_bytes":100}})"), std::runtime_error);
    EXPECT_THROW(OverlayConfig(config, R"({"engine":{"dynamic_batching":{"device_memory_budget_bytes":100}}})"), std::runtime_error);
    EXPECT_EQ(15032385536ULL, config.DeviceMemoryBudgetBytes());
  }
  Config config{fs::path{}, request, package};
  OverlayConfig(config, R"({"model":{"device_memory_budget_bytes":100}})");
  EXPECT_EQ(100ULL, config.DeviceMemoryBudgetBytes());
}

TEST(ModelBudget, EngineReceivesSameTotal) {
  Config config{fs::path{}, R"({"engine":{"dynamic_batching":{"max_batch_size":2,"device_memory_headroom_bytes":0}}})", package};
  OverlayConfig(config, request);
  auto copy = config;
  ResolveModelBudget(copy);
  ASSERT_TRUE(copy.engine.dynamic_batching);
  EXPECT_EQ(15032385536ULL, copy.engine.dynamic_batching->device_memory_budget_bytes);
  EXPECT_FALSE(config.engine.dynamic_batching->device_memory_budget_bytes);
  EXPECT_FALSE(copy.generator_budget);
}

TEST(ModelBudget, LegacyAliasFollowsDynamicBatching) {
  Config config{fs::path{}, legacy, package};
  OverlayConfig(config, R"({"engine":{"dynamic_batching":{"max_batch_size":2}}})");
  ASSERT_TRUE(config.engine.dynamic_batching);
  EXPECT_EQ(config.engine.dynamic_batching->device_memory_budget_bytes, 15032385536ULL);
  EXPECT_FALSE(config.engine.legacy_budget_bytes);
  OverlayConfig(config, R"({"engine":{"static_batching":{"max_batch_size":2}}})");
  EXPECT_FALSE(config.engine.dynamic_batching);
  EXPECT_EQ(config.DeviceMemoryBudgetBytes(), 15032385536ULL);
}

TEST(ModelBudget, EngineBudgetRejectsStandaloneGenerator) {
  for (const char* budget : {R"({"model":{"device_memory_budget_bytes":1}})",
                             R"({"engine":{"dynamic_batching":{"device_memory_budget_bytes":1}}})"}) {
    auto config = CreateConfig(GetOrtEnv(), MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
    OverlayConfig(*config, R"({"engine":{"dynamic_batching":{"max_batch_size":2,"device_memory_headroom_bytes":0}}})");
    OverlayConfig(*config, budget);
    auto model = CreateModel(GetOrtEnv(), std::move(config));
    EXPECT_EQ(1u, model->config_->DeviceMemoryBudgetBytes());
    ASSERT_FALSE(model->device_budget_);
    auto params = std::make_shared<GeneratorParams>(*model);
    EXPECT_THROW(CreateGenerator(*model, *params), std::runtime_error);
  }
}

TEST(ModelBudget, RejectInjectedSessionKeys) {
  Config config{fs::path{}, request, package};
  EXPECT_THROW(OverlayConfig(config, R"({"model":{"decoder":{"session_options":{"genai.model_budget.id":"forged"}}}})"),
               std::runtime_error);
}

TEST(ModelBudget, EnforceShapeLimits) {
  for (auto overlay : {R"({"search":{"chunk_size":16384}})", R"({"search":{"max_length":33025}})"}) {
    Config config{fs::path{}, request, package};
    OverlayConfig(config, overlay);
    EXPECT_THROW(ResolveModelBudget(config), std::runtime_error);
  }
}

// Optional end-to-end test. The package must support a 14 GiB allowance,
// 33024-token context and 8192-token chunks on the selected HIP device.
TEST(AMDGPUGeneratorBudget, ReuseModelAcrossGeneratorLengths) {
  const auto path = GetEnv("AMDGPU_BUDGET_MODEL_DIR");
  if (path.empty()) GTEST_SKIP();
  std::vector<float> reference;
  for (bool reverse : {false, true}) {
    auto config = CreateConfig(GetOrtEnv(), path.c_str());
    OverlayConfig(*config, request);
    OverlayConfig(*config, R"({"model":{"decoder":{"session_options":{"session.use_env_allocators":"1"}}}})");
    OverlayConfig(*config, R"({"model":{"decoder":{"session_options":{"session.use_env_allocators":"0"}}}})");
    auto model = CreateModel(GetOrtEnv(), std::move(config));
    ASSERT_TRUE(model->device_budget_);
    auto params = std::make_shared<GeneratorParams>(*model);
    params->search.do_sample = false;
    const int first = reverse ? 33024 : 2048;
    const int next = reverse ? 2048 : 33024;
    for (int limit : {first, next, first}) {
      params->search.max_length = limit;
      params->search.chunk_size = 8192;
      auto generator = CreateGenerator(*model, *params);
      for (const auto& name : model->session_info_.GetInputNames()) {
        if (!name.ends_with(".indexer_key")) continue;
        auto* cache = generator->state_->GetInput(name.c_str());
        ASSERT_NE(cache, nullptr);
        auto device_bytes = ByteWrapTensor(*model->p_device_kvcache_, *cache);
        const auto bytes = device_bytes.CopyDeviceToCpu();
        EXPECT_TRUE(std::all_of(bytes.begin(), bytes.end(), [](uint8_t byte) { return byte == 0; })) << name;
      }
      EXPECT_THROW(CreateGenerator(*model, *params), std::runtime_error);
      params->search.max_length = 65536;
      params->search.chunk_size = 16384;
      EXPECT_EQ(limit, generator->state_->params_->search.max_length);
      EXPECT_EQ(8192u, *generator->state_->params_->search.chunk_size);
      EXPECT_THROW(generator->SetInputs({{"num_image_tokens", nullptr}}), std::runtime_error);
      const std::vector<int32_t> too_long(limit + 1, 1);
      EXPECT_THROW(generator->AppendTokens(too_long), std::runtime_error);
      const std::vector<int32_t> prompt(1, 1);
      generator->AppendTokens(prompt);
      auto logits = generator->GetLogits().CopyDeviceToCpu();
      ASSERT_FALSE(logits.empty());
      if (reference.empty())
        reference.assign(logits.begin(), logits.end());
      else
        EXPECT_TRUE(std::equal(reference.begin(), reference.end(), logits.begin(), logits.end()));
      if (limit == 33024) {
        const std::vector<int32_t> full_chunk(8192, 1);
        generator->AppendTokens(full_chunk);
        EXPECT_FALSE(generator->GetLogits().CopyDeviceToCpu().empty());
      }
    }
  }
}

TEST(AMDGPUGeneratorBudget, ColdAndWarmMultiChunkLogitsMatch) {
  const auto path = GetEnv("AMDGPU_BUDGET_MODEL_DIR");
  if (path.empty()) GTEST_SKIP();
  auto config = CreateConfig(GetOrtEnv(), path.c_str());
  OverlayConfig(*config, request);
  auto model = CreateModel(GetOrtEnv(), std::move(config));
  ASSERT_TRUE(model->device_budget_);
  auto params = std::make_shared<GeneratorParams>(*model);
  params->search.max_length = 512;
  params->search.chunk_size = 128;
  params->search.do_sample = false;
  constexpr std::array<int32_t, 8> pattern{33, 4, 26, 57, 830, 34, 48, 3};
  std::vector<int32_t> tokens(259);
  for (size_t i = 0; i < tokens.size(); ++i)
    tokens[i] = pattern[i % pattern.size()];
  const auto prompt = cpu_span<const int32_t>{tokens};

  enum class AppendMode { Host, ManualChunks, Device };
  std::vector<float> cold_logits;
  for (const auto mode : {AppendMode::Host, AppendMode::Host, AppendMode::ManualChunks, AppendMode::Device}) {
    auto generator = CreateGenerator(*model, *params);
    if (mode == AppendMode::ManualChunks) {
      for (size_t offset = 0; offset < prompt.size(); offset += 128) {
        const auto chunk = prompt.subspan(offset, std::min<size_t>(128, prompt.size() - offset));
        generator->AppendTokens(cpu_span<const int32_t>{chunk});
      }
    } else if (mode == AppendMode::Device) {
      auto device_prompt = model->p_device_->Allocate<int32_t>(prompt.size());
      device_prompt.CopyFromCpu(prompt);
      generator->AppendTokens(device_prompt);
    } else {
      generator->AppendTokens(prompt);
    }
    const auto logits = generator->GetLogits().CopyDeviceToCpu();
    ASSERT_FALSE(logits.empty());
    if (cold_logits.empty())
      cold_logits.assign(logits.begin(), logits.end());
    else
      EXPECT_TRUE(std::equal(cold_logits.begin(), cold_logits.end(), logits.begin(), logits.end()));
  }
}
}  // namespace
}  // namespace Generators
