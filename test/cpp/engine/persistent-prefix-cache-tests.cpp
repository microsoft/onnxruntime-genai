// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <filesystem>
#include <fstream>
#include <random>

#include <gtest/gtest.h>

#include "generator/generators.h"
#include "models/model.h"
#include "models/state-checkpoint.h"
#include "test_utils.h"

namespace Generators::test {
namespace {

constexpr size_t kBudget = 64 * 1024 * 1024;
constexpr char kIdentity[] = "test-model-and-runtime-content-identity-v1";

class PersistentPrefixCacheTest : public testing::Test {
 protected:
  void SetUp() override {
    std::random_device random;
    root_ = std::filesystem::temp_directory_path() / ("oga-persistent-test-" + std::to_string(random()));
    ASSERT_TRUE(std::filesystem::create_directory(root_));
    record_ = root_ / "prefix";
  }
  void TearDown() override {
    std::error_code error;
    std::filesystem::remove(record_ / "checkpoint.bin", error);
    std::filesystem::remove(record_, error);
    std::filesystem::remove(root_, error);
  }
  static std::shared_ptr<Model> ModelWithCache(size_t granularity = 8, size_t capacity = 32) {
    auto config = CreateConfig(GetOrtEnv(), MODEL_PATH "hf-internal-testing/tiny-qwen2-kv");
    ClearProviders(*config);
    config->model.context_length = std::max(config->model.context_length, static_cast<int>(capacity));
    config->search.max_length = static_cast<int>(capacity);
    config->search.chunk_size = granularity > 512 ? 512 : 4;
    config->search.do_sample = false;
    auto& batching = config->engine.dynamic_batching.emplace();
    batching.prefix_caching = true;
    batching.prefix_cache_granularity = granularity;
    batching.max_snapshots = 2;
    batching.snapshot_cache.ram_bytes = kBudget;
    auto model = CreateModel(GetOrtEnv(), std::move(config));
    model->generator_prefix_cache_ = std::make_shared<StateCheckpointCache>(
        CreateNativePrefixSnapshotCache(*model->config_), granularity, "generator");
    return model;
  }
  struct Output {
    size_t cached{};
    std::vector<float> logits;
    std::vector<int32_t> tokens;
  };
  static Output Run(Generator& generator, std::span<const int32_t> prompt) {
    generator.AppendTokens(cpu_span<const int32_t>{prompt});
    const auto logits = generator.GetLogits().CopyDeviceToCpu();
    Output result{generator.CachedPromptTokens(), {logits.begin(), logits.end()}, {}};
    for (size_t i = 0; i < 4 && !generator.IsDone(); ++i) {
      generator.GenerateNextToken();
      const auto sequence = generator.GetSequence(0).CopyDeviceToCpu();
      result.tokens.push_back(sequence.back());
    }
    return result;
  }
  static Output Run(Model& model, std::span<const int32_t> prompt) {
    const auto params = CreateGeneratorParams(model);
    auto generator = CreateGenerator(model, *params);
    return Run(*generator, prompt);
  }
  void Publish(const std::shared_ptr<Model>& model, const std::vector<int32_t>& prefix) {
    auto prompt = prefix;
    prompt.push_back(17);
    EXPECT_EQ(Run(*model, prompt).cached, 0u);
    ASSERT_TRUE(model->generator_prefix_cache_->Save(record_, kIdentity, prefix, model->p_device_kvcache_));
  }
  std::filesystem::path root_, record_;
};

TEST_F(PersistentPrefixCacheTest, RestoresTenThousandTokensAfterSourceModelDestruction) {
  std::vector<int32_t> prefix(10000);
  for (size_t i = 0; i < prefix.size(); ++i) prefix[i] = static_cast<int32_t>(i * 37 % 900 + 3);
  auto source = ModelWithCache(prefix.size(), 10064);
  Publish(source, prefix);
  {
    const auto saved = source->generator_prefix_cache_->Find(prefix);
    ASSERT_NE(saved, nullptr);
    EXPECT_EQ(saved->length, 10000u);
    EXPECT_EQ(saved->tokens, prefix);
  }
  EXPECT_EQ(source->generator_prefix_cache_->Metrics().registered_blocks, 1u);

  auto destination = ModelWithCache(prefix.size(), 10128);
  ASSERT_NE(source.get(), destination.get());
  source.reset();
  ASSERT_TRUE(std::filesystem::is_regular_file(record_ / "checkpoint.bin"));
  auto prompt = prefix;
  prompt.insert(prompt.end(), {41, 43, 47, 53});
  const auto reference = Run(*destination, prompt);
  EXPECT_EQ(reference.cached, 0u);
  destination->generator_prefix_cache_ = std::make_shared<StateCheckpointCache>(
      CreateNativePrefixSnapshotCache(*destination->config_), prefix.size(), "generator");
  auto params = CreateGeneratorParams(*destination);
  auto generator = CreateGenerator(*destination, *params);
  const auto description = generator->state_->DescribeCheckpoint();
  ASSERT_NE(description, nullptr);
  ASSERT_TRUE(destination->generator_prefix_cache_->Load(
      record_, kIdentity, prefix, *description, destination->p_device_kvcache_, kBudget));
  const auto actual = Run(*generator, prompt);
  EXPECT_EQ(actual.cached, 10000u);
  EXPECT_EQ(actual.logits, reference.logits);
  EXPECT_EQ(actual.tokens, reference.tokens);
}

TEST_F(PersistentPrefixCacheTest, RejectsIncompatibleIdentityTokensPolicyAndSize) {
  const std::vector<int32_t> prefix{3, 5, 7, 9, 11, 13, 15, 17};
  Publish(ModelWithCache(), prefix);
  auto model = ModelWithCache();
  auto params = CreateGeneratorParams(*model);
  auto generator = CreateGenerator(*model, *params);
  const auto description = generator->state_->DescribeCheckpoint();
  auto& cache = *model->generator_prefix_cache_;
  auto* device = model->p_device_kvcache_;
  EXPECT_FALSE(cache.Load(record_, "another-model", prefix, *description, device, kBudget));
  auto changed = prefix;
  changed.back() = 19;
  EXPECT_FALSE(cache.Load(record_, kIdentity, changed, *description, device, kBudget));
  EXPECT_FALSE(cache.Load(record_, kIdentity, prefix, *description, device, 1));
  EXPECT_FALSE(cache.Load(root_ / "missing", kIdentity, prefix, *description, device, kBudget));
  EXPECT_FALSE(cache.Load(record_, kIdentity, prefix, *description, device, kBudget,
                          {0, StateCheckpointCache::RopeRegime::kLong}));
  EXPECT_EQ(cache.Find(prefix), nullptr);
  ASSERT_TRUE(cache.Load(record_, kIdentity, prefix, *description, device, kBudget));
  EXPECT_FALSE(cache.Save(record_, kIdentity, prefix, device));
  EXPECT_EQ(cache.FindLongestCommonPrefix(changed, {}, 1).first, nullptr);
  EXPECT_EQ(cache.FindLongestCommonPrefix(std::span{prefix}.first(6), {}, 1).first, nullptr);
  EXPECT_EQ(cache.FindLongestCommonPrefix(prefix, {}, 1).second, prefix.size());
}

TEST_F(PersistentPrefixCacheTest, FailedImportsPreserveLiveStateAndHealthyCachedEntries) {
  const std::vector<int32_t> prefix{3, 5, 7, 9, 11, 13, 15, 17};
  Publish(ModelWithCache(), prefix);
  const auto payload = record_ / "checkpoint.bin";
  std::ifstream input{payload, std::ios::binary};
  const std::vector<uint8_t> original{std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{}};
  input.close();
  ASSERT_GT(original.size(), 9u);
  auto model = ModelWithCache();
  const std::vector<int32_t> healthy{101, 103, 107, 109, 113, 127, 131, 137, 139};
  Run(*model, healthy);
  const std::weak_ptr<StateCheckpointCache::Entry> retained = model->generator_prefix_cache_->Find(healthy);
  ASSERT_FALSE(retained.expired());
  auto params = CreateGeneratorParams(*model);
  auto generator = CreateGenerator(*model, *params);
  const auto description = generator->state_->DescribeCheckpoint();
  auto live = ByteWrapTensor(*model->p_device_kvcache_, *generator->state_->GetInput("past_key_values.0.key"));
  auto bytes = live.CpuSpan();
  std::fill(bytes.begin(), bytes.end(), uint8_t{73});
  live.CopyCpuToDevice();
  for (size_t fault = 0; fault < 4; ++fault) {
    SCOPED_TRACE(fault);
    auto damaged = original;
    if (fault == 0) damaged.pop_back();
    if (fault == 1) damaged.push_back(0);
    if (fault == 2) damaged[0] ^= 1;
    if (fault == 3) damaged[damaged.size() - 9] ^= 1;
    {
      std::ofstream output{payload, std::ios::binary | std::ios::trunc};
      output.write(reinterpret_cast<const char*>(damaged.data()), damaged.size());
      ASSERT_TRUE(output.good());
    }
    EXPECT_FALSE(model->generator_prefix_cache_->Load(
        record_, kIdentity, prefix, *description, model->p_device_kvcache_, kBudget));
    EXPECT_EQ(model->generator_prefix_cache_->Find(prefix), nullptr);
    EXPECT_FALSE(retained.expired());
    const auto resident = retained.lock();
    ASSERT_NE(resident, nullptr);
    EXPECT_TRUE(resident->IsResident());
    const auto after = live.CopyDeviceToCpu();
    EXPECT_TRUE(std::all_of(after.begin(), after.end(), [](auto byte) { return byte == 73; }));
  }
}

TEST_F(PersistentPrefixCacheTest, DeclinesUnsupportedLayoutsAndControlTypes) {
  auto* cpu = GetDeviceInterface(DeviceType::CPU);
  const std::vector<int32_t> prefix(8, 3);
  for (const bool whole : {false, true}) {
    Tensor tensor{cpu, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT};
    tensor.CreateTensor(std::array<int64_t, 4>{1, 2, 16, 4});
    StateCheckpointDescription description{&tensor};
    description.BindTensor("kv", [&] { return tensor.GetOrtTensor(); },
                           {whole ? StateCheckpointLayout::Kind::Whole : StateCheckpointLayout::Kind::Sequence, 2});
    std::vector<int32_t> unsupported{1, 2};
    int32_t supported = 8;
    if (whole)
      description.BindValue(supported);
    else
      description.BindValue(unsupported);
    auto storage = std::make_shared<PrefixSnapshotCache>(std::array<size_t, 3>{0, kBudget, 0}, 1);
    StateCheckpointCache cache{storage, 8};
    cache.Capture(prefix, description, cpu);
    ASSERT_NE(cache.Find(prefix), nullptr);
    EXPECT_FALSE(cache.Save(record_, kIdentity, prefix, cpu));
    EXPECT_FALSE(std::filesystem::exists(record_));
  }
}

}  // namespace
}  // namespace Generators::test
