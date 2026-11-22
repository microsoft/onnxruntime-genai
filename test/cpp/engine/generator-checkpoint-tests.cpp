// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <gtest/gtest.h>

#include <optional>

#include "generator/generators.h"
#include "models/model.h"
#include "models/state-checkpoint.h"
#include "test_utils.h"

namespace Generators::test {
namespace {

std::shared_ptr<Model> CheckpointModel(bool shared = true) {
  auto config = CreateConfig(GetOrtEnv(), MODEL_PATH "hf-internal-testing/tiny-qwen35-cuda");
  ClearProviders(*config);
  config->search.past_present_share_buffer = shared;
  config->search.max_length = 32;
  // This fixture advances a synthetic recurrent counter per forward, so compare identical chunk policies.
  config->search.chunk_size = 4;
  return CreateModel(GetOrtEnv(), std::move(config));
}

std::vector<float> RunSuffix(State& state, std::span<const int32_t> tokens, int total_length) {
  auto input = state.model_.p_device_->Allocate<int32_t>(tokens.size());
  std::copy(tokens.begin(), tokens.end(), input.CpuSpan().begin());
  input.CopyCpuToDevice();
  auto logits = state.Run(total_length, input, {});
  auto result = logits.CopyDeviceToCpu();
  return {result.begin(), result.end()};
}

TEST(GeneratorCheckpointTest, RestoresAnotherStateWithoutAllocatingAnotherLiveCache) {
  auto model = CheckpointModel();
  auto params = CreateGeneratorParams(*model);
  const std::array<int32_t, 5> prompt{3, 5, 7, 9, 11};
  const std::array<int32_t, 2> suffix{13, 15};
  PrefixSnapshotCache storage{{0, 4096, 0}, 1};
  auto snapshot = std::make_shared<StateCheckpointDescription::Snapshot>();
  std::vector<float> expected;
  {
    auto source = CreateGenerator(*model, *params);
    source->AppendTokens(prompt);
    auto description = source->state_->DescribeCheckpoint();
    ASSERT_NE(description, nullptr);
    ASSERT_TRUE(description->Capture(snapshot, storage, model->p_device_, prompt.size(), "generator"));
    // Four FP16 KV tensors plus conv/recurrent scalars; no mask/position copy.
    EXPECT_EQ(snapshot->bytes, 4u * 2u * prompt.size() * 16u * sizeof(uint16_t) + 2u * sizeof(uint16_t));
    expected = RunSuffix(*source->state_, suffix, 7);
  }
  auto restored = CreateGenerator(*model, *params);
  auto description = restored->state_->DescribeCheckpoint();
  ASSERT_NE(description, nullptr);
  auto* cache = restored->state_->GetInput("past_key_values.0.key");
  ASSERT_NE(cache, nullptr);
  const auto* address = cache->GetTensorRawData();
  description->Restore(*snapshot, model->p_device_);
  EXPECT_EQ(restored->state_->GetInput("past_key_values.0.key")->GetTensorRawData(), address);
  EXPECT_EQ(RunSuffix(*restored->state_, suffix, 7), expected);
  description->Restore(*snapshot, model->p_device_);
  EXPECT_EQ(restored->state_->GetInput("past_key_values.0.key")->GetTensorRawData(), address);
  EXPECT_EQ(RunSuffix(*restored->state_, suffix, 7), expected);
}

TEST(GeneratorCheckpointTest, RestoresIntoADifferentSequenceCapacity) {
  auto model = CheckpointModel();
  auto params = CreateGeneratorParams(*model);
  const std::array<int32_t, 5> prompt{3, 5, 7, 9, 11};
  const std::array<int32_t, 2> suffix{13, 15};
  PrefixSnapshotCache storage{{0, 4096, 0}, 1};
  auto snapshot = std::make_shared<StateCheckpointDescription::Snapshot>();
  std::vector<float> expected;
  {
    auto source = CreateGenerator(*model, *params);
    source->AppendTokens(prompt);
    auto description = source->state_->DescribeCheckpoint();
    ASSERT_NE(description, nullptr);
    ASSERT_TRUE(description->Capture(snapshot, storage, model->p_device_, prompt.size(), "generator"));
    expected = RunSuffix(*source->state_, suffix, 7);
  }
  for (int capacity : {16, 24}) {
    SCOPED_TRACE(capacity);
    auto other_params = CreateGeneratorParams(*model);
    other_params->search.max_length = capacity;
    auto restored = CreateGenerator(*model, *other_params);
    auto description = restored->state_->DescribeCheckpoint();
    ASSERT_NE(description, nullptr);
    description->Restore(*snapshot, model->p_device_);
    EXPECT_EQ(RunSuffix(*restored->state_, suffix, 7), expected);
  }
}

TEST(GeneratorCheckpointTest, RejectsInsufficientCapacityBeforeChangingLiveCache) {
  auto model = CheckpointModel();
  auto params = CreateGeneratorParams(*model);
  auto source = CreateGenerator(*model, *params);
  const std::array<int32_t, 20> prompt{3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33, 35, 37, 39, 41};
  source->AppendTokens(prompt);
  PrefixSnapshotCache storage{{0, 16 * 1024, 0}, 1};
  auto snapshot = std::make_shared<StateCheckpointDescription::Snapshot>();
  auto description = source->state_->DescribeCheckpoint();
  ASSERT_NE(description, nullptr);
  ASSERT_TRUE(description->Capture(snapshot, storage, model->p_device_, prompt.size(), "generator"));
  auto smaller_params = CreateGeneratorParams(*model);
  smaller_params->search.max_length = 16;
  auto destination = CreateGenerator(*model, *smaller_params);
  auto destination_description = destination->state_->DescribeCheckpoint();
  ASSERT_NE(destination_description, nullptr);
  auto cache = ByteWrapTensor(*model->p_device_, *destination->state_->GetInput("past_key_values.0.key"));
  auto bytes = cache.CpuSpan();
  std::fill(bytes.begin(), bytes.end(), uint8_t{73});
  cache.CopyCpuToDevice();
  EXPECT_THROW(destination_description->Restore(*snapshot, model->p_device_), std::runtime_error);
  auto after = cache.CopyDeviceToCpu();
  EXPECT_TRUE(std::all_of(after.begin(), after.end(), [](uint8_t value) { return value == 73; }));
}

TEST(GeneratorCheckpointTest, DeclinesUnrepresentedStateInsteadOfSavingOnlyKv) {
  auto model = CheckpointModel(false);
  auto params = CreateGeneratorParams(*model);
  auto generator = CreateGenerator(*model, *params);
  EXPECT_EQ(generator->state_->DescribeCheckpoint(), nullptr);
  model = CheckpointModel();
  params = CreateGeneratorParams(*model);
  generator = CreateGenerator(*model, *params);
  generator->state_->adapter_names_.push_back("adapter");
  EXPECT_EQ(generator->state_->DescribeCheckpoint(), nullptr);
}

TEST(GeneratorCheckpointTest, ReusesPromptAcrossGeneratorsWithoutChangingGreedyTokens) {
  auto model = CheckpointModel();
  auto& batching = model->config_->engine.dynamic_batching.emplace();
  batching.block_size = 4;
  batching.max_snapshots = 2;
  batching.snapshot_cache.ram_bytes = 16 * 1024;
  auto params = CreateGeneratorParams(*model);
  const std::array<int32_t, 9> prompt{3, 5, 7, 9, 11, 13, 15, 17, 19};
  std::vector<int32_t> expected;
  {
    auto cold = CreateGenerator(*model, *params);
    cold->AppendTokens(prompt);
    EXPECT_EQ(cold->CachedPromptTokens(), 0u);
    for (int i = 0; i < 4; ++i) cold->GenerateNextToken();
    auto sequence = cold->GetSequence(0).CopyDeviceToCpu();
    expected.assign(sequence.begin(), sequence.end());
  }
  for (bool device_input : {false, true}) {
    SCOPED_TRACE(device_input);
    auto warm = CreateGenerator(*model, *params);
    if (device_input) {
      auto tokens = model->p_device_->Allocate<int32_t>(prompt.size());
      std::copy(prompt.begin(), prompt.end(), tokens.CpuSpan().begin());
      tokens.CopyCpuToDevice();
      warm->AppendTokens(tokens);
    } else {
      warm->AppendTokens(prompt);
    }
    EXPECT_EQ(warm->CachedPromptTokens(), 8u);
    for (int i = 0; i < 4; ++i) warm->GenerateNextToken();
    auto sequence = warm->GetSequence(0).CopyDeviceToCpu();
    EXPECT_EQ((std::vector<int32_t>{sequence.begin(), sequence.end()}), expected);
    warm->RewindToLength(0);
    warm->AppendTokens(prompt);
    EXPECT_EQ(warm->CachedPromptTokens(), 8u);
  }
  model->config_->engine.dynamic_batching->prefix_caching = false;
  auto disabled = CreateGeneratorParams(*model);
  auto reference = CreateGenerator(*model, *disabled);
  reference->AppendTokens(prompt);
  EXPECT_EQ(reference->CachedPromptTokens(), 0u);
  for (int i = 0; i < 4; ++i) reference->GenerateNextToken();
  auto sequence = reference->GetSequence(0).CopyDeviceToCpu();
  EXPECT_EQ((std::vector<int32_t>{sequence.begin(), sequence.end()}), expected);
}

TEST(GeneratorCheckpointTest, SharesSnapshotsAcrossLiveCapacities) {
  auto model = CheckpointModel();
  auto& batching = model->config_->engine.dynamic_batching.emplace();
  batching.block_size = 4;
  batching.max_snapshots = 1;
  batching.snapshot_cache.ram_bytes = 16 * 1024;
  const std::array<int32_t, 9> prompt{3, 5, 7, 9, 11, 13, 15, 17, 19};
  for (const auto& [capacity, cached] : {std::pair{32, 0u}, {16, 8u}, {24, 8u}, {32, 8u}}) {
    SCOPED_TRACE(capacity);
    auto params = CreateGeneratorParams(*model);
    params->search.max_length = capacity;
    batching.prefix_caching = true;
    auto generator = CreateGenerator(*model, *params);
    generator->AppendTokens(prompt);
    EXPECT_EQ(generator->CachedPromptTokens(), cached);
    auto actual = generator->GetLogits().CopyDeviceToCpu();
    std::vector<float> logits{actual.begin(), actual.end()};
    batching.prefix_caching = false;
    auto reference = CreateGenerator(*model, *params);
    reference->AppendTokens(prompt);
    auto expected = reference->GetLogits().CopyDeviceToCpu();
    EXPECT_EQ(logits, (std::vector<float>{expected.begin(), expected.end()}));
  }
}

TEST(GeneratorCheckpointTest, KeepsDifferentPrefillPoliciesInCompatibleNamespaces) {
  auto model = CheckpointModel();
  auto& batching = model->config_->engine.dynamic_batching.emplace();
  batching.block_size = 4;
  batching.max_snapshots = 2;
  batching.snapshot_cache.ram_bytes = 16 * 1024;
  const std::array<int32_t, 9> prompt{3, 5, 7, 9, 11, 13, 15, 17, 19};
  for (const auto& [chunk, cached] : {std::pair{4, 0u}, {2, 0u}, {2, 8u}, {4, 8u}}) {
    SCOPED_TRACE(chunk);
    auto params = CreateGeneratorParams(*model);
    params->search.chunk_size = chunk;
    batching.prefix_caching = true;
    auto generator = CreateGenerator(*model, *params);
    generator->AppendTokens(prompt);
    EXPECT_EQ(generator->CachedPromptTokens(), cached);
    auto actual = generator->GetLogits().CopyDeviceToCpu();
    std::vector<float> logits{actual.begin(), actual.end()};
    batching.prefix_caching = false;
    auto reference = CreateGenerator(*model, *params);
    reference->AppendTokens(prompt);
    auto expected = reference->GetLogits().CopyDeviceToCpu();
    EXPECT_EQ(logits, (std::vector<float>{expected.begin(), expected.end()}));
  }
}

TEST(GeneratorCheckpointTest, RestoresOnlyMatchingPrefixAndExecutesChangedSuffix) {
  auto model = CheckpointModel();
  auto& batching = model->config_->engine.dynamic_batching.emplace();
  batching.block_size = 4;
  batching.max_snapshots = 1;
  batching.snapshot_cache.ram_bytes = 16 * 1024;
  auto params = CreateGeneratorParams(*model);
  const std::array<int32_t, 9> first{3, 5, 7, 9, 11, 13, 15, 17, 19};
  auto source = CreateGenerator(*model, *params);
  source->AppendTokens(first);
  auto changed = first;
  changed.back() = 23;
  auto warm = CreateGenerator(*model, *params);
  warm->AppendTokens(changed);
  EXPECT_EQ(warm->CachedPromptTokens(), 8u);
  auto actual = warm->GetLogits().CopyDeviceToCpu();
  std::vector<float> logits{actual.begin(), actual.end()};
  batching.prefix_caching = false;
  auto cold = CreateGenerator(*model, *params);
  cold->AppendTokens(changed);
  auto expected = cold->GetLogits().CopyDeviceToCpu();
  EXPECT_EQ(logits, (std::vector<float>{expected.begin(), expected.end()}));
}

TEST(GeneratorCheckpointTest, PreservesLastNonPaddingLogitsAcrossPaddingOnlyCheckpointForwards) {
  auto model = CheckpointModel();
  auto& batching = model->config_->engine.dynamic_batching.emplace();
  batching.block_size = 4;
  batching.max_snapshots = 2;
  batching.snapshot_cache.ram_bytes = 16 * 1024;
  auto params = CreateGeneratorParams(*model);
  for (const std::vector<int32_t>& prompt :
       {std::vector<int32_t>{3, 5, 7, 9, 11, 0, 0, 0, 0},
        {0, 0, 0, 0, 0, 0, 0, 0, 19},
        {0, 0, 0, 0, 3, 5, 7, 9, 11}}) {
    batching.prefix_caching = true;
    for (int repeat = 0; repeat < 2; ++repeat) {
      auto cached = CreateGenerator(*model, *params);
      cached->AppendTokens(cpu_span<const int32_t>{prompt});
      if (repeat != 0) EXPECT_EQ(cached->CachedPromptTokens(), prompt.front() == 0 ? 8u : 4u);
      auto actual = cached->GetLogits().CopyDeviceToCpu();
      std::vector<float> logits{actual.begin(), actual.end()};
      batching.prefix_caching = false;
      auto reference = CreateGenerator(*model, *params);
      reference->AppendTokens(cpu_span<const int32_t>{prompt});
      auto expected = reference->GetLogits().CopyDeviceToCpu();
      EXPECT_EQ(logits, (std::vector<float>{expected.begin(), expected.end()}));
      batching.prefix_caching = true;
    }
  }
}

TEST(GeneratorCheckpointTest, ReplaysLastNonPaddingRowWithoutAConfiguredChunkPolicy) {
  auto model = CheckpointModel();
  auto& batching = model->config_->engine.dynamic_batching.emplace();
  batching.block_size = 4;
  batching.max_snapshots = 1;
  batching.snapshot_cache.ram_bytes = 16 * 1024;
  auto params = CreateGeneratorParams(*model);
  params->search.chunk_size = 0;
  const std::array<int32_t, 9> prompt{3, 5, 7, 9, 11, 0, 0, 0, 0};
  batching.prefix_caching = false;
  auto reference = CreateGenerator(*model, *params);
  reference->AppendTokens(cpu_span<const int32_t>{prompt.data(), 4});
  reference->AppendTokens(cpu_span<const int32_t>{prompt.data() + 4, 5});
  auto expected = reference->GetLogits().CopyDeviceToCpu();
  std::vector<float> logits{expected.begin(), expected.end()};
  batching.prefix_caching = true;
  for (int repeat = 0; repeat < 2; ++repeat) {
    auto generator = CreateGenerator(*model, *params);
    generator->AppendTokens(prompt);
    EXPECT_EQ(generator->CachedPromptTokens(), repeat == 0 ? 0u : 4u);
    auto actual = generator->GetLogits().CopyDeviceToCpu();
    EXPECT_EQ((std::vector<float>{actual.begin(), actual.end()}), logits);
  }
}

std::shared_ptr<Model> KvOnlyCheckpointModel(std::string_view type = "qwen2") {
  auto config = CreateConfig(GetOrtEnv(), MODEL_PATH "hf-internal-testing/tiny-qwen2-kv");
  ClearProviders(*config);
  config->model.type = type;
  config->search.max_length = 32;
  config->search.chunk_size = 4;
  auto& batching = config->engine.dynamic_batching.emplace();
  batching.block_size = 4;
  batching.max_snapshots = 1;
  batching.snapshot_cache.ram_bytes = 64 * 1024;
  return CreateModel(GetOrtEnv(), std::move(config));
}

std::vector<int32_t> Greedy(Model& model, cpu_span<const int32_t> prompt, size_t* cached = nullptr,
                            int max_length = 0, std::optional<size_t> chunk_size = {}) {
  auto params = CreateGeneratorParams(model);
  if (max_length != 0) params->search.max_length = max_length;
  if (chunk_size) params->search.chunk_size = *chunk_size;
  auto generator = CreateGenerator(model, *params);
  generator->AppendTokens(prompt);
  if (cached) *cached = generator->CachedPromptTokens();
  for (int i = 0; i < 4; ++i) generator->GenerateNextToken();
  auto sequence = generator->GetSequence(0).CopyDeviceToCpu();
  return {sequence.begin(), sequence.end()};
}

TEST(GeneratorCheckpointTest, CapturesAtPrefixCacheGranularityInsteadOfBlockSize) {
  const std::array<int32_t, 7> prompt{3, 5, 7, 9, 11, 13, 15};
  for (std::optional<size_t> granularity : {std::optional<size_t>{}, std::optional<size_t>{2}}) {
    SCOPED_TRACE(granularity.value_or(0));
    auto model = KvOnlyCheckpointModel();
    auto& batching = *model->config_->engine.dynamic_batching;
    batching.prefix_cache_granularity = granularity;
    batching.prefix_caching = false;
    const auto expected = Greedy(*model, prompt);
    batching.prefix_caching = true;
    size_t cached = 0;
    EXPECT_EQ(Greedy(*model, prompt, &cached), expected);
    EXPECT_EQ(cached, 0u);
    EXPECT_EQ(Greedy(*model, prompt, &cached), expected);
    // The block size (4) stays the default boundary; a granularity of 2 captures the last even boundary.
    EXPECT_EQ(cached, granularity ? 6u : 4u);
    EXPECT_EQ(batching.block_size, 4u);
  }
}

TEST(GeneratorCheckpointTest, ReusesLongestCommonPrefixWhenSuffixDivergesInsideCapturedBlock) {
  auto model = KvOnlyCheckpointModel();
  // A shared six-token "system prompt": the cold request captures eight tokens, two of them its own suffix.
  const std::array<int32_t, 10> first{3, 5, 7, 9, 11, 13, 15, 17, 19, 21};
  const std::array<int32_t, 10> second{3, 5, 7, 9, 11, 13, 23, 25, 27, 29};
  model->config_->engine.dynamic_batching->prefix_caching = false;
  const auto expected = Greedy(*model, second);
  model->config_->engine.dynamic_batching->prefix_caching = true;
  size_t cached = 0;
  Greedy(*model, first, &cached);
  EXPECT_EQ(cached, 0u);
  EXPECT_EQ(Greedy(*model, second, &cached), expected);
  EXPECT_EQ(cached, 6u);
  // The divergent request replaced the snapshot; an exact repeat reuses all but the last prompt token.
  EXPECT_EQ(Greedy(*model, second, &cached), expected);
  EXPECT_EQ(cached, 8u);
  // Matches shorter than a cache block are not worth restoring a snapshot for.
  const std::array<int32_t, 9> short_match{3, 5, 7, 41, 43, 45, 47, 49, 51};
  Greedy(*model, short_match, &cached);
  EXPECT_EQ(cached, 0u);
}

TEST(GeneratorCheckpointTest, CachesPhi3PromptsBelowTheLongRopeSwitch) {
  auto model = KvOnlyCheckpointModel("phi3");
  const std::array<int32_t, 10> prompt{3, 5, 7, 9, 11, 13, 15, 17, 19, 21};
  model->config_->engine.dynamic_batching->prefix_caching = false;
  const auto expected = Greedy(*model, prompt);
  model->config_->engine.dynamic_batching->prefix_caching = true;
  size_t cached = 0;
  Greedy(*model, prompt, &cached);
  EXPECT_EQ(cached, 0u);
  EXPECT_EQ(Greedy(*model, prompt, &cached), expected);
  EXPECT_EQ(cached, 8u);
}

TEST(GeneratorCheckpointTest, SharesKvPrefixesAcrossCapacitiesAndChunkPolicies) {
  auto model = KvOnlyCheckpointModel();
  const std::array<int32_t, 10> first{3, 5, 7, 9, 11, 13, 15, 17, 19, 21};
  const std::array<int32_t, 10> second{3, 5, 7, 9, 11, 13, 23, 25, 27, 29};
  auto& batching = *model->config_->engine.dynamic_batching;
  for (const auto& [capacity, chunk] : {std::pair{size_t{16}, size_t{4}}, {size_t{24}, size_t{0}},
                                        {size_t{32}, size_t{3}}}) {
    SCOPED_TRACE(capacity);
    batching.prefix_caching = false;
    const auto expected = Greedy(*model, second, nullptr, static_cast<int>(capacity), chunk);
    batching.prefix_caching = true;
    size_t cached = 0;
    // Captured at another capacity and chunk policy; the partial hit restores only the six shared rows.
    Greedy(*model, first, &cached, capacity == 32 ? 16 : 32, 4);
    EXPECT_EQ(Greedy(*model, second, &cached, static_cast<int>(capacity), chunk), expected);
    EXPECT_EQ(cached, 6u);
  }
  // An entry longer than the destination capacity is skipped rather than failing the restore.
  const std::array<int32_t, 14> long_prompt{3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29};
  size_t cached = 0;
  Greedy(*model, long_prompt, &cached, 32);
  const std::array<int32_t, 6> shorter{3, 5, 7, 9, 11, 31};
  Greedy(*model, shorter, &cached, 10);
  EXPECT_EQ(cached, 0u);
}

// Keys and values are scaled when the selected context exceeds 4096 tokens, as LongRoPE switches rotary factors.
std::shared_ptr<Model> LongRopeModel(bool explicit_context = false) {
  auto config = CreateConfig(GetOrtEnv(), MODEL_PATH "hf-internal-testing/tiny-phi3-longrope");
  ClearProviders(*config);
  if (explicit_context) config->model.decoder.filename = "decoder_explicit.onnx";
  config->search.max_length = 6200;
  return CreateModel(GetOrtEnv(), std::move(config));
}

std::vector<int32_t> LongRopePrompt(size_t length, int32_t seed = 37) {
  std::vector<int32_t> prompt(length);
  for (size_t i = 0; i < length; ++i) prompt[i] = static_cast<int32_t>(i * seed % 900 + 3);
  return prompt;
}

std::vector<float> PromptLogits(Model& model, cpu_span<const int32_t> prompt, std::optional<size_t> chunk_size) {
  auto params = CreateGeneratorParams(model);
  params->search.chunk_size = chunk_size;
  auto generator = CreateGenerator(model, *params);
  generator->AppendTokens(prompt);
  auto logits = generator->GetLogits().CopyDeviceToCpu();
  return {logits.begin(), logits.end()};
}

TEST(GeneratorCheckpointTest, ChunkedPrefillKeepsTheLongRopeRegimeOfThePrompt) {
  auto model = LongRopeModel();
  for (size_t length : {4096u, 4097u, 4200u}) {
    SCOPED_TRACE(length);
    const auto prompt = LongRopePrompt(length);
    const auto expected = PromptLogits(*model, prompt, std::nullopt);
    for (size_t chunk : {512u, 4096u})
      EXPECT_EQ(PromptLogits(*model, prompt, chunk), expected) << chunk;
  }
}

void EnableLongRopeCache(Model& model) {
  auto& batching = model.config_->engine.dynamic_batching.emplace();
  batching.block_size = 256;
  batching.max_snapshots = 4;
  batching.snapshot_cache.ram_bytes = 16 * 1024 * 1024;
}

std::vector<int32_t> Concat(std::span<const int32_t> head, std::span<const int32_t> tail) {
  std::vector<int32_t> result{head.begin(), head.end()};
  result.insert(result.end(), tail.begin(), tail.end());
  return result;
}

TEST(GeneratorCheckpointTest, CachesLongRopePromptsWithinTheirRegime) {
  for (bool explicit_context : {false, true}) {
    for (std::optional<size_t> chunk : {std::optional<size_t>{}, std::optional<size_t>{512}}) {
      SCOPED_TRACE(::testing::Message() << "explicit " << explicit_context << " chunk " << chunk.value_or(0));
      auto model = LongRopeModel(explicit_context);
      EnableLongRopeCache(*model);
      const auto system = LongRopePrompt(4000);
      // Long prompts sharing the system prompt; the first one's block boundary (4096) precedes the switch.
      const auto first = Concat(system, LongRopePrompt(300, 41));
      const auto second = Concat(system, LongRopePrompt(2000, 43));
      // A short prompt sharing 3000 tokens with the cached long entries.
      const auto short_prompt = Concat(std::span{system}.first(3000), LongRopePrompt(100, 47));
      auto& batching = *model->config_->engine.dynamic_batching;
      batching.prefix_caching = false;
      const auto expected_second = Greedy(*model, second, nullptr, 0, chunk);
      const auto expected_short = Greedy(*model, short_prompt, nullptr, 0, chunk);
      batching.prefix_caching = true;
      size_t cached = 0;
      Greedy(*model, first, &cached, 0, chunk);
      EXPECT_EQ(cached, 0u);
      EXPECT_EQ(Greedy(*model, second, &cached, 0, chunk), expected_second);
      // The tails share their first token.
      EXPECT_EQ(cached, 4001u);
      EXPECT_EQ(Greedy(*model, short_prompt, &cached, 0, chunk), expected_short);
      EXPECT_EQ(cached, 0u);
      EXPECT_EQ(Greedy(*model, short_prompt, &cached, 0, chunk), expected_short);
      EXPECT_EQ(cached, 3072u);
      EXPECT_EQ(Greedy(*model, second, &cached, 0, chunk), expected_second);
      EXPECT_EQ(cached, 5888u);
    }
  }
}

}  // namespace
}  // namespace Generators::test
