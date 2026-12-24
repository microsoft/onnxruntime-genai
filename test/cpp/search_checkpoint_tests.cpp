// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <array>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "generator/generators.h"
#include "models/model.h"
#include "search.h"

namespace Generators {
namespace {

struct CpuSearchCheckpointTest : testing::Test {
  CpuSearchCheckpointTest() {
    config.model.vocab_size = 4;
    config.model.context_length = 8;
    config.model.eos_token_id = {3};
    config.model.pad_token_id = 0;
    config.search.batch_size = 2;
    config.search.max_length = 8;
    config.search.random_seed = 1234;

    params = std::make_shared<GeneratorParams>(config);
    search = std::make_unique<GreedySearch_Cpu>(*params);
  }

  DeviceSpan<int32_t> Tokens(std::initializer_list<int32_t> values) {
    auto tokens = params->p_device->Allocate<int32_t>(values.size());
    std::copy(values.begin(), values.end(), tokens.CpuSpan().begin());
    return tokens;
  }

  void SetLogits(std::initializer_list<float> values) {
    logits = params->p_device->Allocate<float>(values.size());
    std::copy(values.begin(), values.end(), logits.CpuSpan().begin());
    search->SetLogits(logits);
  }

  Config config;
  std::shared_ptr<GeneratorParams> params;
  std::unique_ptr<GreedySearch_Cpu> search;
  DeviceSpan<float> logits;
};

TEST_F(CpuSearchCheckpointTest, SamplingRollbackRestoresRandomState) {
  auto input = Tokens({1, 2});
  search->AppendTokens(input);
  SetLogits({1.0f, 1.0f, 1.0f, -100.0f,
             1.0f, 1.0f, 1.0f, -100.0f});
  auto rng = CreateRandomGenerator(config.search.random_seed);

  search->SaveStateForTransaction();
  const auto transaction_rng = rng;
  std::vector<int32_t> first_tokens;
  for (int i = 0; i < 4; ++i) {
    search->SampleTopK(3, 1.0f, rng);
    auto next_tokens = search->GetNextTokens().CpuSpan();
    first_tokens.insert(first_tokens.end(), next_tokens.begin(), next_tokens.end());
  }
  EXPECT_EQ(search->GetSequenceLength(), 5);

  search->RestoreStateForTransaction();
  rng = transaction_rng;
  EXPECT_EQ(search->GetSequenceLength(), 1);
  EXPECT_EQ(search->GetNextTokens().CpuSpan()[0], 1);
  EXPECT_EQ(search->GetNextTokens().CpuSpan()[1], 2);

  std::vector<int32_t> retried_tokens;
  for (int i = 0; i < 4; ++i) {
    search->SampleTopK(3, 1.0f, rng);
    auto next_tokens = search->GetNextTokens().CpuSpan();
    retried_tokens.insert(retried_tokens.end(), next_tokens.begin(), next_tokens.end());
  }
  EXPECT_EQ(retried_tokens, first_tokens);
}

TEST_F(CpuSearchCheckpointTest, RollbackRestoresDoneEosAndLengthState) {
  auto input = Tokens({1, 2});
  search->AppendTokens(input);
  auto sequence_lengths = search->GetSequenceLengths().CpuSpan();
  sequence_lengths[0] = 5;
  sequence_lengths[1] = 7;

  search->SaveStateForTransaction();

  SetLogits({0.0f, 10.0f, 0.0f, 0.0f,
             0.0f, 0.0f, 10.0f, 0.0f});
  search->SelectTop();
  EXPECT_EQ(search->GetSequenceLength(), 2);

  sequence_lengths[0] = 50;
  sequence_lengths[1] = 70;
  SetLogits({0.0f, 0.0f, 0.0f, 10.0f,
             0.0f, 0.0f, 0.0f, 10.0f});
  search->SelectTop();
  EXPECT_TRUE(search->IsDone());

  search->RestoreStateForTransaction();
  EXPECT_FALSE(search->IsDone());
  EXPECT_EQ(search->GetSequenceLength(), 1);
  EXPECT_EQ(search->GetSequence(0).CpuSpan()[0], 1);
  EXPECT_EQ(search->GetSequence(1).CpuSpan()[0], 2);
  EXPECT_EQ(search->GetNextTokens().CpuSpan()[0], 1);
  EXPECT_EQ(search->GetNextTokens().CpuSpan()[1], 2);
  EXPECT_EQ(search->GetSequenceLengths().CpuSpan()[0], 5);
  EXPECT_EQ(search->GetSequenceLengths().CpuSpan()[1], 7);

  SetLogits({0.0f, 0.0f, 0.0f, 10.0f,
             0.0f, 10.0f, 0.0f, 0.0f});
  search->SelectTop();
  EXPECT_FALSE(search->IsDone());
  EXPECT_EQ(search->GetSequenceLength(), 2);
  EXPECT_EQ(search->GetNextTokens().CpuSpan()[0], 3);
  EXPECT_EQ(search->GetNextTokens().CpuSpan()[1], 1);

  SetLogits({10.0f, 0.0f, 0.0f, 0.0f,
             0.0f, 0.0f, 0.0f, 10.0f});
  search->SelectTop();
  EXPECT_TRUE(search->IsDone());
  EXPECT_EQ(search->GetSequenceLength(), 2);
}

TEST_F(CpuSearchCheckpointTest, EnforcesOneActiveCheckpoint) {
  search->SaveStateForTransaction();
  EXPECT_THROW(search->SaveStateForTransaction(), std::logic_error);

  search->CommitStateForTransaction();
  EXPECT_THROW(search->CommitStateForTransaction(), std::logic_error);
  EXPECT_THROW(search->RestoreStateForTransaction(), std::logic_error);

  search->SaveStateForTransaction();
  search->RestoreStateForTransaction();
  EXPECT_THROW(search->RestoreStateForTransaction(), std::logic_error);
  EXPECT_THROW(search->CommitStateForTransaction(), std::logic_error);
}

TEST(BeamSearchAppendTest, RepeatedCpuBeamAppendsPreservePrefixAndDecoderHistory) {
  Config config;
  config.model.type = "marian-ssru";
  config.model.vocab_size = 8;
  config.model.context_length = 8;
  config.model.eos_token_id = {0};
  config.model.pad_token_id = 0;
  config.search.batch_size = 2;
  config.search.num_beams = 2;
  config.search.num_return_sequences = 2;
  config.search.max_length = 6;

  auto params = std::make_shared<GeneratorParams>(config);
  BeamSearch_Cpu beam_search(*params);

  auto alloc_tokens = [&](std::initializer_list<int32_t> values) {
    auto span = params->p_device->Allocate<int32_t>(values.size());
    std::copy(values.begin(), values.end(), span.CpuSpan().begin());
    return span;
  };

  // Initial append records the encoder source boundary (2 tokens per row: [5, 6] and [1, 2]).
  auto source = alloc_tokens({5, 6, 1, 2});
  beam_search.AppendTokens(source);
  EXPECT_EQ(beam_search.sequences_.GetEncoderPromptLength(), 2);
  EXPECT_EQ(beam_search.sequences_.GetDecoderSequenceLength(), 0);

  // Two subsequent decoder-prefix appends ([3] then [3] on row 0; [4] then [4] on row 1)
  // preserve the existing beam prefixes and populate decoder positions 2..3.
  auto prefix1 = alloc_tokens({3, 4});
  auto prefix2 = alloc_tokens({3, 4});
  beam_search.AppendTokens(prefix1);
  beam_search.AppendTokens(prefix2);
  ASSERT_EQ(beam_search.GetSequenceLength(), 4);
  EXPECT_EQ(beam_search.sequences_.GetEncoderPromptLength(), 2);
  EXPECT_EQ(beam_search.sequences_.GetDecoderPromptLength(), 2);
  EXPECT_EQ(beam_search.sequences_.GetDecoderSequenceLength(), 2);

  for (int b = 0; b < 4; ++b) {
    const auto full = beam_search.GetSequence(b).CpuSpan();
    const std::vector<int32_t> expected = (b < 2) ? std::vector<int32_t>{5, 6, 3, 3}
                                                  : std::vector<int32_t>{1, 2, 4, 4};
    EXPECT_EQ(std::vector<int32_t>(full.begin(), full.end()), expected) << "beam=" << b;
  }

  // ApplyNoRepeatNgram(2) bans token 3 on row 0 beams ([3, 3]) and token 4 on row 1 beams ([4, 4]),
  // while leaving encoder-prompt tokens (6 on row 0, 2 on row 1) unbanned.
  auto logits = params->p_device->Allocate<float>(4 * config.model.vocab_size);
  std::fill(logits.CpuSpan().begin(), logits.CpuSpan().end(), 1.0f);
  beam_search.SetLogits(logits);
  beam_search.ApplyNoRepeatNgram(2);
  for (int b = 0; b < 4; ++b) {
    const auto scores = beam_search.GetScores(b);
    const int banned = (b < 2) ? 3 : 4;
    const int encoder_tok = (b < 2) ? 6 : 2;
    EXPECT_LT(scores[banned], -1e30f) << "beam=" << b;
    EXPECT_FLOAT_EQ(scores[encoder_tok], 1.0f) << "beam=" << b;
  }

  auto overflow = alloc_tokens({1, 2, 3, 4, 5, 6});
  EXPECT_THROW(beam_search.AppendTokens(overflow), std::runtime_error);
}

// With early_stopping=false, each batch entry decides whether it can still improve from its own
// 2 * num_beams candidate scores, not from a window that overlaps the previous entry's candidates.
TEST(BeamSearchScorerTest, NoEarlyStoppingUsesEachBatchEntrysOwnCandidateScores) {
  Config config;
  config.model.vocab_size = 8;
  config.model.eos_token_id = {7};
  config.model.pad_token_id = 0;
  config.search.batch_size = 2;
  config.search.num_beams = 2;
  config.search.max_length = 8;
  config.search.early_stopping = false;
  config.search.length_penalty = 1.0f;

  auto params = std::make_shared<GeneratorParams>(config);
  Sequences sequences(*params);
  BeamSearchScorer scorer(*params);

  // A 3-token prompt in each of the batch_size * num_beams rows. AfterAppendNextTokens only
  // advances the length and swaps in the next-sequences buffer, so write the prompt there first.
  auto prompt = params->p_device->Allocate<int32_t>(4 * 3);
  std::fill(prompt.CpuSpan().begin(), prompt.CpuSpan().end(), 5);
  auto next_sequences = sequences.GetNextSequences().CpuSpan();
  for (size_t row = 0; row < 4; ++row)
    std::fill_n(next_sequences.begin() + row * config.search.max_length, 3, 5);
  sequences.AfterAppendNextTokens(prompt, 4);

  // 2 * num_beams candidates per batch entry, sorted by score. In both entries the two best
  // candidates are EOS, which fills the finished hypotheses. Neither entry can improve: entry 0's
  // best candidate ties its worst hypothesis, and entry 1's best candidate (-5) does not beat its
  // worst hypothesis (-5). Entry 0's much higher scores must not make entry 1 look improvable.
  const std::vector<float> scores{-0.2f, -0.2f, -0.2f, -0.2f,
                                  -5.0f, -5.0f, -6.0f, -7.0f};
  const std::vector<int32_t> tokens{7, 7, 1, 2,
                                    7, 7, 3, 4};
  const std::vector<int32_t> indices{0, 1, 0, 1,
                                     0, 1, 0, 1};
  scorer.Process(sequences, scores, tokens, indices);

  EXPECT_TRUE(scorer.IsDone());
}

#if USE_CUDA
struct CudaSearchCheckpointTest : testing::Test {
  CudaSearchCheckpointTest() {
    auto config = CreateConfig(GetOrtEnv(), MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
    OverlayConfig(*config, R"({ "model": { "vocab_size": 4, "eos_token_id": 3, "pad_token_id": 0 } })");
    ClearProviders(*config);
    SetProviderOption(*config, "cuda", {}, {});
    model = CreateModel(GetOrtEnv(), std::move(config));

    params = CreateGeneratorParams(*model);
    params->search.batch_size = 2;
    params->search.max_length = 8;
    params->search.random_seed = 1234;
    search = CreateSearch(*params);
  }

  DeviceSpan<int32_t> Tokens(std::initializer_list<int32_t> values) {
    auto tokens = params->p_device->Allocate<int32_t>(values.size());
    std::copy(values.begin(), values.end(), tokens.CpuSpan().begin());
    tokens.CopyCpuToDevice();
    return tokens;
  }

  void SetLogits(std::initializer_list<float> values) {
    logits = params->p_device->Allocate<float>(values.size());
    std::copy(values.begin(), values.end(), logits.CpuSpan().begin());
    logits.CopyCpuToDevice();
    search->SetLogits(logits);
  }

  std::vector<int32_t> NextTokens() {
    auto next_tokens = search->GetNextTokens().CopyDeviceToCpu();
    return {next_tokens.begin(), next_tokens.end()};
  }

  std::shared_ptr<Model> model;
  std::shared_ptr<GeneratorParams> params;
  std::unique_ptr<Search> search;
  DeviceSpan<float> logits;
};

TEST_F(CudaSearchCheckpointTest, SamplingRollbackRestoresCurandStateAfterSelectTop) {
  auto input = Tokens({1, 2});
  search->AppendTokens(input);
  SetLogits({1.0f, 1.0f, 1.0f, -100.0f,
             1.0f, 1.0f, 1.0f, -100.0f});
  auto rng = CreateRandomGenerator(params->search.random_seed);

  search->SaveStateForTransaction();
  const auto transaction_rng = rng;
  std::vector<int32_t> first_tokens;
  for (int i = 0; i < 3; ++i) {
    search->SelectTop();
    search->SampleTopK(3, 1.0f, rng);
    const auto next_tokens = NextTokens();
    first_tokens.insert(first_tokens.end(), next_tokens.begin(), next_tokens.end());
  }
  EXPECT_EQ(search->GetSequenceLength(), 7);

  search->RestoreStateForTransaction();
  rng = transaction_rng;
  EXPECT_EQ(search->GetSequenceLength(), 1);
  EXPECT_EQ(NextTokens(), std::vector<int32_t>({0, 0}));

  std::vector<int32_t> retried_tokens;
  for (int i = 0; i < 3; ++i) {
    search->SelectTop();
    search->SampleTopK(3, 1.0f, rng);
    const auto next_tokens = NextTokens();
    retried_tokens.insert(retried_tokens.end(), next_tokens.begin(), next_tokens.end());
  }
  EXPECT_EQ(retried_tokens, first_tokens);
}

TEST_F(CudaSearchCheckpointTest, BatchedSamplerRollbackRestoresRequestRandomStates) {
  auto sampler = model->p_device_scoring_->CreateBatchedSampler(
      2, params->config.model.vocab_size);
  ASSERT_NE(sampler, nullptr);
  ASSERT_TRUE(sampler->SupportsTransactions());

  auto first_state = sampler->CreateState(1234);
  auto second_state = sampler->CreateState(5678);
  std::array<BatchedSamplerState*, 2> states{
      first_state.get(), second_state.get()};
  std::array<BatchedSamplingParams, 2> sampling_params{
      BatchedSamplingParams{3, 1.0f, 1.0f},
      BatchedSamplingParams{3, 1.0f, 1.0f}};

  auto scores = params->p_device->Allocate<float>(8);
  const std::array<float, 8> score_values{
      1.0f, 1.0f, 1.0f, -100.0f,
      1.0f, 1.0f, 1.0f, -100.0f};
  std::copy(score_values.begin(), score_values.end(),
            scores.CpuSpan().begin());
  scores.CopyCpuToDevice();
  std::array<DeviceSpan<float>, 2> rows{
      scores.subspan(0, 4), scores.subspan(4, 4)};

  sampler->SaveStateForTransaction(states);
  auto first_tokens = sampler->Sample(
      rows, sampling_params, states, params->config.model.vocab_size);
  const auto first = first_tokens.CopyDeviceToCpu();
  sampler->RestoreStateForTransaction();

  std::copy(score_values.begin(), score_values.end(),
            scores.CpuSpan().begin());
  scores.CopyCpuToDevice();
  auto retried_tokens = sampler->Sample(
      rows, sampling_params, states, params->config.model.vocab_size);
  const auto retried = retried_tokens.CopyDeviceToCpu();

  EXPECT_EQ(std::vector<int32_t>(retried.begin(), retried.end()),
            std::vector<int32_t>(first.begin(), first.end()));
}

// A per-turn reseed restarts an existing state's stream in place. The pooled index is not publicly
// observable, so the contract is checked the way callers experience it: reseeding with the original
// seed reproduces the original draw on the very same state object.
TEST_F(CudaSearchCheckpointTest, ReseedStateRestartsTheStreamInPlace) {
  auto sampler = model->p_device_scoring_->CreateBatchedSampler(
      1, params->config.model.vocab_size);
  ASSERT_NE(sampler, nullptr);

  // A seed with a nonzero high half is accepted too; the classic int seed could never express one.
  constexpr uint64_t seed = 0x1234'5678'9abc'def0ull;
  auto state = sampler->CreateState(seed);
  std::array<BatchedSamplerState*, 1> states{state.get()};
  std::array<BatchedSamplingParams, 1> sampling_params{
      BatchedSamplingParams{3, 1.0f, 1.0f}};

  auto scores = params->p_device->Allocate<float>(4);
  const std::array<float, 4> score_values{1.0f, 1.0f, 1.0f, -100.0f};
  const auto sample_once = [&] {
    std::copy(score_values.begin(), score_values.end(), scores.CpuSpan().begin());
    scores.CopyCpuToDevice();
    std::array<DeviceSpan<float>, 1> rows{scores.subspan(0, 4)};
    auto tokens = sampler->Sample(
        rows, sampling_params, states, params->config.model.vocab_size);
    const auto host = tokens.CopyDeviceToCpu();
    return std::vector<int32_t>(host.begin(), host.end());
  };

  const auto first = sample_once();
  const auto advanced = sample_once();

  sampler->ReseedState(*state, seed);
  EXPECT_EQ(sample_once(), first);

  // The same state object is still usable and still advances afterwards.
  EXPECT_EQ(sample_once(), advanced);
}

TEST_F(CudaSearchCheckpointTest, ExternalSamplingRollbackRestoresSearchTailState) {
  auto external_params = CreateGeneratorParams(*model);
  external_params->search.batch_size = 1;
  external_params->search.max_length = 8;
  auto external_search = CreateSearch(*external_params);

  auto input = external_params->p_device->Allocate<int32_t>(1);
  input.CpuSpan()[0] = 1;
  input.CopyCpuToDevice();
  external_search->AppendTokens(input);

  auto sequence_lengths = external_search->GetSequenceLengths();
  sequence_lengths.CpuSpan()[0] = 5;
  sequence_lengths.CopyCpuToDevice();

  auto sampler = model->p_device_scoring_->CreateBatchedSampler(
      1, external_params->config.model.vocab_size);
  auto state = sampler->CreateState(1234);
  std::array<BatchedSamplerState*, 1> states{state.get()};
  std::array<BatchedSamplingParams, 1> sampling_params{
      BatchedSamplingParams{1, 0.0f, 1.0f}};

  auto scores = external_params->p_device->Allocate<float>(4);
  const std::array<float, 4> score_values{0.0f, 0.0f, 0.0f, 10.0f};
  std::copy(score_values.begin(), score_values.end(),
            scores.CpuSpan().begin());
  scores.CopyCpuToDevice();
  std::array<DeviceSpan<float>, 1> rows{scores};

  external_search->SaveStateForExternalSamplingTransaction();
  sampler->SaveStateForTransaction(states);
  auto next_tokens = sampler->Sample(
      rows, sampling_params, states, external_params->config.model.vocab_size);
  ASSERT_TRUE(external_search->BindNextTokensSlot(next_tokens));
  external_search->OnNextTokensSampled();
  next_tokens.CopyDeviceToCpu();
  external_search->CompleteGeneration();
  EXPECT_TRUE(external_search->IsDone());

  sampler->RestoreStateForTransaction();
  external_search->RestoreStateForTransaction();

  EXPECT_FALSE(external_search->IsDone());
  EXPECT_EQ(external_search->GetSequenceLength(), 1);
  EXPECT_EQ(external_search->GetSequenceLengths().CopyDeviceToCpu()[0], 5);
}

TEST_F(CudaSearchCheckpointTest, CommitTokenStopsAtFirstEosWithoutAppendingIt) {
  auto single_params = CreateGeneratorParams(*model);
  single_params->search.batch_size = 1;
  single_params->search.max_length = 8;
  auto single_search = CreateSearch(*single_params);
  auto input = single_params->p_device->Allocate<int32_t>(1);
  input.CpuSpan()[0] = 1;
  input.CopyCpuToDevice();
  single_search->AppendTokens(input);

  single_search->CommitToken(3);

  EXPECT_TRUE(single_search->IsDone());
  EXPECT_EQ(single_search->GetSequenceLength(), 1);
}

TEST_F(CudaSearchCheckpointTest, CommitTokenStopsAtMiddleEosWithoutAppendingIt) {
  auto single_params = CreateGeneratorParams(*model);
  single_params->search.batch_size = 1;
  single_params->search.max_length = 8;
  auto single_search = CreateSearch(*single_params);
  auto input = single_params->p_device->Allocate<int32_t>(1);
  input.CpuSpan()[0] = 1;
  input.CopyCpuToDevice();
  single_search->AppendTokens(input);

  single_search->CommitToken(2);
  ASSERT_FALSE(single_search->IsDone());
  ASSERT_EQ(single_search->GetSequenceLength(), 2);
  single_search->CommitToken(3);

  EXPECT_TRUE(single_search->IsDone());
  EXPECT_EQ(single_search->GetSequenceLength(), 2);
}

TEST_F(CudaSearchCheckpointTest, CommitTokenAppendsNonEosTokensUntilMaxLength) {
  auto single_params = CreateGeneratorParams(*model);
  single_params->search.batch_size = 1;
  single_params->search.max_length = 4;
  auto single_search = CreateSearch(*single_params);
  auto input = single_params->p_device->Allocate<int32_t>(1);
  input.CpuSpan()[0] = 1;
  input.CopyCpuToDevice();
  single_search->AppendTokens(input);

  single_search->CommitToken(2);
  EXPECT_EQ(single_search->GetNextTokens().CpuSpan()[0], 2);
  single_search->CommitToken(0);
  ASSERT_FALSE(single_search->IsDone());
  single_search->CommitToken(1);

  EXPECT_TRUE(single_search->IsDone());
  EXPECT_EQ(single_search->GetSequenceLength(), 4);
  EXPECT_EQ(single_search->GetNextTokens().CopyDeviceToCpu()[0], 1);
  const auto sequence = single_search->GetSequence(0).CopyDeviceToCpu();
  EXPECT_EQ(std::vector<int32_t>(sequence.begin(), sequence.begin() + 4),
            std::vector<int32_t>({1, 2, 0, 1}));
}

TEST_F(CudaSearchCheckpointTest, TracedBulkCommitLogsEveryAcceptedToken) {
  static std::string captured;
  captured.clear();
  const LogItems previous = g_log;
  g_log.enabled = true;
  g_log.append_next_tokens = true;
  SetLogCallback([](const char* text, size_t length) { captured.append(text, length); });

  auto single_params = CreateGeneratorParams(*model);
  single_params->search.batch_size = 1;
  single_params->search.max_length = 8;
  auto single_search = CreateSearch(*single_params);
  auto input = single_params->p_device->Allocate<int32_t>(1);
  input.CpuSpan()[0] = 1;
  input.CopyCpuToDevice();
  single_search->AppendTokens(input);
  const std::array<int32_t, 3> accepted{2, 0, 1};
  single_search->CommitTokens(accepted);

  SetLogCallback(nullptr);
  g_log = previous;

  std::vector<std::string> logged;
  std::istringstream lines{captured};
  for (std::string line; std::getline(lines, line);) {
    if (line.find("append_next_tokens") == std::string::npos) {
      continue;
    }
    std::istringstream words{line};
    std::string last;
    for (std::string word; words >> word;) {
      last = word;
    }
    logged.push_back(last);
  }
  EXPECT_EQ(logged, (std::vector<std::string>{"1", "2", "0", "1"}));
  EXPECT_EQ(single_search->GetSequenceLength(), 4);
  const auto sequence = single_search->GetSequence(0).CopyDeviceToCpu();
  EXPECT_EQ(std::vector<int32_t>(sequence.begin(), sequence.begin() + 4),
            std::vector<int32_t>({1, 2, 0, 1}));
}

TEST_F(CudaSearchCheckpointTest, RollbackRestoresDoneEosAndLengthState) {
  auto input = Tokens({1, 2});
  search->AppendTokens(input);
  auto sequence_lengths = search->GetSequenceLengths();
  sequence_lengths.CpuSpan()[0] = 5;
  sequence_lengths.CpuSpan()[1] = 7;
  sequence_lengths.CopyCpuToDevice();

  search->SaveStateForTransaction();
  SetLogits({0.0f, 10.0f, 0.0f, 0.0f,
             0.0f, 0.0f, 10.0f, 0.0f});
  search->SelectTop();
  EXPECT_EQ(search->GetSequenceLength(), 2);

  sequence_lengths.CpuSpan()[0] = 50;
  sequence_lengths.CpuSpan()[1] = 70;
  sequence_lengths.CopyCpuToDevice();
  SetLogits({0.0f, 0.0f, 0.0f, 10.0f,
             0.0f, 0.0f, 0.0f, 10.0f});
  search->SelectTop();
  EXPECT_TRUE(search->IsDone());

  search->RestoreStateForTransaction();
  EXPECT_FALSE(search->IsDone());
  EXPECT_EQ(search->GetSequenceLength(), 1);
  EXPECT_EQ(NextTokens(), std::vector<int32_t>({0, 0}));
  auto restored_sequence_lengths = search->GetSequenceLengths().CopyDeviceToCpu();
  EXPECT_EQ(restored_sequence_lengths[0], 5);
  EXPECT_EQ(restored_sequence_lengths[1], 7);

  SetLogits({0.0f, 0.0f, 0.0f, 10.0f,
             0.0f, 10.0f, 0.0f, 0.0f});
  search->SelectTop();
  EXPECT_FALSE(search->IsDone());
  EXPECT_EQ(search->GetSequenceLength(), 2);
  EXPECT_EQ(NextTokens(), std::vector<int32_t>({3, 1}));

  SetLogits({10.0f, 0.0f, 0.0f, 0.0f,
             0.0f, 0.0f, 0.0f, 10.0f});
  search->SelectTop();
  EXPECT_TRUE(search->IsDone());
  EXPECT_EQ(search->GetSequenceLength(), 2);
}

TEST_F(CudaSearchCheckpointTest, RepeatedCudaBeamAppendsPreservePrefix) {
  auto beam_params = CreateGeneratorParams(*model);
  beam_params->search.batch_size = 2;
  beam_params->search.num_beams = 2;
  beam_params->search.num_return_sequences = 2;
  beam_params->search.max_length = 6;
  auto beam_search = CreateSearch(*beam_params);

  auto alloc_cuda_tokens = [&](std::initializer_list<int32_t> values) {
    auto span = beam_params->p_device->Allocate<int32_t>(values.size());
    std::copy(values.begin(), values.end(), span.CpuSpan().begin());
    span.CopyCpuToDevice();
    return span;
  };

  auto first = alloc_cuda_tokens({1, 2, 0, 1});
  auto second = alloc_cuda_tokens({2, 0});
  beam_search->AppendTokens(first);
  beam_search->AppendTokens(second);
  ASSERT_EQ(beam_search->GetSequenceLength(), 3);
  EXPECT_EQ(beam_search->sequences_.GetDecoderPromptLength(), 3);

  for (int b = 0; b < 4; ++b) {
    const auto seq = beam_search->GetSequence(b).CopyDeviceToCpu();
    const std::vector<int32_t> expected = (b < 2) ? std::vector<int32_t>{1, 2, 2}
                                                  : std::vector<int32_t>{0, 1, 0};
    EXPECT_EQ(std::vector<int32_t>(seq.begin(), seq.begin() + 3), expected) << "beam=" << b;
  }

  auto overflow = alloc_cuda_tokens({1, 2, 1, 2, 1, 2, 1, 2});
  EXPECT_THROW(beam_search->AppendTokens(overflow), std::runtime_error);
}
#endif

}  // namespace
}  // namespace Generators
