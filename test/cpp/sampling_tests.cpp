// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>  // for memcmp
#include <filesystem>
#include <map>
#include <numeric>
#include <random>
#include <limits>
#include "span.h"
#define OGA_USE_SPAN 1
#include <ort_genai.h>
#include <gtest/gtest.h>

#include "test_utils.h"

// External global variable from main.cpp for custom model path
extern std::string g_custom_model_path;

TEST(SamplingTests, BatchedSamplingTopPCpu) {
  std::vector<int32_t> input_ids{0, 1, 2, 3};
  std::vector<int32_t> expected_output{1, 2, 3, 4};
  std::vector<float> logits_cpu = {0.1f, 0.6f, 0.1f, 0.1f, 0.1f,
                                   0.1f, 0.1f, 0.6f, 0.1f, 0.1f,
                                   0.1f, 0.1f, 0.1f, 0.6f, 0.1f,
                                   0.1f, 0.1f, 0.1f, 0.1f, 0.6f};

  auto config = OgaConfig::Create(MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  config->Overlay(R"({ "model": { "vocab_size" : 5, "eos_token_id" : 0 } })");

  auto model = OgaModel::Create(*config);
  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", 10);
  params->SetSearchOptionBool("do_sample", true);
  params->SetSearchOption("top_k", 1);
  params->SetSearchOption("top_p", 0.25f);
  params->SetSearchOption("batch_size", 4);

  auto generator = OgaGenerator::Create(*model, *params);
  auto logits_tensor = OgaTensor::Create(logits_cpu.data(), std::array<int64_t, 2>{4LL, 5LL});
  generator->SetLogits(*logits_tensor);

  // Verify outputs match expected outputs
  generator->GenerateNextToken();
  auto next_tokens = generator->GetNextTokens();
  EXPECT_TRUE(0 == std::memcmp(expected_output.data(), next_tokens.data(), expected_output.size() * sizeof(int32_t)));
}

TEST(SamplingTests, BatchedSamplingTopKCpu) {
  std::vector<int32_t> input_ids{0, 1, 2, 3};
  std::vector<float> logits_cpu{2.0f, 1.5f, 1.25f, 0.25f, 0.25f,
                                0.25f, 2.0f, 1.25f, 1.5f, 0.25f,
                                0.25f, 2.0f, 0.25f, 1.5f, 1.25f,
                                1.25f, 0.25f, 1.5f, 0.25f, 2.0f};

  auto config = OgaConfig::Create(MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  config->Overlay(R"({ "model": { "vocab_size" : 5, "eos_token_id" : 0 } })");

  int batch_size = 4;

  auto model = OgaModel::Create(*config);
  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", 10);
  params->SetSearchOptionBool("do_sample", true);
  params->SetSearchOption("top_k", 2);
  params->SetSearchOption("batch_size", batch_size);

  auto generator = OgaGenerator::Create(*model, *params);
  auto logits_tensor = OgaTensor::Create(logits_cpu.data(), std::array<int64_t, 2>{4LL, 5LL});
  generator->SetLogits(*logits_tensor);

  // Verify outputs match expected outputs
  generator->GenerateNextToken();
  auto next_tokens = generator->GetNextTokens();
  for (int b = 0; b < batch_size; b++) {
    auto next_token = next_tokens[b];
    auto next_token_score = logits_cpu[next_token + 5 /*vocab_size*/ * b];
    EXPECT_GT(next_token_score, 1.25f);
  }
}

// Beam search rejects vocabularies that are too small to supply
// 2*num_beams candidates.
TEST(SamplingTests, BeamSearchVocabSizeTooSmallThrowsCpu) {
  auto config = OgaConfig::Create(MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  config->Overlay(R"({ "model": { "vocab_size" : 1 } })");

  auto model = OgaModel::Create(*config);
  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", 10);
  params->SetSearchOption("num_beams", 2);

  try {
    OgaGenerator::Create(*model, *params);
    FAIL() << "Expected std::runtime_error for beam search with vocab_size < 2";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("vocab_size"), std::string::npos)
        << "Unexpected error message: " << e.what();
  }
}

// Whether a batch entry's beam search may stop depends only on that entry's own candidates.
// Entries 0 and 1 have flat, low-scoring logits. Entry 2 picks token 1 (p = 0.6) or EOS (p = 0.4)
// at every step, and its best hypothesis is the one that keeps going until max_length.
static void TestBatchedBeamSearchStopsPerEntry(OgaConfig& config) {
  constexpr int vocab_size = 1000;
  constexpr int batch_size = 3;
  constexpr int num_beams = 2;
  constexpr int eos_token_id = 5;
  config.Overlay(R"({ "model": { "eos_token_id" : 5 } })");

  auto model = OgaModel::Create(config);
  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", 8);
  params->SetSearchOption("batch_size", batch_size);
  params->SetSearchOption("num_beams", num_beams);
  params->SetSearchOption("length_penalty", 1.0f);
  params->SetSearchOptionBool("early_stopping", false);

  std::vector<float> logits(static_cast<size_t>(batch_size) * num_beams * vocab_size, 0.0f);
  for (int row = 0; row < batch_size * num_beams; row++) {
    auto row_logits = std::span<float>(logits).subspan(static_cast<size_t>(row) * vocab_size, vocab_size);
    if (row < 2 * num_beams) {
      row_logits[eos_token_id] = -50.0f;
    } else {
      std::fill(row_logits.begin(), row_logits.end(), -50.0f);
      row_logits[1] = std::log(0.6f);
      row_logits[eos_token_id] = std::log(0.4f);
    }
  }

  auto generator = OgaGenerator::Create(*model, *params);
  const std::vector<int32_t> input_ids{7, 7, 7, 7, 7, 7};
  generator->AppendTokens(input_ids);
  while (!generator->IsDone()) {
    std::ignore = generator->GetLogits();
    generator->SetLogits(*OgaTensor::Create(logits.data(), std::array<int64_t, 2>{batch_size * num_beams, vocab_size}));
    generator->GenerateNextToken();
  }

  const std::vector<int32_t> expected{7, 7, 1, 1, 1, 1, 1, 1};
  auto sequence = generator->GetSequence(2);
  EXPECT_EQ(std::vector<int32_t>(sequence.begin(), sequence.end()), expected);
}

TEST(SamplingTests, BatchedBeamSearchStopsPerEntryCpu) {
  auto config = OgaConfig::Create(MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  TestBatchedBeamSearchStopsPerEntry(*config);
}

// eos_token_id must stay within [0, vocab_size).
TEST(SamplingTests, EosTokenIdExceedsVocabSizeThrowsCpu) {
  auto config = OgaConfig::Create(MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  config->Overlay(R"({ "model": { "vocab_size" : 5, "eos_token_id" : 5 } })");

  auto model = OgaModel::Create(*config);
  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", 10);
  params->SetSearchOption("min_length", 5);

  try {
    OgaGenerator::Create(*model, *params);
    FAIL() << "Expected std::runtime_error for eos_token_id >= vocab_size";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("eos_token_id"), std::string::npos)
        << "Unexpected error message: " << e.what();
  }
}

TEST(SamplingTests, BatchedSamplingTopPAndKCpu) {
  std::vector<int32_t> input_ids{0, 1, 2, 3};
  std::vector<float> logits_cpu{2.0f, 1.5f, 1.25f, 0.25f, 0.25f,
                                0.25f, 2.0f, 1.25f, 1.5f, 0.25f,
                                0.25f, 2.0f, 0.25f, 1.5f, 1.25f,
                                1.25f, 0.25f, 1.5f, 0.25f, 2.0f};

  auto config = OgaConfig::Create(MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  config->Overlay(R"({ "model": { "vocab_size" : 5, "eos_token_id" : 0 } })");

  int batch_size = 4;

  auto model = OgaModel::Create(*config);
  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", 10);
  params->SetSearchOptionBool("do_sample", true);
  params->SetSearchOption("top_k", 2);
  params->SetSearchOption("top_p", 0.25f);
  params->SetSearchOption("batch_size", batch_size);

  auto generator = OgaGenerator::Create(*model, *params);
  auto logits_tensor = OgaTensor::Create(logits_cpu.data(), std::array<int64_t, 2>{batch_size, 5LL});
  generator->SetLogits(*logits_tensor);

  // Verify outputs match expected outputs
  generator->GenerateNextToken();
  auto next_tokens = generator->GetNextTokens();
  for (int b = 0; b < batch_size; b++) {
    auto next_token = next_tokens[b];
    auto next_token_score = logits_cpu[next_token + 5 /*vocab_size*/ * b];
    EXPECT_GT(next_token_score, 1.25f);
  }
}

void CreateRandomLogits(float* logits, int num_large, int vocab_size, int batch_size, std::mt19937& engine) {
  assert(num_large < vocab_size / 2);  // num_large should be much smaller than vocab_size
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);
  for (int b = 0; b < batch_size; b++) {
    for (int v = 0; v < vocab_size; v++) {
      logits[v + b * vocab_size] = dist(engine);
    }
  }

  // Randomly set num_large elements to be large
  std::uniform_int_distribution<> dist_large(0, vocab_size - 1);
  for (int b = 0; b < batch_size; b++) {
    for (int i = 0; i < num_large; i++) {
      float& value = logits[dist_large(engine) + b * vocab_size];
      if (value == 25.0f)
        i--;  // We hit the same number twice, so do it again to ensure num_large values are set to 25.0f
      else
        value = 25.0f;
    }
  }
}

TEST(SamplingTests, RandomizedSamplingTopPCpu) {
  int batch_size = 5;
  int vocab_size = 32000;
  std::vector<int32_t> input_ids{0, 1, 2, 3, 4};

  auto config = OgaConfig::Create(MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  config->Overlay(R"({ "model": { "vocab_size" : 32000 } })");

  auto model = OgaModel::Create(*config);
  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", 10);
  params->SetSearchOptionBool("do_sample", true);
  params->SetSearchOption("top_p", 0.95f);
  params->SetSearchOption("batch_size", batch_size);

  std::vector<float> logits_cpu(vocab_size * batch_size);
  std::random_device rd;
  std::mt19937 engine(rd());
  std::uniform_int_distribution<> dist(1, 25);
  int num_iter = 100;
  for (int i = 0; i < num_iter; i++) {
    auto generator = OgaGenerator::Create(*model, *params);
    int num_large = dist(engine);
    CreateRandomLogits(logits_cpu.data(), num_large, vocab_size, batch_size, engine);
    generator->SetLogits(*OgaTensor::Create(logits_cpu.data(), std::array<int64_t, 2>{batch_size, vocab_size}));

    generator->GenerateNextToken();
    auto next_tokens = generator->GetNextTokens();
    // Verify outputs match expected outputs
    for (int b = 0; b < batch_size; b++) {
      auto next_token = next_tokens[b];
      auto next_token_score = logits_cpu[next_token + vocab_size * b];
      EXPECT_GT(next_token_score, 1.0f);
    }
  }
}

void Softmax(std::span<float> scores, float temperature) {
  float max_score = -std::numeric_limits<float>::infinity();
  for (float score : scores) {
    if (score > max_score) {
      max_score = score;
    }
  }

  if (max_score == -std::numeric_limits<float>::infinity()) {
    // Handle case where all scores are -inf
    if (!scores.empty()) {
      std::fill(scores.begin(), scores.end(), 1.0f / scores.size());
    }
    return;
  }

  float exp_sum = 0.0f;
  for (float& score : scores) {
    score = std::exp((score - max_score) / temperature);
    exp_sum += score;
  }

  for (float& score : scores) {
    score /= exp_sum;
  }
}

/**
 * @brief Helper function to run a statistically-valid, batched sampling test.
 *
 * This function fixes the flaw in the original statistical test by ensuring each
 * item within a batch is an independent and identically distributed (i.i.d.) trial.
 * It achieves this by providing the *exact same* input logits to every item in the batch.
 *
 * The test aggregates the results over multiple iterations and verifies that the
 * observed token distribution matches the expected distribution within a tolerance.
 * This approach is implementation-agnostic and works for both CPU and CUDA backends.
 *
 * @param batch_size The number of sequences to process in parallel.
 * @param k The number of highest probability vocabulary tokens to keep for top-k-filtering.
 * @param p The cumulative probability threshold for nucleus sampling (top-p).
 * @param vocab_size The size of the vocabulary.
 * @param num_iter The number of sampling iterations to run for statistical significance.
 * @param temperature The value used to module the next token probabilities.
 * @param use_cuda Whether to use CUDA for model inference.
 */
void RunSamplingTest(int batch_size, int k, float p, int vocab_size, int num_iter, float temperature, bool use_cuda) {
  // --- 1. Setup Model and Generator Parameters ---
  auto config = OgaConfig::Create(MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  std::string overlay_json = R"({ "model": { "vocab_size" : )" + std::to_string(vocab_size) + R"(, "eos_token_id" : 0 } })";
  config->Overlay(overlay_json.c_str());

  if (use_cuda) {
    config->ClearProviders();
    config->AppendProvider("cuda");
  }

  auto model = OgaModel::Create(*config);
  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", 10);
  params->SetSearchOptionBool("do_sample", true);
  params->SetSearchOption("top_k", k);  // Always set; k=0 disables top-k, routing to SampleTopP
  if (p < 1.0f) {
    params->SetSearchOption("top_p", p);
  }
  params->SetSearchOption("temperature", temperature);
  params->SetSearchOption("batch_size", batch_size);

  // --- 2. Create Predictable, IDENTICAL Logits for the whole batch ---
  const int num_top_logits = (k > 0) ? k : vocab_size;
  std::vector<float> single_logits(vocab_size, 0.0f);
  std::vector<int32_t> top_indices(vocab_size);
  std::iota(top_indices.begin(), top_indices.end(), 0);

  // Shuffle the indices to place top logits at random positions in the vocabulary
  std::mt19937 shuffle_engine(12345);  // Use a fixed seed for deterministic shuffling
  std::shuffle(top_indices.begin(), top_indices.end(), shuffle_engine);

  // Assign descending scores to the first num_top_logits of the shuffled indices
  for (int j = 0; j < num_top_logits; j++) {
    single_logits[top_indices[j]] = static_cast<float>(num_top_logits - j);
  }
  // Keep only the indices that were assigned scores for the verification step
  top_indices.resize(num_top_logits);

  std::vector<float> logits_cpu(static_cast<size_t>(vocab_size) * batch_size);
  for (int b = 0; b < batch_size; b++) {
    std::copy(single_logits.begin(), single_logits.end(), logits_cpu.begin() + static_cast<ptrdiff_t>(b) * vocab_size);
  }

  // --- 3. Pre-compute the Expected Distribution ---
  std::vector<float> expected_distributions(num_top_logits);
  std::iota(expected_distributions.rbegin(), expected_distributions.rend(), 1.0f);  // Fills with {k, k-1, ..., 1}

  if (temperature != 1.0f) {
    for (float& logit : expected_distributions) {
      logit /= temperature;
    }
  }

  if (p < 1.0f) {
    std::vector<float> temp_probs = expected_distributions;
    Softmax(temp_probs, 1.0f);
    float cumulative_prob = 0.0f;
    for (int i = 0; i < num_top_logits; ++i) {
      cumulative_prob += temp_probs[i];
      if (cumulative_prob >= p) {
        for (int j = i + 1; j < num_top_logits; ++j) {
          expected_distributions[j] = -std::numeric_limits<float>::infinity();
        }
        break;
      }
    }
  }
  Softmax(expected_distributions, 1.0f);

  // --- 4. Run Generation Loop and Collect Statistics ---
  std::map<int32_t, int> token_counts;
  std::mt19937 engine(12345);  // Use a fixed seed for the test runner
  std::uniform_int_distribution<int> dist;
  std::array<int64_t, 2> shape = {static_cast<int64_t>(batch_size), static_cast<int64_t>(vocab_size)};

  for (int i = 0; i < num_iter; i++) {
    params->SetSearchOption("random_seed", static_cast<double>(dist(engine)));
    auto generator = OgaGenerator::Create(*model, *params);
    auto logits_tensor = OgaTensor::Create(logits_cpu.data(), shape);
    generator->SetLogits(*logits_tensor);
    generator->GenerateNextToken();
    auto next_tokens = generator->GetNextTokens();

    for (int b = 0; b < batch_size; b++) {
      token_counts[next_tokens[b]]++;
    }
  }

  // --- 5. Verify Observed Distribution vs. Expected ---
  const int total_samples = batch_size * num_iter;
  for (int i = 0; i < num_top_logits; ++i) {
    // top_indices now correctly maps the rank (i) to the shuffled token ID
    const int32_t token_id = top_indices[i];
    const double expected_prob = expected_distributions[i];
    const double actual_prob = static_cast<double>(token_counts[token_id]) / total_samples;

    if (expected_prob > 0) {
      EXPECT_NEAR(actual_prob, expected_prob, 0.015) << "Mismatch for token_id: " << token_id;
    } else {
      EXPECT_EQ(token_counts[token_id], 0) << "Token " << token_id << " was generated but should have been filtered.";
    }
  }
}

// UPDATE THE TEST CALLS to include the 'num_iter' parameter
TEST(SamplingTests, RandomizedSamplingTopKCpu) {
  RunSamplingTest(/*batch_size*/ 5, /*k*/ 5, /*p*/ 1.0f, /*vocab_size*/ 13, /*num_iter*/ 1000, /*temperature*/ 0.8f, /*use_cuda*/ false);
}

TEST(SamplingTests, RandomizedSamplingTopPAndKCpu) {
  RunSamplingTest(/*batch_size*/ 5, /*k*/ 7, /*p*/ 0.75f, /*vocab_size*/ 21, /*num_iter*/ 1000, /*temperature*/ 1.0f, /*use_cuda*/ false);
}

// Statistical distribution test for pure TopP (k=0) on CPU.
// This exercises the SampleTopP adaptive partial_sort path and verifies that the
// observed token distribution matches the expected nucleus-filtered distribution.
TEST(SamplingTests, RandomizedSamplingTopPOnlyCpu) {
  RunSamplingTest(/*batch_size*/ 5, /*k*/ 0, /*p*/ 0.95f, /*vocab_size*/ 21, /*num_iter*/ 1000, /*temperature*/ 1.0f, /*use_cuda*/ false);
}

// Tests SampleTopP with a flat (near-uniform) logit distribution.
// This is the edge case where the adaptive partial_sort must expand beyond the
// initial K=256 candidates to reach the nucleus. With a uniform distribution over
// vocab_size tokens, top_p=0.95 should require ~95% of the vocabulary.
// The test verifies that all tokens within the nucleus are sampled (none are
// incorrectly excluded due to premature cutoff).
TEST(SamplingTests, TopPFlatDistributionCpu) {
  const int vocab_size = 500;
  const int batch_size = 1;
  const float top_p = 0.95f;
  const int num_iter = 5000;

  auto config = OgaConfig::Create(MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  config->Overlay(R"({ "model": { "vocab_size" : 500 } })");

  auto model = OgaModel::Create(*config);

  // Create flat logits: all tokens have equal scores
  std::vector<float> logits_cpu(vocab_size * batch_size, 1.0f);
  std::array<int64_t, 2> shape = {static_cast<int64_t>(batch_size), static_cast<int64_t>(vocab_size)};

  std::map<int32_t, int> token_counts;
  std::mt19937 rng(42);
  std::uniform_int_distribution<int> seed_dist;

  for (int i = 0; i < num_iter; i++) {
    auto params = OgaGeneratorParams::Create(*model);
    params->SetSearchOption("max_length", 10);
    params->SetSearchOptionBool("do_sample", true);
    params->SetSearchOption("top_k", 0);
    params->SetSearchOption("top_p", top_p);
    params->SetSearchOption("batch_size", batch_size);
    params->SetSearchOption("random_seed", static_cast<double>(seed_dist(rng)));

    auto generator = OgaGenerator::Create(*model, *params);
    generator->SetLogits(*OgaTensor::Create(logits_cpu.data(), shape));
    generator->GenerateNextToken();
    auto next_tokens = generator->GetNextTokens();
    token_counts[next_tokens[0]]++;
  }

  // With a uniform distribution and top_p=0.95, we expect all 500 tokens to be
  // in the nucleus since each has probability 1/500 = 0.002 and we need 475+ tokens
  // to reach 95%. Verify that a large fraction of the vocabulary was actually sampled.
  int unique_tokens = static_cast<int>(token_counts.size());
  // With 5000 samples from a uniform distribution over 500 tokens, we should see
  // nearly all tokens. Allow for some statistical variation.
  EXPECT_GT(unique_tokens, vocab_size * 85 / 100)
      << "Expected most tokens to be sampled from a flat distribution, but only "
      << unique_tokens << " of " << vocab_size << " were observed.";
}

// Functional correctness test for ApplyRepetitionPenalty.
// Verifies that the repetition penalty actually modifies scores: tokens that
// appeared in the sequence should have suppressed probabilities relative to
// tokens that did not appear.
TEST(SamplingTests, RepetitionPenaltyCorrectnessCpu) {
  const int vocab_size = 1000;  // Must match tiny-random-gpt2-fp32 model's actual vocab
  const int batch_size = 1;
  const int num_iter = 500;

  auto config = OgaConfig::Create(MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  config->ClearProviders();
  auto model = OgaModel::Create(*config);

  // Logits: all tokens have equal score, so without penalty all are equally likely
  std::vector<float> logits_cpu(vocab_size * batch_size, 5.0f);
  std::array<int64_t, 2> shape = {static_cast<int64_t>(batch_size), static_cast<int64_t>(vocab_size)};

  // Pre-fill the sequence with tokens 0-9 so those get penalized
  std::vector<int32_t> prefill_tokens = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};

  std::map<int32_t, int> token_counts;
  std::mt19937 rng(123);
  std::uniform_int_distribution<int> seed_dist;

  for (int i = 0; i < num_iter; i++) {
    auto params = OgaGeneratorParams::Create(*model);
    params->SetSearchOption("max_length", 25);
    params->SetSearchOptionBool("do_sample", true);
    params->SetSearchOption("top_k", vocab_size);
    params->SetSearchOption("batch_size", batch_size);
    params->SetSearchOption("repetition_penalty", 2.0);
    params->SetSearchOption("random_seed", static_cast<double>(seed_dist(rng)));

    auto generator = OgaGenerator::Create(*model, *params);
    generator->AppendTokens(prefill_tokens.data(), static_cast<int>(prefill_tokens.size()));

    generator->SetLogits(*OgaTensor::Create(logits_cpu.data(), shape));
    generator->GenerateNextToken();
    auto next_tokens = generator->GetNextTokens();
    token_counts[next_tokens[0]]++;
  }

  // With penalty=2.0, tokens 0-9 (which appeared in the sequence) should have
  // their scores divided by 2.0 (since scores are positive: 5.0 -> 2.5),
  // while tokens 10-999 keep score 5.0. Compare per-token average frequency
  // to detect actual penalty effect vs. mere count imbalance (990 vs 10 tokens).
  int penalized_count = 0;    // tokens 0-9 (10 tokens)
  int unpenalized_count = 0;  // tokens 10-999 (990 tokens)
  for (auto& [token, count] : token_counts) {
    if (token < 10)
      penalized_count += count;
    else
      unpenalized_count += count;
  }

  // Compare per-token average: unpenalized_avg vs penalized_avg.
  // Without penalty, both groups have equal logits so per-token avg would be similar.
  // With penalty=2.0 on positive scores (5.0 -> 2.5), exp(5)/exp(2.5) ≈ 12x ratio.
  // Use a conservative 3x threshold that clearly separates "penalty working" from "no penalty".
  double penalized_avg = static_cast<double>(penalized_count) / 10.0;       // 10 penalized tokens
  double unpenalized_avg = static_cast<double>(unpenalized_count) / 990.0;  // 990 unpenalized tokens
  EXPECT_GT(unpenalized_avg, penalized_avg * 3.0)
      << "Repetition penalty doesn't appear to suppress repeated tokens. "
      << "Penalized per-token avg=" << penalized_avg
      << " Unpenalized per-token avg=" << unpenalized_avg;
}

TEST(SamplingTests, TopKExceedingVocabSizeIsRejected) {
  auto config = OgaConfig::Create(MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  config->ClearProviders();
  auto model = OgaModel::Create(*config);

  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", 25);
  params->SetSearchOptionBool("do_sample", true);
  params->SetSearchOption("top_k", 5000);  // vocab_size is 1000

  EXPECT_THROW(OgaGenerator::Create(*model, *params), std::runtime_error);
}

// Functional correctness test for ApplyNoRepeatNgram.
// Greedy decoding is forced toward a token that would repeat an n-gram already
// present in the sequence. With no_repeat_ngram_size=3 that token must be banned
// so the next-best allowed token is chosen instead.
TEST(SamplingTests, NoRepeatNgramCorrectnessCpu) {
  const int vocab_size = 1000;  // Must match tiny-random-gpt2-fp32 model's actual vocab
  const int batch_size = 1;

  auto config = OgaConfig::Create(MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  config->ClearProviders();
  auto model = OgaModel::Create(*config);

  std::array<int64_t, 2> shape = {static_cast<int64_t>(batch_size), static_cast<int64_t>(vocab_size)};
  std::vector<float> logits_cpu(vocab_size * batch_size, 5.0f);
  logits_cpu[7] = 10.0f;  // highest score; would complete the repeated 3-gram (5, 6, 7)
  logits_cpu[42] = 8.0f;  // best score among allowed tokens

  // Sequence already contains the 3-gram (5, 6, 7) and currently ends with the
  // prefix (5, 6), so token 7 would repeat that 3-gram.
  std::vector<int32_t> prefill_tokens = {5, 6, 7, 8, 5, 6};

  auto first_token = [&](int ngram_size) -> int32_t {
    auto params = OgaGeneratorParams::Create(*model);
    params->SetSearchOption("max_length", 32);
    params->SetSearchOptionBool("do_sample", false);  // greedy
    params->SetSearchOption("batch_size", batch_size);
    params->SetSearchOption("repetition_penalty", 1.0);  // isolate the n-gram effect
    params->SetSearchOption("no_repeat_ngram_size", static_cast<double>(ngram_size));

    auto generator = OgaGenerator::Create(*model, *params);
    generator->AppendTokens(prefill_tokens.data(), static_cast<int>(prefill_tokens.size()));
    generator->SetLogits(*OgaTensor::Create(logits_cpu.data(), shape));
    generator->GenerateNextToken();
    return generator->GetNextTokens()[0];
  };

  // Baseline: without n-gram blocking, greedy picks the highest-scoring token (7).
  EXPECT_EQ(first_token(0), 7)
      << "Greedy should pick the highest-scoring token when n-gram blocking is off.";

  // With no_repeat_ngram_size=3, token 7 would repeat the 3-gram (5, 6, 7) and
  // must be banned, so greedy falls back to the next-best allowed token (42).
  EXPECT_EQ(first_token(3), 42)
      << "Token 7 should be banned (repeats 3-gram 5,6,7); expected fallback to token 42.";

  // Also verify prefill chunking across multiple AppendTokens calls before
  // GenerateNextToken accumulates the full decoder prompt length.
  {
    auto params = OgaGeneratorParams::Create(*model);
    params->SetSearchOption("max_length", 32);
    params->SetSearchOptionBool("do_sample", false);
    params->SetSearchOption("batch_size", batch_size);
    params->SetSearchOption("repetition_penalty", 1.0);
    params->SetSearchOption("no_repeat_ngram_size", 3.0);

    auto generator = OgaGenerator::Create(*model, *params);
    const std::array<int32_t, 3> chunk1{5, 6, 7};
    const std::array<int32_t, 3> chunk2{8, 5, 6};
    generator->AppendTokens(chunk1.data(), chunk1.size());
    generator->AppendTokens(chunk2.data(), chunk2.size());
    generator->SetLogits(*OgaTensor::Create(logits_cpu.data(), shape));
    generator->GenerateNextToken();
    EXPECT_EQ(generator->GetNextTokens()[0], 42);
  }
}

// For encoder-decoder models (e.g. marian-ssru), the initial AppendTokens /
// AppendTokenSequences call supplies the encoder's source prompt tokens, while
// subsequent appends and generated tokens belong to the decoder sequence.
// ApplyNoRepeatNgram must scan only the decoder sequence and must not ban
// n-grams that appeared in the encoder prompt.
TEST(SamplingTests, NoRepeatNgramEncoderDecoderIgnoresPromptTokensCpu) {
  auto model = OgaModel::Create(MODEL_PATH "marian-batch-values");
  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", 16);
  params->SetSearchOptionBool("do_sample", false);
  params->SetSearchOption("batch_size", 2);
  params->SetSearchOption("repetition_penalty", 1.0);
  params->SetSearchOption("no_repeat_ngram_size", 2.0);

  // In marian-batch-values, the decoder always scores token 3 highest for a
  // 2-token prompt row. Putting {3, 3} in the encoder prompt creates the
  // 2-gram (3, 3) in the encoder input.
  const std::array<int32_t, 1> first{5};
  const std::array<int32_t, 2> second{3, 3};
  auto sequences = OgaSequences::Create();
  sequences->Append(first.data(), first.size());
  sequences->Append(second.data(), second.size());

  auto generator = OgaGenerator::Create(*model, *params);
  generator->AppendTokenSequences(*sequences);
  const size_t generated_start = generator->TokenCount();
  ASSERT_EQ(generated_start, 2U);

  // Step 1: first generated decoder token for row 1 is 3.
  generator->GenerateNextToken();
  ASSERT_EQ(generator->GetSequenceCount(1), generated_start + 1);
  EXPECT_EQ(generator->GetSequenceData(1)[generated_start], 3);

  // Step 2: decoder output so far is [3] (length 1 < ngram_size 2), so token 3
  // must NOT be banned by the encoder prompt's (3, 3).
  generator->GenerateNextToken();
  ASSERT_EQ(generator->GetSequenceCount(1), generated_start + 2);
  EXPECT_EQ(generator->GetSequenceData(1)[generated_start + 1], 3);

  // Step 3: decoder output is now [3, 3], so repeating (3, 3) in the decoder
  // output IS banned by no_repeat_ngram_size=2 and selects the next-highest
  // token (0 / EOS) instead of 3.
  generator->GenerateNextToken();
  EXPECT_NE(generator->GetNextTokens()[1], 3);
  EXPECT_EQ(generator->GetNextTokens()[1], 0);

  auto dynamic_model = OgaModel::Create(MODEL_PATH "marian-cache/dynamic");
  auto single_params = OgaGeneratorParams::Create(*dynamic_model);
  single_params->SetSearchOption("max_length", 16);
  single_params->SetSearchOptionBool("do_sample", false);
  single_params->SetSearchOption("batch_size", 1);
  single_params->SetSearchOption("repetition_penalty", 1.0);
  single_params->SetSearchOption("no_repeat_ngram_size", 2.0);

  const int vocab_size = 128;
  std::array<int64_t, 2> logits_shape{1, vocab_size};
  std::vector<float> logits_cpu(vocab_size, 1.0f);
  logits_cpu[3] = 10.0f;
  logits_cpu[42] = 8.0f;

  // RewindToLength is unsupported on marian-ssru and must fail closed without
  // truncating sequence history.
  {
    auto rewind_generator = OgaGenerator::Create(*dynamic_model, *single_params);
    rewind_generator->AppendTokens(second.data(), second.size());
    EXPECT_THROW(rewind_generator->RewindTo(1), std::runtime_error);
    EXPECT_EQ(rewind_generator->TokenCount(), 2U);
  }

  // Subsequent AppendTokens after generation starts (decoder continuation)
  // preserves the initial source boundary rather than resetting it and erasing
  // prior decoder n-gram history.
  {
    auto single_generator = OgaGenerator::Create(*dynamic_model, *single_params);
    single_generator->AppendTokens(second.data(), second.size());
    ASSERT_EQ(single_generator->TokenCount(), 2U);

    single_generator->SetLogits(*OgaTensor::Create(logits_cpu.data(), logits_shape));
    single_generator->GenerateNextToken();
    EXPECT_EQ(single_generator->GetNextTokens()[0], 3);
    const std::array<int32_t, 1> continuation{3};
    single_generator->AppendTokens(continuation.data(), continuation.size());
    single_generator->SetLogits(*OgaTensor::Create(logits_cpu.data(), logits_shape));
    single_generator->GenerateNextToken();
    EXPECT_EQ(single_generator->GetNextTokens()[0], 42);
  }

  // Before-first-sample decoder prefix appends: subsequent AppendTokens calls
  // feed the decoder and remain part of GetDecoderSequence() for ApplyNoRepeatNgram.
  {
    auto prefix_generator = OgaGenerator::Create(*dynamic_model, *single_params);
    const std::array<int32_t, 2> clean_source{5, 6};
    const std::array<int32_t, 1> decoder_prefix{3};
    prefix_generator->AppendTokens(clean_source.data(), clean_source.size());
    prefix_generator->AppendTokens(decoder_prefix.data(), decoder_prefix.size());
    prefix_generator->AppendTokens(decoder_prefix.data(), decoder_prefix.size());
    prefix_generator->SetLogits(*OgaTensor::Create(logits_cpu.data(), logits_shape));
    prefix_generator->GenerateNextToken();
    EXPECT_EQ(prefix_generator->GetNextTokens()[0], 42);
  }

  // Beam search on Marian also ignores encoder source n-grams while banning
  // repeated generated decoder n-grams.
  {
    auto uncached_model = OgaModel::Create(MODEL_PATH "marian-cache/uncached");
    auto beam_params = OgaGeneratorParams::Create(*uncached_model);
    beam_params->SetSearchOption("max_length", 16);
    beam_params->SetSearchOptionBool("do_sample", false);
    beam_params->SetSearchOption("batch_size", 1);
    beam_params->SetSearchOption("num_beams", 2);
    beam_params->SetSearchOption("num_return_sequences", 2);
    beam_params->SetSearchOption("repetition_penalty", 1.0);
    beam_params->SetSearchOption("no_repeat_ngram_size", 2.0);

    std::array<int64_t, 2> beam_logits_shape{2, vocab_size};
    std::vector<float> beam_logits(2 * vocab_size, -100.0f);
    beam_logits[3] = 0.0f;
    beam_logits[42] = -1.0f;
    beam_logits[vocab_size + 3] = 0.0f;
    beam_logits[vocab_size + 43] = -1.0f;

    auto beam_generator = OgaGenerator::Create(*uncached_model, *beam_params);
    beam_generator->AppendTokens(second.data(), second.size());
    beam_generator->SetLogits(*OgaTensor::Create(beam_logits.data(), beam_logits_shape));
    beam_generator->GenerateNextToken();
    EXPECT_EQ(beam_generator->GetNextTokens()[0], 3);

    // Step 2: decoder output is [3] (length 1 < 2), so encoder's (3, 3) does not ban token 3.
    std::ignore = beam_generator->GetLogits();
    beam_generator->SetLogits(*OgaTensor::Create(beam_logits.data(), beam_logits_shape));
    beam_generator->GenerateNextToken();
    EXPECT_EQ(beam_generator->GetNextTokens()[0], 3);

    // Step 3: decoder output on beam 0 is [3, 3], so token 3 is banned on beam 0.
    std::ignore = beam_generator->GetLogits();
    beam_generator->SetLogits(*OgaTensor::Create(beam_logits.data(), beam_logits_shape));
    beam_generator->GenerateNextToken();
    EXPECT_NE(beam_generator->GetNextTokens()[0], 3);
  }
}

#if USE_CUDA
TEST(SamplingTests, BatchedBeamSearchStopsPerEntryCuda) {
  auto config = OgaConfig::Create(MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32-cuda");
  config->ClearProviders();
  config->AppendProvider("cuda");
  TestBatchedBeamSearchStopsPerEntry(*config);
}

TEST(SamplingTests, BatchedSamplingTopPCuda) {
  std::vector<int32_t> input_ids{0, 1, 2, 3};
  std::vector<int32_t> expected_output{1, 2, 3, 4};
  std::vector<float> logits_cpu = {0.1f, 0.6f, 0.1f, 0.1f, 0.1f,
                                   0.1f, 0.1f, 0.6f, 0.1f, 0.1f,
                                   0.1f, 0.1f, 0.1f, 0.6f, 0.1f,
                                   0.1f, 0.1f, 0.1f, 0.1f, 0.6f};
  int batch_size = 4;
  int vocab_size = 5;

  auto config = OgaConfig::Create(MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  config->Overlay(R"({ "model": { "vocab_size" : 5, "eos_token_id" : 0 } })");
  config->ClearProviders();
  config->AppendProvider("cuda");
  auto model = OgaModel::Create(*config);

  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", 10);
  params->SetSearchOptionBool("do_sample", true);
  params->SetSearchOption("top_k", 1);
  params->SetSearchOption("top_p", 0.25f);
  params->SetSearchOption("batch_size", batch_size);

  auto generator = OgaGenerator::Create(*model, *params);
  generator->SetLogits(*OgaTensor::Create(logits_cpu.data(), std::array<int64_t, 2>{batch_size, vocab_size}));

  // Verify outputs match expected outputs
  generator->GenerateNextToken();
  auto next_tokens = generator->GetNextTokens();
  EXPECT_TRUE(0 == std::memcmp(expected_output.data(), next_tokens.data(), expected_output.size() * sizeof(int32_t)));
}

TEST(SamplingTests, BatchedSamplingTopKCuda) {
  std::vector<float> logits_cpu{2.0f, 1.5f, 1.25f, 0.25f, 0.25f,
                                0.25f, 2.0f, 1.25f, 1.5f, 0.25f,
                                0.25f, 2.0f, 0.25f, 1.5f, 1.25f,
                                1.25f, 0.25f, 1.5f, 0.25f, 2.0f};
  int batch_size = 4;
  int vocab_size = 5;

  auto config = OgaConfig::Create(MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  config->Overlay(R"({ "model": { "vocab_size" : 5, "eos_token_id" : 0 } })");
  config->ClearProviders();
  config->AppendProvider("cuda");
  auto model = OgaModel::Create(*config);

  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", 10);
  params->SetSearchOptionBool("do_sample", true);
  params->SetSearchOption("top_k", 2);
  params->SetSearchOption("batch_size", batch_size);

  auto generator = OgaGenerator::Create(*model, *params);
  generator->SetLogits(*OgaTensor::Create(logits_cpu.data(), std::array<int64_t, 2>{batch_size, vocab_size}));

  // Verify outputs match expected outputs
  generator->GenerateNextToken();
  auto next_tokens = generator->GetNextTokens();
  for (int b = 0; b < batch_size; b++) {
    auto next_token = next_tokens[b];
    auto next_token_score = logits_cpu[next_token + vocab_size * b];
    EXPECT_GT(next_token_score, 1.25f);
  }
}

TEST(SamplingTests, BatchedSamplingTopPAndKCuda) {
  std::vector<float> logits_cpu{2.0f, 1.5f, 1.25f, 0.25f, 0.25f,
                                0.25f, 2.0f, 1.25f, 1.5f, 0.25f,
                                0.25f, 2.0f, 0.25f, 1.5f, 1.25f,
                                1.25f, 0.25f, 1.5f, 0.25f, 2.0f};
  int batch_size = 4;
  int vocab_size = 5;

  auto config = OgaConfig::Create(MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  config->Overlay(R"({ "model": { "vocab_size" : 5, "eos_token_id" : 0 } })");
  config->ClearProviders();
  config->AppendProvider("cuda");
  auto model = OgaModel::Create(*config);

  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", 10);
  params->SetSearchOptionBool("do_sample", true);
  params->SetSearchOption("top_k", 2);
  params->SetSearchOption("top_p", 0.25f);
  params->SetSearchOption("batch_size", batch_size);

  auto generator = OgaGenerator::Create(*model, *params);
  generator->SetLogits(*OgaTensor::Create(logits_cpu.data(), std::array<int64_t, 2>{batch_size, vocab_size}));

  // Verify outputs match expected outputs
  generator->GenerateNextToken();
  auto next_tokens = generator->GetNextTokens();
  for (int b = 0; b < batch_size; b++) {
    auto next_token = next_tokens[b];
    auto next_token_score = logits_cpu[next_token + vocab_size * b];
    EXPECT_GT(next_token_score, 1.25f);
  }
}

TEST(SamplingTests, RandomizedSamplingTopPCuda) {
  RunSamplingTest(/*batch_size*/ 5, /*k*/ 0, /*p*/ 0.95f, /*vocab_size*/ 21, /*num_iter*/ 5000, /*temperature*/ 1.0f, /*use_cuda*/ true);
}

TEST(SamplingTests, RandomizedSamplingTopKCuda) {
  RunSamplingTest(/*batch_size*/ 5, /*k*/ 5, /*p*/ 1.0f, /*vocab_size*/ 17, /*num_iter*/ 5000, /*temperature*/ 1.0f, /*use_cuda*/ true);
}

TEST(SamplingTests, RandomizedSamplingTopPAndKCuda) {
  RunSamplingTest(/*batch_size*/ 5, /*k*/ 7, /*p*/ 0.75f, /*vocab_size*/ 21, /*num_iter*/ 5000, /*temperature*/ 0.8f, /*use_cuda*/ true);
}

TEST(SamplingTests, RandomizedSamplingSelectTopCuda) {
  int batch_size = 5;
  int vocab_size = 32000;

  auto config = OgaConfig::Create(MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  config->Overlay(R"({ "model": { "vocab_size" : 32000 } })");
  config->ClearProviders();
  config->AppendProvider("cuda");
  auto model = OgaModel::Create(*config);

  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", 10);
  params->SetSearchOptionBool("do_sample", false);
  params->SetSearchOption("batch_size", batch_size);

  std::vector<float> logits_cpu(vocab_size * batch_size);
  std::random_device rd;
  std::mt19937 engine(rd());
  std::uniform_int_distribution<> dist(1, 25);
  int num_iter = 100;
  for (int i = 0; i < num_iter; i++) {
    int num_large = dist(engine);
    CreateRandomLogits(logits_cpu.data(), num_large, vocab_size, batch_size, engine);

    auto generator = OgaGenerator::Create(*model, *params);
    generator->SetLogits(*OgaTensor::Create(logits_cpu.data(), std::array<int64_t, 2>{batch_size, vocab_size}));
    generator->GenerateNextToken();
    auto next_tokens = generator->GetNextTokens();

    // Verify outputs match expected outputs
    for (int b = 0; b < batch_size; b++) {
      float max_score = *std::max_element(logits_cpu.begin() + vocab_size * b, logits_cpu.begin() + vocab_size * (b + 1));
      auto next_token = next_tokens[b];
      auto next_token_score = logits_cpu[next_token + vocab_size * b];
      EXPECT_EQ(next_token_score, max_score);
    }
  }
}

TEST(SamplingTests, RandomizedSamplingSelectTopCuda_BatchSize1_LargeVocabSize) {
  // This combination of `batch_size` + `vocab_size` + `top_k` will use the Sort + TopK
  // algorithm to optimally use the hardware.
  int batch_size = 1;
  int vocab_size = 100001;
  int top_k = 25;

  auto config = OgaConfig::Create(MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  config->Overlay(R"({ "model": { "vocab_size" : 100001 } })");
  config->ClearProviders();
  config->AppendProvider("cuda");

  auto model = OgaModel::Create(*config);
  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", 10);
  params->SetSearchOptionBool("do_sample", true);
  params->SetSearchOption("top_k", top_k);
  params->SetSearchOption("batch_size", batch_size);

  std::vector<float> logits_cpu(batch_size * vocab_size);
  std::random_device rd;
  std::mt19937 engine(rd());
  std::uniform_int_distribution<> dist(top_k, 25);
  int num_iter = 5000;
  for (int i = 0; i < num_iter; i++) {
    int num_large = dist(engine);
    CreateRandomLogits(logits_cpu.data(), num_large, vocab_size, batch_size, engine);

    auto generator = OgaGenerator::Create(*model, *params);
    generator->SetLogits(*OgaTensor::Create(logits_cpu.data(), std::array<int64_t, 2>{batch_size, vocab_size}));
    generator->GenerateNextToken();
    auto next_tokens = generator->GetNextTokens();

    // Verify outputs match expected outputs
    for (int b = 0; b < batch_size; b++) {
      // Generated next token
      auto next_token = next_tokens[b];

      // Our top_k sorted tokens (the generated token has to be one from these)
      std::vector<size_t> indices(logits_cpu.size());
      std::iota(indices.begin(), indices.end(), 0);
      std::partial_sort(
          indices.begin(), indices.begin() + top_k, indices.end(),
          [&](size_t A, size_t B) { return logits_cpu[A] > logits_cpu[B]; });

      // Next token has to be in the list of the above top_k indices
      bool found = false;
      for (int k = 0; k < top_k; ++k) {
        if (indices[k] == next_token) {
          found = true;
          break;
        }
      }

      EXPECT_TRUE(found);
    }
  }
}
#endif

// Helper function for common NvTensorRT test setup
struct NvTensorRtRtxTestSetup {
  std::unique_ptr<OgaModel> model;
  std::unique_ptr<OgaGeneratorParams> params;
  bool is_available;

  static NvTensorRtRtxTestSetup Create(int vocab_size, int batch_size, int max_length = 10) {
    NvTensorRtRtxTestSetup setup;

    // Use custom path if provided, otherwise use default
    std::string nvtrt_path = MODEL_PATH "hf-internal-testing/phi3-fp16-nvtrt";
    std::string resolved_path = g_custom_model_path.empty() ? nvtrt_path : g_custom_model_path;

    // Check if model is available
    if (!std::filesystem::exists(resolved_path)) {
      setup.is_available = false;
      return setup;
    }

    setup.is_available = true;

    // Create config with vocab_size overlay
    auto config = OgaConfig::Create(resolved_path.c_str());
    std::string overlay = R"({ "model": { "vocab_size" : )" + std::to_string(vocab_size) + R"(, "eos_token_id" : 0 } })";
    config->Overlay(overlay.c_str());
    config->ClearProviders();
    config->AppendProvider("NvTensorRtRtx");

    // Create model and params with common settings
    setup.model = OgaModel::Create(*config);
    setup.params = OgaGeneratorParams::Create(*setup.model);
    setup.params->SetSearchOption("max_length", max_length);
    setup.params->SetSearchOptionBool("do_sample", true);
    setup.params->SetSearchOption("batch_size", batch_size);

    return setup;
  }
};

TEST(SamplingTests, BatchedSamplingTopPNvTensorRtRtx) {
  int batch_size = 4;
  int vocab_size = 5;
  auto setup = NvTensorRtRtxTestSetup::Create(vocab_size, batch_size);
  if (!setup.is_available) {
    GTEST_SKIP() << "NvTensorRT model not available";
  }

  std::vector<int32_t> expected_output{1, 2, 3, 4};
  std::vector<float> logits_cpu = {0.1f, 0.6f, 0.1f, 0.1f, 0.1f,
                                   0.1f, 0.1f, 0.6f, 0.1f, 0.1f,
                                   0.1f, 0.1f, 0.1f, 0.6f, 0.1f,
                                   0.1f, 0.1f, 0.1f, 0.1f, 0.6f};

  setup.params->SetSearchOption("top_p", 0.25f);
  // top_k defaults to 50, which exceeds this test's overlaid vocab_size and is rejected as an
  // invalid request. k=0 disables top-k, routing to SampleTopP.
  setup.params->SetSearchOption("top_k", 0);

  auto generator = OgaGenerator::Create(*setup.model, *setup.params);
  generator->SetLogits(*OgaTensor::Create(logits_cpu.data(), std::array<int64_t, 2>{batch_size, vocab_size}));

  // Verify outputs match expected outputs
  generator->GenerateNextToken();
  auto next_tokens = generator->GetNextTokens();
  EXPECT_TRUE(0 == std::memcmp(expected_output.data(), next_tokens.data(), expected_output.size() * sizeof(int32_t)));
}

TEST(SamplingTests, BatchedSamplingTopKNvTensorRtRtx) {
  int batch_size = 4;
  int vocab_size = 5;
  auto setup = NvTensorRtRtxTestSetup::Create(vocab_size, batch_size);
  if (!setup.is_available) {
    GTEST_SKIP() << "NvTensorRT model not available";
  }

  std::vector<float> logits_cpu{2.0f, 1.5f, 1.25f, 0.25f, 0.25f,
                                0.25f, 2.0f, 1.25f, 1.5f, 0.25f,
                                0.25f, 2.0f, 0.25f, 1.5f, 1.25f,
                                1.25f, 0.25f, 1.5f, 0.25f, 2.0f};

  setup.params->SetSearchOption("top_k", 2);

  auto generator = OgaGenerator::Create(*setup.model, *setup.params);
  generator->SetLogits(*OgaTensor::Create(logits_cpu.data(), std::array<int64_t, 2>{batch_size, vocab_size}));

  // Verify outputs match expected outputs
  generator->GenerateNextToken();
  auto next_tokens = generator->GetNextTokens();
  for (int b = 0; b < batch_size; b++) {
    auto next_token = next_tokens[b];
    auto next_token_score = logits_cpu[next_token + vocab_size * b];
    EXPECT_GT(next_token_score, 1.25f);
  }
}

TEST(SamplingTests, BatchedSamplingTopPAndKNvTensorRtRtx) {
  int batch_size = 4;
  int vocab_size = 5;
  auto setup = NvTensorRtRtxTestSetup::Create(vocab_size, batch_size);
  if (!setup.is_available) {
    GTEST_SKIP() << "NvTensorRT model not available";
  }

  std::vector<float> logits_cpu{2.0f, 1.5f, 1.25f, 0.25f, 0.25f,
                                0.25f, 2.0f, 1.25f, 1.5f, 0.25f,
                                0.25f, 2.0f, 0.25f, 1.5f, 1.25f,
                                1.25f, 0.25f, 1.5f, 0.25f, 2.0f};

  setup.params->SetSearchOption("top_k", 2);
  setup.params->SetSearchOption("top_p", 0.25f);

  auto generator = OgaGenerator::Create(*setup.model, *setup.params);
  generator->SetLogits(*OgaTensor::Create(logits_cpu.data(), std::array<int64_t, 2>{batch_size, vocab_size}));

  // Verify outputs match expected outputs
  generator->GenerateNextToken();
  auto next_tokens = generator->GetNextTokens();
  for (int b = 0; b < batch_size; b++) {
    auto next_token = next_tokens[b];
    auto next_token_score = logits_cpu[next_token + vocab_size * b];
    EXPECT_GT(next_token_score, 1.25f);
  }
}

TEST(SamplingTests, RandomizedSamplingTopPNvTensorRtRtx) {
  const int batch_size = 5;
  const int vocab_size = 21;
  const float p = 0.95f;

  auto setup = NvTensorRtRtxTestSetup::Create(vocab_size, batch_size);
  if (!setup.is_available) {
    GTEST_SKIP() << "NvTensorRT model not available";
  }

  setup.params->SetSearchOption("top_p", p);
  // top_k defaults to 50, which exceeds this test's overlaid vocab_size and is rejected as an
  // invalid request. k=0 disables top-k, routing to SampleTopP.
  setup.params->SetSearchOption("top_k", 0);

  std::random_device rd;
  std::mt19937 engine(rd());
  std::vector<int> indices(vocab_size);
  const int n = 11;  // Number of elements to be set to large values
  const int num_iter = 5000;
  std::map<float, int> logit_to_count;

  // Run test
  for (int i = 0; i < num_iter; i++) {
    std::vector<float> logits_cpu(vocab_size * batch_size);
    // Shuffle integers 1 to n randomly into cpu_span
    for (int b = 0; b < batch_size; b++) {
      std::iota(indices.begin(), indices.end(), 0);
      std::shuffle(indices.begin(), indices.end(), engine);
      for (int j = 0; j < n; j++)
        logits_cpu[indices[j] + vocab_size * b] = float(n - j);
    }

    auto generator = OgaGenerator::Create(*setup.model, *setup.params);
    generator->SetLogits(*OgaTensor::Create(logits_cpu.data(), std::array<int64_t, 2>{batch_size, vocab_size}));
    generator->GenerateNextToken();
    auto next_tokens = generator->GetNextTokens();

    // Verify outputs match expected outputs
    for (int b = 0; b < batch_size; b++) {
      auto next_token = next_tokens[b];
      auto next_token_score = logits_cpu[next_token + vocab_size * b];
      logit_to_count[next_token_score]++;
      EXPECT_GT(next_token_score, 0.0f);
    }
  }

  // Calculate expected distribution of tokens
  std::vector<float> expected_distributions(vocab_size);
  for (int i = 0; i < vocab_size; i++) {
    if (i < n) {
      expected_distributions[i] = float(i + 1);
    } else {
      expected_distributions[i] = 0.0f;
    }
  }
  Softmax(expected_distributions, 1.0f);
  bool first_greater_than_p = true;
  float sum = 0.0;
  for (int i = n - 1; i >= 0; i--) {
    sum += expected_distributions[i];
    if (sum <= p) {
      expected_distributions[i] *= 1.0f / p;
    } else if (first_greater_than_p) {
      float accumulated = (sum - expected_distributions[i]) / p;
      expected_distributions[i] = 1.0f - accumulated;
      first_greater_than_p = false;
    } else {
      expected_distributions[i] = 0.0;
    }
  }
  for (int i = n; i < vocab_size; i++) {
    expected_distributions[i] = 0.0f;
  }
  const int total_count = batch_size * num_iter;
  // Check that the distribution of tokens generated by the model is close to the expected distribution
  for (auto& [logit, count] : logit_to_count) {
    const float expected_distribution = expected_distributions[int(logit) - 1];
    EXPECT_NEAR(count / float(total_count), expected_distribution, 0.01);
  }
}

TEST(SamplingTests, RandomizedSamplingTopKNvTensorRtRtx) {
  const int batch_size = 5;
  const int vocab_size = 17;
  const int k = 5;

  auto setup = NvTensorRtRtxTestSetup::Create(vocab_size, batch_size);
  if (!setup.is_available) {
    GTEST_SKIP() << "NvTensorRT model not available";
  }

  setup.params->SetSearchOption("top_k", k);

  std::random_device rd;
  std::mt19937 engine(rd());
  std::vector<int> indices(vocab_size);
  const int num_iter = 5000;
  std::map<float, int> logit_to_count;

  // Run test
  for (int i = 0; i < num_iter; i++) {
    std::vector<float> logits_cpu(vocab_size * batch_size);
    // Shuffle integers 1 to k randomly into cpu_span
    for (int b = 0; b < batch_size; b++) {
      std::iota(indices.begin(), indices.end(), 0);
      std::shuffle(indices.begin(), indices.end(), engine);
      for (int j = 0; j < k; j++)
        logits_cpu[indices[j] + vocab_size * b] = float(k - j);
    }

    auto generator = OgaGenerator::Create(*setup.model, *setup.params);
    generator->SetLogits(*OgaTensor::Create(logits_cpu.data(), std::array<int64_t, 2>{batch_size, vocab_size}));
    generator->GenerateNextToken();
    auto next_tokens = generator->GetNextTokens();

    // Verify outputs match expected outputs
    for (int b = 0; b < batch_size; b++) {
      auto next_token = next_tokens[b];
      auto next_token_score = logits_cpu[next_token + vocab_size * b];
      logit_to_count[next_token_score]++;
      EXPECT_GT(next_token_score, 0.0f);
    }
  }
  // Calculate expected distribution of tokens by Softmaxing given logits (integers 1 through k)
  std::vector<float> expected_distributions(k);
  for (int i = 0; i < k; i++)
    expected_distributions[i] = float(i + 1);
  Softmax(expected_distributions, 1.0f);
  const int total_count = batch_size * num_iter;
  // Check that the distribution of tokens generated by the model is close to the expected distribution
  for (auto& [logit, count] : logit_to_count) {
    const float expected_distribution = expected_distributions[int(logit) - 1];
    EXPECT_NEAR(count / float(total_count), expected_distribution, 0.01);
  }
}

TEST(SamplingTests, RandomizedSamplingTopPAndKNvTensorRtRtx) {
  const int batch_size = 5;
  const int vocab_size = 21;
  const int k = 7;
  const float p = 0.75f;

  auto setup = NvTensorRtRtxTestSetup::Create(vocab_size, batch_size);
  if (!setup.is_available) {
    GTEST_SKIP() << "NvTensorRT model not available";
  }

  setup.params->SetSearchOption("top_k", k);
  setup.params->SetSearchOption("top_p", p);

  std::random_device rd;
  std::mt19937 engine(rd());
  std::vector<int> indices(vocab_size);
  const int num_iter = 5000;
  std::map<float, int> logit_to_count;

  // Run test
  for (int i = 0; i < num_iter; i++) {
    std::vector<float> logits_cpu(vocab_size * batch_size);
    // Shuffle integers 1 to k randomly into cpu_span
    for (int b = 0; b < batch_size; b++) {
      std::iota(indices.begin(), indices.end(), 0);
      std::shuffle(indices.begin(), indices.end(), engine);
      for (int j = 0; j < k; j++)
        logits_cpu[indices[j] + vocab_size * b] = float(k - j);
    }

    auto generator = OgaGenerator::Create(*setup.model, *setup.params);
    generator->SetLogits(*OgaTensor::Create(logits_cpu.data(), std::array<int64_t, 2>{batch_size, vocab_size}));
    generator->GenerateNextToken();
    auto next_tokens = generator->GetNextTokens();

    // Verify outputs match expected outputs
    for (int b = 0; b < batch_size; b++) {
      auto next_token = next_tokens[b];
      auto next_token_score = logits_cpu[next_token + vocab_size * b];
      logit_to_count[next_token_score]++;
      EXPECT_GT(next_token_score, 0.0f);
    }
  }
  // Calculate expected distribution of tokens by Softmaxing given logits (integers 1 through k)
  std::vector<float> expected_distributions(k);
  std::vector<float> expected_distributions_original(k);
  for (int i = 0; i < k; i++) {
    expected_distributions[i] = float(i + 1);
    expected_distributions_original[i] = float(i + 1);
  }
  Softmax(expected_distributions_original, 1.0f);
  // Calculate expected distribution of tokens by top_p
  bool first_greater_than_p = true;
  float sum = 0.0;
  for (int i = k - 1; i >= 0; i--) {
    sum += expected_distributions_original[i];
    if (sum > p) {
      if (first_greater_than_p) {
        first_greater_than_p = false;
      } else {
        expected_distributions[i] = std::numeric_limits<float>::lowest();
      }
    }
  }
  Softmax(expected_distributions, 1.0f);
  const int total_count = batch_size * num_iter;
  // Check that the distribution of tokens generated by the model is close to the expected distribution
  for (auto& [logit, count] : logit_to_count) {
    const float expected_distribution = expected_distributions[int(logit) - 1];
    EXPECT_NEAR(count / float(total_count), expected_distribution, 0.01);
  }
}

TEST(SamplingTests, RandomizedSamplingSelectTopNvTensorRtRtx) {
  int batch_size = 5;
  int vocab_size = 32000;

  auto setup = NvTensorRtRtxTestSetup::Create(vocab_size, batch_size);
  if (!setup.is_available) {
    GTEST_SKIP() << "NvTensorRT model not available";
  }

  setup.params->SetSearchOptionBool("do_sample", false);

  std::vector<float> logits_cpu(vocab_size * batch_size);
  std::vector<int> indices(vocab_size * batch_size);
  std::random_device rd;
  std::mt19937 engine(rd());
  std::uniform_int_distribution<> dist(1, 25);
  int num_iter = 100;
  for (int i = 0; i < num_iter; i++) {
    int num_large = dist(engine);
    CreateRandomLogits(logits_cpu.data(), num_large, vocab_size, batch_size, engine);

    auto generator = OgaGenerator::Create(*setup.model, *setup.params);
    generator->SetLogits(*OgaTensor::Create(logits_cpu.data(), std::array<int64_t, 2>{batch_size, vocab_size}));
    generator->GenerateNextToken();
    auto next_tokens = generator->GetNextTokens();

    // Verify outputs match expected outputs
    for (int b = 0; b < batch_size; b++) {
      float max_score = *std::max_element(logits_cpu.begin() + vocab_size * b, logits_cpu.begin() + vocab_size * (b + 1));
      auto next_token = next_tokens[b];
      auto next_token_score = logits_cpu[next_token + vocab_size * b];
      EXPECT_EQ(next_token_score, max_score);
    }
  }
}
