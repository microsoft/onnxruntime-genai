// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <array>
#include <limits>

#include <gtest/gtest.h>

#include "sampling_distribution.h"

namespace Generators {
namespace {

TEST(SamplingDistributionTests, AppliesMinLengthAndRepetitionPenalty) {
  const std::array<int32_t, 1> eos_tokens{3};
  LogitsPenaltyProcessor processor(/*vocab_size=*/4, /*repetition_penalty=*/2.0f,
                                   /*min_length=*/5, /*no_repeat_ngram_size=*/0, eos_tokens);
  const std::array<float, 4> logits{4.0f, -2.0f, 3.0f, 5.0f};
  const std::array<int32_t, 2> prefix{0, 1};

  const auto processed = processor.Apply(logits, /*current_length=*/2, prefix);

  EXPECT_FLOAT_EQ(processed[0], 2.0f);
  EXPECT_FLOAT_EQ(processed[1], -4.0f);
  EXPECT_FLOAT_EQ(processed[2], 3.0f);
  EXPECT_EQ(processed[3], std::numeric_limits<float>::lowest());
}

TEST(SamplingDistributionTests, BansTokensThatRepeatNgram) {
  const std::array<int32_t, 1> eos_tokens{4};
  LogitsPenaltyProcessor processor(/*vocab_size=*/5, /*repetition_penalty=*/1.0f,
                                   /*min_length=*/0, /*no_repeat_ngram_size=*/3, eos_tokens);
  const std::array<float, 5> logits{0.0f, 1.0f, 2.0f, 3.0f, 4.0f};
  const std::array<int32_t, 6> prefix{1, 2, 3, 4, 1, 2};

  const auto processed = processor.Apply(logits, static_cast<int>(prefix.size()), prefix);

  EXPECT_EQ(processed[3], std::numeric_limits<float>::lowest());
  EXPECT_FLOAT_EQ(processed[4], 4.0f);
}

TEST(SamplingDistributionTests, BuildsDistributionFromCompactRankedCandidates) {
  const std::array<float, 6> logits{-4.0f, 1.25f, -2.0f, 0.25f, 2.0f, -3.0f};
  const std::array<int32_t, 3> ids{4, 1, 3};
  const std::array<float, 3> scores{2.0f, 1.25f, 0.25f};
  SampledCategorical dense;
  SampledCategorical compact;
  for (float temperature : {0.5f, 1.0f, 2.0f}) {
    for (float top_p : {0.0f, 0.1f, 0.7f, 1.0f}) {
      ComputeSampledCategorical(logits, static_cast<int>(ids.size()), top_p, temperature, dense);
      ComputeSampledCategoricalFromSortedTopK(
          ids, [&](size_t rank) { return scores[rank]; },
          top_p, temperature, compact);
      EXPECT_EQ(dense.indices, compact.indices);
      EXPECT_EQ(dense.probs, compact.probs);
    }
  }
}

TEST(SamplingDistributionTests, KeepsSuppliedTieOrderAtTheNucleusBoundary) {
  const std::array<int32_t, 3> ids{17, 6, 11};
  SampledCategorical out;
  ComputeSampledCategoricalFromSortedTopK(
      ids, [](size_t) { return 1.0f; },
      /*top_p=*/0.25f, /*temperature=*/1.0f, out);
  EXPECT_EQ(out.indices, (std::vector<int32_t>{17}));
  EXPECT_EQ(out.probs, (std::vector<float>{1.0f}));
}

TEST(SamplingDistributionTests, FiltersEveryMaskedEosBeforeCheckingTopKCutoff) {
  std::array<int32_t, 6> ids{31, 4, 32, 2, 7, 3};
  std::array<float, 6> scores{16, 9, 7, 5, 4, 2};
  const std::array<int32_t, 2> eos{31, 32};
  ASSERT_TRUE(FilterTopKCandidatesForSampling(ids, scores, 3, eos));
  EXPECT_EQ((std::vector<int32_t>(ids.begin(), ids.begin() + 3)), (std::vector<int32_t>{4, 2, 7}));
  EXPECT_EQ(scores[3], 2.0f);
}

TEST(SamplingDistributionTests, RejectsMissingWitnessAndInvalidCompactScores) {
  std::array<int32_t, 4> ids{4, 6, 3, 1};
  std::array<float, 4> unsorted{7, 5, 6, 2};
  std::array<float, 4> sorted{7, 6, 6, 2};
  std::array<float, 4> nonfinite{std::numeric_limits<float>::infinity(), 6, 5, 2};
  EXPECT_FALSE(FilterTopKCandidatesForSampling(ids, unsorted, 2, {}));
  EXPECT_FALSE(FilterTopKCandidatesForSampling(ids, nonfinite, 2, {}));
  EXPECT_FALSE(FilterTopKCandidatesForSampling(ids, sorted, 4, {}));
  EXPECT_TRUE(FilterTopKCandidatesForSampling(ids, sorted, 2, {}));
}

TEST(SamplingDistributionTests, RankedDrawCommitsOnlyUnambiguousTokensAndPreservesSeededReference) {
  // Two interior scores tie, as do the last candidate and its witness.
  // List tied IDs in an order that need not match CPU partial_sort.
  const std::array<float, 7> logits{1.0f, 2.0f, 3.0f, 2.0f, 1.0f, 5.0f, 1.0f};
  const std::array<int32_t, 6> ids{5, 2, 3, 1, 6, 4};
  const std::array<float, 6> scores{5.0f, 3.0f, 2.0f, 2.0f, 1.0f, 1.0f};
  constexpr int k = 5;
  for (float top_p : {0.8f, 0.96f, 1.0f}) {
    SampledCategorical reference;
    ComputeSampledCategorical(logits, k, top_p, 2.0f, reference);
    int committed = 0;
    int fell_back = 0;
    for (uint32_t seed = 0; seed < 400; ++seed) {
      std::mt19937 rng(seed);
      auto reference_rng = rng;
      const auto token = SampleCategoricalToken(reference.indices, reference.probs, reference_rng);
      const auto selected = TrySampleRankedTopK(ids, scores, k, top_p, 2.0f, rng);
      if (logits[token] > 2.0f) {
        ASSERT_EQ(selected, token);
        EXPECT_EQ(rng, reference_rng);
        ++committed;
      } else {
        ASSERT_EQ(selected, std::nullopt);
        EXPECT_EQ(rng, std::mt19937(seed));
        EXPECT_EQ(SampleCategoricalToken(reference.indices, reference.probs, rng), token);
        EXPECT_EQ(rng, reference_rng);
        ++fell_back;
      }
    }
    EXPECT_GT(committed, 0);
    EXPECT_GT(fell_back, 0);
  }
}

TEST(SamplingDistributionTests, RankedDrawChecksTiesOutsideTheNucleus) {
  const std::array<int32_t, 3> ids{0, 1, 2};
  const std::array<float, 3> scores{1.0f, 1.0f, 0.0f};
  std::mt19937 rng(12);
  EXPECT_EQ(TrySampleRankedTopK(ids, scores, 2, 0.25f, 1.0f, rng), std::nullopt);
  EXPECT_EQ(rng, std::mt19937(12));
}

}  // namespace
}  // namespace Generators
