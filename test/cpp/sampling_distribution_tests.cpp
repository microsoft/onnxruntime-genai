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

TEST(SamplingDistributionTests, CompactCandidatesWithTiesOrInvalidScoresRequireFullRow) {
  std::array<int32_t, 4> ids{4, 6, 3, 1};
  std::array<float, 4> tied_cutoff{7, 6, 6, 2};
  std::array<float, 4> tied_rank{7, 7, 5, 2};
  std::array<float, 4> nonfinite{std::numeric_limits<float>::infinity(), 6, 5, 2};
  EXPECT_FALSE(FilterTopKCandidatesForSampling(ids, tied_cutoff, 2, {}));
  EXPECT_FALSE(FilterTopKCandidatesForSampling(ids, tied_rank, 2, {}));
  EXPECT_FALSE(FilterTopKCandidatesForSampling(ids, nonfinite, 2, {}));
  EXPECT_FALSE(FilterTopKCandidatesForSampling(ids, tied_rank, 4, {}));
}

}  // namespace
}  // namespace Generators
