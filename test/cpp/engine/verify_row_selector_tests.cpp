// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <array>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "engine/verify_row_selector.h"

namespace Generators::test {
namespace {

constexpr std::array<int, 3> kChoices{8, 16, 32};

// Serves steps until every size is measured; step_ms(rows) is the time of a step.
template <typename Time>
void Measure(VerifyRowSelector& selector, size_t requests, size_t context, size_t max_rows, Time step_ms) {
  const std::vector<float> gains(max_rows, 0.5f);
  for (size_t step = 0; step < kChoices.size() * VerifyRowSelector::kSamples; ++step) {
    const size_t rows = selector.Choose(requests, context, max_rows, gains);
    selector.Record(requests, context, rows, step_ms(rows));
  }
}

}  // namespace

TEST(VerifyRowSelectorTest, MeasuresEverySizeBeforeItChooses) {
  VerifyRowSelector selector{kChoices};
  const std::vector<float> gains(31, 0.0f);  // hopeless drafts
  std::vector<size_t> rows;
  for (size_t step = 0; step < 3 * VerifyRowSelector::kSamples; ++step) {
    rows.push_back(selector.Choose(1, 100, 32, gains));
    EXPECT_EQ(selector.PreferredRows(1, 100, 32), rows.back());
    selector.Record(1, 100, rows.back(), 10.0f + static_cast<float>(rows.back()));
  }
  for (const int choice : kChoices) {
    EXPECT_EQ(std::count(rows.begin(), rows.end(), static_cast<size_t>(choice)), static_cast<std::ptrdiff_t>(VerifyRowSelector::kSamples));
    EXPECT_FLOAT_EQ(selector.StepTime(1, 100, static_cast<size_t>(choice)), 10.0f + static_cast<float>(choice));
  }
  EXPECT_EQ(selector.Choose(1, 100, 32, gains), 8u);
}

TEST(VerifyRowSelectorTest, WeighsExpectedTokensAgainstMeasuredTime) {
  std::vector<float> gains(31);
  for (size_t i = 0; i < gains.size(); ++i) gains[i] = 0.9f / static_cast<float>(1 + i);

  VerifyRowSelector memory_bound{kChoices};  // rows are almost free
  Measure(memory_bound, 1, 100, 32, [](size_t rows) { return 20.0f + 0.01f * static_cast<float>(rows); });
  EXPECT_EQ(memory_bound.Choose(1, 100, 32, gains), 32u);

  VerifyRowSelector compute_bound{kChoices};  // 7, 9 and 13 ms
  Measure(compute_bound, 1, 100, 32, [](size_t rows) { return 5.0f + 0.25f * static_cast<float>(rows); });
  EXPECT_EQ(compute_bound.Choose(1, 100, 32, gains), 8u);
  EXPECT_EQ(compute_bound.Choose(1, 100, 32, std::vector<float>(31, 0.9f)), 32u);  // predictable text
  EXPECT_EQ(compute_bound.Choose(1, 100, 16, std::vector<float>(31, 0.9f)), 16u);
}

TEST(VerifyRowSelectorTest, KeepsLoadsAndContextsApart) {
  VerifyRowSelector selector{kChoices};
  Measure(selector, 4, 100, 32, [](size_t) { return 10.0f; });
  EXPECT_EQ(selector.StepTime(4, 100, 32), 10.0f);
  EXPECT_EQ(selector.StepTime(4, 20000, 32), 0.0f);
  EXPECT_EQ(selector.StepTime(3, 100, 32), 0.0f);
  EXPECT_EQ(selector.PreferredRows(3, 100, 32), 8u);
}

TEST(VerifyRowSelectorTest, NeedsEnoughNodes) {
  VerifyRowSelector selector{kChoices};
  Measure(selector, 1, 100, 32, [](size_t) { return 10.0f; });
  EXPECT_EQ(selector.Choose(1, 100, 32, std::vector<float>(31, 0.5f)), 32u);
  EXPECT_EQ(selector.Choose(1, 100, 32, std::vector<float>(20, 0.5f)), 16u);
  EXPECT_EQ(selector.Choose(1, 100, 32, std::vector<float>(3, 0.5f)), 0u);
}

TEST(VerifyRowSelectorTest, UnusedSizesFollowTheDriftOfTheOthers) {
  VerifyRowSelector selector{kChoices};
  Measure(selector, 1, 100, 32, [](size_t rows) { return static_cast<float>(rows); });
  const std::vector<float> gains(31, 0.0f);
  for (size_t step = 0; step < 100; ++step) {  // the clock drops to half
    ASSERT_EQ(selector.Choose(1, 100, 32, gains), 8u);
    selector.Record(1, 100, 8, 16.0f);
  }
  EXPECT_NEAR(selector.StepTime(1, 100, 8), 16.0f, 0.1f);
  // They start to follow after kStaleAfter steps, when most of the change is already in the average of the used size.
  EXPECT_GT(selector.StepTime(1, 100, 32), 32.0f);
}

TEST(VerifyRowSelectorTest, MeasuresIdleSizesAgain) {
  VerifyRowSelector selector{kChoices};
  std::vector<float> gains(31);
  for (size_t i = 0; i < gains.size(); ++i) gains[i] = 0.9f / static_cast<float>(1 + i);
  std::vector<size_t> rows;
  for (size_t step = 0; step < 6000; ++step) {
    rows.push_back(selector.Choose(1, 100, 32, gains));
    const float step_ms = 5.0f + 0.25f * static_cast<float>(rows.back());
    selector.Record(1, 100, rows.back(), step < VerifyRowSelector::kSamples ? 2.0f * step_ms : step_ms);  // a slow start
  }
  // The slow first steps had 8 rows, the best number here. It is out of use until it is measured again.
  const auto count = [&](size_t first, size_t last) { return std::count(rows.begin() + first, rows.begin() + last, size_t{8}); };
  EXPECT_EQ(count(20, 120), 0);
  EXPECT_GE(count(200, 6000), 5800 * 99 / 100);
  EXPECT_FLOAT_EQ(selector.StepTime(1, 100, 8), 7.0f);
}

TEST(VerifyRowSelectorTest, LeavesEveryRequestADraft) {
  const VerifyRowSelector selector{kChoices};
  EXPECT_EQ(selector.MaxRows(1, 32), 32u);
  EXPECT_EQ(selector.MaxRows(4, 16), 16u);
  EXPECT_EQ(selector.MaxRows(9, 16), 0u);
  EXPECT_EQ(selector.MaxRows(9, 32), 32u);
  EXPECT_EQ(selector.PreferredRows(5, 100, 32), 16u);
}

TEST(VerifyRowSelectorTest, SurvivesOutliersAndStepsWithoutATime) {
  VerifyRowSelector selector{kChoices};
  Measure(selector, 1, 100, 32, [](size_t) { return 10.0f; });
  selector.Record(1, 100, 32, 5000.0f);
  EXPECT_LT(selector.StepTime(1, 100, 32), 10.6f);

  // Sizes whose steps are never timed get their next attempts later.
  VerifyRowSelector untimed{kChoices};
  const std::vector<float> gains(31, 0.5f);
  for (size_t step = 0; step < 3 * VerifyRowSelector::kMaxAttempts; ++step) untimed.Choose(1, 100, 32, gains);
  EXPECT_EQ(untimed.Choose(1, 100, 32, gains), 8u);
  Measure(untimed, 1, 100, 32, [](size_t) { return 10.0f; });
  EXPECT_EQ(untimed.StepTime(1, 100, 32), 0.0f);
  for (size_t step = 0; step < VerifyRowSelector::kRetryAfter; ++step) untimed.Choose(1, 100, 32, gains);
  Measure(untimed, 1, 100, 32, [](size_t) { return 10.0f; });
  EXPECT_EQ(untimed.StepTime(1, 100, 32), 10.0f);

  EXPECT_THROW(VerifyRowSelector(std::array<int, 2>{16, 8}), std::invalid_argument);
}

}  // namespace Generators::test
