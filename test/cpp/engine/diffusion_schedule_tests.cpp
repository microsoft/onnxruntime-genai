// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <array>
#include <stdexcept>

#include <gtest/gtest.h>

#include "diffusion/pndm_schedule.h"

namespace {

TEST(DiffusionScheduleTests, MatchesSd15DiffusersTrajectory) {
  const auto schedule = Generators::Diffusion::MakeSd15Schedule(5);
  constexpr std::array expected_timesteps{801, 601, 601, 401, 201, 1};
  // Diffusers PNDMScheduler using the checkpoint's scaled-linear epsilon preset.
  constexpr std::array<std::array<float, 2>, 6> expected_samples{{
      {0.48729122f, -1.46187365f},
      {0.44772428f, -1.38293207f},
      {0.59056908f, -1.98451245f},
      {0.68289006f, -2.42083812f},
      {0.63572752f, -2.49157047f},
      {0.63253796f, -2.48580694f},
  }};
  ASSERT_EQ(schedule.size(), expected_timesteps.size());
  constexpr std::array initial{0.25f, -0.75f};
  auto sample = initial;
  std::array<std::array<float, 2>, 3> history{};
  for (size_t i = 0; i < schedule.size(); ++i) {
    const auto& step = schedule[i];
    ASSERT_EQ(step.timestep, expected_timesteps[i]);
    const float index = static_cast<float>(i);
    const std::array prediction{sample[0] * 0.125f + index * 0.04f, sample[1] * 0.125f - index * 0.05f};
    for (size_t k = 0; k < sample.size(); ++k) {
      float combined = step.prediction_weights[0] * prediction[k];
      for (size_t j = 0; j < history.size(); ++j)
        combined += step.prediction_weights[j + 1] * history[j][k];
      sample[k] = step.sample_scale * (step.use_initial_sample ? initial[k] : sample[k]) +
                  step.prediction_scale * combined;
      EXPECT_NEAR(sample[k], expected_samples[i][k], 2e-6f) << "step " << i;
    }
    if (step.save_prediction)
      history = {prediction, history[0], history[1]};
  }
}

TEST(DiffusionScheduleTests, RejectsInvalidStepCounts) {
  EXPECT_THROW(Generators::Diffusion::MakeSd15Schedule(1), std::invalid_argument);
  EXPECT_THROW(Generators::Diffusion::MakeSd15Schedule(1000), std::invalid_argument);
}

}  // namespace
