// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "pndm_schedule.h"

namespace Generators::Diffusion {

namespace {
constexpr int kTrainSteps = 1000;
}

void ValidateSd15Steps(int inference_steps) {
  // At 1000 steps the checkpoint's +1 offset would index past the training schedule.
  if (inference_steps < 2 || inference_steps >= kTrainSteps)
    throw std::invalid_argument("Stable Diffusion 1.5 requires between 2 and 999 inference steps.");
}

std::vector<PndmStep> MakeSd15Schedule(int inference_steps) {
  ValidateSd15Steps(inference_steps);
  std::array<float, kTrainSteps> alphas;
  double cumulative = 1.0;
  const float first_beta_root = std::sqrt(0.00085f);
  const float last_beta_root = std::sqrt(0.012f);
  const float beta_stride = (last_beta_root - first_beta_root) / (kTrainSteps - 1);
  for (int i = 0; i < kTrainSteps; ++i) {
    const float root = i < kTrainSteps / 2 ? std::fma(beta_stride, static_cast<float>(i), first_beta_root)
                                           : std::fma(-beta_stride, static_cast<float>(kTrainSteps - 1 - i),
                                                      last_beta_root);
    cumulative *= 1.0f - root * root;
    alphas[i] = static_cast<float>(cumulative);
  }

  const int stride = kTrainSteps / inference_steps;
  const int start = (inference_steps - 1) * stride + 1;
  constexpr std::array<std::array<float, 4>, 5> weights{{
      {1.0f, 0.0f, 0.0f, 0.0f},
      {0.5f, 0.5f, 0.0f, 0.0f},
      {1.5f, -0.5f, 0.0f, 0.0f},
      {23.0f / 12, -16.0f / 12, 5.0f / 12, 0.0f},
      {55.0f / 24, -59.0f / 24, 37.0f / 24, -9.0f / 24},
  }};
  std::vector<PndmStep> schedule;
  schedule.reserve(inference_steps + 1);
  for (int i = 0; i <= inference_steps; ++i) {
    // PLMS evaluates the second timestep twice; the first evaluation corrects the
    // initial Euler prediction and must not enter the multistep history.
    const int timestep = start - (i < 2 ? i : i - 1) * stride;
    const bool correct_initial_sample = i == 1;
    const int current = correct_initial_sample ? start : timestep;
    const int previous = current - stride;
    const float a = alphas[current];
    const float a_prev = alphas[previous < 0 ? 0 : previous];
    const float denom = a * std::sqrt(1.0f - a_prev) + std::sqrt(a * (1.0f - a) * a_prev);
    schedule.push_back({timestep, std::sqrt(a_prev / a), -(a_prev - a) / denom,
                        weights[std::min(i, 4)], correct_initial_sample, !correct_initial_sample});
  }
  return schedule;
}

}  // namespace Generators::Diffusion
