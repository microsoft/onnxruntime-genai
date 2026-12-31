// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <array>
#include <vector>

namespace Generators::Diffusion {

struct PndmStep {
  int timestep;
  float sample_scale;
  float prediction_scale;
  // Current prediction followed by up to three saved predictions, most recent first.
  std::array<float, 4> prediction_weights;
  bool use_initial_sample;
  bool save_prediction;
};

// Stable Diffusion 1.5 uses leading timestep spacing and skips the Runge-Kutta warmup.
void ValidateSd15Steps(int inference_steps);
std::vector<PndmStep> MakeSd15Schedule(int inference_steps);

}  // namespace Generators::Diffusion
