// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once
#include <array>
#include "decoding/decoding_strategy.h"

namespace Generators {

struct Generator;

// Shared single-token path used by standard decoding and speculative strategies when no proposal
// is available. Sampling borrows the Generator-owned RNG.
void RunStandardDecodingStep(Generator& g);

// StandardDecodingStrategy
// The classic single-token GenerateNextToken body (greedy / top-k / top-p).
// Commits exactly one token per Step.
struct StandardDecodingStrategy final : DecodingStrategy {
  ~StandardDecodingStrategy() override;
  void Step(Generator& g) override;

 private:
  bool TryAMDGPUTokenSelection(Generator& g);
  size_t amdgpu_selection_attempts_{};
  size_t amdgpu_selection_commits_{};
  size_t amdgpu_in_graph_commits_{};
  size_t amdgpu_native_commits_{};
  size_t amdgpu_native_attempts_{};
  size_t amdgpu_native_ordered_{};
  std::array<size_t, 3> amdgpu_token_handoffs_{};
};

}  // namespace Generators
