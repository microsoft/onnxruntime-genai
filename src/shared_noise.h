// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// The noise of model.dflash2.sampled_proposal "shared_noise": a standard Gumbel value for every (key, position, token). The token
// with the largest log p + noise is an exact sample of p. The noise does not depend on the drafts, so a drafter may rank its
// candidates with the noise of their positions. It then foresees part of the draw, and the output keeps the distribution that
// it has without drafts.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "span.h"

namespace Generators {

inline uint64_t MixNoiseBits(uint64_t x) noexcept {  // the finalizer of SplitMix64
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 27;
  x *= 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

// The generator of one position of the sequence.
inline uint64_t PositionNoiseKey(uint64_t key, int64_t position) noexcept {
  return MixNoiseBits(key + 0x9E3779B97F4A7C15ull * (static_cast<uint64_t>(position) + 1));
}

inline float GumbelNoise(uint64_t position_key, int32_t token) noexcept {
  const uint64_t bits =
      MixNoiseBits(position_key + 0x9E3779B97F4A7C15ull * (static_cast<uint64_t>(static_cast<uint32_t>(token)) + 1));
  // An exponential value from the small end of the uniform range, where a float is the most precise.
  const float v = (static_cast<float>(static_cast<uint32_t>(bits >> 32)) + 0.5f) * 2.3283064365386963e-10f;
  return -std::log(-std::log1p(-(v < 0.99999994f ? v : 0.99999994f)));
}

// A sample of the distribution `probs` over the tokens `ids` with the noise of `position`; -1 if no token has a probability.
inline int32_t SampleWithSharedNoise(std::span<const int32_t> ids, std::span<const float> probs, uint64_t key, int64_t position) noexcept {
  const uint64_t position_key = PositionNoiseKey(key, position);
  int32_t token = -1;
  float best = -std::numeric_limits<float>::infinity();
  for (size_t i = 0; i < ids.size(); ++i) {
    if (!(probs[i] > 0.0f)) continue;
    const float score = std::log(probs[i]) + GumbelNoise(position_key, ids[i]);
    if (score > best || (score == best && ids[i] < token)) {
      best = score;
      token = ids[i];
    }
  }
  return token;
}

}  // namespace Generators
