// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// The noise of sampled_proposal "shared_noise": a standard Gumbel value for every (key, position, token). The largest
// log p(token) + noise is a sample of p. As the noise does not depend on the drafts, a drafter may rank its candidates with
// the noise of their positions, which predicts the sample of the target much better than p does, and the output stays the
// one of sampling without drafts. Used by the host and by the kernels of the CUDA plane.
#pragma once

#include <math.h>
#include <stdint.h>

#ifdef __CUDACC__
#define QWEN4_NOISE_FUNCTION __host__ __device__ inline
#else
#define QWEN4_NOISE_FUNCTION inline
#endif

QWEN4_NOISE_FUNCTION uint64_t Qwen4MixBits(uint64_t x) {  // the finalizer of SplitMix64
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 27;
  x *= 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

// The generator of one position of the sequence.
QWEN4_NOISE_FUNCTION uint64_t Qwen4PositionNoiseKey(uint64_t key, int64_t position) {
  return Qwen4MixBits(key + 0x9E3779B97F4A7C15ull * (static_cast<uint64_t>(position) + 1));
}

QWEN4_NOISE_FUNCTION float Qwen4GumbelNoise(uint64_t position_key, int32_t token) {
  const uint64_t bits = Qwen4MixBits(position_key + 0x9E3779B97F4A7C15ull * (static_cast<uint64_t>(static_cast<uint32_t>(token)) + 1));
  // An exponential value from the small end of the uniform range, where a float is the most precise.
  const float v = (static_cast<float>(static_cast<uint32_t>(bits >> 32)) + 0.5f) * 2.3283064365386963e-10f;
  return -logf(-log1pf(-(v < 0.99999994f ? v : 0.99999994f)));
}
