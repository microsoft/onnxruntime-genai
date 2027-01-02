// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <vector>
#include "span.h"

// Shared CPU sampling-distribution helpers used by both standard and speculative decoding.

namespace Generators {

// --- Logits penalties (min-length + repetition) -------------------------------------------
// Shared CPU logits-processing helpers used by both standard search (Search_Cpu) and speculative
// decoding, so the two paths apply identical penalties to a single logits row.

// Mask the end-of-stream tokens (set to lowest float) while the sequence is shorter than
// min_length, so EOS cannot be selected yet. Mirrors Search_Cpu::ApplyMinLength for one row.
// current_length is the sequence length *before* the token this row predicts is appended.
inline void ApplyMinLengthToLogits(std::span<float> logits, int current_length, int min_length,
                                   std::span<const int32_t> eos_token_ids) {
  if (current_length >= min_length)
    return;
  const int vocab_size = static_cast<int>(logits.size());
  for (auto eos : eos_token_ids) {
    if (eos >= 0 && eos < vocab_size)
      logits[static_cast<size_t>(eos)] = std::numeric_limits<float>::lowest();
  }
}

// Divide/multiply the logit of every token that already appears in prefix (matching HF's
// convention: score < 0 -> score * penalty, else score / penalty). Mirrors
// Search_Cpu::ApplyRepetitionPenalty for one row. visited is a reusable vocab-sized scratch
// buffer (grown on first use, left all-false on return so it can be reused across rows).
inline void ApplyRepetitionPenaltyToLogits(std::span<float> logits, std::span<const int32_t> prefix,
                                           float penalty, std::vector<bool>& visited) {
  if (penalty == 1.0f)
    return;
  const int vocab_size = static_cast<int>(logits.size());
  if (static_cast<int>(visited.size()) < vocab_size)
    visited.assign(static_cast<size_t>(vocab_size), false);

  for (const auto& word_id : prefix) {
    if (word_id >= 0 && word_id < vocab_size && !visited[word_id]) {
      visited[word_id] = true;
      const float score = logits[static_cast<size_t>(word_id)];
      logits[static_cast<size_t>(word_id)] = (score < 0 ? score * penalty : score / penalty);
    }
  }

  // Reset only the flags we touched (O(prefix), not O(vocab)).
  for (const auto& word_id : prefix) {
    if (word_id >= 0 && word_id < vocab_size)
      visited[word_id] = false;
  }
}

inline void ApplyNoRepeatNgramToLogits(std::span<float> logits, std::span<const int32_t> prefix,
                                       int ngram_size) {
  if (ngram_size <= 0 || prefix.size() < static_cast<size_t>(ngram_size))
    return;

  const size_t ngram_prefix_length = static_cast<size_t>(ngram_size - 1);
  const auto target_prefix = prefix.last(ngram_prefix_length);
  const size_t last_start = prefix.size() - static_cast<size_t>(ngram_size);
  for (size_t start = 0; start <= last_start; ++start) {
    if (std::equal(target_prefix.begin(), target_prefix.end(), prefix.begin() + start)) {
      const int32_t banned_token = prefix[start + ngram_prefix_length];
      if (banned_token >= 0 && banned_token < static_cast<int32_t>(logits.size()))
        logits[static_cast<size_t>(banned_token)] = std::numeric_limits<float>::lowest();
    }
  }
}

struct LogitsPenaltyProcessor {
  LogitsPenaltyProcessor(int vocab_size, float repetition_penalty, int min_length,
                         std::span<const int32_t> eos_token_ids)
      : LogitsPenaltyProcessor(vocab_size, repetition_penalty, min_length,
                               /*no_repeat_ngram_size=*/0, eos_token_ids) {}

  LogitsPenaltyProcessor(int vocab_size, float repetition_penalty, int min_length,
                         int no_repeat_ngram_size, std::span<const int32_t> eos_token_ids)
      : repetition_penalty_{repetition_penalty},
        min_length_{min_length},
        no_repeat_ngram_size_{no_repeat_ngram_size},
        eos_token_ids_{eos_token_ids},
        active_{repetition_penalty != 1.0f || min_length > 0 || no_repeat_ngram_size > 0} {
    if (active_)
      logits_buffer_.resize(static_cast<size_t>(vocab_size));
  }

  bool IsActive() const { return active_; }

  std::span<const float> Apply(std::span<const float> logits, int current_length,
                               std::span<const int32_t> prefix) {
    if (!active_)
      return logits;

    std::copy(logits.begin(), logits.end(), logits_buffer_.begin());
    ApplyMinLengthToLogits(logits_buffer_, current_length, min_length_, eos_token_ids_);
    ApplyRepetitionPenaltyToLogits(logits_buffer_, prefix, repetition_penalty_, repetition_visited_);
    ApplyNoRepeatNgramToLogits(logits_buffer_, prefix, no_repeat_ngram_size_);
    return logits_buffer_;
  }

 private:
  float repetition_penalty_;
  int min_length_;
  int no_repeat_ngram_size_;
  std::span<const int32_t> eos_token_ids_;
  bool active_;
  std::vector<bool> repetition_visited_;
  std::vector<float> logits_buffer_;
};

// Migrated from search.cpp so speculative decoding can share nucleus selection; only change: static -> inline.
//
// Find the minimal nucleus of tokens whose cumulative probability >= p using
// adaptive partial sort with a log-space tail bound. This avoids computing the
// global softmax partition function (O(V) exp() calls) by bounding the unsorted
// tail probability at each step.
//
// At sorted position i, all V-i-1 remaining elements have score <= scores[indices[i]]
// (by sort order within the prefix, and by partial_sort guarantee beyond it). So:
//   tail_sum <= (V - i - 1) * exp((scores[indices[i]] - max_score) * inv_temp)
// The cumulative probability lower bound is:
//   prefix_sum / (prefix_sum + tail_bound)
// When this exceeds p, the true cumulative (which is >= this bound) also exceeds p.
//
// The nucleus found may include a few extra tokens compared to exact global softmax,
// but is always a valid nucleus (true cumulative prob >= p). For typical peaked LLM
// distributions, the bound is tight and the result is identical.
inline int FindNucleus(std::span<const float> scores, std::span<int32_t> indices,
                       float p, float max_score, float inv_temp) {
  const int vocab_size = static_cast<int>(scores.size());

  // Start small (16) to minimize wasted work when the top few tokens dominate
  // (common at low temperature). Grow 4× to avoid O(V log V) full-sort fallback
  // that a 2× growth with a hard cap would require for flat distributions.
  constexpr int kInitialCandidateCount = 16;
  constexpr int kCandidateCountGrowthFactor = 4;

  std::iota(indices.begin(), indices.end(), 0);

  int sorted_count = 0;
  int k = std::min(kInitialCandidateCount, vocab_size);
  float prefix_exp_sum = 0.0f;
  int cutoff_index = 0;

  while (k <= vocab_size) {
    // Partial sort: place the top-k elements (by score, descending) at indices[0..k-1].
    // Only the range [sorted_count, k) is newly sorted; [0, sorted_count) is already done.
    std::partial_sort(indices.begin() + sorted_count, indices.begin() + k, indices.end(),
                      [&scores](int32_t i, int32_t j) { return scores[i] > scores[j]; });

    // Accumulate exp() for newly sorted elements and check the tail bound.
    cutoff_index = k;
    for (int i = sorted_count; i < k; ++i) {
      float exp_i = std::exp((scores[indices[i]] - max_score) * inv_temp);
      prefix_exp_sum += exp_i;

      // Upper bound on remaining elements: all V-i-1 unsorted entries have score <= current.
      float tail_bound = static_cast<float>(vocab_size - i - 1) * exp_i;
      if (prefix_exp_sum >= p * (prefix_exp_sum + tail_bound)) {
        cutoff_index = i + 1;
        break;
      }
    }
    sorted_count = k;

    if (cutoff_index < k || k == vocab_size)
      break;

    k = std::min(k * kCandidateCountGrowthFactor, vocab_size);
  }

  // When the vocabulary is small enough that the tail bound may be loose,
  // compute the exact cutoff using the true partition function.
  // For large V this path is never reached (tail bound is tight for peaked distributions).
  if (vocab_size <= kInitialCandidateCount * kCandidateCountGrowthFactor) {
    // Ensure all elements are sorted for exact computation
    if (sorted_count < vocab_size) {
      std::partial_sort(indices.begin() + sorted_count, indices.begin() + vocab_size, indices.end(),
                        [&scores](int32_t i, int32_t j) { return scores[i] > scores[j]; });
    }
    float global_exp_sum = 0.0f;
    for (int i = 0; i < vocab_size; ++i) {
      global_exp_sum += std::exp((scores[indices[i]] - max_score) * inv_temp);
    }
    float cum = 0.0f;
    for (int i = 0; i < vocab_size; ++i) {
      cum += std::exp((scores[indices[i]] - max_score) * inv_temp);
      if (cum >= p * global_exp_sum) {
        return i + 1;
      }
    }
  }

  return cutoff_index;
}

// New struct holding a sparse truncated sampling distribution; added so the kept set can be
// returned to a caller (speculative decoding) instead of being sampled and discarded inline.
// Sparse truncated sampling distribution: kept token ids + renormalized probs (sum to 1).
// scratch is a reusable vocab-sized buffer to avoid per-token allocation.
struct SampledCategorical {
  std::vector<int32_t> indices;
  std::vector<float> probs;
  std::vector<int32_t> scratch;
};

// Throws unless a token can be drawn from `probs`: invalid logits must not select a token.
inline void RequireSampleableProbabilities(std::span<const float> probs) {
  double total = 0.0;
  for (float probability : probs) {
    if (!std::isfinite(probability) || probability < 0.0f)
      throw std::runtime_error("Categorical sampling requires finite, non-negative probabilities.");
    total += probability;
  }
  if (!(total > 0.0) || !std::isfinite(total))
    throw std::runtime_error("Categorical sampling requires a finite, positive probability total.");
}

inline int32_t SampleCategoricalToken(std::span<const int32_t> indices,
                                      std::span<const float> probs,
                                      std::mt19937& rng) {
  if (indices.empty() || indices.size() != probs.size())
    throw std::invalid_argument(
        "Categorical sampling requires equally sized, non-empty token and probability arrays.");

  RequireSampleableProbabilities(probs);
  std::discrete_distribution<int> distribution(probs.begin(), probs.end());
  return indices[static_cast<size_t>(distribution(rng))];
}

// Compact the unmasked candidates in place. Keep one candidate beyond k so
// the last kept rank can be checked for a tie even at the top-k boundary.
inline bool FilterTopKCandidatesForSampling(std::span<int32_t> ids, std::span<float> scores,
                                            size_t k, std::span<const int32_t> masked_ids) {
  if (k == 0 || ids.size() != scores.size() || ids.size() <= k)
    return false;
  size_t kept = 0;
  for (size_t i = 0; i < ids.size() && kept <= k; ++i) {
    if (std::find(masked_ids.begin(), masked_ids.end(), ids[i]) != masked_ids.end())
      continue;
    if (!std::isfinite(scores[i]) || (kept > 0 && scores[i] > scores[kept - 1]))
      return false;
    ids[kept] = ids[i];
    scores[kept++] = scores[i];
  }
  return kept > k;
}

// Build a distribution from a nonempty list of token IDs in descending score order.
// score_at_rank reads the raw logit for that rank, independently of the token ID.
// The caller owns candidate membership and tie ordering.
template <typename ScoreAtRank>
inline void ComputeSampledCategoricalFromSortedTopK(std::span<const int32_t> sorted_ids,
                                                    ScoreAtRank score_at_rank, float top_p,
                                                    float temperature, SampledCategorical& out) {
  const float inv_temp = 1.0f / temperature;
  const float max_score = score_at_rank(0);
  out.probs.resize(sorted_ids.size());
  float sum = 0.0f;
  for (size_t j = 0; j < sorted_ids.size(); ++j) {
    out.probs[j] = std::exp((score_at_rank(j) - max_score) * inv_temp);
    sum += out.probs[j];
  }
  if (sum > 0.0f)
    for (auto& v : out.probs) v /= sum;

  size_t keep = sorted_ids.size();
  if (top_p > 0.0f && top_p < 1.0f) {
    float cumulative = 0.0f;
    for (size_t j = 0; j < keep; ++j) {
      cumulative += out.probs[j];
      if (cumulative >= top_p) {
        keep = j + 1;
        break;
      }
    }
  }

  out.indices.assign(sorted_ids.begin(), sorted_ids.begin() + keep);
  out.probs.resize(keep);
  float keep_sum = 0.0f;
  for (float probability : out.probs) keep_sum += probability;
  const float inv = keep_sum > 0.0f ? 1.0f / keep_sum : 0.0f;
  for (auto& probability : out.probs) probability *= inv;
}

// CPU partial_sort may permute tied IDs, but the ranked probabilities and
// sampled rank are identical. Retry on the full row only if the draw lands
// in a tie. In that case the reference path must see the original RNG state.
inline std::optional<int32_t> TrySampleRankedTopK(std::span<const int32_t> ids, std::span<const float> scores,
                                                size_t k, float top_p, float temperature, std::mt19937& rng) {
  SampledCategorical distribution;
  ComputeSampledCategoricalFromSortedTopK(
      ids.first(k), [&](size_t rank) { return scores[rank]; }, top_p, temperature, distribution);
  const auto draw = std::span{distribution.indices};
  const auto with_witness = scores.first(draw.size() + 1);
  if (std::adjacent_find(with_witness.begin(), with_witness.end()) == with_witness.end() &&
      with_witness[draw.size() - 1] != std::numeric_limits<float>::lowest())
    return SampleCategoricalToken(draw, distribution.probs, rng);

  auto trial_rng = rng;
  const auto token = SampleCategoricalToken(draw, distribution.probs, trial_rng);
  const auto rank = static_cast<size_t>(std::find(draw.begin(), draw.end(), token) - draw.begin());
  const float score = scores[rank];
  if (score == std::numeric_limits<float>::lowest() || (rank > 0 && scores[rank - 1] == score) ||
      scores[rank + 1] == score)
    return std::nullopt;
  rng = trial_rng;
  return token;
}

// New function consolidating the top-k/top-p/top-k+top-p paths from search.cpp's SampleTop*;
// added so standard and speculative decoding build the distribution through one shared routine.
// Inputs: scores (logits), top_k, top_p, temperature; output struct out
// Output: sparse truncated distribution written into out (indices + renormalized probs)
inline void ComputeSampledCategorical(std::span<const float> scores, int top_k,
                                      float top_p, float temperature,
                                      SampledCategorical& out) {
  const int vocab_size = static_cast<int>(scores.size());
  out.scratch.resize(vocab_size);

  const bool apply_topk = (top_k > 1);

  if (apply_topk) {
    // Restrict to the top-k logits (matches SampleTopK / SampleTopKTopP).
    const int m = std::min(top_k, vocab_size);
    std::iota(out.scratch.begin(), out.scratch.end(), 0);
    std::partial_sort(out.scratch.begin(), out.scratch.begin() + m, out.scratch.end(),
                      [&scores](int32_t i, int32_t j) { return scores[i] > scores[j]; });

    const auto ids = std::span<const int32_t>(out.scratch).first(static_cast<size_t>(m));
    ComputeSampledCategoricalFromSortedTopK(
        ids, [&](size_t rank) { return scores[ids[rank]]; },
        top_p, temperature, out);
    return;
  }

  // Nucleus over the full vocabulary (matches SampleTopP).
  const float inv_temp = 1.0f / temperature;
  float max_score = *std::max_element(scores.begin(), scores.end());
  int cutoff = FindNucleus(scores, {out.scratch.data(), out.scratch.size()}, top_p, max_score, inv_temp);

  std::vector<float> probs(cutoff);
  float sum = 0.0f;
  for (int j = 0; j < cutoff; j++) {
    probs[j] = std::exp((scores[out.scratch[j]] - max_score) * inv_temp);
    sum += probs[j];
  }
  out.indices.assign(out.scratch.begin(), out.scratch.begin() + cutoff);
  out.probs.resize(cutoff);
  const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
  for (int j = 0; j < cutoff; j++) out.probs[j] = probs[j] * inv;
}

// New function expanding a sparse SampledCategorical into a dense vector; added so speculative
// decoding can do per-token-id probability lookups for the accept/correction math.
// Inputs: sparse SampledCategorical c, vocab_size
// Output: dense full-vocab probability vector (zeros outside the kept set)
inline std::vector<float> ScatterToFullVocab(const SampledCategorical& c, int vocab_size) {
  std::vector<float> dense(vocab_size, 0.0f);
  for (size_t j = 0; j < c.indices.size(); j++)
    dense[c.indices[j]] = c.probs[j];
  return dense;
}

}  // namespace Generators
