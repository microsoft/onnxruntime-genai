// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "generator/generators.h"
#include "block_drafter.h"
#include "engine/block.h"
#include "engine/request.h"
#include "engine/decoders/varlen_decoder_io.h"
#include "engine/paged_key_value_cache.h"
#include "models/env_utils.h"
#include "models/io/kv_cache.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <new>
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#if defined(__GLIBCXX__)
#include <cxxabi.h>
#endif

namespace Generators {

namespace {

// A captured step whose every sequence holds more KV positions than this replays on a graph of its
// own, whose attention metadata promises that much; the drafter's few query rows per sequence then
// pay for splitting the keys across the GPU. 512 is the shortest KV that ORT's PagedAttention splits
// (H200, 32 heads at 560-960 keys: 15 us per layer split, 29 us unsplit).
constexpr int64_t kDflash2LongKvLength = 512;

// Optional inputs of a drafter graph; see BlockDrafter::UseTargetCache.
constexpr const char* kTargetCumulativeLengthsInput = "target_cumulative_sequence_lengths";
constexpr const char* kTargetPastLengthsInput = "target_past_sequence_lengths";
constexpr const char* kTargetBlockTableInput = "target_block_table";
constexpr const char* kTargetAttentionMetadataInput = "target_attention_metadata";

// Empty when ORTGENAI_DFLASH2_ADAPTIVE_GAMMA could not be read; zero when it is unset or out of range.
const std::optional<float>& Dflash2GammaOverride() {
  static const auto gamma = []() -> std::optional<float> {
    const auto value = GetEnv("ORTGENAI_DFLASH2_ADAPTIVE_GAMMA", kMaxEnvironmentVariableBytes);
    if (!value) return std::nullopt;
    const float parsed = std::strtof(value->c_str(), nullptr);
    return parsed > 0.1f && parsed < 10.0f ? parsed : 0.0f;
  }();
  return gamma;
}

void WarnSnapshotFailure(const char* operation, const std::system_error& error) noexcept {
  if (!g_log.enabled || !g_log.warning) return;
  try {
    Log("warning", "DFlash prefix snapshot %s failed; continuing without that snapshot: %s",
        operation, error.what());
  } catch (...) {
    // Diagnostics must not turn optional storage failures into drafter failures.
  }
}

void LogSnapshotTransfer(const char* operation, const PrefixSnapshotCache::Entry& entry,
                         std::chrono::steady_clock::time_point start) noexcept {
  if (!g_log.enabled) return;
  const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                           std::chrono::steady_clock::now() - start)
                           .count();
  try {
    Log("engine_snapshot_cache", "action=%s tier=%zu bytes=%zu elapsed_us=%lld",
        operation, static_cast<size_t>(entry.tier), entry.bytes, static_cast<long long>(elapsed));
  } catch (...) {
    // Diagnostics must not turn successful optional transfers into request failures.
  }
}

// The drafter's packed stream is [context rows of request 0, its block rows, context rows of
// request 1, ...]. PagedAttention derives each row's position from past_sequence_lengths plus its
// offset within the request, so the block rows land at the anchor's position and the ones after it.
struct PackedLayout {
  std::vector<int32_t> q_row_map;
  std::vector<int32_t> qkv_row_map;
  std::vector<int32_t> block_row_index;
  std::vector<int32_t> cumulative_sequence_lengths{0};
  std::vector<int32_t> past_sequence_lengths;
  int32_t max_query_len{};
  int32_t max_kv_len{};
  int32_t min_kv_len{std::numeric_limits<int32_t>::max()};
};

size_t CheckedAdd(size_t left, size_t right, std::string_view description) {
  if (right > std::numeric_limits<size_t>::max() - left) {
    throw std::runtime_error(std::string{description} + " exceeds the supported size range.");
  }
  return left + right;
}

size_t CheckedMultiply(size_t left, size_t right, std::string_view description) {
  if (left != 0 && right > std::numeric_limits<size_t>::max() / left) {
    throw std::runtime_error(std::string{description} + " exceeds the supported size range.");
  }
  return left * right;
}

int32_t CheckedMetadataValue(size_t value, std::string_view description) {
  if (value > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    throw std::runtime_error(
        std::string{description} + " exceeds the int32 attention metadata range.");
  }
  return static_cast<int32_t>(value);
}

TargetTokenSelection BuildIndependentDraftDistribution(
    const int32_t* candidate_ids, const float* logits, size_t top_k,
    float temperature, float top_p, float min_p) {
  TargetTokenSelection distribution;
  if (top_k == 0) {
    return distribution;
  }
  if (std::any_of(logits, logits + top_k, [](float score) { return std::isnan(score); }))
    return {};  // An unusable proposal row, not a failure of committed-feature ingestion.
  std::vector<size_t> sorted_indices(top_k);
  std::iota(sorted_indices.begin(), sorted_indices.end(), 0);
  std::stable_sort(sorted_indices.begin(), sorted_indices.end(),
                   [logits](size_t left, size_t right) {
                     return logits[left] > logits[right];
                   });
  const float max_logit = logits[sorted_indices.front()];
  std::vector<float> probabilities(top_k);
  float sum = 0.0f;
  for (size_t i = 0; i < top_k; ++i) {
    const float probability =
        std::exp((logits[sorted_indices[i]] - max_logit) / temperature);
    probabilities[i] = probability;
    sum += probability;
  }
  if (!(sum > 0.0f) || !std::isfinite(sum))
    return {};

  float cumulative = 0.0f;
  for (size_t i = 0; i < top_k; ++i) {
    const float probability = probabilities[i] / sum;
    const bool keep_min_p = probabilities[i] >= min_p * probabilities[0];
    const bool keep_top_p = cumulative < top_p;
    cumulative += probability;
    if (keep_min_p && keep_top_p) {
      distribution.indices.push_back(candidate_ids[sorted_indices[i]]);
      distribution.probs.push_back(probabilities[i]);
    }
  }
  const float kept_sum = std::accumulate(
      distribution.probs.begin(), distribution.probs.end(), 0.0f);
  if (!(kept_sum > 0.0f) || !std::isfinite(kept_sum))
    return {};
  for (float& probability : distribution.probs) {
    probability /= kept_sum;
  }
  return distribution;
}

void InheritProviderOptions(const Config::SessionOptions& parent,
                            Config::SessionOptions& child) {
  if (child.providers.empty()) {
    child.providers = parent.providers;
  }
  for (const auto& parent_provider : parent.provider_options) {
    auto child_provider = std::find_if(
        child.provider_options.begin(), child.provider_options.end(),
        [&parent_provider](const Config::ProviderOptions& provider) {
          return provider.name == parent_provider.name;
        });
    if (child_provider == child.provider_options.end()) {
      child.provider_options.push_back(parent_provider);
      continue;
    }
    if (!child_provider->device_filtering_options) {
      child_provider->device_filtering_options = parent_provider.device_filtering_options;
    }
    for (const auto& parent_option : parent_provider.options) {
      const bool overridden = std::any_of(
          child_provider->options.begin(), child_provider->options.end(),
          [&parent_option](const Config::NamedString& option) {
            return option.first == parent_option.first;
          });
      if (!overridden) {
        child_provider->options.push_back(parent_option);
      }
    }
  }
}

void RequireTensor(const ModelStateMetadata& metadata, const std::string& name,
                   bool input, ONNXTensorElementDataType type, size_t rank) {
  const bool present = input ? metadata.HasInput(name) : metadata.HasOutput(name);
  if (name.empty() || !present) {
    throw std::runtime_error(
        "model.dflash2 " + std::string{input ? "input '" : "output '"} + name + "' is missing.");
  }
  const auto actual_type = input ? metadata.GetInputDataType(name) : metadata.GetOutputDataType(name);
  const auto shape = input ? metadata.GetInputShape(name) : metadata.GetOutputShape(name);
  if (actual_type != type || shape.size() != rank) {
    throw std::runtime_error(
        "model.dflash2 " + std::string{input ? "input '" : "output '"} + name +
        "' has an incompatible type or rank.");
  }
}

// Whether the graph computes draft blocks of any length: its input_ids are [blocks, rows per block], not one row of ids.
bool HasAnyBlockRows(const ModelStateMetadata& metadata, const std::string& input_ids) {
  return metadata.HasInput(input_ids) && metadata.GetInputShape(input_ids).size() == 2;
}

}  // namespace

TargetTokenSelection BlockDrafterIndependentDraftDistribution(
    const int32_t* candidate_ids, const float* logits, size_t top_k,
    float temperature, float top_p, float min_p) {
  return BuildIndependentDraftDistribution(
      candidate_ids, logits, top_k, temperature, top_p, min_p);
}

void BlockDrafterSampleLatticePath(const BlockDrafterLattice& lattice, size_t steps, float temperature,
                                   int top_k, float top_p, std::mt19937& rng,
                                   std::vector<int32_t>& tokens,
                                   std::vector<TargetTokenSelection>& distributions) {
  const size_t width = lattice.top_k;
  if (width == 0 || lattice.scores.size() != lattice.candidate_ids.size() * width ||
      !(temperature > 0.0f)) {
    throw std::invalid_argument("A DFlash 2 lattice walk needs a well-formed lattice and temperature.");
  }
  steps = std::min(steps, lattice.Steps());
  const size_t keep_limit =
      top_k > 0 ? std::min(width, static_cast<size_t>(top_k)) : width;
  const bool truncate_top_p = top_p > 0.0f && top_p < 1.0f;
  tokens.clear();
  distributions.clear();
  tokens.reserve(steps);
  distributions.reserve(steps);
  std::vector<size_t> order(width);
  std::vector<float> probabilities(width);
  std::vector<float> weights;
  weights.reserve(width);
  size_t previous = 0;
  for (size_t step = 0; step < steps; ++step) {
    const float* row = lattice.scores.data() + (step * width + previous) * width;
    const int32_t* candidates = lattice.candidate_ids.data() + step * width;
    if (std::any_of(row, row + width, [](float score) { return std::isnan(score); }))
      throw std::runtime_error("A DFlash 2 lattice row has NaN scores.");
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(),
                     [row](size_t left, size_t right) { return row[left] > row[right]; });
    const float max_score = row[order.front()];
    float sum = 0.0f;
    for (size_t i = 0; i < keep_limit; ++i) {
      probabilities[i] = std::exp((row[order[i]] - max_score) / temperature);
      sum += probabilities[i];
    }
    if (!(sum > 0.0f) || !std::isfinite(sum)) {
      throw std::runtime_error("A DFlash 2 lattice row has non-finite scores.");
    }
    // Same retention rule as the target selection (normalize over top-k, then top-p), so q is
    // nonzero only where p can be.
    weights.clear();
    float cumulative = 0.0f;
    for (size_t i = 0; i < keep_limit; ++i) {
      if (truncate_top_p && !(cumulative < top_p)) break;
      const float probability = probabilities[i] / sum;
      cumulative += probability;
      weights.push_back(probability);
    }
    const float kept = std::accumulate(weights.begin(), weights.end(), 0.0f);
    if (!(kept > 0.0f) || !std::isfinite(kept))
      throw std::runtime_error("A DFlash 2 lattice row has an invalid probability total.");
    std::discrete_distribution<size_t> draw(weights.begin(), weights.end());
    const size_t chosen = draw(rng);

    TargetTokenSelection distribution;
    distribution.indices.reserve(weights.size());
    distribution.probs.reserve(weights.size());
    for (size_t i = 0; i < weights.size(); ++i) {
      distribution.indices.push_back(candidates[order[i]]);
      distribution.probs.push_back(weights[i] / kept);
    }
    tokens.push_back(candidates[order[chosen]]);
    distributions.push_back(std::move(distribution));
    previous = order[chosen];
  }
}

namespace {

// std::bit_cast for the C++17 builds (Android and GCC before 10, cmake/cxx_standard.cmake).
template <typename To, typename From>
inline To BitCast(const From& from) {
  static_assert(sizeof(To) == sizeof(From) && std::is_trivially_copyable_v<From>);
  To to;
  std::memcpy(&to, &from, sizeof(To));
  return to;
}

// exp(x) for x <= 0 with a relative error below 3e-7. Plain arithmetic, so the loops calling it vectorize.
inline float ExpNonPositive(float x) {
  x = x > -87.0f ? x : -87.0f;
  constexpr float kRound = 12582912.0f;  // 1.5 * 2^23: adding it leaves the nearest integer in the low mantissa bits
  const float shifted = x * 1.44269504f + kRound;
  const float n = shifted - kRound;
  const float r = (x - n * 0.693359375f) + n * 2.12194440e-4f;
  float poly = 1.0f / 720.0f;
  poly = poly * r + 1.0f / 120.0f;
  poly = poly * r + 1.0f / 24.0f;
  poly = poly * r + 1.0f / 6.0f;
  poly = poly * r + 0.5f;
  poly = poly * r + 1.0f;
  poly = poly * r + 1.0f;
  // Unsigned: the exponent is negative, and before C++20 a negative value must not be shifted left.
  const uint32_t exponent = BitCast<uint32_t>(shifted) - BitCast<uint32_t>(kRound);
  return BitCast<float>(BitCast<uint32_t>(poly) + (exponent << 23));
}

// Log-softmax of one lattice row's scores times `scale`; -inf for the scores that are not finite. False when none is.
// The rounding of the FP32 sum decides which of two paths with equal scores ranks first in a tree. Either choice is
// valid: verification keeps the target's distribution for any tree.
bool LatticeRowLogSoftmax(const float* row, size_t count, float scale, float* out) {
  constexpr float kMax = std::numeric_limits<float>::max();
  constexpr float kNegInf = -std::numeric_limits<float>::infinity();
  float row_max = kNegInf;
  for (size_t i = 0; i < count; ++i) {
    out[i] = row[i] > -0.5f * kMax && row[i] <= kMax ? row[i] : kNegInf;
    row_max = std::max(row_max, out[i]);
  }
  if (row_max == kNegInf) return false;
  constexpr size_t kLanes = 4;
  float sums[kLanes]{};
  size_t i = 0;
  for (; i + kLanes <= count; i += kLanes) {
    for (size_t lane = 0; lane < kLanes; ++lane) {
      out[i + lane] = (out[i + lane] - row_max) * scale;
      sums[lane] += ExpNonPositive(out[i + lane]);
    }
  }
  float sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
  for (; i < count; ++i) {
    out[i] = (out[i] - row_max) * scale;
    sum += ExpNonPositive(out[i]);
  }
  const float log_sum = std::log(sum);
  for (size_t j = 0; j < count; ++j) out[j] -= log_sum;
  return true;
}

}  // namespace

void BuildUbTreeProposal(const BlockDrafterLattice& lattice, int32_t anchor_token, size_t budget,
                         size_t supertree_width, float depth_bonus,
                         std::vector<int32_t>& out_tokens,
                         std::vector<int32_t>& out_parent_ids,
                         std::vector<int32_t>& out_depths,
                         float temperature,
                         std::vector<float>* out_log_probs,
                         std::vector<float>* out_scores) {
  const size_t candidate_k = lattice.top_k;
  const size_t depth_count = lattice.Steps();
  if (out_log_probs) out_log_probs->clear();
  if (out_scores) out_scores->clear();
  if (candidate_k == 0 || depth_count == 0 ||
      lattice.scores.size() != lattice.candidate_ids.size() * candidate_k || budget == 0) {
    out_tokens.clear();
    out_parent_ids.clear();
    out_depths.clear();
    return;
  }
  const float inv_temperature = temperature > 0.0f && std::isfinite(temperature) ? 1.0f / temperature : 1.0f;
  const size_t width = std::min(std::max<size_t>(1, supertree_width), candidate_k);
  const size_t max_nodes = 1 + depth_count * width;
  const size_t actual_budget = std::min(budget, max_nodes - 1);
  constexpr float neg_inf = -std::numeric_limits<float>::max();

  // Called on every speculative step, so the working vectors keep their capacity between calls.
  thread_local struct Scratch {
    std::vector<int32_t> tokens, parents, depths, frontier_nodes, next_frontier_nodes, old_to_new;
    std::vector<float> scores, log_probs, frontier_scores, frontier_log_probs, next_frontier_scores,
        next_frontier_log_probs, expanded_log_probs, edge_scores, edge_log_probs, kept_scores;
    std::vector<size_t> frontier_cands, next_frontier_cands, order;
    std::vector<std::pair<float, size_t>> expanded;
  } scratch;
  auto& tokens = scratch.tokens;
  auto& parents = scratch.parents;
  auto& depths = scratch.depths;
  auto& scores = scratch.scores;
  auto& log_probs = scratch.log_probs;  // at temperature 1
  tokens.assign(max_nodes, 0);
  parents.assign(max_nodes, -1);
  depths.assign(max_nodes, 0);
  scores.assign(max_nodes, neg_inf);
  log_probs.assign(max_nodes, 0.0f);
  tokens[0] = anchor_token;
  scores[0] = 0.0f;

  auto& frontier_nodes = scratch.frontier_nodes;
  auto& frontier_cands = scratch.frontier_cands;
  auto& frontier_scores = scratch.frontier_scores;
  auto& frontier_log_probs = scratch.frontier_log_probs;
  frontier_nodes.assign(width, 0);
  frontier_cands.assign(width, 0);
  frontier_scores.assign(width, neg_inf);
  frontier_log_probs.assign(width, 0.0f);
  frontier_scores[0] = 0.0f;

  auto& expanded = scratch.expanded;
  auto& expanded_log_probs = scratch.expanded_log_probs;
  auto& next_frontier_nodes = scratch.next_frontier_nodes;
  auto& next_frontier_cands = scratch.next_frontier_cands;
  auto& next_frontier_scores = scratch.next_frontier_scores;
  auto& next_frontier_log_probs = scratch.next_frontier_log_probs;
  auto& edge_scores = scratch.edge_scores;
  auto& edge_log_probs = scratch.edge_log_probs;  // at temperature 1
  edge_scores.resize(candidate_k);
  edge_log_probs.resize(candidate_k);
  expanded.reserve(width * candidate_k);
  expanded_log_probs.resize(width * candidate_k);
  auto& kept_scores = scratch.kept_scores;  // selection scores of the nodes picked so far
  kept_scores.clear();
  next_frontier_nodes.assign(width, 0);
  next_frontier_cands.assign(width, 0);
  next_frontier_scores.assign(width, neg_inf);
  next_frontier_log_probs.assign(width, 0.0f);

  float threshold = neg_inf;  // selection score of the budget-th best node so far
  for (size_t depth = 0; depth < depth_count; ++depth) {
    const float* depth_edges = lattice.scores.data() + depth * candidate_k * candidate_k;
    const int32_t* depth_cands = lattice.candidate_ids.data() + depth * candidate_k;
    const float min_score = threshold - depth_bonus * static_cast<float>(depth + 1);
    expanded.clear();
    for (size_t p = 0; p < width; ++p) {
      const float f_score = frontier_scores[p];
      if (!(f_score > neg_inf * 0.5f)) continue;
      // DFlash 2 emits raw logits, while UBTree emits log probabilities. Normalize both per predecessor.
      if (!LatticeRowLogSoftmax(depth_edges + frontier_cands[p] * candidate_k, candidate_k, inv_temperature,
                                edge_scores.data())) {
        continue;
      }
      const float* row_log_probs = edge_scores.data();
      if (inv_temperature != 1.0f) {
        LatticeRowLogSoftmax(depth_edges + frontier_cands[p] * candidate_k, candidate_k, 1.0f, edge_log_probs.data());
        row_log_probs = edge_log_probs.data();
      }
      for (size_t s = 0; s < candidate_k; ++s) {
        const float val = f_score + edge_scores[s];
        // An expansion below `min_score` ranks after `actual_budget` nodes, and so do its descendants.
        if (!(val > neg_inf * 0.5f) || val < min_score) continue;
        const size_t flat = p * candidate_k + s;
        expanded_log_probs[flat] = frontier_log_probs[p] + row_log_probs[s];
        expanded.emplace_back(val, flat);
      }
    }
    const auto better = [](const auto& a, const auto& b) {
      if (a.first != b.first) return a.first > b.first;
      return a.second < b.second;
    };
    // Only the best `width` expansions survive. Order just that prefix; a duplicate sibling sorts the rest below.
    size_t sorted = std::min(width, expanded.size());
    std::partial_sort(expanded.begin(), expanded.begin() + static_cast<std::ptrdiff_t>(sorted), expanded.end(),
                      better);
    const size_t start = 1 + depth * width;
    std::fill(next_frontier_nodes.begin(), next_frontier_nodes.end(), int32_t{0});
    std::fill(next_frontier_cands.begin(), next_frontier_cands.end(), size_t{0});
    std::fill(next_frontier_scores.begin(), next_frontier_scores.end(), neg_inf);
    std::fill(next_frontier_log_probs.begin(), next_frontier_log_probs.end(), 0.0f);
    size_t picked = 0;
    for (size_t idx = 0; idx < expanded.size() && picked < width; ++idx) {
      if (idx == sorted) {
        std::sort(expanded.begin() + static_cast<std::ptrdiff_t>(sorted), expanded.end(), better);
        sorted = expanded.size();
      }
      const float sc = expanded[idx].first;
      const size_t flat = expanded[idx].second;
      const size_t p_slot = flat / candidate_k;
      const size_t succ = flat % candidate_k;
      const int32_t p_node = frontier_nodes[p_slot];
      const int32_t tok = depth_cands[succ];
      bool dup_sibling = false;
      for (size_t prev = 0; prev < picked; ++prev) {
        if (parents[start + prev] == p_node && tokens[start + prev] == tok) {
          dup_sibling = true;
          break;
        }
      }
      if (dup_sibling) continue;
      parents[start + picked] = p_node;
      tokens[start + picked] = tok;
      depths[start + picked] = static_cast<int32_t>(depth + 1);
      scores[start + picked] = sc;
      log_probs[start + picked] = expanded_log_probs[flat];
      next_frontier_nodes[picked] = static_cast<int32_t>(start + picked);
      next_frontier_cands[picked] = succ;
      next_frontier_scores[picked] = sc;
      next_frontier_log_probs[picked] = expanded_log_probs[flat];
      ++picked;
    }
    frontier_nodes.swap(next_frontier_nodes);
    frontier_cands.swap(next_frontier_cands);
    frontier_scores.swap(next_frontier_scores);
    frontier_log_probs.swap(next_frontier_log_probs);
    if (picked == 0) break;
    // A node never outscores its parent, so once `actual_budget` nodes score at least t, a frontier node below t can
    // neither be selected nor have a selected descendant. Dropping it only skips work: at one depth the selection
    // score is the path score plus a common offset, so the dropped nodes' children could not have outranked a
    // selectable node for a beam slot.
    for (size_t slot = 0; slot < picked; ++slot) {
      kept_scores.push_back(frontier_scores[slot] + depth_bonus * static_cast<float>(depth + 1));
    }
    if (kept_scores.size() >= actual_budget) {
      std::nth_element(kept_scores.begin(), kept_scores.begin() + static_cast<std::ptrdiff_t>(actual_budget - 1),
                       kept_scores.end(), std::greater<float>());
      threshold = kept_scores[actual_budget - 1];
      for (size_t slot = 0; slot < picked; ++slot) {
        if (frontier_scores[slot] + depth_bonus * static_cast<float>(depth + 1) < threshold) {
          frontier_scores[slot] = neg_inf;
        }
      }
    }
  }

  auto& order = scratch.order;
  order.clear();
  for (size_t node = 1; node < max_nodes; ++node) {
    if (scores[node] > neg_inf * 0.5f && std::isfinite(scores[node])) {
      order.push_back(node);
    }
  }
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    const float adj_a = scores[a] + depth_bonus * static_cast<float>(depths[a]);
    const float adj_b = scores[b] + depth_bonus * static_cast<float>(depths[b]);
    return adj_a > adj_b;
  });
  const size_t selected_count = std::min(actual_budget, order.size());
  order.resize(selected_count);
  std::sort(order.begin(), order.end());

  auto& old_to_new = scratch.old_to_new;
  old_to_new.assign(max_nodes, -1);
  old_to_new[0] = 0;
  for (size_t i = 0; i < selected_count; ++i) {
    old_to_new[order[i]] = static_cast<int32_t>(i + 1);
  }

  out_tokens.resize(selected_count);
  out_parent_ids.resize(selected_count + 1);
  out_depths.resize(selected_count + 1);
  if (out_log_probs) out_log_probs->resize(selected_count);
  if (out_scores) out_scores->resize(selected_count);
  out_parent_ids[0] = -1;
  out_depths[0] = 0;
  for (size_t i = 0; i < selected_count; ++i) {
    const size_t old_node = order[i];
    out_tokens[i] = tokens[old_node];
    if (out_log_probs) (*out_log_probs)[i] = log_probs[old_node];
    if (out_scores) (*out_scores)[i] = scores[old_node] + depth_bonus * static_cast<float>(depths[old_node]);
    const int32_t old_parent = parents[old_node];
    const int32_t new_parent = (old_parent >= 0 && static_cast<size_t>(old_parent) < max_nodes)
                                   ? old_to_new[static_cast<size_t>(old_parent)]
                                   : -1;
    if (new_parent < 0 || static_cast<size_t>(new_parent) >= i + 1) {
      throw std::runtime_error("UBTree proposal violated prefix closure.");
    }
    out_parent_ids[i + 1] = new_parent;
    out_depths[i + 1] = depths[old_node];
  }
}

float UbTreeExpectedTokens(std::span<const float> log_probs) noexcept {
  float expected = 1.0f;
  for (const float log_prob : log_probs) expected += std::exp(log_prob);
  return expected;
}

void TrimUbTreeProposal(size_t budget, std::vector<int32_t>& tokens, std::vector<int32_t>& parent_ids,
                        std::vector<int32_t>& depths, std::vector<float>& log_probs, std::vector<float>& scores) {
  const size_t count = tokens.size();
  if (budget >= count) return;
  if (parent_ids.size() != count + 1 || depths.size() != count + 1 || log_probs.size() != count ||
      scores.size() != count) {
    throw std::logic_error("TrimUbTreeProposal requires BuildUbTreeProposal's per-node outputs.");
  }
  // Keep the `budget` best nodes as BuildUbTreeProposal would have selected them, in their original order. A node
  // never outranks its parent (log-probabilities and a non-positive depth bonus only lower a path's score), and ties
  // keep the earlier node, which a parent always is, so the kept set is a subtree.
  thread_local std::vector<size_t> rank;
  rank.resize(count);
  std::iota(rank.begin(), rank.end(), size_t{0});
  std::stable_sort(rank.begin(), rank.end(), [&](size_t a, size_t b) { return scores[a] > scores[b]; });
  rank.resize(budget);
  std::sort(rank.begin(), rank.end());
  thread_local std::vector<int32_t> old_to_new;
  old_to_new.assign(count + 1, -1);
  old_to_new[0] = 0;
  for (size_t i = 0; i < budget; ++i) {
    old_to_new[rank[i] + 1] = static_cast<int32_t>(i + 1);
  }
  for (size_t i = 0; i < budget; ++i) {
    const size_t old = rank[i];
    const int32_t parent = old_to_new[static_cast<size_t>(parent_ids[old + 1])];
    if (parent < 0 || static_cast<size_t>(parent) > i) {
      throw std::logic_error("A trimmed UBTree proposal must keep every kept node's parent.");
    }
    tokens[i] = tokens[old];
    parent_ids[i + 1] = parent;
    depths[i + 1] = depths[old + 1];
    log_probs[i] = log_probs[old];
    scores[i] = scores[old];
  }
  tokens.resize(budget);
  parent_ids.resize(budget + 1);
  depths.resize(budget + 1);
  log_probs.resize(budget);
  scores.resize(budget);
}

void RankUbTreeNodes(std::span<const std::vector<float>> scores, std::vector<std::pair<size_t, size_t>>& ranking) {
  ranking.clear();
  // The best node of every tree costs no throughput, and a request that is hard to predict falls less far behind.
  for (size_t tree = 0; tree < scores.size(); ++tree) {
    if (scores[tree].empty()) continue;
    const auto best = std::max_element(scores[tree].begin(), scores[tree].end());
    ranking.emplace_back(tree, static_cast<size_t>(best - scores[tree].begin()));
  }
  const auto first = static_cast<std::ptrdiff_t>(ranking.size());
  for (size_t i = 0; i < static_cast<size_t>(first); ++i) {
    const auto [tree, best] = ranking[i];
    for (size_t node = 0; node < scores[tree].size(); ++node) {
      if (node != best) ranking.emplace_back(tree, node);
    }
  }
  std::stable_sort(ranking.begin() + first, ranking.end(), [&](const auto& a, const auto& b) {
    return scores[a.first][a.second] > scores[b.first][b.second];
  });
}

bool IsAdaptiveUbTreeStep(const Config::Model::Dflash2& config, size_t request_count, size_t steady_verify_tokens,
                          size_t tokens_per_request) noexcept {
  if (config.tree_budget <= 0 || request_count != 1) return false;
  const auto& choices = config.verify_row_choices;
  if (!choices.empty()) {
    return std::find(choices.begin(), choices.end(), static_cast<int>(tokens_per_request)) != choices.end();
  }
  return config.adaptive_tree_budget > 0 && steady_verify_tokens == static_cast<size_t>(config.tree_budget) + 1 &&
         tokens_per_request == static_cast<size_t>(config.adaptive_tree_budget) + 1;
}

size_t EffectiveUbTreeDraftCap(const Config& config, size_t batch_size, int64_t committed_seq_len) {
  const auto& df_cfg = config.model.dflash2;
  if (df_cfg.tree_budget <= 0) {
    return static_cast<size_t>(df_cfg.num_draft_tokens);
  }
  size_t cap = static_cast<size_t>(df_cfg.tree_budget);
  if (batch_size > 1 && df_cfg.tree_budget_multibatch > 0) {
    cap = std::min(cap, static_cast<size_t>(df_cfg.tree_budget_multibatch));
  }
  if (batch_size == 1 && committed_seq_len >= 16384) {
    if (df_cfg.tree_budget_long_context > 0) {
      cap = std::min(cap, static_cast<size_t>(df_cfg.tree_budget_long_context));
    } else {
      static const bool long_kv_single_tile_enabled = []() {
        bool enabled = true;
        GetEnv("ORTGENAI_UBTREE_LONG_KV_SINGLE_TILE", enabled);
        return enabled;
      }();
      if (long_kv_single_tile_enabled) {
        const auto& dec_cfg = config.model.decoder;
        bool has_trellis = false;
        for (const auto& init : dec_cfg.shared_initializers) {
          if (init.name.find("trellis") != std::string::npos ||
              init.data_file.find("exl3") != std::string::npos) {
            has_trellis = true;
            break;
          }
        }
        if (has_trellis && dec_cfg.num_key_value_heads > 0 &&
            dec_cfg.num_attention_heads >= dec_cfg.num_key_value_heads) {
          const size_t group_size =
              static_cast<size_t>(dec_cfg.num_attention_heads / dec_cfg.num_key_value_heads);
          if (group_size > 0 && 64 / group_size >= 8) {
            cap = std::min(cap, (64 / group_size) - 1);
          }
        }
      }
    }
  }
  return cap;
}

void SampleUbTreeProposal(const BlockDrafterLattice& lattice, int32_t anchor_token, size_t budget,
                          size_t supertree_width, float depth_bonus,
                          float temperature, int top_k, float top_p,
                          std::mt19937& rng,
                          std::vector<int32_t>& out_tokens,
                          std::vector<int32_t>& out_parent_ids,
                          std::vector<int32_t>& out_depths,
                          std::vector<TargetTokenSelection>& out_distributions,
                          float tree_temperature,
                          float tail_temperature) {
  const size_t candidate_k = lattice.top_k;
  const size_t depth_count = lattice.Steps();
  out_tokens.clear();
  out_parent_ids.clear();
  out_depths.clear();
  out_distributions.clear();
  if (candidate_k == 0 || depth_count == 0 ||
      lattice.scores.size() != lattice.candidate_ids.size() * candidate_k || budget == 0 ||
      !(temperature > 0.0f) || !std::isfinite(temperature)) {
    return;
  }

  // Build the tree skeleton from the normalized selector rows.
  BuildUbTreeProposal(lattice, anchor_token, budget, supertree_width, depth_bonus,
                      out_tokens, out_parent_ids, out_depths, tree_temperature);
  const size_t node_count = out_tokens.size();
  if (node_count == 0) {
    return;
  }

  const size_t keep_limit =
      top_k > 0 ? std::min(candidate_k, static_cast<size_t>(top_k)) : candidate_k;
  const bool truncate_top_p = top_p > 0.0f && top_p < 1.0f;
  constexpr float neg_inf = -std::numeric_limits<float>::max();

  std::vector<std::vector<size_t>> children_of(node_count + 1);
  for (size_t v = 1; v <= node_count; ++v) {
    children_of[static_cast<size_t>(out_parent_ids[v])].push_back(v);
  }

  out_distributions.assign(node_count, TargetTokenSelection{});
  std::vector<size_t> node_cand_slot(node_count + 1, 0);

  std::vector<size_t> valid;
  std::vector<size_t> all_unique_slots;
  std::vector<size_t> base_slots;
  std::vector<int32_t> base_tokens;
  std::vector<float> base_probs;
  valid.reserve(candidate_k);
  all_unique_slots.reserve(candidate_k);
  base_slots.reserve(candidate_k);
  base_tokens.reserve(candidate_k);
  base_probs.reserve(candidate_k);

  for (size_t u = 0; u <= node_count; ++u) {
    const auto& kids = children_of[u];
    if (kids.empty()) {
      continue;
    }
    const size_t d = static_cast<size_t>(out_depths[u]);
    const size_t prev_slot = std::min(node_cand_slot[u], candidate_k - 1);
    if (d >= depth_count) {
      for (size_t child_v : kids) {
        const int32_t tok = out_tokens[child_v - 1];
        out_distributions[child_v - 1].indices = {tok};
        out_distributions[child_v - 1].probs = {1.0f};
      }
      continue;
    }

    const float* row = lattice.scores.data() + (d * candidate_k + prev_slot) * candidate_k;
    const int32_t* candidates = lattice.candidate_ids.data() + d * candidate_k;

    valid.clear();
    for (size_t s = 0; s < candidate_k; ++s) {
      if (std::isfinite(row[s]) && row[s] > neg_inf * 0.5f) {
        valid.push_back(s);
      }
    }
    std::stable_sort(valid.begin(), valid.end(), [row](size_t left, size_t right) {
      return row[left] > row[right];
    });

    all_unique_slots.clear();
    for (size_t slot : valid) {
      const int32_t tok = candidates[slot];
      bool seen = false;
      for (size_t prev : all_unique_slots) {
        if (candidates[prev] == tok) {
          seen = true;
          break;
        }
      }
      if (!seen) {
        all_unique_slots.push_back(slot);
      }
    }

    base_slots.clear();
    base_tokens.clear();
    base_probs.clear();
    const size_t top_n = std::min(all_unique_slots.size(), keep_limit);
    if (top_n > 0) {
      const float max_score = row[all_unique_slots.front()];
      std::vector<float> unnorm(top_n, 0.0f);
      float sum = 0.0f;
      for (size_t i = 0; i < top_n; ++i) {
        const float p = std::exp((row[all_unique_slots[i]] - max_score) / temperature);
        if (std::isfinite(p) && p > 0.0f) {
          unnorm[i] = p;
          sum += p;
        }
      }
      if (sum > 0.0f && std::isfinite(sum)) {
        float cumulative = 0.0f;
        float kept = 0.0f;
        for (size_t i = 0; i < top_n; ++i) {
          if (truncate_top_p && i > 0 && !(cumulative < top_p)) break;
          const float probability = unnorm[i] / sum;
          cumulative += probability;
          if (probability > 0.0f) {
            base_slots.push_back(all_unique_slots[i]);
            base_tokens.push_back(candidates[all_unique_slots[i]]);
            base_probs.push_back(probability);
            kept += probability;
          }
        }
        if (kept > 0.0f && std::isfinite(kept)) {
          for (float& p : base_probs) {
            p /= kept;
          }
        } else {
          base_slots.clear();
          base_tokens.clear();
          base_probs.clear();
        }
      }
    }

    const size_t k = kids.size();
    const size_t s_count = base_tokens.size();
    if (s_count > k) {
      // Hybrid SpecInfer: first (k - 1) children are deterministic point-mass top-(k - 1) branches
      // (preserving zero TV loss on top modes and exact UBTree subtrees), and the k-th child is
      // sampled stochastically from the normalized conditional tail over the remaining candidates.
      for (size_t j = 0; j + 1 < k; ++j) {
        const size_t child_v = kids[j];
        const int32_t tok = base_tokens[j];
        out_tokens[child_v - 1] = tok;
        out_distributions[child_v - 1].indices = {tok};
        out_distributions[child_v - 1].probs = {1.0f};
        node_cand_slot[child_v] = base_slots[j];
      }

      const size_t tail_begin = k - 1;
      TargetTokenSelection tail_dist;
      tail_dist.indices.reserve(s_count - tail_begin);
      tail_dist.probs.reserve(s_count - tail_begin);
      // The tail is drawn at the turn's temperature times tail_temperature: base_probs[idx] is proportional to
      // exp(score / temperature), so its power 1 / tail_temperature is proportional to the sharpened probability.
      const float tail_exponent =
          tail_temperature > 0.0f && std::isfinite(tail_temperature) ? 1.0f / tail_temperature : 1.0f;
      float tail_sum = 0.0f;
      for (size_t idx = tail_begin; idx < s_count; ++idx) {
        const float p = tail_exponent == 1.0f ? base_probs[idx]
                                              : std::pow(base_probs[idx] / base_probs[tail_begin], tail_exponent);
        tail_dist.indices.push_back(base_tokens[idx]);
        tail_dist.probs.push_back(p);
        tail_sum += p;
      }
      const size_t last_v = kids[k - 1];
      if (tail_sum > 0.0f && std::isfinite(tail_sum)) {
        for (float& p : tail_dist.probs) {
          p /= tail_sum;
        }
        std::discrete_distribution<size_t> draw(tail_dist.probs.begin(), tail_dist.probs.end());
        const size_t drawn = draw(rng);
        const size_t chosen_idx = tail_begin + drawn;
        out_tokens[last_v - 1] = base_tokens[chosen_idx];
        out_distributions[last_v - 1] = std::move(tail_dist);
        node_cand_slot[last_v] = base_slots[chosen_idx];
      } else {
        const int32_t tok = base_tokens[tail_begin];
        out_tokens[last_v - 1] = tok;
        out_distributions[last_v - 1].indices = {tok};
        out_distributions[last_v - 1].probs = {1.0f};
        node_cand_slot[last_v] = base_slots[tail_begin];
      }
    } else {
      // Support size <= k: cover every active base candidate deterministically, then fill any
      // remaining sibling slots with the next distinct candidates from the row.
      size_t assigned = 0;
      for (; assigned < s_count && assigned < k; ++assigned) {
        const size_t child_v = kids[assigned];
        const int32_t tok = base_tokens[assigned];
        out_tokens[child_v - 1] = tok;
        out_distributions[child_v - 1].indices = {tok};
        out_distributions[child_v - 1].probs = {1.0f};
        node_cand_slot[child_v] = base_slots[assigned];
      }
      size_t extra_cursor = 0;
      for (; assigned < k; ++assigned) {
        const size_t child_v = kids[assigned];
        size_t chosen_slot = 0;
        int32_t chosen_tok = out_tokens[child_v - 1];
        while (extra_cursor < all_unique_slots.size()) {
          const size_t cand_slot = all_unique_slots[extra_cursor++];
          const int32_t cand_tok = candidates[cand_slot];
          bool already_used = false;
          for (size_t prev_j = 0; prev_j < assigned; ++prev_j) {
            if (out_tokens[kids[prev_j] - 1] == cand_tok) {
              already_used = true;
              break;
            }
          }
          if (!already_used) {
            chosen_slot = cand_slot;
            chosen_tok = cand_tok;
            break;
          }
        }
        out_tokens[child_v - 1] = chosen_tok;
        out_distributions[child_v - 1].indices = {chosen_tok};
        out_distributions[child_v - 1].probs = {1.0f};
        node_cand_slot[child_v] = chosen_slot;
      }
    }
  }
}

void BlockDrafterLatticeGreedyConfidence(const BlockDrafterLattice& lattice, size_t steps,
                                         std::vector<float>& confidence) {
  confidence.clear();
  const size_t width = lattice.top_k;
  if (width == 0 || lattice.scores.size() != lattice.candidate_ids.size() * width) return;
  steps = std::min(steps, lattice.Steps());
  confidence.reserve(steps);
  size_t previous = 0;
  for (size_t step = 0; step < steps; ++step) {
    const float* row = lattice.scores.data() + (step * width + previous) * width;
    const size_t best = static_cast<size_t>(std::max_element(row, row + width) - row);
    float denom = 0.0f;
    for (size_t i = 0; i < width; ++i) {
      denom += std::exp(row[i] - row[best]);
    }
    confidence.push_back(denom > 0.0f && std::isfinite(denom) ? 1.0f / denom : 0.0f);
    previous = best;
  }
}

int32_t VerifyTreeNodeChildren(std::span<const int32_t> target_ids, std::span<const float> target_probs,
                               std::span<const int32_t> child_tokens,
                               std::span<const TargetTokenSelection* const> children_q,
                               const std::function<float()>& uniform, int& accepted_child) {
  if (target_ids.empty() || target_ids.size() != target_probs.size() || child_tokens.size() != children_q.size()) {
    throw std::invalid_argument("Tree node verification needs a target distribution and one proposal per child.");
  }
  RequireSampleableProbabilities(target_probs);
  std::vector<int32_t> ids(target_ids.begin(), target_ids.end());
  std::vector<float> p(target_probs.begin(), target_probs.end());
  std::vector<float> residual(p.size());
  std::unordered_map<int32_t, float> q_mass;
  accepted_child = -1;
  for (size_t c = 0; c < child_tokens.size(); ++c) {
    const TargetTokenSelection& q = *children_q[c];
    const int32_t x = child_tokens[c];
    q_mass.clear();
    for (size_t i = 0; i < q.indices.size(); ++i) q_mass[q.indices[i]] += q.probs[i];
    const auto drafted = q_mass.find(x);
    const float q_x = drafted == q_mass.end() ? 0.0f : drafted->second;
    float p_x = 0.0f;
    for (size_t i = 0; i < ids.size(); ++i) {
      if (ids[i] == x) p_x += p[i];
    }
    if (q_x > 0.0f && uniform() < std::min(1.0f, p_x / q_x)) {
      accepted_child = static_cast<int>(c);
      return x;
    }
    float total = 0.0f;
    for (size_t i = 0; i < ids.size(); ++i) {
      // Most children are point masses on x, and the target's support can be the whole vocabulary: skip the hashing.
      float mass = 0.0f;
      if (q_mass.size() == 1) {
        if (ids[i] == q_mass.begin()->first) mass = q_mass.begin()->second;
      } else if (const auto found = q_mass.find(ids[i]); found != q_mass.end()) {
        mass = found->second;
      }
      residual[i] = std::max(0.0f, p[i] - mass);
      total += residual[i];
    }
    // p == q (up to rounding) leaves no residual: a rejection then has probability zero, so keep p.
    if (!(total > 0.0f)) continue;
    for (size_t i = 0; i < ids.size(); ++i) p[i] = residual[i] / total;
  }
  float total = 0.0f;
  for (const float mass : p) total += mass;
  const float u = uniform() * total;
  float cumulative = 0.0f;
  size_t last = 0;
  for (size_t i = 0; i < ids.size(); ++i) {
    if (!(p[i] > 0.0f)) continue;
    last = i;
    cumulative += p[i];
    if (u < cumulative) return ids[i];
  }
  return ids[last];  // rounding left u at the end of the distribution
}

size_t BlockDrafterDraftWidth(size_t capability_limit, size_t configured_limit,
                              size_t sequence_length_after_step, size_t sequence_limit,
                              size_t remaining_turn_tokens_after_step) {
  const size_t sequence_capacity =
      sequence_length_after_step < sequence_limit &&
              sequence_limit - sequence_length_after_step > 1
          ? sequence_limit - sequence_length_after_step - 1
          : 0;
  const size_t turn_capacity =
      remaining_turn_tokens_after_step > 1 ? remaining_turn_tokens_after_step - 1 : 0;
  return std::min({capability_limit, configured_limit, sequence_capacity, turn_capacity});
}

size_t BlockDrafterBlockRows(size_t block_size, size_t max_drafts) noexcept {
  for (const size_t rows : {size_t{4}, size_t{6}, size_t{8}, size_t{12}}) {
    if (max_drafts < rows && rows < block_size) return rows;
  }
  return block_size;
}

size_t BlockDrafterGraphBlockTableColumnLimit(size_t context_length, size_t paged_block_size,
                                              size_t query_block_size) {
  if (context_length == 0 || paged_block_size == 0 || query_block_size == 0) {
    throw std::runtime_error("DFlash 2 graph block-table geometry must be positive.");
  }
  const size_t context_blocks = (context_length - 1) / paged_block_size + 1;
  const size_t query_spill_blocks = (query_block_size - 1) / paged_block_size + 1;
  return CheckedAdd(context_blocks, query_spill_blocks,
                    "DFlash 2 captured block-table columns");
}

std::unique_ptr<Config> CreateBlockDrafterConfig(const Config& config) {
  const auto& dflash2 = config.model.dflash2;
  if (config.model.mtp.IsEnabled()) {
    throw std::runtime_error(
        "An Engine model cannot configure both model.mtp and model.dflash2.");
  }
  if (dflash2.filename.empty()) {
    throw std::runtime_error("model.dflash2.filename is required to create a DFlash 2 drafter.");
  }
  if (dflash2.num_hidden_layers <= 0 || dflash2.num_key_value_heads <= 0 || dflash2.head_size <= 0 ||
      dflash2.block_size <= 1 || dflash2.num_draft_tokens <= 0 || dflash2.selector_top_k <= 0) {
    throw std::runtime_error("model.dflash2 geometry must be positive and describe a block of >1 token.");
  }
  const int expected_draft_tokens = dflash2.block_size - (dflash2.is_dspark ? 0 : 1);
  if (dflash2.num_draft_tokens != expected_draft_tokens) {
    throw std::runtime_error(dflash2.is_dspark
                                 ? "model.dspark.num_draft_tokens must be block_size."
                                 : "model.dflash2.num_draft_tokens must be block_size - 1.");
  }
  if (!dflash2.is_dspark && !dflash2.is_ubtree && dflash2.sliding_window < 0) {
    throw std::runtime_error("model.dflash2.sliding_window must be non-negative.");
  }
  // Every non-anchor query row feeds this id straight into the drafter's embedding lookup, so an
  // out-of-range value is either a crash or silently meaningless drafts.
  if (config.model.vocab_size <= 0) {
    throw std::runtime_error(
        "model.vocab_size must be positive to validate model.dflash2.mask_token_id.");
  }
  if (dflash2.mask_token_id < 0 || dflash2.mask_token_id >= config.model.vocab_size) {
    throw std::runtime_error(
        "model.dflash2.mask_token_id must be a valid token id in [0, model.vocab_size).");
  }
  if (dflash2.run_options) {
    for (const auto& [name, value] : *dflash2.run_options) {
      if (name == "disable_synchronize_execution_providers" && value == "1") {
        throw std::runtime_error(
            "model.dflash2.run_options cannot disable execution-provider synchronization.");
      }
    }
  }

  auto projected = std::make_unique<Config>(config);
  // The projection inherits the target's already-resolved settings. Its runtime profiles describe
  // the target package, and replaying one while constructing the drafter would let a decoder
  // filename overlay replace the drafter graph, so the drafter never re-applies them.
  projected->runtime_profiles.clear();
  auto& decoder = projected->model.decoder;
  decoder.filename = dflash2.filename;
  // The drafter binds its own native cache, not the target's runtime format/side planes.
  decoder.kv_cache.reset();
  if (dflash2.session_options) {
    decoder.session_options = *dflash2.session_options;
    InheritProviderOptions(config.model.decoder.session_options,
                           decoder.session_options);
  }
  const auto target_vmm_policy =
      ElasticKvMoeCoordinator::ResolveConfigPolicy(config.model.decoder.session_options.config_entries);
  const bool drafter_has_explicit_vmm = std::any_of(
      decoder.session_options.config_entries.begin(),
      decoder.session_options.config_entries.end(),
      [](const Config::NamedString& entry) {
        return entry.first == ElasticKvMoeCoordinator::kVmmDemandPagingSessionKey;
      });
  if (!drafter_has_explicit_vmm && target_vmm_policy.vmm_enabled) {
    decoder.session_options.config_entries.emplace_back(
        ElasticKvMoeCoordinator::kVmmDemandPagingSessionKey, "1");
  }
  decoder.run_options = dflash2.run_options;
  decoder.shared_initializers = dflash2.shared_initializers;
  decoder.gguf_initializers = dflash2.gguf_initializers;
  decoder.num_hidden_layers = dflash2.num_hidden_layers;
  decoder.num_key_value_heads = dflash2.num_key_value_heads;
  decoder.head_size = dflash2.head_size;
  // The drafter owns its own K/V pool and never builds a PagedKeyValueCache, so the target's paged
  // scale templates must not survive into the projected decoder config.
  decoder.inputs.past_key_scale_names.clear();
  decoder.inputs.past_value_scale_names.clear();
  decoder.outputs.present_key_scale_names.clear();
  decoder.outputs.present_value_scale_names.clear();
  decoder.state_groups.reset();
  decoder.sliding_window.reset();
  return projected;
}

ONNXTensorElementDataType ValidateBlockDrafterModelCompatibility(
    const Config& config,
    const ModelStateMetadata& target_metadata,
    const ModelStateMetadata& drafter_metadata,
    size_t paged_block_size) {
  const auto& dflash2 = config.model.dflash2;
  // Dflash2Drafter::AllocateCache() builds one unquantized K/V tensor pair per layer and binds only
  // past_key_names/past_value_names, so a configured scale template would silently leave a drafter
  // graph input unbound. Reject it here rather than at session run time.
  for (const auto* scale_template : {&dflash2.inputs.past_key_scale_names,
                                     &dflash2.inputs.past_value_scale_names,
                                     &dflash2.outputs.present_key_scale_names,
                                     &dflash2.outputs.present_value_scale_names}) {
    if (!scale_template->empty()) {
      throw std::runtime_error(
          "A per-token quantized block-drafter cache is not supported: remove the "
          "model.dflash2 scale name templates.");
    }
  }
  const auto& target_aux_output = dflash2.main_aux_hidden_states;
  if (target_aux_output.empty() || !target_metadata.HasOutput(target_aux_output)) {
    throw std::runtime_error(
        "model.dflash2.main_aux_hidden_states must name a main-model output.");
  }

  const auto& drafter_aux_input = dflash2.inputs.aux_hidden_states;
  if (drafter_aux_input.empty() || !drafter_metadata.HasInput(drafter_aux_input)) {
    throw std::runtime_error(
        "model.dflash2.inputs.aux_hidden_states must name a drafter-model input.");
  }

  const auto target_aux_shape = target_metadata.GetOutputShape(target_aux_output);
  const auto drafter_aux_shape = drafter_metadata.GetInputShape(drafter_aux_input);
  if (target_aux_shape.size() != 2 || target_aux_shape[0] >= 0 || target_aux_shape[1] <= 0 ||
      drafter_aux_shape.size() != 2 || drafter_aux_shape[0] >= 0 || drafter_aux_shape[1] <= 0 ||
      target_aux_shape[1] != drafter_aux_shape[1]) {
    throw std::runtime_error(
        "DFlash 2 requires matching 2-D auxiliary hidden-state tensors with dynamic rows and a "
        "static width.");
  }
  if (target_metadata.GetOutputDataType(target_aux_output) !=
      drafter_metadata.GetInputDataType(drafter_aux_input)) {
    throw std::runtime_error(
        "DFlash 2 requires matching auxiliary hidden-state tensor types.");
  }

  const auto& inputs = dflash2.inputs;
  std::unordered_set<std::string> input_names;
  for (const auto* name : {&inputs.q_row_map, &inputs.qkv_row_map,
                           &inputs.block_row_index, &inputs.cumulative_sequence_lengths,
                           &inputs.past_sequence_lengths}) {
    // A drafter that projects Q from the same packed rows as K/V has no use for `q_row_map`.
    if (name == &inputs.q_row_map && !drafter_metadata.HasInput(*name)) continue;
    RequireTensor(drafter_metadata, *name, true, Ort::TypeToTensorType<int32_t>, 1);
    if (drafter_metadata.GetInputShape(*name)[0] >= 0 || !input_names.insert(*name).second) {
      throw std::runtime_error(
          "model.dflash2 packed vector inputs must have dynamic lengths and unique names.");
    }
  }
  if (!inputs.anchor_row_index.empty()) {
    RequireTensor(drafter_metadata, inputs.anchor_row_index, true, Ort::TypeToTensorType<int32_t>, 1);
    if (drafter_metadata.GetInputShape(inputs.anchor_row_index)[0] >= 0 ||
        !input_names.insert(inputs.anchor_row_index).second) {
      throw std::runtime_error(
          "model.dflash2 anchor_row_index must have a dynamic length and a unique name.");
    }
  }
  const bool any_block_rows = HasAnyBlockRows(drafter_metadata, inputs.input_ids);
  RequireTensor(drafter_metadata, inputs.input_ids, true,
                Ort::TypeToTensorType<int64_t>, any_block_rows ? 2 : 1);
  const auto input_ids_shape = drafter_metadata.GetInputShape(inputs.input_ids);
  if (std::any_of(input_ids_shape.begin(), input_ids_shape.end(), [](int64_t dimension) { return dimension >= 0; }) ||
      !input_names.insert(inputs.input_ids).second) {
    throw std::runtime_error(
        "model.dflash2 input_ids must have a dynamic length and a unique name.");
  }
  if (any_block_rows && dflash2.is_dspark) {
    throw std::runtime_error("A DSpark drafter computes whole blocks: its input_ids must have rank 1.");
  }
  RequireTensor(drafter_metadata, inputs.block_table, true,
                Ort::TypeToTensorType<int32_t>, 2);
  const auto block_table_shape = drafter_metadata.GetInputShape(inputs.block_table);
  if (block_table_shape[0] >= 0 || block_table_shape[1] >= 0 ||
      !input_names.insert(inputs.block_table).second) {
    throw std::runtime_error(
        "model.dflash2 block_table must have two dynamic dimensions and a unique name.");
  }
  if (!inputs.attention_metadata.empty()) {
    RequireTensor(drafter_metadata, inputs.attention_metadata, true,
                  Ort::TypeToTensorType<int32_t>, 1);
    const auto metadata_shape = drafter_metadata.GetInputShape(inputs.attention_metadata);
    if (metadata_shape[0] != 3 || !input_names.insert(inputs.attention_metadata).second) {
      throw std::runtime_error(
          "model.dflash2 attention_metadata must contain three values and have a unique name.");
    }
  }
  if (!input_names.insert(inputs.aux_hidden_states).second) {
    throw std::runtime_error("model.dflash2 input names must be unique.");
  }
  if (!config.model.embedding.filename.empty() &&
      (inputs.embeddings.empty() || !input_names.insert(inputs.embeddings).second)) {
    throw std::runtime_error("model.dflash2 embedding input must have a unique non-empty name.");
  }

  ONNXTensorElementDataType cache_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  std::unordered_set<std::string> cache_output_names;
  for (int layer = 0; layer < dflash2.num_hidden_layers; ++layer) {
    const std::array<std::pair<std::string, std::string>, 2> cache_names{
        std::pair{ComposeKeyValueName(dflash2.inputs.past_key_names, layer),
                  ComposeKeyValueName(dflash2.outputs.present_key_names, layer)},
        std::pair{ComposeKeyValueName(dflash2.inputs.past_value_names, layer),
                  ComposeKeyValueName(dflash2.outputs.present_value_names, layer)}};
    for (const auto& [input_name, output_name] : cache_names) {
      if (!input_names.insert(input_name).second ||
          !cache_output_names.insert(output_name).second) {
        throw std::runtime_error("DFlash 2 cache input and output names must be unique.");
      }
      if (!drafter_metadata.HasInput(input_name) || !drafter_metadata.HasOutput(output_name)) {
        throw std::runtime_error("DFlash 2 requires every configured cache input and output.");
      }
      const auto input_shape = drafter_metadata.GetInputShape(input_name);
      const auto output_shape = drafter_metadata.GetOutputShape(output_name);
      const auto valid_shape = [&](const std::vector<int64_t>& shape) {
        return shape.size() == 4 && shape[0] < 0 &&
               shape[1] == static_cast<int64_t>(paged_block_size) &&
               shape[2] == dflash2.num_key_value_heads && shape[3] == dflash2.head_size;
      };
      if (!valid_shape(input_shape) || !valid_shape(output_shape) || input_shape != output_shape) {
        throw std::runtime_error(
            "DFlash 2 cache tensors must have matching 4-D paged-cache geometry.");
      }
      const auto input_type = drafter_metadata.GetInputDataType(input_name);
      const auto output_type = drafter_metadata.GetOutputDataType(output_name);
      const bool supported_type = input_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
                                  input_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 ||
                                  input_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16 ||
                                  input_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 ||
                                  input_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN;
      if (input_type != output_type ||
          (cache_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED && input_type != cache_type) ||
          !supported_type) {
        throw std::runtime_error(
            "DFlash 2 cache tensors must have one supported floating-point element type.");
      }
      cache_type = input_type;
    }
  }

  const auto& candidate_ids = dflash2.outputs.candidate_ids;
  const auto& scores = dflash2.outputs.scores;
  if (!cache_output_names.insert(candidate_ids).second ||
      !cache_output_names.insert(scores).second ||
      !drafter_metadata.HasOutput(candidate_ids) || !drafter_metadata.HasOutput(scores)) {
    throw std::runtime_error(
        "DFlash 2 requires unique configured candidate, score, and cache outputs.");
  }
  const auto candidate_shape = drafter_metadata.GetOutputShape(candidate_ids);
  const auto score_shape = drafter_metadata.GetOutputShape(scores);
  const auto valid_drafts = [&](int64_t drafts) {
    return any_block_rows ? drafts < 0 : drafts == dflash2.num_draft_tokens;
  };
  if (drafter_metadata.GetOutputDataType(candidate_ids) != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 ||
      candidate_shape.size() != 3 || candidate_shape[0] >= 0 || !valid_drafts(candidate_shape[1]) ||
      candidate_shape[2] != dflash2.selector_top_k ||
      drafter_metadata.GetOutputDataType(scores) != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
      score_shape.size() != 4 || score_shape[0] >= 0 ||
      candidate_shape[0] != score_shape[0] || !valid_drafts(score_shape[1]) ||
      score_shape[2] != dflash2.selector_top_k || score_shape[3] != dflash2.selector_top_k) {
    throw std::runtime_error(
        "DFlash 2 candidate and score outputs do not match the configured lattice geometry.");
  }
  return cache_type;
}

BlockDrafterModel::BlockDrafterModel(std::unique_ptr<Config> config, OrtEnv& ort_env,
                                     std::shared_ptr<CpuEmbedding> cpu_embedding,
                                     const std::function<void(OrtSessionOptions&)>& configure_session_options,
                                     bool is_session_recreation)
    : Model{std::move(config)}, cpu_embedding_{std::move(cpu_embedding)} {
  if (configure_session_options && session_options_) {
    configure_session_options(*session_options_);
  }
  session_ = CreateSession(ort_env, config_->model.decoder.filename, session_options_.get(), is_session_recreation);
  session_info_.Add(*session_);
  if (cpu_embedding_) {
    cpu_embedding_->ValidateConsumer(session_info_, config_->model.dflash2.inputs.embeddings);
  } else if (!config_->model.embedding.filename.empty()) {
    throw std::runtime_error("DFlash CPU embedding requires the target's shared embedding session.");
  }
}

std::unique_ptr<State> BlockDrafterModel::CreateState(DeviceSpan<int32_t>, const GeneratorParams&) const {
  throw std::logic_error("The DFlash 2 drafter is driven by the Engine and has no State.");
}

bool BlockDrafterModel::UsesAmdgpuKvCache() const {
  return p_device_kvcache_->GetType() == DeviceType::AMDGPU;
}

BlockDrafter::CacheDescription BlockDrafter::DescribeCache(const Config& config) {
  const auto& drafter = config.model.dflash2;
  if (drafter.filename.empty()) return {};
  CacheDescription description;
  description.layout = drafter.sliding_window > 0 ? CacheDescription::Layout::Ring
                                                  : CacheDescription::Layout::TargetSized;
  if (drafter.is_dspark) {
    description.unsupported_prefix_reason =
        "Prefix caching does not yet support an Engine-hosted DSpark drafter.";
  } else if (drafter.is_ubtree) {
    description.unsupported_prefix_reason =
        "Prefix caching does not yet support an Engine-hosted UBTree drafter.";
  } else if (drafter.sliding_window < 0) {
    description.unsupported_prefix_reason = "Block-drafter prefix caching requires a non-negative sliding window.";
  } else {
    description.prefix_reuse = description.layout == CacheDescription::Layout::Ring
                                   ? CacheDescription::PrefixReuse::Snapshot
                                   : CacheDescription::PrefixReuse::TargetBlocks;
  }
  return description;
}

size_t BlockDrafter::BytesPerBlock(const Config& config, size_t paged_block_size,
                                   ONNXTensorElementDataType cache_type) {
  const auto& dflash2 = config.model.dflash2;
  if (dflash2.filename.empty()) {
    return 0;
  }
  size_t elements = CheckedMultiply(size_t{2}, static_cast<size_t>(dflash2.num_hidden_layers),
                                    "DFlash 2 cache elements");
  elements = CheckedMultiply(elements, paged_block_size, "DFlash 2 cache elements");
  elements = CheckedMultiply(elements, static_cast<size_t>(dflash2.num_key_value_heads),
                             "DFlash 2 cache elements");
  elements = CheckedMultiply(elements, static_cast<size_t>(dflash2.head_size),
                             "DFlash 2 cache elements");
  return CheckedMultiply(elements, Ort::SizeOf(cache_type), "DFlash 2 cache bytes");
}

size_t BlockDrafter::PoolBlocks(const Config& config, size_t paged_block_size,
                                size_t max_batch_size, bool uses_amdgpu_kv_cache) {
  const auto& dflash2 = config.model.dflash2;
  if (DescribeCache(config).layout != CacheDescription::Layout::Ring) {
    // Full attention is sized against the target's block count through BytesPerBlock().
    return 0;
  }
  if (paged_block_size == 0) {
    throw std::runtime_error("The DFlash 2 paged cache block size must be positive.");
  }
  // The window bounds what a query block can ever read, so a request only needs a ring long enough
  // to hold that window plus the block itself, whatever its context length.
  size_t positions = CheckedAdd(
      static_cast<size_t>(dflash2.sliding_window),
      CheckedMultiply(size_t{2}, static_cast<size_t>(dflash2.block_size),
                      "DFlash 2 cache ring positions"),
      "DFlash 2 cache ring positions");
  if (uses_amdgpu_kv_cache) {
    // HIP computes the discarded context queries too. Preserve their live history
    // while appending the largest ingest (window + block), not just the final block.
    positions = CheckedAdd(
        positions,
        CheckedAdd(static_cast<size_t>(dflash2.sliding_window),
                   static_cast<size_t>(dflash2.block_size), "AMDGPU drafter ingest"),
        "AMDGPU drafter ring positions");
  }
  const size_t rounded_blocks = positions / paged_block_size +
                                static_cast<size_t>(positions % paged_block_size != 0);
  const size_t ring = CheckedAdd(rounded_blocks, size_t{1}, "DFlash 2 cache ring blocks");
  return CheckedMultiply(std::max(max_batch_size, size_t{1}), ring,
                         "DFlash 2 cache block count");
}

size_t BlockDrafter::PoolBytes(const Config& config, size_t paged_block_size,
                               size_t pool_blocks, ONNXTensorElementDataType cache_type) {
  return CheckedMultiply(pool_blocks, BytesPerBlock(config, paged_block_size, cache_type),
                         "Block-drafter cache bytes");
}

size_t BlockDrafter::PrefixCheckpointBytes(const Config& config, size_t paged_block_size,
                                           ONNXTensorElementDataType cache_type,
                                           bool uses_amdgpu_kv_cache) {
  return PoolBytes(config, paged_block_size,
                   PoolBlocks(config, paged_block_size, 1, uses_amdgpu_kv_cache), cache_type);
}

size_t BlockDrafter::FullAttentionPoolBlocks(size_t target_blocks, size_t paged_block_size,
                                             size_t query_block_size,
                                             size_t max_batch_size) {
  if (paged_block_size == 0 || query_block_size == 0) {
    throw std::runtime_error("DFlash 2 block sizes must be positive.");
  }
  const size_t spill_blocks = (query_block_size - 1) / paged_block_size + 1;
  return CheckedAdd(
      target_blocks,
      CheckedMultiply(max_batch_size, spill_blocks, "DFlash 2 query spill blocks"),
      "DFlash 2 full-attention cache pool blocks");
}

size_t BlockDrafter::FullAttentionReservedBytes(size_t paged_block_size,
                                                size_t query_block_size,
                                                size_t max_batch_size,
                                                size_t bytes_per_block) {
  const size_t spill_blocks = FullAttentionPoolBlocks(
      0, paged_block_size, query_block_size, max_batch_size);
  return CheckedMultiply(spill_blocks, bytes_per_block,
                         "DFlash 2 query spill bytes");
}

size_t BlockDrafter::EmbeddingReservedBytes(size_t max_batch_size, size_t query_block_size,
                                            size_t hidden_size, ONNXTensorElementDataType type) {
  const size_t rows = CheckedMultiply(max_batch_size, query_block_size, "DFlash 2 embedding rows");
  const size_t elements = CheckedMultiply(rows, hidden_size, "DFlash 2 embedding elements");
  const size_t bytes = CheckedMultiply(elements, Ort::SizeOf(type), "DFlash 2 embedding bytes");
  return CheckedMultiply(bytes, 3, "DFlash 2 embedding growth reservation");
}

BlockDrafter::BlockDrafter(std::shared_ptr<BlockDrafterModel> model, size_t paged_block_size,
                           size_t num_blocks, size_t max_requests, bool fixed_single_request)
    : fixed_single_request_{fixed_single_request},
      model_{std::move(model)},
      config_{model_->config_->model.dflash2},
      paged_block_size_{paged_block_size},
      num_blocks_{num_blocks},
      max_requests_{max_requests} {
  if (paged_block_size_ == 0 || num_blocks_ == 0 || max_requests_ == 0) {
    throw std::runtime_error("The DFlash 2 drafter needs a non-empty paged cache pool.");
  }
  if (num_blocks_ > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    throw std::runtime_error("The DFlash 2 drafter cache exceeds the int32 block-id range.");
  }
  query_spill_blocks_ = (static_cast<size_t>(config_.block_size) - 1) / paged_block_size_ + 1;
  // Widths are bucketed up to the longest sequence the model can hold, so the bucket ladder is
  // logarithmic in the context length rather than one width per block boundary. The proposal's
  // full query block can extend beyond the committed context near the session limit.
  const size_t context_length =
      static_cast<size_t>(std::max(model_->config_->model.context_length, 1));
  max_block_table_columns_ = BlockDrafterGraphBlockTableColumnLimit(
      context_length, paged_block_size_, static_cast<size_t>(config_.block_size));
  graph_capture_enabled_ =
      IsGraphCaptureEnabled(model_->config_->model.decoder.session_options);
  if (graph_capture_enabled_) {
    graph_ids_.SetTimingWarmupRuns(GraphTimingWarmupRuns(model_->config_->model.decoder.session_options));
  }
  if (config_.sliding_window > 0) {
    // Positions older than this are masked out of every query row, so they are never ingested and
    // the ring may alias them.
    context_window_ = static_cast<size_t>(config_.sliding_window) +
                      static_cast<size_t>(config_.block_size);
    ring_blocks_ = PoolBlocks(*model_->config_, paged_block_size_, 1, model_->UsesAmdgpuKvCache());
  }
  if (fixed_single_request_ && context_window_ == 0) {
    throw std::runtime_error("Fixed DFlash2 requests require a windowed drafter.");
  }
  if (Ort::runtime_api_version >= 32) {
    for (const auto& entry : model_->config_->model.decoder.session_options.config_entries) {
      if (entry.first == "session.paged_attention.skip_input_sanitizer") {
        fixed_padding_enabled_ = entry.second == "1";
      }
    }
  }

  const auto& inputs = config_.inputs;
  has_q_row_map_ = model_->session_info_.HasInput(inputs.q_row_map);
  any_block_rows_ = HasAnyBlockRows(model_->session_info_, inputs.input_ids);
  if (any_block_rows_ && fixed_single_request_) {
    throw std::runtime_error("Fixed DFlash2 requests require a drafter with input_ids of rank 1.");
  }
  // Context rows read their query from the first block row through q_row_map, and anchor_row_index has one row per
  // block, so graphs with either input keep a borrowed block.
  const auto context_only_env = GetEnv("ORTGENAI_DFLASH2_CONTEXT_ONLY_STEPS");
  context_only_steps_ = (context_only_env.empty() ? config_.context_only_steps : context_only_env != "0") &&
                        !fixed_single_request_ && !has_q_row_map_ && inputs.anchor_row_index.empty();
  aux_type_ = model_->session_info_.GetInputDataType(inputs.aux_hidden_states);
  const auto aux_shape = model_->session_info_.GetInputShape(inputs.aux_hidden_states);
  if (aux_shape.size() != 2 || aux_shape[1] <= 0) {
    throw std::runtime_error("model.dflash2 expects a 2-D aux_hidden_states input with a static width.");
  }
  aux_hidden_size_ = static_cast<size_t>(aux_shape[1]);

  AllocateCache();

  free_blocks_.resize(num_blocks_);
  std::iota(free_blocks_.rbegin(), free_blocks_.rend(), int32_t{0});

  run_options_ = OrtRunOptions::Create();
  if (model_->config_->model.decoder.run_options) {
    for (const auto& entry : *model_->config_->model.decoder.run_options) {
      if (entry.first != "gpu_graph_id") {
        run_options_->AddConfigEntry(entry.first.c_str(), entry.second.c_str());
      }
    }
  }
  if (fixed_single_request_) {
    const size_t block_size = static_cast<size_t>(config_.block_size);
    const size_t num_spec = static_cast<size_t>(config_.num_draft_tokens);
    const size_t top_k = static_cast<size_t>(config_.selector_top_k);
    const size_t max_ctx_rows =
        ((std::max(context_window_, block_size) + block_size - 1) / block_size + 1) * block_size;
    constexpr auto int32_type = Ort::TypeToTensorType<int32_t>;
    auto device = model_->p_device_inputs_;
    StepTensor(step_tensors_.packed_aux, device, aux_type_,
               {static_cast<int64_t>(max_ctx_rows), static_cast<int64_t>(aux_hidden_size_)});
    StepTensor(step_tensors_.input_ids, device, Ort::TypeToTensorType<int64_t>,
               {static_cast<int64_t>(block_size)});
    if (has_q_row_map_) {
      StepTensor(step_tensors_.q_row_map, device, int32_type,
                 {static_cast<int64_t>(max_ctx_rows + block_size)});
    }
    StepTensor(step_tensors_.qkv_row_map, device, int32_type,
               {static_cast<int64_t>(max_ctx_rows + block_size)});
    StepTensor(step_tensors_.block_row_index, device, int32_type,
               {static_cast<int64_t>(block_size)});
    if (!config_.inputs.anchor_row_index.empty()) {
      StepTensor(step_tensors_.anchor_row_index, device, int32_type, {1});
    }
    StepTensor(step_tensors_.cumulative_sequence_lengths, device, int32_type, {2});
    StepTensor(step_tensors_.past_sequence_lengths, device, int32_type, {1});
    StepTensor(step_tensors_.block_table, device, int32_type,
               {1, static_cast<int64_t>(max_block_table_columns_)});
    StepTensor(step_tensors_.attention_metadata, GetDeviceInterface(DeviceType::CPU), int32_type, {3});
    step_tensors_.packed_views.InitializeFixedSingleRequest(
        device, block_size, num_spec, top_k, step_tensors_.candidate_ids, step_tensors_.scores);
  } else if (graph_capture_enabled_) {
    // Pre-size proposal step buffers to bounded chunk + block capacity up front so runtime
    // context/row growth never reallocates buffers or invalidates captured CUDA graphs.
    const size_t block_size = static_cast<size_t>(config_.block_size);
    const size_t num_spec = static_cast<size_t>(config_.num_draft_tokens);
    const size_t top_k = static_cast<size_t>(config_.selector_top_k);
    const size_t chunk_cap = model_->config_->search.chunk_size.value_or(2048);
    const size_t per_req_ctx = context_window_ != 0 ? std::min(chunk_cap, context_window_) : chunk_cap;
    const size_t decode_ctx_rows =
        CheckedMultiply(CheckedMultiply(size_t{2}, block_size, "DFlash 2 decode context rows"),
                        max_requests_, "DFlash 2 decode context rows");
    size_t init_ctx_rows =
        CheckedMultiply(std::max(per_req_ctx, size_t{2} * block_size), max_requests_,
                        "DFlash 2 initial context rows");
    const size_t sched_cap = model_->config_->engine.dynamic_batching
                                 ? model_->config_->engine.dynamic_batching->max_scheduled_tokens
                                 : 0;
    if (sched_cap != 0) {
      init_ctx_rows = std::min(init_ctx_rows, std::max(sched_cap, decode_ctx_rows));
    }
    const size_t init_block_rows =
        CheckedMultiply(max_requests_, block_size, "DFlash 2 initial block rows");
    const size_t init_packed_rows =
        CheckedAdd(init_ctx_rows, init_block_rows, "DFlash 2 initial packed rows");
    constexpr auto int32_type = Ort::TypeToTensorType<int32_t>;
    auto device = model_->p_device_inputs_;
    StepTensor(step_tensors_.packed_aux, device, aux_type_,
               {static_cast<int64_t>(init_ctx_rows), static_cast<int64_t>(aux_hidden_size_)});
    StepTensor(step_tensors_.input_ids, device, Ort::TypeToTensorType<int64_t>,
               {static_cast<int64_t>(init_block_rows)});
    if (model_->cpu_embedding_) {
      StepTensor(step_tensors_.embeddings, device, model_->cpu_embedding_->type_,
                 {static_cast<int64_t>(init_block_rows), model_->cpu_embedding_->hidden_size_});
    }
    if (has_q_row_map_) {
      StepTensor(step_tensors_.q_row_map, device, int32_type,
                 {static_cast<int64_t>(init_packed_rows)});
    }
    StepTensor(step_tensors_.qkv_row_map, device, int32_type,
               {static_cast<int64_t>(init_packed_rows)});
    StepTensor(step_tensors_.block_row_index, device, int32_type,
               {static_cast<int64_t>(init_block_rows)});
    if (!config_.inputs.anchor_row_index.empty()) {
      StepTensor(step_tensors_.anchor_row_index, device, int32_type,
                 {static_cast<int64_t>(max_requests_)});
    }
    StepTensor(step_tensors_.cumulative_sequence_lengths, device, int32_type,
               {static_cast<int64_t>(max_requests_ + 1)});
    StepTensor(step_tensors_.past_sequence_lengths, device, int32_type,
               {static_cast<int64_t>(max_requests_)});
    StepTensor(step_tensors_.block_table, device, int32_type,
               {static_cast<int64_t>(max_requests_), static_cast<int64_t>(max_block_table_columns_)});
    StepTensor(step_tensors_.attention_metadata, GetDeviceInterface(DeviceType::CPU), int32_type, {3});
    StepTensor(step_tensors_.candidate_ids, device, int32_type,
               {static_cast<int64_t>(max_requests_), static_cast<int64_t>(num_spec),
                static_cast<int64_t>(top_k)});
    StepTensor(step_tensors_.scores, device, Ort::TypeToTensorType<float>,
               {static_cast<int64_t>(max_requests_), static_cast<int64_t>(num_spec),
                static_cast<int64_t>(top_k), static_cast<int64_t>(top_k)});

    step_tensors_.packed_views.InitializeDynamicSingleDecode(device, block_size, num_spec, top_k, any_block_rows_);
    buffer_generation_ = 0;
  }
  // The annotation id is chosen per step: proposal tensors keep stable addresses between growth
  // events, but their shapes track the accepted-token count and the context length.
}

BlockDrafter::~BlockDrafter() {
  vmm_pool_.ClearTargetEmptyCallback();
  ReleaseCapturedGraphs();
}

void BlockDrafter::InitializeSnapshotCache(std::shared_ptr<PrefixSnapshotCache> snapshot_cache) {
  if (!snapshot_cache) {
    throw std::invalid_argument("DFlash prefix snapshots require a non-null snapshot cache.");
  }
  if (prefix_snapshot_cache_ || !requests_.empty()) {
    throw std::logic_error("The DFlash snapshot cache must be initialized once before tracking requests.");
  }
  prefix_snapshot_cache_ = std::move(snapshot_cache);
}

void BlockDrafter::SetElasticSessionKey(const void* session_key) {
  vmm_pool_.BindSession(model_ ? model_->p_device_kvcache_ : nullptr, session_key);
}

void BlockDrafter::NoteDisabled() noexcept {
  vmm_pool_.NoteDisabled();
}

void BlockDrafter::SetPaddedDecodeSteps(bool padded) {
  pad_decode_steps_ = padded;
  if (!padded || fixed_single_request_ || !fixed_padding_enabled_) {
    return;
  }
  const size_t block_size = static_cast<size_t>(config_.block_size);
  const size_t num_spec = static_cast<size_t>(config_.num_draft_tokens);
  const size_t top_k = static_cast<size_t>(config_.selector_top_k);
  const size_t max_single_ctx_rows =
      ((std::max(context_window_, block_size) + block_size - 1) / block_size + 1) * block_size;
  const size_t max_ctx_rows = CheckedMultiply(max_requests_, max_single_ctx_rows, "DFlash 2 max context rows");
  const size_t max_block_rows = CheckedMultiply(max_requests_, block_size, "DFlash 2 max block rows");
  const size_t max_tokens = CheckedAdd(max_ctx_rows, max_block_rows, "DFlash 2 max packed rows");
  constexpr auto int32_type = Ort::TypeToTensorType<int32_t>;
  auto* device = model_->p_device_inputs_;
  StepTensor(step_tensors_.packed_aux, device, aux_type_,
             {static_cast<int64_t>(max_ctx_rows), static_cast<int64_t>(aux_hidden_size_)});
  StepTensor(step_tensors_.input_ids, device, Ort::TypeToTensorType<int64_t>,
             {static_cast<int64_t>(max_block_rows)});
  if (model_->cpu_embedding_) {
    StepTensor(step_tensors_.embeddings, device, model_->cpu_embedding_->type_,
               {static_cast<int64_t>(max_block_rows), model_->cpu_embedding_->hidden_size_});
  }
  if (has_q_row_map_) {
    StepTensor(step_tensors_.q_row_map, device, int32_type, {static_cast<int64_t>(max_tokens)});
  }
  StepTensor(step_tensors_.qkv_row_map, device, int32_type, {static_cast<int64_t>(max_tokens)});
  StepTensor(step_tensors_.block_row_index, device, int32_type, {static_cast<int64_t>(max_block_rows)});
  if (!config_.inputs.anchor_row_index.empty()) {
    StepTensor(step_tensors_.anchor_row_index, device, int32_type, {static_cast<int64_t>(max_requests_)});
  }
  StepTensor(step_tensors_.cumulative_sequence_lengths, device, int32_type,
             {static_cast<int64_t>(max_requests_ + 1)});
  StepTensor(step_tensors_.past_sequence_lengths, device, int32_type, {static_cast<int64_t>(max_requests_)});
  StepTensor(step_tensors_.block_table, device, int32_type,
             {static_cast<int64_t>(max_requests_), static_cast<int64_t>(max_block_table_columns_)});
  StepTensor(step_tensors_.attention_metadata, GetDeviceInterface(DeviceType::CPU), int32_type, {3});
  StepTensor(step_tensors_.candidate_ids, device, int32_type,
             {static_cast<int64_t>(max_requests_), static_cast<int64_t>(num_spec), static_cast<int64_t>(top_k)});
  StepTensor(step_tensors_.scores, device, Ort::TypeToTensorType<float>,
             {static_cast<int64_t>(max_requests_), static_cast<int64_t>(num_spec),
              static_cast<int64_t>(top_k), static_cast<int64_t>(top_k)});
}

Tensor& BlockDrafterStepTensor(std::unique_ptr<Tensor>& slot, DeviceInterface* device,
                               ONNXTensorElementDataType type, const std::vector<int64_t>& shape,
                               bool* reallocated, std::unique_ptr<Tensor>* displaced) {
  size_t elements = 1;
  for (const int64_t dimension : shape) {
    elements = CheckedMultiply(elements, static_cast<size_t>(dimension), "DFlash 2 proposal tensor");
  }
  const size_t bytes = CheckedMultiply(elements, Ort::SizeOf(type), "DFlash 2 proposal tensor");
  // A static Tensor rejects a shape larger than the buffer it already owns, and it keeps the element
  // type it was constructed with, so either one changing has to start a new buffer. Every other step
  // reshapes a view over the buffer it kept.
  size_t capacity = bytes;
  if (!slot || slot->type_ != type || slot->bytes_ < bytes) {
    // A full-attention drafter's block table gains a column every `paged_block_size` committed
    // tokens, so sizing a new buffer to exactly this step's shape would allocate again a few steps
    // later, forever. Doubling amortizes that to O(log positions) allocations per request.
    const size_t previous_bytes = slot ? slot->bytes_ : 0;
    if (previous_bytes <= std::numeric_limits<size_t>::max() / 2) {
      capacity = std::max(bytes, previous_bytes * 2);
    }
    auto replacement = std::make_unique<Tensor>(device, type);
    replacement->CreateTensor(shape, /*make_static=*/true, std::max<size_t>(capacity, 1));
    if (displaced) {
      *displaced = std::move(slot);
    }
    slot = std::move(replacement);
    if (reallocated) {
      *reallocated = true;
    }
    return *slot;
  }
  slot->CreateTensor(shape, /*make_static=*/true, std::max<size_t>({slot->bytes_, capacity, size_t{1}}));
  return *slot;
}

Tensor& BlockDrafter::StepTensor(std::unique_ptr<Tensor>& slot, DeviceInterface* device,
                                 ONNXTensorElementDataType type,
                                 const std::vector<int64_t>& shape) {
  bool reallocated = false;
  std::unique_ptr<Tensor> displaced;
  Tensor& tensor = BlockDrafterStepTensor(slot, device, type, shape, &reallocated, &displaced);
  if (reallocated) {
    ReleaseCapturedGraphs();
    if (displaced) {
      model_->p_device_->Synchronize();
      staging_.Forget(displaced.get());
    }
    ++buffer_generation_;
  }
  return tensor;
}

DeviceSpan<uint8_t> BlockDrafter::Staging(Tensor& tensor) {
  return staging_.Acquire(*tensor.p_device_, &tensor, tensor.GetMutableRawData(), tensor.bytes_,
                          tensor.GetElementCount() * Ort::SizeOf(tensor.type_));
}

void BlockDrafter::ReleaseCapturedGraphs() noexcept {
#if ORT_API_VERSION >= 27
  if (model_ && model_->session_) {
    graph_ids_.ForEachAssignedId([this](int annotation_id) {
      try {
        model_->session_->ReleaseCapturedGraph(annotation_id);
      } catch (...) {
        if (g_log.enabled && g_log.graph_capture) {
          Log("graph_capture") << "ReleaseCapturedGraph(id=" << annotation_id << ") failed"
                               << std::endl;
        }
      }
    });
  }
#endif
  graph_ids_.Clear();
  vmm_pool_.NoteGraphsReleased();
  step_tensors_.fixed_binding.reset();
  step_tensors_.last_block_table_ring.clear();
  step_tensors_.last_block_table_columns = 0;
}

bool BlockDrafterCanJoin(bool draft_eligible, size_t first_position, size_t context_window) noexcept {
  return draft_eligible && (first_position == 0 || context_window != 0);
}

bool BlockDrafterGraphCaptureAllowed(bool enabled, bool uniform_ingest,
                                     size_t max_blocks, size_t max_columns) noexcept {
  return enabled && uniform_ingest && max_blocks <= max_columns;
}

bool BlockDrafterPinsBlockTableWidth(bool capture_enabled, bool windowed, bool pinned_policy,
                                     bool device_selection) noexcept {
  return capture_enabled && windowed && (pinned_policy || device_selection);
}

bool BlockDrafterCapturesPinnedStep(bool drafts_wanted, size_t num_ctx_rows, size_t block_size,
                                    size_t served, bool device_selection, bool padded_batch) noexcept {
  return drafts_wanted && num_ctx_rows <= block_size * served &&
         (!device_selection || served == 1 || padded_batch);
}

void BlockDrafter::AllocateCache() {
  cache_type_ = model_->session_info_.GetInputDataType(
      ComposeKeyValueName(config_.inputs.past_key_names, 0));
  vmm_pool_.Allocate(model_->p_device_kvcache_, *model_->config_, config_, num_blocks_,
                     paged_block_size_, ring_blocks_, cache_type_,
                     cache_input_names_, cache_output_names_, caches_);
}

std::vector<int> BlockDrafter::TargetCacheLayers() const {
  std::vector<int> layers;
  if (!model_->session_info_.HasInput(kTargetBlockTableInput)) return layers;
  constexpr std::string_view prefix = "target_key.";
  for (const auto& name : model_->session_->GetInputNames()) {
    if (name.compare(0, prefix.size(), prefix) == 0) layers.push_back(std::stoi(name.substr(prefix.size())));
  }
  return layers;
}

void BlockDrafter::UseTargetCache(std::vector<std::pair<std::string, OrtValue*>> tensors,
                                  std::vector<int32_t> scratch_blocks, size_t max_block_table_columns) {
  if (scratch_blocks.size() < max_requests_ || max_block_table_columns == 0) {
    throw std::invalid_argument("A drafter that reads the target's cache needs one scratch block per request.");
  }
  if (static_cast<size_t>(config_.block_size) > paged_block_size_) {
    throw std::runtime_error("A drafter that reads the target's cache needs draft blocks within one cache block.");
  }
  for (const auto& [name, value] : tensors) {
    const auto info = value->GetTensorTypeAndShapeInfo();
    const auto shape = info->GetShape();
    const auto declared = model_->session_info_.GetInputShape(name);
    if (declared.size() != shape.size() || !std::equal(declared.begin() + 1, declared.end(), shape.begin() + 1) ||
        model_->session_info_.GetInputDataType(name) != info->GetElementType()) {
      throw std::runtime_error("The drafter's input " + name + " does not match the target's KV cache.");
    }
  }
  for (auto& tensor : tensors) external_inputs_.push_back(std::move(tensor));
  // A reader's attention has one sequence per draft block, and PagedAttention takes no empty batch.
  context_only_steps_ = false;
  target_scratch_blocks_ = std::move(scratch_blocks);
  max_target_block_table_columns_ = max_block_table_columns;
}

void BlockDrafter::FillTargetBlockTable(std::span<const Feed> feeds, std::span<const size_t> block_feed_indices,
                                        size_t block_rows, size_t columns, std::vector<int32_t>& table) const {
  table.assign(block_feed_indices.size() * columns, 0);
  for (size_t slot = 0; slot < block_feed_indices.size(); ++slot) {
    const auto& feed = feeds[block_feed_indices[slot]];
    const size_t committed = CheckedAdd(feed.first_position, feed.aux_row_count, "Drafter target KV length");
    const size_t used = (committed + paged_block_size_ - 1) / paged_block_size_;
    const size_t needed = (committed + block_rows - 1) / paged_block_size_ + 1;
    if (used > feed.target_blocks.size() || needed > columns) {
      throw std::logic_error("The target's cache blocks do not cover the committed tokens of a drafting request.");
    }
    int32_t* row = table.data() + slot * columns;
    for (size_t i = 0; i < used; ++i) row[i] = CheckedMetadataValue(feed.target_blocks[i]->Id(), "Target cache block");
    std::fill(row + used, row + needed, target_scratch_blocks_[slot]);
  }
}

void BlockDrafter::Upload(std::unique_ptr<Tensor>& slot, const std::vector<int64_t>& shape,
                          std::span<const int32_t> values) {
  auto& tensor = StepTensor(slot, model_->p_device_inputs_, Ort::TypeToTensorType<int32_t>, shape);
  if (values.empty()) return;
  auto span = Staging(tensor);
  std::memcpy(span.CpuSpan().data(), values.data(), values.size_bytes());
  span.CopyCpuRangeToDevice();
}

void BlockDrafter::EnsureVmmBlocksMapped(size_t end_block) {
  const size_t cap = target_pool_blocks_ > 0 ? target_pool_blocks_ : num_blocks_;
  const size_t tail_pin = UsesTargetBlockTables() ? target_pool_blocks_ : static_cast<size_t>(-1);
  vmm_pool_.EnsureBlocksMapped(end_block, cap, tail_pin);
}

void BlockDrafter::UseTargetBlockTables(size_t target_pool_blocks, const void* target_key) {
  if (ring_blocks_ != 0 || target_pool_blocks == 0 || !requests_.empty() ||
      target_pool_blocks >= num_blocks_ ||
      num_blocks_ - target_pool_blocks != max_requests_ * query_spill_blocks_) {
    throw std::invalid_argument("DFlash 2 target-mapped cache has incompatible geometry.");
  }
  vmm_pool_.PinTailSpan(target_pool_blocks, num_blocks_, target_key, [this]() {
    if (vmm_pool_.NotifyTargetPoolEmpty(!requests_.empty(), target_pool_blocks_)) {
      target_generation_ = std::make_shared<int>(0);
    }
  });
  target_pool_blocks_ = target_pool_blocks;
  target_generation_ = std::make_shared<int>(0);
  // Only query spills are private; target block ownership protects both pools' prefix rows.
  free_blocks_.resize(num_blocks_ - target_pool_blocks_);
  std::iota(free_blocks_.begin(), free_blocks_.end(), static_cast<int32_t>(target_pool_blocks_));
}

void BlockDrafter::ShrinkTargetMappedPrefixIfIdle() noexcept {
  if (!UsesTargetBlockTables()) return;
  if (vmm_pool_.ShrinkTargetMappedPrefixIfIdle(!requests_.empty(), target_pool_blocks_)) {
    target_generation_ = std::make_shared<int>(0);
  }
}

bool BlockDrafter::Admit(const Feed& feed) {
  if (requests_.find(feed.request) != requests_.end()) {
    return true;
  }
  if (UsesTargetBlockTables()) {
    if (feed.first_position != 0 &&
        (!feed.prefix_checkpoint || !feed.prefix_checkpoint->target_mapped ||
         !feed.prefix_checkpoint->IsResident() ||
         feed.prefix_checkpoint->token_count != feed.first_position ||
         feed.prefix_checkpoint->target_generation.lock() != target_generation_)) {
      ++admission_misses_;
      return false;
    }
    if (requests_.size() >= max_requests_ || free_blocks_.size() < query_spill_blocks_) {
      throw std::logic_error("DFlash 2 target-mapped admission exceeds the target batch capacity.");
    }
    RequestState state;
    state.cached_positions = feed.first_position;
    state.spill_blocks.assign(free_blocks_.end() - query_spill_blocks_, free_blocks_.end());
    requests_.emplace(feed.request, std::move(state));
    free_blocks_.resize(free_blocks_.size() - query_spill_blocks_);
    return true;
  }
  if (feed.draft_eligible && feed.first_position != 0 && RestorePrefix(feed)) {
    return true;
  }
  if (feed.first_position != 0 && feed.prefix_checkpoint &&
      feed.prefix_checkpoint->state != PrefixSnapshotCache::State::Evicted) {
    return false;
  }
  if (!BlockDrafterCanJoin(feed.draft_eligible, feed.first_position, RejoinContextWindow())) {
    return false;
  }
  // Requests that arrive when the ring pool is full decode without DFlash 2 drafts instead of
  // taking the whole drafter down.
  if (ring_blocks_ != 0) {
    if (free_blocks_.size() < ring_blocks_) {
      ++admission_misses_;
      return false;
    }
    // Claim the whole ring now so a second new request in the same step sees the smaller pool.
    auto& state = requests_[feed.request];
    state.cached_positions = feed.first_position;
    state.context_start = feed.first_position;
    EnsureBlocks(state, 0);
    return true;
  }
  // A full-attention pool only mirrors the target's blocks plus one query-block spill per sized
  // request, and requests that are resident but idle keep both. Admitting past that bound would
  // let a later step exhaust the pool mid-proposal, which fails the whole drafter rather than one
  // request, so refuse here the way the windowed drafter refuses a ring.
  if (requests_.size() >= max_requests_ || free_blocks_.size() < query_spill_blocks_) {
    ++admission_misses_;
    return false;
  }
  requests_.emplace(feed.request, RequestState{});
  return true;
}

bool BlockDrafter::HasContext(const RequestState& state, size_t end_position) const noexcept {
  return state.context_start == 0 ||
         (context_window_ != 0 && end_position >= state.context_start &&
          end_position - state.context_start >= context_window_);
}

bool BlockDrafter::CanCapturePrefix(const Request* request, size_t token_count) const {
  const auto it = requests_.find(request);
  if (UsesTargetBlockTables()) {
    return token_count != 0 && token_count % paged_block_size_ == 0 &&
           it != requests_.end() && it->second.cached_positions == token_count;
  }
  return ring_blocks_ != 0 && it != requests_.end() &&
         it->second.cached_positions == token_count &&
         HasContext(it->second, token_count) &&
         it->second.blocks.size() == ring_blocks_;
}

std::shared_ptr<const BlockDrafterPrefixCheckpoint> BlockDrafter::CapturePrefix(
    const Request* request, size_t token_count,
    std::shared_ptr<const PagedWindowPrefixCheckpoint> target_window) {
  if (UsesTargetBlockTables()) {
    if (!CanCapturePrefix(request, token_count)) return nullptr;
    auto checkpoint = std::make_shared<BlockDrafterPrefixCheckpoint>();
    checkpoint->token_count = token_count;
    checkpoint->target_mapped = true;
    checkpoint->target_generation = target_generation_;
    checkpoint->target_window = std::move(target_window);
    return checkpoint;
  }
  const auto& batching = model_->config_->engine.dynamic_batching;
  if (!CanCapturePrefix(request, token_count) || !batching ||
      !batching->prefix_caching.value_or(true) || batching->dflash2_max_snapshots == 0 ||
      !prefix_snapshot_cache_) {
    return nullptr;
  }
  const auto it = requests_.find(request);
  auto checkpoint = std::make_shared<BlockDrafterPrefixCheckpoint>();
  checkpoint->token_count = token_count;
  checkpoint->ring_blocks = ring_blocks_;
  checkpoint->type = cache_type_;
  for (const auto& cache : caches_) {
    auto shape = cache->GetShape();
    shape.front() = static_cast<int64_t>(ring_blocks_);
    checkpoint->shapes.push_back(std::move(shape));
  }
  const size_t component_limit =
      std::min(batching->dflash2_max_snapshots, batching->max_batch_size);
  const auto start = std::chrono::steady_clock::now();
  try {
    if (!prefix_snapshot_cache_->Allocate(
            checkpoint, model_->p_device_kvcache_, "dflash2", component_limit)) {
      return nullptr;
    }
    std::vector<PrefixSnapshotCache::Entry::Range> ranges(ring_blocks_);
    for (size_t layer = 0; layer < caches_.size(); ++layer) {
      const size_t block_bytes = caches_[layer]->GetByteSpan().size() / num_blocks_;
      for (size_t block = 0; block < ring_blocks_; ++block) {
        ranges[block] = {block * block_bytes,
                         static_cast<size_t>(it->second.blocks[block]) * block_bytes, block_bytes};
      }
      checkpoint->Write(layer, *caches_[layer], ranges);
    }
    checkpoint->Flush();
  } catch (const std::system_error& error) {
    model_->p_device_kvcache_->Synchronize();
    WarnSnapshotFailure("capture", error);
    return nullptr;
  } catch (...) {
    model_->p_device_kvcache_->Synchronize();
    throw;
  }
  model_->p_device_kvcache_->Synchronize();
  LogSnapshotTransfer("capture", *checkpoint, start);
  return checkpoint;
}

bool BlockDrafter::RestorePrefix(const Feed& feed) {
  const auto& checkpoint = feed.prefix_checkpoint;
  if (!checkpoint || checkpoint->state != PrefixSnapshotCache::State::Resident ||
      checkpoint->token_count != feed.first_position ||
      checkpoint->ring_blocks != ring_blocks_ ||
      checkpoint->shapes.size() != caches_.size() ||
      free_blocks_.size() < ring_blocks_) {
    if (checkpoint && free_blocks_.size() < ring_blocks_) {
      ++admission_misses_;
    }
    return false;
  }
  for (size_t layer = 0; layer < caches_.size(); ++layer) {
    auto shape = caches_[layer]->GetShape();
    shape.front() = static_cast<int64_t>(ring_blocks_);
    if (checkpoint->type != cache_type_ || checkpoint->shapes[layer] != shape) {
      throw std::logic_error("DFlash 2 prefix checkpoint has incompatible cache geometry.");
    }
    if (checkpoint->tier != PrefixSnapshotCache::Tier::Disk &&
        (checkpoint->caches.size() != caches_.size() || !checkpoint->caches[layer] ||
         checkpoint->caches[layer]->GetShape().empty())) {
      throw std::logic_error("DFlash 2 prefix checkpoint has an invalid cache tensor.");
    }
  }
  const auto start = std::chrono::steady_clock::now();
  try {
    RequestState state;
    state.blocks.reserve(ring_blocks_);
    for (size_t i = 0; i < ring_blocks_; ++i) {
      state.blocks.push_back(free_blocks_[free_blocks_.size() - ring_blocks_ + i]);
    }
    std::vector<PrefixSnapshotCache::Entry::Range> ranges(ring_blocks_);
    for (size_t layer = 0; layer < caches_.size(); ++layer) {
      const size_t block_bytes = caches_[layer]->GetByteSpan().size() / num_blocks_;
      for (size_t block = 0; block < ring_blocks_; ++block) {
        ranges[block] = {block * block_bytes,
                         static_cast<size_t>(state.blocks[block]) * block_bytes, block_bytes};
      }
      checkpoint->Read(layer, *caches_[layer], ranges);
    }
    model_->p_device_kvcache_->Synchronize();
    if (prefix_snapshot_cache_) prefix_snapshot_cache_->Touch(*checkpoint);
    state.cached_positions = feed.first_position;
    requests_.emplace(feed.request, std::move(state));
    free_blocks_.resize(free_blocks_.size() - ring_blocks_);
    LogSnapshotTransfer("restore", *checkpoint, start);
    return true;
  } catch (const std::system_error& error) {
    model_->p_device_kvcache_->Synchronize();
    if (prefix_snapshot_cache_) prefix_snapshot_cache_->Discard(*checkpoint);
    WarnSnapshotFailure("restore", error);
    ++admission_misses_;
    return false;
  } catch (const std::bad_alloc&) {
    model_->p_device_kvcache_->Synchronize();
    ++admission_misses_;
    return false;
  } catch (...) {
    model_->p_device_kvcache_->Synchronize();
    throw;
  }
}

void BlockDrafter::EnsureBlocks(
    RequestState& state, size_t positions,
    std::span<const std::shared_ptr<Block>> target_blocks) {
  const size_t needed =
      ring_blocks_ != 0 ? ring_blocks_ : (positions + paged_block_size_ - 1) / paged_block_size_;
  if (UsesTargetBlockTables()) {
    const size_t primary = std::min(needed, target_blocks.size());
    if (needed - primary > state.spill_blocks.size()) {
      throw std::logic_error("DFlash 2 target block table does not cover its context.");
    }
    state.blocks.resize(needed);
    size_t max_primary_end = 0;
    for (size_t i = 0; i < primary; ++i) {
      if (!target_blocks[i] || target_blocks[i]->Id() >= target_pool_blocks_) {
        throw std::logic_error("DFlash 2 received an invalid target cache block.");
      }
      state.blocks[i] = static_cast<int32_t>(target_blocks[i]->Id());
      max_primary_end = std::max(max_primary_end, target_blocks[i]->Id() + 1);
    }
    EnsureVmmBlocksMapped(max_primary_end);
    std::copy_n(state.spill_blocks.begin(), needed - primary, state.blocks.begin() + primary);
    return;
  }
  size_t max_alloc_end = 0;
  while (state.blocks.size() < needed) {
    if (free_blocks_.empty()) {
      throw std::runtime_error("The DFlash 2 drafter's paged cache pool is exhausted.");
    }
    const int32_t id = free_blocks_.back();
    free_blocks_.pop_back();
    state.blocks.push_back(id);
    max_alloc_end = std::max(max_alloc_end, static_cast<size_t>(id) + 1);
  }
  if (max_alloc_end > 0) {
    EnsureVmmBlocksMapped(max_alloc_end);
  }
}

void BlockDrafter::Release(const Request* request) {
  auto entry = requests_.find(request);
  if (entry == requests_.end()) {
    return;
  }
  const auto& blocks = UsesTargetBlockTables() ? entry->second.spill_blocks : entry->second.blocks;
  free_blocks_.insert(free_blocks_.end(), blocks.begin(), blocks.end());
  if (!UsesTargetBlockTables() && vmm_pool_.Enabled()) {
    std::sort(free_blocks_.begin(), free_blocks_.end(), std::greater<int32_t>());
  }
  requests_.erase(entry);
  if (requests_.empty()) {
    if (UsesTargetBlockTables()) {
      ShrinkTargetMappedPrefixIfIdle();
    } else {
      vmm_pool_.ShrinkOnLastRequestClosed(/*keep_target_prefix=*/false);
    }
  }
}

void BlockDrafter::ReleaseAll() {
  requests_.clear();
  target_generation_.reset();
  step_tensors_.last_block_table_rings.clear();
  step_tensors_.last_block_table_columns = 0;
  free_blocks_.resize(num_blocks_ - target_pool_blocks_);
  if (UsesTargetBlockTables()) {
    std::iota(free_blocks_.begin(), free_blocks_.end(), static_cast<int32_t>(target_pool_blocks_));
    target_generation_ = std::make_shared<int>(0);
  } else {
    std::iota(free_blocks_.rbegin(), free_blocks_.rend(), int32_t{0});
  }
  try {
    vmm_pool_.ResetAndZero(UsesTargetBlockTables(), target_pool_blocks_, caches_);
  } catch (...) {
    cache_usable_ = false;
    throw;
  }
}

bool BlockDrafter::Propose(Tensor& aux_hidden_states, std::span<const Feed> feeds,
                           std::vector<std::vector<int32_t>>& drafts,
                           std::vector<std::vector<TargetTokenSelection>>* draft_distributions,
                           std::vector<BlockDrafterLattice>* lattices,
                           bool device_selection) {
  last_run_was_graph_warmup_ = false;
  drafts.assign(feeds.size(), {});
  if (draft_distributions) {
    draft_distributions->assign(feeds.size(), {});
  }
  if (lattices) {
    lattices->resize(feeds.size());
    for (auto& lattice : *lattices) {
      lattice.top_k = 0;
      lattice.candidate_ids.clear();
      lattice.scores.clear();
    }
  }
  if (feeds.empty()) {
    return false;
  }
  if (!cache_usable_) {
    throw std::runtime_error("The block drafter cache could not be reset after a failure and cannot be reused.");
  }

  const size_t full_block_size = static_cast<size_t>(config_.block_size);
  size_t block_size = full_block_size;
  if (any_block_rows_) {
    size_t max_drafts = 0;
    for (const auto& feed : feeds) {
      if (feed.wants_drafts) max_drafts = std::max(max_drafts, feed.max_drafts != 0 ? feed.max_drafts : full_block_size);
    }
    block_size = BlockDrafterBlockRows(full_block_size, max_drafts);
  }
  const size_t num_spec = static_cast<size_t>(config_.num_draft_tokens) - (full_block_size - block_size);
  const size_t top_k = static_cast<size_t>(config_.selector_top_k);

  // Only requests the ring pool can hold take part; the rest keep decoding without drafts.
  std::vector<size_t> served;
  served.reserve(feeds.size());
  for (size_t i = 0; i < feeds.size(); ++i) {
    if (Admit(feeds[i])) {
      served.push_back(i);
    }
  }
  if (served.empty()) {
    return false;
  }

  // Batch layout. Every served feed contributes its context rows so the drafter cache never
  // develops a hole; only the feeds that asked also contribute a query block.
  std::vector<size_t> block_feed_indices;
  for (const size_t i : served) {
    if (feeds[i].wants_drafts &&
        HasContext(requests_.at(feeds[i].request),
                   CheckedAdd(feeds[i].first_position, feeds[i].aux_row_count,
                              "DFlash 2 context end"))) {
      block_feed_indices.push_back(i);
    }
  }
  // When nothing is eligible, the step ingests the context rows alone if the graph accepts zero query blocks
  // (context_only_steps) and every served feed brings a context row. Otherwise it borrows the first served feed's slot
  // and drops its lattice: the block rows only write scratch K/V at positions a later step overwrites.
  const bool drafts_wanted = !block_feed_indices.empty();
  const bool context_only =
      !drafts_wanted && context_only_steps_ &&
      std::all_of(served.begin(), served.end(), [&feeds](size_t i) { return feeds[i].aux_row_count > 0; });
  if (!drafts_wanted && !context_only) {
    block_feed_indices.push_back(served.front());
  }
  std::vector<size_t> block_slot_of_feed(feeds.size(), block_feed_indices.size());
  for (size_t slot = 0; slot < block_feed_indices.size(); ++slot) {
    block_slot_of_feed[block_feed_indices[slot]] = slot;
  }

  const size_t num_block_rows =
      CheckedMultiply(block_feed_indices.size(), block_size, "DFlash 2 block rows");
  CheckedMetadataValue(num_block_rows, "DFlash 2 block rows");
  size_t num_ctx_rows = 0;
  for (const size_t i : served) {
    num_ctx_rows = CheckedAdd(num_ctx_rows, feeds[i].aux_row_count, "DFlash 2 context rows");
  }

  PackedLayout layout;
  const size_t reserved_rows =
      CheckedAdd(num_ctx_rows, num_block_rows, "DFlash 2 packed rows");
  CheckedMetadataValue(reserved_rows, "DFlash 2 packed rows");
  layout.q_row_map.reserve(reserved_rows);
  layout.qkv_row_map.reserve(reserved_rows);
  layout.block_row_index.reserve(num_block_rows);
  layout.cumulative_sequence_lengths.reserve(served.size() + 1);
  layout.past_sequence_lengths.reserve(served.size());

  // Rows this step actually ingests, after a windowed drafter drops the ones its query block can
  // never read.
  std::vector<size_t> ingest_begin(feeds.size());
  std::vector<size_t> ingest_count(feeds.size());
  size_t ctx_row = 0;
  size_t max_blocks = 0;
  num_ctx_rows = 0;
  for (const size_t i : served) {
    const auto& feed = feeds[i];
    auto& state = requests_[feed.request];
    if (state.cached_positions != feed.first_position) {
      throw std::logic_error(
          "The DFlash 2 drafter's cached context is not contiguous with the target's step.");
    }

    size_t dropped = 0;
    if (context_window_ != 0 && feed.aux_row_count > context_window_) {
      dropped = feed.aux_row_count - context_window_;
    }
    ingest_begin[i] = CheckedAdd(feed.aux_row_begin, dropped, "DFlash 2 auxiliary row offset");
    ingest_count[i] = feed.aux_row_count - dropped;
    num_ctx_rows = CheckedAdd(num_ctx_rows, ingest_count[i], "DFlash 2 context rows");
  }
  // Only the total row count reaches the captured shape, so a step whose requests ingest differing
  // counts shares a shape with every other split that sums the same way. Under concurrency those
  // sums walk over a range far wider than the graph budget and almost none of them recur, so each
  // capture costs more than it ever returns. Restricting capture to uniform steps keeps the shape
  // ladder proportional to the per-request row count instead of the sum over requests.
  bool uniform_ingest = true;
  for (const size_t i : served) {
    if (ingest_count[i] != ingest_count[served.front()]) {
      uniform_ingest = false;
      break;
    }
  }
  CheckedMetadataValue(
      CheckedAdd(num_ctx_rows, num_block_rows, "DFlash 2 packed rows"),
      "DFlash 2 packed rows");

  for (const size_t i : served) {
    const auto& feed = feeds[i];
    auto& state = requests_[feed.request];
    const size_t first_position = CheckedAdd(
        feed.first_position, feed.aux_row_count - ingest_count[i],
        "DFlash 2 first position");

    const size_t slot = block_slot_of_feed[i];
    const bool has_block = slot < block_feed_indices.size();
    const size_t block_rows = has_block ? block_size : 0;
    const size_t query_len =
        CheckedAdd(ingest_count[i], block_rows, "DFlash 2 query length");
    if (query_len == 0) {
      throw std::logic_error("A DFlash 2 feed carries neither context nor a query block.");
    }
    const size_t total_positions =
        CheckedAdd(first_position, query_len, "DFlash 2 KV length");
    if (UsesTargetBlockTables() &&
        (CheckedAdd(feed.first_position, feed.aux_row_count, "DFlash 2 context length") +
         paged_block_size_ - 1) /
                paged_block_size_ >
            feed.target_blocks.size()) {
      throw std::logic_error("DFlash 2 target block table does not cover committed context.");
    }
    EnsureBlocks(state, total_positions, feed.target_blocks);
    max_blocks = std::max(
        max_blocks, (total_positions - 1) / paged_block_size_ + 1);

    // Context rows borrow the block's first query row; their attention output is discarded.
    const size_t first_block_row =
        CheckedMultiply(slot, block_size, "DFlash 2 block row index");
    const int32_t borrowed_q_row = has_block
                                       ? CheckedMetadataValue(first_block_row, "DFlash 2 query row")
                                       : 0;
    for (size_t row = 0; row < ingest_count[i]; ++row) {
      layout.q_row_map.push_back(borrowed_q_row);
      layout.qkv_row_map.push_back(CheckedMetadataValue(
          CheckedAdd(num_block_rows, CheckedAdd(ctx_row, row, "DFlash 2 context row"),
                     "DFlash 2 QKV row"),
          "DFlash 2 QKV row"));
    }
    for (size_t row = 0; row < block_rows; ++row) {
      layout.block_row_index.push_back(
          CheckedMetadataValue(layout.q_row_map.size(), "DFlash 2 packed row"));
      const int32_t block_row = CheckedMetadataValue(
          CheckedAdd(first_block_row, row, "DFlash 2 block row"), "DFlash 2 block row");
      layout.q_row_map.push_back(block_row);
      layout.qkv_row_map.push_back(block_row);
    }
    ctx_row = CheckedAdd(ctx_row, ingest_count[i], "DFlash 2 context row");

    layout.cumulative_sequence_lengths.push_back(
        CheckedMetadataValue(layout.q_row_map.size(), "DFlash 2 cumulative sequence length"));
    layout.past_sequence_lengths.push_back(
        CheckedMetadataValue(first_position, "DFlash 2 past sequence length"));
    const int32_t query_length = CheckedMetadataValue(query_len, "DFlash 2 query length");
    const int32_t kv_length = CheckedMetadataValue(total_positions, "DFlash 2 KV length");
    layout.max_query_len = std::max(layout.max_query_len, query_length);
    layout.max_kv_len = std::max(layout.max_kv_len, kv_length);
    layout.min_kv_len = std::min(layout.min_kv_len, kv_length);
  }

  const size_t max_ctx_rows =
      ((std::max(context_window_, block_size) + block_size - 1) / block_size + 1) * block_size;
  const bool fixed_graph_step =
      fixed_single_request_ &&
      (num_ctx_rows == block_size || (fixed_padding_enabled_ && num_ctx_rows < block_size));
  bool all_feeds_within_block = !served.empty() && served.size() == block_feed_indices.size();
  for (const size_t i : served) {
    if (ingest_count[i] == 0 || ingest_count[i] > block_size) {
      all_feeds_within_block = false;
      break;
    }
  }
  const bool padded_multislot_decode =
      !fixed_single_request_ && fixed_padding_enabled_ && graph_capture_enabled_ &&
      drafts_wanted && all_feeds_within_block &&
      num_ctx_rows > 0 && num_ctx_rows <= served.size() * block_size &&
      max_blocks <= max_block_table_columns_;
  const bool padded_batch_decode_step =
      !fixed_single_request_ && pad_decode_steps_ && fixed_padding_enabled_ &&
      drafts_wanted && block_feed_indices.size() == served.size() &&
      std::all_of(served.begin(), served.end(), [&](size_t idx) {
        return ingest_count[idx] >= 1 && ingest_count[idx] <= block_size;
      });
  if (fixed_single_request_) {
    if (served.size() != 1 || block_feed_indices.size() != 1 || num_ctx_rows == 0 ||
        num_ctx_rows > max_ctx_rows) {
      throw std::runtime_error("Fixed DFlash2 proposals require one request with 1..context_window context rows.");
    }
    if (fixed_graph_step) {
      // The default PagedAttention sanitizer extends the final length to the physical row count.
      // Padding is safe only when the session explicitly preserves our logical lengths.
      // Keep the real block-row and anchor-row maps: the last context row need not be row seven.
      layout.q_row_map.resize(2 * block_size, 0);
      layout.qkv_row_map.resize(2 * block_size, static_cast<int32_t>(block_size));
      num_ctx_rows = block_size;
    }
  } else if (padded_multislot_decode || padded_batch_decode_step) {
    const size_t padded_tokens = CheckedMultiply(served.size(), 2 * block_size, "DFlash 2 padded decode rows");
    layout.q_row_map.resize(padded_tokens, 0);
    layout.qkv_row_map.resize(padded_tokens, static_cast<int32_t>(num_block_rows));
    num_ctx_rows = CheckedMultiply(served.size(), block_size, "DFlash 2 padded context rows");
    uniform_ingest = true;
  }
  const size_t num_tokens = layout.q_row_map.size();
  auto device = model_->p_device_inputs_;
  // Bucketing the width lets a growing context keep replaying one captured graph instead of
  // retiring one at every block boundary; columns past the live KV length are never read. Steps
  // that cannot be captured keep the exact width so their bound inputs are unchanged. A pinned
  // drafter instead uses the full width for every step and captures decode steps only.
  const bool pinned_width = BlockDrafterPinsBlockTableWidth(
      graph_capture_enabled_, ring_blocks_ != 0, pin_block_table_width_, device_selection);
  const bool graph_eligible =
      (!fixed_single_request_ || fixed_graph_step) &&
      BlockDrafterGraphCaptureAllowed(graph_capture_enabled_,
                                      uniform_ingest || padded_multislot_decode || padded_batch_decode_step,
                                      max_blocks, max_block_table_columns_) &&
      (!pinned_width || padded_multislot_decode ||
       BlockDrafterCapturesPinnedStep(drafts_wanted || context_only, num_ctx_rows, block_size, served.size(),
                                      device_selection, padded_batch_decode_step));
  const size_t block_table_columns =
      (fixed_single_request_ || pinned_width)
          ? std::max(max_blocks, max_block_table_columns_)
          : (graph_eligible ? GetGraphBlockTableColumns(max_blocks, max_block_table_columns_)
                            : max_blocks);
  auto fill_int32 = [this](Tensor& tensor, const std::vector<int32_t>& values) {
    if (values.empty()) return;  // a context-only step's block rows: the zero-shaped tensor is bound as it is
    auto span = Staging(tensor);
    std::memcpy(span.CpuSpan().data(), values.data(), values.size() * sizeof(int32_t));
    span.CopyCpuRangeToDevice();
  };

  auto& packed_aux = StepTensor(step_tensors_.packed_aux, device, aux_type_,
                                {static_cast<int64_t>(num_ctx_rows),
                                 static_cast<int64_t>(aux_hidden_size_)});
  const size_t aux_row_bytes =
      CheckedMultiply(aux_hidden_size_, Ort::SizeOf(aux_type_), "DFlash 2 auxiliary row bytes");
  auto source_bytes = aux_hidden_states.GetByteSpan();
  auto destination_bytes = packed_aux.GetByteSpan();
  size_t destination_row = 0;
  // Packed row of each feed's last ingested context row (-1: none), for drafters that score from it.
  std::vector<int32_t> last_context_row(feeds.size(), -1);
  for (const size_t i : served) {
    if (ingest_count[i] == 0) {
      continue;
    }
    auto dst_sub = destination_bytes.subspan(destination_row * aux_row_bytes, ingest_count[i] * aux_row_bytes);
    auto src_sub = source_bytes.subspan(ingest_begin[i] * aux_row_bytes, ingest_count[i] * aux_row_bytes);
    dst_sub.CopyFrom(src_sub);
    last_context_row[i] = CheckedMetadataValue(destination_row + ingest_count[i] - 1,
                                               "DFlash 2 anchor context row");
    destination_row += ingest_count[i];
  }

  constexpr auto int32_type = Ort::TypeToTensorType<int32_t>;
  Tensor* input_ids_ptr = nullptr;
  Tensor* embeddings = nullptr;
  Tensor* q_row_map = nullptr;
  Tensor* qkv_row_map_ptr = nullptr;
  Tensor* block_row_index_ptr = nullptr;
  Tensor* anchor_row_index = nullptr;
  Tensor* cumulative_ptr = nullptr;
  Tensor* past_lengths_ptr = nullptr;

  // The packed views hold full blocks.
  const bool packed_single_decode =
      block_size == full_block_size &&
      step_tensors_.packed_views.CanPackSingleDecode(served.size(), block_feed_indices.size(), num_block_rows, block_size,
                                                     num_tokens, fixed_graph_step, staging_.FreshMirrorPerUpload());

  if ((fixed_graph_step && !model_->cpu_embedding_) || packed_single_decode) {
    const auto& feed = feeds[block_feed_indices[0]];
    const int64_t anchor_id = feed.wants_drafts ? feed.anchor_token : config_.mask_token_id;
    int32_t anchor_row = last_context_row[block_feed_indices[0]];
    if (anchor_row < 0) {
      if (!config_.inputs.anchor_row_index.empty() && (drafts_wanted || num_ctx_rows == 0)) {
        throw std::logic_error("A DFlash 2 query block with an anchor_row_index input needs a context row.");
      }
      anchor_row = 0;
    }
    step_tensors_.packed_views.PopulateInputs(
        anchor_id, config_.mask_token_id, block_size, fixed_graph_step, has_q_row_map_,
        !config_.inputs.anchor_row_index.empty(), anchor_row,
        layout.block_row_index, layout.cumulative_sequence_lengths, layout.past_sequence_lengths,
        layout.q_row_map, layout.qkv_row_map,
        input_ids_ptr, q_row_map, qkv_row_map_ptr, block_row_index_ptr,
        anchor_row_index, cumulative_ptr, past_lengths_ptr);

    if (model_->cpu_embedding_) {
      embeddings = &StepTensor(step_tensors_.embeddings, device, model_->cpu_embedding_->type_,
                               {static_cast<int64_t>(block_size), model_->cpu_embedding_->hidden_size_});
      model_->cpu_embedding_->RunBlockWithCachedMask(
          anchor_id, config_.mask_token_id, block_size, *embeddings, step_tensors_.embedding_workspace);
    }
  } else {
    auto& input_ids = StepTensor(
        step_tensors_.input_ids, device, Ort::TypeToTensorType<int64_t>,
        any_block_rows_ ? std::vector<int64_t>{static_cast<int64_t>(block_feed_indices.size()), static_cast<int64_t>(block_size)}
                        : std::vector<int64_t>{static_cast<int64_t>(num_block_rows)});
    if (model_->cpu_embedding_) {
      embeddings = &StepTensor(step_tensors_.embeddings, device, model_->cpu_embedding_->type_,
                               {static_cast<int64_t>(num_block_rows), model_->cpu_embedding_->hidden_size_});
    }
    if (num_block_rows > 0) {
      auto span = Staging(input_ids);
      auto cpu = std::span<int64_t>{reinterpret_cast<int64_t*>(span.CpuSpan().data()), input_ids.GetElementCount()};
      for (size_t slot = 0; slot < block_feed_indices.size(); ++slot) {
        const auto& feed = feeds[block_feed_indices[slot]];
        cpu[slot * block_size] = feed.wants_drafts ? feed.anchor_token : config_.mask_token_id;
        for (size_t row = 1; row < block_size; ++row) {
          cpu[slot * block_size + row] = config_.mask_token_id;
        }
      }
      span.CopyCpuRangeToDevice();
      if (embeddings) {
        model_->cpu_embedding_->Run(cpu, *embeddings, step_tensors_.embedding_workspace);
      }
    }
    input_ids_ptr = &input_ids;
    if (has_q_row_map_) {
      q_row_map = &StepTensor(step_tensors_.q_row_map, device, int32_type,
                              {static_cast<int64_t>(num_tokens)});
      fill_int32(*q_row_map, layout.q_row_map);
    }
    qkv_row_map_ptr = &StepTensor(step_tensors_.qkv_row_map, device, int32_type,
                                  {static_cast<int64_t>(num_tokens)});
    fill_int32(*qkv_row_map_ptr, layout.qkv_row_map);
    block_row_index_ptr = &StepTensor(step_tensors_.block_row_index, device, int32_type,
                                      {static_cast<int64_t>(num_block_rows)});
    fill_int32(*block_row_index_ptr, layout.block_row_index);
    if (!config_.inputs.anchor_row_index.empty()) {
      anchor_row_index = &StepTensor(step_tensors_.anchor_row_index, device, int32_type,
                                     {static_cast<int64_t>(block_feed_indices.size())});
      std::vector<int32_t> anchor_rows;
      anchor_rows.reserve(block_feed_indices.size());
      for (const size_t feed_index : block_feed_indices) {
        int32_t row = last_context_row[feed_index];
        if (row < 0) {
          if (drafts_wanted || num_ctx_rows == 0) {
            throw std::logic_error("A DFlash 2 query block with an anchor_row_index input needs a context row.");
          }
          row = 0;
        }
        anchor_rows.push_back(row);
      }
      fill_int32(*anchor_row_index, anchor_rows);
    }
    cumulative_ptr = &StepTensor(step_tensors_.cumulative_sequence_lengths, device, int32_type,
                                 {static_cast<int64_t>(served.size() + 1)});
    fill_int32(*cumulative_ptr, layout.cumulative_sequence_lengths);
    past_lengths_ptr = &StepTensor(step_tensors_.past_sequence_lengths, device, int32_type,
                                   {static_cast<int64_t>(served.size())});
    fill_int32(*past_lengths_ptr, layout.past_sequence_lengths);
  }

  const size_t prev_gen = buffer_generation_;
  auto& block_table = StepTensor(
      step_tensors_.block_table, device, int32_type,
      {static_cast<int64_t>(served.size()), static_cast<int64_t>(block_table_columns)});
  bool rings_match = ring_blocks_ != 0 && buffer_generation_ == prev_gen &&
                     step_tensors_.last_block_table_columns == block_table_columns &&
                     step_tensors_.last_block_table_rings.size() == served.size();
  if (rings_match) {
    for (size_t row = 0; row < served.size(); ++row) {
      if (step_tensors_.last_block_table_rings[row] != requests_[feeds[served[row]].request].blocks) {
        rings_match = false;
        break;
      }
    }
  }
  if (!rings_match) {
    auto span = Staging(block_table);
    auto cpu = std::span<int32_t>{reinterpret_cast<int32_t*>(span.CpuSpan().data()), block_table.GetElementCount()};
    for (size_t row = 0; row < served.size(); ++row) {
      const auto& blocks = requests_[feeds[served[row]].request].blocks;
      auto columns = cpu.subspan(row * block_table_columns, block_table_columns);
      if (ring_blocks_ == 0) {
        const size_t used = std::min(blocks.size(), block_table_columns);
        std::copy_n(blocks.begin(), used, columns.begin());
        std::fill(columns.begin() + used, columns.end(), int32_t{-1});
        continue;
      }
      // A windowed drafter repeats its ring across every column: column j holds the block that
      // owns position j * block_size, which is ring[j % ring_blocks]. Every column is written, so
      // the reused buffer never exposes a stale id.
      for (size_t column = 0; column < block_table_columns; ++column) {
        columns[column] = blocks[column % blocks.size()];
      }
    }
    span.CopyCpuRangeToDevice();
    if (ring_blocks_ != 0) {
      step_tensors_.last_block_table_rings.resize(served.size());
      for (size_t row = 0; row < served.size(); ++row) {
        step_tensors_.last_block_table_rings[row] = requests_[feeds[served[row]].request].blocks;
      }
      step_tensors_.last_block_table_columns = block_table_columns;
    } else {
      step_tensors_.last_block_table_rings.clear();
      step_tensors_.last_block_table_columns = 0;
    }
  }

  auto& metadata = StepTensor(step_tensors_.attention_metadata, GetDeviceInterface(DeviceType::CPU),
                              int32_type, {3});

  const size_t batch = block_feed_indices.size();
  const bool use_packed_outputs =
      fixed_single_request_ ||
      (step_tensors_.packed_views.fixed_candidate_ids != nullptr && batch == 1 && block_size == full_block_size);
  Tensor& candidate_ids = fixed_single_request_
                              ? *step_tensors_.candidate_ids
                              : (use_packed_outputs
                                     ? *step_tensors_.packed_views.fixed_candidate_ids
                                     : StepTensor(step_tensors_.candidate_ids, device, int32_type,
                                                  {static_cast<int64_t>(batch), static_cast<int64_t>(num_spec),
                                                   static_cast<int64_t>(top_k)}));
  Tensor& scores = fixed_single_request_
                       ? *step_tensors_.scores
                       : (use_packed_outputs
                              ? *step_tensors_.packed_views.fixed_scores
                              : StepTensor(step_tensors_.scores, device, Ort::TypeToTensorType<float>,
                                           {static_cast<int64_t>(batch), static_cast<int64_t>(num_spec),
                                            static_cast<int64_t>(top_k), static_cast<int64_t>(top_k)}));
  // Everything the captured launches bake in: the packed row counts, the block-table width, the
  // generation of the buffers those launches recorded addresses for, and whether every sequence's
  // KV length is past kDflash2LongKvLength (see the attention metadata below).
  const bool long_kv = static_cast<int64_t>(layout.min_kv_len) > kDflash2LongKvLength;
  // The layers that read the target's cache see one sequence per draft block: its committed rows and the block's own.
  AttentionMetadataValues target_metadata{};
  size_t target_columns = 0;
  if (ReadsTargetCache()) {
    std::vector<int32_t> past(batch), cumulative(batch + 1, 0);
    size_t longest = 1, shortest = batch == 0 ? 1 : std::numeric_limits<size_t>::max();
    for (size_t slot = 0; slot < batch; ++slot) {
      const auto& feed = feeds[block_feed_indices[slot]];
      const size_t committed = CheckedAdd(feed.first_position, feed.aux_row_count, "Drafter target KV length");
      past[slot] = CheckedMetadataValue(committed, "Drafter target KV length");
      cumulative[slot + 1] = CheckedMetadataValue((slot + 1) * block_size, "Drafter target query rows");
      longest = std::max(longest, committed + block_size);
      shortest = std::min(shortest, committed + block_size);
    }
    target_columns = (longest - 1) / paged_block_size_ + 1;
    if (graph_eligible) target_columns = GetGraphBlockTableColumns(target_columns, max_target_block_table_columns_);
    std::vector<int32_t> table;
    FillTargetBlockTable(feeds, block_feed_indices, block_size, target_columns, table);
    Upload(step_tensors_.target_past_sequence_lengths, {static_cast<int64_t>(batch)}, past);
    Upload(step_tensors_.target_cumulative_sequence_lengths, {static_cast<int64_t>(batch + 1)}, cumulative);
    const std::vector<int64_t> table_shape{static_cast<int64_t>(batch), static_cast<int64_t>(target_columns)};
    if (table == step_tensors_.last_target_block_table && step_tensors_.target_block_table &&
        step_tensors_.last_target_block_table_columns == target_columns &&
        step_tensors_.last_target_block_table_generation == buffer_generation_) {
      StepTensor(step_tensors_.target_block_table, device, int32_type, table_shape);
    } else {
      Upload(step_tensors_.target_block_table, table_shape, table);
      step_tensors_.last_target_block_table = std::move(table);
      step_tensors_.last_target_block_table_columns = target_columns;
      step_tensors_.last_target_block_table_generation = buffer_generation_;
    }
    target_metadata = {static_cast<int32_t>(block_size), CheckedMetadataValue(longest, "Drafter target KV length"),
                       CheckedMetadataValue(shortest, "Drafter target KV length")};
    if (graph_eligible) {
      target_metadata = GetAttentionMetadataForGraphStep(target_metadata, target_columns, paged_block_size_);
    }
  }
  const size_t known_graph_shapes = graph_ids_.size();
  auto* annotation =
      graph_eligible
          ? graph_ids_.GetOrReplace(
                GraphAnnotationIds::Key{
                    served.size(), batch, num_ctx_rows, block_table_columns,
                    (fixed_graph_step || padded_multislot_decode || padded_batch_decode_step)
                        ? 2 * block_size
                        : static_cast<size_t>(layout.max_query_len),
                    buffer_generation_, long_kv ? size_t{1} : size_t{0}, block_size, target_columns,
                    static_cast<size_t>(target_metadata.max_kv_len_lower_bound)},
                [this](int stale_id) {
#if ORT_API_VERSION >= 27
                  try {
                    model_->session_->ReleaseCapturedGraph(stale_id);
                    return true;
                  } catch (const std::exception&) {
                  }
#endif
                  return false;
                })
          : nullptr;
  const bool capture = annotation != nullptr;
  const int annotation_id = capture ? annotation->id : -1;
  last_graph_annotation_id_ = annotation_id;
  if (capture && graph_ids_.size() != known_graph_shapes && g_log.enabled && g_log.graph_capture) {
    Log("graph_capture") << "dflash2 batch=" << batch << " context_rows=" << num_ctx_rows
                         << " -> graph id " << annotation_id << std::endl;
  }
  if (graph_capture_enabled_) {
    run_options_->AddConfigEntry("gpu_graph_id", std::to_string(annotation_id).c_str());
    // A replayed step that proposes drafts reads its outputs back below with a synchronizing copy,
    // so the run itself need not wait for the device; the copy also drains the uploads from the
    // step tensors' host mirrors before the next step rewrites them. A step that selects its drafts on
    // the device has no such copy: a caller that proposes again without waiting for the device takes
    // fresh mirrors (SetFreshStagingMirrors).
    const bool async_run = device_selection ||
                           (capture && drafts_wanted && device->GetType() == DeviceType::CUDA);
    run_options_->AddConfigEntry("disable_synchronize_execution_providers", async_run ? "1" : "0");
  }

  // Not fetching the selector outputs does not prune their producers: ORT builds without training
  // support execute the whole graph regardless of the requested fetches, so the LM head and
  // selector still run on intermediate prefill chunks. The saving here is the skipped output copy
  // and, for UBTree on CUDA, the append-only attention metadata sentinel below. Use these only
  // in eager runs: a dummy prefill block can share a graph key with a real proposal of the same
  // shape, and PagedAttention reads the sentinel on the host at capture time.
  static const bool prune_prefill_outputs = []() {
    bool enabled = true;
    GetEnv("ORTGENAI_BLOCK_DRAFTER_PRUNE_PREFILL", enabled);
    return enabled;
  }();
  const bool omit_draft_outputs =
      prune_prefill_outputs && !capture && !drafts_wanted && !fixed_graph_step && !device_selection &&
      !caches_.empty();

  {
    // A captured step bakes these bounds into its launch dimensions and never re-runs the host code
    // that read them, so they must bound the whole bucket rather than this step. The kernel re-reads
    // the exact per-sequence lengths from device memory, which is what keeps replay correct as the
    // sequences grow.
    const AttentionMetadataValues exact_values{
        (fixed_graph_step || padded_multislot_decode || padded_batch_decode_step)
            ? static_cast<int32_t>(2 * block_size)
            : layout.max_query_len,
        layout.max_kv_len, layout.min_kv_len};
    AttentionMetadataValues values =
        capture ? GetAttentionMetadataForGraphStep(
                      exact_values, block_table_columns, paged_block_size_)
                : exact_values;
    // A pinned or bucketed block-table width does not bound the live KV length from below, so the
    // bucket's lower bound may be withdrawn. Steps of a long-KV graph all exceed kDflash2LongKvLength,
    // which lets the attention split the keys of their few query rows across the GPU.
    if (capture && long_kv) {
      values.max_kv_len_lower_bound =
          std::max(values.max_kv_len_lower_bound, static_cast<int32_t>(kDflash2LongKvLength + 1));
    }
    auto span = metadata.GetDeviceSpan<int32_t>();
    auto cpu = span.CpuSpan();
    cpu[0] = values.max_query_len_bound;
    cpu[1] = values.max_kv_len_bound;
    // On intermediate UBTree prefill chunks (!drafts_wanted), context hidden states across all 5
    // drafter layers come directly from aux_hidden_states (never reading PagedAttention output 0),
    // so CUDA PagedAttention only needs to normalize/rotate and append K/V into the paged cache.
    cpu[2] = (omit_draft_outputs && config_.is_ubtree && device->GetType() == DeviceType::CUDA)
                 ? int32_t{-2}
                 : values.max_kv_len_lower_bound;
  }

  std::vector<const char*> input_names{
      config_.inputs.aux_hidden_states.c_str(), config_.inputs.input_ids.c_str(),
      config_.inputs.qkv_row_map.c_str(),
      config_.inputs.block_row_index.c_str(), config_.inputs.cumulative_sequence_lengths.c_str(),
      config_.inputs.past_sequence_lengths.c_str(), config_.inputs.block_table.c_str()};
  std::vector<OrtValue*> inputs{packed_aux.GetOrtTensor(), input_ids_ptr->GetOrtTensor(),
                                qkv_row_map_ptr->GetOrtTensor(),
                                block_row_index_ptr->GetOrtTensor(), cumulative_ptr->GetOrtTensor(),
                                past_lengths_ptr->GetOrtTensor(), block_table.GetOrtTensor()};
  if (!config_.inputs.attention_metadata.empty()) {
    input_names.push_back(config_.inputs.attention_metadata.c_str());
    inputs.push_back(metadata.GetOrtTensor());
  }
  if (q_row_map) {
    input_names.push_back(config_.inputs.q_row_map.c_str());
    inputs.push_back(q_row_map->GetOrtTensor());
  }
  if (embeddings) {
    input_names.push_back(config_.inputs.embeddings.c_str());
    inputs.push_back(embeddings->GetOrtTensor());
  }
  if (anchor_row_index) {
    input_names.push_back(config_.inputs.anchor_row_index.c_str());
    inputs.push_back(anchor_row_index->GetOrtTensor());
  }
  if (ReadsTargetCache()) {
    auto& target_bounds = StepTensor(step_tensors_.target_attention_metadata, GetDeviceInterface(DeviceType::CPU),
                                     int32_type, {3});
    const auto packed = PackAttentionMetadata(target_metadata);
    std::copy(packed.begin(), packed.end(), target_bounds.GetDeviceSpan<int32_t>().CpuSpan().begin());
    for (const auto& [name, tensor] :
         {std::pair{kTargetPastLengthsInput, &step_tensors_.target_past_sequence_lengths},
          std::pair{kTargetCumulativeLengthsInput, &step_tensors_.target_cumulative_sequence_lengths},
          std::pair{kTargetBlockTableInput, &step_tensors_.target_block_table},
          std::pair{kTargetAttentionMetadataInput, &step_tensors_.target_attention_metadata}}) {
      input_names.push_back(name);
      inputs.push_back((*tensor)->GetOrtTensor());
    }
  }
  for (const auto& [name, value] : external_inputs_) {
    input_names.push_back(name.c_str());
    inputs.push_back(value);
  }
  std::vector<const char*> output_names;
  std::vector<OrtValue*> outputs;
  output_names.reserve(caches_.size() + 2);
  outputs.reserve(caches_.size() + 2);
  if (!omit_draft_outputs) {
    output_names.push_back(config_.outputs.candidate_ids.c_str());
    output_names.push_back(config_.outputs.scores.c_str());
    outputs.push_back(candidate_ids.GetOrtTensor());
    outputs.push_back(scores.GetOrtTensor());
  }
  for (size_t i = 0; i < caches_.size(); ++i) {
    input_names.push_back(cache_input_names_[i].c_str());
    inputs.push_back(caches_[i]->GetOrtTensor());
    output_names.push_back(cache_output_names_[i].c_str());
    outputs.push_back(caches_[i]->GetOrtTensor());
  }

  if (device_selection) {
    run_options_->AddConfigEntry("disable_synchronize_execution_providers", "1");
  }
  if (fixed_graph_step && !embeddings) {
    if (!step_tensors_.fixed_binding || step_tensors_.fixed_binding_generation != buffer_generation_ ||
        step_tensors_.fixed_binding_block_cols != block_table_columns) {
      auto binding = OrtIoBinding::Create(*model_->session_);
      for (size_t i = 0; i < input_names.size(); ++i) {
        binding->BindInput(input_names[i], *inputs[i]);
      }
      for (size_t i = 0; i < output_names.size(); ++i) {
        binding->BindOutput(output_names[i], *outputs[i]);
      }
      step_tensors_.fixed_binding = std::move(binding);
      step_tensors_.fixed_binding_generation = buffer_generation_;
      step_tensors_.fixed_binding_block_cols = block_table_columns;
    }
    model_->session_->Run(run_options_.get(), *step_tensors_.fixed_binding);
  } else {
    model_->session_->Run(run_options_.get(), input_names.data(), inputs.data(), input_names.size(),
                          output_names.data(), outputs.data(), output_names.size());
  }
  last_run_was_graph_warmup_ = capture && annotation->NoteSuccessfulRun();
  step_tensors_.last_used_packed_outputs = use_packed_outputs;
  vmm_pool_.NoteStepCompleted(drafts_wanted, graph_capture_enabled_, capture, annotation_id);

  for (const size_t i : served) {
    const auto& feed = feeds[i];
    auto& request_state = requests_.at(feed.request);
    request_state.adaptive_proposal = {};
    request_state.cached_positions = CheckedAdd(
        feed.first_position, feed.aux_row_count, "DFlash 2 cached positions");
  }

  const auto trace = GetEnv("ORT_GENAI_TRACE_SPECULATIVE");
  const bool trace_greedy = !trace.empty() && trace.front() == '1';
  if (!drafts_wanted || (device_selection && !trace_greedy)) {
    return true;
  }

  // The spans own the host mirrors these point into, so they must outlive the reads below.
  DeviceSpan<int32_t> candidate_span;
  DeviceSpan<float> scores_span;
  std::span<const int32_t> candidate_cpu;
  std::span<const float> scores_cpu;
  if (use_packed_outputs) {
    auto [cand_span, sc_span] = step_tensors_.packed_views.CopyOutputsToCpu(num_spec, top_k);
    candidate_cpu = cand_span;
    scores_cpu = sc_span;
  } else {
    candidate_span = candidate_ids.GetDeviceSpan<int32_t>();
    scores_span = scores.GetDeviceSpan<float>();
    candidate_cpu = candidate_span.CopyDeviceToCpu();
    scores_cpu = scores_span.CopyDeviceToCpu();
  }
  if (trace_greedy) {
    for (size_t slot = 0; slot < block_feed_indices.size(); ++slot) {
      const auto& feed = feeds[block_feed_indices[slot]];
      if (feed.wants_independent_sampling || feed.wants_lattice) continue;
      std::ostringstream record;
      record << std::setprecision(9)
             << "{\"event\":\"draft\",\"request\":" << reinterpret_cast<uintptr_t>(feed.request)
             << ",\"base\":" << feed.first_position + feed.aux_row_count + 1
             << ",\"context_first\":" << feed.first_position << ",\"context_rows\":" << feed.aux_row_count
             << ",\"anchor\":" << feed.anchor_token << ",\"device_selection\":" << (device_selection ? 1 : 0)
             << ",\"top_k\":" << top_k << ",\"steps\":[";
      size_t previous = 0;
      for (size_t step = 0; step < num_spec; ++step) {
        const size_t candidate_offset = (slot * num_spec + step) * top_k;
        const float* values = scores_cpu.data() + (candidate_offset + previous) * top_k;
        const size_t best = static_cast<size_t>(std::max_element(values, values + top_k) - values);
        record << (step == 0 ? "" : ",") << "{\"offset\":" << step << ",\"previous_index\":" << previous
               << ",\"chosen_index\":" << best << ",\"chosen\":" << candidate_cpu[candidate_offset + best]
               << ",\"candidates\":[";
        for (size_t candidate = 0; candidate < top_k; ++candidate) {
          record << (candidate == 0 ? "" : ",") << "[" << candidate_cpu[candidate_offset + candidate] << ",";
          if (std::isfinite(values[candidate]))
            record << values[candidate];
          else
            record << "null";
          record << "]";
        }
        record << "]}";
        previous = best;
      }
      record << "]}";
      std::cout << "SpeculativeTrace " << record.str() << std::endl;
    }
  }
  if (device_selection) return true;
  for (size_t slot = 0; slot < block_feed_indices.size(); ++slot) {
    const size_t feed_index = block_feed_indices[slot];
    if (feeds[feed_index].wants_independent_sampling && draft_distributions) {
      auto& out = (*draft_distributions)[feed_index];
      out.reserve(num_spec);
      for (size_t step = 0; step < num_spec; ++step) {
        const size_t candidate_offset = (slot * num_spec + step) * top_k;
        const size_t score_offset = candidate_offset * top_k;
        out.push_back(BuildIndependentDraftDistribution(
            candidate_cpu.data() + candidate_offset,
            scores_cpu.data() + score_offset,
            top_k, config_.sampling_temperature,
            config_.sampling_top_p, config_.sampling_min_p));
      }
      continue;
    }
    if (feeds[feed_index].wants_lattice && lattices) {
      auto& lattice = (*lattices)[feed_index];
      const size_t candidate_offset = slot * num_spec * top_k;
      lattice.top_k = top_k;
      lattice.candidate_ids.assign(candidate_cpu.begin() + candidate_offset,
                                   candidate_cpu.begin() + candidate_offset + num_spec * top_k);
      lattice.scores.assign(scores_cpu.begin() + candidate_offset * top_k,
                            scores_cpu.begin() + (candidate_offset + num_spec * top_k) * top_k);
      continue;
    }
    // Greedy walk of the lattice: slot l's chosen candidate index selects the row of slot l+1's
    // score matrix, so the drafted block is one coherent path rather than seven independent argmaxes.
    const bool use_adaptive = feeds[feed_index].adaptive_draft_width && block_feed_indices.size() == 1 &&
                              !AdaptiveDraftBuckets(num_spec).empty();

    auto& out = drafts[feed_index];
    out.reserve(num_spec);
    std::array<float, 16> step_conf{};
    size_t previous = 0;
    for (size_t step = 0; step < num_spec; ++step) {
      const float* row = scores_cpu.data() + ((slot * num_spec + step) * top_k + previous) * top_k;
      const size_t best = static_cast<size_t>(std::max_element(row, row + top_k) - row);
      out.push_back(candidate_cpu[(slot * num_spec + step) * top_k + best]);
      if (use_adaptive && num_spec <= step_conf.size()) {
        const float max_v = row[best];
        float denom = 0.0f;
        for (size_t j = 0; j < top_k; ++j) {
          denom += std::exp(row[j] - max_v);
        }
        step_conf[step] = denom > 0.0f ? (1.0f / denom) : 0.0f;
      }
      previous = best;
    }

    // Confidence-calibrated adaptive verify width, cut to one of AdaptiveDraftBuckets so the
    // target's CUDA graph captures stay bounded to three steady widths.
    if (use_adaptive) {
      out.resize(SelectAdaptiveDraftWidth(feeds[feed_index].request,
                                          std::span<const float>(step_conf.data(), num_spec), /*sampled=*/false));
    }
  }
  return true;
}

void BlockDrafter::LogUnreadableGammaWarning() {
  // Claim the warning before invoking user callbacks, which may log or re-enter the Engine.
  static std::atomic_flag warned = ATOMIC_FLAG_INIT;
  if (warned.test_and_set(std::memory_order_relaxed)) {
    return;
  }
  try {
    Log("warning", "Could not read ORTGENAI_DFLASH2_ADAPTIVE_GAMMA; using the default DFlash2 gamma.");
  }
#if defined(__GLIBCXX__)
  catch (abi::__forced_unwind&) {
    throw;
  }
#endif
  catch (...) {
    // Diagnostics must not fail a step whose proposals already used the cached fallback.
  }
}

std::span<const size_t> BlockDrafter::AdaptiveDraftBuckets(size_t num_draft_tokens) noexcept {
  static constexpr std::array<size_t, 3> kSevenDraftBuckets{2, 4, 7};
  static constexpr std::array<size_t, 3> kFifteenDraftBuckets{3, 7, 15};
  if (num_draft_tokens == 7) return kSevenDraftBuckets;
  if (num_draft_tokens == 15) return kFifteenDraftBuckets;
  return {};
}

bool BlockDrafter::IsAdaptiveDraftEnabled(const Config::Model::Dflash2& config, size_t request_count,
                                          bool greedy, size_t max_draft_tokens) noexcept {
  const size_t num_spec = config.num_draft_tokens > 0 ? static_cast<size_t>(config.num_draft_tokens) : 0;
  if (config.filename.empty() || AdaptiveDraftBuckets(num_spec).empty() ||
      request_count != 1 || max_draft_tokens < num_spec) return false;
  static const bool adaptive_dspark = []() {
    const char* v = std::getenv("ORTGENAI_DSPARK_ADAPTIVE_DRAFT");
    return v == nullptr || std::atoi(v) != 0;
  }();
  static const bool adaptive_dflash2 = []() {
    const char* v = std::getenv("ORTGENAI_DFLASH2_ADAPTIVE_DRAFT");
    return v == nullptr || std::atoi(v) != 0;
  }();
  static const bool adaptive_sampled = []() {
    const char* v = std::getenv("ORTGENAI_DFLASH2_ADAPTIVE_SAMPLED_DRAFT");
    return v == nullptr || std::atoi(v) != 0;
  }();
  if (!greedy &&
      (config.is_dspark || num_spec != 15 || !adaptive_sampled ||
       config.sampled_proposal != Config::Model::Dflash2::SampledProposal::Lattice)) {
    // A sampled turn adapts only a 15-draft lattice proposal, whose sampled path carries its confidences.
    return false;
  }
  return config.is_dspark ? adaptive_dspark : (adaptive_dflash2 && config.selector_top_k >= 8);
}

namespace {

constexpr bool IsLongAdaptiveContext(size_t context_length) noexcept {
  return context_length >= 16 * 1024;
}

// The adaptive widths whose verify steps train the cost estimates: a 15-draft drafter's, else the 7-draft ones.
std::span<const size_t> CostedAdaptiveWidths(int num_draft_tokens) noexcept {
  const auto widths = BlockDrafter::AdaptiveDraftBuckets(static_cast<size_t>(std::max(0, num_draft_tokens)));
  return widths.empty() ? BlockDrafter::AdaptiveDraftBuckets(7) : widths;
}

// The index of the adaptive width that verifies `verify_tokens` rows, or buckets.size().
size_t AdaptiveVerifyBucket(std::span<const size_t> buckets, size_t verify_tokens) noexcept {
  const auto it = std::find_if(buckets.begin(), buckets.end(),
                               [verify_tokens](size_t width) { return width + 1 == verify_tokens; });
  return static_cast<size_t>(it - buckets.begin());
}

void UpdateVerifyEma(float& ema, float step_ms) noexcept {
  if (ema <= 0.0f) {
    ema = step_ms;
  } else {
    const float clamped = std::clamp(step_ms, ema * 0.4f, ema * 2.5f);
    ema = 0.85f * ema + 0.15f * clamped;
  }
}

}  // namespace

BlockDrafter::AdaptiveProposal BlockDrafter::LastAdaptiveProposal(const Request* request) const noexcept {
  const auto it = requests_.find(request);
  return it == requests_.end() ? AdaptiveProposal{} : it->second.adaptive_proposal;
}

std::array<float, 3> BlockDrafter::AdaptiveCostPriors() const noexcept {
  // A 15-draft H200 round (target verify plus drafter) takes 9.3 / 9.5 / 10.8 ms at 4 / 8 / 16 verify rows.
  if (config_.num_draft_tokens == 15) return {0.86f, 0.88f, 1.0f};
  return config_.is_dspark ? std::array<float, 3>{1.000f, 1.161f, 1.300f}
                           : std::array<float, 3>{1.000f, 1.300f, 1.600f};
}

std::array<float, 3> BlockDrafter::AdaptiveVerifyCosts(size_t context_length) const noexcept {
  const std::array<float, 3> prior = AdaptiveCostPriors();
  const auto& ema = adaptive_verify_ema_ms_[!config_.is_dspark && IsLongAdaptiveContext(context_length)];
  // Anchor unseen widths only to costs measured in this context class, or use the original priors.
  const auto ref = std::find_if(ema.begin(), ema.end(), [](float ms) { return ms > 0.0f; });
  if (ref == ema.end()) return prior;
  const float ref_prior = prior[static_cast<size_t>(ref - ema.begin())];
  auto cost = ema;
  for (size_t i = 0; i < cost.size(); ++i) {
    if (cost[i] <= 0.0f) cost[i] = *ref * (prior[i] / ref_prior);
  }
  return cost;
}

void BlockDrafter::RecordDsparkVerifyStepLatency(size_t verify_tokens, float step_ms) noexcept {
  if (!(step_ms > 0.0f && std::isfinite(step_ms))) return;
  const auto buckets = CostedAdaptiveWidths(config_.num_draft_tokens);
  const size_t bucket = AdaptiveVerifyBucket(buckets, verify_tokens);
  if (bucket == buckets.size()) return;
  if (dspark_verify_warmup_[bucket] < 2) {
    ++dspark_verify_warmup_[bucket];
    return;
  }
  UpdateVerifyEma(adaptive_verify_ema_ms_[0][bucket], step_ms);
}

void BlockDrafter::RecordDflash2VerifyStepLatency(size_t verify_tokens, float step_ms, size_t verify_context_length,
                                                  size_t next_context_length, bool graph_warmup) noexcept {
  const bool long_context = IsLongAdaptiveContext(verify_context_length);
  // This is a composite time: do not attribute a verify and a proposal on opposite sides of 16K
  // to either context. The next verify step starts in the new class and can train it normally.
  if (graph_warmup || long_context != IsLongAdaptiveContext(next_context_length) ||
      !(step_ms > 0.0f && std::isfinite(step_ms))) return;
  const auto buckets = CostedAdaptiveWidths(config_.num_draft_tokens);
  const size_t bucket = AdaptiveVerifyBucket(buckets, verify_tokens);
  if (bucket == buckets.size()) return;
  UpdateVerifyEma(adaptive_verify_ema_ms_[long_context][bucket], step_ms);
}

size_t BlockDrafter::SelectAdaptiveDraftWidth(std::span<const float> step_conf, bool is_dspark,
                                              const std::array<float, 3>& cost_ratio,
                                              size_t context_length, float dflash2_gamma_override,
                                              std::span<const size_t> buckets) noexcept {
  static constexpr std::array<size_t, 3> kDefaultBuckets{2, 4, 7};
  if (buckets.size() != kDefaultBuckets.size()) buckets = kDefaultBuckets;
  if (step_conf.size() < buckets.back()) return step_conf.size();
  // The lower exponent improves 32K verifier throughput but regresses the 8K case.
  const float dflash2_gamma =
      (dflash2_gamma_override > 0.0f)
          ? dflash2_gamma_override
          : (IsLongAdaptiveContext(context_length) ? 1.0f : 1.25f);
  constexpr float kDsparkCalibration = 0.72f;
  size_t best_k = buckets.back();
  float best_rate = -1.0f;
  for (size_t bi = 0; bi < buckets.size(); ++bi) {
    const size_t k_cand = buckets[bi];
    float exp_tokens = 1.0f;
    float surv = 1.0f;
    for (size_t s = 0; s < k_cand; ++s) {
      const float c = std::clamp(step_conf[s], 0.0f, 1.0f);
      const float p_acc = is_dspark ? (kDsparkCalibration * c) : std::pow(c, dflash2_gamma);
      surv *= p_acc;
      exp_tokens += surv;
    }
    const float denom = cost_ratio[bi] > 0.0f ? cost_ratio[bi] : 1.0f;
    const float rate = exp_tokens / denom;
    if (rate > best_rate) {
      best_rate = rate;
      best_k = k_cand;
    }
  }
  return best_k;
}

size_t BlockDrafter::SelectAdaptiveDraftWidth(const Request* request, std::span<const float> step_conf, bool sampled) {
  const auto buckets = AdaptiveDraftBuckets(static_cast<size_t>(std::max(0, config_.num_draft_tokens)));
  if (buckets.empty()) return step_conf.size();
  auto& request_state = requests_.at(request);
  const size_t context_length = CheckedAdd(
      request_state.cached_positions, 1, "DFlash 2 adaptive draft anchor position");
  float gamma_override = 0.0f;
  if (!config_.is_dspark) {
    const auto& gamma = Dflash2GammaOverride();
    gamma_unreadable_observed_ |= !gamma;
    gamma_override = gamma.value_or(0.0f);
    // A sampled draft is accepted with min(1, p / q) rather than on an argmax match. On conversation / prose
    // prompts at temperature 0.6 the greedy calibration did as well as 2 or 3, so it is the default.
    static const float sampled_gamma = []() {
      const char* v = std::getenv("ORTGENAI_DFLASH2_ADAPTIVE_SAMPLED_GAMMA");
      if (v != nullptr) {
        const float parsed = std::strtof(v, nullptr);
        if (parsed > 0.1f && parsed < 10.0f) return parsed;
      }
      return 0.0f;
    }();
    if (sampled && sampled_gamma > 0.0f) gamma_override = sampled_gamma;
  }
  const size_t width = SelectAdaptiveDraftWidth(step_conf, config_.is_dspark, AdaptiveVerifyCosts(context_length),
                                                context_length, gamma_override, buckets);
  if (!config_.is_dspark) {
    request_state.adaptive_proposal = {context_length, width};
  }
  return width;
}

}  // namespace Generators
