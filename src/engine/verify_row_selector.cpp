// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "verify_row_selector.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace Generators {

VerifyRowSelector::VerifyRowSelector(std::span<const int> choices) {
  if (choices.empty() || choices.size() > kMaxChoices) {
    throw std::invalid_argument("VerifyRowSelector needs 1 to 4 row counts.");
  }
  for (const int rows : choices) {
    if (rows < 2 || (!choices_.empty() && static_cast<size_t>(rows) <= choices_.back())) {
      throw std::invalid_argument("VerifyRowSelector needs ascending row counts of at least 2.");
    }
    choices_.push_back(static_cast<size_t>(rows));
  }
}

bool VerifyRowSelector::IsChoice(size_t rows) const noexcept {
  return std::find(choices_.begin(), choices_.end(), rows) != choices_.end();
}

size_t VerifyRowSelector::MaxRows(size_t requests, size_t max_rows) const noexcept {
  for (size_t i = choices_.size(); i > 0; --i) {
    if (Allowed(i - 1, requests, max_rows)) return choices_[i - 1];
  }
  return 0;
}

VerifyRowSelector::Load& VerifyRowSelector::At(size_t requests, size_t context_length) {
  if (loads_.size() <= requests) loads_.resize(requests + 1);
  return loads_[requests][ContextClass(context_length)];
}

const VerifyRowSelector::Load* VerifyRowSelector::Find(size_t requests, size_t context_length) const noexcept {
  return requests < loads_.size() ? &loads_[requests][ContextClass(context_length)] : nullptr;
}

size_t VerifyRowSelector::PreferredRows(size_t requests, size_t context_length, size_t max_rows) const noexcept {
  const auto* load = Find(requests, context_length);
  if (load && load->last_choice != 0 && load->last_choice <= max_rows) return load->last_choice;
  for (size_t i = 0; i < choices_.size(); ++i) {
    if (Allowed(i, requests, max_rows)) return choices_[i];
  }
  return 0;
}

size_t VerifyRowSelector::Choose(size_t requests, size_t context_length, size_t max_rows, std::span<const float> gains) {
  // A larger step has to win by a bit more than its cost: the drafter is slightly too confident. Measured with Muse Glimmer
  // trees of 7, 15 and 31 drafts, 1.2 is within 0.2% of the best factor for any cost of a row.
  constexpr float kCostFactor = 1.2f;
  auto& load = At(requests, context_length);
  size_t best = 0;
  float best_tokens = 0.0f;
  float best_ms = 0.0f;
  float tokens = static_cast<float>(requests);
  size_t counted = 0;
  for (size_t i = 0; i < choices_.size(); ++i) {
    if (!Allowed(i, requests, max_rows)) continue;
    auto& cost = load.costs[i];
    if (cost.sample_count < kSamples && cost.attempts < kMaxAttempts) {
      ++cost.attempts;
      load.last_choice = choices_[i];
      return choices_[i];
    }
    for (const size_t nodes = std::min(choices_[i] - requests, gains.size()); counted < nodes; ++counted) tokens += gains[counted];
    if (cost.average_ms <= 0.0f) continue;
    if (best == 0 || tokens > best_tokens * (1.0f + kCostFactor * (cost.average_ms / best_ms - 1.0f))) {
      best = choices_[i];
      best_tokens = tokens;
      best_ms = cost.average_ms;
    }
  }
  if (best == 0) best = PreferredRows(requests, context_length, max_rows);  // no step could be timed
  load.last_choice = best;
  return best;
}

void VerifyRowSelector::Record(size_t requests, size_t context_length, size_t rows, float step_ms) noexcept {
  const auto it = std::find(choices_.begin(), choices_.end(), rows);
  if (it == choices_.end() || requests >= loads_.size() || !(step_ms > 0.0f && std::isfinite(step_ms))) return;
  auto& cost = loads_[requests][ContextClass(context_length)].costs[static_cast<size_t>(it - choices_.begin())];
  if (cost.sample_count < kSamples) {
    cost.samples[cost.sample_count++] = step_ms;
    auto sorted = cost.samples;
    std::sort(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(cost.sample_count));
    cost.average_ms = sorted[(cost.sample_count - 1) / 2];
    return;
  }
  // A step that waited for something else must not move the average far.
  const float bounded = std::clamp(step_ms, cost.average_ms * 0.5f, cost.average_ms * 2.0f);
  cost.average_ms += 0.05f * (bounded - cost.average_ms);
}

float VerifyRowSelector::StepTime(size_t requests, size_t context_length, size_t rows) const noexcept {
  const auto it = std::find(choices_.begin(), choices_.end(), rows);
  const auto* load = Find(requests, context_length);
  return it == choices_.end() || !load ? 0.0f : load->costs[static_cast<size_t>(it - choices_.begin())].average_ms;
}

}  // namespace Generators
