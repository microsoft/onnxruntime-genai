// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "../span.h"

namespace Generators {

// Chooses how many rows a step of a tree drafter verifies (model.dflash2.verify_row_choices): the number with the best ratio of the
// tokens that the drafter expects to the time that steps of this size take. The times are measured on the running device: a row is
// almost free on a GPU that waits for its memory, and costs its arithmetic on one that does not. Every size is measured for each
// number of requests and for contexts below 16K, below 64K and above, in the first steps that can use it. The first steps of a
// session are not typical (clocks, cold caches), so a size that is not in use is measured again after 128 steps, then after 512
// and from then on after every 2,048.
class VerifyRowSelector {
 public:
  static constexpr size_t kMaxChoices = 4;
  static constexpr size_t kSamples = 5;        // the median of the first steps starts the average
  static constexpr size_t kMaxAttempts = 24;   // steps in a row that a size gets to deliver these samples
  static constexpr size_t kRetryAfter = 512;   // steps before it gets the next ones
  static constexpr size_t kStaleAfter = 64;    // steps after which an average follows the others
  static constexpr size_t kFirstRepeat = 128;  // idle steps before a size is measured again; four times as many after every repeat
  static constexpr size_t kLastRepeat = 2048;

  // `choices`: ascending row counts, at most kMaxChoices.
  explicit VerifyRowSelector(std::span<const int> choices);

  bool IsChoice(size_t rows) const noexcept;

  // The largest choice within `max_rows` that leaves every request a draft; 0 if there is none.
  size_t MaxRows(size_t requests, size_t max_rows) const noexcept;

  // The number of rows that Choose returned last for such steps, else the smallest one.
  size_t PreferredRows(size_t requests, size_t context_length, size_t max_rows) const noexcept;

  // `gains`: the probabilities of all available draft nodes in the order in which they would be verified. A step of r rows yields
  // one token per request and the sum of the first r - requests gains. Returns 0 if there are too few nodes for every choice.
  size_t Choose(size_t requests, size_t context_length, size_t max_rows, std::span<const float> gains);

  // The time of a step of `rows` rows and the drafter run behind it.
  void Record(size_t requests, size_t context_length, size_t rows, float step_ms) noexcept;

  // The averaged time of such steps in milliseconds, 0 before it is known.
  float StepTime(size_t requests, size_t context_length, size_t rows) const noexcept;

 private:
  struct Cost {
    std::array<float, kSamples> samples{};
    size_t sample_count{};
    size_t attempts{};
    size_t next_attempt{};  // the step of the load from which on it may be tried again
    size_t last_record{};
    size_t repeat_after{kFirstRepeat};
    float average_ms{};
  };
  struct Load {
    std::array<Cost, kMaxChoices> costs;
    size_t last_choice{};
    size_t steps{};
  };

  static constexpr size_t kContextClasses = 3;
  static size_t ContextClass(size_t context_length) noexcept {
    return context_length < 16 * 1024 ? 0 : context_length < 64 * 1024 ? 1
                                                                       : 2;
  }
  bool Allowed(size_t choice, size_t requests, size_t max_rows) const noexcept {
    return choices_[choice] <= max_rows && choices_[choice] >= 2 * requests;
  }
  Load& At(size_t requests, size_t context_length);
  const Load* Find(size_t requests, size_t context_length) const noexcept;

  std::vector<size_t> choices_;
  std::vector<std::array<Load, kContextClasses>> loads_;  // [requests][context class]
};

}  // namespace Generators
