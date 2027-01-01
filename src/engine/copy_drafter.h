// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace Generators {

// Drafts for text that repeats itself, such as a file rewritten with an edit: finds the latest earlier occurrence of the
// last `min_match` tokens of a request and proposes what followed it. The proposals only choose what the target verifies,
// so a stale index after a rewind costs acceptance, never correctness.
class CopyDrafter {
 public:
  struct Proposal {
    std::span<const int32_t> tokens;  // valid until the history changes
    bool proven{};                    // earlier copies of the request held, or the match is long
  };

  explicit CopyDrafter(size_t min_match) : min_match_{min_match} {}

  // `history` holds the committed tokens. Returns at most `max_tokens` tokens, none while copies do not pay.
  Proposal Propose(std::span<const int32_t> history, size_t max_tokens) {
    ScoreLast(history);
    Index(history);
    last_position_ = history.size();
    last_.clear();
    if (max_tokens == 0 || history.size() <= min_match_) return {};

    // Going on with the copy in progress beats a newer occurrence of the same few tokens.
    size_t source = 0;
    size_t match = 0;
    const auto consider = [&](size_t candidate) {
      if (candidate == 0 || candidate >= history.size()) return;
      const size_t length = MatchLength(history, candidate);
      if (length >= min_match_ && length > match) {
        source = candidate;
        match = length;
      }
    };
    if (source_ != 0 && history.size() >= source_position_) consider(source_ + (history.size() - source_position_));
    if (match < kLongMatch) consider(Find(history));
    if (match == 0) {
      source_ = 0;
      return {};
    }
    source_ = source;
    source_position_ = history.size();
    if (resting_ > 0 && match < kLongMatch) {
      --resting_;
      return {};
    }
    const size_t count = std::min(max_tokens, history.size() - source);
    last_.assign(history.begin() + static_cast<std::ptrdiff_t>(source),
                 history.begin() + static_cast<std::ptrdiff_t>(source + count));
    return {last_, held_ || match >= kLongMatch};
  }

 private:
  static constexpr size_t kLongMatch = 48;
  static constexpr size_t kHeld = 8;      // a copy that keeps so many tokens beats the drafter
  static constexpr size_t kMaxRest = 32;  // proposals skipped after repeated misses
  static constexpr uint32_t kEmpty = std::numeric_limits<uint32_t>::max();

  // Compares the last proposal with the tokens that followed.
  void ScoreLast(std::span<const int32_t> history) {
    if (last_.empty() || history.size() <= last_position_) return;
    const size_t appended = history.size() - last_position_;
    size_t kept = 0;
    while (kept < last_.size() && kept < appended && last_[kept] == history[last_position_ + kept]) ++kept;
    held_ = kept >= std::min(kHeld, last_.size());
    if (held_) {
      misses_ = 0;
    } else if (++misses_ >= 2) {
      resting_ = std::min<size_t>(kMaxRest, size_t{1} << std::min<size_t>(misses_ - 1, 5));
    }
  }

  uint64_t Key(std::span<const int32_t> history, size_t end) const {
    uint64_t hash = 1469598103934665603ull;
    for (size_t i = end - min_match_; i < end; ++i) {
      hash = (hash ^ static_cast<uint32_t>(history[i])) * 1099511628211ull;
    }
    return hash ^ (hash >> 29);
  }

  // Tokens before `end` that equal the tokens before the end of the history, up to kLongMatch.
  static size_t MatchLength(std::span<const int32_t> history, size_t end) {
    size_t length = 0;
    while (length < kLongMatch && length < end && history[end - 1 - length] == history[history.size() - 1 - length]) {
      ++length;
    }
    return length;
  }

  // Indexes every position that already has a successor: a slot keeps the latest end of the tokens that hash to it.
  void Index(std::span<const int32_t> history) {
    if (history.size() < indexed_) {
      indexed_ = 0;
      std::fill(slots_.begin(), slots_.end(), kEmpty);
    }
    if (history.size() * 2 > slots_.size()) {
      size_t slots = 1024;
      while (slots < history.size() * 4) slots *= 2;
      slots_.assign(slots, kEmpty);
      indexed_ = 0;
    }
    for (size_t end = std::max(indexed_, min_match_); end < history.size(); ++end) {
      slots_[Key(history, end) & (slots_.size() - 1)] = static_cast<uint32_t>(end);
    }
    indexed_ = std::max(indexed_, history.size());
  }

  size_t Find(std::span<const int32_t> history) const {
    const uint32_t end = slots_[Key(history, history.size()) & (slots_.size() - 1)];
    return end == kEmpty ? 0 : end;
  }

  size_t min_match_;
  std::vector<uint32_t> slots_;
  size_t indexed_{};
  std::vector<int32_t> last_;  // the last proposal and the length of the history it continued
  size_t last_position_{};
  size_t source_{};  // the copy in progress: history[source_] continued a history of source_position_ tokens
  size_t source_position_{};
  size_t misses_{};
  size_t resting_{};
  bool held_{};
};

// Adds `path` to a draft tree as a chain from the root. Nodes that the tree already has are shared. Stops at `budget` nodes.
inline void AddDraftPath(std::span<const int32_t> path, size_t budget, std::vector<int32_t>& tokens,
                         std::vector<int32_t>& parents, std::vector<int32_t>& depths) {
  if (parents.empty()) {
    tokens.clear();
    parents.assign(1, -1);
    depths.assign(1, 0);
  }
  int32_t node = 0;
  for (const int32_t token : path) {
    int32_t next = -1;
    for (size_t i = static_cast<size_t>(node); i < tokens.size(); ++i) {
      if (parents[i + 1] == node && tokens[i] == token) {
        next = static_cast<int32_t>(i + 1);
        break;
      }
    }
    if (next < 0) {
      if (tokens.size() >= budget) return;
      tokens.push_back(token);
      parents.push_back(node);
      depths.push_back(depths[static_cast<size_t>(node)] + 1);
      next = static_cast<int32_t>(tokens.size());
    }
    node = next;
  }
}

}  // namespace Generators
