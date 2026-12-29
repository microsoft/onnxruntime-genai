// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <vector>

namespace Generators {

/**
 * @class GraphAnnotationIds
 * @brief Hands out one CUDA graph annotation id per distinct execution shape.
 *
 * A captured graph re-issues the launches recorded at capture time together with the device
 * pointers and launch dimensions it recorded, and never re-runs the operators' host-side code.
 * Anything that changes either must therefore land on its own id: tensor shapes, grid dimensions,
 * and the addresses of any buffer the step reads or writes. Callers build a key out of exactly
 * those quantities.
 *
 * ORT stores captured graphs on the session, and the public API lets two Engines share one Model
 * and therefore one session. Ids come from a process-wide counter and are never recycled, so
 * neither a concurrent allocator nor one created after this one is destroyed can name a graph it
 * does not own. Owners must still release their ids, so the session drops those graphs before the
 * buffers they point at are freed.
 *
 * The budget bounds how much capture memory a long-running session can accumulate. Shapes past it
 * run eagerly, which is slower but always correct.
 */
class GraphAnnotationIds {
 public:
  static constexpr size_t kMaxCapturedShapes = 64;
  static constexpr uint64_t kMinIdleUses = 1000;
  static constexpr size_t kMaxKeyComponents = 10;
  // Unused trailing components are zero, so keys of different widths never collide.
  using Key = std::array<size_t, kMaxKeyComponents>;

  struct Annotation {
    int id;
    size_t warmup_runs_remaining;
    uint64_t last_use{};  // the value of uses_ when it was last asked for

    // Count warmup and capture by id, not by verify width: a width can have many layouts and shapes.
    bool NoteSuccessfulRun() noexcept {
      if (warmup_runs_remaining == 0) return false;
      --warmup_runs_remaining;
      return true;
    }
  };

  // Must be set before assigning annotations when the owner uses them for timing.
  void SetTimingWarmupRuns(size_t runs) noexcept { timing_warmup_runs_ = runs; }

  // Returns a stable annotation, or nullptr once the budget is exhausted.
  Annotation* GetOrAssign(const Key& key) {
    ++uses_;
    const auto existing = ids_.find(key);
    if (existing != ids_.end()) {
      existing->second.last_use = uses_;
      return &existing->second;
    }
    if (ids_.size() >= kMaxCapturedShapes) {
      return nullptr;
    }
    const int id = NextProcessWideId();
    return id < 0 ? nullptr : &ids_.emplace(key, Annotation{id, timing_warmup_runs_, uses_}).first->second;
  }

  // As above. With an exhausted budget, `release(id)` drops the graph that has not been used for the longest time, unless it was
  // used within the last kMinIdleUses calls: a session that needs more shapes than the budget at the same time would only
  // capture without end. Shapes of shorter contexts, which a growing conversation leaves behind, make room this way.
  // `release` returns false if the session keeps the graph (ONNX Runtime before 1.27); nothing is replaced then.
  template <typename Release>
  Annotation* GetOrReplace(const Key& key, Release&& release) {
    if (auto* annotation = GetOrAssign(key)) return annotation;
    const auto oldest = std::min_element(ids_.begin(), ids_.end(), [](const auto& a, const auto& b) {
      return a.second.last_use < b.second.last_use;
    });
    if (ids_.size() < kMaxCapturedShapes || oldest->second.last_use + kMinIdleUses > uses_) return nullptr;
    if (!release(oldest->second.id)) return nullptr;
    ids_.erase(oldest);
    return GetOrAssign(key);
  }

  // ORT reserves -1 for "do not capture or replay".
  int Id(const Key& key) {
    const auto* annotation = GetOrAssign(key);
    return annotation ? annotation->id : -1;
  }

  size_t size() const { return ids_.size(); }

  // Every id handed out so far, so the owner can release the graphs the session still holds.
  std::vector<int> AssignedIds() const {
    std::vector<int> assigned;
    assigned.reserve(ids_.size());
    for (const auto& entry : ids_) {
      assigned.push_back(entry.second.id);
    }
    return assigned;
  }

  template <typename Callback>
  void ForEachAssignedId(Callback&& callback) const {
    for (const auto& entry : ids_) {
      callback(entry.second.id);
    }
  }

  void Clear() noexcept { ids_.clear(); }

 private:
  static int NextProcessWideId() {
    static std::atomic<int64_t> next{1};
    const int64_t id = next.fetch_add(1, std::memory_order_relaxed);
    return id <= std::numeric_limits<int>::max() ? static_cast<int>(id) : -1;
  }

  std::map<Key, Annotation> ids_;
  size_t timing_warmup_runs_{};
  uint64_t uses_{};
};

}  // namespace Generators
