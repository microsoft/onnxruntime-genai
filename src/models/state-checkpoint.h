// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include <any>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../engine/prefix_snapshot_cache.h"
#include "../engine/prefix-checkpoint-index.h"

namespace Generators {

// Logical rows need not be contiguous: KV heads can each have their own sequence axis.
struct StateCheckpointLayout {
  enum class Kind { Whole,
                    Sequence,
                    SelectedRow };
  Kind kind{Kind::Whole};
  size_t axis{};
  size_t compression{1};
  size_t extra_rows{};
  bool clamp{};

  bool operator==(const StateCheckpointLayout& other) const {
    return kind == other.kind && axis == other.axis && compression == other.compression &&
           extra_rows == other.extra_rows && clamp == other.clamp;
  }

  std::vector<PrefixSnapshotCache::Entry::Range> Ranges(
      std::span<const int64_t> shape, size_t element_bytes, size_t tensor_bytes,
      size_t length, size_t selected_row = 0) const;
};

class StateCheckpointDescription {
 public:
  struct Buffer {
    uint8_t* address{};
    size_t bytes{};
    std::vector<int64_t> shape{};
    ONNXTensorElementDataType type{ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED};
    StateCheckpointLayout layout{};
    size_t first_position{};
    // Omitted means that sequence coverage ends at the checkpoint's committed length.
    std::optional<size_t> rows{};
    size_t selected_row{};
  };

  struct Snapshot : PrefixSnapshotCache::Entry {
    struct SavedBuffer {
      std::string name;
      std::vector<int64_t> shape;
      ONNXTensorElementDataType type{};
      StateCheckpointLayout layout;
      size_t bytes{};
      std::vector<Range> ranges;
      size_t first_position{};
      size_t rows{};
      size_t group{};
    };
    const void* owner{};
    size_t length{};
    size_t binding_count{};
    size_t group_count{};
    std::vector<SavedBuffer> buffers;
    std::vector<std::any> values;
  };

  explicit StateCheckpointDescription(const void* owner) : owner_{owner} {}
  void BindBuffer(std::string name, std::function<Buffer()> view);
  void BindTensor(std::string name, std::function<OrtValue*()> tensor,
                  StateCheckpointLayout layout = {});
  void BindTensors(std::map<std::string, std::unique_ptr<OrtValue>>& tensors, DeviceInterface* device);

  template <typename T>
  void BindValue(T& value) {
    BindValue<T>([&value]() { return value; }, [&value](const T& saved) { value = saved; });
  }

  template <typename T>
  void BindValue(std::function<T()> capture, std::function<void(const T&)> restore) {
    values_.push_back({[capture = std::move(capture)]() { return std::any{capture()}; },
                       [](const std::any& saved) { return std::any_cast<T>(&saved) != nullptr; },
                       [restore = std::move(restore)](const std::any& saved) { restore(std::any_cast<const T&>(saved)); }});
  }

  bool Capture(const std::shared_ptr<Snapshot>& snapshot, PrefixSnapshotCache& storage,
               DeviceInterface* device, size_t length, std::string_view component) const;
  // Plain sequence buffers (KV caches) may have a different sequence capacity than at capture; their rows
  // are copied at the destination's stride. A nonzero `length` copies only the sequence rows before that
  // position, for a caller that rewinds the state to `length` right after the restore.
  void Restore(const Snapshot& snapshot, DeviceInterface* device, size_t length = 0) const;

 private:
  friend class StateCheckpointCache;
  std::vector<Buffer> PrepareSnapshot(const std::shared_ptr<Snapshot>& snapshot, size_t length) const;

  struct Binding {
    std::string name;
    std::function<Buffer()> view;
  };
  struct Value {
    std::function<std::any()> capture;
    std::function<bool(const std::any&)> compatible;
    std::function<void(const std::any&)> restore;
  };
  struct TensorGroup {
    std::map<std::string, std::unique_ptr<OrtValue>>* tensors;
    DeviceInterface* device;
  };
  const void* owner_;
  std::vector<Binding> bindings_;
  std::vector<Value> values_;
  std::vector<TensorGroup> groups_;
};

class StateCheckpointCache {
 public:
  // Prefill policies whose snapshots cannot substitute for each other. The live sequence capacity
  // (max_length) is not part of it: restores copy KV rows at the destination's stride.
  enum class RopeRegime { kNone,
                          kShort,
                          kLong };  // LongRoPE rotary factors that produced the KV.
  struct Compatibility {
    constexpr Compatibility(size_t chunk = 0, RopeRegime regime = RopeRegime::kNone)
        : chunk_size{chunk}, rope_regime{regime} {}
    size_t chunk_size;
    RopeRegime rope_regime;
    bool operator==(const Compatibility& other) const {
      return chunk_size == other.chunk_size && rope_regime == other.rope_regime;
    }
  };
  struct Entry : StateCheckpointDescription::Snapshot {
    std::vector<int32_t> tokens;
    Compatibility compatibility{};
    bool exact_match_only{};
    std::span<const int32_t> Tokens() const { return tokens; }
    bool IsResident() const { return state == PrefixSnapshotCache::State::Resident; }
  };
  StateCheckpointCache(std::shared_ptr<PrefixSnapshotCache> storage, size_t granularity,
                       std::string component = "native");
  size_t Granularity() const { return granularity_; }
  std::shared_ptr<Entry> Find(std::span<const int32_t> tokens, Compatibility compatibility = {});
  // Returns the entry sharing the longest common prefix with `tokens` (at least `min_tokens`) and that length.
  // Entries longer than `max_entry_tokens` are skipped, so their restored control state fits the destination.
  std::pair<std::shared_ptr<Entry>, size_t> FindLongestCommonPrefix(
      std::span<const int32_t> tokens, Compatibility compatibility, size_t min_tokens,
      size_t max_entry_tokens = std::numeric_limits<size_t>::max());
  void Capture(std::span<const int32_t> tokens, const StateCheckpointDescription& description,
               DeviceInterface* device, Compatibility compatibility = {});
  // `matched_tokens` counts the restored tokens the caller keeps (it must rewind to them); zero means the
  // whole entry. Only the kept KV rows are copied.
  void Restore(const Entry& entry, const StateCheckpointDescription& description, DeviceInterface* device,
               size_t matched_tokens = 0);
  // Experimental, explicit CPU KV persistence. The caller supplies an identity covering the model,
  // effective configuration and runtime/build. Records are immutable and imports require the full prefix.
  bool Save(const std::filesystem::path& directory, std::string_view identity,
            std::span<const int32_t> tokens, DeviceInterface* device, Compatibility compatibility = {});
  bool Load(const std::filesystem::path& directory, std::string_view identity,
            std::span<const int32_t> tokens, const StateCheckpointDescription& description,
            DeviceInterface* device, size_t max_file_bytes, Compatibility compatibility = {});
  const PrefixCacheMetrics& Metrics() const { return metrics_; }

 private:
  struct IndexedEntry {
    std::shared_ptr<Entry> checkpoint;
    std::span<const int32_t> Tokens() const { return checkpoint->Tokens(); }
    bool IsResident() const { return checkpoint->IsResident(); }
  };
  std::shared_ptr<PrefixSnapshotCache> storage_;
  size_t granularity_;
  std::string component_;
  PrefixCheckpointIndex<IndexedEntry> entries_;
  PrefixCacheMetrics metrics_;
};

}  // namespace Generators
