// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <array>
#include <filesystem>
#include <ios>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "../models/model.h"

namespace Generators {

// Only disk seek/read failures use this type; device transfers and cache contracts remain fatal.
struct PrefixSnapshotReadError : std::ios_base::failure {
  using std::ios_base::failure::failure;
};

// Storage policy is independent of prefix identity and the contents of the snapshot.
class PrefixSnapshotCache {
 public:
  enum class Tier : size_t { Vram,
                             Ram,
                             Disk };
  enum class State { Empty,
                     Resident,
                     Evicted };

  struct Accounting {
    std::array<size_t, 3> used{};
    std::shared_ptr<void> transfer_buffer;
    bool transfer_buffer_pinned{};
  };

  struct Entry {
    Entry();
    Entry(const Entry&) = delete;
    Entry& operator=(const Entry&) = delete;
    virtual ~Entry();

    struct Range {
      size_t offset;
      size_t tensor_offset;
      size_t bytes;
    };

    void Write(size_t layer, size_t offset, Tensor& source, size_t source_offset, size_t bytes);
    void Read(size_t layer, size_t offset, Tensor& destination, size_t destination_offset, size_t bytes) const;
    void Write(size_t layer, Tensor& source, std::span<const Range> ranges);
    void Read(size_t layer, Tensor& destination, std::span<const Range> ranges) const;
    void Flush();
    void AddPackedBuffer(std::span<const Range> ranges);
    void PrepareStorage();
    void AllocateStorage(Tier storage_tier, DeviceInterface* device, const std::filesystem::path& directory,
                         const std::shared_ptr<Accounting>& owner);
    void Release() noexcept;
    void TakeStorage(Entry& source) noexcept;
    // The same for a source with other shapes but a block that is large enough for the tensors of this entry.
    void TakeBlock(Entry& source, DeviceInterface* device);
    // The bytes that a block for the tensors needs.
    size_t BlockBytes() const;

    State state{State::Empty};
    Tier tier{Tier::Ram};
    size_t bytes{};
    size_t storage_bytes{};  // that the tier holds for the entry: `bytes`, or the size of the block
    uint64_t recency{};
    std::vector<std::vector<int64_t>> shapes;
    ONNXTensorElementDataType type{ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED};
    // Device or pinned host memory for all tensors of a CUDA device. Allocating and releasing it takes 0.1 ms for every
    // piece, and longer for a large one, so a snapshot is one piece, which the next snapshot takes over if it fits.
    std::shared_ptr<void> block;
    std::vector<std::unique_ptr<Tensor>> caches;
    std::string component;

   private:
    struct DiskStorage;
    std::shared_ptr<Accounting> accounting;
    std::unique_ptr<DiskStorage> disk;
    std::vector<size_t> layer_offsets;
    void* TransferBuffer(DeviceInterface* device) const;
    size_t NextBlockOffset(size_t end, size_t layer) const;
    void BindBlock(DeviceInterface* device);
  };

  PrefixSnapshotCache(std::array<size_t, 3> limits, size_t max_entries,
                      std::filesystem::path directory = {}, bool device_resident = false);
  bool Allocate(const std::shared_ptr<Entry>& entry, DeviceInterface* device,
                std::string_view component = {},
                size_t component_max_entries = std::numeric_limits<size_t>::max());
  bool Allocate(const std::shared_ptr<Entry>& entry, DeviceInterface* device,
                std::string_view component, size_t component_max_entries, bool preserve_existing);
  void Touch(const Entry& entry) noexcept;
  void Discard(const Entry& entry) noexcept;
  const std::array<size_t, 3>& Used() const noexcept { return accounting_->used; }
  bool SetDeviceMemoryLimit(size_t bytes, DeviceInterface* device);

 private:
  void LogEvent(const char* action, const Entry* entry = nullptr,
                const char* reason = "none", int64_t elapsed_us = 0) const noexcept;
  bool MakeRoom(Tier tier, size_t bytes, DeviceInterface* device);
  size_t Limit(Tier tier) const;
  void DisableDisk(const std::system_error& error);
  void Move(Entry& entry, Tier tier, DeviceInterface* device);
  void Prune();
  size_t Count(std::string_view component) const;
  bool EvictOldest(std::string_view component = {});
  bool ReuseOldest(Entry& destination, DeviceInterface* device, std::string_view component = {});

  std::array<size_t, 3> limits_;
  size_t max_entries_;
  std::filesystem::path directory_;
  bool device_resident_;
  std::optional<size_t> device_memory_limit_;
  bool disk_writes_disabled_{};
  std::shared_ptr<Accounting> accounting_{std::make_shared<Accounting>()};
  // The prefix index is the only non-lease owner. Extra strong references protect adoption.
  std::vector<std::weak_ptr<Entry>> entries_;
  uint64_t clock_{};
};

bool IsPrefixCachingRequested(const Config& config);
std::shared_ptr<PrefixSnapshotCache> CreateNativePrefixSnapshotCache(const Config& config);

}  // namespace Generators
