// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Tiered block pool for host-offloaded paged KV caches (Design §4.5).
// Manages device VRAM blocks [0, Dsz) and pinned device-mapped host blocks [Dsz, Dsz + Hsz),
// exclusive-end aged-block migration (end <= len - N - R), deep-rewind promotion + window
// restoration, and monotonic per-host-block versioning for selective hot-cache invalidation.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <unordered_map>
#include <vector>

#include "block.h"

namespace Generators {

struct TieredBlockTransfer {
  enum class Direction { kDeviceToHost,
                         kHostToDevice };
  Direction direction = Direction::kDeviceToHost;
  int32_t device_block_id = -1;
  int32_t host_block_id = -1;
  int32_t new_host_version = 0;  // valid for kDeviceToHost
};

using TieredBlockTransferFn = std::function<void(std::span<const TieredBlockTransfer>)>;

class TieredLayerPool {
 public:
  TieredLayerPool(size_t block_size, size_t num_device_blocks, size_t num_host_blocks);

  size_t BlockSize() const noexcept { return block_size_; }
  size_t NumDeviceBlocks() const noexcept { return num_device_blocks_; }
  size_t NumHostBlocks() const noexcept { return num_host_blocks_; }
  size_t FreeDeviceBlocks() const noexcept { return device_pool_.AvailableBlocks(); }
  size_t FreeHostBlocks() const noexcept { return host_pool_.AvailableBlocks(); }

  bool CanAdmit(size_t prompt_tokens, size_t max_new_tokens, int64_t resident_tokens, int64_t rewind_slack) const noexcept;

  void AddSequence(uint64_t seq_id);
  void Append(uint64_t seq_id, size_t new_tokens);
  void Remove(uint64_t seq_id);

  // Migrates all full device blocks of every sequence whose exclusive end <= length - N - R
  // onto host blocks, incrementing each assigned host block's version and invoking transfer_fn
  // with the batched D2H copies before releasing the device blocks.
  size_t MigrateAgedBlocks(int64_t resident_tokens, int64_t rewind_slack,
                           const TieredBlockTransferFn& transfer_fn = nullptr);

  // Rewinds seq_id to new_length tokens.
  // - Frees blocks strictly beyond the block containing new_length - 1 on both tiers.
  // - If the new tail block or any block inside [max(0, new_length - N - R), new_length)
  //   resides on host (deep rewind > R), promotes those blocks back to device blocks via
  //   transfer_fn (H2D) so appends always hit device memory and the N + R resident invariant holds.
  void Rewind(uint64_t seq_id, size_t new_length, int64_t resident_tokens, int64_t rewind_slack,
              const TieredBlockTransferFn& transfer_fn = nullptr);

  // Frees all sequences and increments the pool generation host_version_[0].
  void Reset();

  // Fills a 2D tiered block table [seqs.size(), row_stride], padding unused slots with -1.
  void BuildTieredTable(std::span<const uint64_t> seq_ids, int32_t* dst, size_t row_stride) const;

  // Returns [1 + num_host_blocks]: [0] = pool generation, [1 + host_id] = block version.
  std::span<const int32_t> HostVersions() const noexcept { return host_version_; }

  size_t SequenceLength(uint64_t seq_id) const;
  std::span<const int32_t> SequenceTieredBlocks(uint64_t seq_id) const;

 private:
  struct SeqState {
    std::vector<int32_t> tiered_ids;  // < Dsz => device block; >= Dsz => host block (id - Dsz)
    size_t length = 0;
  };

  int32_t AllocDeviceBlock();
  void FreeDeviceBlock(int32_t dev_id);
  int32_t AllocHostBlock(int32_t& out_version);
  void FreeHostBlock(int32_t host_id);

  size_t block_size_ = 0;
  size_t num_device_blocks_ = 0;
  size_t num_host_blocks_ = 0;
  BlockPool device_pool_;
  BlockPool host_pool_;
  std::unordered_map<int32_t, std::shared_ptr<Block>> live_device_blocks_;
  std::unordered_map<int32_t, std::shared_ptr<Block>> live_host_blocks_;
  std::unordered_map<uint64_t, SeqState> seqs_;
  std::vector<int32_t> host_version_;  // [0] = pool generation; [1 + host_id] = version
};

}  // namespace Generators
