// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "tiered_layer_pool.h"

#include <algorithm>
#include <stdexcept>

namespace Generators {

namespace {
size_t CeilDivSize(size_t a, size_t b) {
  return (a + b - 1) / b;
}
}  // namespace

TieredLayerPool::TieredLayerPool(size_t block_size, size_t num_device_blocks, size_t num_host_blocks)
    : block_size_(block_size),
      num_device_blocks_(num_device_blocks),
      num_host_blocks_(num_host_blocks),
      device_pool_(block_size, num_device_blocks),
      host_pool_(block_size, num_host_blocks),
      host_version_(1 + num_host_blocks, 0) {
  if (block_size == 0 || num_device_blocks == 0) {
    throw std::invalid_argument("TieredLayerPool requires positive block_size and num_device_blocks");
  }
  host_version_[0] = 1;  // initial pool generation
}

int32_t TieredLayerPool::AllocDeviceBlock() {
  auto blocks = device_pool_.AllocateBlocks(1);
  if (blocks.empty()) {
    throw std::runtime_error("TieredLayerPool: device block pool exhausted");
  }
  const int32_t id = static_cast<int32_t>(blocks[0]->Id());
  live_device_blocks_[id] = std::move(blocks[0]);
  return id;
}

void TieredLayerPool::FreeDeviceBlock(int32_t dev_id) {
  auto it = live_device_blocks_.find(dev_id);
  if (it != live_device_blocks_.end()) {
    device_pool_.Free({it->second});
    live_device_blocks_.erase(it);
  }
}

int32_t TieredLayerPool::AllocHostBlock(int32_t& out_version) {
  auto blocks = host_pool_.AllocateBlocks(1);
  if (blocks.empty()) {
    throw std::runtime_error("TieredLayerPool: host block pool exhausted");
  }
  const int32_t id = static_cast<int32_t>(blocks[0]->Id());
  live_host_blocks_[id] = std::move(blocks[0]);
  // Every reassignment increments the host block version so selective hot caches never hit stale data.
  out_version = ++host_version_[1 + static_cast<size_t>(id)];
  return id;
}

void TieredLayerPool::FreeHostBlock(int32_t host_id) {
  auto it = live_host_blocks_.find(host_id);
  if (it != live_host_blocks_.end()) {
    host_pool_.Free({it->second});
    live_host_blocks_.erase(it);
  }
}

bool TieredLayerPool::CanAdmit(size_t prompt_tokens, size_t max_new_tokens,
                               int64_t resident_tokens, int64_t rewind_slack) const noexcept {
  const size_t total_tokens = prompt_tokens + max_new_tokens;
  const size_t resident_window = static_cast<size_t>(std::max<int64_t>(0, resident_tokens + rewind_slack));
  const size_t need_dev_blocks = CeilDivSize(std::min(total_tokens, resident_window + block_size_), block_size_);
  const size_t aged_tokens = total_tokens > resident_window ? (total_tokens - resident_window) : 0;
  const size_t need_host_blocks = CeilDivSize(aged_tokens, block_size_);
  return device_pool_.AvailableBlocks() >= need_dev_blocks &&
         host_pool_.AvailableBlocks() >= need_host_blocks;
}

void TieredLayerPool::AddSequence(uint64_t seq_id) {
  if (!seqs_.emplace(seq_id, SeqState{}).second) {
    throw std::invalid_argument("TieredLayerPool: duplicate sequence id");
  }
}

void TieredLayerPool::Append(uint64_t seq_id, size_t new_tokens) {
  auto it = seqs_.find(seq_id);
  if (it == seqs_.end()) {
    throw std::invalid_argument("TieredLayerPool::Append: unknown sequence id");
  }
  if (new_tokens == 0) return;
  auto& st = it->second;
  const size_t new_len = st.length + new_tokens;
  const size_t needed_blocks = CeilDivSize(new_len, block_size_);
  while (st.tiered_ids.size() < needed_blocks) {
    st.tiered_ids.push_back(AllocDeviceBlock());
  }
  st.length = new_len;
}

void TieredLayerPool::Remove(uint64_t seq_id) {
  auto it = seqs_.find(seq_id);
  if (it == seqs_.end()) return;
  const int32_t dsz = static_cast<int32_t>(num_device_blocks_);
  for (int32_t tid : it->second.tiered_ids) {
    if (tid < dsz) {
      FreeDeviceBlock(tid);
    } else {
      FreeHostBlock(tid - dsz);
    }
  }
  seqs_.erase(it);
}

size_t TieredLayerPool::MigrateAgedBlocks(int64_t resident_tokens, int64_t rewind_slack,
                                          const TieredBlockTransferFn& transfer_fn) {
  const int32_t dsz = static_cast<int32_t>(num_device_blocks_);
  const int64_t keep_tokens = std::max<int64_t>(0, resident_tokens + rewind_slack);
  std::vector<TieredBlockTransfer> ops;
  std::vector<int32_t> dev_to_free;

  for (auto& [seq_id, st] : seqs_) {
    (void)seq_id;
    const int64_t cutoff = static_cast<int64_t>(st.length) - keep_tokens;
    if (cutoff < static_cast<int64_t>(block_size_)) continue;

    // Migrate only full blocks whose exclusive end (j + 1) * block_size <= length - N - R.
    const size_t max_migratable = static_cast<size_t>(cutoff) / block_size_;
    const size_t limit = std::min(max_migratable, st.tiered_ids.size());
    for (size_t j = 0; j < limit; ++j) {
      const int32_t tid = st.tiered_ids[j];
      if (tid >= dsz) continue;  // already on host
      if (host_pool_.AvailableBlocks() == 0) break;
      int32_t ver = 0;
      const int32_t host_id = AllocHostBlock(ver);
      ops.push_back({TieredBlockTransfer::Direction::kDeviceToHost, tid, host_id, ver});
      st.tiered_ids[j] = dsz + host_id;
      dev_to_free.push_back(tid);
    }
  }

  if (!ops.empty() && transfer_fn) {
    transfer_fn(ops);
  }
  for (int32_t dev_id : dev_to_free) {
    FreeDeviceBlock(dev_id);
  }
  return ops.size();
}

void TieredLayerPool::Rewind(uint64_t seq_id, size_t new_length,
                             int64_t resident_tokens, int64_t rewind_slack,
                             const TieredBlockTransferFn& transfer_fn) {
  auto it = seqs_.find(seq_id);
  if (it == seqs_.end()) {
    throw std::invalid_argument("TieredLayerPool::Rewind: unknown sequence id");
  }
  auto& st = it->second;
  if (new_length > st.length) {
    throw std::invalid_argument("TieredLayerPool::Rewind: new_length exceeds current sequence length");
  }
  const int32_t dsz = static_cast<int32_t>(num_device_blocks_);
  const size_t keep_blocks = new_length == 0 ? 0 : CeilDivSize(new_length, block_size_);

  // 1. Free all blocks strictly after the new tail on both tiers.
  while (st.tiered_ids.size() > keep_blocks) {
    const int32_t tid = st.tiered_ids.back();
    st.tiered_ids.pop_back();
    if (tid < dsz) {
      FreeDeviceBlock(tid);
    } else {
      FreeHostBlock(tid - dsz);
    }
  }
  st.length = new_length;
  if (new_length == 0) return;

  // 2. Restore the active resident window [max(0, new_length - N), new_length), including the
  //    writable tail block, by promoting any host blocks in that range back to device.
  //    Because migration keeps N + R tokens resident, any rewind of distance <= R leaves
  //    [new_length - N, new_length) already device-resident and performs zero promotions.
  const size_t active_resident = static_cast<size_t>(std::max<int64_t>(0, resident_tokens));
  const size_t win_start_tok = new_length > active_resident ? (new_length - active_resident) : 0;
  const size_t first_resident_block = std::min(win_start_tok / block_size_, st.tiered_ids.size() - 1);

  std::vector<TieredBlockTransfer> promos;
  std::vector<int32_t> host_to_free;
  for (size_t j = first_resident_block; j < st.tiered_ids.size(); ++j) {
    const int32_t tid = st.tiered_ids[j];
    if (tid < dsz) continue;  // already on device
    const int32_t host_id = tid - dsz;
    const int32_t dev_id = AllocDeviceBlock();
    promos.push_back({TieredBlockTransfer::Direction::kHostToDevice, dev_id, host_id, 0});
    st.tiered_ids[j] = dev_id;
    host_to_free.push_back(host_id);
  }
  if (!promos.empty() && transfer_fn) {
    transfer_fn(promos);
  }
  for (int32_t host_id : host_to_free) {
    FreeHostBlock(host_id);
  }
}

void TieredLayerPool::Reset() {
  const int32_t dsz = static_cast<int32_t>(num_device_blocks_);
  for (auto& [seq_id, st] : seqs_) {
    (void)seq_id;
    for (int32_t tid : st.tiered_ids) {
      if (tid < dsz)
        FreeDeviceBlock(tid);
      else
        FreeHostBlock(tid - dsz);
    }
  }
  seqs_.clear();
  ++host_version_[0];  // bump pool generation so every selective hot cache resets
}

void TieredLayerPool::BuildTieredTable(std::span<const uint64_t> seq_ids, int32_t* dst, size_t row_stride) const {
  for (size_t row = 0; row < seq_ids.size(); ++row) {
    auto it = seqs_.find(seq_ids[row]);
    if (it == seqs_.end()) {
      throw std::invalid_argument("TieredLayerPool::BuildTieredTable: unknown sequence id");
    }
    int32_t* out = dst + row * row_stride;
    const auto& ids = it->second.tiered_ids;
    const size_t n = std::min(ids.size(), row_stride);
    for (size_t j = 0; j < n; ++j) out[j] = ids[j];
    for (size_t j = n; j < row_stride; ++j) out[j] = -1;
  }
}

size_t TieredLayerPool::SequenceLength(uint64_t seq_id) const {
  return seqs_.at(seq_id).length;
}

std::span<const int32_t> TieredLayerPool::SequenceTieredBlocks(uint64_t seq_id) const {
  return seqs_.at(seq_id).tiered_ids;
}

}  // namespace Generators
