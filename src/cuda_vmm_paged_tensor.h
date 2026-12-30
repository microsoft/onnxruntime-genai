// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Demand-paged virtual-memory-backed paged KV tensor and elastic MoE reclaim coordinator.
// Keeps the virtual base address of `[num_blocks, ...]` KV tensors fixed across CUDA Graph
// captures/replays while mapping 2 MiB physical VRAM pages on demand and coordinating
// elastic MoE tail eviction via DeviceInterface::SetElasticMoeReclaimBytes.
#pragma once

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "smartptrs.h"

namespace Generators {

class VmmPagedTensor {
 public:
  VmmPagedTensor() = default;
  VmmPagedTensor(DeviceInterface* device, size_t num_blocks, size_t bytes_per_block, size_t initial_blocks)
      : device_{device},
        num_blocks_{num_blocks},
        bytes_per_block_{bytes_per_block} {
    if (!device_ || num_blocks_ == 0 || bytes_per_block_ == 0) {
      throw std::invalid_argument("VmmPagedTensor requires non-zero blocks and bytes_per_block.");
    }
    granularity_ = device_->GetVmmGranularity();
    if (granularity_ == 0) {
      throw std::runtime_error("VmmPagedTensor: device does not support VMM allocation.");
    }
    if (num_blocks_ > std::numeric_limits<size_t>::max() / bytes_per_block_) {
      throw std::overflow_error("VmmPagedTensor: raw byte size overflows size_t.");
    }
    raw_bytes_ = num_blocks_ * bytes_per_block_;
    if (raw_bytes_ > std::numeric_limits<size_t>::max() - (granularity_ - 1)) {
      throw std::overflow_error("VmmPagedTensor: page alignment overflows size_t.");
    }
    const size_t num_pages = (raw_bytes_ + granularity_ - 1) / granularity_;
    if (num_pages > std::numeric_limits<size_t>::max() / granularity_) {
      throw std::overflow_error("VmmPagedTensor: virtual address span overflows size_t.");
    }
    va_bytes_ = num_pages * granularity_;
    page_handles_.resize(num_pages);

    ptr_ = static_cast<uint8_t*>(device_->VmmReserve(va_bytes_, granularity_));
    if (!ptr_) {
      throw std::bad_alloc();
    }
    try {
      EnsureBlocksMapped(std::min(initial_blocks, num_blocks_));
    } catch (...) {
      ReleaseAll();
      throw;
    }
  }

  ~VmmPagedTensor() {
    ReleaseAll();
  }

  VmmPagedTensor(const VmmPagedTensor&) = delete;
  VmmPagedTensor& operator=(const VmmPagedTensor&) = delete;

  VmmPagedTensor(VmmPagedTensor&& other) noexcept
      : device_{other.device_},
        ptr_{other.ptr_},
        granularity_{other.granularity_},
        raw_bytes_{other.raw_bytes_},
        va_bytes_{other.va_bytes_},
        mapped_bytes_{other.mapped_bytes_},
        num_blocks_{other.num_blocks_},
        bytes_per_block_{other.bytes_per_block_},
        healthy_{other.healthy_},
        page_handles_{std::move(other.page_handles_)} {
    other.ptr_ = nullptr;
    other.va_bytes_ = 0;
    other.mapped_bytes_ = 0;
  }

  VmmPagedTensor& operator=(VmmPagedTensor&& other) noexcept {
    if (this != &other) {
      ReleaseAll();
      device_ = other.device_;
      ptr_ = other.ptr_;
      granularity_ = other.granularity_;
      raw_bytes_ = other.raw_bytes_;
      va_bytes_ = other.va_bytes_;
      mapped_bytes_ = other.mapped_bytes_;
      num_blocks_ = other.num_blocks_;
      bytes_per_block_ = other.bytes_per_block_;
      healthy_ = other.healthy_;
      page_handles_ = std::move(other.page_handles_);
      other.ptr_ = nullptr;
      other.va_bytes_ = 0;
      other.mapped_bytes_ = 0;
    }
    return *this;
  }

  bool Valid() const noexcept { return ptr_ != nullptr; }
  void* Ptr() const noexcept { return ptr_; }
  size_t RawBytes() const noexcept { return raw_bytes_; }
  size_t MappedBytes() const noexcept { return mapped_bytes_; }
  // False once the driver refused to unmap a page. The page keeps its handle and accounting, and
  // the tensor refuses to map more pages because host bookkeeping can no longer prove what is live.
  bool Healthy() const noexcept { return healthy_; }

  size_t BytesNeededToMapBlocks(size_t end_block) const noexcept {
    if (!ptr_ || granularity_ == 0 || end_block == 0) return 0;
    const size_t clamped_end = std::min(end_block, num_blocks_);
    const size_t end_byte = clamped_end * bytes_per_block_;
    const size_t end_page = std::min(page_handles_.size(), (end_byte + granularity_ - 1) / granularity_);
    size_t unmapped_pages = 0;
    for (size_t p = 0; p < end_page; ++p) {
      if (page_handles_[p].handle == 0) ++unmapped_pages;
    }
    return unmapped_pages * granularity_;
  }

  size_t BytesNeededToMapSpan(size_t begin_block, size_t end_block) const noexcept {
    if (!ptr_ || granularity_ == 0 || begin_block >= end_block || begin_block >= num_blocks_) return 0;
    const size_t first_page = (begin_block * bytes_per_block_) / granularity_;
    const size_t end_byte = std::min(end_block, num_blocks_) * bytes_per_block_;
    const size_t end_page = std::min(page_handles_.size(), (end_byte + granularity_ - 1) / granularity_);
    size_t unmapped_pages = 0;
    for (size_t p = first_page; p < end_page; ++p) {
      if (page_handles_[p].handle == 0) ++unmapped_pages;
    }
    return unmapped_pages * granularity_;
  }

  void EnsureBlocksMapped(size_t end_block) {
    EnsureBlockSpanMapped(0, end_block);
  }

  void EnsureBlockSpanMapped(size_t begin_block, size_t end_block) {
    if (!ptr_ || !device_ || granularity_ == 0 || begin_block >= end_block || begin_block >= num_blocks_) return;
    if (!healthy_) {
      throw std::runtime_error("VmmPagedTensor: a previous page unmap failed; refusing to map more pages.");
    }
    const size_t first_page = (begin_block * bytes_per_block_) / granularity_;
    const size_t end_byte = std::min(end_block, num_blocks_) * bytes_per_block_;
    const size_t end_page = std::min(page_handles_.size(), (end_byte + granularity_ - 1) / granularity_);
    for (size_t p = first_page; p < end_page; ++p) {
      auto& page = page_handles_[p];
      if (page.handle != 0) continue;
      if (!device_->VmmMapPage(ptr_ + p * granularity_, granularity_, page) || page.handle == 0) {
        if (page.handle != 0) {
          mapped_bytes_ += granularity_;
          healthy_ = false;
          throw std::runtime_error("VmmPagedTensor: page mapping failed and allocation cleanup is incomplete.");
        }
        throw std::bad_alloc();
      }
      mapped_bytes_ += granularity_;
    }
  }

  // Unmaps pages that lie entirely at or above `keep_blocks` (and below the pinned tail). A page the
  // driver refuses to unmap keeps its handle and stays counted, and the tensor becomes unhealthy.
  size_t ShrinkAboveBlocks(size_t keep_blocks, size_t pinned_tail_begin_block = static_cast<size_t>(-1)) noexcept {
    if (!ptr_ || !device_ || granularity_ == 0) return 0;
    const size_t keep_byte = std::min(keep_blocks, num_blocks_) * bytes_per_block_;
    const size_t keep_pages = (keep_byte + granularity_ - 1) / granularity_;
    const size_t tail_first_page =
        (pinned_tail_begin_block < num_blocks_)
            ? ((pinned_tail_begin_block * bytes_per_block_) / granularity_)
            : page_handles_.size();
    size_t freed = 0;
    for (size_t p = keep_pages; p < page_handles_.size(); ++p) {
      if (p >= tail_first_page) break;
      if (page_handles_[p].handle != 0) {
        if (!device_->VmmUnmapPage(ptr_ + p * granularity_, granularity_, page_handles_[p])) {
          healthy_ = false;
          continue;
        }
        if (mapped_bytes_ >= granularity_) mapped_bytes_ -= granularity_;
        freed += granularity_;
      }
    }
    return freed;
  }

  void ZeroMappedPages() {
    if (!ptr_ || !device_ || granularity_ == 0) return;
    for (size_t p = 0; p < page_handles_.size(); ++p) {
      if (page_handles_[p].mapped) {
        DeviceSpan<uint8_t> span = device_->WrapMemory<uint8_t>(std::span<uint8_t>(ptr_ + p * granularity_, granularity_));
        span.Zero();
      }
    }
  }

  void ReleaseAll() noexcept {
    if (!ptr_ || !device_) return;
    bool synced = false;
    try {
      device_->Synchronize();
      synced = true;
    } catch (...) {
    }
    if (!synced) {
      // Leave mapped pages intact if stream synchronization failed so in-flight async writes cannot fault.
      return;
    }
    bool all_unmapped = true;
    for (size_t p = 0; p < page_handles_.size(); ++p) {
      if (page_handles_[p].handle != 0) {
        if (!device_->VmmUnmapPage(ptr_ + p * granularity_, granularity_, page_handles_[p])) {
          healthy_ = false;
          all_unmapped = false;
          continue;
        }
        if (mapped_bytes_ >= granularity_) mapped_bytes_ -= granularity_;
      }
    }
    if (!all_unmapped) {
      // Freeing a reservation that still backs a mapped page is undefined; leak the span instead.
      return;
    }
    page_handles_.clear();
    device_->VmmFree(ptr_, va_bytes_);
    ptr_ = nullptr;
    va_bytes_ = 0;
    mapped_bytes_ = 0;
  }

  // Final teardown: releases every page or, if any cannot be released now, abandons the reservation
  // and the pages it still backs so the destructor cannot retry later. Returns the bytes of the physical pages
  // abandoned that way (0 when everything was released).
  size_t ReleaseOrAbandon() noexcept {
    ReleaseAll();
    if (!ptr_) return 0;
    const size_t abandoned = mapped_bytes_;
    ptr_ = nullptr;
    va_bytes_ = 0;
    page_handles_.clear();
    return abandoned;
  }

 private:
  DeviceInterface* device_{};
  uint8_t* ptr_{};
  size_t granularity_{};
  size_t raw_bytes_{};
  size_t va_bytes_{};
  size_t mapped_bytes_{};
  size_t num_blocks_{};
  size_t bytes_per_block_{};
  bool healthy_{true};
  std::vector<VmmPage> page_handles_;
};

class ElasticKvMoeCoordinator {
 public:
  static constexpr size_t kDefaultInitialBlocks = 64;  // 16K tokens @ 256 tokens/block
  static constexpr size_t kGrowStepBlocks = 32;        // Grow in 8K-token increments
  static constexpr const char* kVmmDemandPagingSessionKey = "session.paged_kv.vmm_demand_paging";

  struct ConfigPolicy {
    bool vmm_enabled{false};
    bool reclaim_required{false};
    uint64_t configured_reclaim_bytes{0};
  };

  template <typename EntryList>
  static ConfigPolicy ResolveConfigPolicy(const EntryList& config_entries) noexcept {
    std::string mode;
    uint64_t reclaim_bytes = 0;
    int explicit_vmm = -1;
    for (const auto& [key, val] : config_entries) {
      if (key == "session.moe.offload.mode") {
        mode = val;
      } else if (key == "session.moe.offload.elastic_reclaim_bytes") {
        uint64_t parsed = 0;
        const auto [ptr, ec] = std::from_chars(val.data(), val.data() + val.size(), parsed);
        reclaim_bytes = (ec == std::errc{} && ptr == val.data() + val.size()) ? parsed : 0;
      } else if (key == kVmmDemandPagingSessionKey) {
        explicit_vmm = (val != "0" && val != "false" && !val.empty()) ? 1 : 0;
      }
    }
    const bool mode_disabled =
        (mode == "off" || mode == "disabled" || mode == "0" || mode == "false");
    const bool has_elastic_reclaim = !mode_disabled && reclaim_bytes > 0;
    const bool reclaim_required = (mode == "required") && reclaim_bytes > 0;

    bool vmm = has_elastic_reclaim;
    if (explicit_vmm >= 0) {
      vmm = (explicit_vmm != 0);
    }
    if (const char* env = std::getenv("ORT_GENAI_PAGED_VMM_KV"); env && *env) {
      vmm = (std::atoi(env) != 0);
    }
    return ConfigPolicy{vmm, reclaim_required, reclaim_bytes};
  }

  static bool IsEnabledByEnv() noexcept {
    if (const char* env = std::getenv("ORT_GENAI_PAGED_VMM_KV"); env && *env) {
      return std::atoi(env) != 0;
    }
    return false;
  }

  static size_t InitialBlocksFromEnv(size_t max_blocks) noexcept {
    size_t blocks = kDefaultInitialBlocks;
    if (const char* env = std::getenv("ORT_GENAI_PAGED_VMM_INIT_BLOCKS")) {
      const int parsed = std::atoi(env);
      if (parsed >= 4) blocks = static_cast<size_t>(parsed);
    }
    return std::min(blocks, max_blocks);
  }

  static std::shared_ptr<ElasticKvMoeCoordinator> ForDevice(DeviceInterface* device) {
    if (!device) return nullptr;
    const int ordinal = device->GetDeviceId(nullptr);
    const auto key = std::make_pair(device, ordinal);
    auto& [reg_mu, reg] = CoordinatorRegistry();
    std::lock_guard<std::mutex> lk(reg_mu);
    if (auto existing = reg[key].lock()) {
      return existing;
    }
    auto created = std::shared_ptr<ElasticKvMoeCoordinator>(new ElasticKvMoeCoordinator(device, ordinal));
    // Pages a closed pool could not unmap outlive its coordinator, so their reclaim floor is restored. It is sent to
    // the device when a session registers a pool (see ReapplyRetainedFloorLocked).
    created->retained_reclaim_bytes_ = RetainedReclaimBytes(created->device_key_);
    created->reclaim_target_bytes_ = created->retained_reclaim_bytes_;
    reg[key] = created;
    return created;
  }

  // Device teardown that also releases the device's memory (its pages are gone), so nothing retained remains to account
  // for. Coordinators are keyed by the interface address, so this must run before that address can be reused.
  static void ForgetDevice(DeviceInterface* device) {
    const int ordinal = device->GetDeviceId(nullptr);
    {
      auto& [reg_mu, reg] = CoordinatorRegistry();
      std::lock_guard<std::mutex> lk(reg_mu);
      reg.erase({device, ordinal});
    }
    auto& retained = RetainedReclaimRegistry();
    std::lock_guard<std::mutex> lk(retained.mu);
    retained.bytes.erase({device->GetType(), ordinal});
  }

  static void InitializeRegistries() noexcept {
    (void)CoordinatorRegistry();
    (void)RetainedReclaimRegistry();
  }

  // Process-level teardown (OgaShutdown / OrtGlobals destruction) destroys every device interface, so their coordinators
  // are retired and a later init starts from a clean registry even if a new interface reuses an old address. Teardown
  // neither resets the CUDA primary context nor frees pages abandoned by `ReleaseOrAbandon`, so their retained reclaim
  // floor (keyed by device type and ordinal) stays in effect for the same GPU after reinitialization.
  static void ForgetAllDevices() noexcept {
    auto& [reg_mu, reg] = CoordinatorRegistry();
    std::lock_guard<std::mutex> lk(reg_mu);
    reg.clear();
  }

  void RegisterPool(const void* pool_owner, bool reclaim_required = false,
                    const void* session_key = nullptr, bool session_needs_drafter = false) {
    if (!device_ || !pool_owner) return;
    if (reclaim_required && !device_->HasElasticMoeReclaimApi()) {
      throw std::runtime_error(
          "Elastic MoE offload is required (session.moe.offload.elastic_reclaim_bytes > 0), "
          "but OrtCudaMoeSetDeviceElasticReclaimBytes is unavailable in the loaded CUDA execution provider.");
    }
    auto lease = AcquireReclaimLease();
    std::lock_guard<std::mutex> lk(mu_);
    auto& state = pools_[pool_owner];
    state.reclaim_required = state.reclaim_required || reclaim_required;
    const void* eff_session = session_key ? session_key : pool_owner;
    bool new_session = false;
    if (state.session_key != eff_session) {
      if (state.session_key) {
        DecrementSessionRefLocked(state.session_key);
      }
      state.session_key = eff_session;
      auto& sess = sessions_[eff_session];
      new_session = ++sess.pool_ref_count == 1;
    }
    if (session_needs_drafter) {
      sessions_[eff_session].needs_drafter = true;
    }
    if (new_session) ReapplyRetainedFloorLocked();
  }

  void BindPoolToSession(const void* pool_owner, const void* session_key, bool session_needs_drafter = true) {
    if (!device_ || !pool_owner || !session_key) return;
    auto lease = AcquireReclaimLease();
    std::lock_guard<std::mutex> lk(mu_);
    bool new_session = false;
    auto it = pools_.find(pool_owner);
    if (it != pools_.end()) {
      if (it->second.session_key != session_key) {
        if (it->second.session_key) {
          DecrementSessionRefLocked(it->second.session_key);
        }
        it->second.session_key = session_key;
        new_session = ++sessions_[session_key].pool_ref_count == 1;
      }
    }
    if (session_needs_drafter) {
      sessions_[session_key].needs_drafter = true;
    }
    if (new_session) ReapplyRetainedFloorLocked();
  }

  void NoteTargetDecodeReady(const void* session_key, bool ready = true) noexcept {
    if (!device_ || !session_key) return;
    auto lease = AcquireReclaimLease();
    std::lock_guard<std::mutex> lk(mu_);
    if (auto it = sessions_.find(session_key); it != sessions_.end()) {
      const bool was_warm = IsSessionWarmLocked(session_key);
      it->second.target_ready = ready;
      if (!was_warm && IsSessionWarmLocked(session_key)) ReapplyRetainedFloorLocked();
    }
  }

  void NoteDrafterDecodeReady(const void* session_key, bool ready = true) noexcept {
    if (!device_ || !session_key) return;
    auto lease = AcquireReclaimLease();
    std::lock_guard<std::mutex> lk(mu_);
    if (auto it = sessions_.find(session_key); it != sessions_.end()) {
      const bool was_warm = IsSessionWarmLocked(session_key);
      it->second.drafter_ready = ready;
      if (!was_warm && IsSessionWarmLocked(session_key)) ReapplyRetainedFloorLocked();
    }
  }

  bool IsSessionWarm(const void* session_key) noexcept {
    if (!device_ || !session_key) return false;
    std::lock_guard<std::mutex> lk(mu_);
    return IsSessionWarmLocked(session_key);
  }

  void BeforeMapBytes(size_t delta_bytes_to_map, size_t target_end_block = 0, bool pinned = false,
                      const void* pool_owner = nullptr) {
    (void)target_end_block;
    if (!device_ || delta_bytes_to_map == 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    size_t free_b = 0;
    size_t total_b = 0;
    device_->GetAvailableMemory(free_b, total_b);
    const void* session_key = nullptr;
    if (pool_owner) {
      if (auto it = pools_.find(pool_owner); it != pools_.end()) {
        session_key = it->second.session_key;
      }
    }
    const bool session_warm = IsSessionWarmLocked(session_key);
    // On >= 20 GiB GPUs, use a uniform length-independent 1,792 MiB live free-VRAM floor calibrated for
    // post-warmup 256K execution (~1.75 GiB headroom below WDDM's paging cliff so 2-3 more full MoE layers
    // stay resident on GPU than with a 3.25 GiB floor; this is a warmup-calibrated default, not a cold-start
    // pre-allocation guarantee). On < 20 GiB GPUs (12 GiB / 16 GiB), retain a 416 MiB cold-start floor per
    // session until that session's target and drafter decode/capture warmup completes, then use 192 MiB.
    size_t floor_mib = (total_b >= (20ULL << 30)) ? 1792 : (session_warm ? 192 : 416);
    if (const char* env = std::getenv("ORT_GENAI_VMM_FREE_FLOOR_MIB")) {
      const int parsed = std::atoi(env);
      if (parsed >= 128) floor_mib = static_cast<size_t>(parsed);
    }
    const size_t min_free_floor = floor_mib << 20;
    if (delta_bytes_to_map > std::numeric_limits<size_t>::max() - min_free_floor) {
      throw std::overflow_error("ElasticKvMoeCoordinator: required free bytes overflow size_t.");
    }
    const size_t required_free = min_free_floor + delta_bytes_to_map;
    if (free_b < required_free) {
      bool must_have_api = false;
      if (pool_owner) {
        if (auto it = pools_.find(pool_owner); it != pools_.end() && it->second.reclaim_required) {
          must_have_api = true;
        }
      }
      if (!must_have_api) {
        for (const auto& [owner, st] : pools_) {
          (void)owner;
          if (st.reclaim_required) {
            must_have_api = true;
            break;
          }
        }
      }
      if (must_have_api && !device_->HasElasticMoeReclaimApi()) {
        throw std::runtime_error(
            "Elastic MoE offload is required to reclaim VRAM for KV growth, "
            "but OrtCudaMoeSetDeviceElasticReclaimBytes is unavailable in the loaded CUDA execution provider.");
      }
      const uint64_t deficit = static_cast<uint64_t>(required_free - free_b);
      constexpr uint64_t kStep = 64ULL << 20;
      const uint64_t aligned_deficit = ((deficit + kStep - 1) / kStep) * kStep;
      reclaim_target_bytes_ += aligned_deficit;
      const uint64_t actual = device_->SetElasticMoeReclaimBytes(reclaim_target_bytes_);
      if (actual > 0) {
        reclaim_target_bytes_ = actual;
      }
      if (pinned && pool_owner) {
        auto& st = pools_[pool_owner];
        st.pinned_reclaim_bytes = std::max(st.pinned_reclaim_bytes, reclaim_target_bytes_);
      }
    }
  }

  void UpdatePoolExpanded(const void* pool_owner, bool expanded_above_initial) noexcept {
    if (!device_ || !pool_owner) return;
    auto lease = AcquireReclaimLease();
    std::lock_guard<std::mutex> lk(mu_);
    pools_[pool_owner].expanded = expanded_above_initial;
    if (!expanded_above_initial) {
      ReconcileReclaimFloorLocked();
    }
  }

  void SetTargetEmptyCallback(const void* pool_owner, const void* target_key,
                              std::function<void()> on_target_empty) {
    if (!device_ || !pool_owner || !target_key) return;
    ClearTargetEmptyCallback(pool_owner);
    std::lock_guard<std::mutex> lk(mu_);
    auto& st = pools_[pool_owner];
    st.target_key = target_key;
    st.on_target_empty = std::make_shared<TargetEmptyCallback>(std::move(on_target_empty));
  }

  // Detach first, then wait for any snapshot already executing to finish before its owner dies.
  void ClearTargetEmptyCallback(const void* pool_owner) noexcept {
    auto lease = AcquireReclaimLease();
    std::shared_ptr<TargetEmptyCallback> callback;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (auto it = pools_.find(pool_owner); it != pools_.end()) {
        callback = std::move(it->second.on_target_empty);
      }
    }
    if (callback) {
      std::lock_guard<std::mutex> lk(callback->mu);
      callback->invoke = {};
    }
  }

  void NotifyTargetPoolEmpty(const void* target_key) noexcept {
    if (!device_ || !target_key) return;
    auto lease = AcquireReclaimLease();
    std::vector<std::shared_ptr<TargetEmptyCallback>> callbacks;
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (const auto& [owner, st] : pools_) {
        (void)owner;
        if (st.target_key == target_key && st.on_target_empty) {
          callbacks.push_back(st.on_target_empty);
        }
      }
    }
    for (const auto& cb : callbacks) {
      try {
        std::lock_guard<std::mutex> lk(cb->mu);
        if (cb->invoke) cb->invoke();
      } catch (...) {
      }
    }
  }

  // `abandoned_bytes` is the size of the physical pages the pool could not unmap (for example after a failed
  // rollback). Those pages still occupy VRAM, so that much of the reclaim target in effect stays counted (no more than
  // the target itself: pages that fit without a reclaim need none); the rest of the target is released as usual.
  void UnregisterPool(const void* pool_owner, uint64_t abandoned_bytes = 0) noexcept {
    if (!device_ || !pool_owner) return;
    ClearTargetEmptyCallback(pool_owner);
    auto lease = AcquireReclaimLease();
    std::lock_guard<std::mutex> lk(mu_);
    if (abandoned_bytes > 0) {
      const uint64_t ceiling = std::max(retained_reclaim_bytes_, reclaim_target_bytes_);
      retained_reclaim_bytes_ = std::min(ceiling, retained_reclaim_bytes_ + std::min(abandoned_bytes, ceiling));
      auto& retained = RetainedReclaimRegistry();
      std::lock_guard<std::mutex> retained_lk(retained.mu);
      auto& bytes = retained.bytes[device_key_];
      bytes = std::max(bytes, retained_reclaim_bytes_);
    }
    if (auto it = pools_.find(pool_owner); it != pools_.end()) {
      if (it->second.session_key) {
        DecrementSessionRefLocked(it->second.session_key);
      }
      pools_.erase(it);
    }
    if (pools_.empty()) {
      sessions_.clear();
      if (reclaim_target_bytes_ > retained_reclaim_bytes_) {
        reclaim_target_bytes_ = retained_reclaim_bytes_;
        device_->SetElasticMoeReclaimBytes(reclaim_target_bytes_);
      }
      return;
    }
    ReconcileReclaimFloorLocked();
  }

  uint64_t CurrentReclaimTargetBytes() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return reclaim_target_bytes_;
  }

  // Device-wide lease held across the free-memory check, elastic reclaim, physical page mapping,
  // and any rollback of that mapping, so another pool on the same device cannot consume the VRAM a
  // reclaim just freed or observe a half-mapped growth. Recursive so a nested grow on the same
  // thread cannot deadlock. Always acquired before the coordinator's internal state mutex.
  [[nodiscard]] std::unique_lock<std::recursive_mutex> AcquireReclaimLease() {
    return std::unique_lock<std::recursive_mutex>{lease_mu_};
  }

 private:
  struct TargetEmptyCallback {
    explicit TargetEmptyCallback(std::function<void()> callback) : invoke{std::move(callback)} {}
    std::mutex mu;
    std::function<void()> invoke;
  };

  struct PoolState {
    bool expanded{false};
    bool reclaim_required{false};
    uint64_t pinned_reclaim_bytes{0};
    const void* session_key{nullptr};
    const void* target_key{nullptr};
    std::shared_ptr<TargetEmptyCallback> on_target_empty;
  };

  struct SessionState {
    size_t pool_ref_count{0};
    bool needs_drafter{false};
    bool target_ready{false};
    bool drafter_ready{false};
  };

  using DeviceKey = std::pair<DeviceType, int>;

  explicit ElasticKvMoeCoordinator(DeviceInterface* device, int ordinal)
      : device_{device}, device_key_{device->GetType(), ordinal} {}

  // Abandoned pages outlive the interface that mapped them; retain their floor for the owning GPU.
  struct RetainedReclaimState {
    std::mutex mu;
    std::map<DeviceKey, uint64_t> bytes;
  };

  static RetainedReclaimState& RetainedReclaimRegistry() noexcept {
    static RetainedReclaimState state;
    return state;
  }

  using CoordinatorMap = std::map<std::pair<DeviceInterface*, int>, std::weak_ptr<ElasticKvMoeCoordinator>>;
  static std::pair<std::mutex, CoordinatorMap>& CoordinatorRegistry() noexcept {
    static std::pair<std::mutex, CoordinatorMap> registry;
    return registry;
  }

  static uint64_t RetainedReclaimBytes(DeviceKey key) noexcept {
    auto& retained = RetainedReclaimRegistry();
    std::lock_guard<std::mutex> lk(retained.mu);
    const auto it = retained.bytes.find(key);
    return it == retained.bytes.end() ? 0 : it->second;
  }

  bool IsSessionWarmLocked(const void* session_key) const noexcept {
    if (!session_key) return false;
    const auto it = sessions_.find(session_key);
    if (it == sessions_.end()) return false;
    return it->second.target_ready && (!it->second.needs_drafter || it->second.drafter_ready);
  }

  void DecrementSessionRefLocked(const void* session_key) noexcept {
    auto it = sessions_.find(session_key);
    if (it == sessions_.end()) return;
    if (it->second.pool_ref_count <= 1) {
      sessions_.erase(it);
    } else {
      --it->second.pool_ref_count;
    }
  }

  // A coordinator created after OgaShutdown restores the retained floor, but the replacement CUDA session was never
  // sent it, and a later map with enough free VRAM would not send it either. Send the target (which covers the floor)
  // when a new session registers and again once its decode warmup completes, when its elastic MoE resources exist.
  void ReapplyRetainedFloorLocked() noexcept {
    if (retained_reclaim_bytes_ == 0) return;
    reclaim_target_bytes_ = std::max(reclaim_target_bytes_, retained_reclaim_bytes_);
    const uint64_t actual = device_->SetElasticMoeReclaimBytes(reclaim_target_bytes_);
    if (actual > 0) {
      reclaim_target_bytes_ = actual;
    }
  }

  // A pinned requirement is the cumulative target when the pool pinned, and the retained floor counts abandoned pages
  // that may have been mapped under a later part of the target. The two can cover different bytes, so their maximum is
  // not a safe floor: keep the current target while both exist.
  void ReconcileReclaimFloorLocked() noexcept {
    bool any_expanded = false;
    bool any_pinned = false;
    uint64_t max_pinned = retained_reclaim_bytes_;
    for (const auto& [owner, st] : pools_) {
      (void)owner;
      if (st.expanded) {
        any_expanded = true;
      }
      if (st.pinned_reclaim_bytes > 0) {
        any_pinned = true;
      }
      max_pinned = std::max(max_pinned, st.pinned_reclaim_bytes);
    }
    if (any_pinned && retained_reclaim_bytes_ > 0) return;
    if (!any_expanded && reclaim_target_bytes_ > max_pinned) {
      reclaim_target_bytes_ = max_pinned;
      device_->SetElasticMoeReclaimBytes(reclaim_target_bytes_);
    }
  }

  DeviceInterface* device_{};
  const DeviceKey device_key_;
  std::recursive_mutex lease_mu_;
  std::mutex mu_;
  uint64_t reclaim_target_bytes_{0};
  uint64_t retained_reclaim_bytes_{0};
  std::unordered_map<const void*, PoolState> pools_;
  std::unordered_map<const void*, SessionState> sessions_;
};

}  // namespace Generators
