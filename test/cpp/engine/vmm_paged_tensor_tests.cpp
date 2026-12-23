// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cstdlib>
#include <future>
#include <chrono>
#include <cstring>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "cuda_vmm_paged_tensor.h"
#include "dflash2_drafter.h"
#include "engine/engine_invariants.h"
#include "engine/paged_key_value_cache.h"
#include "engine_test_doubles.h"
#include "engine_test_helpers.h"

namespace Generators::test {
namespace {

class ScopedEnvVar {
 public:
  ScopedEnvVar(const char* name, const char* value) : name_{name} {
    if (const char* old = std::getenv(name)) {
      had_old_ = true;
      old_value_ = old;
    }
    Set(value);
  }
  ~ScopedEnvVar() {
    Set(had_old_ ? old_value_.c_str() : nullptr);
  }

 private:
  void Set(const char* val) {
#ifdef _WIN32
    _putenv_s(name_.c_str(), val ? val : "");
#else
    if (val) {
      setenv(name_.c_str(), val, 1);
    } else {
      unsetenv(name_.c_str());
    }
#endif
  }

  std::string name_;
  bool had_old_{false};
  std::string old_value_;
};

struct FakeVmmDevice final : DeviceInterface {
  explicit FakeVmmDevice(int ordinal = 0) : ordinal_{ordinal} {}
  ~FakeVmmDevice() { ElasticKvMoeCoordinator::ForgetDevice(this); }
  DeviceType GetType() const override { return DeviceType::CUDA; }
  int GetDeviceId(const ProviderOptions*) override { return ordinal_; }
  const int ordinal_;
  void InitOrt(const OrtApi&, Ort::Allocator&) override {}
  Ort::Allocator& GetAllocator() override {
    return GetDeviceInterface(DeviceType::CPU)->GetAllocator();
  }
  std::unique_ptr<OrtMemoryInfo> GetMemoryInfo() const override {
    return OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
  }
  std::string GetExecutionProviderName() const override { return "fake_vmm_cuda"; }
  std::shared_ptr<DeviceBuffer> AllocateBase(size_t size) override {
    return GetDeviceInterface(DeviceType::CPU)->AllocateBase(size);
  }
  std::shared_ptr<DeviceBuffer> WrapMemoryBase(void* memory, size_t size) override {
    return GetDeviceInterface(DeviceType::CPU)->WrapMemoryBase(memory, size);
  }
  std::unique_ptr<Search> CreateGreedy(const GeneratorParams& params) override {
    return std::make_unique<GreedySearch_Cpu>(params);
  }
  std::unique_ptr<Search> CreateBeam(const GeneratorParams& params) override {
    return std::make_unique<BeamSearch_Cpu>(params);
  }
  std::unique_ptr<KeyValueCache> CreateKeyValueCache(State&) override { return {}; }

  void Synchronize() override {
    ++sync_calls;
    if (fail_sync) {
      throw std::runtime_error("fake sync failure");
    }
  }

  void GetAvailableMemory(size_t& free_bytes, size_t& total_bytes) override {
    free_bytes = free_vram_bytes;
    total_bytes = total_vram_bytes;
  }

  size_t GetVmmGranularity() const noexcept override { return vmm_granularity; }

  void* VmmReserve(size_t bytes, size_t /*alignment*/) override {
    auto buf = std::make_unique<uint8_t[]>(bytes);
    void* ptr = buf.get();
    va_allocations.emplace_back(ptr, std::move(buf));
    return ptr;
  }

  void VmmFree(void* va, size_t /*bytes*/) noexcept override {
    ++vmm_free_calls;
    for (auto it = va_allocations.begin(); it != va_allocations.end(); ++it) {
      if (it->first == va) {
        va_allocations.erase(it);
        return;
      }
    }
  }

  bool VmmMapPage(void* page_va, size_t page_bytes, VmmPage& page) override {
    if ((fail_on_map_call > 0 && map_calls + 1 == fail_on_map_call) ||
        (max_live_pages > 0 && live_mapped_pages >= max_live_pages)) {
      ++map_calls;
      ++failed_map_calls;
      page = {};
      return false;
    }
    ++map_calls;
    ++live_mapped_pages;
    live_page_vas.insert(page_va);
    std::memset(page_va, 0, page_bytes);
    page = {next_handle++, true};
    if (fail_map_cleanup) return false;
    return true;
  }

  bool VmmUnmapPage(void* page_va, size_t page_bytes, VmmPage& page) noexcept override {
    if (page.handle == 0) return false;
    if (fail_unmap || (fail_on_unmap_call != 0 && unmap_calls + 1 == fail_on_unmap_call)) {
      ++failed_unmap_calls;
      fail_on_unmap_call = 0;
      return false;
    }
    unmap_sync_snapshot.push_back(sync_calls);
    ++unmap_calls;
    if (live_mapped_pages > 0) --live_mapped_pages;
    live_page_vas.erase(page_va);
    // A real unmap drops the physical contents; poison them so a test can detect a lost page.
    std::memset(page_va, 0xEE, page_bytes);
    page = {};
    return true;
  }

  bool HasElasticMoeReclaimApi() const noexcept override { return has_reclaim_api; }

  uint64_t SetElasticMoeReclaimBytes(uint64_t reclaim_bytes) noexcept override {
    reclaim_history.push_back(reclaim_bytes);
    last_reclaim_bytes = reclaim_bytes;
    return reclaim_bytes;
  }

  size_t vmm_granularity{2ULL << 20};
  size_t free_vram_bytes{1ULL << 30};
  size_t total_vram_bytes{24ULL << 30};
  bool has_reclaim_api{true};
  bool fail_sync{false};
  size_t fail_on_map_call{0};
  size_t max_live_pages{0};  // Non-zero models device OOM once this many pages are mapped.
  bool fail_unmap{false};
  bool fail_map_cleanup{false};
  size_t fail_on_unmap_call{0};

  size_t sync_calls{0};
  size_t map_calls{0};
  size_t failed_map_calls{0};
  size_t unmap_calls{0};
  size_t failed_unmap_calls{0};
  size_t vmm_free_calls{0};
  size_t live_mapped_pages{0};
  std::set<void*> live_page_vas;
  uint64_t next_handle{1};
  uint64_t last_reclaim_bytes{0};
  std::vector<uint64_t> reclaim_history;
  std::vector<size_t> unmap_sync_snapshot;
  std::vector<std::pair<void*, std::unique_ptr<uint8_t[]>>> va_allocations;
};

TEST(VmmPagedTensorTest, DefaultOptInRequiresConfiguredElasticReclaim) {
  ScopedEnvVar clear_env("ORT_GENAI_PAGED_VMM_KV", nullptr);
  std::vector<std::pair<std::string, std::string>> plain_entries{
      {"ep.cuda.enable_gemm_auto_tune", "1"},
  };
  const auto plain = ElasticKvMoeCoordinator::ResolveConfigPolicy(plain_entries);
  EXPECT_FALSE(plain.vmm_enabled);
  EXPECT_FALSE(plain.reclaim_required);

  std::vector<std::pair<std::string, std::string>> elastic_entries{
      {"session.moe.offload.mode", "required"},
      {"session.moe.offload.elastic_reclaim_bytes", "6442450944"},
  };
  const auto elastic = ElasticKvMoeCoordinator::ResolveConfigPolicy(elastic_entries);
  EXPECT_TRUE(elastic.vmm_enabled);
  EXPECT_TRUE(elastic.reclaim_required);
  EXPECT_EQ(elastic.configured_reclaim_bytes, 6442450944ULL);

  Config target_cfg;
  target_cfg.model.vocab_size = 128;
  target_cfg.model.decoder.filename = "model.onnx";
  target_cfg.model.decoder.session_options.config_entries = elastic_entries;
  target_cfg.model.decoder.kv_cache.emplace();
  target_cfg.model.decoder.kv_cache->format.preset = "fp8_token_head";
  target_cfg.model.decoder.session_options.config_entries.emplace_back("session.kv_cache.preset", "fp8_token_head");
  target_cfg.model.dflash2.filename = "dspark.onnx";
  target_cfg.model.dflash2.num_hidden_layers = 3;
  target_cfg.model.dflash2.num_key_value_heads = 8;
  target_cfg.model.dflash2.head_size = 128;
  target_cfg.model.dflash2.block_size = 8;
  target_cfg.model.dflash2.num_draft_tokens = 7;
  target_cfg.model.dflash2.selector_top_k = 16;
  target_cfg.model.dflash2.mask_token_id = 0;
  target_cfg.model.dflash2.sliding_window = 0;
  auto projected = CreateDflash2Config(target_cfg);
  EXPECT_FALSE(projected->model.decoder.kv_cache.has_value());
  for (const auto& entry : projected->model.decoder.session_options.config_entries) {
    EXPECT_NE(entry.first, "session.kv_cache.preset");
  }
  const auto projected_policy =
      ElasticKvMoeCoordinator::ResolveConfigPolicy(projected->model.decoder.session_options.config_entries);
  EXPECT_TRUE(projected_policy.vmm_enabled);
}

TEST(VmmPagedTensorTest, ReportsUnavailableReclaimApiWhenElasticOffloadRequired) {
  FakeVmmDevice dev;
  dev.has_reclaim_api = false;
  auto coord = ElasticKvMoeCoordinator::ForDevice(&dev);
  int dummy_owner = 0;
  EXPECT_THROW(coord->RegisterPool(&dummy_owner, /*reclaim_required=*/true), std::runtime_error);
}

TEST(VmmPagedTensorTest, CleanupRetriesOnlyTheIncompletePhase) {
  for (const bool fail_unmap : {true, false}) {
    VmmPage page{42, true};
    int unmaps = 0, releases = 0;
    bool failing = true;
    auto cleanup = [&] {
      return ReleaseVmmPage(page, [&] {
        ++unmaps;
        return !(failing && fail_unmap); }, [&](uint64_t handle) {
        EXPECT_EQ(handle, 42u);
        ++releases;
        return !(failing && !fail_unmap); });
    };
    EXPECT_FALSE(cleanup());
    EXPECT_EQ(page.handle, 42u);
    EXPECT_EQ(page.mapped, fail_unmap);
    failing = false;
    EXPECT_TRUE(cleanup());
    EXPECT_EQ(unmaps, fail_unmap ? 2 : 1);
    EXPECT_EQ(releases, fail_unmap ? 1 : 2);
    EXPECT_EQ(page.handle, 0u);
  }
}

TEST(VmmPagedTensorTest, FailedMapCleanupIsFatalAndRetainsPageForTeardown) {
  FakeVmmDevice dev;
  dev.vmm_granularity = 64;
  VmmPagedTensor tensor(&dev, 8, 64, 1);
  dev.fail_map_cleanup = true;
  try {
    tensor.EnsureBlocksMapped(2);
    ADD_FAILURE();
  } catch (const std::bad_alloc&) {
    ADD_FAILURE() << "Incomplete cleanup must not become retryable OOM";
  } catch (const std::runtime_error&) {
  }
  EXPECT_FALSE(tensor.Healthy());
  EXPECT_EQ(tensor.MappedBytes(), 128u);
  EXPECT_EQ(dev.live_mapped_pages, 2u);
  tensor.ReleaseAll();
  EXPECT_EQ(dev.live_mapped_pages, 0u);
}

TEST(VmmPagedTensorTest, ReclaimFloorCannotDropUntilMappingLeaseFinishes) {
  ScopedEnvVar floor_env("ORT_GENAI_VMM_FREE_FLOOR_MIB", "1792");
  for (const bool unregister : {false, true}) {
    FakeVmmDevice dev;
    auto coord = ElasticKvMoeCoordinator::ForDevice(&dev);
    int owner;
    coord->RegisterPool(&owner);
    auto lease = coord->AcquireReclaimLease();
    coord->BeforeMapBytes(128ULL << 20, 100, false, &owner);
    const auto floor = dev.last_reclaim_bytes;
    ASSERT_GT(floor, 0u);
    std::promise<void> started;
    auto lowering = std::async(std::launch::async, [&] {
      started.set_value();
      if (unregister)
        coord->UnregisterPool(&owner);
      else
        coord->UpdatePoolExpanded(&owner, false);
    });
    started.get_future().wait();
    EXPECT_EQ(lowering.wait_for(std::chrono::milliseconds(30)), std::future_status::timeout);
    EXPECT_EQ(dev.last_reclaim_bytes, floor);
    lease.unlock();
    lowering.get();
    EXPECT_EQ(dev.last_reclaim_bytes, 0u);
    coord->UnregisterPool(&owner);
  }
}

TEST(VmmPagedTensorTest, RemovingCallbackWaitsForInFlightNotification) {
  FakeVmmDevice dev;
  auto coord = ElasticKvMoeCoordinator::ForDevice(&dev);
  int owner, target;
  coord->RegisterPool(&owner);
  std::promise<void> entered, release, clearing;
  auto released = release.get_future().share();
  size_t calls = 0;
  coord->SetTargetEmptyCallback(&owner, &target, [&] {
    ++calls;
    entered.set_value();
    released.wait();
  });
  auto notify = std::async(std::launch::async, [&] { coord->NotifyTargetPoolEmpty(&target); });
  entered.get_future().wait();
  auto clear = std::async(std::launch::async, [&] {
    clearing.set_value();
    coord->ClearTargetEmptyCallback(&owner);
  });
  clearing.get_future().wait();
  EXPECT_EQ(clear.wait_for(std::chrono::milliseconds(30)), std::future_status::timeout);
  release.set_value();
  notify.get();
  clear.get();
  coord->NotifyTargetPoolEmpty(&target);
  EXPECT_EQ(calls, 1u);
  coord->UnregisterPool(&owner);
}

TEST(VmmPagedTensorTest, DestroyingExpandedPoolRestoresRemainingPinnedFloor) {
  FakeVmmDevice dev;
  dev.free_vram_bytes = 512ULL << 20;  // Below floor -> triggers reclaim
  auto coord = ElasticKvMoeCoordinator::ForDevice(&dev);
  int pool_idle = 1;
  int pool_expanded = 2;

  coord->RegisterPool(&pool_idle, false);
  coord->UpdatePoolExpanded(&pool_idle, false);

  coord->RegisterPool(&pool_expanded, true);
  coord->BeforeMapBytes(128ULL << 20, /*target_end_block=*/600, /*pinned=*/false, &pool_expanded);
  coord->UpdatePoolExpanded(&pool_expanded, true);
  EXPECT_GT(dev.last_reclaim_bytes, 0u);

  // Destroying the expanded pool while pool_idle remains non-expanded must restore reclaim to 0.
  coord->UnregisterPool(&pool_expanded);
  EXPECT_EQ(dev.last_reclaim_bytes, 0u);
  coord->UnregisterPool(&pool_idle);
}

TEST(VmmPagedTensorTest, ProcessTeardownKeepsRetainedReclaimFloorForReinitializedInterface) {
  uint64_t retained_floor = 0;
  {
    FakeVmmDevice dev;
    dev.free_vram_bytes = 512ULL << 20;  // Below floor -> triggers reclaim
    int pool = 1;
    {
      auto coord = ElasticKvMoeCoordinator::ForDevice(&dev);
      coord->RegisterPool(&pool, false);
      coord->BeforeMapBytes(128ULL << 20, /*target_end_block=*/600, /*pinned=*/false, &pool);
      const uint64_t target = coord->CurrentReclaimTargetBytes();
      retained_floor = 64ULL << 20;
      ASSERT_GT(target, retained_floor);
      // Only as much of the target as the pages the pool could not unmap occupy stays reserved for the next
      // coordinator on this device; the rest is released.
      coord->UnregisterPool(&pool, retained_floor);
      EXPECT_EQ(coord->CurrentReclaimTargetBytes(), retained_floor);
      EXPECT_EQ(dev.last_reclaim_bytes, retained_floor);
    }
    EXPECT_EQ(ElasticKvMoeCoordinator::ForDevice(&dev)->CurrentReclaimTargetBytes(), retained_floor);

    // Production teardown (OrtGlobals destruction) retires every interface's coordinator, but the abandoned pages still
    // occupy the CUDA context, so an interface created after reinitialization keeps their floor.
    ElasticKvMoeCoordinator::ForgetAllDevices();
    FakeVmmDevice other_gpu(1);
    auto other_coord = ElasticKvMoeCoordinator::ForDevice(&other_gpu);
    EXPECT_EQ(other_coord->CurrentReclaimTargetBytes(), 0u);
    int other_pool = 3, other_session = 4;
    other_coord->RegisterPool(&other_pool, false, &other_session);
    EXPECT_TRUE(other_gpu.reclaim_history.empty());
    other_coord->UnregisterPool(&other_pool);

    // The replacement CUDA session is sent the floor when it registers a pool and again once its decode warmup has run,
    // even though no later map is short of free VRAM.
    FakeVmmDevice reinitialized;
    reinitialized.free_vram_bytes = 20ULL << 30;
    auto reinit_coord = ElasticKvMoeCoordinator::ForDevice(&reinitialized);
    EXPECT_EQ(reinit_coord->CurrentReclaimTargetBytes(), retained_floor);
    EXPECT_TRUE(reinitialized.reclaim_history.empty());
    int new_pool = 5, new_session = 6;
    reinit_coord->RegisterPool(&new_pool, false, &new_session);
    EXPECT_EQ(reinitialized.reclaim_history, std::vector<uint64_t>{retained_floor});
    reinit_coord->BeforeMapBytes(128ULL << 20, /*target_end_block=*/600, /*pinned=*/false, &new_pool);
    EXPECT_EQ(reinitialized.reclaim_history.size(), 1u);
    reinit_coord->NoteTargetDecodeReady(&new_session);
    EXPECT_EQ(reinitialized.reclaim_history, (std::vector<uint64_t>{retained_floor, retained_floor}));
    // Releasing the replacement pool keeps the floor of the pages that are still abandoned.
    reinit_coord->UnregisterPool(&new_pool);
    EXPECT_EQ(reinitialized.last_reclaim_bytes, retained_floor);
    EXPECT_EQ(reinit_coord->CurrentReclaimTargetBytes(), retained_floor);
  }
  // Destroying the fake devices frees their pages, which retires the floor.
  FakeVmmDevice fresh;
  EXPECT_EQ(ElasticKvMoeCoordinator::ForDevice(&fresh)->CurrentReclaimTargetBytes(), 0u);
}

TEST(VmmPagedTensorTest, AbandonedPagesRetainNoMoreThanTheReclaimTargetTheyNeeded) {
  FakeVmmDevice dev(2);
  auto coord = ElasticKvMoeCoordinator::ForDevice(&dev);
  int roomy = 1, tight = 2, leaky = 3;
  // Pages mapped into spare VRAM needed no reclaim, so abandoning them reserves nothing.
  coord->RegisterPool(&roomy);
  coord->UnregisterPool(&roomy, 256ULL << 20);
  EXPECT_EQ(coord->CurrentReclaimTargetBytes(), 0u);
  // Leaks accumulate up to the target in effect, and a later clean release cannot lower what they hold.
  dev.free_vram_bytes = 512ULL << 20;
  coord->RegisterPool(&tight);
  coord->RegisterPool(&leaky);
  coord->BeforeMapBytes(128ULL << 20, /*target_end_block=*/600, /*pinned=*/false, &tight);
  const uint64_t target = coord->CurrentReclaimTargetBytes();
  ASSERT_GT(target, 128ULL << 20);
  coord->UnregisterPool(&leaky, 64ULL << 20);
  coord->UnregisterPool(&tight);
  EXPECT_EQ(coord->CurrentReclaimTargetBytes(), 64ULL << 20);
  coord->RegisterPool(&leaky);
  coord->BeforeMapBytes(128ULL << 20, /*target_end_block=*/600, /*pinned=*/false, &leaky);
  const uint64_t grown_target = coord->CurrentReclaimTargetBytes();
  ASSERT_GT(grown_target, 64ULL << 20);
  // A leak larger than the target in effect reserves only that target.
  coord->UnregisterPool(&leaky, grown_target * 4);
  EXPECT_EQ(coord->CurrentReclaimTargetBytes(), grown_target);
  EXPECT_EQ(dev.last_reclaim_bytes, grown_target);
}

TEST(VmmPagedTensorTest, AbandonedPagesAfterAnotherPoolPinsKeepTheCombinedReclaimTarget) {
  ScopedEnvVar floor_env("ORT_GENAI_VMM_FREE_FLOOR_MIB", "1792");
  constexpr uint64_t kMiB = 1ULL << 20;
  FakeVmmDevice dev(3);
  // Each 1 MiB map is exactly 64 MiB short of the free-VRAM floor, so each one grows the target by one 64 MiB step.
  dev.free_vram_bytes = static_cast<size_t>((1792 + 1 - 64) * kMiB);
  auto coord = ElasticKvMoeCoordinator::ForDevice(&dev);
  int pinned_pool = 1, leaky_pool = 2;
  coord->RegisterPool(&pinned_pool);
  coord->RegisterPool(&leaky_pool);
  coord->BeforeMapBytes(kMiB, /*target_end_block=*/1, /*pinned=*/true, &pinned_pool);
  ASSERT_EQ(coord->CurrentReclaimTargetBytes(), 64 * kMiB);
  coord->BeforeMapBytes(kMiB, /*target_end_block=*/1, /*pinned=*/false, &leaky_pool);
  ASSERT_EQ(coord->CurrentReclaimTargetBytes(), 128 * kMiB);
  // The abandoned 64 MiB and the pinned 64 MiB are different allocations; both still need their reclaimed headroom.
  coord->UnregisterPool(&leaky_pool, 64 * kMiB);
  EXPECT_EQ(coord->CurrentReclaimTargetBytes(), 128 * kMiB);
  EXPECT_EQ(dev.last_reclaim_bytes, 128 * kMiB);
  coord->UpdatePoolExpanded(&pinned_pool, false);
  EXPECT_EQ(coord->CurrentReclaimTargetBytes(), 128 * kMiB);
  // Once the pinned pool is gone only the abandoned pages remain.
  coord->UnregisterPool(&pinned_pool);
  EXPECT_EQ(coord->CurrentReclaimTargetBytes(), 64 * kMiB);
  EXPECT_EQ(dev.last_reclaim_bytes, 64 * kMiB);
}

TEST(VmmPagedTensorTest, ReleaseAllLeavesPagesMappedWhenSynchronizeFails) {
  FakeVmmDevice dev;
  dev.vmm_granularity = 4096;
  {
    VmmPagedTensor tensor(&dev, /*num_blocks=*/8, /*bytes_per_block=*/4096, /*initial_blocks=*/4);
    EXPECT_EQ(dev.live_mapped_pages, 4u);
    dev.fail_sync = true;
  }
  // Because Synchronize() failed, ReleaseAll() must not unmap pages with potentially pending async zeroing.
  EXPECT_EQ(dev.unmap_calls, 0u);
  EXPECT_EQ(dev.live_mapped_pages, 4u);
}

TEST(VmmPagedTensorTest, PagedCacheMapsLazilyPerStepAndShrinksWithPrefixCachingAtZeroHighWater) {
  ScopedEnvVar clear_env("ORT_GENAI_PAGED_VMM_KV", nullptr);
  ScopedEnvVar init_blocks("ORT_GENAI_PAGED_VMM_INIT_BLOCKS", "4");

  FakeVmmDevice vmm_dev;
  vmm_dev.vmm_granularity = 64;
  auto model = LoadDummyDecoderModel();
  model->p_device_kvcache_ = &vmm_dev;
  model->config_->model.decoder.session_options.config_entries.emplace_back(
      "session.moe.offload.mode", "required");
  model->config_->model.decoder.session_options.config_entries.emplace_back(
      "session.moe.offload.elastic_reclaim_bytes", "67108864");

  Config::Engine::DynamicBatching batching;
  batching.block_size = 4;
  batching.num_blocks = 128;
  batching.max_batch_size = 1;
  batching.prefix_caching = true;
  model->config_->engine.dynamic_batching = batching;

  auto engine_bundle = MakeDoublesEngine(model, /*capacity=*/1, EosToken(*model));
  auto cache = std::make_unique<PagedKeyValueCache>(model);
  const size_t initial_pages = vmm_dev.live_mapped_pages;
  ASSERT_GT(initial_pages, 0u);

  // Reserve 80 slots (20 blocks > initial 4 blocks) for the whole prompt, but step 1 only touches 8 slots (2 blocks).
  auto req = CreateRequestWithPrompt(engine_bundle.engine, std::array<int32_t, 4>{2, 3, 4, 5});
  const std::array res_reqs{
      PagedCacheReservationRequest{req.get(), /*target_slots=*/8, /*newly_admitted=*/true, /*reserved_slots=*/80},
  };
  auto reservation = cache->Reserve(res_reqs);
  // Whole-prompt Reserve() must NOT map beyond initial 4 blocks.
  EXPECT_EQ(vmm_dev.live_mapped_pages, initial_pages);

  std::vector<std::shared_ptr<Request>> step_requests{req};
  auto params = std::make_shared<GeneratorParams>(*model->config_);
  KeyValueCacheState state{*params, *model};
  cache->UpdateState(state, step_requests, reservation, reservation.RequiredBlockTableColumns());
  // Step 1 touches only 2 blocks (<= initial 4), so still no VMM expansion.
  EXPECT_EQ(vmm_dev.live_mapped_pages, initial_pages);
  reservation.Commit();

  // Step 2 advances to 40 slots (10 blocks > initial 4), triggering physical VMM mapping.
  const std::array res_reqs_2{
      PagedCacheReservationRequest{req.get(), /*target_slots=*/40, /*newly_admitted=*/false, /*reserved_slots=*/80},
  };
  auto reservation_2 = cache->Reserve(res_reqs_2);
  cache->UpdateState(state, step_requests, reservation_2, reservation_2.RequiredBlockTableColumns());
  EXPECT_GT(vmm_dev.live_mapped_pages, initial_pages);
  reservation_2.Commit();

  // Removing the request when no sealed prefix blocks remain brings high water to 0 and shrinks despite prefix_caching=true.
  cache->Remove(req);
  EXPECT_EQ(vmm_dev.live_mapped_pages, initial_pages);
}

TEST(VmmPagedTensorTest, RollbackSynchronizesBeforeUnmappingPartialPagesAndRetriesExactStepPages) {
  ScopedEnvVar clear_env("ORT_GENAI_PAGED_VMM_KV", nullptr);
  ScopedEnvVar init_blocks("ORT_GENAI_PAGED_VMM_INIT_BLOCKS", "4");

  FakeVmmDevice vmm_dev;
  vmm_dev.vmm_granularity = 16;
  auto model = LoadDummyDecoderModel();
  model->p_device_kvcache_ = &vmm_dev;
  model->config_->model.decoder.session_options.config_entries.emplace_back(
      "session.moe.offload.mode", "required");
  model->config_->model.decoder.session_options.config_entries.emplace_back(
      "session.moe.offload.elastic_reclaim_bytes", "67108864");

  Config::Engine::DynamicBatching batching;
  batching.block_size = 4;
  batching.num_blocks = 64;
  batching.max_batch_size = 1;
  batching.prefix_caching = false;
  model->config_->engine.dynamic_batching = batching;

  auto engine_bundle = MakeDoublesEngine(model, /*capacity=*/1, EosToken(*model));
  auto cache = std::make_unique<PagedKeyValueCache>(model);
  const size_t initial_pages = vmm_dev.live_mapped_pages;
  const size_t sync_before = vmm_dev.sync_calls;

  // Fail after mapping a couple of pages of the step-rounded growth (32 blocks).
  vmm_dev.fail_on_map_call = vmm_dev.map_calls + 2;
  auto req = CreateRequestWithPrompt(engine_bundle.engine, std::array<int32_t, 4>{2, 3, 4, 5});
  const std::array res_reqs{
      PagedCacheReservationRequest{req.get(), /*target_slots=*/40, /*newly_admitted=*/true, /*reserved_slots=*/40},
  };
  auto reservation = cache->Reserve(res_reqs);
  std::vector<std::shared_ptr<Request>> step_requests{req};
  auto params = std::make_shared<GeneratorParams>(*model->config_);
  KeyValueCacheState state{*params, *model};
  EXPECT_NO_THROW(
      cache->UpdateState(state, step_requests, reservation, reservation.RequiredBlockTableColumns()));

  // The partial rounded growth was unmapped only after the stream drained, then the retry mapped
  // exactly the 10 blocks this step touches.
  ASSERT_FALSE(vmm_dev.unmap_sync_snapshot.empty());
  EXPECT_GT(vmm_dev.unmap_sync_snapshot.front(), sync_before);
  EXPECT_EQ(vmm_dev.failed_map_calls, 1u);
  EXPECT_EQ(cache->MappedVmmBlocks(), 10u);
  EXPECT_GT(vmm_dev.live_mapped_pages, initial_pages);
  EXPECT_TRUE(cache->VmmHealthy());
}

TEST(VmmPagedTensorTest, MapOomDefersStepWithoutMutatingCacheAndResidentRequestResumes) {
  ScopedEnvVar clear_env("ORT_GENAI_PAGED_VMM_KV", nullptr);
  ScopedEnvVar init_blocks("ORT_GENAI_PAGED_VMM_INIT_BLOCKS", "4");

  FakeVmmDevice vmm_dev;
  vmm_dev.vmm_granularity = 16;
  auto model = LoadDummyDecoderModel();
  model->p_device_kvcache_ = &vmm_dev;
  model->config_->model.decoder.session_options.config_entries.emplace_back(
      "session.moe.offload.mode", "required");
  model->config_->model.decoder.session_options.config_entries.emplace_back(
      "session.moe.offload.elastic_reclaim_bytes", "67108864");

  Config::Engine::DynamicBatching batching;
  batching.block_size = 4;
  batching.num_blocks = 64;
  batching.max_batch_size = 1;
  batching.prefix_caching = false;
  model->config_->engine.dynamic_batching = batching;

  auto engine_bundle = MakeDoublesEngine(model, /*capacity=*/1, EosToken(*model));
  auto cache = std::make_unique<PagedKeyValueCache>(model);
  auto req = CreateRequestWithPrompt(engine_bundle.engine, std::array<int32_t, 4>{2, 3, 4, 5});
  std::vector<std::shared_ptr<Request>> step_requests{req};
  auto params = std::make_shared<GeneratorParams>(*model->config_);
  KeyValueCacheState state{*params, *model};

  // A resident request commits a step inside the initial mapping.
  const std::array first_step{
      PagedCacheReservationRequest{req.get(), /*target_slots=*/8, /*newly_admitted=*/true, /*reserved_slots=*/80},
  };
  auto first = cache->Reserve(first_step);
  cache->UpdateState(state, step_requests, first, first.RequiredBlockTableColumns());
  first.Commit();
  const auto committed = cache->Snapshot();
  const size_t mapped_before = cache->MappedVmmBlocks();
  const size_t pages_before = vmm_dev.live_mapped_pages;

  // The device has no room for even one more page: both the rounded and the exact growth fail.
  vmm_dev.max_live_pages = vmm_dev.live_mapped_pages;
  const std::array growth_step{
      PagedCacheReservationRequest{req.get(), /*target_slots=*/40, /*newly_admitted=*/false, /*reserved_slots=*/80},
  };
  auto deferred = cache->Reserve(growth_step);
  EXPECT_THROW(
      cache->UpdateState(state, step_requests, deferred, deferred.RequiredBlockTableColumns()),
      StepCapacityDeferredError);
  EXPECT_EQ(vmm_dev.failed_map_calls, 2u);
  EXPECT_EQ(vmm_dev.live_mapped_pages, pages_before);
  EXPECT_EQ(cache->MappedVmmBlocks(), mapped_before);
  EXPECT_TRUE(cache->VmmHealthy());
  deferred.Release();
  const auto after_deferral = cache->Snapshot();
  EXPECT_EQ(after_deferral.free_blocks, committed.free_blocks);
  EXPECT_EQ(after_deferral.block_table_columns, committed.block_table_columns);
  ASSERT_EQ(after_deferral.requests.size(), 1u);
  EXPECT_EQ(after_deferral.requests[0].block_ids, committed.requests[0].block_ids);
  EXPECT_EQ(after_deferral.requests[0].used_slots, committed.requests[0].used_slots);
  EXPECT_EQ(after_deferral.requests[0].empty_slots, committed.requests[0].empty_slots);
  EXPECT_TRUE(ValidateCacheInvariants(after_deferral).empty());

  // Once memory frees up, the same resident request takes the deferred step.
  vmm_dev.max_live_pages = 0;
  auto retried = cache->Reserve(growth_step);
  EXPECT_NO_THROW(cache->UpdateState(state, step_requests, retried, retried.RequiredBlockTableColumns()));
  retried.Commit();
  EXPECT_GE(cache->MappedVmmBlocks(), 10u);
  EXPECT_GT(vmm_dev.live_mapped_pages, pages_before);
}

TEST(VmmPagedTensorTest, EngineDefersVmmMapOomAndResidentRequestKeepsRunning) {
  ScopedEnvVar clear_env("ORT_GENAI_PAGED_VMM_KV", nullptr);
  ScopedEnvVar init_blocks("ORT_GENAI_PAGED_VMM_INIT_BLOCKS", "4");

  FakeVmmDevice vmm_dev;
  vmm_dev.vmm_granularity = 16;
  auto model = LoadSyntheticPagedModel();
  model->p_device_kvcache_ = &vmm_dev;
  model->config_->model.decoder.session_options.config_entries.emplace_back(
      "session.moe.offload.mode", "required");
  model->config_->model.decoder.session_options.config_entries.emplace_back(
      "session.moe.offload.elastic_reclaim_bytes", "67108864");
  auto& batching = *model->config_->engine.dynamic_batching;
  batching.block_size = 4;
  batching.num_blocks = 64;
  batching.max_batch_size = 1;
  batching.prefix_caching = false;

  const int32_t filler = EosToken(*model) == 5 ? 6 : 5;
  auto engine = MakeCompositeDoublesEngine(model, filler);
  engine.executor->SetExecutionCallback([&engine](ExecutionContext& context) {
    std::vector<std::shared_ptr<Request>> requests;
    for (const auto& entry : context.plan->requests) {
      requests.push_back(entry.request);
    }
    engine.cache->PrepareStep(requests, context);
  });
  auto request = CreateRequestWithPrompt(engine.engine, std::array<int32_t, 8>{2, 3, 4, 5, 6, 7, 8, 9});

  // The initial mapping covers four blocks; the device has no room for a single extra page.
  vmm_dev.max_live_pages = vmm_dev.live_mapped_pages;
  size_t tokens_before_deferral = 0;
  bool deferred = false;
  for (int step = 0; step < 32 && !deferred; ++step) {
    const auto event = RunOne(*engine.engine);
    if (event.error_code == EngineErrorCode::CapacityDeferred) {
      deferred = true;
      break;
    }
    ASSERT_EQ(event.error_code, EngineErrorCode::None);
    ASSERT_EQ(event.request, request);
    ++tokens_before_deferral;
  }
  ASSERT_TRUE(deferred);
  EXPECT_GT(tokens_before_deferral, 0u);
  const int64_t processed_at_deferral = request->ProcessedSequenceLength();
  EXPECT_GT(vmm_dev.failed_map_calls, 0u);

  // The deferral is recoverable: the Engine stays healthy and keeps deferring while memory is short.
  EXPECT_EQ(RunOne(*engine.engine).error_code, EngineErrorCode::CapacityDeferred);
  EXPECT_EQ(request->ProcessedSequenceLength(), processed_at_deferral);
  EXPECT_TRUE(ValidateCacheInvariants(engine.cache->Snapshot()).empty());

  // Once memory frees up, the resident request keeps running from where it stopped.
  vmm_dev.max_live_pages = 0;
  for (int step = 0; step < 3; ++step) {
    const auto event = RunOne(*engine.engine);
    ASSERT_EQ(event.error_code, EngineErrorCode::None);
    ASSERT_EQ(event.request, request);
    EXPECT_EQ(event.token, filler);
  }
  EXPECT_GT(request->ProcessedSequenceLength(), processed_at_deferral);
}

TEST(VmmPagedTensorTest, UnmapFailureKeepsOwnershipAndAccountingAndRefusesGrowth) {
  FakeVmmDevice dev;
  dev.vmm_granularity = 4096;
  {
    VmmPagedTensor tensor(&dev, /*num_blocks=*/8, /*bytes_per_block=*/4096, /*initial_blocks=*/8);
    ASSERT_EQ(dev.live_mapped_pages, 8u);
    const size_t mapped = tensor.MappedBytes();

    dev.fail_unmap = true;
    EXPECT_EQ(tensor.ShrinkAboveBlocks(4), 0u);
    EXPECT_EQ(dev.failed_unmap_calls, 4u);
    EXPECT_EQ(tensor.MappedBytes(), mapped);
    EXPECT_FALSE(tensor.Healthy());
    EXPECT_THROW(tensor.EnsureBlockSpanMapped(0, 8), std::runtime_error);

    // The retained handles are still owned, so a later successful unmap releases every page.
    dev.fail_unmap = false;
  }
  EXPECT_EQ(dev.live_mapped_pages, 0u);
  EXPECT_EQ(dev.vmm_free_calls, 1u);

  {
    VmmPagedTensor tensor(&dev, /*num_blocks=*/4, /*bytes_per_block=*/4096, /*initial_blocks=*/4);
    dev.fail_unmap = true;
  }
  // The reservation still backs mapped pages, so it must not be freed.
  EXPECT_EQ(dev.live_mapped_pages, 4u);
  EXPECT_EQ(dev.vmm_free_calls, 1u);
}

TEST(VmmPagedTensorTest, PagedCacheBecomesUnhealthyWhenRollbackCannotUnmap) {
  ScopedEnvVar clear_env("ORT_GENAI_PAGED_VMM_KV", nullptr);
  ScopedEnvVar init_blocks("ORT_GENAI_PAGED_VMM_INIT_BLOCKS", "4");

  FakeVmmDevice vmm_dev;
  vmm_dev.vmm_granularity = 16;
  auto model = LoadDummyDecoderModel();
  model->p_device_kvcache_ = &vmm_dev;
  model->config_->model.decoder.session_options.config_entries.emplace_back(
      "session.moe.offload.mode", "required");
  model->config_->model.decoder.session_options.config_entries.emplace_back(
      "session.moe.offload.elastic_reclaim_bytes", "67108864");

  Config::Engine::DynamicBatching batching;
  batching.block_size = 4;
  batching.num_blocks = 64;
  batching.max_batch_size = 1;
  batching.prefix_caching = false;
  model->config_->engine.dynamic_batching = batching;

  auto engine_bundle = MakeDoublesEngine(model, /*capacity=*/1, EosToken(*model));
  auto cache = std::make_unique<PagedKeyValueCache>(model);
  auto req = CreateRequestWithPrompt(engine_bundle.engine, std::array<int32_t, 4>{2, 3, 4, 5});
  std::vector<std::shared_ptr<Request>> step_requests{req};
  auto params = std::make_shared<GeneratorParams>(*model->config_);
  KeyValueCacheState state{*params, *model};

  vmm_dev.fail_on_map_call = vmm_dev.map_calls + 2;
  vmm_dev.fail_unmap = true;
  const std::array growth_step{
      PagedCacheReservationRequest{req.get(), /*target_slots=*/40, /*newly_admitted=*/true, /*reserved_slots=*/40},
  };
  auto reservation = cache->Reserve(growth_step);
  try {
    cache->UpdateState(state, step_requests, reservation, reservation.RequiredBlockTableColumns());
    ADD_FAILURE() << "Rollback that cannot unmap must fail the step.";
  } catch (const StepCapacityDeferredError&) {
    ADD_FAILURE() << "An unconfirmed rollback must not be reported as a recoverable capacity deferral.";
  } catch (const std::runtime_error&) {
  }
  EXPECT_FALSE(cache->VmmHealthy());
  EXPECT_EQ(vmm_dev.failed_unmap_calls, 1u);
  reservation.Release();

  // Further growth is refused even after the device recovers.
  vmm_dev.fail_unmap = false;
  vmm_dev.fail_on_map_call = 0;
  const size_t map_calls_before = vmm_dev.map_calls;
  auto retry = cache->Reserve(growth_step);
  EXPECT_THROW(cache->UpdateState(state, step_requests, retry, retry.RequiredBlockTableColumns()),
               std::runtime_error);
  EXPECT_EQ(vmm_dev.map_calls, map_calls_before);
  retry.Release();
}

TEST(VmmPagedTensorTest, TrimReleasesOnlyTheUnusedTailAboveARetainedPrefix) {
  ScopedEnvVar clear_env("ORT_GENAI_PAGED_VMM_KV", nullptr);
  ScopedEnvVar init_blocks("ORT_GENAI_PAGED_VMM_INIT_BLOCKS", "4");

  FakeVmmDevice vmm_dev;
  vmm_dev.vmm_granularity = 16;
  auto model = LoadDummyDecoderModel();
  model->p_device_kvcache_ = &vmm_dev;
  model->config_->model.decoder.session_options.config_entries.emplace_back(
      "session.moe.offload.mode", "required");
  model->config_->model.decoder.session_options.config_entries.emplace_back(
      "session.moe.offload.elastic_reclaim_bytes", "67108864");

  Config::Engine::DynamicBatching batching;
  batching.block_size = 4;
  batching.num_blocks = 128;
  batching.max_batch_size = 1;
  batching.prefix_caching = true;
  model->config_->engine.dynamic_batching = batching;

  auto engine_bundle = MakeDoublesEngine(model, /*capacity=*/1, EosToken(*model));
  auto cache = std::make_unique<PagedKeyValueCache>(model);

  // Retain a one-block prefix at the lowest block id and mark its contents.
  const std::array<int32_t, 4> prefix{2, 3, 4, 5};
  auto source = CreateRequestWithPrompt(engine_bundle.engine, prefix);
  cache->Add(source);
  cache->AppendTokens(source);
  ASSERT_EQ(cache->RequestBlocks(source.get()).front()->Id(), 0u);
  auto* key_cache = cache->Cache().front().first->GetTensorMutableData<uint8_t>();
  key_cache[0] = 0x5A;
  cache->SealCommittedBlocks(source.get(), prefix);
  cache->Remove(source);

  // A long unsealed request grows the mapping far past the retained prefix, then leaves: 127 tokens
  // touch blocks 1..32, which rounds the mapping up to 64 blocks.
  std::vector<int32_t> long_prompt(127);
  for (size_t i = 0; i < long_prompt.size(); ++i) {
    long_prompt[i] = static_cast<int32_t>(6 + i % 4);
  }
  auto large = CreateRequestWithPrompt(engine_bundle.engine, long_prompt);
  cache->Add(large);
  cache->AppendTokens(large);
  ASSERT_EQ(cache->MappedVmmBlocks(), 64u);
  const size_t grown_pages = vmm_dev.live_mapped_pages;
  cache->Remove(large);

  // The retained block keeps the pool's live high water at 1, which no longer pins every page
  // ever mapped: only the tail above the step-rounded live mark is released.
  EXPECT_EQ(cache->MappedVmmBlocks(), 32u);
  EXPECT_LT(vmm_dev.live_mapped_pages, grown_pages);
  EXPECT_TRUE(vmm_dev.live_page_vas.count(key_cache) != 0);
  EXPECT_EQ(key_cache[0], 0x5A);

  const std::array<int32_t, 5> warm_prompt{2, 3, 4, 5, 6};
  const auto match = cache->MatchPrefix(warm_prompt, warm_prompt.size() - 1);
  ASSERT_EQ(match.token_count, prefix.size());
  ASSERT_EQ(match.blocks.size(), 1u);
  EXPECT_EQ(match.blocks.front()->Id(), 0u);
}

TEST(VmmPagedTensorTest, PartialTrimFailureRejectsEvenAShortNextRequest) {
  ScopedEnvVar enabled("ORT_GENAI_PAGED_VMM_KV", "1");
  ScopedEnvVar initial("ORT_GENAI_PAGED_VMM_INIT_BLOCKS", "4");
  FakeVmmDevice dev;
  dev.vmm_granularity = 16;
  auto model = LoadDummyDecoderModel();
  model->p_device_kvcache_ = &dev;
  Config::Engine::DynamicBatching batching;
  batching.block_size = 4;
  batching.num_blocks = 64;
  batching.max_batch_size = 1;
  model->config_->engine.dynamic_batching = batching;
  auto engine = MakeDoublesEngine(model, 1, EosToken(*model));
  PagedKeyValueCache cache(model);
  std::vector<int32_t> prompt(80, 2);
  auto large = CreateRequestWithPrompt(engine.engine, prompt);
  cache.Add(large);
  cache.AppendTokens(large);
  const auto mapped = dev.live_mapped_pages;
  dev.fail_on_unmap_call = dev.unmap_calls + 2;
  cache.Remove(large);
  EXPECT_LT(dev.live_mapped_pages, mapped);
  EXPECT_FALSE(cache.VmmHealthy());
  auto small = CreateRequestWithPrompt(engine.engine, std::array<int32_t, 4>{2, 3, 4, 5});
  cache.Add(small);
  EXPECT_THROW(cache.AppendTokens(small), std::runtime_error);
}

TEST(VmmPagedTensorTest, EnginesSharingModelHaveDistinctTargetPoolNotifications) {
  ScopedEnvVar enabled("ORT_GENAI_PAGED_VMM_KV", "1");
  ScopedEnvVar initial("ORT_GENAI_PAGED_VMM_INIT_BLOCKS", "4");
  FakeVmmDevice dev;
  dev.vmm_granularity = 16;
  auto model = LoadDummyDecoderModel();
  model->p_device_kvcache_ = &dev;
  Config::Engine::DynamicBatching batching;
  batching.block_size = 4;
  batching.num_blocks = 64;
  batching.max_batch_size = 1;
  model->config_->engine.dynamic_batching = batching;
  auto first = MakeCompositeDoublesEngine(model, EosToken(*model));
  auto second = MakeCompositeDoublesEngine(model, EosToken(*model));
  auto* cache1 = first.cache;
  auto* cache2 = second.cache;
  ASSERT_NE(cache1->TargetCachePoolKey(), cache2->TargetCachePoolKey());
  auto coord = ElasticKvMoeCoordinator::ForDevice(&dev);
  int drafter1, drafter2;
  size_t calls1 = 0, calls2 = 0;
  coord->RegisterPool(&drafter1);
  coord->RegisterPool(&drafter2);
  coord->SetTargetEmptyCallback(&drafter1, cache1->TargetCachePoolKey(), [&] { ++calls1; });
  coord->SetTargetEmptyCallback(&drafter2, cache2->TargetCachePoolKey(), [&] { ++calls2; });
  std::vector<int32_t> prompt(80, 2);
  auto request = CreateRequestWithPrompt(first.engine, prompt);
  cache1->Allocate({request});
  cache1->Step();
  std::vector<std::shared_ptr<Request>> requests{request};
  cache1->Deallocate(requests);
  EXPECT_EQ(calls1, 1u);
  EXPECT_EQ(calls2, 0u);
  coord->UnregisterPool(&drafter1);
  coord->UnregisterPool(&drafter2);
}

TEST(VmmPagedTensorTest, PerSessionColdAndWarmFloorsIsolateConcurrentSessionsAndTargetOnly) {
  ScopedEnvVar clear_floor("ORT_GENAI_VMM_FREE_FLOOR_MIB", nullptr);
  FakeVmmDevice dev;
  dev.total_vram_bytes = 16ULL << 30;  // < 20 GiB GPU
  // With 320 MiB free and 32 MiB to map:
  //   cold floor (416 MiB) -> required_free = 448 MiB > 320 MiB -> triggers reclaim (128 MiB)
  //   warm floor (192 MiB) -> required_free = 224 MiB <= 320 MiB -> 0 additional reclaim
  dev.free_vram_bytes = 320ULL << 20;
  auto coord = ElasticKvMoeCoordinator::ForDevice(&dev);

  int session_spec_1 = 101;
  int pool_spec_1 = 201;
  coord->RegisterPool(&pool_spec_1, /*reclaim_required=*/true, &session_spec_1, /*session_needs_drafter=*/true);
  EXPECT_FALSE(coord->IsSessionWarm(&session_spec_1));

  // Target-only ready is NOT enough when session_needs_drafter is true.
  coord->NoteTargetDecodeReady(&session_spec_1, true);
  EXPECT_FALSE(coord->IsSessionWarm(&session_spec_1));
  coord->BeforeMapBytes(32ULL << 20, /*target_end_block=*/100, /*pinned=*/false, &pool_spec_1);
  const uint64_t after_cold_map = dev.last_reclaim_bytes;
  EXPECT_EQ(after_cold_map, 128ULL << 20);

  // Once drafter capture readiness is also reported, session_spec_1 is warm (192 MiB floor -> no extra reclaim).
  coord->NoteDrafterDecodeReady(&session_spec_1, true);
  EXPECT_TRUE(coord->IsSessionWarm(&session_spec_1));
  coord->BeforeMapBytes(32ULL << 20, /*target_end_block=*/132, /*pinned=*/false, &pool_spec_1);
  EXPECT_EQ(dev.last_reclaim_bytes, after_cold_map);

  // A newly created second session while session_spec_1 stays alive MUST start cold (416 MiB floor).
  int session_spec_2 = 102;
  int pool_spec_2 = 202;
  coord->RegisterPool(&pool_spec_2, /*reclaim_required=*/true, &session_spec_2, /*session_needs_drafter=*/true);
  EXPECT_FALSE(coord->IsSessionWarm(&session_spec_2));
  coord->BeforeMapBytes(32ULL << 20, /*target_end_block=*/100, /*pinned=*/false, &pool_spec_2);
  EXPECT_GT(dev.last_reclaim_bytes, after_cold_map);

  // A target-only session (session_needs_drafter = false) warms as soon as target decode is ready.
  int session_target_only = 103;
  int pool_target_only = 203;
  coord->RegisterPool(&pool_target_only, /*reclaim_required=*/true, &session_target_only,
                      /*session_needs_drafter=*/false);
  EXPECT_FALSE(coord->IsSessionWarm(&session_target_only));
  coord->NoteTargetDecodeReady(&session_target_only, true);
  EXPECT_TRUE(coord->IsSessionWarm(&session_target_only));

  coord->UnregisterPool(&pool_spec_1);
  coord->UnregisterPool(&pool_spec_2);
  coord->UnregisterPool(&pool_target_only);
}

}  // namespace
}  // namespace Generators::test
