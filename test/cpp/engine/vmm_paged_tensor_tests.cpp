// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "cuda_vmm_paged_tensor.h"
#include "dflash2_drafter.h"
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
  DeviceType GetType() const override { return DeviceType::CUDA; }
  int GetDeviceId(const ProviderOptions*) override { return 0; }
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

  bool VmmMapPage(void* /*page_va*/, size_t /*page_bytes*/, uint64_t& out_handle) override {
    if (fail_on_map_call > 0 && map_calls + 1 == fail_on_map_call) {
      ++map_calls;
      out_handle = 0;
      return false;
    }
    ++map_calls;
    ++live_mapped_pages;
    out_handle = next_handle++;
    return true;
  }

  void VmmUnmapPage(void* /*page_va*/, size_t /*page_bytes*/, uint64_t handle) noexcept override {
    if (handle != 0) {
      unmap_sync_snapshot.push_back(sync_calls);
      ++unmap_calls;
      if (live_mapped_pages > 0) --live_mapped_pages;
    }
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

  size_t sync_calls{0};
  size_t map_calls{0};
  size_t unmap_calls{0};
  size_t vmm_free_calls{0};
  size_t live_mapped_pages{0};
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

TEST(VmmPagedTensorTest, RollbackSynchronizesBeforeUnmappingPartialPages) {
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

  // Fail after mapping a couple of expansion pages during step preparation.
  vmm_dev.fail_on_map_call = vmm_dev.map_calls + 2;
  auto req = CreateRequestWithPrompt(engine_bundle.engine, std::array<int32_t, 4>{2, 3, 4, 5});
  const std::array res_reqs{
      PagedCacheReservationRequest{req.get(), /*target_slots=*/40, /*newly_admitted=*/true, /*reserved_slots=*/40},
  };
  auto reservation = cache->Reserve(res_reqs);
  std::vector<std::shared_ptr<Request>> step_requests{req};
  auto params = std::make_shared<GeneratorParams>(*model->config_);
  KeyValueCacheState state{*params, *model};
  EXPECT_THROW(
      cache->UpdateState(state, step_requests, reservation, reservation.RequiredBlockTableColumns()),
      std::bad_alloc);

  ASSERT_FALSE(vmm_dev.unmap_sync_snapshot.empty());
  EXPECT_GT(vmm_dev.unmap_sync_snapshot.front(), sync_before);
  EXPECT_EQ(vmm_dev.live_mapped_pages, initial_pages);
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
