// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "block_drafter.h"
#include "dflash2_drafter.h"
#include "dspark_drafter.h"
#include "engine_test_doubles.h"
#include "engine_test_helpers.h"

namespace Generators::test {
namespace {

class ScopedTestEnv {
 public:
  ScopedTestEnv(const char* name, const char* value) : name_{name} {
    if (const char* old = std::getenv(name)) {
      had_old_ = true;
      old_ = old;
    }
    Set(value);
  }
  ~ScopedTestEnv() { Set(had_old_ ? old_.c_str() : nullptr); }

 private:
  void Set(const char* v) {
#ifdef _WIN32
    _putenv_s(name_.c_str(), v ? v : "");
#else
    if (v) {
      setenv(name_.c_str(), v, 1);
    } else {
      unsetenv(name_.c_str());
    }
#endif
  }
  std::string name_;
  bool had_old_{false};
  std::string old_;
};

// Device memory whose Zero() fails, modeling a CUDA memset error during drafter cache cleanup.
struct FailingZeroBuffer final : DeviceBuffer {
  FailingZeroBuffer(void* memory, size_t size) {
    p_cpu_ = p_device_ = static_cast<uint8_t*>(memory);
    size_in_bytes_ = size;
  }
  const char* GetType() const override { return "mock_dspark_cuda"; }
  void AllocateCpu() override {}
  void CopyDeviceToCpu() override {}
  void CopyCpuToDevice() override {}
  void CopyFrom(size_t, DeviceBuffer&, size_t, size_t) override {}
  void Zero() override { throw std::runtime_error("injected zero failure"); }
};

struct MockDsparkCudaDevice final : DeviceInterface {
  ~MockDsparkCudaDevice() { ElasticKvMoeCoordinator::ForgetDevice(this); }
  DeviceType GetType() const override { return DeviceType::CUDA; }
  int GetDeviceId(const ProviderOptions*) override { return 0; }
  void InitOrt(const OrtApi&, Ort::Allocator&) override {}
  Ort::Allocator& GetAllocator() override {
    return GetDeviceInterface(DeviceType::CPU)->GetAllocator();
  }
  std::unique_ptr<OrtMemoryInfo> GetMemoryInfo() const override {
    return OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
  }
  std::string GetExecutionProviderName() const override { return "mock_dspark_cuda"; }
  std::shared_ptr<DeviceBuffer> AllocateBase(size_t size) override {
    return GetDeviceInterface(DeviceType::CPU)->AllocateBase(size);
  }
  std::shared_ptr<DeviceBuffer> WrapMemoryBase(void* memory, size_t size) override {
    if (fail_zero) {
      return std::make_shared<FailingZeroBuffer>(memory, size);
    }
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
      throw std::runtime_error("injected synchronize failure");
    }
  }
  void GetAvailableMemory(size_t& free_bytes, size_t& total_bytes) override {
    free_bytes = free_vram;
    total_bytes = total_vram;
  }
  size_t GetVmmGranularity() const noexcept override { return gran; }
  void* VmmReserve(size_t bytes, size_t /*alignment*/) override {
    auto b = std::make_unique<uint8_t[]>(bytes);
    void* p = b.get();
    vas.emplace_back(p, std::move(b));
    return p;
  }
  void VmmFree(void* va, size_t /*bytes*/) noexcept override {
    for (auto it = vas.begin(); it != vas.end(); ++it) {
      if (it->first == va) {
        vas.erase(it);
        return;
      }
    }
  }
  bool VmmMapPage(void* /*va*/, size_t /*bytes*/, VmmPage& page) override {
    if (++map_calls == fail_on_map_call) return false;
    ++live_pages;
    page = {next_handle++, true};
    return true;
  }
  bool VmmUnmapPage(void* /*va*/, size_t /*bytes*/, VmmPage& page) noexcept override {
    if (page.handle == 0) return false;
    if (fail_unmap || ++unmap_calls == fail_on_unmap_call) return false;
    if (live_pages > 0) --live_pages;
    page = {};
    return true;
  }
  bool HasElasticMoeReclaimApi() const noexcept override { return true; }
  uint64_t SetElasticMoeReclaimBytes(uint64_t bytes) noexcept override {
    pages_at_reclaim.emplace_back(bytes, live_pages);
    last_reclaim = bytes;
    return bytes;
  }

  size_t gran{4096};
  size_t free_vram{128ULL << 20};
  size_t total_vram{16ULL << 30};
  bool fail_sync{false};
  bool fail_zero{false};
  bool fail_unmap{false};
  size_t map_calls{0};
  size_t fail_on_map_call{0};
  size_t unmap_calls{0};
  size_t fail_on_unmap_call{0};
  size_t sync_calls{0};
  size_t live_pages{0};
  uint64_t next_handle{1};
  uint64_t last_reclaim{0};
  std::vector<std::pair<uint64_t, size_t>> pages_at_reclaim;
  std::vector<std::pair<void*, std::unique_ptr<uint8_t[]>>> vas;
};

Config MakeDsparkPoolConfig(bool budget_mode = false) {
  Config cfg;
  cfg.engine.dynamic_batching.emplace();
  if (budget_mode) {
    cfg.engine.dynamic_batching->device_memory_budget_bytes = 512ULL << 20;
  }
  cfg.model.decoder.session_options.config_entries.emplace_back(
      ElasticKvMoeCoordinator::kVmmDemandPagingSessionKey, "1");
  cfg.model.dflash2.num_hidden_layers = 1;
  cfg.model.dflash2.num_key_value_heads = 2;
  cfg.model.dflash2.head_size = 8;
  cfg.model.dflash2.block_size = 8;
  cfg.model.dflash2.num_draft_tokens = 7;
  cfg.model.dflash2.selector_top_k = 4;
  return cfg;
}

TEST(DsparkDrafterTest, TypeAliasesMatchSharedBlockDrafterRuntime) {
  static_assert(std::is_same_v<DsparkDrafter, BlockDrafter>);
  static_assert(std::is_same_v<Dflash2Drafter, BlockDrafter>);
  static_assert(std::is_same_v<DsparkModel, BlockDrafterModel>);
  static_assert(std::is_same_v<Dflash2Model, BlockDrafterModel>);
  EXPECT_EQ(BlockDrafterDraftWidth(7, 7, 100, 200, 50),
            Dflash2DraftWidth(7, 7, 100, 200, 50));
}

TEST(DsparkDrafterTest, VmmPoolGuardsBudgetModePreservesTargetPrefixAndReleasesPagesBeforeUnregister) {
  ScopedTestEnv clear_env("ORT_GENAI_PAGED_VMM_KV", nullptr);
  ScopedTestEnv init_env("ORT_GENAI_PAGED_VMM_INIT_BLOCKS", "4");

  MockDsparkCudaDevice dev;
  auto coord = ElasticKvMoeCoordinator::ForDevice(&dev);
  int target_session = 42;

  // 1. device_memory_budget_bytes disables VMM even on full-attention DSpark pools.
  {
    auto budget_cfg = MakeDsparkPoolConfig(/*budget_mode=*/true);
    DsparkVmmCachePool budget_pool;
    std::vector<std::string> in_names, out_names;
    std::vector<std::unique_ptr<Tensor>> caches;
    budget_pool.Allocate(&dev, budget_cfg, budget_cfg.model.dflash2, /*num_blocks=*/32,
                         /*paged_block_size=*/256, /*ring_blocks=*/0,
                         ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, in_names, out_names, caches);
    EXPECT_FALSE(budget_pool.Enabled());
    EXPECT_EQ(dev.live_pages, 0u);
  }

  // 2. Full-attention VMM pool grows, preserves target-mapped prefix on close, shrinks on target empty,
  //    gates warmup on 2nd captured run (capture completion), and unmaps pages before UnregisterPool.
  {
    auto cfg = MakeDsparkPoolConfig(/*budget_mode=*/false);
    DsparkVmmCachePool pool;
    std::vector<std::string> in_names, out_names;
    std::vector<std::unique_ptr<Tensor>> caches;
    pool.Allocate(&dev, cfg, cfg.model.dflash2, /*num_blocks=*/64,
                  /*paged_block_size=*/256, /*ring_blocks=*/0,
                  ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, in_names, out_names, caches);
    ASSERT_TRUE(pool.Enabled());
    const size_t init_pages = dev.live_pages;
    ASSERT_GT(init_pages, 0u);

    pool.BindSession(&dev, &target_session);
    coord->NoteTargetDecodeReady(&target_session, true);
    EXPECT_FALSE(coord->IsSessionWarm(&target_session));

    // First captured run (eager) must NOT mark drafter warm; second run (graph capture) marks warm.
    pool.NoteStepCompleted(/*drafts_wanted=*/true, /*graph_capture_enabled=*/true, /*capture=*/true, /*annotation_id=*/1);
    EXPECT_FALSE(coord->IsSessionWarm(&target_session));
    pool.NoteStepCompleted(/*drafts_wanted=*/true, /*graph_capture_enabled=*/true, /*capture=*/true, /*annotation_id=*/1);
    EXPECT_TRUE(coord->IsSessionWarm(&target_session));

    bool has_active_requests = true;
    bool idle_shrunk = false;
    pool.PinTailSpan(/*target_pool_blocks=*/60, /*num_blocks=*/64, &target_session, [&]() {
      idle_shrunk = pool.NotifyTargetPoolEmpty(has_active_requests, 60);
    });
    const size_t after_tail_pin = dev.live_pages;
    pool.EnsureBlocksMapped(/*end_block=*/40, /*cap_blocks=*/60, /*pinned_tail_begin_block=*/60);
    EXPECT_GT(dev.live_pages, after_tail_pin);

    // Closing last request with keep_target_prefix=true retains expanded pages.
    pool.ShrinkOnLastRequestClosed(/*keep_target_prefix=*/true);
    EXPECT_GT(dev.live_pages, after_tail_pin);

    // Target pool hitting zero high water shrinks drafter's retained target-mapped prefix pages.
    coord->NotifyTargetPoolEmpty(&target_session);
    EXPECT_FALSE(idle_shrunk);
    EXPECT_GT(dev.live_pages, after_tail_pin);
    has_active_requests = false;
    idle_shrunk = pool.ShrinkTargetMappedPrefixIfIdle(has_active_requests, 60);
    EXPECT_TRUE(idle_shrunk);
    EXPECT_EQ(dev.live_pages, after_tail_pin);

    // Re-expand and destroy pool: destructor must unmap all VMM pages BEFORE UnregisterPool resets reclaim to 0.
    pool.EnsureBlocksMapped(/*end_block=*/40, /*cap_blocks=*/60, /*pinned_tail_begin_block=*/60);
  }
  EXPECT_EQ(dev.live_pages, 0u);
  ASSERT_FALSE(dev.pages_at_reclaim.empty());
  EXPECT_EQ(dev.pages_at_reclaim.back().first, 0u);
  EXPECT_EQ(dev.pages_at_reclaim.back().second, 0u);
}

TEST(DsparkDrafterTest, ResetStopsWhenSynchronizeFailsAndSurfacesZeroFailure) {
  ScopedTestEnv clear_env("ORT_GENAI_PAGED_VMM_KV", nullptr);
  ScopedTestEnv init_env("ORT_GENAI_PAGED_VMM_INIT_BLOCKS", "4");

  MockDsparkCudaDevice dev;
  auto cfg = MakeDsparkPoolConfig(/*budget_mode=*/false);
  DsparkVmmCachePool pool;
  std::vector<std::string> in_names, out_names;
  std::vector<std::unique_ptr<Tensor>> caches;
  pool.Allocate(&dev, cfg, cfg.model.dflash2, /*num_blocks=*/64,
                /*paged_block_size=*/256, /*ring_blocks=*/0,
                ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, in_names, out_names, caches);
  ASSERT_TRUE(pool.Enabled());
  pool.EnsureBlocksMapped(/*end_block=*/40, /*cap_blocks=*/64, /*pinned_tail_begin_block=*/64);
  const size_t expanded_pages = dev.live_pages;
  auto* key_bytes = caches[0]->GetOrtTensor()->GetTensorMutableData<uint8_t>();
  key_bytes[0] = 0x5A;

  // A failed synchronize may leave drafter work in flight, so nothing is unmapped or zeroed.
  dev.fail_sync = true;
  EXPECT_THROW(pool.ResetAndZero(/*uses_target_block_tables=*/false, 0, caches), std::runtime_error);
  EXPECT_EQ(dev.live_pages, expanded_pages);
  EXPECT_GT(pool.MappedBlocks(), pool.InitialBlocks());
  EXPECT_EQ(key_bytes[0], 0x5A);

  // A failed zero must propagate instead of terminating through a noexcept cleanup path.
  dev.fail_sync = false;
  dev.fail_zero = true;
  EXPECT_THROW(pool.ResetAndZero(/*uses_target_block_tables=*/false, 0, caches), std::runtime_error);
  EXPECT_EQ(pool.MappedBlocks(), pool.InitialBlocks());
  EXPECT_LT(dev.live_pages, expanded_pages);
  dev.fail_zero = false;

  pool.ResetAndZero(/*uses_target_block_tables=*/false, 0, caches);
  EXPECT_EQ(key_bytes[0], 0);
}

TEST(DsparkDrafterTest, FailedTrimRejectsRequestsBelowPreviousMappedCount) {
  ScopedTestEnv enabled("ORT_GENAI_PAGED_VMM_KV", "1");
  ScopedTestEnv initial("ORT_GENAI_PAGED_VMM_INIT_BLOCKS", "4");
  MockDsparkCudaDevice dev;
  auto cfg = MakeDsparkPoolConfig();
  DsparkVmmCachePool pool;
  std::vector<std::string> inputs, outputs;
  std::vector<std::unique_ptr<Tensor>> caches;
  pool.Allocate(&dev, cfg, cfg.model.dflash2, 64, 256, 0,
                ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, inputs, outputs, caches);
  pool.EnsureBlocksMapped(40, 64, 64);
  const auto expanded = dev.live_pages;
  dev.fail_on_unmap_call = dev.unmap_calls + 2;
  pool.ShrinkOnLastRequestClosed(false);
  EXPECT_LT(dev.live_pages, expanded);
  ASSERT_FALSE(pool.Healthy());
  EXPECT_THROW(pool.EnsureBlocksMapped(4, 64, 64), std::runtime_error);
  dev.fail_unmap = false;
}

TEST(DsparkDrafterTest, FailedGrowthRollbackRetainsPinnedTailAndAllowsRetry) {
  ScopedTestEnv enabled("ORT_GENAI_PAGED_VMM_KV", "1");
  ScopedTestEnv initial("ORT_GENAI_PAGED_VMM_INIT_BLOCKS", "4");
  MockDsparkCudaDevice dev;
  auto cfg = MakeDsparkPoolConfig();
  DsparkVmmCachePool pool;
  std::vector<std::string> inputs, outputs;
  std::vector<std::unique_ptr<Tensor>> caches;
  pool.Allocate(&dev, cfg, cfg.model.dflash2, 64, 256, 0,
                ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, inputs, outputs, caches);
  pool.PinTailSpan(60, 64, nullptr, {});
  const size_t pinned_pages = dev.live_pages;
  dev.fail_on_map_call = dev.map_calls + 2;
  EXPECT_THROW(pool.EnsureBlocksMapped(40, 60, 60), std::bad_alloc);
  EXPECT_TRUE(pool.Healthy());
  EXPECT_EQ(dev.live_pages, pinned_pages);
  EXPECT_EQ(pool.MappedBlocks(), pool.InitialBlocks());
  EXPECT_NO_THROW(pool.EnsureBlocksMapped(40, 60, 60));
}

TEST(DsparkDrafterTest, FailedMappingRollbackPoisonsCacheAndRetainsReclaim) {
  ScopedTestEnv enabled("ORT_GENAI_PAGED_VMM_KV", "1");
  ScopedTestEnv initial("ORT_GENAI_PAGED_VMM_INIT_BLOCKS", "4");
  for (const bool pin_tail : {false, true}) {
    for (const bool fail_sync : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "pin_tail=" << pin_tail << ", fail_sync=" << fail_sync);
      MockDsparkCudaDevice dev;
      auto cfg = MakeDsparkPoolConfig();
      DsparkVmmCachePool pool;
      std::vector<std::string> inputs, outputs;
      std::vector<std::unique_ptr<Tensor>> caches;
      pool.Allocate(&dev, cfg, cfg.model.dflash2, 64, 256, 0,
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, inputs, outputs, caches);
      ASSERT_TRUE(pool.Enabled());
      const size_t initial_pages = dev.live_pages;
      dev.fail_on_map_call = dev.map_calls + 2;
      dev.fail_sync = fail_sync;
      dev.fail_on_unmap_call = fail_sync ? 0 : dev.unmap_calls + 1;
      if (pin_tail) {
        EXPECT_THROW(pool.PinTailSpan(60, 64, nullptr, {}), std::runtime_error);
      } else {
        EXPECT_THROW(pool.EnsureBlocksMapped(40, 60, 60), std::runtime_error);
      }
      EXPECT_FALSE(pool.Healthy());
      EXPECT_EQ(dev.live_pages, initial_pages + 1);
      EXPECT_EQ(dev.unmap_calls, fail_sync ? 0u : 1u);
      EXPECT_GT(dev.last_reclaim, 0u);
      dev.fail_sync = false;
      EXPECT_THROW(pool.EnsureBlocksMapped(4, 60, 60), std::runtime_error);
      EXPECT_THROW(pool.PinTailSpan(60, 64, nullptr, {}), std::runtime_error);
      EXPECT_THROW(pool.ResetAndZero(pin_tail, 60, caches), std::runtime_error);
      EXPECT_EQ(dev.live_pages, initial_pages + 1);
    }
  }
}

TEST(DsparkDrafterTest, ClosingPoolKeepsReclaimCountedUntilPagesAreReleased) {
  ScopedTestEnv enabled("ORT_GENAI_PAGED_VMM_KV", "1");
  ScopedTestEnv initial("ORT_GENAI_PAGED_VMM_INIT_BLOCKS", "4");
  enum class CloseUnmap { Succeeds,
                          AlwaysFails,
                          FailsOnce };
  for (const auto close_unmap : {CloseUnmap::Succeeds, CloseUnmap::AlwaysFails, CloseUnmap::FailsOnce}) {
    SCOPED_TRACE(::testing::Message() << "close_unmap=" << static_cast<int>(close_unmap));
    MockDsparkCudaDevice dev;
    auto coord = ElasticKvMoeCoordinator::ForDevice(&dev);
    auto cfg = MakeDsparkPoolConfig();
    auto pool = std::make_unique<DsparkVmmCachePool>();
    std::vector<std::string> inputs, outputs;
    std::vector<std::unique_ptr<Tensor>> caches;
    pool->Allocate(&dev, cfg, cfg.model.dflash2, 64, 256, 0,
                   ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, inputs, outputs, caches);
    ASSERT_TRUE(pool->Enabled());
    dev.fail_on_map_call = dev.map_calls + 2;
    dev.fail_on_unmap_call = dev.unmap_calls + 1;
    EXPECT_THROW(pool->EnsureBlocksMapped(40, 60, 60), std::runtime_error);
    ASSERT_FALSE(pool->Healthy());
    const uint64_t reclaim = coord->CurrentReclaimTargetBytes();
    ASSERT_GT(reclaim, 0u);

    dev.fail_unmap = close_unmap == CloseUnmap::AlwaysFails;
    // A failure on the first close attempt must be final: no hidden destructor retry may free the
    // pages after the pool already reported them to the coordinator as retained.
    dev.fail_on_unmap_call = close_unmap == CloseUnmap::FailsOnce ? dev.unmap_calls + 1 : 0;
    caches.clear();
    pool.reset();
    dev.fail_unmap = false;
    if (close_unmap == CloseUnmap::Succeeds) {
      EXPECT_EQ(dev.live_pages, 0u);
      EXPECT_EQ(coord->CurrentReclaimTargetBytes(), 0u);
      EXPECT_EQ(dev.last_reclaim, 0u);
    } else {
      EXPECT_GT(dev.live_pages, 0u);
      // Only the reclaim the leaked pages occupy stays counted, not the whole target in effect.
      const uint64_t floor = std::min<uint64_t>(reclaim, static_cast<uint64_t>(dev.live_pages) * dev.gran);
      EXPECT_LT(floor, reclaim);
      EXPECT_EQ(coord->CurrentReclaimTargetBytes(), floor);
      EXPECT_EQ(dev.last_reclaim, floor);
      // The leaked pages outlive the last coordinator reference, and so does their reclaim floor.
      coord.reset();
      coord = ElasticKvMoeCoordinator::ForDevice(&dev);
      EXPECT_EQ(coord->CurrentReclaimTargetBytes(), floor);
      int other_pool = 0;
      coord->RegisterPool(&other_pool);
      coord->UpdatePoolExpanded(&other_pool, false);
      coord->UnregisterPool(&other_pool);
      EXPECT_EQ(coord->CurrentReclaimTargetBytes(), floor);
    }
    coord.reset();
  }
}

TEST(DsparkDrafterTest, RingDrafterSessionBindingAdvancesWarmupWithoutOwningVmmPages) {
  MockDsparkCudaDevice dev;
  auto coord = ElasticKvMoeCoordinator::ForDevice(&dev);
  int ring_session = 99;
  int target_pool_owner = 100;
  coord->RegisterPool(&target_pool_owner, /*reclaim_required=*/true, &ring_session,
                      /*session_needs_drafter=*/true);
  coord->NoteTargetDecodeReady(&ring_session, true);
  EXPECT_FALSE(coord->IsSessionWarm(&ring_session));

  {
    auto cfg = MakeDsparkPoolConfig(/*budget_mode=*/false);
    DsparkVmmCachePool ring_pool;
    std::vector<std::string> in_names, out_names;
    std::vector<std::unique_ptr<Tensor>> caches;
    ring_pool.Allocate(&dev, cfg, cfg.model.dflash2, /*num_blocks=*/8,
                       /*paged_block_size=*/256, /*ring_blocks=*/8,
                       ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, in_names, out_names, caches);
    EXPECT_FALSE(ring_pool.Enabled());
    ring_pool.BindSession(&dev, &ring_session);
    ring_pool.NoteStepCompleted(/*drafts_wanted=*/true, /*graph_capture_enabled=*/false,
                                /*capture=*/false, /*annotation_id=*/-1);
    EXPECT_TRUE(coord->IsSessionWarm(&ring_session));
  }
  coord->UnregisterPool(&target_pool_owner);
}

#if USE_CUDA
TEST(DsparkDrafterTest, MultiSlotDeviceSelectionReturnsPackedSingleAndBatchedOutputs) {
  auto config = CreateConfig(GetOrtEnv(), MODEL_PATH "engine/synthetic-paged");
  config->config_path = fs::path{MODEL_PATH "engine/synthetic-dspark"};
  ClearProviders(*config);
  SetProviderOption(*config, "cuda", "enable_cuda_graph", "0");
  config->model.decoder.filename = "dflash2.onnx";
  config->model.dflash2.filename = "dflash2.onnx";
  config->model.dflash2.num_hidden_layers = 1;
  config->model.dflash2.num_key_value_heads = 1;
  config->model.dflash2.head_size = 1;
  config->model.dflash2.block_size = 4;
  config->model.dflash2.num_draft_tokens = 3;
  config->model.dflash2.selector_top_k = 2;
  config->model.dflash2.mask_token_id = 31;
  config->model.dflash2.sliding_window = 8;
  config->engine.dynamic_batching.emplace();
  config->engine.dynamic_batching->max_batch_size = 4;
  config->engine.dynamic_batching->block_size = 4;

  std::shared_ptr<Dflash2Model> model;
  try {
    model = std::make_shared<Dflash2Model>(CreateDflash2Config(*config), GetOrtEnv());
  } catch (const std::exception& e) {
    GTEST_SKIP() << "CUDA EP unavailable for multi-slot DFlash2 test: " << e.what();
  }
  // synthetic-dspark/dflash2.onnx mixes CPU shape ops so its session disables CUDA graph capture;
  // enable the config flag on the model before constructing BlockDrafter so InitializeDynamicSingleDecode
  // allocates the separate packed single-decode output views exercised by real graph-captured drafters.
  SetProviderOption(*model->config_, "cuda", "enable_cuda_graph", "1");

  // Multi-slot drafter (max_requests=4, fixed_single_request=false) with CUDA graph capture:
  // InitializeDynamicSingleDecode allocates separate packed single-decode output views.
  Dflash2Drafter drafter{model, /*paged_block_size=*/4,
                         Dflash2Drafter::PoolBlocks(*config, /*paged_block_size=*/4, /*max_batch_size=*/4),
                         /*max_requests=*/4, /*fixed_single_request=*/false};
  drafter.SetPinnedBlockTableWidth(true);
  drafter.SetFreshStagingMirrors(true);

  auto* device = model->p_device_inputs_;
  Tensor aux{device, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT};
  const std::array<int64_t, 2> aux_shape{8, 1};
  aux.CreateTensor(aux_shape);
  aux.GetByteSpan().Zero();

  int req0_tag = 0;
  int req1_tag = 1;
  auto* req0 = reinterpret_cast<Request*>(&req0_tag);
  auto* req1 = reinterpret_cast<Request*>(&req1_tag);

  auto read_candidates = [&]() {
    auto span = const_cast<Tensor&>(drafter.CandidateIds()).GetDeviceSpan<int32_t>();
    auto cpu = span.CopyDeviceToCpu();
    return std::vector<int32_t>(cpu.begin(), cpu.end());
  };

  std::vector<std::vector<int32_t>> drafts;
  const void* packed_cand_ptr = nullptr;
  const void* packed_scores_ptr = nullptr;

  // 1. Single-request proposal (batch == 1) with device_selection=true (e.g., BeginDecodeSlot / DraftSlot /
  //    single-active-slot AdvanceBatchDecode): Propose writes into packed_views.fixed_candidate_ids/fixed_scores,
  //    and CandidateIds()/Scores() must expose those packed tensors rather than stale step_tensors_.candidate_ids.
  {
    Dflash2Drafter::Feed feed{};
    feed.request = req0;
    feed.aux_row_begin = 0;
    feed.aux_row_count = 2;
    feed.first_position = 0;
    feed.anchor_token = 5;
    feed.draft_eligible = true;
    feed.wants_drafts = true;
    ASSERT_TRUE(drafter.Propose(aux, {&feed, 1}, drafts, nullptr, nullptr, /*device_selection=*/true));
    packed_cand_ptr = drafter.CandidateIds().GetRawData();
    packed_scores_ptr = drafter.Scores().GetRawData();
    EXPECT_EQ(drafter.CandidateIds().GetShape(), (std::vector<int64_t>{1, 3, 2}));
    EXPECT_EQ(drafter.Scores().GetShape(), (std::vector<int64_t>{1, 3, 2, 2}));
    // dflash2.onnx emits [cached_key, past_seq_len, row_length] repeated across top_k=2;
    // here past=0, row_length = aux_row_count(2) + block_size(4) = 6.
    const auto cands = read_candidates();
    ASSERT_EQ(cands.size(), 6u);
    EXPECT_EQ(cands[2], 0);
    EXPECT_EQ(cands[4], 6);
    EXPECT_EQ(cands[5], 6);
  }

  // 2. Batched proposal (batch == 2) with device_selection=true: switches back to step_tensors_.candidate_ids/scores.
  {
    std::array<Dflash2Drafter::Feed, 2> feeds{};
    feeds[0].request = req0;
    feeds[0].aux_row_begin = 0;
    feeds[0].aux_row_count = 1;
    feeds[0].first_position = 2;
    feeds[0].anchor_token = 6;
    feeds[0].draft_eligible = true;
    feeds[0].wants_drafts = true;

    feeds[1].request = req1;
    feeds[1].aux_row_begin = 4;
    feeds[1].aux_row_count = 3;
    feeds[1].first_position = 0;
    feeds[1].anchor_token = 7;
    feeds[1].draft_eligible = true;
    feeds[1].wants_drafts = true;

    ASSERT_TRUE(drafter.Propose(aux, feeds, drafts, nullptr, nullptr, /*device_selection=*/true));
    EXPECT_NE(drafter.CandidateIds().GetRawData(), packed_cand_ptr);
    EXPECT_NE(drafter.Scores().GetRawData(), packed_scores_ptr);
    EXPECT_EQ(drafter.CandidateIds().GetShape(), (std::vector<int64_t>{2, 3, 2}));
    EXPECT_EQ(drafter.Scores().GetShape(), (std::vector<int64_t>{2, 3, 2, 2}));
    const auto cands = read_candidates();
    ASSERT_EQ(cands.size(), 12u);
    // Batch row 0 (req0): past=2, row_length=1+4=5
    EXPECT_EQ(cands[2], 2);
    EXPECT_EQ(cands[4], 5);
    // Batch row 1 (req1): past=0, row_length=3+4=7
    EXPECT_EQ(cands[8], 0);
    EXPECT_EQ(cands[10], 7);
  }

  // 3. Returning to batch == 1 (e.g., after one slot finishes) must switch CandidateIds()/Scores() back to packed views
  //    and observe req0's updated past_seq_len=3 rather than stale batch==2 data.
  {
    Dflash2Drafter::Feed feed{};
    feed.request = req0;
    feed.aux_row_begin = 0;
    feed.aux_row_count = 2;
    feed.first_position = 3;
    feed.anchor_token = 8;
    feed.draft_eligible = true;
    feed.wants_drafts = true;
    ASSERT_TRUE(drafter.Propose(aux, {&feed, 1}, drafts, nullptr, nullptr, /*device_selection=*/true));
    EXPECT_EQ(drafter.CandidateIds().GetRawData(), packed_cand_ptr);
    EXPECT_EQ(drafter.Scores().GetRawData(), packed_scores_ptr);
    EXPECT_EQ(drafter.CandidateIds().GetShape(), (std::vector<int64_t>{1, 3, 2}));
    EXPECT_EQ(drafter.Scores().GetShape(), (std::vector<int64_t>{1, 3, 2, 2}));
    const auto cands = read_candidates();
    ASSERT_EQ(cands.size(), 6u);
    EXPECT_EQ(cands[2], 3);
    EXPECT_EQ(cands[4], 6);
  }
}
#endif

}  // namespace
}  // namespace Generators::test
